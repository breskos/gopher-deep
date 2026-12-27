# Contributing to gopher-deep

Thanks for your interest in gopher-deep! Contributions of all sizes are welcome: bug reports, documentation fixes, tests and new features.

## Scope

gopher-deep aims at **deep learning in pure Go — no cgo, no dependencies, embeddable in any Go service.** Before working on a larger feature, check the [roadmap](ROADMAP.md) and the [backlog](BACKLOG.md), and open an issue to discuss it. Tabular data and online learning belong to [gopher-learn](https://github.com/breskos/gopher-learn).

Design decisions are explained in the [roadmap](ROADMAP.md#design-decisions); the original design of v0.1 is in [docs/design](docs/design/v0.1.md).

## Ground rules

- **Standard library only.** The library must not add dependencies or require cgo. Only the separate module `gpu` has some.
- **Assembly only for a few hot kernels:** matrix products, int8 and the exponential function. Every kernel also exists in Go. Tests compare both; `go test -tags purego ./...` runs the Go version.
- **Test the assembly for both processors.** On a Mac with Apple silicon, `GOARCH=amd64 ROSETTA_ADVERTISE_AVX=1 go test ./internal/kernels` runs the kernels for Intel and AMD, and without the variable the Go version.
- **Errors, not panics.** Library code returns errors and never calls `log.Fatal`, `os.Exit` or `panic` on bad input.
- **Reproducible.** Anything random takes a seed or a `*rand.Rand`.
- **Gradients are checked.** Every differentiable operation comes with a numerical gradient check in float64.
- **Tested.** New code comes with tests. Every package has a test coverage of at least 99 % on arm64, and `make cover` fails below that; the tests of all packages count. CI runs on amd64, where the kernels take other paths, and fails below 95 %.
- **Documented.** Exported identifiers have doc comments. Pictures of the guides come from `go run ./internal/cmd/pictures`. User-visible changes go into [CHANGELOG.md](CHANGELOG.md) under "Unreleased".

## Development

Requires Go 1.24 or newer and, for linting, [golangci-lint](https://golangci-lint.run/).

```
make vet     # go vet
make test    # all tests
make race    # short tests with the race detector
make lint    # golangci-lint
make cover   # coverage report
make bench   # benchmarks
```

Quality tests train real networks and take longer; `go test -short ./...` skips them.

The use cases need the data of [gopher-deep-data](https://github.com/breskos/gopher-deep-data) and take about two minutes. Run them after changes to layers, training or kernels:

```
GOPHER_DEEP_DATA=$PWD/../gopher-deep-data go test -v ./internal/usecases
```

Graphics cards have a module of their own in `gpu`, which needs Go 1.27. `internal/device` says what every kernel computes and does so in plain Go; the tests compare the card with it. Without a card, a slow program can take its place:

```
cd gpu && go vet ./... && go test ./...
cd gpu && GOPHER_DEEP_SOFTWARE=1 go test -short ./...
```

## The public API

Since programs rely on it, a test fails if an exported name is added, changed or removed. If you add something on purpose, accept it with

```
go test ./internal/api -update
```

A new type of layer or a new layer option also needs a model file: add a network to `TestOldFiles` under a new name and run `go test ./persist -run OldFiles -add`. Never replace existing files in `persist/testdata`. See [compatibility](docs/compatibility.md).

## CI

The workflow "CI" runs for every push to `main` and every pull request. It runs vet, the short tests with the race detector and all tests with coverage on Go 1.24 and the latest Go, every fuzz target for 15 seconds, the short tests on 32-bit x86 and as WebAssembly, those of the packages that depend on the processor (numbers, kernels, file formats and language models) on emulated ARM and RISC-V, all tests with the kernels in Go, with `GOEXPERIMENT=simd` and in assembly for arm64, and golangci-lint. For pull requests, it also compares the benchmarks with the base branch and fails on slowdowns.

## Pull requests

1. Fork the repository and create a branch from `main`.
2. Keep the change focused: one feature or fix per pull request.
3. Run `make vet test race lint cover` before pushing.
4. Describe what changed and why in the pull request.

By contributing, you agree that your contributions are licensed under the [Apache License 2.0](LICENSE).
