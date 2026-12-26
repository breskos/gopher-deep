# Releasing gopher-deep

Every step of a release, in order.

## 1. Before

- [CHECKS.md](CHECKS.md) has no open entry that matters for this release.
- The changelog lists every visible change, and the guides describe it.
- All checks pass on `main`:

  ```
  gofmt -l .          # prints nothing
  make vet test race lint
  go test -tags purego ./...   # the kernels in Go instead of assembly
  GOPHER_DEEP_DATA=$PWD/../gopher-deep-data go test ./internal/usecases
  ```
- If training or explanations changed, draw the pictures again: `go run ./internal/cmd/pictures`.

## 2. Release pull request

- `CHANGELOG.md`: rename "Unreleased" to the version with the date, for example `## 1.28.0 (2027-02-01)`, and add an empty "Unreleased" above it.
- `ROADMAP.md`: move what is done from "Next versions" to "What there is".

Start the workflow "CI" by hand and merge with a merge commit when it is green.

## 3. Tag

```
git switch main && git pull
git tag -a vX.Y.Z -m "vX.Y.Z: <theme>"
git push origin refs/tags/vX.Y.Z
```

Published tags are never moved or deleted, because the Go module proxy keeps them forever. A mistake gets a new patch version.

The module `gpu` gets its version afterwards. It stays below v1, at v0 with the same minor and patch number (`gpu/v0.Y.Z`), as long as the packages it builds on are below v1. In `gpu/go.mod`, replace the version `v0.0.0` by the one just published and remove the line with `replace`, run `go mod tidy` there, commit, and tag:

```
git tag -a gpu/v0.Y.Z -m "gpu/v0.Y.Z"
git push origin refs/tags/gpu/v0.Y.Z
```

For further development, put the line with `replace` back.

## 4. Publish

```
GOPROXY=https://proxy.golang.org go list -m github.com/breskos/gopher-deep@vX.Y.Z
```

Afterwards [pkg.go.dev](https://pkg.go.dev/github.com/breskos/gopher-deep) shows the version. Create the GitHub release from the tag, with the section of the changelog as its text.

## Only once: make the repositories public

1. Make [gopher-deep-data](https://github.com/breskos/gopher-deep-data) public first, because the guides link to it.
2. Make gopher-deep public. The badges in the README work from then on.
3. Let CI and Dependabot start by themselves again: the comments in `.github/workflows/ci.yml` and `.github/dependabot.yml` tell how.
4. Rewrite what describes the private state as facts of the release: the status in the README, "Status" and "First public release" in the roadmap, "Before the first release" in [CHECKS.md](CHECKS.md), the first note of the changelog and the section "CI" in [CONTRIBUTING.md](CONTRIBUTING.md).
5. In the settings of gopher-deep, turn on private vulnerability reporting, which [SECURITY.md](SECURITY.md) relies on, and add topics such as `go`, `deep-learning`, `neural-network` and `pure-go`.
