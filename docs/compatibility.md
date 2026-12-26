# Compatibility

gopher-deep follows [semantic versioning](https://semver.org). These promises hold from v1.27.0, the first public release, on.

## Programs

A program that compiles with one version also compiles with every later v1 version and does the same. Exported names are not removed or changed. New versions can add functions, layers, options and struct fields, so

- name the fields in struct literals: `nn.FitConfig{Epochs: 10}`,
- compare errors with `errors.Is`, not by their text,
- do not parse the texts of `String`, `WriteSummary` or `StopReason`.

A test compares the exported names with a list, [internal/api/testdata/api.txt](../internal/api/testdata/api.txt), so nothing changes by accident.

## Model files

Files written by one version can be read by every later v1 version and predict the same, up to rounding. A test loads files with every type of layer.

The other direction does not always work: a file with a layer or setting that an older version does not know is refused with an error. It is never read with wrong results.

## Numbers

The same seed, data and configuration give the same network on the same machine, with the same version of gopher-deep and Go and the same kind of build. A new version can change the last digits, for example with a faster kernel. Save trained networks instead of relying on training them again.

## Not covered

- Packages below `internal` and the programs in `examples`
- Speed and memory use
- Builds with `GOEXPERIMENT=simd`, which is an experiment of Go, and the build tag `purego`
- The module `gpu`, which stays below v1 as long as the packages it builds on are below v1
- The supported Go versions: a minor version can require a newer Go, but always one of the two latest Go releases or older
