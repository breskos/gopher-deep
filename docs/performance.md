# Performance

gopher-deep runs on ordinary CPUs: no cgo, no BLAS, no GPU. All numbers were measured on an Apple M4 with Go 1.27 on 28×28 gray images. The first number is plain Go, the second a build with `GOEXPERIMENT=simd`.

| Network | Parameters | Training, 1 core | Training, all cores | Prediction, 1 core |
| --- | ---: | ---: | ---: | ---: |
| `models.CNN(10)` | 52,138 | 6,500 / 7,000 images/s | 10,800 / 12,400 images/s | 55 / 48 µs |
| `models.ResNet(10, 1, 8)` | 19,810 | 1,000 / 1,200 images/s | 2,000 / 2,600 images/s | 260 / 214 µs |

Token models, plain Go on all cores: `LanguageModel` with width 48 and two blocks trains on 82,000 tokens/s, a GRU with 64 values of state on 240,000 tokens/s.

One epoch over 60,000 images, the size of MNIST, takes about 6 seconds with the CNN and 30 seconds with the ResNet. Numbers vary by 10 to 20 % between runs. Run them yourself:

```
go test -run='^$' -bench=. ./models ./internal/kernels
```

## Compared with PyTorch

On the same computer, small networks for images, time series, sensors and short texts train as fast as in PyTorch 2.8 on the CPU or up to 1.6 times faster. Large matrices are slower: a small transformer takes 3 times as long to train, and ResNet-18 takes 146 ms per photo on one core, 96 ms with SIMD, against 11 ms. All numbers are in [gopher-deep-data](https://github.com/breskos/gopher-deep-data#speed).

## What makes it fast

- **Matrix kernels** compute tiles of 4×4 results. All multiply-add units of the CPU stay busy, and every loaded value is used four times: about 30 GFLOPS on one core in plain Go.
- **Convolution as matrix multiplication:** the pixels under all filter positions are copied row by row into one matrix.
- **All cores:** large operations are divided among goroutines in small portions, so slower cores do not hold up faster ones. Small networks gain little, because starting goroutines costs more than it saves.
- **Reused memory:** a tape keeps its memory between batches. Predictions with a `Predictor` allocate nothing after the first call.
- **Packed columns:** when a matrix does not fit in the fastest cache, as for photos, the values that a tile needs are copied into one piece of memory first.

## SIMD

Go 1.27 has an experimental package for vector instructions. A build with it uses faster kernels:

```
GOEXPERIMENT=simd go build ./...
```

It is optional and not covered by the compatibility promise of Go. Results differ from a plain build in the last digits, so train and compare within one kind of build.

## Same result for any number of cores

`FitConfig.Workers` and `GOMAXPROCS` change only the speed. The trained network is bit for bit identical, which a test verifies with 1, 2, 3 and 16 workers. Between processor types, results can differ in the last digits.

## Servers

`Classify`, `Scores` and `Predict` use one core per call, so many requests can run at the same time. `PredictBatch` is also computed on the calling goroutine.

## In CI

Every pull request compares the benchmarks with the base branch and fails if the geometric mean gets more than 10 % slower or a single benchmark more than 50 %. All tests also run in a build with SIMD.
