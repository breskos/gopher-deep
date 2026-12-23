# Performance

gopher-deep runs on ordinary CPUs: no cgo, no BLAS, no GPU. All numbers were measured on an Apple M4 with Go 1.27. The first number is a normal build, the second one without assembly (`-tags purego`), as on processors that have no kernels of their own.

| Network, 28×28 gray images | Parameters | Training, 1 core | Training, all cores | Prediction, 1 core |
| --- | ---: | ---: | ---: | ---: |
| `models.CNN(10)` | 52,138 | 12,200 / 6,600 images/s | 20,200 / 12,400 images/s | 27 / 55 µs |
| `models.ResNet(10, 1, 8)` | 19,810 | 1,950 / 1,080 images/s | 3,800 / 2,600 images/s | 141 / 253 µs |

| Network, texts | Training, all cores |
| --- | ---: |
| `LanguageModel`, width 48, two blocks | 116,000 / 83,000 tokens/s |
| `nn.GRU(64)` | 476,000 / 263,000 tokens/s |

| Network, one photo of 224×224 | Prediction, 1 core |
| --- | ---: |
| `models.ResNet18` | 52 / 139 ms |
| `models.MobileNet` | 20 / 34 ms |

One epoch over 60,000 images, the size of MNIST, takes about 3 seconds with the CNN and 16 seconds with the ResNet. Numbers vary by 10 to 20 % between runs. Run them yourself:

```
go test -run='^$' -bench=. ./models ./internal/kernels
```

## Compared with PyTorch

On the same computer, small networks for images, time series, sensors and short texts train 1.7 to 2.5 times as fast as in PyTorch 2.8 on the CPU. Large matrices are slower: a small transformer takes twice as long to train, and ResNet-18 takes 54 ms per photo on one core against 11 ms.

## What makes it fast

- **Matrix kernels** compute tiles of 4×16 or 4×4 results. All multiply-add units of the CPU stay busy, and every loaded value is used several times: about 110 GFLOPS on one core with assembly, 28 in plain Go.
- **Convolution as matrix multiplication:** the pixels under all filter positions are copied row by row into one matrix.
- **All cores:** large operations are divided among goroutines in small portions, so slower cores do not hold up faster ones. Small networks gain little, because starting goroutines costs more than it saves.
- **Reused memory:** a tape keeps its memory between batches. Predictions with a `Predictor` allocate nothing after the first call.
- **Packed columns:** when a matrix does not fit in the fastest cache, as for photos, the values that a tile needs are copied into one piece of memory first.

## Kernels for each processor

| Processor | Kernels | Chosen |
| --- | --- | --- |
| arm64: Apple, Raspberry Pi 3 and later with a 64-bit system | assembly, NEON | always |
| amd64: Intel and AMD | assembly, AVX2 and FMA | if the processor has both, checked at the start |
| All others | plain Go | always |

There is nothing to install or to set. `go build -tags purego` leaves out the assembly.

The speed on amd64 was measured only on an emulated processor, where the matrix kernels were about five times as fast as plain Go. Real Intel and AMD processors will differ.

In other builds, Go 1.27 can use its experimental package for vector instructions, for example for WebAssembly:

```
GOEXPERIMENT=simd GOOS=js GOARCH=wasm go build ./...
```

Results of the kernels differ in the last digits, because they add the same products in another order. Train and compare within one kind of build.

## Same result for any number of cores

`FitConfig.Workers` and `GOMAXPROCS` change only the speed. The trained network is bit for bit identical, which a test verifies with 1, 2, 3 and 16 workers. Between processor types, results can differ in the last digits.

## Servers

`Classify`, `Scores` and `Predict` use one core per call, so many requests can run at the same time. `PredictBatch` is also computed on the calling goroutine.

## In CI

Every pull request compares the benchmarks with the base branch and fails if the geometric mean gets more than 10 % slower or a single benchmark more than 50 %. All tests run with every kind of kernel.
