# Performance

gopher-deep runs on ordinary CPUs: no cgo, no BLAS, no GPU. All numbers were measured on an Apple M4 with Go 1.27. The first number is a normal build, the second one without assembly (`-tags purego`), as on processors that have no kernels of their own.

| Network, 28×28 gray images | Parameters | Training, 1 core | Training, all cores | Prediction, 1 core |
| --- | ---: | ---: | ---: | ---: |
| `models.CNN(10)` | 52,138 | 12,200 / 6,600 images/s | 34,500 / 21,900 images/s | 27 / 55 µs |
| `models.ResNet(10, 1, 8)` | 19,810 | 1,950 / 1,080 images/s | 5,700 / 3,650 images/s | 141 / 253 µs |

| Network, texts | Training, all cores |
| --- | ---: |
| `LanguageModel`, width 48, two blocks | 280,000 / 156,000 tokens/s |
| `nn.GRU(64)` | 650,000 / 349,000 tokens/s |

| 256 samples at once with `PredictBatch` | All cores |
| --- | ---: |
| `models.CNN(10)` | 128,000 images/s |
| `LanguageModel`, width 48, two blocks, 48 tokens each | 19,000 samples/s |

| Network, one photo of 224×224 | Prediction, 1 core |
| --- | ---: |
| `models.ResNet18` | 52 / 139 ms |
| `models.MobileNet` | 20 / 34 ms |

One epoch over 60,000 images, the size of MNIST, takes about 2 seconds with the CNN and 11 seconds with the ResNet. Numbers vary by 10 to 20 % between runs. Run them yourself:

```
go test -run='^$' -bench=. ./models ./internal/kernels
```

## What makes it fast

- **Matrix kernels** compute tiles of 4×16 or 4×4 results. All multiply-add units of the CPU stay busy, and every loaded value is used several times: about 110 GFLOPS on one core with assembly, 28 in plain Go.
- **Convolution as matrix multiplication:** the pixels under all filter positions are copied row by row into one matrix.
- **All cores:** batches are divided into parts, each on a goroutine of its own, see [many cores](#many-cores).
- **A table for `GELU`:** the normal distribution is interpolated between 514 stored values instead of computed, which is exact enough for float32.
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

## Many cores

There are two ways to use several cores, and gopher-deep has both:

| | How | Good for |
| --- | --- | --- |
| Parts of a batch | Every goroutine computes some samples from start to end, forward and backward. Then the gradients are added up | CNNs, recurrent networks, transformers |
| Parts of an operation | Goroutines share the rows of one matrix product and wait for each other after every operation | Large dense layers, single samples, little memory |

`Fit` chooses by the size of the network. It uses up to eight parts, and only one if a network is tiny or if adding up its gradients would cost more than the parts save. The choice does not depend on the computer. You can decide yourself:

```go
cfg.Shards = 1  // off: only single operations are divided
cfg.Shards = 4  // always four parts
cfg.Workers = 4 // at most four goroutines at the same time
```

- **Batch normalization** works as without parts: the goroutines exchange their sums, so mean and variance are those of all samples in the batch. The waiting costs some time; networks with `LayerNorm` or `GroupNorm` do not wait.
- **Memory:** every part but the first keeps its own gradients. The automatic choice limits them to 128 MB.
- **Layers of your own** are divided only if you set `Shards`. They must treat every sample on its own and must not change anything in `Forward`.
- **On a single core** there is nothing to gain, and very small parts cost time: a GRU with batches of 16 trained about a quarter slower. Set `Shards` to 1 there.
- **Losses** always see the whole batch.
- `Evaluate`, `Outputs` and `PredictBatch` divide large batches in the same way.

## Same result for any number of cores

`FitConfig.Workers` and `GOMAXPROCS` change only the speed. The trained network is bit for bit identical, which a test verifies with 1, 2, 3 and 16 workers. Another number of `Shards` changes the last digits, because sums are added in another order, and what `Dropout` leaves out. Between processor types, results can differ in the last digits.

## Servers

`Classify`, `Scores` and `Predict` use one core per call, so many requests can run at the same time. `PredictBatch` uses all cores for large batches. To leave some for others, limit it with a tape:

```go
t := grad.NewTape(grad.NoGrad(), grad.Workers(2))
out := t.Split(2, t.Const(batch), net.Forward) // valid until t.Reset
err := t.Err()
```

## In CI

For pull requests, CI compares the benchmarks with the base branch and fails if the geometric mean gets more than 10 % slower or a single benchmark more than 50 %. All tests run with every kind of kernel.
