# Performance

gopher-deep runs on ordinary CPUs: no cgo and no BLAS. For large networks, there are also [graphics cards](gpu.md). All numbers on this page were measured on an Apple M4 with Go 1.27. The first number is a normal build, the second one without assembly (`-tags purego`), as on processors that have no kernels of their own.

| Network, 28×28 gray images | Parameters | Training, 1 core | Training, all cores | Prediction, 1 core |
| --- | ---: | ---: | ---: | ---: |
| `models.CNN(10)` | 52,138 | 12,200 / 6,600 images/s | 34,500 / 21,900 images/s | 27 / 55 µs |
| `models.ResNet(10, 1, 8)` | 19,810 | 1,950 / 1,080 images/s | 5,700 / 3,650 images/s | 141 / 253 µs |

| Network, texts | Training, all cores |
| --- | ---: |
| `LanguageModel`, width 48, two blocks | 319,000 / 164,000 tokens/s |
| `nn.GRU(64)` | 823,000 / 380,000 tokens/s |

| 256 samples at once with `PredictBatch` | All cores |
| --- | ---: |
| `models.CNN(10)` | 195,000 images/s |
| `models.ResNet(10, 1, 8)` | 35,000 images/s |
| `LanguageModel`, width 48, two blocks, 48 tokens each | 19,000 samples/s |

| Network, one photo of 224×224 | Prediction, 1 core |
| --- | ---: |
| `models.ResNet18` | 22 / 135 ms, with [int8](#faster-predictions) 17 ms |
| `models.EfficientNet` | 26 ms |
| `models.MobileNet` | 12 / 34 ms, with int8 12 ms |

One epoch over 60,000 images, the size of MNIST, takes about 2 seconds with the CNN and 11 seconds with the ResNet. Numbers vary by 10 to 20 % between runs. Run them yourself:

```
go test -run='^$' -bench=. ./models ./internal/kernels
```

## Faster predictions

`Optimize` returns a copy of a network that predicts faster:

```go
fast, err := net.Optimize(nn.Int8())
label, err := fast.Classify(x)
```

- **Merging.** A `BatchNorm` right after `Conv` or `Dense` becomes part of its weights. This always happens, and the predictions stay the same up to rounding. The network inside `nn.Graph`, as from ONNX files, stays as it is.
- **`nn.Int8()`** computes dense layers and convolutions of images with whole numbers of 8 bits. It needs no data to prepare, and activations, attention and normalizations keep float32.

| Network | As it is | `Optimize()` | with `Int8()` |
| --- | ---: | ---: | ---: |
| `ResNet18`, one photo, one core | 22 ms | 22 ms | **17 ms** |
| `ResNet18`, 16 photos, all cores | 133 photos/s | 138 photos/s | **282 photos/s** |
| `MobileNet`, one photo, one core | 11.7 ms | 11.2 ms | 11.8 ms |
| `MobileNet`, 16 photos, all cores | 267 photos/s | 321 photos/s | **367 photos/s** |
| `ResNet(10, 1, 8)`, 256 small images, all cores | 35,000 images/s | 38,000 images/s | **49,000 images/s** |
| `CNN(10)`, 256 small images, all cores | 195,000 images/s | 185,000 images/s | **225,000 images/s** |

The more channels, the more int8 helps. Very small networks hardly gain.

What it costs in accuracy, on test data:

| Network | Test data | float32 | int8 | Same answer |
| --- | --- | ---: | ---: | ---: |
| `CNN`, trained for four short epochs | CIFAR-10, 10,000 images | 55.1 % | 55.1 % | 99.0 % |
| `ResNet`, the same | CIFAR-10, 10,000 images | 60.7 % | 60.8 % | 98.1 % |
| `ResNet18`, fine-tuned | ants or bees, 153 photos | 94.1 % | 94.1 % | |

Check yours with `nn.Evaluate` before you use it. If a layer is sensitive, keep it exact: `nn.Int8("12")`.

All processors compute the same whole numbers. arm64 and amd64 have kernels in assembly; on arm64, the full speed needs the instruction SDOT, which Apple's processors and the Raspberry Pi 5 have. Without it, as on the Raspberry Pi 4, int8 is about as fast as float32. Where there are no kernels, `Int8()` changes nothing.

A network with `Int8` cannot be trained, and files store float32. Save the original, and call `Optimize` after loading.

## The matrix unit of Apple's M4

Apple's M4 has a matrix unit next to its cores (the Scalable Matrix Extension, SME). One of its instructions multiplies 16 values with 16 others and adds all 256 products, so it computes about three times as much as the vector instructions of a core. gopher-deep uses it by itself on macOS for all matrix products with at least 16 columns, in dense layers, convolutions, attention and their gradients. Products of a transposed matrix no longer turn it first, which ran on one core.

Measured one after the other on the same machine, before and after:

| | Before | With the matrix unit |
| --- | ---: | ---: |
| Training a transformer, width 256, 4 blocks, 128 tokens | 6,600 to 7,000 tokens/s | 15,500 to 16,800 tokens/s |
| Training `ResNet18`, 112×112 images, 16 at a time | 33 to 34 images/s | 34 to 41 images/s |
| Predicting `ResNet18`, one photo, all cores | 59 to 90 ms | 25 to 45 ms |
| Predicting `MobileNet`, one photo, all cores | 23 to 28 ms | 14 to 16 ms |
| One matrix product of 256×256 on one core | 24 to 85 GFLOPS | 110 to 450 GFLOPS |

The sums are added in the same order as before, so the results of `MatMul` stay exactly the same. ResNet-18 gains less, because its training waits for the parts that are not products. The ranges come from other programs that ran on the machine at the same time.

The registers of the matrix unit survive no signal handler, so its thread holds back signals while it computes, for a tenth of a millisecond at most at a time. In a CPU profile, this time therefore shows up as `syscall.RawSyscall`.

Two ideas did not pay off and are not part of gopher-deep:

- **Values of 16 bits (bfloat16).** The matrix unit of the M4 computes them hardly faster than values of 32 bits (169 against 183 µs for the same tiles), and turning the values into 16 bits costs time of its own, so training would only become less exact.
- **Merged steps,** such as `GELU` right after a product. Writing the product once more costs about a tenth of a nanosecond per value, `GELU` itself two nanoseconds, so merging saves too little to measure.

## Attention in tiles

Attention over long sequences computes its weights a tile of 64 queries and 64 keys at a time, with a softmax that is updated tile by tile. The weights are never kept as a whole: for the gradients, it keeps one number per head and query and computes the weights of every tile again. For 512 tokens and 4 heads, a sample needs 8 KB instead of 4 MB, and the speed stays the same. This happens by itself from 128×128 queries and keys, unless `grad.WatchAttention` asks to see the weights.

## What makes it fast

- **Matrix kernels** compute tiles of 4×16 or 4×4 results. All multiply-add units of the CPU stay busy, and every loaded value is used several times: about 110 GFLOPS on one core with assembly, 28 in plain Go.
- **Convolution as matrix multiplication:** the pixels under all filter positions are copied row by row into one matrix.
- **All cores:** batches are divided into parts, each on a goroutine of its own, see [many cores](#many-cores).
- **A table for `GELU`:** the normal distribution is interpolated between 514 stored values instead of computed, which is exact enough for float32.
- **Reused memory:** a tape keeps its memory between batches. Predictions with a `Predictor` allocate nothing after the first call, and `PredictBatch` divides large batches into small portions that use the same memory one after another.
- **One filter per channel**, as in MobileNet: a kernel of its own computes 16 neighboring positions at once.
- **Packed columns:** when a matrix does not fit in the fastest cache, as for photos, the values that a tile needs are copied into one piece of memory first.

## Kernels for each processor

| Processor | Kernels | Chosen |
| --- | --- | --- |
| arm64: Apple M4 and later, on macOS | assembly, NEON, and the [matrix unit](#the-matrix-unit-of-apples-m4) for products | if the processor has one with vectors of 512 bits, checked at the start |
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

Once CI runs for pull requests again (it is started by hand while the repository is private), it compares the benchmarks with the base branch and fails if the geometric mean gets more than 10 % slower or a single benchmark more than 50 %. All tests run with every kind of kernel.
