# Small devices

gopher-deep needs no C compiler and no libraries, so a network runs wherever Go runs: on ARM boards, RISC-V, in the browser or in a small container. The usual way is to train on a normal computer and only predict on the device.

## Small files

```go
err := persist.SaveCompact("model.safetensors", net) // weights as int8
net, err := persist.LoadNetwork("model.safetensors") // as usual
```

| Network | float32 | int8 | Accuracy before | after |
| --- | ---: | ---: | ---: | ---: |
| `models.CNN(10)`, generated digits | 210 KB | 54 KB | 98.7 % | 98.7 % |
| `models.ResNet(10, 1, 8)`, generated digits | 85 KB | 28 KB | 99.9 % | 99.9 % |
| `models.ResNet18(2)`, ants and bees | 45 MB | 11 MB | 94.1 % | 94.1 % |

The accuracies come from other training runs than those in [results](results.md). Every row of weights, for example those of one filter, is rounded to 255 steps. Biases stay float32. Compare the accuracy of your own network with `nn.Evaluate`, and keep the original for further training.

The weights become float32 again while loading. **Memory use and speed do not change.** To compute with int8 as well, call [`Optimize`](performance.md#faster-predictions) after loading.

## One program without other files

```go
//go:embed model.safetensors
var model []byte

net, err := persist.ReadNetwork(bytes.NewReader(model), int64(len(model)))
```

```
GOOS=linux GOARCH=arm GOARM=7 go build     # 32-bit ARM
GOOS=linux GOARCH=riscv64 go build
GOOS=js GOARCH=wasm go build -o app.wasm   # browser or Node.js
```

The program in [examples/embedded](../examples/embedded) contains a network that recognizes digits. Built with `-ldflags "-s -w"`, it has 3 MB for ARM and 6 MB as WebAssembly. On an Apple M4 it uses 10 MB of memory and takes less than 0.1 ms per image, as WebAssembly in Node.js 0.3 ms.

## Speed and memory

- One prediction per core at a time: keep one `net.NewPredictor()` per goroutine. It allocates nothing after the first call.
- Prefer `Conv` with a `Stride`, `GlobalAvgPool` and small images. The size of the image counts more than the number of parameters.
- Predictions may differ between types of processors in the last digits.

## Measure your device

The tests and benchmarks can run on a device without Go. Build them on your computer, here for a 64-bit Raspberry Pi:

```
GOOS=linux GOARCH=arm64 go test -c -o models.test ./models
GOOS=linux GOARCH=arm64 go test -c -o kernels.test ./internal/kernels
GOOS=linux GOARCH=arm64 go build -o embedded ./examples/embedded
```

Copy the files to the device and run them there:

```
./kernels.test -test.short                 # are the calculations right?
./embedded                                 # accuracy and time per image
./models.test -test.run '^$' -test.bench 'Predict|Generate' -test.benchmem
```

For a 32-bit system, use `GOARCH=arm GOARM=7`. Results of real devices are welcome as an issue.

## Tested platforms

CI runs the tests on 64-bit and 32-bit x86 and as WebAssembly in Node.js, and those of the packages that depend on the processor, such as numbers, kernels, file formats and language models, on emulated ARMv7 and RISC-V. Speed on real small devices has not been measured yet.
