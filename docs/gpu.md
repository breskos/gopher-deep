# Graphics cards

The module `gopher-deep/gpu` trains networks and predicts on a graphics card. It needs no cgo, no Python and no vendor toolkit such as CUDA: `go build` is all, as for the rest of the library.

```
go get github.com/breskos/gopher-deep/gpu
```

```go
card, err := gpu.Open()
if err != nil {
	return err
}
defer card.Close()

history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Device: card})
```

That one field is the only difference. Networks, data, files and results stay the same: a network trained on a card can be saved, loaded and used anywhere, also without a card.

## Does it pay off?

A card is fast when it gets much work at a time. Measured on an Apple M4, whose card is part of the processor; all cores against the card:

| Network | Batch | Training, processor | Training, card | Prediction, processor | Prediction, card |
| --- | ---: | ---: | ---: | ---: | ---: |
| `models.ResNet18`, photos of 224×224 | 16 | 35/s | **63/s** | 135/s | **201/s** |
| `models.MobileNet`, photos of 224×224 | 16 | 48/s | **88/s** | 297/s | **356/s** |
| `models.LanguageModel`, width 256, four blocks, 128 tokens | 32 | 200/s | 208/s | 365/s | **832/s** |
| Three dense layers, 1024 wide | 256 | 31,000/s | 30,000/s | 47,000/s | **180,000/s** |
| `models.CNN`, small images of 32×32 | 128 | 30,000/s | 38,000/s | 95,000/s | 122,000/s |

The rows are samples per second, measured with gopher-deep 1.27 by the benchmarks of this module. The networks and batches differ from those on [performance](performance.md), and numbers vary by 10 to 20 % between runs. In short:

- **Photos:** about 1.8 times as fast in training and 1.2 to 1.5 times in predictions.
- **Transformers and wide layers:** two to four times as fast in predictions, but no faster in training, where the optimizer and the many small steps stay on the processor.
- **Small images, tables, short sequences:** hardly any gain. Stay on the processor.
- **One sample at a time:** the processor usually wins.

A separate graphics card has much more computing power than the one inside an M4, but none has been measured yet.

Find out what your computer does:

```
cd gpu
go run ./examples/compare -network resnet18 -batch 16
```

Larger batches help the card more than the processor. Raise `BatchSize` until the speed stops growing or the memory is full, and the learning rate along with it.

## Predictions

```go
p := net.PredictorOn(card)
y, err := p.PredictBatch(x) // the first dimension of x are the samples
```

The predictor copies the weights once. Make a new one after further training. Several goroutines can share a card, each with a predictor of its own.

[`serve`](production.md) collects requests into batches anyway, so a card fits well: set `serve.Config.Device`.

Language models write on the card with `language.Config{Device: card}`, see [language models](language.md#on-the-graphics-card): their weights stay packed with 4 or 8 bits there.

Networks with many small steps, which the card would leave to the processor one by one, run there completely with `grad.AllOnDevice()`.

## What runs where

You do not have to know: an operation that the card does not have, or that is too small for it, runs on the processor, and the values move over and back by themselves. Every network works. Only the speed depends on it:

| On the card | On the processor |
| --- | --- |
| dense layers, matrix products, attention | `LSTM`, `GRU`, embeddings |
| weights of language models with 4 and 8 bits, attention over kept keys, RMS normalization | adapting language models |
| convolutions of images and sequences, also with one filter per channel | volumes, filters in several groups, filters with gaps |
| batch, layer and group normalization | |
| `ReLU`, `GELU`, `SiLU`, `Tanh`, `Sigmoid` and others, dropout | rare functions such as `Erf`, `Pow` and `PReLU` |
| pooling and enlarging of images | pooling of volumes |
| softmax, cross-entropy | other losses, CTC |
| | layers for graphs, int8, the optimizer |

A network that keeps switching between both can be slower than on the processor alone. Recurrent networks therefore stay on the processor.

Layers of your own that use the operations of [`grad`](grad.md) run on the card as well. A tape gets it with `grad.NewTape(grad.On(card))`.

## Good to know

- **Results** differ from those of the processor in the last digits, as between two kinds of processors. Training takes another path from there and ends equally well.
- **Memory:** if a batch does not fit, the error is `gpu.ErrMemory`. Take smaller batches and `FitConfig.Accumulate`.
- **No card:** `gpu.Open` returns `gpu.ErrNoCard`. Leave `Device` empty then, and the same program runs on the processor.
- **Shards** has no effect with a card, and the optimizer uses all cores of the processor.
- **Go 1.27** is needed for this module, because the packages it builds on ask for it. The library itself stays with Go 1.24 and the standard library.

## Which cards

| System | Through | Tested |
| --- | --- | --- |
| macOS | Metal | on an Apple M4 |
| Linux | Vulkan | builds, not tested on a card yet |
| Windows | DirectX 12, Vulkan | builds, not tested on a card yet |

The shaders themselves were also compared on a software implementation of WebGPU. If you have a card from NVIDIA, AMD or Intel, your result is very welcome, see [open checks](../CHECKS.md):

```
cd gpu && go test . && go test -run='^$' -bench=.
```

The shaders are written in WGSL and run through [gogpu/wgpu](https://github.com/gogpu/wgpu), an implementation of WebGPU in Go.
