# gopher-deep

[![Go Reference](https://pkg.go.dev/badge/github.com/breskos/gopher-deep.svg)](https://pkg.go.dev/github.com/breskos/gopher-deep)
[![CI](https://github.com/breskos/gopher-deep/actions/workflows/ci.yml/badge.svg)](https://github.com/breskos/gopher-deep/actions/workflows/ci.yml)
[![License](https://img.shields.io/badge/license-Apache%202.0-blue.svg)](LICENSE)

Train and fine-tune small deep learning models in pure Go: no cgo, no GPU, no dependencies outside the standard library, embeddable in any Go service.

> **Status: in development.** Images, time series, texts and small transformers work and are tested. The API is meant to stay as it is, but there is no release yet. See the [roadmap](ROADMAP.md) and what v1 [guarantees](docs/compatibility.md).

- **Easy to use:** describe the layers, call `Fit`, call `Classify`. Input sizes are inferred, and shape mistakes are reported when the network is created, not in the middle of training.
- **Open for your own architectures:** automatic differentiation is a public package, so custom blocks need only a forward pass.
- **Fast without setup:** matrix kernels in Go assembly for arm64 and amd64 are part of every build. No C compiler, no libraries.
- **Made for CPUs:** convolutional networks, GRU, LSTM and small transformers, trained on all cores.
- **More than training:** find out why a network does not learn, explain its predictions, search for good settings, answer requests over HTTP and export to ONNX.
- **Reproducible:** the same seed gives the same network, bit for bit, for any number of cores on the same machine and build.
- **Robust:** errors instead of panics, validated loaders, and gradients checked numerically for every operation.

## Quick start

Go 1.24 or newer is required. Add the library to your module:

```
go get github.com/breskos/gopher-deep
```

Or try an example first:

```
git clone https://github.com/breskos/gopher-deep
cd gopher-deep
go run ./examples/digits
```

New to neural networks? [Getting started](docs/getting-started.md) explains a complete first program step by step.

A network that recognizes images:

```go
size := data.ImageSize{Width: 32, Height: 32}
set, labels, err := data.ImageFolder("pets", size) // pets/cat/*.jpg, pets/dog/*.png
train, val, err := data.Split(set, 0.1, nil)

net, err := nn.New(nn.Config{
	Input:  size.Shape(),
	Layers: models.CNN(len(labels)),
	Labels: labels,
})
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Epochs: 20, Patience: 3})
err = persist.SaveNetwork("pets.safetensors", net)

x, err := data.ReadImage("unknown.jpg", size)
label, err := net.Classify(x) // "cat"
```

`models.CNN` is an ordinary list of layers. Write your own:

```go
Layers: []nn.Layer{
	nn.Conv(16, 3), nn.ReLU(), nn.MaxPool(2),
	nn.Residual(nn.Conv(16, 3), nn.BatchNorm(), nn.ReLU()),
	nn.Flatten(), nn.Dense(10),
},
```

Or write a layer of your own. Gradients are automatic, and the tape keeps the first error, so model code needs no error check after every operation:

```go
func (g *gated) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Mul(g.value.Forward(t, x), t.Sigmoid(g.gate.Forward(t, x)))
}
```

## What do you want to do?

| Task | Start with | Guide | Example |
| --- | --- | --- | --- |
| Train a first network | `nn.New`, `nn.Fit` | [Getting started](docs/getting-started.md) | [spirals](examples/spirals) |
| Classify images | `models.CNN`, `models.ResNet` | [Images](docs/images.md) | [digits](examples/digits) |
| Classify your own photos | `models.ResNet18` with public weights | [Fine-tuning](docs/finetuning.md) | [photos](examples/photos) |
| Mark regions in images | `models.UNet` | [Images](docs/images.md#a-class-for-every-pixel) | |
| Find unusual images | `models.Autoencoder` | [Images](docs/images.md#without-labels) | |
| Forecast time series | `data.Windows`, `models.GRU` | [Sequences](docs/sequences.md) | [forecast](examples/forecast) |
| Follow a stream of measurements | `models.TCN`, `Network.NewStepper` | [Signals](docs/signals.md) | |
| Recognize words and sounds | `sound.Folder`, `models.TCN` | [Signals](docs/signals.md#sound) | [words](examples/words) |
| Notice unusual measurements | `detect.Train` | [Signals](docs/signals.md#unusual-signals) | |
| Classify short texts | `data.Vocabulary`, `models.TextCNN` | [Sequences](docs/sequences.md) | [sentiment](examples/sentiment) |
| Generate text | `models.LanguageModel`, `models.Generate` | [Transformers](docs/transformers.md) | [textgen](examples/textgen) |
| Turn a sequence into another | `models.Translator`, `models.Translate` | [Transformers](docs/transformers.md#turn-one-sequence-into-another) | |
| Adapt a trained network | `persist.LoadPretrained`, `AddLoRA` | [Fine-tuning](docs/finetuning.md) | [finetune](examples/finetune) |
| Predict from numbers | `data.OpenCSV`, `nn.Dense` | [Data](docs/data.md) | [spirals](examples/spirals) |
| Classify texts with a pretrained encoder | `persist.LoadTextEncoder` | [Fine-tuning](docs/finetuning.md#classify-texts-with-a-pretrained-encoder) | |
| Use a model from another program | `onnx.Load` | [ONNX](docs/onnx.md) | |
| Judge a network | `evaluation.Classify` | [Evaluation](docs/evaluation.md) | |
| Understand a prediction | `explain.GradCAM` | [Explanations](docs/explain.md) | |
| Find good settings | `tune.Search` | [Experiments](docs/experiments.md) | |
| Answer requests, find slow layers, export | `serve.NewHandler`, `onnx.Save` | [Production](docs/production.md) | [server](examples/server) |
| Replace a model in use | `persist.SaveModel`, `Handler.Swap`, `Handler.Try` | [Safe operation](docs/operation.md) | [server](examples/server) |
| Find out why it does not learn | `diagnose.NewMonitor` | [Diagnosis](docs/diagnose.md) | |
| Run on small devices | `persist.SaveCompact`, `persist.ReadNetwork` | [Small devices](docs/small-devices.md) | [embedded](examples/embedded) |
| Build something new | `nn.Layer`, `grad` | [Layers](docs/layers.md), [gradients](docs/grad.md) | [custom-layer](examples/custom-layer) |

## Does it work on real data?

| Task | gopher-deep | Simple method |
| --- | ---: | ---: |
| Ants or bees, ResNet-18 fine-tuned with 244 photos | 94.1 % right | 45.8 % |
| CIFAR-10, trained from scratch in an hour | 90.1 % right | 27.7 % |
| Movements from smartphone sensors | 93.4 % right | 72.7 % |
| Rented bikes, three hours ahead | off by 37 | off by 76 |
| Positive or negative reviews | 84.1 % right | 81.1 % |
| The same with a pretrained text encoder and LoRA | 93.9 % right | 81.1 % |
| Next character of fairy tales | 56.9 % right | **60.9 %** |

The last one does not pay off. [Results](docs/results.md) explains how far you can trust these numbers and how to repeat them; the data is in [gopher-deep-data](https://github.com/breskos/gopher-deep-data).

More guides: [results](docs/results.md), [data](docs/data.md), [explanations](docs/explain.md), [experiments](docs/experiments.md), [production](docs/production.md), [safe operation](docs/operation.md), [ONNX](docs/onnx.md), [signals](docs/signals.md), [training](docs/training.md), [saving and loading](docs/persist.md), [performance](docs/performance.md), [comparison with PyTorch](docs/pytorch.md), [compatibility](docs/compatibility.md).

## Packages

| Package | Purpose |
| --- | --- |
| `nn` | Layers, optimizers, training with `Fit`, predictions without allocations |
| `models` | Ready-made architectures |
| `data` | Data sets, images, time series, texts, augmentation |
| `sound` | WAV files, the strength of frequencies over time, listening to a stream |
| `detect` | Unusual signals, learned from normal data only |
| `evaluation` | Confusion matrix, precision, recall, AUC, errors of a regression, worst samples, comparison of two networks |
| `explain` | Which pixels, words or columns mattered; maps of the samples, similarity search |
| `tune` | Search for settings, cross-validation, a log of runs, TensorBoard |
| `serve` | Predictions over HTTP in batches, models replaced while running, candidates, corrections, warnings |
| `onnx` | Read and write models of other programs |
| `diagnose` | A look inside the layers, findings in words, training report as HTML |
| `persist` | Save and load models as safetensors files, with version, checksum and self-test |
| `grad` | Automatic differentiation |
| `tensor` | float32 tensors: shape and data |

## Which library do I need?

| Library | Use it for |
| --- | --- |
| [gopher-learn](https://github.com/breskos/gopher-learn) | Tabular data, classic models and online learning |
| [gopher-embed](https://github.com/breskos/gopher-embed) | Text embeddings and search with pretrained transformer encoders |
| **gopher-deep** | Training your own networks on images, time series and short texts |

For large models or GPU training, use [GoMLX](https://github.com/gomlx/gomlx) or PyTorch.

## Contributing

Bug reports, documentation and code are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md). Report security problems as described in [SECURITY.md](SECURITY.md).

## License

Apache License 2.0, see [LICENSE](LICENSE).
