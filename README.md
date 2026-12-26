<p align="center">
  <img src="docs/pictures/logo.png" alt="The gopher, logo of gopher-deep" width="100" height="100">
</p>

<h1 align="center">gopher-deep</h1>

<p align="center"><b>Deep learning in pure Go.</b><br>Train, fine-tune and run neural networks and language models inside any Go program.<br>No cgo, no Python, no dependencies outside the standard library.</p>

<p align="center">
  <a href="https://pkg.go.dev/github.com/breskos/gopher-deep"><img src="https://pkg.go.dev/badge/github.com/breskos/gopher-deep.svg" alt="Go Reference"></a>
  <a href="https://github.com/breskos/gopher-deep/actions/workflows/ci.yml"><img src="https://github.com/breskos/gopher-deep/actions/workflows/ci.yml/badge.svg" alt="CI"></a>
  <a href="go.mod"><img src="https://img.shields.io/badge/go-%E2%89%A5%201.24-00ADD8.svg" alt="Go 1.24 or newer"></a>
  <a href="CHECKS.md"><img src="https://img.shields.io/badge/coverage-%E2%89%A5%2099%25-brightgreen.svg" alt="Test coverage of at least 99 %"></a>
  <a href="go.mod"><img src="https://img.shields.io/badge/dependencies-none-brightgreen.svg" alt="No dependencies"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/license-Apache%202.0-blue.svg" alt="License"></a>
</p>

<p align="center">
  <a href="docs/getting-started.md">Getting started</a> ·
  <a href="docs/README.md">Guides</a> ·
  <a href="examples/README.md">Examples</a> ·
  <a href="docs/results.md">Results</a> ·
  <a href="ROADMAP.md">Roadmap</a> ·
  <a href="BACKLOG.md">Backlog</a> ·
  <a href="CHANGELOG.md">Changelog</a>
</p>

gopher-deep trains networks on images, sound, sensor data and texts, fine-tunes pretrained ones such as ResNet and BERT, uses CLIP and Whisper for photos and speech, runs language models such as Llama, Qwen, Gemma and Phi, and serves all of them over HTTP, from one `go build`. A graphics card is welcome, but not needed.

> **Status:** version 1.27.0, stable from v1. The repository is prepared for its first public release; see the [roadmap](ROADMAP.md#first-public-release) for what remains.

![Three pictures of a network that learns to separate three spirals](docs/pictures/learning.png)

*What a network of 4,547 parameters thinks of every point after 1, 3 and 40 epochs. The whole training takes less than a second on a laptop.*

```go
net, err := nn.New(nn.Config{
	Input:  []int{2},
	Layers: []nn.Layer{nn.Dense(64), nn.ReLU(), nn.Dense(64), nn.ReLU(), nn.Dense(3)},
	Labels: []string{"red", "green", "blue"},
})
history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{})
label, err := net.Classify(x)
```

**Contents:** [Why](#why-gopher-deep) · [Results](#does-it-work-on-real-data) · [Quick start](#quick-start) · [Use cases](#what-do-you-want-to-do) · [Look inside](#look-inside) · [Speed](#speed) · [Packages](#packages) · [Platforms](#platforms) · [Stability](#stable-and-safe-to-update) · [Contributing](#contributing)

## Why gopher-deep?

- **Easy to use:** describe the layers, call `Fit`, call `Classify`. Input sizes are inferred, and shape mistakes are reported when the network is created, not in the middle of training.
- **One program from data to production:** train, evaluate, explain, serve over HTTP, notice when the inputs change, and replace the model without losing a request.
- **Fast on ordinary processors:** kernels in Go assembly for arm64 and amd64 are part of every build, and training uses all cores. `go build` is all you need.
- **Starts from what others have trained:** ResNet with ImageNet weights, text encoders such as BERT and RoBERTa, and networks in the ONNX format, with LoRA to adapt them.
- **Runs language models:** Llama, Qwen, Gemma, Phi, Granite, SmolLM3 and OLMo 2 answer questions, sort texts, write JSON that follows a schema and call your functions inside your program, with 4 or 8 bits per weight, and learn from your examples. Models that think, such as SmolLM3, keep their thoughts apart from the answer. The architectures of Mistral and of models with experts, such as Qwen3-30B-A3B, are supported too. A server in the format of the OpenAI API comes with it. Qwen2.5, OLMo 2, Granite 3.3 and SmolLM3 from published files give the same prompts and tokens as the `transformers` package of Python, and nearly always the same answers; the chat template of any model file runs in a Jinja interpreter that matches Python's for 23 published models.
- **Hears and sees:** Whisper writes down speech in about 100 languages, and CLIP searches photos with words and sorts them into classes that you only name, from the published weights.
- **Open for your own ideas:** automatic differentiation is a public package, so a layer of your own needs only a forward pass, second derivatives let networks learn to solve equations, and Jacobian and Hessian matrices, gradients per sample and the Fourier transform with gradients are there for the mathematics around them.
- **Reproducible:** the same seed gives the same network, bit for bit, for any number of cores on the same machine and build.
- **Tested thoroughly:** every gradient is checked numerically, outputs and training steps are compared with PyTorch, published language models, CLIP and Whisper with `transformers`, every loader is fuzz-tested, and every package has a test coverage of at least 99 %. Mistakes are errors, not panics.

It is made for networks that train on ordinary computers in seconds to hours. A [graphics card](docs/gpu.md), through a module of its own, makes predictions of transformers and wide layers up to four times and training on photos about 1.8 times as fast on an Apple M4. [Several computers](docs/cluster.md) can train together, too. For models that need many cards, use [GoMLX](https://github.com/gomlx/gomlx) or PyTorch.

## Does it work on real data?

| Task | gopher-deep | Simple method |
| --- | ---: | ---: |
| CIFAR-10, trained from scratch in an hour | **90.1 %** right | 27.7 % |
| Ants or bees, ResNet-18 fine-tuned with 244 photos | **94.1 %** right | 45.8 % |
| Movements from smartphone sensors | **93.3 %** right | 72.7 % |
| Rented bikes, three hours ahead | off by **37** | off by 76 |
| Positive or negative reviews, trained from scratch | **84.5 %** right | 81.1 % |
| The same with a pretrained text encoder and LoRA | **93.9 %** right | 81.1 % |
| Next character of fairy tales | 56.9 % right | **60.9 %** |

All on test data that the networks have not seen, on an Apple M4. The last one does not pay off, and we say so. [Results](docs/results.md) gives the confidence intervals, explains how far you can trust these numbers and how to repeat them, and shows how gopher-deep was compared value by value with PyTorch, `transformers`, ONNX Runtime and Jinja2. The data is in [gopher-deep-data](https://github.com/breskos/gopher-deep-data).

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

**Images**

| Task | Start with | Guide | Example |
| --- | --- | --- | --- |
| Classify images | `models.CNN`, `models.ResNet` | [Images](docs/images.md) | [digits](examples/digits) |
| Say what is on a photo, without training | `hub.Photos` | [Ready-made networks](docs/pretrained.md) | [pretrained](examples/pretrained) |
| Classify your own photos, with few of them | `hub.Photos` with `Labels` | [Fine-tuning](docs/finetuning.md#classify-photos-with-resnet-18) | [photos](examples/photos) |
| Find things in images | `objects.Detector`, `objects.PhotoDetector` | [Objects](docs/objects.md) | [objects](examples/objects) |
| Mark regions | `models.UNet` | [Images](docs/images.md#a-class-for-every-pixel) | |
| Search with images or sentences | `nn.Contrastive`, `nn.Towers` | [Similarity](docs/similarity.md) | [similar](examples/similar), [photosearch](examples/photosearch) |
| Search photos with words, classes without training (CLIP) | `vision.Load` | [Photos and words](docs/vision.md) | [photowords](examples/photowords) |
| Suggest products | `models.Recommender` | [Similarity](docs/similarity.md#recommendations) | [recommend](examples/recommend) |
| Molecules, networks of people, missing links | `graphs.Classifier` | [Graphs](docs/graphs.md) | [graphs](examples/graphs) |
| Games and control, by trying | `agents.TrainPPO` | [Learning by reward](docs/agents.md) | [agents](examples/agents) |
| Scans and videos | `models.UNet`, `models.Video` | [Volumes and videos](docs/volumes.md) | [volumes](examples/volumes) |
| Draw new images, fill gaps | `generate.TrainDiffusion` | [Create](docs/generate.md) | [generate](examples/generate) |
| Find unusual images | `models.Autoencoder` | [Images](docs/images.md#without-labels) | |

**Numbers, sensors and sound**

| Task | Start with | Guide | Example |
| --- | --- | --- | --- |
| Predict from columns of numbers | `data.OpenCSV`, `nn.Dense` | [Data](docs/data.md) | [spirals](examples/spirals) |
| Forecast time series | `data.Windows`, `models.GRU` | [Sequences](docs/sequences.md) | [forecast](examples/forecast) |
| Follow a stream of measurements | `models.TCN`, `Network.NewStepper` | [Signals](docs/signals.md) | [words](examples/words) |
| Recognize words and sounds | `sound.Folder`, `models.TCN` | [Signals](docs/signals.md#sound) | [words](examples/words) |
| Write down speech in about 100 languages (Whisper) | `speech.Load` | [Speech](docs/speech.md#with-a-pretrained-model) | [whisper](examples/whisper) |
| Write down speech with a network of your own | `models.Transcriber`, `nn.CTC` | [Speech](docs/speech.md#with-a-network-of-your-own) | [transcribe](examples/transcribe) |
| Notice unusual measurements | `detect.Train` | [Signals](docs/signals.md#unusual-signals) | |

**Texts**

| Task | Start with | Guide | Example |
| --- | --- | --- | --- |
| Classify texts with a pretrained encoder | `hub.Texts` | [Fine-tuning](docs/finetuning.md#classify-texts-with-a-pretrained-encoder) | |
| Classify short texts from scratch | `data.Vocabulary`, `models.TextCNN` | [Sequences](docs/sequences.md#text) | [sentiment](examples/sentiment) |
| Ask a language model, sort texts without training, JSON answers, tools | `language.Load` | [Language models](docs/language.md) | [language](examples/language) |
| Generate text | `models.LanguageModel`, `models.Generate` | [Transformers](docs/transformers.md#write-texts) | [textgen](examples/textgen) |
| Turn a sequence into another | `models.Translator`, `models.Translate` | [Transformers](docs/transformers.md#turn-one-sequence-into-another) | |

**Any network**

| Task | Start with | Guide | Example |
| --- | --- | --- | --- |
| Adapt a trained network | `persist.LoadPretrained`, `AddLoRA` | [Fine-tuning](docs/finetuning.md) | [finetune](examples/finetune) |
| Use a model from another program | `onnx.Load` | [ONNX](docs/onnx.md) | |
| Judge a network | `evaluation.Classify` | [Evaluation](docs/evaluation.md) | |
| Find out why it does not learn | `diagnose.NewMonitor` | [Diagnosis](docs/diagnose.md) | |
| Understand a prediction | `explain.GradCAM` | [Explanations](docs/explain.md) | |
| Find good settings | `tune.Search` | [Experiments](docs/experiments.md) | |
| Answer requests over HTTP | `serve.NewHandler` | [Production](docs/production.md) | [server](examples/server) |
| Replace a model in use | `Handler.Swap`, `Handler.Try` | [Safe operation](docs/operation.md) | [server](examples/server) |
| Run on small devices | `persist.SaveCompact` | [Small devices](docs/small-devices.md) | [embedded](examples/embedded) |
| Build something new | `nn.Layer`, `grad` | [Layers](docs/layers.md), [gradients](docs/grad.md) | [custom-layer](examples/custom-layer) |

[All guides](docs/README.md) in the order in which you may need them, and [all examples](examples/README.md).

## Look inside

Accuracy is not everything. These pictures come from the library itself, for a small network that recognizes digits:

| Which pixels speak for the answer (red) or against it (blue)? | How does the network arrange the images? |
| :---: | :---: |
| ![Six digits with red and blue marks](docs/pictures/explain.png) | ![A map with one group of points per digit](docs/pictures/map.svg) |
| `explain.IntegratedGradients`, `explain.Overlay` | `explain.TSNE`, `explain.WriteMap` |

`diagnose` tells you in words why a network does not learn:

```
warning: After epoch 12, the network learned the training data by heart: the validation loss rose
from 0.31 to 0.48 while the training loss fell. What helps: more or augmented data, WeightDecay, ...
```

## Speed

Measured on an Apple M4, see [performance](docs/performance.md):

| Network | Parameters | Training, all cores | Prediction, 1 core |
| --- | ---: | ---: | ---: |
| `models.CNN(10)`, images of 28×28 | 52,138 | 34,500 images/s | 27 µs |
| `models.ResNet(10, 1, 8)`, images of 28×28 | 19,810 | 5,700 images/s | 141 µs |
| `models.ResNet18(1000)`, photos of 224×224 | 11,689,512 | | 22 ms, with int8 17 ms |

## Packages

| Package | Purpose |
| --- | --- |
| `nn` | Layers, optimizers, training with `Fit`, predictions without allocations |
| `models` | Ready-made architectures |
| `hub` | Pretrained networks by name, downloaded once and checked |
| `language` | Language models such as Llama and Qwen: answers, sorting, JSON, tools, vectors, adapting, a server |
| `data` | Data sets, images, CSV files, time series, texts and tokenizers, augmentation |
| `graphs` | Networks for things and the links between them |
| `agents` | Learning by reward |
| `generate` | Creating images, measurements and rows |
| `objects` | What is where in an image: data, networks, evaluation |
| `vision` | Pretrained models of photos and words such as CLIP: search photos with words, classes without training |
| `sound` | WAV files, the strength of frequencies over time, listening to a stream |
| `speech` | Pretrained Whisper models: speech to text in about 100 languages, translation to English |
| `detect` | Unusual signals, learned from normal data only |
| `evaluation` | Confusion matrix, precision, recall, AUC, errors of a regression, worst samples, comparison of two networks |
| `explain` | Which pixels, words or columns mattered; maps of the samples, similarity search |
| `tune` | Search for settings, cross-validation, a log of runs, TensorBoard |
| `serve` | Predictions over HTTP in batches, models replaced while running, candidates, corrections, warnings |
| `onnx` | Read and write models of other programs |
| [`cluster`](docs/cluster.md) | Several computers that train together |
| [`gpu`](docs/gpu.md) | Graphics cards, as a module of its own |
| `diagnose` | A look inside the layers, findings in words, training report as HTML |
| `persist` | Save and load models as safetensors files, with version, checksum and self-test |
| `grad` | Automatic differentiation |
| `tensor` | float32 tensors: shape and data |

## Which library do I need?

| Library | Use it for |
| --- | --- |
| [gopher-learn](https://github.com/breskos/gopher-learn) | Tabular data, classic models and online learning |
| [gopher-embed](https://github.com/breskos/gopher-embed) | Text embeddings and search with pretrained transformer encoders |
| **gopher-deep** | Training your own networks on images, sound, time series and texts |

## Platforms

| Platform | State |
| --- | --- |
| macOS, arm64 | all tests; assembly kernels for NEON and the matrix unit of the M4 |
| Linux, arm64 | short tests; assembly kernels for NEON |
| macOS and Linux, amd64 | all tests on macOS through Rosetta, short tests on Linux in emulation; assembly kernels for AVX2 and FMA, not yet run on a real Intel or AMD processor |
| Linux on 32-bit x86, 32-bit ARM and RISC-V | short tests, kernels in Go |
| WebAssembly | short tests, kernels in Go |
| Windows | builds; tests have not run there yet |
| Graphics cards | Apple Metal through the module [`gpu`](docs/gpu.md), which needs Go 1.27 and has dependencies of its own; Vulkan and DirectX 12 build, but have not been tried on a card |

`go build -tags purego` uses the kernels in Go everywhere. [Small devices](docs/small-devices.md) has the details for boards and browsers.

## Stable and safe to update

From v1 on, programs that compile keep compiling, and model files stay readable. [Compatibility](docs/compatibility.md) lists what is guaranteed, the [changelog](CHANGELOG.md) what is new, and the [roadmap](ROADMAP.md) what is planned and what is not, and the [backlog](BACKLOG.md) what is still open or an idea. What nobody has tested yet is in the open, too: [open checks](CHECKS.md).

## Contributing

Bug reports, documentation and code are welcome, see [CONTRIBUTING.md](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md). Report security problems as described in [SECURITY.md](SECURITY.md).

## License

Apache License 2.0, see [LICENSE](LICENSE). The gopher of the logo is based on the Go gopher by Renée French, licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
