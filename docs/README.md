# Guides

New here? Read [getting started](getting-started.md) first, then the guide for your kind of data. The rest can wait until you need it.

## Start

| Guide | What you learn |
| --- | --- |
| [Getting started](getting-started.md) | A complete first program, step by step, and what to do if it does not learn |
| [Coming from PyTorch](pytorch.md) | The counterpart of every name you know, and how closely the results match |
| [Results](results.md) | Accuracy on real data with confidence intervals, and how gopher-deep was checked against PyTorch, `transformers`, ONNX Runtime and Jinja2 |

## Your data

| Guide | What you learn |
| --- | --- |
| [Data](data.md) | CSV files, sources of your own, finding mistakes in the data, several inputs and outputs |
| [Images](images.md) | Folders of images, augmentation, architectures, a class for every pixel |
| [Find objects](objects.md) | What is where in an image |
| [Sequences](sequences.md) | Forecasts and short texts |
| [Signals and streams](signals.md) | Sensors, sound, unusual values, one step at a time |
| [Similarity and recommendations](similarity.md) | Find similar things, learn without labels, suggest products |
| [Write down speech](speech.md) | Whisper in about 100 languages, or a small network of your own, live or afterwards |
| [Create something new](generate.md) | Images, measurements and rows like those of your data, filling gaps |
| [Volumes and videos](volumes.md) | Scans and films |
| [Graphs](graphs.md) | Things and the links between them: molecules, networks of people |
| [Learning by reward](agents.md) | Games, control, decisions with late consequences |
| [Transformers](transformers.md) | Classify and write texts, turn one sequence into another |
| [Language models](language.md) | Llama, Qwen and others: ask, sort texts without training, adapt, serve |
| [Photos and words](vision.md) | CLIP: search photos with words, sort them into classes you only name |

## Train

| Guide | What you learn |
| --- | --- |
| [Training](training.md) | All settings of `Fit`, losses, checkpoints, predictions |
| [Ready-made networks](pretrained.md) | Networks for photos and texts, loaded by name |
| [Fine-tuning](finetuning.md) | Pretrained networks for photos and texts, frozen layers, LoRA |
| [Experiments](experiments.md) | Search for settings, cross-validation, a log of runs |

## Judge and understand

| Guide | What you learn |
| --- | --- |
| [Evaluation](evaluation.md) | Precision, recall and more, rare classes, honest probabilities, wrong labels |
| [Diagnosis](diagnose.md) | Why a network does not learn, a report as one HTML file |
| [Explanations](explain.md) | Which pixels, words or columns mattered |

## Use

| Guide | What you learn |
| --- | --- |
| [Saving and loading](persist.md) | Model files, embedding them in a program, the format |
| [In production](production.md) | Predictions over HTTP, changing inputs, smaller networks |
| [Safe operation](operation.md) | Replace a model without a break, try it first, go back, learn from corrections |
| [ONNX](onnx.md) | Networks from and for other programs |
| [Small devices](small-devices.md) | ARM boards, RISC-V, WebAssembly, small files |
| [Performance](performance.md) | Measured speed, and what makes it fast |
| [Graphics cards](gpu.md) | Large networks on a card, and when it pays off |
| [Several computers](cluster.md) | Train one network together, continue after a failure |

## Build your own

| Guide | What you learn |
| --- | --- |
| [Layers](layers.md) | All layers, connections of any kind, writing a layer |
| [Automatic differentiation](grad.md) | The tape, all operations, training loops of your own |

## Rely on it

| Document | What you learn |
| --- | --- |
| [Compatibility](compatibility.md) | What later versions keep |
| [Open checks](../CHECKS.md) | What has not been tested yet |
| [Design of the foundation](design/v0.1.md) | Why the packages are divided as they are |

Every exported name is explained on [pkg.go.dev](https://pkg.go.dev/github.com/breskos/gopher-deep), with examples that run.
