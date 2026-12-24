# Roadmap

> **Train and fine-tune small deep learning models in pure Go — no cgo, no GPU, embeddable in any Go service.**

gopher-deep focuses on networks that train on an ordinary CPU in seconds to hours: small CNNs, recurrent networks and small transformers, and on everything a Go service needs around them. Every feature is judged against that focus.

## What there is

| Theme | Contents | Since |
| --- | --- | --- |
| Foundation | Tensors, automatic differentiation, `Fit`, model files | 0.1 |
| Images | Convolutions, CNN, ResNet, MobileNet, U-Net, autoencoder, augmentation | 0.2, 0.9, 0.10 |
| Sequences and texts | GRU, LSTM, convolutions over time, vocabularies and tokenizers | 0.4, 0.9 |
| Transformers | Classification, language models, translation, text generation with memory | 0.5, 0.9 |
| Fine-tuning | Pretrained weights, frozen layers, LoRA, text encoders | 0.6, 1.3 |
| Small devices | Compact files, tests on ARM, RISC-V and WebAssembly | 0.7 |
| Judge and understand | Evaluation, diagnosis, explanations, honest probabilities, search for settings | 0.8, 0.11, 0.12 |
| Speed | All cores, matrix kernels in assembly for arm64 and amd64 | 0.3, 1.1 |
| Operation | HTTP server, model versions, replacing and trying models, corrections | 0.12, 1.2 |
| Models from elsewhere | Reading and writing ONNX, `nn.Graph` for any connections | 0.12, 1.3 |
| Signals and streams | One step at a time, sound, unusual values | 1.4 |
| Many cores | Batches divided into parts, for training and predictions | 1.5 |

The [changelog](CHANGELOG.md) has the details of every step. 1.5.0 is the first published version.

## Next

First, what is written but not yet measured everywhere; [open checks](CHECKS.md) tells how you can help:

- the speed on real Intel and AMD processors
- time and memory on small devices such as a Raspberry Pi
- ResNet-34, ResNet-50 and MobileNet with their published weights
- spoken words of real people

Then, if somebody needs it:

- kernels for AVX-512
- computing with int8. A first prototype was slower than float32, see [small devices](docs/small-devices.md#small-files)
- more ONNX operators that fit the existing layers

Is something missing for your task? Open an [issue](https://github.com/breskos/gopher-deep/issues) and describe the task, not only the feature.

## Design decisions

- **Standard library only.** No dependencies and no cgo. Code shared with gopher-learn and gopher-embed, such as kernels and the safetensors reader, is copied into `internal` instead of imported.
- **float32 in the public API.** Half the memory of float64, twice the values per SIMD instruction and a common format of pretrained weights. Long sums, such as losses and means, are accumulated in float64. The internal operations are generic, so gradient checks can run in float64. There is no public float64 mode.
- **Two levels of API.** A list of layers for common networks, a tape with automatic differentiation for everything else. Both use the same operations.
- **Errors, not panics.** The tape records the first error and `Backward` returns it, so model code needs no error check after every operation.
- **Reproducible.** Anything random takes a seed or a `*rand.Rand`. Results are bit-identical for any number of workers. They may differ in the last digits between CPU architectures and between builds with and without SIMD.
- **Assembly only for matrix kernels.** Every kernel also exists in Go and is tested against it. The `simd` package of Go 1.27 is experimental, needs `GOEXPERIMENT=simd` and is used only where there is no assembly.

## Quality

- Every operation passes a numerical gradient check
- Reference values generated once with PyTorch and checked in as test data; Python is not needed to run the tests
- A precision test trains the same small network in float32 and, internally, in float64 with several seeds and compares the accuracy
- Quality tests train real networks on synthetic data and fail if the result gets worse
- Test coverage of at least 95 % in every package, fuzz tests for every loader

## Looked at and left out

- **Merging batch normalization into convolutions** would save only 1 to 5 % of the time.
- **Signatures of model files** take a few lines with `crypto/ed25519` outside of the library.
- **A single measure of how unusual any input is** would need a method that works for all kinds of data. `serve.Limits` and `detect` cover two common cases.

## Not planned

- **GPU and other accelerators.** Possible without cgo by now, but with large dependencies.
- **Large language models.** Training is out of reach for a CPU.
- **Tabular data and online learning.** See [gopher-learn](https://github.com/breskos/gopher-learn).
- **A complete ONNX runtime.** The operator set is far larger than the scope of this library. `onnx` reads only the part that fits its layers.
