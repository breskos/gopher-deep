# Roadmap

> **Train and fine-tune small deep learning models in pure Go — no cgo, no GPU, embeddable in any Go service.**

gopher-deep does not try to compete with PyTorch or GoMLX on large models. It focuses on networks that train on an ordinary CPU in minutes to hours: small CNNs, recurrent networks and small transformers. Every feature below is judged against that focus.

Until v1.0.0 minor versions may change the API; every breaking change is listed in the changelog with migration notes. Patch versions never break the API.

## Overview

| Version | Theme | Status |
| --- | --- | --- |
| v0.1.0 | Foundation | implemented |
| v0.2.0 | Images | implemented |
| v0.3.0 | Performance | implemented |
| v0.4.0 | Sequences | implemented |
| v0.5.0 | Attention and transformers | implemented |
| v0.6.0 | Fine-tuning | implemented |
| v0.7.0 | Small devices | implemented |
| v0.8.0 | Evaluation and diagnosis | implemented |
| v0.9.0 | Layers, transformers and architectures | implemented |
| v0.10.0 | Data | implemented |
| v0.11.0 | Explanations and reliability | implemented |
| v0.12.0 | Experiments and operation | implemented |
| v1.0.0 | Stable API | implemented, not released |
| v1.1.0 | Speed | in progress |
| v1.2.0 | Safe operation | planned |
| v1.3.0 | Models from elsewhere | proposed |
| v1.4.0 | Signals and streams | proposed |

"Proposed" means that the order and content are not decided yet.

## Design decisions

- **Standard library only.** No dependencies and no cgo. Code shared with gopher-learn and gopher-embed, such as kernels and the safetensors reader, is copied into `internal` instead of imported.
- **float32 in the public API.** Half the memory of float64, twice the values per SIMD instruction and a common format of pretrained weights. Long sums, such as losses and means, are accumulated in float64. The internal operations are generic, so gradient checks can run in float64. There is no public float64 mode.
- **Two levels of API.** A list of layers for common networks, a tape with automatic differentiation for everything else. Both use the same operations.
- **Errors, not panics.** The tape records the first error and `Backward` returns it, so model code needs no error check after every operation.
- **Reproducible.** Anything random takes a seed or a `*rand.Rand`. Results are bit-identical for any number of workers. They may differ in the last digits between CPU architectures and between builds with and without SIMD.
- **SIMD is optional.** The `simd` package of Go 1.27 is experimental and needs `GOEXPERIMENT=simd`. Plain Go stays the default and is always tested.

### Compute budget

First measurement of a 256 × 256 float32 matrix multiplication on an Apple M4, with prototype kernels:

| | 1 goroutine | 8 goroutines |
| --- | ---: | ---: |
| Plain Go | 16 GFLOPS | 52 GFLOPS |
| Go 1.27 with `GOEXPERIMENT=simd` | 46 GFLOPS | 112 to 127 GFLOPS |

These are peak values of a single operation, not training speed. They set the scope: small networks are practical, while ResNet-18 on ImageNet would take more than a day per epoch.

## v0.1.0 — Foundation

Details and work packages: [design of v0.1.0](docs/design/v0.1.md).

- `tensor`: shapes and data
- `grad`: tape, element-wise operations, broadcasting, reductions, matrix multiplication, backward pass
- `data`: the data set interface and in-memory data
- `nn`: dense layers, activations, dropout, cross-entropy and mean squared error, SGD and Adam
- `nn.Fit` with validation data, early stopping, learning-rate schedules and callbacks, close to gopher-learn
- `persist`: versioned model files in the safetensors format, validated and fuzz-tested
- CI, contributing guide, changelog and runnable examples

## v0.2.0 — Images

- 2D convolution, max and average pooling, batch normalization, residual blocks
- `data`: image folders, the MNIST file format, shuffled batches, flips, crops and normalization
- `models`: a small CNN and a small ResNet
- Example: digits, generated or from MNIST

## v0.3.0 — Performance

- Parallel training on all cores
- Blocked matrix multiplication and convolution kernels, optional SIMD kernels
- Memory reuse in training, allocation-free `Predictor`
- Benchmarks in CI with regression alerts, published training times

## v0.4.0 — Sequences

- Embedding, GRU, LSTM and 1D convolution, sequences of different lengths
- `data`: windows over time series, text as characters or tokens
- Examples: time series forecasting and text classification

## v0.5.0 — Attention and transformers

- Multi-head attention, layer normalization, positional encodings, GELU, AdamW with warm-up
- `models`: a small transformer encoder and a small character-level language model
- Example: a tiny text generator trained on a laptop

## v0.6.0 — Fine-tuning

- Load pretrained safetensors files, including float16 and bfloat16 weights (converted to float32 for computing) — implemented
- Freeze layers, a learning rate per parameter, LoRA — implemented
- Example: adapt a pretrained network to a small data set — implemented
- `models.ResNet18` with public ImageNet weights — implemented
- Accuracy on a real data set — measured, see [docs/finetuning.md](docs/finetuning.md)
- Comparison of its outputs and gradients with PyTorch — see [docs/pytorch.md](docs/pytorch.md)

## v0.7.0 — Small devices

- Compact model files with int8 weights, almost four times smaller
- Tests on ARM, RISC-V and WebAssembly in CI
- Example: a program with an embedded network
- Not planned for now: computing with int8. A prototype in plain Go was slower than float32; see [small devices](docs/small-devices.md).

## v0.8.0 — Evaluation and diagnosis

- `evaluation`: confusion matrix, precision, recall, F1, AUC, top-k, errors of a regression, several labels per sample, worst samples
- `diagnose`: a look inside every layer, findings in words, a training report as HTML
- Metrics, checkpoints, gradient accumulation, averaged weights and progress in `Fit`
- More losses, optimizers and schedules, and a search for the learning rate

## v0.9.0 — Layers, transformers and architectures

- Group normalization, grouped and transposed convolution, bidirectional GRU and LSTM, blocks with several branches
- Padding masks, rotary positions, attention between two sequences
- Text generation that remembers earlier tokens, with top-k, top-p and stop tokens
- Subword tokenizers, learned or read from the Hugging Face hub
- ResNet-34 and -50, MobileNet, U-Net, autoencoder, translator, masked language model

## v0.10.0 — Data

- Cropping, rotation, colors, MixUp and CutMix for images
- Parallel loading, CSV files, data that does not fit into memory
- Several inputs and several outputs

## v0.11.0 — Explanations and reliability

- `explain`: which pixels, words or columns mattered; features, projections and similarity
- Calibrated probabilities, uncertainty, thresholds, wrong labels
- Analysis of a data set before the training

## v0.12.0 — Experiments and operation

- Time and memory per layer
- `tune`: search for settings, cross-validation, comparison of runs, export for TensorBoard
- `serve`: predictions over HTTP in batches, warning when the data changes
- Pruning and distillation, export to ONNX

## v1.0.0 — Stable API

- Review of the whole API; names, arguments and errors are consistent
- Guarantees for programs and model files, checked by tests; see [compatibility](docs/compatibility.md)
- Complete documentation and guides
- Use cases on real data in [gopher-deep-data](https://github.com/breskos/gopher-deep-data)
- First release: a public repository and the tag v1.0.0, see [RELEASING.md](RELEASING.md) — open

Before the tag:

- A CI run with all checks on the merged code: linter, emulated ARM and RISC-V, SIMD
- Exported files computed with ONNX Runtime and compared
- Accuracy on CIFAR-10, a public benchmark that others can compare with

## Direction after v1.0

**Train, ship, watch and retrain in one Go program.** A Go service needs more than a trained network: predictions that are fast enough, a new model without a restart, a warning when it gets worse, and a way back.

## v1.1.0 — Speed

*Next.* Large matrices are the weak spot. Plain Go is close to its limit, see [performance](docs/performance.md).

- **An assembly kernel.** It needs no cgo and no dependencies, but the library would no longer be written purely in Go.
  - **Measured:** a prototype of 76 lines for arm64, in a build with `GOEXPERIMENT=simd` on an Apple M4, reduced the prediction of ResNet-18 from 167 to 62 ms and a training step of a transformer on one core from 40 to 22 ms.
  - **Variants:** one per instruction set, not per processor model or number of cores. Expected are two: arm64 with NEON and amd64 with AVX2 and FMA. AVX-512 would be an optional third. All other platforms keep the Go kernel.
  - **Open:** the gain on Intel and AMD, the gain without `GOEXPERIMENT=simd`, detecting AVX2 at run time without a dependency, and whether the `simd` package of Go makes the kernel unnecessary.
  - **Condition:** the Go kernel stays as fallback and reference, every variant is tested against it, and results stay bit-identical for any number of workers.
- **A network prepared for predictions.** Batch normalization merged into the convolution before it, weights packed once, memory planned in advance.
- **Computing with int8** in the same kernel, if it is faster than float32 there.

## v1.2.0 — Safe operation

*Planned.* A model in production changes and fails like any other software. It should be as easy to control.

- **Replace a model while the server runs.** A new version is loaded, tested and swapped in without losing a request; one call goes back to the last one.
- **A model file that tests itself.** It carries a few samples with the expected outputs. Loading compares them and refuses a model that computes something else on this machine.
- **Origin and integrity.** Checksum, version, date, a fingerprint of the training data and the measured quality in the file; optional signature with Ed25519 from the standard library.
- **Try before you switch.** A second model answers the same requests without its answers being used, with a report of where the two differ. Then a share of the requests for the new one.
- **Reject strange inputs.** Limits per value learned from the training data, and a measure of how unlike the training data an input is.
- **Look inside.** `log/slog`, latency as a histogram in `/metrics`, separate endpoints for "alive" and "ready", an orderly shutdown.
- **Learn from corrections.** Store predictions with the right answer that arrives later, measure the live accuracy, and train a candidate that replaces the model only if it is better on held-out data.

## v1.3.0 — Models from elsewhere

*Proposed.* Today, weights can be loaded only if the architecture exists in gopher-deep.

- **Read ONNX files** with the operators that the layers of gopher-deep already have: convolutional networks, recurrent networks and small transformers. Anything else is refused with the name of the operator.
- **Fine-tune them** like networks of your own.
- **More small pretrained networks** with tested weights: ResNet-34 and -50, MobileNet, a small text encoder together with [gopher-embed](https://github.com/breskos/gopher-embed).

## v1.4.0 — Signals and streams

*Proposed.* Sensors and sound arrive value by value, often on small devices.

- **Predict step by step:** `GRU`, `LSTM` and causal convolutions that keep their state between calls instead of computing the whole window again.
- **Sound:** WAV files, spectrograms and mel filters, an example that recognizes spoken words.
- **Unusual signals:** an autoencoder with a threshold from the training data as a ready-made detector.
- **Measured on real small devices,** such as a Raspberry Pi.

## Quality

- Every operation passes a numerical gradient check
- Reference values generated once with PyTorch and checked in as test data; Python is not needed to run the tests
- A precision test trains the same small network in float32 and, internally, in float64 with several seeds and compares the accuracy
- Quality tests train real networks on synthetic data and fail if the result gets worse
- Test coverage of at least 90 %, fuzz tests for every loader

## Not planned

- **GPU and other accelerators.** Possible without cgo by now, but with large dependencies.
- **Large language models.** Training is out of reach for a CPU.
- **Tabular data and online learning.** See [gopher-learn](https://github.com/breskos/gopher-learn).
- **A complete ONNX runtime.** The operator set is far larger than the scope of this library. v1.3.0 proposes only the part that fits its layers.
