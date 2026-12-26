# Roadmap

> **Deep learning in pure Go — no cgo, no dependencies, embeddable in any Go service.**

This document says where gopher-deep stands, what comes next and what is deliberately left out. It is updated with every version. The [changelog](CHANGELOG.md) has the details of every step, and [open checks](CHECKS.md) lists what still needs hardware or data that was not at hand.

**Contents:** [Status](#status) · [First public release](#first-public-release) · [Next versions](#next-versions) · [Later](#later) · [What there is](#what-there-is) · [Design decisions](#design-decisions) · [Quality bar](#quality-bar) · [Left out](#looked-at-and-left-out) · [Not planned](#not-planned) · [Your say](#your-say)

## Status

| | |
| --- | --- |
| Current version | **1.27.0**, the version of the first public release |
| Published | not yet; the repository is private until the release |
| Go | 1.24 or newer; developed with the current Go, and the CI also runs 1.24 |
| Dependencies | none outside the standard library and no cgo; the separate module `gpu` is the exception |
| Platforms | macOS and Linux on arm64 and amd64; 32-bit x86, 32-bit ARM, RISC-V and WebAssembly with the short tests; Windows builds |
| Test coverage | at least 99 % in every package on arm64; 95 % for the kernels on amd64, where other code paths run |
| API | stable from v1: programs that compile keep compiling, model files stay readable, see [compatibility](docs/compatibility.md) |

A discipline counts as covered when it has a guide, an example and a test that compares it with a simple method or a reference implementation.

## First public release

The first release carries the internal version number, currently 1.27.0. Everything in it is built; what remains are checks on machines that were not at hand and the release itself.

| Item | State | Notes |
| --- | --- | --- |
| All features of 1.0 to 1.27 | done | see [what there is](#what-there-is) |
| Coverage of at least 99 %; `go vet`, golangci-lint and the race detector clean | done | `make vet test race lint cover` |
| Published models checked against reference implementations | done | PyTorch, `transformers`, ONNX Runtime and Jinja2, see [results](docs/results.md#correctness) |
| Documentation of every package, guide and example | done | [guides](docs/README.md), [examples](examples/README.md), [pkg.go.dev](https://pkg.go.dev/github.com/breskos/gopher-deep) |
| CI, all jobs green on Go 1.24 and the current Go | open | started only by hand while the repository is private; locally all tests pass with Go 1.24.13 and Go 1.27.4 |
| Tests on Windows | open | it builds; no test has run there yet |
| Speed on a real Intel or AMD processor | open | the AVX2 kernels are correct in emulation; their speed is unknown |
| Tag `v1.27.0` and make the repositories public | open | the steps are in [RELEASING.md](RELEASING.md) |

## Next versions

Every version has one theme and a clear condition for being done.

| Version | Theme | Contents | Done when |
| --- | --- | --- | --- |
| 1.28 | Models that see and speak | Models that answer questions about photos, such as SmolVLM, with their image encoder SigLIP; speech from text | Both checked with published weights against `transformers` |
| 1.29 | More published models, measured exactly | Gemma 3, Phi 3, Mistral and the models with experts compared token by token and score by score with `transformers`, as Qwen2.5, OLMo 2, Granite 3.3 and SmolLM3 already are; ResNet-34, ResNet-50 and MobileNet with their published weights | Listed in the tables of [language models](docs/language.md#checked-with-published-models) and [fine-tuning](docs/finetuning.md) |
| 1.30 | Longer texts | Phi 3 and Phi 4 mini beyond 4096 tokens (longrope), Gemma 2 (capped scores) | Checked with published weights |

Gemma 3 and Phi 3 already run with their published weights and answer sensibly, and the chat templates of 23 published models write the same prompts as Python's Jinja2, character for character. What 1.29 adds is the exact comparison of tokens and scores.

## Later

Planned, not started. The order follows what users need.

- **Large models on several computers:** one model divided among computers when it does not fit into one.
- **ONNX files with dynamic shapes:** files whose shapes are only known when they run.
- **Images as input of language models**, building on 1.28.
- **AVX-512 kernels**, as soon as such a processor is at hand for testing; code that nobody has run does not belong here.
- **The matrix unit of Apple chips on Linux**, once the handling of its registers in signals has been tried there.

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
| Similarity | Search, recommendations, learning without labels, ranges instead of single values | 1.6 |
| Objects | What is where in an image, vision transformers, images and sentences together | 1.7 |
| Speech | Whole sentences, live or afterwards | 1.8 |
| Create | Diffusion, variational autoencoders, two networks against each other | 1.9 |
| Graphs, rewards, volumes | Molecules and networks of people; learning by trying; a third dimension for all image layers | 1.10 |
| Faster predictions | Computing with int8, merged layers | 1.11 |
| Ready-made networks | Loading by name with a checksum, most ONNX operators | 1.12 |
| Graphics cards | Training and predictions, as a module of its own | 1.13 |
| Language models | Llama, Qwen and others with 4 or 8 bits: answers, sorting, adapting, a server | 1.14 |
| Several computers | One training divided among them | 1.15 |
| Building blocks | More activations, `TopK`, `Einsum`, the optimizer Muon | 1.16 |
| More models | Gemma 3, Phi 3, Mixtral and Qwen with experts; ONNX files with 8 bits, filters with gaps | 1.19 |
| Language models in operation | Several users computed together, a draft model that helps a large one, learning from preferences (DPO) | 1.20 |
| Second derivatives | `Tape.Grad`: derivatives that can be derived again, for networks that solve equations | 1.22 |
| Speed in the core | The matrix unit of Apple's M4, attention in tiles | 1.23 |
| Mathematics | Forward derivatives, Jacobian and Hessian matrices, gradients per sample, the Fourier transform with gradients | 1.24 |
| Language models on graphics cards | Weights with 4 and 8 bits and the kept keys on the card | 1.25 |
| Language model server | JSON of a schema, calls of tools, vectors for search, shared beginnings, an 8-bit memory for long conversations | 1.26 |
| Pretrained speech and photos | Whisper, CLIP; Granite, SmolLM3 and OLMo 2; any chat template of a model file run as Jinja; thoughts apart from answers | 1.27 |

Versions 1.17, 1.18 and 1.21 were planned once; their contents moved into other steps. 1.23 showed that 16-bit values and merged steps would not make training on a processor measurably faster, so they were left out; [performance](docs/performance.md#the-matrix-unit-of-apples-m4) has the numbers.

## Design decisions

- **Standard library only.** No dependencies and no cgo. The module `gpu` is the exception, so that nobody else has to load what it needs. Code shared with gopher-learn and gopher-embed, such as kernels and the safetensors reader, is copied into `internal` instead of imported.
- **float32 in the public API.** Half the memory of float64, twice the values per SIMD instruction and the common format of pretrained weights. Long sums, such as losses and means, are accumulated in float64. The internal operations are generic, so gradient checks can run in float64. There is no public float64 mode.
- **Two levels of API.** A list of layers for common networks, a tape with automatic differentiation for everything else. Both use the same operations.
- **Errors, not panics.** The tape records the first error and `Backward` returns it, so model code needs no error check after every operation. Broken or hostile files return errors; they never crash the program.
- **Reproducible.** Anything random takes a seed or a `*rand.Rand`. Results are bit-identical for any number of workers. They may differ in the last digits between processor architectures and between builds with and without SIMD.
- **Assembly only for matrix kernels.** Every kernel also exists in Go and is tested against it. The `simd` package of Go is experimental, needs `GOEXPERIMENT=simd` and is used only where there is no assembly.
- **Nothing in a model file runs.** Weights are read as tensors only; PyTorch files are parsed, never executed, and chat templates run in an interpreter with limits on steps and depth.

## Quality bar

Every version meets these before it counts as done:

- every operation passes a numerical gradient check
- reference values generated once with PyTorch are checked in as test data, so Python is not needed to run the tests
- quality tests train real networks on synthetic data and fail if the result gets worse
- test coverage of at least 99 % in every package (95 % for the kernels on amd64), and fuzz tests for every loader
- `go vet`, golangci-lint and the race detector report nothing
- every new public name is documented, and the guides match the current API

## Looked at and left out

- **Merging batch normalization into convolutions** would save only 1 to 5 % of the time.
- **Signatures of model files** take a few lines with `crypto/ed25519` outside of the library.
- **A single measure of how unusual any input is** would need a method that works for all kinds of data. `serve.Limits` and `detect` cover two common cases.

## Not planned

- **Training large language models from scratch.** That needs far more than one computer.
- **Tabular data and online learning.** See [gopher-learn](https://github.com/breskos/gopher-learn).
- **A complete ONNX runtime.** The operator set is far larger than the scope of this library. `onnx` reads the part that fits its layers.

## Your say

Is something missing for your task? Open an [issue](https://github.com/breskos/gopher-deep/issues) and describe the task, not only the feature. Results from hardware listed in [open checks](CHECKS.md) are especially welcome.
