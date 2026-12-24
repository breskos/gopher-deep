# Roadmap

> **Deep learning in pure Go — no cgo, no dependencies, embeddable in any Go service.**

gopher-deep covers all disciplines of deep learning with networks that an ordinary computer can train in seconds to hours, and everything a Go service needs around them. A discipline counts as covered when it has a guide, an example, and a test that compares it with a simple method.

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
| Similarity | Search, recommendations, learning without labels, ranges instead of single values | 1.6 |
| Objects | What is where in an image, vision transformers, images and sentences together | 1.7 |
| Speech | Whole sentences, live or afterwards | 1.8 |
| Create | Diffusion, variational autoencoders, two networks against each other | 1.9 |
| Graphs | Molecules, networks of people, missing links | 1.10 |
| Rewards | Learning by trying, for games and control | 1.10 |
| Volumes and videos | A third dimension for all image layers | 1.10 |
| Faster predictions | Computing with int8, merged layers | 1.11 |
| Ready-made networks | Loading by name with a checksum, most ONNX operators | 1.12 |
| Many cores | Batches divided into parts, for training and predictions | 1.5 |
| Graphics cards | Training and predictions, as a module of its own | 1.13 |
| Language models | Llama, Qwen and others with 4 or 8 bits: answers, sorting, adapting, a server | 1.14 |
| Several computers | One training divided among them | 1.15 |
| Building blocks | More activations, `TopK`, `Einsum`, the optimizer Muon | 1.16 |
| More models | Gemma 3, Phi 3, Mixtral and Qwen with experts; ONNX files with 8 bits, `TopK`, filters with gaps for images | 1.19 |
| Language models in operation | Several users computed together, a small model that helps a large one, learning from preferences (DPO) | 1.20 |
| Second derivatives | `Tape.Grad`: derivatives as values that can be derived again, for networks that solve equations | 1.22 |

The [changelog](CHANGELOG.md) has the details of every step. Nothing is published yet.

## Next

All planned disciplines are there. The next steps make them faster, more complete and proven with published models, in this order. Versions 1.17, 1.18 and 1.21 were planned once and their contents moved into the steps below.

| Version | Theme | Contents | Done when |
| --- | --- | --- | --- |
| 1.23 | Speed in the core | Measured first: training and predictions of ResNet-18, a transformer and a language model. Then steps merged by themselves (functions after products, normalization with what follows), attention in tiles that need little memory, values with 16 bits for training and predictions | ResNet-18 and the transformer train measurably faster and as exactly as before |
| 1.24 | Mathematics | Derivatives forward, Jacobian and Hessian matrices, functions applied to every sample with its own gradient, complex numbers, the FFT, all with gradients | Each result agrees with numerical derivatives; an example filters a signal with the FFT |
| 1.25 | Language models on Apple graphics cards | Weights with 4 and 8 bits computed with Metal | The card of an M4 writes faster than its processor |
| 1.26 | Language model server | Answers that follow a JSON schema, calls of tools, a service for embeddings, beginnings shared by several users, a memory of 8 bits for long conversations | Programs for the OpenAI API use these functions unchanged |
| 1.27 | More kinds of models | Speech recognition, search of images by text, models that read images and text, speech from text, more architectures of language models | Checked with published weights and real photos and recordings |
| later | Large models on several computers | One model divided among computers when it does not fit into one; ONNX files whose shapes are only known when they run | Planned, not started |

Some things are written but not yet measured everywhere; [open checks](CHECKS.md) tells how you can help:

- the speed on real Intel and AMD processors, and kernels for AVX-512, which need one for testing
- time and memory on small devices such as a Raspberry Pi
- ResNet-34, ResNet-50 and MobileNet with their published weights
- spoken words of real people

Is something missing for your task? Open an [issue](https://github.com/breskos/gopher-deep/issues) and describe the task, not only the feature.

## Design decisions

- **Standard library only.** No dependencies and no cgo. The module `gpu` is the exception, so that nobody else has to load what it needs. Code shared with gopher-learn and gopher-embed, such as kernels and the safetensors reader, is copied into `internal` instead of imported.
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

- **Training large language models from scratch.** That needs far more than one computer.
- **Tabular data and online learning.** See [gopher-learn](https://github.com/breskos/gopher-learn).
- **A complete ONNX runtime.** The operator set is far larger than the scope of this library. `onnx` reads only the part that fits its layers.
