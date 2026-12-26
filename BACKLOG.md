# Backlog

Everything that is open, but not yet a fixed part of the [roadmap](ROADMAP.md): work that is ready to be done, findings that need refinement, and ideas. The roadmap says what will be built and in which version; this file collects what might go there.

**Contents:** [How it works](#how-it-works) · [Before the first release](#before-the-first-release) · [Ready](#ready) · [Needs refinement](#needs-refinement) · [Ideas](#ideas) · [Done](#done)

## How it works

| State | Meaning |
| --- | --- |
| **Ready** | Clear what to do and when it is done. Can be picked up or put into a version of the roadmap. |
| **Refinement** | Worth doing, but a question is open: what exactly, how, or whether it pays off. |
| **Idea** | Not decided yet. Collected so that it is not lost. |

Every entry has an ID that stays the same, the reason, what it needs and when it is done. An entry that is taken into the roadmap names its version; one that is finished moves to [Done](#done) and its result into the guides. How to run the open checks is described in [CHECKS.md](CHECKS.md).

Needs: **hardware** that was not at hand, a **download** of published files, a **decision** of the maintainer, or nothing but time.

## Before the first release

These belong to the [release checklist](ROADMAP.md#first-public-release) and the steps in [RELEASING.md](RELEASING.md).

| ID | Entry | Why | Needs | Done when |
| --- | --- | --- | --- | --- |
| R-1 | Run CI once by hand | It is only started by hand while the repository is private | time, costs CI minutes | every job is green on Go 1.24 and the current Go |
| R-2 | Tests on Windows | It builds, but no test ran there | hardware | `go test ./...` passes, or the failures are fixed |
| R-3 | Speed on a real Intel or AMD processor | The AVX2 kernels are correct in emulation; their speed is unknown | hardware | the numbers are in [performance](docs/performance.md) |
| R-4 | Make `gopher-deep-data` public with the release | Five guides link to it, and repeating the results starts with cloning it | decision | the links work without a login |
| R-5 | Rewrite the notes on the private state | README status, roadmap status, CHECKS, changelog note and CONTRIBUTING describe the private repository | release | step 4 of "Only once" in [RELEASING.md](RELEASING.md) is done |

## Ready

### Checks with published weights

| ID | Entry | Why | Needs | Done when |
| --- | --- | --- | --- | --- |
| C-1 | Classify the reviews with Meta's Llama-3.1-8B-Instruct | The measurement in [language models](docs/language.md) used Dolphin 3.0, a community fine-tune, and stopped after 300 texts for lack of memory (see Q-1 in [Done](#done)) | download, about 5 GB | the result of the official model is in the guide, on all 593 reviews, run with `GOMEMLIMIT` |
| C-2 | Load the published weights of ResNet-34, ResNet-50, MobileNet and EfficientNet | `hub` offers them, but only ResNet-18 was loaded and compared | download, about 220 MB | the classes of a few photos agree with torchvision or timm; planned for [1.29](ROADMAP.md#next-versions) |
| C-3 | Compare Gemma 3 and Phi 3 score by score with `transformers` | They answer sensibly, but only the four other models were compared exactly | download of `torch`, `transformers`, `tokenizers`, about 100 MB | listed in [language models](docs/language.md#checked-with-published-models); planned for [1.29](ROADMAP.md#next-versions) |
| C-4 | Mistral and models with experts with published weights | Tested only with small files made for the tests | download; Qwen3-30B-A3B needs about 17 GB of memory | compared as in C-3 |
| C-5 | Quantized ONNX operators and `TopK` against ONNX Runtime | Checked only against computations that follow the specification | Python with `onnxruntime` | `onnx/testdata/operators.py` has run and its values are part of the tests |
| C-6 | Measure CIFAR-10 and the text encoder again with 1.27 | [Results](docs/results.md) shows them from version 1.4 | about an hour of computing | the rows carry the current version |

### Quality

| ID | Entry | Why | Needs | Done when |
| --- | --- | --- | --- | --- |
| Q-2 | One run for all numbers of a network | ResNet-18 and MobileNet show slightly different numbers on [performance](docs/performance.md) and [graphics cards](docs/gpu.md), because they come from separate runs | time | the pages share one measurement, or each says which run it is |
| Q-3 | Explain the two training speeds of transformers | [Graphics cards](docs/gpu.md) gives `LanguageModel` 200 samples/s (25,600 tokens/s), [performance](docs/performance.md) 15,500 to 16,800 tokens/s for the same size | time | the pages say why they differ, or agree |
| Q-4 | The digit networks of [small devices](docs/small-devices.md) | They reach 98.7 % there and 100 % in [results](docs/results.md) | time | both come from the same run |
| Q-5 | Open TensorBoard files in TensorBoard | The tests check the format, but not with the program itself | Python with `tensorboard` | a test or a documented check opens a file of `experiments` |
| Q-6 | Coverage badge with a source | The badge in the README is static and links to CHECKS | R-1 | the badge links to the CI run or a coverage report |
| Q-7 | Links to compare versions in the changelog | Usual for a changelog, possible only after the first tag | release | every version heading links to its changes on GitHub |
| Q-8 | Seeds of the worlds in the guide for agents | The example seeds every world from a random number, so two runs differ | time | the example shows repeatable seeds, for example from a counter |
| Q-9 | The matrix unit for single predictions | With gopher-deep 1.27, a prediction of the GRU for bike demand takes 156 µs with assembly and 39 µs without (36 µs with 1.5). `smeWorth` decides by `k` and `n` only, so the matrix unit also computes products of one row, where switching it on and holding back signals costs more than it saves. Using the rows too must keep the results the same for any number of workers | time | small products of one sample are at least as fast as without assembly, and the results stay bit for bit the same for any number of workers |

## Needs refinement

| ID | Entry | Open question | Needs |
| --- | --- | --- | --- |
| F-1 | Version of the module `gpu` | It is tagged `gpu/v0.Y.Z` while the packages it builds on are below v1. When it moves to v1, and whether it keeps the minor number of the library | decision |
| F-2 | The development log on [performance](docs/performance.md) | The tables "without and with the matrix unit" and "two ideas left out" explain decisions, but read like a log. Keep them there, or move them to the changelog | decision |
| F-3 | Reply time for security reports | SECURITY.md promises an answer within a week. Whether that holds once the repository is public | decision |
| F-4 | Day of `serve` | One minute with 1.1 million requests went well. How long a run must be, and on which machine, to call it proven | hardware, time |
| F-5 | Cards of NVIDIA, AMD and Intel | Vulkan and DirectX build, but were never tried on a card. Whether to wait for users or rent a machine | hardware, decision |
| F-6 | Spoken words of real people | The example `words` was tried with artificial words and computer voices. Which public data set to use, with speakers kept apart in training and test | download |
| F-7 | Weights outside the memory that Go manages | Go lets a program grow to about twice what it keeps, and the weights are most of that. Reading GGUF files with `mmap` would keep them out, so a model of 5 GB would need about 5 GB, and the system could share them between programs. Open: the way on Windows and WebAssembly, and whether the packed form of the weights can stay as it is in the file | time, decision |

## Ideas

Moved here from the roadmap, because they are not planned for a version yet. The order follows what users need.

| ID | Idea | Why | Depends on |
| --- | --- | --- | --- |
| I-1 | Large models on several computers | One model divided among computers when it does not fit into one | [cluster](docs/cluster.md) |
| I-2 | ONNX files with dynamic shapes | Files whose shapes are only known when they run | |
| I-3 | Images as input of language models | Follows from the image encoder of 1.28 | [1.28](ROADMAP.md#next-versions) |
| I-4 | AVX-512 kernels | Tiles of 8×16 values and `VPDPBUSD`, faster on recent Intel and AMD processors | a processor with AVX-512 for testing; code that nobody has run does not belong here |
| I-5 | The matrix unit of Apple chips on Linux | Used on macOS only, because the handling of its registers in signals was not tried on Linux | hardware |
| I-6 | Other chips with a matrix unit | M4 Pro, Max and later chips have it too; measured only on the M4 | hardware |
| I-7 | Small devices | No Raspberry Pi or similar was at hand to measure | hardware |
| I-8 | Several computers on a real network | Tried only with programs on one Mac; the speed of real networks and mixed teams of arm64 and amd64 are open | hardware |

## Done

Results of finished entries go into the guides and the [changelog](CHANGELOG.md).

| ID | Entry | Result |
| --- | --- | --- |
| Q-1 | Memory of `Choose` over many texts | No leak: with 4- and 8-bit weights, the memory stayed flat over 5,000 calls. Two causes: every call of `Model.Choose` built a new session, whose working memory for a model of 8 billion weights is in the order of gigabytes, and Go frees memory only once it has grown to about twice what it keeps, the weights included. The methods of `Model` now reuse their sessions (about 30 times less allocated per call, the same answers), and the guide explains `GOMEMLIMIT`, which kept a test with 300 MB of weights at 334 MB instead of 596 MB. Keeping the weights out of the memory of Go is F-7 |
