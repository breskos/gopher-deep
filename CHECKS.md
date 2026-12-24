# Open checks

What nobody has checked yet, and how to do it. If you have the hardware or the data for one of them, your result is welcome as an [issue](https://github.com/breskos/gopher-deep/issues). Remove an entry when it is done and write the result into the guide.

## Before the first release

| Check | Why it is open | How |
| --- | --- | --- |
| **CI** | It last ran for v0.7 and is only started by hand for now | Start the workflow "CI" by hand. Every job must be green, on Go 1.24 and the current version |
| **Real Intel or AMD processor** | The kernels for AVX2 were only tested in an emulation on a Mac; correct there, but the speed is unknown | `go test ./...` and `go test -run='^$' -bench=. ./internal/kernels ./models`, once more with `-tags purego`, and compare |
| **Windows** | It builds, but no test ever ran there. Replacing model files and the terminal output can behave differently | `go test ./...` on a Windows computer. The CI covers only Linux |

## Later

| Check | Why it is open | How |
| --- | --- | --- |
| **Cards of NVIDIA, AMD and Intel** | Only the card of an Apple M4 was at hand, and a program that behaves like a card | `cd gpu && go test . && go test -run='^$' -bench=.` on Linux with Vulkan or on Windows |
| **Several computers with a cable between them** | Two and three programs on one Mac were tried, also one that was killed; the speed of real networks and teams of arm64 and amd64 are open | `go run ./examples/cluster` on both, once with `-compress`, and compare with the time of one alone |
| **AVX-512** | There are no kernels for it: no computer at hand can run them, and code that nobody has run does not belong here | On such a processor, write tiles of 8×16 values for `matmul_amd64.s` and `VPDPBUSD` for `int8_amd64.s`, and run the tests |
| **Small devices** | No Raspberry Pi or similar was at hand | [Measure your device](docs/small-devices.md#measure-your-device) |
| **Weights of ResNet-34, ResNet-50 and MobileNet** | Their structure and names are tested, their published files (87, 102 and 14 MB) were never loaded. ResNet-18 was | Load them as in [docs/finetuning.md](docs/finetuning.md) and compare the classes of a few photos |
| **Spoken words of real people** | The example `words` was tried with artificial words and with computer voices | A public collection of spoken words, one folder per word, with speakers in the test that are not in the training |
| **Language models on graphics cards** | Measured with random weights on the card of an Apple M4; Linux and Windows cards were not tried | `cd gpu && go run ./examples/write model.gguf "a question"` with a published model |
| **Published language models** | One was run: Dolphin 3.0 Llama 3.1 with 8 billion weights and 4 bits. Qwen, Gemma 3, Phi 3, SmolLM, SmolLM3, Mistral, TinyLlama, Granite, OLMo 2 and the models with experts are only tested with small files made for the tests, and adapting and `Prefer` only with those. The gain of a draft model and of several users was measured with random weights | `go run ./examples/language chat model.gguf`, once with a small `draft.gguf` of the same family, and `classify` with a table of your own |
| **ONNX files of current tools** | Read were the test models of ONNX and files made for the tests. Quantized files and `TopK` were only compared with computations of the tests; `onnx/testdata/operators.py` has their cases for ONNX Runtime | Export networks with the current version of the program you use and compare the results |
| **Other chips with a matrix unit** | Only the M4 was at hand. The M4 Pro and Max and later chips have it too; on Linux it stays unused, because the handling of its registers in signals was not tried there | `go test ./internal/kernels -run SME` and `go test -run='^$' -bench=Train ./models` on such a Mac |
| **Language model server with real programs** | JSON answers, calls of tools, vectors and the shared beginnings were tested with small models with random weights and with requests written by hand. Whether a published model calls tools well, and whether programs for the OpenAI API work unchanged, is open | Load Qwen2.5-0.5B-Instruct (GGUF, about 530 MB), serve it with `go run ./examples/language serve model.gguf`, and run a program with the `openai` package of Python against it: a chat, a stream, a call of a tool with its result, `response_format` and `/v1/embeddings` |
| **CLIP with published weights** | `vision` was compared with a slow reference implementation on a small model with random weights, and its tokenizer with the rules of CLIP written by hand. No published model was loaded | Load `openai/clip-vit-base-patch32` (about 600 MB) and sort a few photos with `go run ./examples/photowords classify`; compare the vectors with those of the `transformers` package of Python for the same photo and sentence |
| **Whisper with published weights** | `speech` was compared with a slow reference implementation on a small model with random weights: the log-mel spectrogram, the encoder, the decoder and the greedy choice of tokens. No published model was loaded and no real speech heard | Load `openai/whisper-base` (about 290 MB) and transcribe a few recordings in two languages with `go run ./examples/whisper`; compare the text and the log-mel spectrogram with those of the `transformers` package of Python |
| **A day of `serve`** | One minute with 1.1 million requests and 988 replaced models went well: no failed request, 3 MB of memory throughout | The same for a day, on the machine that will run it |

## Done, and how to repeat it

| Check | Result | How |
| --- | --- | --- |
| Exported ONNX files | same results as ONNX Runtime 1.19.2 | `go test ./onnx -run 'Export\|Operators' -args -keep DIR`, then `onnx/testdata/runtime.py DIR` |
| Text encoder with published weights | multilingual-e5-small: 47 texts with the same tokens, largest difference of the vectors 2.3e-7 | `go test ./persist -run RealEncoder -v -args -encoder DIR -reference DIR` |
| ResNet-18 with ImageNet weights | [docs/pytorch.md](docs/pytorch.md) | [docs/finetuning.md](docs/finetuning.md) |
| Linux | short tests pass on arm64, and emulated on amd64, ARM with 32 bits and RISC-V | `GOOS=linux go test -c`, run in a container |
| Coverage | every package at least 95 % | `make cover` |
