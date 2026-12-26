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
| **Cards of NVIDIA, AMD and Intel** | Only the card of an Apple M4 was at hand, and a software implementation of WebGPU | `cd gpu && go test . && go test -run='^$' -bench=.` on Linux with Vulkan or on Windows |
| **Several computers on a real network** | Two and three programs on one Mac were tried, also one that was killed; the speed of real networks and mixed teams of arm64 and amd64 are open | `go run ./examples/cluster` on both, once with `-compress`, and compare with the time of one alone |
| **AVX-512** | There are no kernels for it: no computer at hand can run them, and code that nobody has run does not belong here | On such a processor, write tiles of 8×16 values for `matmul_amd64.s` and `VPDPBUSD` for `int8_amd64.s`, and run the tests |
| **Small devices** | No Raspberry Pi or similar was at hand | [Measure your device](docs/small-devices.md#measure-your-device) |
| **Weights of ResNet-34, ResNet-50 and MobileNet** | Their structure and names are tested, their published files (87, 102 and 14 MB) were never loaded. ResNet-18 was | Load them as in [docs/finetuning.md](docs/finetuning.md) and compare the classes of a few photos |
| **Spoken words of real people** | The example `words` was tried with artificial words and with computer voices | A public collection of spoken words, one folder per word, with speakers in the test that are not in the training |
| **Language models on graphics cards** | Measured with random weights on the card of an Apple M4; Linux and Windows cards were not tried | `cd gpu && go run ./examples/write model.gguf "a question"` with a published model |
| **Published language models** | Seven were run: Dolphin 3.0 (a community fine-tune of Llama 3.1 8B), Gemma 3 1B and Phi-3-mini with sensible answers, and Qwen2.5-0.5B, OLMo 2 1B, Granite 3.3 2B and SmolLM3 3B compared with `transformers` score by score. Gemma 3 and Phi 3 still need that exact comparison (planned for 1.29), and other Qwen models, SmolLM, Mistral, TinyLlama and the models with experts are only tested with small files made for the tests, as are adapting and `Prefer`. The gain of a draft model and of several users was measured with random weights | `go run ./examples/language chat model.gguf`, once with a small `draft.gguf` of the same family, and `classify` with a table of your own; for scores, the steps in [language models](docs/language.md#checked-with-published-models) |
| **ONNX files of current tools** | Read were the test models of ONNX and files made for the tests. Quantized files and `TopK` were only checked against computations that follow the ONNX specification, not yet with ONNX Runtime; `onnx/testdata/operators.py` has their cases for it | Export networks with the current version of the program you use and compare the results |
| **Other chips with a matrix unit** | Only the M4 was at hand. The M4 Pro and Max and later chips have it too; on Linux it stays unused, because the handling of its registers in signals was not tried there | `go test ./internal/kernels -run SME` and `go test -run='^$' -bench=Train ./models` on such a Mac |
| **A day of `serve`** | One minute with 1.1 million requests and 988 replaced models went well: no failed request, 3 MB of memory throughout | The same for a day, on the machine that will run it |

## Done, and how to repeat it

| Check | Result | How |
| --- | --- | --- |
| Exported ONNX files | same results as ONNX Runtime 1.19.2 | `go test ./onnx -run 'Export\|Operators' -args -keep DIR`, then `onnx/testdata/runtime.py DIR` |
| Text encoder with published weights | multilingual-e5-small: 47 texts with the same tokens, largest difference of the vectors 2.3e-7 | `go test ./persist -run RealEncoder -v -args -encoder DIR -reference DIR` |
| ResNet-18 with ImageNet weights | [docs/pytorch.md](docs/pytorch.md) | [docs/finetuning.md](docs/finetuning.md) |
| Linux | short tests pass on arm64, and emulated on amd64, ARM with 32 bits and RISC-V | `GOOS=linux go test -c`, run in a container |
| Coverage | every package at least 99 % on arm64; the kernels at least 95 % on amd64 | `make cover` |
| CLIP with published weights | `openai/clip-vit-base-patch32` from `pytorch_model.bin`: vectors of 39 texts and 43 photos agree with the `transformers` package of Python to a cosine of 1.00000, the same best class for all 43 photos | `go run ./examples/photowords classify DIR photo.jpg "a cat" "a dog"`, and the same photos and texts with `CLIPModel.get_image_features` and `get_text_features` |
| Whisper with published weights | `openai/whisper-base`: seven recordings in English, German and French, up to 34 seconds, at 16 and 22 kHz, gave the same texts and translations as `transformers`, word for word, and the right language | `go run ./examples/whisper DIR talk.wav`, and the same file with `WhisperForConditionalGeneration.generate` |
| Published language models | Qwen2.5-0.5B, OLMo 2 1B, Granite 3.3 2B and SmolLM3 3B, from GGUF files with 8 and 4 bits: the prompts of 7 conversations character for character as the template of the file, the tokens of 17 texts the same, the best next token the same at 2295 of 2343 positions and 23 of 28 greedy answers the same word for word as `transformers` with the same weights in 32 bits; the others part where two tokens are nearly equal. See [docs/language.md](docs/language.md#checked-with-published-models) | `go run ./internal/cmd/dequant`, `go test ./language -run Published` and `language/testdata/reference.py`, as there |
| Language model server with real programs | Qwen2.5-0.5B-Instruct in 8 bits, and OLMo 2, Granite 3.3 and SmolLM3 in 4 bits, with the `openai` package of Python: chat, stream, a call of a tool with its result, `json_object`, `json_schema`, `max_tokens`, `stop`, `/v1/embeddings` with `dimensions` and a refused unknown model all as expected, except that OLMo 2 repeated the result of a tool instead of answering from it; the thoughts of SmolLM3 as `reasoning_content`. `seed` repeats an answer only if the conversation is read the same way, and the vectors of models for chat are rough; the table per model is in [docs/language.md](docs/language.md#checked-with-published-models) | Serve a model with `go run ./examples/language serve model.gguf` and point a program for the OpenAI API at `localhost:8080/v1` |
| Chat templates run as Jinja | the templates of 23 published models, among them Gemma 3, Phi 3 and 4, Llama 3.1, Qwen3, DeepSeek-R1, Mistral Small 3.1, SmolLM3 and gpt-oss, with 14 conversations each: all 322 prompts and refusals the same as Jinja2 3.1.6, set up as `transformers` does | put `tokenizer_config.json` (and `chat_template.jinja`, if there is one) of each model as `NAME.json` and `NAME.chat_template.jinja` into a folder `DL`, choose an absolute path `WORK`; in `internal/jinja/testdata/compare`: `python3 -I prepare.py DL WORK/t`, `python3 -I reference.py WORK/t cases.json WORK/ref.json` (needs `pip install jinja2`), `JINJA_COMPARE=WORK go test ./internal/jinja -run Compare`, `python3 -I compare.py WORK` |
