# Changelog

All notable changes to this project are documented in this file.

1.27.0 is the first public release. The versions below it are steps of the development and were never tagged; 1.17, 1.18 and 1.21 were skipped, their contents moved into other steps. The first release contains them all.

## Unreleased

## 1.27.0 (2026-12-27)

Pretrained models of photos, words and speech, and more language models. CLIP and Whisper were checked with published weights: their results agree with the reference implementation, see [checks](CHECKS.md). So do Qwen2.5, OLMo 2, Granite 3.3 and SmolLM3 from published GGUF files, and the server for language models with the official `openai` package of Python. Chat templates of model files run in a Jinja interpreter that writes the same prompts as Python's Jinja2 for 23 published models, and Gemma 3 and Phi 3 chat from their published files.

### Added
- package `vision`: CLIP models from folders of Hugging Face. `Image` and `Text` give vectors of the same space, `Similarity` compares them and `Classify` sorts a photo into classes that are only named. See [docs/vision.md](docs/vision.md) and [examples/photowords](examples/photowords)
- package `speech`: Whisper models from folders of Hugging Face. `Transcribe` writes down what is said in about 100 languages, or translates it into English; `Language` recognizes the language. See [docs/speech.md](docs/speech.md#with-a-pretrained-model) and [examples/whisper](examples/whisper)
- `language.Load` knows Granite, SmolLM3 and OLMo 2, with their templates `language.Granite`, `language.SmolLM3` and `language.OLMo2`, which write the same prompts as the templates of their files
- `Answer.Thought` and `Options.OnThought`: the thoughts of models that think before they answer, such as SmolLM3, Qwen3 and DeepSeek-R1, apart from the answer; the server sends them as `reasoning_content`
- `TestPublished`, `internal/cmd/dequant` and `language/testdata/reference.py` compare a published model with the `transformers` package of Python
- `data.ReadTokenizer` reads the tokenizer of CLIP: lower case, its division into words, and the mark at the end of a word
- `vision` and `speech` read weights from `model.safetensors` or from `pytorch_model.bin`, without Python and without running any code of the file: only tensors are accepted
- `vision.Config` and `speech.Config` with `Workers`; `Load` takes one
- `language.Load` runs the template of the model file, written in Jinja, when no template of the package knows it, as `transformers` and llama.cpp do: Gemma 3, Phi 3, Phi 4, DeepSeek-R1, Mistral Small 3 and others chat without a `Config.Template`. Texts of messages never become special tokens, and a template that refuses a conversation returns `ErrTemplate` with its reason; limits on steps, depth, the size of strings and the work of a template keep a hostile model file from hanging the program or filling its memory
- `onnx.Write` exports `RMSNorm`, `SwiGLU`, `UnitLength` and `Dot`
- `internal/jinja/testdata/compare` compares the interpreter with Jinja2 on any set of published templates, see [checks](CHECKS.md)

### Changed
- photos are scaled for CLIP exactly as Pillow does it, so the vectors agree with those of the reference implementation
- products with up to three rows, such as one new token, no longer use the matrix unit of the M4, and products with fewer than 256 rows are divided among the cores with vector instructions instead: a decoder step of Whisper takes 6 ms instead of 35 ms, a photo for CLIP 45 ms instead of a second
- one long sequence divides the heads of its attention among the cores, and tiles of attention are 256 wide: Whisper hears 30 seconds in 0.4 s instead of 0.9 s
- the tokenizers that GGUF files name `dbrx`, `smaug-bpe` and `refact` are known
- the token at the start is added when the template of the file begins with it, as llama.cpp does, also for GGUF files whose tokenizer does not ask for it
- ChatML templates with instructions of their own for conversations without any, as in Qwen2.5 and SmolLM2, keep them
- answers in JSON may have one space between their parts, or a line break and up to 20 spaces: small models filled them with white space before
- `<end_of_turn>` and `<｜end▁of▁sentence｜>` end answers, for Gemma and DeepSeek
- every package has a test coverage of at least 99 % on arm64, and `make cover` checks it; error branches that could never run were removed
- the server names only models that answer when a request asks for an unknown one, and says so when the name is one of a model for vectors
- errors of the readers of data, tokenizers, GGUF and safetensors files and of the server wrap their cause, so `errors.Is` and `errors.As` find it, such as `io.EOF` or a `*json.SyntaxError`, as well as the error of the package
- golangci-lint and the race detector report nothing
- `Model.Chat`, `Generate`, `Choose`, `Perplexity` and `Embed` reuse the memory of their sessions instead of building a new one for every call: `Choose` allocates about 30 times less per text, and the program needs to free memory far less often. Answers stay exactly the same
- [language models](docs/language.md#speed-and-memory) explain why a large model can make a program grow to twice its weights, and how `GOMEMLIMIT` prevents it

### Fixed
- `onnx.Load` crashed on QLinearMatMul, QLinearConv and MatMulInteger whose scales or zero points do not fit their weights; now it returns an error
- `nn` training with checkpoints no longer stops when every step of an epoch was skipped: the loss of such an epoch is NaN, which JSON cannot hold, so the checkpoint keeps it apart
- `agents.TrainDQN` failed with `ErrCustomLayer` when `Config.Body` held layers of your own; its second network is now built like the first
- `serve.NewDrift` and `serve.NewLimits` crashed on data whose samples have no shape; now they return an error
- `data.Analyze`, `Moments`, `Apply`, `Views`, `MixUp`, `CutMix` and `Join` crashed on a dataset that returns a batch without values or with fewer rows than asked for; now they return `ErrData`
- `cluster.Join` waited for its neighbor on every address of the computer, so another program could take the same port on one of them and receive the connection meant for it; it now waits on the address with which it reaches the leader
- reading PyTorch weights crashed on a tensor whose strides are so large that the end of the tensor overflows; now it is an error
- a `for` loop of a chat template kept a scope for every item until its end, so a long loop could fill the memory of WebAssembly; it now keeps only the items

## 1.26.0

A server for language models that programs for the OpenAI API can use. See [docs/language.md](docs/language.md#answers-in-json). Checked with small models with random weights; a published model and the official client of OpenAI are still open, see [open checks](CHECKS.md).

### Added
- `language.Schema` and `Options.Schema`: answers that are always JSON of a JSON Schema; the model can only write tokens that keep the answer valid. Finding those takes about 0.3 ms per token for a vocabulary of 150,000 tokens
- `Options.Tools` and `ToolChoice`: the model calls functions, in the form that Qwen, Hermes and Llama 3.1 have learned, and the arguments always fit the parameters; `Answer.Calls`, `Message.Calls` and messages with the role `tool` carry the calls and their results
- `Model.Embed`: a vector for the meaning of a text, joined as the file of the model says (mean, first or last token), for models such as Qwen3-Embedding
- the server knows `tools`, `tool_choice`, `response_format` with `json_object` and `json_schema`, and `POST /v1/embeddings` with `ServerConfig.Embedders` for other models of vectors
- the server copies the beginning that a new conversation shares with another, such as long instructions, instead of reading it again; `Session.Copy` does the same for your own sessions
- `Config.MemoryBits`: 8 keeps what a conversation remembers in 8 bits, a quarter of the memory, for long conversations and many users

## 1.25.1

A consistent API and a faster card.

### Changed
- `data.Vocabulary.Encode` treats special tokens inside a text as ordinary text, so it is safe for texts of users, and still adds the tokens around a text; `EncodeSpecial` reads special tokens, `EncodeText` encodes a part of a larger text
- `language.Open` is now `language.Load`, like the loading functions of the other packages
- `models.Generate`, `models.Translate`, `evaluation.Uncertainty` and `diagnose.Profile` take a `context.Context`; `models.TranslateBeam` became `TranslateConfig.Beams`
- `GAN.Sample` and `VAE.Sample` take a context and a `SampleConfig`, as `Diffusion.Sample` does
- `tune.Config`: `Seed` became `Rand`, `Patient` became `Patience`, `Workers` became `Parallel`, and `OnTrial` can stop the search; `tune.Compare` became `WriteRuns`
- `serve.Config.Workers` uses all cores when it is zero, as in the other packages
- `serve.ListenAndServe` takes any handler, also that of package language, and drains it when it stops; `language.ServerConfig.Waiting` became `Queue`, with `MaxBody` and `Handler.Drain` added
- `objects.Read` became `objects.Decode`; the tables of `diagnose` are written with `WriteSummary`
- the shape errors of grad, nn and objects match `tensor.ErrShape` with `errors.Is`
- the graphics card starts with the first kernels while the processor prepares the next ones: language models write twice as fast as before on the card, about twice as fast as on the processor, and a transformer trains about 20 % faster there; several tokens read at once share the weights

## 1.25.0

Language models on Apple graphics cards. See [docs/language.md](docs/language.md#on-the-graphics-card).

### Added
- `language.Config.Device`: a language model writes on a graphics card, with its weights packed with 4 or 8 bits there and the keys and values of every conversation kept there; on an Apple M4 a model of 700 million weights writes 85 instead of 43 to 70 tokens per second and reads 289 instead of 183
- `grad.AllOnDevice`: a tape runs every operation that its device has there, however small
- `LinearPacked` and `AttentionCached` on devices, and `RMSNorm` in one step for predictions

## 1.24.0

Mathematics. See [docs/grad.md](docs/grad.md#derivatives-forward-jacobian-and-hessian).

### Added
- `Tape.Along`: how a result changes when its input moves in one direction, the Jacobian matrix times a vector, without building the matrix
- `Jacobian` and `Hessian`: the whole matrix of first or second derivatives of a function at one point, row by row or column by column, whichever is shorter
- `PerSample`: the gradient of every sample by every parameter, for any operation, for example for private training
- `Complex` values with `FFT`, `IFFT`, `RFFT` and `IRFFT` for every length, and `CMul`, `Conj`, `Magnitude` and `Power`, all with gradients
- the example [fourier](examples/fourier): a filter of the frequencies of a noisy signal, fixed and learned

## 1.23.0

Speed in the core. See [docs/performance.md](docs/performance.md#the-matrix-unit-of-apples-m4).

### Added
- matrix products on the matrix unit of Apple's M4 (SME), chosen by itself on macOS: a transformer trains about 2.4 times as fast, photos are predicted about twice as fast, and `MatMul` gives exactly the same results as before
- attention over long sequences in tiles of 64 queries and 64 keys: from 128×128 queries and keys, the weights are no longer kept, so 512 tokens need 8 KB per sample instead of 4 MB, at the same speed
- benchmarks for training ResNet-18 and a transformer: `go test -run='^$' -bench=Train ./models`

### Changed
- gradients of dense layers, products and convolutions no longer turn a matrix on one core before they multiply

### Not added
- values of 16 bits for training: on the M4 they are hardly faster than 32 bits and less exact
- merged steps such as `GELU` after a product: the saving is too small to measure

## 1.22.0

Second derivatives. See [docs/grad.md](docs/grad.md#derivatives-of-derivatives).

### Added
- `Tape.Grad`: the derivatives of a value as values on the tape, which can be part of a loss and derived again, for the operations of dense networks
- the example [equation](examples/equation): a network learns the solution of a differential equation from its second derivative

## 1.20.0

Language models in operation. See [docs/language.md](docs/language.md#serve-it).

### Added
- sessions that write at the same time compute their next tokens in one pass, in the server and in goroutines of your own: 2 to 2.5 times as many tokens per second with 4 to 8 users
- `Options.Draft` and `Options.Guesses`: a small model guesses tokens that the model checks in one pass, with answers of the same quality, and identical answers with `Greedy`
- `Model.Preferences`, `Adaptation.Prefer` and `Preference`: learning from pairs of a better and a worse answer (DPO)
- the example `language` takes a draft model and serves four users at a time

## 1.19.0

More models. See [docs/language.md](docs/language.md#choose-a-model) and [docs/onnx.md](docs/onnx.md#quantized-files).

### Added
- language models with experts: Mixtral, Qwen 2 and Qwen 3 with experts. Every expert computes the tokens that chose it at once
- Gemma 3 (text) and Phi 3, from GGUF files and from folders of Hugging Face
- ONNX files with 8 bits: `QuantizeLinear`, `DequantizeLinear` for values, `QLinearConv`, `QLinearMatMul`, `DynamicQuantizeLinear`, `MatMulInteger`, `ConvInteger`; also weights with 16 bits
- ONNX: `TopK` and `Round`
- `nn.Dilation` for `Conv` on images, also in saved files and in ONNX files, which read such filters as they are instead of making them larger
- `Tape.Quantize` and the graph steps `quantize` and `topk`
- `AttentionConfig.Window` and `AttentionConfig.Scale`, also for `AttentionCached`
- the compatibility test reads a file with filters with gaps and rounding

### Changed
- `onnx.Load` reads `Round` of values that depend on the input
- Mistral and Phi 3 read at most as many tokens as their sliding window
- coverage is counted over the tests of all packages (`make cover`)

## 1.16.0

Building blocks. See [docs/layers.md](docs/layers.md), [docs/grad.md](docs/grad.md#products-with-einsum) and [docs/training.md](docs/training.md#adam-or-muon).

### Added
- the activations `nn.Softplus`, `nn.Mish`, `nn.HardSwish` and `nn.PReLU`, which learns its slopes; also for `nn.Graph`, on graphics cards (except `PReLU`) and in ONNX files
- `nn.Muon`: an optimizer that evens out the steps of weight matrices and leaves the rest to Adam
- `Tape.TopK`: the largest values and their positions
- `Tape.Einsum`: products and sums described by an equation such as `"bij,bjk->bik"`
- `Tape.Softplus`, `Mish`, `HardSwish` and `PReLU`

### Changed
- `Softplus` and `Mish` from ONNX files run as one step instead of several

## 1.15.0

Several computers. See [docs/cluster.md](docs/cluster.md).

### Added
- package `cluster`: `Lead` and `Join` connect computers over encrypted connections with a common secret, also ones of different speed and kind
- `nn.FitConfig.Team`: they divide every batch and the validation, and end with the same weights. A checkpoint continues after a failure, with any number of computers. Also for `nn.NewTrainer`
- the example [cluster](examples/cluster)

## 1.14.0

Language models. See [docs/language.md](docs/language.md).

### Added
- package `language`: runs Llama, Mistral, SmolLM, Qwen 2, 2.5 and 3 from GGUF files or folders of Hugging Face, with 4 or 8 bits per weight. `Chat`, `Generate`, `Choose` for sorting texts without training, `Perplexity`, and a `Session` that remembers what it has read
- `Model.Adapt`: learns from examples with small corrections (LoRA) next to weights of 4 or 8 bits
- `language.NewHandler`: answers over HTTP in the format of the OpenAI API, also word by word
- `data.ReadTokenizer` also reads the tokenizers of Llama 2 and 3, Mistral, Qwen and SmolLM; `data.NewTokenizer`, `Vocabulary.EncodeText`, `Bytes` and `Special`
- `nn.RMSNorm`, `nn.SwiGLU` and the option `nn.KeyHeads` for attention
- `Tape.RMSNorm`, `RotaryWith`, `AttentionCached`, `LinearPacked` and `EmbeddingPacked` with `grad.NewPackedWeights`; `AttentionConfig.KeyHeads`
- the example [language](examples/language)

### Changed
- tokenizers divide very long words much faster
- choosing the next word with `TopK` or `TopP` is faster for large vocabularies; the results stay the same

## 1.13.0

Graphics cards. See [docs/gpu.md](docs/gpu.md).

### Added
- module `gopher-deep/gpu`: trains and predicts on graphics cards through Metal, Vulkan and DirectX 12, without cgo. On an Apple M4, ResNet-18 trains 2.9 times as fast as on all cores. Only this module has dependencies
- `nn.FitConfig.Device`, `serve.Config.Device`, `Network.PredictorOn`, `Predictor.PredictBatch`
- `grad.On`, `grad.KeepParams` and `grad.Device`; operations that a card does not have run on the CPU by themselves
- the example `gpu/examples/compare`

### Changed
- the optimizers use all cores for large layers; the results stay the same, bit for bit

## 1.12.0

Ready-made networks. See [docs/pretrained.md](docs/pretrained.md).

### Added
- package `hub`: pretrained networks for photos and texts by name, with fixed versions, checksums, continued downloads and an offline mode; also for files of your own
- `models.EfficientNet` with `EfficientNetNames`, and `MobileNetTimmNames` for the weights of timm
- 26 more ONNX operators, among them `Einsum`, `ArgMax`, `CumSum`, `PRelu`, `Mish`, `DepthToSpace`, `OneHot` and `DequantizeLinear` for weights; `Resize` with all sizes and with `linear` and `cubic`; filters with gaps, with another height than width, and for every channel of a sequence. All compared with ONNX Runtime
- the example [pretrained](examples/pretrained)

### Changed
- `Exp`, `Sigmoid`, `Tanh`, `SiLU`, `Erf` and `Softmax` compute many values at once and are 2 to 9 times as fast, with kernels for arm64 and amd64. Training a GRU is 23 % faster, a small language model 13 %. The last digits of results differ from earlier versions

## 1.11.0

Faster predictions. See [docs/performance.md](docs/performance.md#faster-predictions).

### Added
- `Network.Optimize`: merges normalizations into the layers before them
- `nn.Int8`, an option of `Optimize`: dense layers and convolutions compute with whole numbers of 8 bits, with kernels for arm64 and amd64. ResNet-18 is three times as fast
- `Tape.LinearInt8`, `Tape.Conv2DInt8`, `grad.NewInt8Weights`, `Tape.Records`

### Changed
- `PredictBatch` divides large batches into small portions and reuses memory: 1.4 to 2.4 times as fast for networks with small images and for MobileNet
- convolutions with one filter per channel have a kernel of their own: MobileNet needs 14 instead of 20 ms for a photo

## 1.10.0

Graphs, learning by reward, volumes and videos. See [docs/graphs.md](docs/graphs.md), [docs/agents.md](docs/agents.md) and [docs/volumes.md](docs/volumes.md).

### Added
- package `graphs`: `Classifier`, `Nodes`, `EveryNode` and `Pairs`, samples from many small graphs or from the neighborhoods of one large graph
- `nn.Linked`, `nn.Message` and `nn.LinkAttention`: layers for graphs, with values for the links
- package `agents`: `TrainPPO` and `TrainDQN` learn by reward, with several worlds at the same time, choices or values, and choices that are not always allowed
- all layers for images, `models.CNN` and `models.UNet` accept volumes `[channels, depth, height, width]`; the option `nn.Flat` for filters within the layers of a scan
- `models.Video` and `data.FrameFolder`
- `Tape.Conv3D`, `ConvTranspose3D`, `MaxPool3D`, `AvgPool3D`, `Upsample3D`, `SetLinks`, `Gather` and `LinkAttention`
- examples `graphs`, `agents` and `volumes`

## 1.9.0

Creating new images, measurements and rows. See [docs/generate.md](docs/generate.md).

### Added
- package `generate`: `TrainDiffusion` with wanted classes and filling gaps, `TrainVAE`, `TrainGAN`
- `nn.Conditional` and `nn.Modulate`: extra values that change what a network does, everywhere in it
- `nn.Variational`, `Network.Slice`; `Network.Tower` also works with `Inputs`
- `Tape.Noise`, `Tape.Modulate`, `Tape.SetCondition`
- `evaluation.Frechet`: how much generated samples resemble real ones
- example `generate`

## 1.8.0

Whole sentences of speech. See [docs/speech.md](docs/speech.md).

### Added
- `nn.CTC` and `Tape.CTC`: learn texts whose position in the recording is unknown
- `models.Transcriber` and `LiveTranscriber`, `Transcribe` with several beams, `Listener` for streams, `NewNGram` as a small model of a language
- `sound.ReadTranscripts` and `Transcripts`, `data.WithTokens`
- `evaluation.WordErrors`, `CharacterErrors`, `Edits` and the metric `TokenErrors`
- `nn.OverSteps`, an option of `BatchNorm` for sequences
- example `transcribe`

## 1.7.0

Finding objects, vision transformers, images and sentences together. See [docs/objects.md](docs/objects.md).

### Added
- package `objects`: `Detector` and `PhotoDetector`, `Loss`, `Find`, `Evaluate` with average precision, readers for the COCO and YOLO formats, `Vary` for images together with their boxes, `Draw`
- `models.VisionTransformer` and the layer `nn.PixelSteps`
- `data.Unlabeled` and `data.ImageFiles` for samples without targets
- examples `objects` and `photosearch`

## 1.6.0

Similarity, recommendations and honest ranges. See [docs/similarity.md](docs/similarity.md) and [docs/evaluation.md](docs/evaluation.md#ranges).

### Added
- `nn.Contrastive`, `Triplet` and `MatchPairs`: losses for networks that compare instead of classifying
- `nn.Towers`, `Twins`, `UnitLength` and `Dot`, and `Network.Tower` to take out one tower
- `data.Views` for learning without labels, `models.Recommender`
- `nn.Quantiles` and `nn.Gaussian` for predictions with a range, `evaluation.NewIntervals`, `Regression.Margin`
- `nn.Focal`, `Dice` and `Combine`; `Classification.IoU` and `MeanIoU`
- `evaluation.NewRanking`, `Matches`, `MatchRate` and `NearestNeighbor`
- `nn.Trainer` for training loops of your own with all settings of `Fit`
- `nn.Recompute` and `Tape.Recompute` save memory by computing twice
- `nn.Lion` and `nn.LAMB`
- `models.TranslateBeam` follows several beginnings at the same time
- `Tape.Quantiles` and `AddScalar`
- examples `similar` and `recommend`

## 1.5.0

Many cores at once: training divides every batch into parts that are computed at the same time. See [docs/performance.md](docs/performance.md#many-cores).

### Added
- `FitConfig.Shards`: the number of parts of a batch, chosen by the size of the network if it is zero. `BatchNorm` still uses the mean and variance of all samples.
- `Tape.Split` does the same for training loops of your own

### Changed
- On an Apple M4 with all cores, a small transformer trains 2.2 times as fast, a CNN 1.6 times, a ResNet 1.5 times and a GRU 1.3 times.
- `PredictBatch`, `Evaluate`, `Outputs` and `Distill` divide large batches as well. `PredictBatch` uses all cores now, not only the calling goroutine.
- `GELU` is three times as fast.
- The last digits of trained networks differ from those of 1.4, and `Dropout` leaves out other values. Any number of `Workers` still gives the same network, bit for bit.

## 1.4.0

Signals and streams: networks follow sensors and microphones value by value. See [docs/signals.md](docs/signals.md).

### Added
- `nn.PastOnly` and `nn.Dilation` for `Conv1D`; `NewStepper` works with it and with a final `MeanSteps` or `MaxSteps`
- `models.TCN`, a convolutional network for long signals and streams, and `models.DenseAutoencoder`
- package `sound`: WAV files, other rates, the strength of frequencies over time (mel), `Folder` as a data set, `Delay` and `Mask` as variations, `Stream` for sound that arrives in pieces
- package `detect`: finds unusual samples and values after learning only from normal data
- `Tape.SpacedWindows`
- `onnx` reads and writes convolutions over sequences with gaps
- `explain.WriteMap` has different colors for up to twelve classes instead of eight
- example `words`
- [an overview of all guides](docs/README.md)

## 1.3.0

Models from elsewhere: networks in the ONNX format and pretrained text encoders can be used, trained and served like your own. See [docs/onnx.md](docs/onnx.md).

### Added
- `onnx.Load` and `Read` for files of other programs, with `Config` for open shapes, other outputs and a new last layer
- `persist.LoadTextEncoder` for BERT, RoBERTa and XLM-RoBERTa from the Hugging Face hub
- `nn.Graph` and `Node`: a layer with any connections between operations, saved with the network
- `data.ReadTokenizer` reads the vocabularies of multilingual models (Unigram of SentencePiece)
- `FitConfig.CacheFrozen` works for networks that mark padding, such as text encoders
- `nn.Epsilon` for `LayerNorm`
- `Tape.Expand`, `Permute`, `Select`, `Erf` and `LayerNormWith`

### Changed
- Measured on CIFAR-10: 90.1 %, trained from scratch, see [docs/results.md](docs/results.md)
- The exported ONNX files were run with ONNX Runtime 1.19.2: ten networks give the same results.

## 1.2.0

Safe operation: a model can be replaced, tried and taken back while the server runs. See [docs/operation.md](docs/operation.md).

### Added
- `persist.SaveModel`, `LoadModel`, `WriteModel` and `ReadModel` for `persist.Model`: version, date, data, metrics, a checksum and a self-test with samples
- `data.Fingerprint`
- `serve.Handler`: `Swap`, `Rollback`, `SwapIfBetter`, `Try`, `Trial`, `Promote`, `StopTrial`, `Version` and `Drain`
- `serve.Limits` against strange inputs, `serve.Feedback` with `ReadCorrections` and `CorrectionSet` for right answers that arrive later
- `serve.ListenAndServe` with an orderly shutdown
- `/ready`, `/feedback`, a histogram of the latency, and more values in `/metrics`; `Config.Logger`
- `evaluation.Compare`

### Changed
- `/info` has the version of the model, and answers contain `version` and `id` if they are configured.
- A candidate or network with outputs that are not finite counts as failed; the answer is still status 500.

## 1.1.0

Faster, without any change to programs. See [docs/performance.md](docs/performance.md).

### Changed
- **Matrix kernels in assembly** for arm64 and for amd64 with AVX2 and FMA, in every build. On an Apple M4, training is 1.4 to 1.8 times as fast on all cores and ResNet-18 predicts a photo in 52 instead of 139 ms. The build tag `purego` turns them off.
- Convolutions of 1×1 and of single channels, max pooling and the gradient of `ReLU` take shorter ways.
- Trained networks differ in the last digits from those of earlier versions.
- `GOEXPERIMENT=simd` now matters only for processors without assembly, such as WebAssembly.

### Fixed
- Builds with `GOEXPERIMENT=simd` crashed when multiplying empty matrices.

## 1.0.0

A stable API. See [docs/compatibility.md](docs/compatibility.md) for what is guaranteed.

### Changed
These changes break programs written for the development versions:

| Before | Now |
| --- | --- |
| `data.Load(set)` | `data.InMemory(set)` |
| `data.LoadMNIST(images, labels)` | `data.MNIST(images, labels)` |
| `models.LanguageModel(entries, 64, 4, 2)` | `models.LanguageModel(entries, models.TransformerConfig{Width: 64, Heads: 4, Blocks: 2})` |
| `models.TextTransformer(entries, classes, 64, 4, 2)` | `models.TextTransformer(entries, classes, models.TransformerConfig{...})` |
| `tape.AvgPool2D(x, size)` | `tape.AvgPool2D(x, size, stride, pad)`, like `MaxPool2D` |
| `tape.Scale(x, factor)` and `data.Normalize` with `float32` | `float64`, like all other single numbers |

Mistakes that were ignored are now errors:
- negative, infinite or NaN numbers in `nn.FitConfig`
- the same label twice in `nn.Config`; `Scores` lost one of them
- `NoBias` for pooling layers, and `Normalize` with invalid numbers
- settings in a model file that this version does not know

`Fit`, `Evaluate`, `Generate`, `Split`, `Cut` and `Subset` return an error for a missing network or data set instead of a panic. `grad.Training(nil)` uses a random seed; before, it turned training off.

### Added
- **`models`:** `TransformerConfig` with defaults and a setting for dropout.
- **`nn`:** `AvgPool` takes `Stride` and `Padding`; `Predictor.Scores`.
- **`persist`:** `WriteWeights`, `ReadWeights` and `ReadPretrained` for storage other than files.
- [docs/results.md](docs/results.md): what to expect on real data, and how to repeat it.
- Seven use cases on real and generated data, compared with simple methods, in [gopher-deep-data](https://github.com/breskos/gopher-deep-data).
- Large images are computed faster, and builds with SIMD are 3 to 10 % faster everywhere.
- Tests that guard the exported names and load model files with every type of layer.
- Runnable examples for every package, [SECURITY.md](SECURITY.md) and [RELEASING.md](RELEASING.md).

## 0.12.0

From experiments to operation. See [docs/experiments.md](docs/experiments.md) and [docs/production.md](docs/production.md).

### Added
- **`tune`:** `Search` for good settings that stops bad trials early; `Folds`, `CrossValidate` and `CrossPredict`; a log of runs with `Append`, `Runs` and `Compare`; `WriteTensorBoard`.
- **`serve`:** `Handler` answers predictions over HTTP, `Batcher` computes requests together, `Drift` warns when the inputs change. New example `server`.
- **`onnx`:** `Save` and `Write` export networks with all built-in layers.
- **`diagnose`:** `Profile` measures time, multiply-adds and memory of every layer.
- **`nn`:** `Network.Prune` with `FitConfig.KeepZeros`, and `Distill` for small networks that learn from large ones.
- **`grad`:** `Tape.Work` counts multiply-adds.

## 0.11.0

Why a network decides as it does, and how far to trust it. See [docs/explain.md](docs/explain.md) and [docs/evaluation.md](docs/evaluation.md).

### Added
- **`explain`:** `Saliency`, `IntegratedGradients`, `GradCAM`, `Occlusion`, `Permutation` and `Attention`; `Overlay` draws the result on the image.
- **`explain`:** `Features` reads the output of a layer; `PCA`, `TSNE` and `WriteMap` draw a map of the samples; `Index` finds similar ones.
- **`evaluation`:** `Calibration`, `Temperature`, `BestThreshold`, `Uncertainty` and `Suspects` for labels that are probably wrong.
- **`nn`:** `Network.SetTemperature`, saved with the network.
- **`data`:** `Analyze` finds missing, extreme and constant values, rare classes, copies and contradictory labels.
- **`grad`:** `Tape.Track` for gradients of the input, `FixedParams` and `ActiveDropout`.

## 0.10.0

Data from more sources, several inputs and outputs. See [docs/data.md](docs/data.md).

### Added
- **`data`:** the transforms `Crop`, `Rotate`, `Light` and `Color`; `MixUp` and `CutMix`.
- **`data`:** `OpenCSV` for files of any size, `Func` for sources of your own, `Parallel` for reading with several goroutines.
- **`data`:** `Moments` computes mean and deviation for `nn.Normalize`, which now also works for sequences.
- **`data`, `nn`:** `Join` and `Inputs` for networks with several inputs, `Heads` for several tasks at once.

## 0.9.0

More layers, better transformers and new architectures.

### Added
- **`nn`:** layers `GroupNorm`, `ConvTranspose`, `Upsample`, `LeakyReLU`, `SiLU`, `ReLU6`, `Reshape`, `ChannelsLast`, `Parallel` and `Skip`; `Groups` for `Conv`; `Bidirectional` for `GRU` and `LSTM`.
- **`nn`:** `CrossAttention`, `Part` and `Steps` for networks that turn one sequence into another; `Rotary` and `IgnorePadding` for `Attention`; `MarkPadding` for `Embedding`; `MeanTokens`.
- **`nn`:** `Stepper` runs a network step by step and remembers what it needs, for text generation and live data.
- **`models`:** `ResNet34`, `ResNet50` and `MobileNet` with names for public weights, `UNet`, `Autoencoder`, `Translator` with `Translate`, and `MaskedLanguageModel`.
- **`models`:** `TopK`, `TopP`, `Stop` and `Never` for `Generate`.
- **`data`:** the tokenizer `Subwords`, learned from your texts; `ReadTokenizer` for WordPiece and byte-level BPE from the Hugging Face hub; `Vocabulary.WithSpecial`, `Token` and `Padding`; the data sets `Pairs`, `MaskedTokens` and `Reconstruction`.
- **`grad`:** `AttentionWith`, `WatchAttention`, `Rotary`, `GroupNorm`, `GroupedConv2D`, `ConvTranspose2D`, `Upsample2D` and `ReverseSteps`.

### Changed
- **`models`:** `Generate` remembers earlier tokens and is many times faster. When the input is full, it forgets the oldest quarter instead of one token, so long texts differ from before.
- **`models`:** `TextTransformer` leaves out the padding. Saved models are not affected.

## 0.8.0

Evaluation and diagnosis. See [docs/evaluation.md](docs/evaluation.md) and [docs/diagnose.md](docs/diagnose.md).

### Added
- **`evaluation`:** new package with confusion matrix, precision, recall, F1, AUC, top-k and more for classes, values and several labels per sample; the worst samples and the most frequent mistakes.
- **`diagnose`:** new package that inspects every layer, finds the origin of NaN values, dead units, vanishing gradients and overfitting, and writes a report as one HTML file.
- **`nn`:** `FitConfig.Metrics` and `Monitor` for metrics during training, `Progress`, `OnStep`, `Accumulate`, `Average` and `Prefetch`.
- **`nn`:** `FitConfig.Checkpoint` continues a training after an interruption with the same result, bit for bit; `persist.Checkpoint` stores it in a file.
- **`nn`:** losses `CrossEntropyWith` (class weights and label smoothing), `BinaryCrossEntropy`, `MeanAbsoluteError` and `Huber`; optimizers `Nesterov`, `RMSprop` and `Adagrad`; `OneCycle` and `FindLearningRate`.
- **`nn`:** `Network.Layers`, `Network.Trace` and `Outputs`.
- **`data`:** `ClassWeights`, `Balance` and `SampleClasses` for rare classes.
- **`grad`:** `Concat`, `Slice`, `Transpose`, `MaxLast`, `Abs`, `Pow`, `Clamp`, `LeakyReLU`, `SiLU`, `SoftCrossEntropy`, `BinaryCrossEntropy` and `Huber`.

## 0.7.0

Small devices. See [docs/small-devices.md](docs/small-devices.md).

### Changed
- **`nn`:** the running averages of `BatchNorm` estimate the variance like PyTorch, which matters for small batches.

### Added
- Tests compare the outputs, gradients and training steps with reference values from PyTorch. See [docs/pytorch.md](docs/pytorch.md).
- Guides: getting started, PyTorch names and their counterparts, losses and training loops of your own.
- **`persist`:** `SaveCompact` and `WriteCompact` store weights as int8 for files that are almost four times smaller. ResNet-18 shrinks from 45 to 11 MB with the same accuracy on real photos.
- CI runs the tests on emulated ARM and RISC-V and as WebAssembly.
- Example: a program with an embedded network.

## 0.6.0

Fine-tuning. See [docs/finetuning.md](docs/finetuning.md).

### Added
- **`persist`:** `LoadPretrained` reads matching weights from safetensors files of any source, including float16 and bfloat16, with a function that maps the names; `Tensors` lists the content of a file.
- **`nn`:** `Freeze` and `Unfreeze`, `AddLoRA` and `MergeLoRA`, and `FitConfig.RateFor` for a learning rate per parameter.
- Quality test: with 60 images of another camera, an adapted network is at least 10 percentage points better than a new one.
- **`models`:** `ResNet18` and `ResNet18Names` for the public ImageNet weights of torchvision and timm.
- **`nn`:** `FitConfig.CacheFrozen` computes frozen layers only once per sample. Training the last layer of ResNet-18 for ten epochs is about 12 times faster.
- **`nn`:** `Normalize` layer; `MaxPool` with `Stride` and `Padding` for overlapping windows.
- **`data`:** `ImageSize.Crop` keeps the proportions of images.
- Examples: fine-tuning and photos.

### Changed
- `grad.Tape.MaxPool2D` has two more arguments, stride and padding.

## 0.5.0

Attention and transformers. See [docs/transformers.md](docs/transformers.md).

### Added
- **`nn`:** `Attention` with optional `Causal`, `LayerNorm`, `Positions` and `GELU` layers; `FitConfig.WarmupSteps`.
- **`models`:** `TransformerBlock`, `TextTransformer`, `LanguageModel` and `Generate`.
- **`data`:** `NextTokens` for language models.
- **`grad`:** `Attention`, `LayerNorm` and `GELU`.
- Quality test: a character model with 62,000 parameters spells 99 % of its words correctly.
- Example: text generation.

### Changed
- Activations and layer normalization use all cores, which almost doubles the training speed of transformers.

## 0.4.0

Sequences. See [docs/sequences.md](docs/sequences.md).

### Added
- **`nn`:** `Embedding`, `GRU`, `LSTM`, `Conv1D`, `LastStep`, `MeanSteps` and `MaxSteps` layers.
- **`models`:** `GRU` for time series and `TextCNN` for short texts.
- **`data`:** `Windows` over time series, `Cut` for splits in the order of time, and `Vocabulary` for texts as words or characters.
- **`grad`:** `Embedding`, `GRU`, `LSTM`, `Windows`, `Step`, `MeanSteps` and `MaxSteps`.
- Quality tests: a forecast with a tenth of the error of simple rules, and reviews that can only be understood with the order of the words.
- Examples: forecast and sentiment.

## 0.3.0

Performance. See [docs/performance.md](docs/performance.md).

### Added
- Parallel training on all cores with bit-identical results for any number of workers: `FitConfig.Workers` and `grad.Workers`.
- Optional vector kernels in builds with `GOEXPERIMENT=simd` (Go 1.27).
- Benchmarks of training and prediction, compared with the base branch in CI.

### Performance (Apple M4, plain Go)
| | v0.2 | v0.3 |
| --- | ---: | ---: |
| Training, CNN, all cores | 3,300 images/s | 10,800 images/s |
| Training, ResNet, all cores | 440 images/s | 2,000 images/s |
| Prediction, CNN | 101 µs | 55 µs |
| Prediction, ResNet | 575 µs | 260 µs |

## 0.2.0

Images. See [docs/images.md](docs/images.md).

### Added
- **`nn`:** `Conv`, `MaxPool`, `AvgPool`, `GlobalAvgPool`, `BatchNorm` and `Residual` layers.
- **`models`:** `CNN` and `ResNet`.
- **`data`:** `ImageFolder`, `LoadMNIST`, `ReadImage` and `FromImage`; `Apply` with `Flip`, `Shift`, `Noise` and `Normalize`; `Load` keeps a data set in memory.
- **`grad`:** `Conv2D`, `MaxPool2D`, `AvgPool2D`, `MeanLast` and `BatchNorm`.
- Quality tests on generated digits: 98.9 % with the CNN, 99.8 % with the ResNet.
- Example: digits.

## 0.1.0

Foundation: define, train, save, load and run dense networks. See [docs/training.md](docs/training.md).

### Added
- **`tensor`:** shapes and float32 data, from slices or `[][]float64` rows.
- **`grad`:** automatic differentiation with a tape. The first error is kept and returned by `Backward`, with the operation and the shapes. Memory is reused between passes.
- **`data`:** the `Dataset` interface, in-memory data for classification and regression, random splits and class names.
- **`nn`:** `Dense`, `ReLU`, `Sigmoid`, `Tanh`, `Dropout`, `Flatten` and `Sequential` layers, layers of your own with a `Builder`, `Fit` with SGD, momentum, Adam, weight decay, schedules, clipping and early stopping, `Evaluate`, and predictions without allocations.
- **`persist`:** models as safetensors files, validated and fuzz-tested.
- Quality tests on synthetic data: 98.9 % test accuracy on spirals, R² 0.95 on Friedman #1, and the same accuracy in float32 and float64.
- Examples: spirals and a custom layer.
