// Package deep is the root of gopher-deep, a library to train, fine-tune and run
// deep learning models in pure Go. It needs no cgo, no Python and nothing outside the
// standard library: go build is all, and the result is one program that runs on
// macOS and Linux, on arm64 and amd64, and builds for Windows, WebAssembly and
// small devices. A graphics card is optional, through the separate module
// [github.com/breskos/gopher-deep/gpu].
//
// The root package holds no code. This page gives an overview; every package has its
// own documentation with examples that run, and the guides at
// https://github.com/breskos/gopher-deep/tree/main/docs explain each task step by step.
//
// # Installation
//
// Go 1.24 or newer is required:
//
//	go get github.com/breskos/gopher-deep
//
// # Train a network
//
// A network is a list of layers. Package [github.com/breskos/gopher-deep/nn] infers
// the input size of every layer, reports shape mistakes when the network is created,
// and trains with early stopping, a schedule of the learning rate and all cores:
//
//	size := data.ImageSize{Width: 32, Height: 32}
//	set, labels, err := data.ImageFolder("pets", size) // pets/cat/*.jpg, pets/dog/*.png
//	train, val, err := data.Split(set, 0.1, nil)
//
//	net, err := nn.New(nn.Config{
//		Input:  size.Shape(),
//		Layers: models.CNN(len(labels)),
//		Labels: labels,
//	})
//	history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Epochs: 20, Patience: 3})
//	err = persist.SaveNetwork("pets.safetensors", net)
//
//	x, err := data.ReadImage("unknown.jpg", size)
//	label, err := net.Classify(x) // "cat"
//
// [github.com/breskos/gopher-deep/models] has ready-made architectures: convolutional
// networks and ResNet, U-Net, recurrent networks, temporal convolutions, transformers,
// autoencoders and recommenders. Each is an ordinary list of layers that can be changed.
//
// # Start from pretrained models
//
// [github.com/breskos/gopher-deep/hub] downloads and checks published weights by name,
// such as ResNet, MobileNet and EfficientNet trained on ImageNet, and the text encoders
// MiniLM and E5. With labels of your own, only a new last layer learns at first, so
// a few hundred photos are enough:
//
//	net, err := hub.Photos(ctx, "resnet18", hub.PhotoConfig{Labels: []string{"ant", "bee"}})
//
// [github.com/breskos/gopher-deep/persist] reads safetensors files of PyTorch and Hugging
// Face, among them text encoders such as BERT and RoBERTa; [github.com/breskos/gopher-deep/onnx] reads and writes networks in the ONNX format,
// and LoRA adapts large networks with few trained values.
//
// # Language models, speech and photos
//
// [github.com/breskos/gopher-deep/language] runs language models from GGUF files, such as
// Llama, Qwen, Gemma, Phi, Granite, SmolLM3 and OLMo 2, with 4 or 8 bits per weight. It
// answers questions, sorts texts without training, writes JSON that follows a schema,
// calls functions of your program, adapts a model to texts of your own, and serves them
// in the format of the OpenAI API:
//
//	m, err := language.Load("model.gguf", language.Config{})
//	answer, err := m.Chat(ctx, []language.Message{{Role: "user", Text: "Why is the sky blue?"}}, language.Options{})
//
// The chat template of a model file runs in a Jinja interpreter that writes the same
// prompts as Python's Jinja2. [github.com/breskos/gopher-deep/speech] writes down speech in
// about 100 languages with Whisper, and [github.com/breskos/gopher-deep/vision] searches
// photos with words and sorts them into classes that are only named, with CLIP. All three
// read the published weights and were compared with the transformers package of Python.
//
// # Packages
//
// Data and models:
//
//   - [github.com/breskos/gopher-deep/data] reads images, CSV files, time series and texts,
//     splits, augments and analyzes them
//   - [github.com/breskos/gopher-deep/sound] reads recordings and computes spectrograms
//   - [github.com/breskos/gopher-deep/nn] builds, trains and runs networks
//   - [github.com/breskos/gopher-deep/models] has ready-made architectures
//   - [github.com/breskos/gopher-deep/hub] downloads pretrained networks by name
//   - [github.com/breskos/gopher-deep/persist] saves networks and loads published weights
//   - [github.com/breskos/gopher-deep/onnx] reads and writes the ONNX format
//
// Tasks:
//
//   - [github.com/breskos/gopher-deep/objects] finds things in images
//   - [github.com/breskos/gopher-deep/language] runs language models
//   - [github.com/breskos/gopher-deep/speech] writes down speech with Whisper
//   - [github.com/breskos/gopher-deep/vision] compares photos and words with CLIP
//   - [github.com/breskos/gopher-deep/graphs] learns from things and the links between them
//   - [github.com/breskos/gopher-deep/agents] learns by reward
//   - [github.com/breskos/gopher-deep/generate] creates new samples with diffusion
//   - [github.com/breskos/gopher-deep/detect] notices unusual signals
//
// Judging, understanding and operating:
//
//   - [github.com/breskos/gopher-deep/evaluation] measures a network, also how far its probabilities can be trusted
//   - [github.com/breskos/gopher-deep/diagnose] says in words why a network does not learn
//   - [github.com/breskos/gopher-deep/explain] shows which inputs a prediction rests on
//   - [github.com/breskos/gopher-deep/tune] searches for good settings
//   - [github.com/breskos/gopher-deep/serve] answers predictions over HTTP and replaces
//     models without losing a request
//   - [github.com/breskos/gopher-deep/cluster] trains on several computers together
//
// Foundation:
//
//   - [github.com/breskos/gopher-deep/grad] is automatic differentiation, with second
//     derivatives, Jacobian and Hessian matrices and gradients per sample, for layers of
//     your own
//   - [github.com/breskos/gopher-deep/tensor] holds the values
//
// # Speed and reproducibility
//
// Kernels in Go assembly for arm64 and amd64 are part of every build, and the build tag
// purego replaces them by Go. Training and prediction use all cores. The same seed gives
// the same network, bit for bit, for any number of cores on the same machine and build.
//
// # Quality
//
// Every gradient is checked numerically, outputs and training steps were compared with
// PyTorch, published models with transformers and ONNX Runtime, every loader is
// fuzz-tested, and every package has a test coverage of at least 99 %. Mistakes are
// returned as errors, not panics.
//
// # Compatibility
//
// The module follows semantic versioning from v1.27.0 on: programs that compile keep
// compiling, and saved model files stay readable by later versions. The module gpu stays
// below v1 as long as the packages it builds on do. See
// https://github.com/breskos/gopher-deep/blob/main/docs/compatibility.md.
package deep
