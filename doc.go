// Package deep is the root of gopher-deep, a library to train, fine-tune and
// run deep learning models in pure Go: no cgo and no dependencies outside the
// standard library. A graphics card is optional, through the separate module
// github.com/breskos/gopher-deep/gpu.
//
// The root package holds no code. A network is built and trained with package
// nn:
//
//	net, err := nn.New(nn.Config{
//		Input:  []int{1, 28, 28},
//		Layers: models.CNN(10),
//		Labels: labels,
//	})
//	history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{})
//	label, err := net.Classify(x)
//
// The other packages:
//
//   - data reads images, CSV files, time series and texts; sound reads recordings
//   - models has ready-made architectures; hub downloads pretrained networks
//     by name
//   - objects finds things in images
//   - language runs language models such as Llama and Qwen; speech writes down
//     speech with Whisper; vision searches photos with words with CLIP
//   - persist saves networks and loads pretrained ones; onnx does so for the
//     ONNX format
//   - evaluation, diagnose and explain judge a network and look inside
//   - tune searches for good settings
//   - graphs learns from things and the links between them; agents learns by
//     reward; generate creates new samples
//   - cluster trains on several computers together
//   - serve answers predictions over HTTP; detect finds unusual signals
//   - grad and tensor are the foundation for layers of your own
//
// The guides are at https://github.com/breskos/gopher-deep/tree/main/docs, and
// every package has examples that run.
package deep
