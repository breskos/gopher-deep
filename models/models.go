// Package models provides ready-made network architectures as lists of layers
// for nn.Config:
//
//	net, err := nn.New(nn.Config{
//		Input:  []int{1, 28, 28},
//		Layers: models.CNN(10),
//		Labels: digits,
//	})
//
// They are ordinary layers, so you can append to them, wrap them or copy the
// source as a starting point for your own.
package models

import "github.com/breskos/gopher-deep/nn"

// CNN returns a small convolutional network for images of about 20 to 40
// pixels: two rounds of convolution and pooling and one hidden dense layer. It
// trains quickly and is a good first try for simple images such as digits.
func CNN(classes int) []nn.Layer {
	return []nn.Layer{
		nn.Conv(8, 3), nn.ReLU(), nn.MaxPool(2),
		nn.Conv(16, 3), nn.ReLU(), nn.MaxPool(2),
		nn.Flatten(),
		nn.Dense(64), nn.ReLU(), nn.Dropout(0.2),
		nn.Dense(classes),
	}
}

// ResNet returns a residual network with three stages of blocks for images of
// at least 16 pixels. Every stage doubles the number of channels, starting
// with width, and all but the first halve the size of the image. It has
// 6·blocks+2 layers with weights; ResNet(classes, 1, 16) is known as ResNet-8.
//
// It is slower to train than CNN and better on photos and other complex
// images.
func ResNet(classes, blocks, width int) []nn.Layer {
	layers := []nn.Layer{nn.Conv(width, 3, nn.NoBias()), nn.BatchNorm(), nn.ReLU()}
	for stage := range 3 {
		for block := range blocks {
			stride := 1
			if stage > 0 && block == 0 {
				stride = 2
			}
			layers = append(layers, residualBlock(width<<stage, stride), nn.ReLU())
		}
	}
	return append(layers, nn.GlobalAvgPool(), nn.Dense(classes))
}

// GRU returns a recurrent network for sequences [steps, values], such as time
// series: it reads all steps and returns outputs values, for a forecast or as
// class scores. Put nn.Embedding in front of it to read tokens.
func GRU(outputs, hidden int) []nn.Layer {
	return []nn.Layer{nn.GRU(hidden), nn.LastStep(), nn.Dense(outputs)}
}

// TCN returns a temporal convolutional network for sequences [steps, values],
// such as sound or measurements. Every level looks twice as far into the past as
// the one before, so the result depends on the last 4·2^levels-3 steps; choose
// levels so that they cover what matters. width is the number of values per
// step, for example 32.
//
// It trains faster than GRU, because it computes all steps at the same time, and
// nn.Stepper runs it value by value. It reads outputs values from the last step,
// for a forecast or as class scores.
func TCN(outputs, width, levels int) []nn.Layer {
	layers := []nn.Layer{nn.Dense(width)}
	for level := range levels {
		layers = append(layers, nn.Residual(
			nn.LayerNorm(), nn.Conv1D(width, 3, nn.PastOnly(), nn.Dilation(1<<min(level, 20))), nn.ReLU(),
			nn.Dropout(0.1), nn.Conv1D(width, 3, nn.PastOnly(), nn.Dilation(1<<min(level, 20))),
		))
	}
	return append(layers, nn.LayerNorm(), nn.ReLU(), nn.LastStep(), nn.Dense(outputs))
}

// Transcriber returns a network that writes down what it hears or sees in a
// sequence [steps, values], such as speech or a line of handwriting. entries is
// the size of the vocabulary, for example of letters; width is the number of
// values per step, for example 64 to 256. Train it with nn.CTC and read the text
// with Transcribe.
//
// It looks at the whole recording. For a microphone, see LiveTranscriber.
func Transcriber(entries, width int) []nn.Layer {
	return listen(entries, width, false, nn.GRU(width, nn.Bidirectional()))
}

// LiveTranscriber is Transcriber for texts that must appear while somebody
// speaks: no step depends on later ones, so nn.Stepper can run it, together with
// Listener. It makes a few more mistakes.
func LiveTranscriber(entries, width int) []nn.Layer {
	return listen(entries, width, true, nn.GRU(width))
}

// listen returns convolutions that look at a few neighboring steps, followed by
// memory. More of them make it harder to find out in training which sound belongs
// to which letter.
func listen(entries, width int, past bool, memory nn.Layer) []nn.Layer {
	conv := func() nn.Layer {
		if past {
			return nn.Conv1D(width, 3, nn.PastOnly())
		}
		return nn.Conv1D(width, 3)
	}
	return []nn.Layer{
		conv(), nn.LayerNorm(), nn.ReLU(),
		nn.Residual(conv(), nn.LayerNorm(), nn.ReLU(), nn.Dropout(0.1), nn.Dense(width)),
		memory, nn.LayerNorm(), nn.Dropout(0.1), nn.Dense(entries), pauses(entries),
	}
}

// pauses adds a constant to the score of token 0. In most steps nothing new
// begins. A network that has to find this out first sometimes gets stuck.
func pauses(entries int) nn.Layer {
	mean, deviation := make([]float32, max(entries, 1)), make([]float32, max(entries, 1))
	mean[0] = -3
	for i := range deviation {
		deviation[i] = 1
	}
	return nn.Normalize(mean, deviation)
}

// TextCNN returns a convolutional network that classifies short texts of token
// numbers. entries is the size of the vocabulary. It looks for groups of up to
// five neighboring tokens anywhere in the text and is faster than GRU.
func TextCNN(entries, classes int) []nn.Layer {
	return []nn.Layer{
		nn.Embedding(entries, 32),
		nn.Conv1D(64, 3), nn.ReLU(),
		nn.Conv1D(64, 3), nn.ReLU(),
		nn.MaxSteps(), nn.Dropout(0.2),
		nn.Dense(classes),
	}
}

// UNet returns a network that assigns one of the classes to every pixel of an
// image. It shrinks the image levels times by half to recognize large shapes,
// enlarges it again and carries the details around, which draws it as a U.
// Width and height must be multiples of 2^levels. width is the number of
// channels at full size; 16 and 2 or 3 levels are a good start.
//
// The output has the shape [height, width, classes]. A sample of
// data.Classification needs one class per pixel, row by row.
func UNet(classes, width, levels int) []nn.Layer {
	return []nn.Layer{unet(width, levels), nn.Conv(classes, 1), nn.ChannelsLast()}
}

func unet(width, levels int) nn.Layer {
	if levels <= 0 {
		return convTwice(width)
	}
	return nn.Sequential(
		convTwice(width),
		nn.Skip(nn.MaxPool(2), unet(2*width, levels-1), nn.ConvTranspose(width, 2, nn.Stride(2))),
		convTwice(width),
	)
}

func convTwice(width int) nn.Layer {
	return nn.Sequential(
		nn.Conv(width, 3, nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
		nn.Conv(width, 3, nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
	)
}

// VisionTransformer returns a transformer that classifies images. It cuts them
// into squares of patch×patch pixels and compares all of them with attention, so
// it sees connections across the whole image from the first block on. Width and
// height of the images must be multiples of patch.
//
// Without pretrained weights it needs far more images than CNN or ResNet, which
// know from the start that neighboring pixels belong together. The Padding of
// cfg has no meaning here.
func VisionTransformer(classes, patch int, cfg TransformerConfig) []nn.Layer {
	cfg = cfg.defaults()
	layers := []nn.Layer{nn.Conv(cfg.Width, patch, nn.Stride(max(patch, 1)), nn.Padding(0)), nn.PixelSteps()}
	var opts []nn.AttentionOption
	if cfg.Rotary {
		opts = append(opts, nn.Rotary())
	} else {
		layers = append(layers, nn.Positions())
	}
	for range cfg.Blocks {
		layers = append(layers, TransformerBlock(cfg.Width, cfg.Heads, cfg.Dropout, opts...))
	}
	return append(layers, nn.LayerNorm(), nn.MeanSteps(), nn.Dense(classes))
}

// DenseAutoencoder returns a network that squeezes a sample of any shape, such as
// some steps of a few sensors, into code values and draws it again from them.
// Package detect uses it to find unusual signals. Autoencoder is better for
// images.
func DenseAutoencoder(input []int, code int) []nn.Layer {
	size := 1
	for _, d := range input {
		size *= d
	}
	hidden := min(max(4*code, size/2), 256)
	return []nn.Layer{
		nn.Flatten(), nn.Dense(hidden), nn.ReLU(), nn.Dense(code),
		nn.Dense(hidden), nn.ReLU(), nn.Dense(size), nn.Reshape(input...),
	}
}

// AutoencoderCode is the name of the layer of Autoencoder that returns the
// code.
const AutoencoderCode = "5"

// Autoencoder returns a network that squeezes an image of the shape input into
// a code of a few values and draws it again from them. Train it with
// data.Reconstruction, without any labels. The code, the output of the layer
// AutoencoderCode, holds what matters about an image, and images that the
// network draws badly are unusual. Width and height must be multiples of 4.
func Autoencoder(input []int, code int) []nn.Layer {
	if len(input) != 3 {
		input = []int{1, 0, 0} // nn.New reports the shape
	}
	c, h, w := input[0], input[1]/4, input[2]/4
	return []nn.Layer{
		nn.Conv(16, 3, nn.Stride(2)), nn.ReLU(),
		nn.Conv(32, 3, nn.Stride(2)), nn.ReLU(),
		nn.Flatten(), nn.Dense(code),
		nn.Dense(32 * h * w), nn.ReLU(), nn.Reshape(32, h, w),
		nn.ConvTranspose(16, 4, nn.Stride(2)), nn.ReLU(),
		nn.ConvTranspose(c, 4, nn.Stride(2)),
	}
}
