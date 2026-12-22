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
			channels := width << stage
			layers = append(layers,
				nn.Residual(
					nn.Conv(channels, 3, nn.Stride(stride), nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
					nn.Conv(channels, 3, nn.NoBias()), nn.BatchNorm(),
				),
				nn.ReLU(),
			)
		}
	}
	return append(layers, nn.GlobalAvgPool(), nn.Dense(classes))
}
