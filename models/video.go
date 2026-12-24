package models

import "github.com/breskos/gopher-deep/nn"

// Video returns a network that assigns one of the classes to a video
// [frames, channels, height, width]. The same small network looks at every frame,
// then a recurrent layer follows what changes. Width and height should be at least
// 8. width is the number of channels; 8 to 32 are a good start.
//
// For volumes [channels, depth, height, width], use the networks for images: CNN,
// ResNet, UNet and others accept them as they are.
func Video(classes, width int) []nn.Layer {
	return []nn.Layer{
		nn.Twins(
			nn.Conv(width, 3), nn.ReLU(), nn.MaxPool(2),
			nn.Conv(2*width, 3), nn.ReLU(), nn.MaxPool(2),
			nn.Flatten(), nn.Dense(4*width), nn.ReLU(),
		),
		nn.GRU(4 * width), nn.LastStep(),
		nn.Dense(classes),
	}
}
