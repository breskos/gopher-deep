package models

import (
	"fmt"
	"strings"

	"github.com/breskos/gopher-deep/nn"
)

// ResNet18 returns the residual network of that name with 18 layers and 11.7
// million parameters for color images, usually of 224×224 pixels with values
// from 0 to 1. The first layer normalizes the colors as in the training on
// ImageNet, so the images need no further preparation.
//
// It is meant for pretrained weights, see ResNet18Names. For training from
// scratch on a CPU, use CNN or ResNet.
func ResNet18(classes int) []nn.Layer {
	layers := []nn.Layer{
		nn.Normalize([]float32{0.485, 0.456, 0.406}, []float32{0.229, 0.224, 0.225}),
		nn.Conv(64, 7, nn.Stride(2), nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
		nn.MaxPool(3, nn.Stride(2), nn.Padding(1)),
	}
	for stage := range 4 {
		for block := range 2 {
			stride := 1
			if stage > 0 && block == 0 {
				stride = 2
			}
			layers = append(layers, residualBlock(64<<stage, stride), nn.ReLU())
		}
	}
	return append(layers, nn.GlobalAvgPool(), nn.Dense(classes))
}

// residualBlock returns the basic block of ResNet.
func residualBlock(channels, stride int) nn.Layer {
	return nn.Residual(
		nn.Conv(channels, 3, nn.Stride(stride), nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
		nn.Conv(channels, 3, nn.NoBias()), nn.BatchNorm(),
	)
}

// ResNet18Head is the name of the last layer of ResNet18, which assigns the
// classes.
const ResNet18Head = "22"

// ResNet18Names returns the names function for persist.LoadPretrained that
// fits the weights of torchvision and timm. With head, it includes the last
// layer, which knows the 1,000 classes of ImageNet; without, that layer starts
// anew for classes of your own.
func ResNet18Names(head bool) func(param string) string {
	names := map[string]string{"1.weight": "conv1.weight"}
	norm := func(ours, theirs string) {
		for a, b := range map[string]string{"gain": "weight", "shift": "bias", "mean": "running_mean", "variance": "running_var"} {
			names[ours+"."+a] = theirs + "." + b
		}
	}
	norm("2", "bn1")
	for i := range 8 {
		ours, theirs := fmt.Sprint(5+2*i), fmt.Sprintf("layer%d.%d", i/2+1, i%2)
		names[ours+".body.0.weight"] = theirs + ".conv1.weight"
		norm(ours+".body.1", theirs+".bn1")
		names[ours+".body.3.weight"] = theirs + ".conv2.weight"
		norm(ours+".body.4", theirs+".bn2")
		names[ours+".shortcut.0.weight"] = theirs + ".downsample.0.weight"
		norm(ours+".shortcut.1", theirs+".downsample.1")
	}
	return func(param string) string {
		if rest, ok := strings.CutPrefix(param, ResNet18Head+"."); ok {
			if head {
				return "fc." + rest
			}
			return ""
		}
		return names[param]
	}
}
