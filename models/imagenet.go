package models

import (
	"fmt"

	"github.com/breskos/gopher-deep/nn"
)

// ResNet18 returns the residual network of that name with 18 layers and 11.7
// million parameters for color images, usually of 224×224 pixels with values
// from 0 to 1. The first layer normalizes the colors as in the training on
// ImageNet, so the images need no further preparation.
//
// It is meant for pretrained weights, see ResNet18Names. For training from
// scratch on a CPU, use CNN or ResNet.
func ResNet18(classes int) []nn.Layer { return resnet(classes, residualBlock, 2, 2, 2, 2) }

// ResNet34 returns the variant of ResNet18 with 34 layers and 21.8 million
// parameters. It is about twice as slow and a little more accurate.
func ResNet34(classes int) []nn.Layer { return resnet(classes, residualBlock, 3, 4, 6, 3) }

// ResNet50 returns the variant with 50 layers and 25.6 million parameters. Its
// 2,048 features are the usual starting point for demanding images.
func ResNet50(classes int) []nn.Layer { return resnet(classes, bottleneck, 3, 4, 6, 3) }

// colors normalizes images as in the training on ImageNet.
func colors() nn.Layer {
	return nn.Normalize([]float32{0.485, 0.456, 0.406}, []float32{0.229, 0.224, 0.225})
}

func resnet(classes int, block func(channels, stride int) nn.Layer, stages ...int) []nn.Layer {
	layers := []nn.Layer{
		colors(),
		nn.Conv(64, 7, nn.Stride(2), nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
		nn.MaxPool(3, nn.Stride(2), nn.Padding(1)),
	}
	for stage, blocks := range stages {
		for i := range blocks {
			stride := 1
			if stage > 0 && i == 0 {
				stride = 2
			}
			layers = append(layers, block(64<<stage, stride), nn.ReLU())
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

// bottleneck returns the block of ResNet50: it reduces the channels before the
// expensive convolution.
func bottleneck(channels, stride int) nn.Layer {
	return nn.Residual(
		nn.Conv(channels, 1, nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
		nn.Conv(channels, 3, nn.Stride(stride), nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
		nn.Conv(4*channels, 1, nn.NoBias()), nn.BatchNorm(),
	)
}

// The names of the last layers, which assign the classes, for nn.Network.Unfreeze.
const (
	ResNet18Head     = "22"
	ResNet34Head     = "38"
	ResNet50Head     = "38"
	MobileNetHead    = "22"
	EfficientNetHead = "21"
)

// ResNet18Names returns the names function for persist.LoadPretrained that
// fits the weights of torchvision and timm. With head, it includes the last
// layer, which knows the 1,000 classes of ImageNet; without, that layer starts
// anew for classes of your own.
func ResNet18Names(head bool) func(param string) string { return resnetNames(head, 2, 2, 2, 2, 2) }

// ResNet34Names is ResNet18Names for ResNet34.
func ResNet34Names(head bool) func(param string) string { return resnetNames(head, 2, 3, 4, 6, 3) }

// ResNet50Names is ResNet18Names for ResNet50.
func ResNet50Names(head bool) func(param string) string { return resnetNames(head, 3, 3, 4, 6, 3) }

// names maps the parameters of gopher-deep to those of a file.
type names map[string]string

// conv adds a convolution without bias and the BatchNorm after it.
func (n names) conv(ours, oursNorm, theirs, theirsNorm string) {
	n[ours+".weight"] = theirs + ".weight"
	for a, b := range map[string]string{"gain": "weight", "shift": "bias", "mean": "running_mean", "variance": "running_var"} {
		n[oursNorm+"."+a] = theirsNorm + "." + b
	}
}

// lookup returns the names function. The last layer is called ours here and
// theirs in the file.
func (n names) lookup(head bool, ours, theirs string) func(param string) string {
	if head {
		n[ours+".weight"], n[ours+".bias"] = theirs+".weight", theirs+".bias"
	}
	return func(param string) string { return n[param] }
}

func resnetNames(head bool, convolutions int, stages ...int) func(param string) string {
	n := names{}
	n.conv("1", "2", "conv1", "bn1")
	at := 5
	for stage, blocks := range stages {
		for i := range blocks {
			ours, theirs := fmt.Sprint(at), fmt.Sprintf("layer%d.%d", stage+1, i)
			for c := range convolutions {
				n.conv(fmt.Sprintf("%s.body.%d", ours, 3*c), fmt.Sprintf("%s.body.%d", ours, 3*c+1), fmt.Sprintf("%s.conv%d", theirs, c+1), fmt.Sprintf("%s.bn%d", theirs, c+1))
			}
			n.conv(ours+".shortcut.0", ours+".shortcut.1", theirs+".downsample.0", theirs+".downsample.1")
			at += 2
		}
	}
	return n.lookup(head, fmt.Sprint(at+1), "fc")
}

// mobileStages lists the blocks of MobileNet: how much the first convolution
// widens the image, the channels, the number of blocks and the first stride.
var mobileStages = [][4]int{{1, 16, 1, 1}, {6, 24, 2, 2}, {6, 32, 3, 2}, {6, 64, 4, 2}, {6, 96, 3, 1}, {6, 160, 3, 2}, {6, 320, 1, 1}}

// MobileNet returns MobileNetV2 for color images, usually of 224×224 pixels
// with values from 0 to 1. With 3.5 million parameters, it is much smaller and
// faster than ResNet18 with similar accuracy on ImageNet. It suits small devices.
// Like ResNet18, it is meant for pretrained weights, see MobileNetNames.
func MobileNet(classes int) []nn.Layer {
	layers := []nn.Layer{colors(), convNorm(32, 3, 2, 1)}
	in := 32
	for _, s := range mobileStages {
		for i := range s[2] {
			stride := s[3]
			if i > 0 {
				stride = 1
			}
			var block []nn.Layer
			if s[0] > 1 {
				block = append(block, convNorm(in*s[0], 1, 1, 1))
			}
			block = append(block, convNorm(in*s[0], 3, stride, in*s[0]), nn.Conv(s[1], 1, nn.NoBias()), nn.BatchNorm())
			if stride == 1 && in == s[1] {
				layers = append(layers, nn.Residual(block...))
			} else {
				layers = append(layers, nn.Sequential(block...))
			}
			in = s[1]
		}
	}
	return append(layers, convNorm(1280, 1, 1, 1), nn.GlobalAvgPool(), nn.Dropout(0.2), nn.Dense(classes))
}

func convNorm(channels, size, stride, groups int) nn.Layer {
	return nn.Sequential(nn.Conv(channels, size, nn.Stride(stride), nn.Groups(groups), nn.NoBias()), nn.BatchNorm(), nn.ReLU6())
}

// MobileNetNames is ResNet18Names for MobileNet and the weights of torchvision,
// mobilenet_v2.
func MobileNetNames(head bool) func(param string) string {
	n := names{}
	n.conv("1.0", "1.1", "features.0.0", "features.0.1")
	at, in := 2, 32
	for _, s := range mobileStages {
		for i := range s[2] {
			ours, theirs := fmt.Sprint(at), fmt.Sprintf("features.%d.conv", at-1)
			if (i > 0 || s[3] == 1) && in == s[1] {
				ours += ".body"
			}
			in = s[1]
			k := 0
			for ; k < 2 && (k == 0 || s[0] > 1); k++ {
				n.conv(fmt.Sprintf("%s.%d.0", ours, k), fmt.Sprintf("%s.%d.1", ours, k), fmt.Sprintf("%s.%d.0", theirs, k), fmt.Sprintf("%s.%d.1", theirs, k))
			}
			n.conv(fmt.Sprintf("%s.%d", ours, k), fmt.Sprintf("%s.%d", ours, k+1), fmt.Sprintf("%s.%d", theirs, k), fmt.Sprintf("%s.%d", theirs, k+1))
			at++
		}
	}
	n.conv(fmt.Sprintf("%d.0", at), fmt.Sprintf("%d.1", at), "features.18.0", "features.18.1")
	return n.lookup(head, MobileNetHead, "classifier.1")
}

// MobileNetTimmNames is MobileNetNames for the weights of timm, mobilenetv2_100.
func MobileNetTimmNames(head bool) func(param string) string {
	n := names{}
	n.conv("1.0", "1.1", "conv_stem", "bn1")
	at, in := 2, 32
	for stage, s := range mobileStages {
		for i := range s[2] {
			ours, theirs := fmt.Sprint(at), fmt.Sprintf("blocks.%d.%d", stage, i)
			if (i > 0 || s[3] == 1) && in == s[1] {
				ours += ".body"
			}
			in = s[1]
			parts := []string{"conv_pw", "conv_dw", "conv_pwl"}
			if s[0] == 1 {
				parts = []string{"conv_dw", "conv_pw"}
			}
			last := len(parts) - 1
			for k, part := range parts[:last] {
				n.conv(fmt.Sprintf("%s.%d.0", ours, k), fmt.Sprintf("%s.%d.1", ours, k), theirs+"."+part, fmt.Sprintf("%s.bn%d", theirs, k+1))
			}
			n.conv(fmt.Sprintf("%s.%d", ours, last), fmt.Sprintf("%s.%d", ours, last+1), theirs+"."+parts[last], fmt.Sprintf("%s.bn%d", theirs, last+1))
			at++
		}
	}
	n.conv(fmt.Sprintf("%d.0", at), fmt.Sprintf("%d.1", at), "conv_head", "bn2")
	return n.lookup(head, MobileNetHead, "classifier")
}

// efficientStages is mobileStages for EfficientNet, with the size of the filters at the end.
var efficientStages = [][5]int{{1, 16, 1, 1, 3}, {6, 24, 2, 2, 3}, {6, 40, 2, 2, 5}, {6, 80, 3, 2, 3}, {6, 112, 3, 1, 5}, {6, 192, 4, 2, 5}, {6, 320, 1, 1, 3}}

// EfficientNet returns EfficientNet-B0 for color images, usually of 224×224 pixels with
// values from 0 to 1. With 5.3 million parameters, it is more accurate on ImageNet than
// ResNet34, which has four times as many. Every block also looks at the whole image and
// decides which channels matter. Like ResNet18, it is meant for pretrained weights, see
// EfficientNetNames.
func EfficientNet(classes int) []nn.Layer {
	conv := func(channels, size, stride, groups int) nn.Layer {
		return nn.Sequential(nn.Conv(channels, size, nn.Stride(stride), nn.Groups(groups), nn.NoBias()), nn.BatchNorm(), nn.SiLU())
	}
	layers := []nn.Layer{colors(), conv(32, 3, 2, 1)}
	in := 32
	for _, s := range efficientStages {
		for i := range s[2] {
			stride := s[3]
			if i > 0 {
				stride = 1
			}
			wide := in * s[0]
			var block []nn.Layer
			if s[0] > 1 {
				block = append(block, conv(wide, 1, 1, 1))
			}
			block = append(block, conv(wide, s[4], stride, wide), weighChannels(wide, in/4), nn.Conv(s[1], 1, nn.NoBias()), nn.BatchNorm())
			if stride == 1 && in == s[1] {
				layers = append(layers, nn.Residual(block...))
			} else {
				layers = append(layers, nn.Sequential(block...))
			}
			in = s[1]
		}
	}
	return append(layers, conv(1280, 1, 1, 1), nn.GlobalAvgPool(), nn.Dropout(0.2), nn.Dense(classes))
}

// weighChannels multiplies every channel with a weight between 0 and 1 that depends on the
// means of all channels ("squeeze and excite").
func weighChannels(channels, hidden int) nn.Layer {
	return nn.Graph(
		nn.Node{Op: "layer", In: []int{0}, Layer: nn.GlobalAvgPool()},
		nn.Node{Op: "reshape", In: []int{1}, Dims: []int{channels, 1, 1}},
		nn.Node{Op: "layer", In: []int{2}, Layer: nn.Conv(hidden, 1)},
		nn.Node{Op: "layer", In: []int{3}, Layer: nn.SiLU()},
		nn.Node{Op: "layer", In: []int{4}, Layer: nn.Conv(channels, 1)},
		nn.Node{Op: "sigmoid", In: []int{5}},
		nn.Node{Op: "multiply", In: []int{0, 6}},
	)
}

// EfficientNetNames is ResNet18Names for EfficientNet and the weights of timm,
// efficientnet_b0.
func EfficientNetNames(head bool) func(param string) string {
	n := names{}
	n.conv("1.0", "1.1", "conv_stem", "bn1")
	at, in := 2, 32
	for stage, s := range efficientStages {
		for i := range s[2] {
			ours, theirs := fmt.Sprint(at), fmt.Sprintf("blocks.%d.%d.", stage, i)
			if (i > 0 || s[3] == 1) && in == s[1] {
				ours += ".body"
			}
			in = s[1]
			parts := []string{"conv_pw", "conv_dw", "conv_pwl"}
			if s[0] == 1 {
				parts = []string{"conv_dw", "conv_pw"}
			}
			last := len(parts) - 1
			for k, part := range parts[:last] {
				n.conv(fmt.Sprintf("%s.%d.0", ours, k), fmt.Sprintf("%s.%d.1", ours, k), theirs+part, fmt.Sprintf("%sbn%d", theirs, k+1))
			}
			for node, part := range map[int]string{3: "se.conv_reduce", 5: "se.conv_expand"} {
				for _, value := range []string{".weight", ".bias"} {
					n[fmt.Sprintf("%s.%d.%d%s", ours, last, node, value)] = theirs + part + value
				}
			}
			n.conv(fmt.Sprintf("%s.%d", ours, last+1), fmt.Sprintf("%s.%d", ours, last+2), theirs+parts[last], fmt.Sprintf("%sbn%d", theirs, last+1))
			at++
		}
	}
	n.conv(fmt.Sprintf("%d.0", at), fmt.Sprintf("%d.1", at), "conv_head", "bn2")
	return n.lookup(head, EfficientNetHead, "classifier")
}
