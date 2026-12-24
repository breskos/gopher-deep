package models

import (
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
)

func TestResNet18(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{3, 64, 64}, Layers: ResNet18(1000), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	// The number of torchvision's resnet18.
	if n.NumParams() != 11_689_512 {
		t.Errorf("%d parameters", n.NumParams())
	}
	all, body := ResNet18Names(true), ResNet18Names(false)
	var names, head []string
	for _, p := range n.Params() {
		name := all(p.Name)
		if name == "" || slices.Contains(names, name) {
			t.Errorf("%s: name %q is missing or exists twice", p.Name, name)
		}
		names = append(names, name)
		if body(p.Name) != name {
			head = append(head, p.Name+" "+name+body(p.Name))
		}
	}
	// torchvision has 122 tensors, 20 of them are counters without a use here.
	if len(names) != 102 || !slices.Equal(head, []string{"22.weight fc.weight", "22.bias fc.bias"}) {
		t.Errorf("%d names, last layer %v", len(names), head)
	}
	for ours, theirs := range map[string]string{
		"5.body.0.weight":       "layer1.0.conv1.weight",
		"9.shortcut.1.variance": "layer2.0.downsample.1.running_var",
		"19.body.4.gain":        "layer4.1.bn2.weight",
	} {
		if got := all(ours); got != theirs {
			t.Errorf("%s: %s, want %s", ours, got, theirs)
		}
	}
}

// The numbers of parameters and tensors are those of torchvision.
func TestImageNetModels(t *testing.T) {
	for name, c := range map[string]struct {
		layers          []nn.Layer
		names           func(bool) func(string) string
		head            string
		params, tensors int
		some            map[string]string
	}{
		"ResNet34": {ResNet34(1000), ResNet34Names, ResNet34Head, 21_797_672, 182, map[string]string{"35.body.4.gain": "layer4.2.bn2.weight"}},
		"ResNet50": {ResNet50(1000), ResNet50Names, ResNet50Head, 25_557_032, 267, map[string]string{"5.shortcut.0.weight": "layer1.0.downsample.0.weight", "35.body.6.weight": "layer4.2.conv3.weight"}},
		"MobileNet": {MobileNet(1000), MobileNetNames, MobileNetHead, 3_504_872, 262, map[string]string{
			"2.1.weight": "features.1.conv.1.weight", "3.0.1.mean": "features.2.conv.0.1.running_mean", "4.body.3.gain": "features.3.conv.3.weight",
		}},
		"MobileNet, timm": {MobileNet(1000), MobileNetTimmNames, MobileNetHead, 3_504_872, 262, map[string]string{
			"2.1.weight": "blocks.0.0.conv_pw.weight", "3.0.1.mean": "blocks.1.0.bn1.running_mean", "4.body.3.gain": "blocks.1.1.bn3.weight",
		}},
		"EfficientNet": {EfficientNet(1000), EfficientNetNames, EfficientNetHead, 5_288_548, 311, map[string]string{
			"2.1.3.weight": "blocks.0.0.se.conv_reduce.weight", "6.body.0.0.weight": "blocks.2.1.conv_pw.weight",
		}},
	} {
		n, err := nn.New(nn.Config{Input: []int{3, 32, 32}, Layers: c.layers, Rand: synth.Rand(1)})
		if err != nil {
			t.Fatal(err)
		}
		if n.NumParams() != c.params {
			t.Errorf("%s: %d parameters, want %d", name, n.NumParams(), c.params)
		}
		seen, all, body := map[string]bool{}, c.names(true), c.names(false)
		for _, p := range n.Params() {
			theirs := all(p.Name)
			if theirs == "" || seen[theirs] {
				t.Errorf("%s: %s: name %q is missing or exists twice", name, p.Name, theirs)
			}
			seen[theirs] = true
			if (body(p.Name) == "") != strings.HasPrefix(p.Name, c.head+".") {
				t.Errorf("%s: %s is %q without the last layer", name, p.Name, body(p.Name))
			}
		}
		if len(seen) != c.tensors {
			t.Errorf("%s: %d tensors, want %d", name, len(seen), c.tensors)
		}
		for ours, theirs := range c.some {
			if all(ours) != theirs {
				t.Errorf("%s: %s: %s, want %s", name, ours, all(ours), theirs)
			}
		}
	}
}
