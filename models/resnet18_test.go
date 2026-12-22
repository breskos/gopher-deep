package models

import (
	"slices"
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
