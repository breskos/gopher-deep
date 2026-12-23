package onnx_test

import (
	"bytes"
	"fmt"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/onnx"
)

// Writes a network for other programs. Save writes it to a file.
func ExampleWrite() {
	net, err := nn.New(nn.Config{Input: []int{4}, Layers: []nn.Layer{nn.Dense(8), nn.ReLU(), nn.Dense(3)}})
	if err != nil {
		panic(err)
	}
	var file bytes.Buffer
	err = onnx.Write(&file, net)
	fmt.Println(file.Len() > 0, err)
	// Output: true <nil>
}

// Reads a network of another program and prepares it for a task of its own. Load
// does the same with the name of a file.
func ExampleRead() {
	trained, err := nn.New(nn.Config{Input: []int{4}, Layers: []nn.Layer{nn.Dense(8), nn.ReLU(), nn.Dense(3)}})
	if err != nil {
		panic(err)
	}
	var file bytes.Buffer
	if err := onnx.Write(&file, trained); err != nil {
		panic(err)
	}
	net, err := onnx.Read(&file, onnx.Config{Head: []nn.Layer{nn.Dense(2)}, Labels: []string{"no", "yes"}})
	if err != nil {
		panic(err)
	}
	fmt.Println(net.Input(), net.Output(), net.Labels())
	// Output: [4] [2] [no yes]
}
