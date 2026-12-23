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
