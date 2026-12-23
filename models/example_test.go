package models_test

import (
	"fmt"

	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
)

// Architectures are lists of layers, so you can use them as they are or change
// them.
func ExampleCNN() {
	net, err := nn.New(nn.Config{Input: []int{1, 28, 28}, Layers: models.CNN(10)})
	if err != nil {
		panic(err)
	}
	fmt.Println(net.Output(), net.NumParams())
	// Output: [10] 52138
}
