package graphs_test

import (
	"context"
	"fmt"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/graphs"
	"github.com/breskos/gopher-deep/nn"
)

// Small graphs, such as molecules, become samples of equal size with Shape.Pack.
func ExampleShapeOf() {
	molecules := []graphs.Graph{
		{Nodes: [][]float32{{1}, {0}, {1}}, Links: [][2]int{{0, 1}, {1, 2}}},
		{Nodes: [][]float32{{0}, {1}}, Links: [][2]int{{0, 1}}},
	}
	shape, err := graphs.ShapeOf(molecules)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("at most %d nodes with %d value, at most %d links per node\n", shape.Nodes, shape.Values, shape.Links)
	// Output: at most 3 nodes with 1 value, at most 2 links per node
}

// Classifier sorts whole graphs into classes.
func ExampleClassifier() {
	ctx := context.Background()
	molecules := []graphs.Graph{
		{Nodes: [][]float32{{1}, {0}, {1}}, Links: [][2]int{{0, 1}, {1, 2}}},
		{Nodes: [][]float32{{0}, {1}}, Links: [][2]int{{0, 1}}},
	}
	classes := []int{1, 0}
	shape, err := graphs.ShapeOf(molecules)
	if err != nil {
		fmt.Println(err)
		return
	}
	x, err := shape.Pack(molecules)
	if err != nil {
		fmt.Println(err)
		return
	}
	set, err := data.Classification(x, classes)
	if err != nil {
		fmt.Println(err)
		return
	}
	net, err := nn.New(nn.Config{Input: shape.Input(), Layers: graphs.Classifier(2, 32, 3, shape)})
	if err != nil {
		fmt.Println(err)
		return
	}
	if _, err := nn.Fit(ctx, net, set, nil, nn.FitConfig{Epochs: 50}); err != nil {
		fmt.Println(err)
	}
}
