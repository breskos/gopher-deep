package generate_test

import (
	"context"
	"fmt"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/generate"
)

// A diffusion model learns from images with classes and then draws new images of a
// chosen class.
func ExampleTrainDiffusion() {
	ctx := context.Background()
	size := data.ImageSize{Width: 28, Height: 28, Gray: true}
	set, labels, err := data.ImageFolder("digits", size) // digits/0/*.png … digits/9/*.png
	if err != nil {
		fmt.Println(err)
		return
	}
	train, val, err := data.Split(set, 0.1, nil)
	if err != nil {
		fmt.Println(err)
		return
	}
	d, _, err := generate.TrainDiffusion(ctx, train, val, generate.Config{Classes: len(labels)})
	if err != nil {
		fmt.Println(err)
		return
	}
	sevens, err := d.Sample(ctx, generate.SampleConfig{Classes: []int{7, 7, 7}})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(sevens.Shape()) // [3 1 28 28]
}
