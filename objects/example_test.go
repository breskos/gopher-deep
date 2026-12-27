package objects_test

import (
	"context"
	"fmt"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/objects"
)

// Overlap compares a found box with the right one: 1 is the same place, 0 none in common.
func ExampleBox_Overlap() {
	found := objects.Box{X: 0.1, Y: 0.1, Width: 0.4, Height: 0.4}
	want := objects.Box{X: 0.2, Y: 0.1, Width: 0.4, Height: 0.4}
	fmt.Printf("%.2f\n", found.Overlap(want))
	// Output: 0.60
}

// A detector learns from images with boxes and then finds things in new images.
func ExampleDetector() {
	ctx := context.Background()
	size := data.ImageSize{Width: 128, Height: 128}
	set, labels, err := objects.ReadCOCO("annotations.json", "images", size)
	if err != nil {
		fmt.Println(err)
		return
	}
	net, err := nn.New(nn.Config{Input: size.Shape(), Layers: objects.Detector(len(labels), 16)})
	if err != nil {
		fmt.Println(err)
		return
	}
	if _, err := nn.Fit(ctx, net, set, nil, nn.FitConfig{Loss: objects.Loss, Epochs: 30}); err != nil {
		fmt.Println(err)
		return
	}
	image, err := data.ReadImage("street.jpg", size)
	if err != nil {
		fmt.Println(err)
		return
	}
	found, err := objects.Find(net, image, 0.3)
	if err != nil {
		fmt.Println(err)
		return
	}
	for _, o := range found {
		fmt.Printf("%s at %.2f, %.2f (%.0f %%)\n", labels[o.Class], o.X, o.Y, 100*o.Score)
	}
}
