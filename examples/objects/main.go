// Command objects learns to find circles, squares and triangles in colorful
// images and writes a picture with frames around what it has found.
package main

import (
	"context"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"log"
	"math/rand/v2"
	"os"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/objects"
	"github.com/breskos/gopher-deep/tensor"
)

const size = 64 // width and height of the images

func main() {
	out := flag.String("out", "found.png", "file for the picture")
	flag.Parse()
	if err := run(*out); err != nil {
		log.Fatal(err)
	}
}

// scenes draws images and lists what is in them.
func scenes(n int, seed uint64) (*tensor.Tensor, *objects.Set, error) {
	x, all, err := synth.Scenes(n, size, 4, seed)
	if err != nil {
		return nil, nil, err
	}
	boxes := make([][]objects.Box, n)
	for i, scene := range all {
		for _, s := range scene {
			boxes[i] = append(boxes[i], objects.Box{X: s.X, Y: s.Y, Width: s.Width, Height: s.Height, Class: s.Kind})
		}
	}
	images, err := data.Unlabeled(x)
	if err != nil {
		return nil, nil, err
	}
	set, err := objects.NewSet(images, boxes, len(synth.ShapeNames))
	return x, set, err
}

func run(out string) error {
	ctx, rng := context.Background(), rand.New(rand.NewPCG(1, 2))
	_, train, err := scenes(2000, 1)
	if err != nil {
		return err
	}
	x, test, err := scenes(200, 2)
	if err != nil {
		return err
	}
	labels := synth.ShapeNames
	varied, err := train.Vary(rng, objects.Changes{Flip: true, Zoom: 1.2})
	if err != nil {
		return err
	}
	net, err := nn.New(nn.Config{Input: []int{3, size, size}, Layers: objects.Detector(len(labels), 8), Rand: rng})
	if err != nil {
		return err
	}
	const epochs = 15
	if _, err := nn.Fit(ctx, net, varied, test, nn.FitConfig{
		Epochs: epochs, BatchSize: 16, LearningRate: 0.004, Schedule: nn.CosineDecay(epochs), Rand: rng,
		Loss: objects.Loss, Metrics: []nn.Metric{objects.AP50},
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %2d  loss %.3f  AP50 %.3f\n", s.Epoch, s.TrainLoss, s.Metrics["AP50"])
			return true
		},
	}); err != nil {
		return err
	}
	e, err := objects.Evaluate(ctx, net, test)
	if err != nil {
		return err
	}
	fmt.Println()
	if err := e.WriteSummary(os.Stdout, labels); err != nil {
		return err
	}

	// Look for the things in one image.
	first, err := x.Row(0)
	if err != nil {
		return err
	}
	found, err := objects.Find(net, first, 0.4)
	if err != nil {
		return err
	}
	fmt.Println()
	for _, o := range found {
		fmt.Printf("%s at %.0f, %.0f, %.0f×%.0f pixels, score %.2f\n", labels[o.Class], o.X*size, o.Y*size, o.Width*size, o.Height*size, o.Score)
	}
	f, err := os.Create(out)
	if err != nil {
		return err
	}
	if err := png.Encode(f, objects.Draw(picture(first), found)); err != nil {
		_ = f.Close()
		return err
	}
	fmt.Println("see", out)
	return f.Close()
}

// picture turns a sample into an image, eight times as large.
func picture(x *tensor.Tensor) image.Image {
	const scale = 8
	img := image.NewRGBA(image.Rect(0, 0, scale*size, scale*size))
	for i := range scale * size * scale * size {
		px, py := i%(scale*size), i/(scale*size)
		at := py/scale*size + px/scale
		value := func(c int) uint8 { return uint8(255 * min(max(x.Data()[c*size*size+at], 0), 1)) }
		img.SetRGBA(px, py, color.RGBA{value(0), value(1), value(2), 255})
	}
	return img
}
