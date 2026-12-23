// Command pictures draws the images of the README and the guides. All seeds are
// fixed, so it draws the same ones again.
//
//	go run ./internal/cmd/pictures -out docs/pictures
package main

import (
	"context"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/draw"
	"image/png"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/explain"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func main() {
	out := flag.String("out", "docs/pictures", "folder for the images")
	flag.Parse()
	for name, draw := range map[string]func(dir string) error{"learning": learning, "digits": digits} {
		if err := draw(*out); err != nil {
			log.Fatalf("%s: %v", name, err)
		}
	}
}

// palette has one color per spiral arm.
var palette = [3][3]float64{{0, 125, 156}, {230, 126, 34}, {142, 68, 173}}

const (
	side   = 400 // pixels of a panel
	gap    = 20
	detail = 3 // points per pixel and direction, for smooth edges
)

// learning draws what a network thinks of every point of the plane, before,
// during and after the training.
func learning(dir string) error {
	x, classes, err := synth.Spirals(3000, 3, 1)
	if err != nil {
		return err
	}
	set, err := data.Classification(x, classes)
	if err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(1, 2))
	train, val, err := data.Split(set, 0.2, rng)
	if err != nil {
		return err
	}
	net, err := nn.New(nn.Config{
		Input:  []int{2},
		Layers: []nn.Layer{nn.Dense(64), nn.ReLU(), nn.Dense(64), nn.ReLU(), nn.Dense(3)},
		Rand:   rng,
	})
	if err != nil {
		return err
	}
	var panels []image.Image
	var failed error
	history, err := nn.Fit(context.Background(), net, train, val, nn.FitConfig{
		LearningRate: 0.003, Epochs: 40, Rand: rng,
		OnEpoch: func(s nn.EpochStats) bool {
			if s.Epoch == 0 || s.Epoch == 2 || s.Epoch == 39 {
				p, err := plane(net, x, classes)
				panels, failed = append(panels, p), err
				fmt.Printf("learning.png: epoch %d, validation accuracy %.1f %%\n", s.Epoch+1, 100*s.ValAccuracy)
			}
			return failed == nil
		},
	})
	if err != nil {
		return err
	}
	if failed != nil {
		return failed
	}
	var time float64
	for _, e := range history.Epochs {
		time += e.Duration.Seconds()
	}
	fmt.Printf("learning.png: %.1f s of training\n", time)
	return save(filepath.Join(dir, "learning.png"), row(panels))
}

// plane colors every point by the probabilities of the classes and draws some
// of the samples on top.
func plane(net *nn.Network, x *tensor.Tensor, classes []int) (image.Image, error) {
	const n = side * detail
	points := make([]float32, 0, 2*n*n)
	for i := range n * n {
		points = append(points, float32(2.3*(float64(i%n)+0.5)/n-1.15), float32(1.15-2.3*(float64(i/n)+0.5)/n))
	}
	grid, err := tensor.FromSlice(points, n*n, 2)
	if err != nil {
		return nil, err
	}
	scores, err := net.PredictBatch(grid)
	if err != nil {
		return nil, err
	}
	sum := make([][3]float64, side*side)
	for i := range n * n {
		at := i/n/detail*side + i%n/detail
		share := softmax(scores.Data()[3*i : 3*i+3])
		for c, p := range share {
			for k := range 3 {
				// Pale colors, so that the samples stand out.
				sum[at][k] += p * (255 - 0.45*(255-palette[c][k])) / (detail * detail)
			}
		}
	}
	img := image.NewRGBA(image.Rect(0, 0, side, side))
	for i, v := range sum {
		img.Set(i%side, i/side, rgb(v, 1))
	}
	for s := 0; s < len(classes); s += 5 {
		px := (float64(x.Data()[2*s]) + 1.15) / 2.3 * side
		py := (1.15 - float64(x.Data()[2*s+1])) / 2.3 * side
		disc(img, px, py, 2.6, palette[classes[s]])
	}
	return img, nil
}

func softmax(v []float32) (p [3]float64) {
	var sum float64
	for i, a := range v {
		p[i] = math.Exp(float64(a - max(v[0], v[1], v[2])))
		sum += p[i]
	}
	for i := range p {
		p[i] /= sum
	}
	return p
}

func rgb(v [3]float64, alpha float64) color.NRGBA {
	return color.NRGBA{R: uint8(v[0] + 0.5), G: uint8(v[1] + 0.5), B: uint8(v[2] + 0.5), A: uint8(255*alpha + 0.5)}
}

// disc draws a filled circle with a soft edge.
func disc(img draw.Image, x, y, r float64, c [3]float64) {
	for py := int(y - r - 1); py <= int(y+r+1); py++ {
		for px := int(x - r - 1); px <= int(x+r+1); px++ {
			a := min(1, max(0, r+0.5-math.Hypot(float64(px)+0.5-x, float64(py)+0.5-y)))
			draw.Draw(img, image.Rect(px, py, px+1, py+1), image.NewUniform(rgb(c, a)), image.Point{}, draw.Over)
		}
	}
}

// row puts images side by side on a transparent background.
func row(images []image.Image) image.Image {
	w, h := -gap, 0
	for _, m := range images {
		w, h = w+gap+m.Bounds().Dx(), max(h, m.Bounds().Dy())
	}
	out := image.NewNRGBA(image.Rect(0, 0, w, h))
	x := 0
	for _, m := range images {
		draw.Draw(out, image.Rect(x, 0, x+m.Bounds().Dx(), h), m, m.Bounds().Min, draw.Src)
		x += m.Bounds().Dx() + gap
	}
	return out
}

func save(path string, img image.Image) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := png.Encode(f, img); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

// digits trains a network on images and draws where it looks and how it
// arranges the samples.
func digits(dir string) error {
	ctx := context.Background()
	train, err := synth.Digits(3000, 1)
	if err != nil {
		return err
	}
	test, err := synth.Digits(600, 2)
	if err != nil {
		return err
	}
	labels := []string{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"}
	rng := rand.New(rand.NewPCG(3, 4))
	net, err := nn.New(nn.Config{Input: []int{1, 28, 28}, Layers: models.CNN(10), Labels: labels, Rand: rng})
	if err != nil {
		return err
	}
	if _, err := nn.Fit(ctx, net, train, nil, nn.FitConfig{Epochs: 8, Rand: rng}); err != nil {
		return err
	}
	e, err := nn.Evaluate(ctx, net, test)
	if err != nil {
		return err
	}
	fmt.Printf("explain.png, map.svg: accuracy %.1f %%\n", 100*e.Accuracy)

	all, err := test.Batch(indices(test.Len()))
	if err != nil {
		return err
	}
	var images []image.Image
	for class := range 6 {
		i := first(all.Classes, class+2)
		x, err := tensor.FromSlice(all.X.Data()[i*28*28:(i+1)*28*28], 1, 28, 28)
		if err != nil {
			return err
		}
		heat, err := explain.IntegratedGradients(net, x, nil, class+2, 50)
		if err != nil {
			return err
		}
		img, err := explain.Overlay(x, heat)
		if err != nil {
			return err
		}
		images = append(images, enlarge(img, 6))
	}
	if err := save(filepath.Join(dir, "explain.png"), row(images)); err != nil {
		return err
	}

	layers := net.Layers()
	features, err := explain.Features(ctx, net, test, layers[len(layers)-2].Name)
	if err != nil {
		return err
	}
	points, err := explain.TSNE(ctx, features, explain.TSNEConfig{Rand: rng})
	if err != nil {
		return err
	}
	f, err := os.Create(filepath.Join(dir, "map.svg"))
	if err != nil {
		return err
	}
	if err := explain.WriteMap(f, points, all.Classes, labels); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

func indices(n int) []int {
	list := make([]int, n)
	for i := range list {
		list[i] = i
	}
	return list
}

func first(classes []int, class int) int {
	for i, c := range classes {
		if c == class {
			return i
		}
	}
	return 0
}

// enlarge repeats every pixel.
func enlarge(m image.Image, n int) image.Image {
	b := m.Bounds()
	out := image.NewNRGBA(image.Rect(0, 0, n*b.Dx(), n*b.Dy()))
	for y := range n * b.Dy() {
		for x := range n * b.Dx() {
			out.Set(x, y, m.At(b.Min.X+x/n, b.Min.Y+y/n))
		}
	}
	return out
}
