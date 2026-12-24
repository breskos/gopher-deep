// Command generate learns to draw digits in three ways and writes a picture with
// the results of each.
package main

import (
	"context"
	"flag"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"log"
	"math"
	"math/rand/v2"
	"os"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/generate"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func main() {
	way := flag.String("way", "diffusion", "diffusion, vae or gan")
	epochs := flag.Int("epochs", 0, "passes over the training data (default: enough for the way)")
	width := flag.Int("width", 16, "size of the networks")
	out := flag.String("out", "digits.png", "file for the picture")
	flag.Parse()
	if err := run(*way, *epochs, *width, *out); err != nil {
		log.Fatal(err)
	}
}

const count = 500 // drawn digits for the evaluation

func run(way string, epochs, width int, out string) error {
	ctx, rng := context.Background(), rand.New(rand.NewPCG(1, 2))
	train, err := synth.Digits(4000, 1)
	if err != nil {
		return err
	}
	cfg := generate.Config{Width: width, Rand: rng, Fit: nn.FitConfig{Epochs: epochs, Progress: os.Stderr}}
	wanted := make([]int, count)
	for i := range wanted {
		wanted[i] = i % 10
	}
	var drawn *tensor.Tensor
	start := time.Now()
	switch way {
	case "diffusion":
		cfg.Classes = 10
		if epochs == 0 {
			cfg.Fit.Epochs = 10
		}
		d, _, err := generate.TrainDiffusion(ctx, train, nil, cfg)
		if err != nil {
			return err
		}
		fmt.Printf("trained in %v\n", time.Since(start).Round(time.Second))
		start = time.Now()
		if drawn, err = d.Sample(ctx, generate.SampleConfig{Classes: wanted, Rand: rng}); err != nil {
			return err
		}
	case "vae":
		if epochs == 0 {
			cfg.Fit.Epochs = 25
		}
		v, _, err := generate.TrainVAE(ctx, train, nil, cfg)
		if err != nil {
			return err
		}
		fmt.Printf("trained in %v\n", time.Since(start).Round(time.Second))
		start = time.Now()
		if drawn, err = v.Sample(ctx, generate.SampleConfig{Count: count, Rand: rng}); err != nil {
			return err
		}
	case "gan":
		if epochs == 0 {
			cfg.Fit.Epochs = 25
		}
		g, err := generate.TrainGAN(ctx, train, cfg)
		if err != nil {
			return err
		}
		fmt.Printf("trained in %v\n", time.Since(start).Round(time.Second))
		start = time.Now()
		if drawn, err = g.Sample(ctx, generate.SampleConfig{Count: count, Rand: rng}); err != nil {
			return err
		}
	default:
		return fmt.Errorf("unknown way %q", way)
	}
	fmt.Printf("%d digits drawn in %v\n", count, time.Since(start).Round(time.Millisecond))
	if err := judge(ctx, train, drawn, wanted, way == "diffusion"); err != nil {
		return err
	}
	return write(out, drawn)
}

// judge asks a classifier what it sees, and compares its features with those of
// real digits.
func judge(ctx context.Context, train data.Dataset, drawn *tensor.Tensor, wanted []int, ordered bool) error {
	rng := rand.New(rand.NewPCG(3, 4))
	net, err := nn.New(nn.Config{Input: []int{1, 28, 28}, Layers: models.CNN(10), Rand: rng})
	if err != nil {
		return err
	}
	if _, err := nn.Fit(ctx, net, train, nil, nn.FitConfig{Epochs: 5, Rand: rng}); err != nil {
		return err
	}
	digits, err := data.Classification(drawn, wanted)
	if err != nil {
		return err
	}
	if ordered {
		e, err := nn.Evaluate(ctx, net, digits)
		if err != nil {
			return err
		}
		fmt.Printf("%.1f %% show the digit that was asked for\n", 100*e.Accuracy)
	}
	fresh, err := synth.Digits(2000, 5)
	if err != nil {
		return err
	}
	features, err := net.Slice(0, len(net.Layers())-1) // without the last layer
	if err != nil {
		return err
	}
	a, _, err := nn.Outputs(ctx, features, fresh)
	if err != nil {
		return err
	}
	b, _, err := nn.Outputs(ctx, features, digits)
	if err != nil {
		return err
	}
	c, _, err := nn.Outputs(ctx, features, train)
	if err != nil {
		return err
	}
	distance, err := evaluation.Frechet(a, b)
	if err != nil {
		return err
	}
	best, err := evaluation.Frechet(a, c)
	if err != nil {
		return err
	}
	// The simple method draws every pixel from its mean and its spread.
	simple, err := pixels(train, rng)
	if err != nil {
		return err
	}
	if c, _, err = nn.Outputs(ctx, features, simple); err != nil {
		return err
	}
	plain, err := evaluation.Frechet(a, c)
	if err != nil {
		return err
	}
	fmt.Printf("distance to real digits %.2f; real ones among each other %.2f, pixels drawn on their own %.2f\n", distance, best, plain)
	return nil
}

// pixels draws images without knowing how pixels belong together.
func pixels(set data.Dataset, rng *rand.Rand) (data.Dataset, error) {
	all := make([]int, set.Len())
	for i := range all {
		all[i] = i
	}
	b, err := set.Batch(all)
	if err != nil {
		return nil, err
	}
	const size = synth.DigitSize * synth.DigitSize
	var mean, squares [size]float64
	for i, v := range b.X.Data() {
		mean[i%size] += float64(v) / float64(len(all))
		squares[i%size] += float64(v) * float64(v) / float64(len(all))
	}
	x, err := tensor.New(count, 1, synth.DigitSize, synth.DigitSize)
	if err != nil {
		return nil, err
	}
	for i := range x.Data() {
		m := mean[i%size]
		x.Data()[i] = float32(m + math.Sqrt(squares[i%size]-m*m)*rng.NormFloat64())
	}
	return data.Unlabeled(x)
}

// write saves the first 100 digits as a picture.
func write(path string, x *tensor.Tensor) error {
	const size, scale, side = synth.DigitSize, 2, 10
	img := image.NewGray(image.Rect(0, 0, side*size*scale, side*size*scale))
	for py := range side * size * scale {
		for px := range side * size * scale {
			row, col := py/scale, px/scale
			digit := row/size*side + col/size
			v := x.Data()[(digit*size+row%size)*size+col%size]
			img.SetGray(px, py, color.Gray{Y: uint8(255 * min(max(v, 0), 1))})
		}
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := png.Encode(f, img); err != nil {
		_ = f.Close()
		return err
	}
	fmt.Println("see", path)
	return f.Close()
}
