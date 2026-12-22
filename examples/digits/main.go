// Command digits trains a convolutional network to recognize digits. Without
// arguments it uses generated images; with -data it reads the MNIST files.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"os/signal"
	"path/filepath"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

func main() {
	dir := flag.String("data", "", "folder with the four MNIST files (*.gz); empty uses generated digits")
	out := flag.String("out", "digits.safetensors", "where to store the trained network")
	epochs := flag.Int("epochs", 5, "passes over the training data")
	compact := flag.Bool("compact", false, "store the weights as int8 for a smaller file")
	flag.Parse()
	// Ctrl-C ends the training cleanly.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, *dir, *out, *epochs, *compact); err != nil {
		log.Fatal(err)
	}
}

func load(dir string) (train, test data.Dataset, err error) {
	if dir == "" {
		if train, err = synth.Digits(6000, 1); err != nil {
			return nil, nil, err
		}
		test, err = synth.Digits(1000, 2)
		return train, test, err
	}
	file := func(name string) string { return filepath.Join(dir, name) }
	if train, err = data.LoadMNIST(file("train-images-idx3-ubyte.gz"), file("train-labels-idx1-ubyte.gz")); err != nil {
		return nil, nil, err
	}
	test, err = data.LoadMNIST(file("t10k-images-idx3-ubyte.gz"), file("t10k-labels-idx1-ubyte.gz"))
	return train, test, err
}

func run(ctx context.Context, dir, out string, epochs int, compact bool) error {
	rng := rand.New(rand.NewPCG(1, 2))
	all, test, err := load(dir)
	if err != nil {
		return err
	}
	train, val, err := data.Split(all, 0.1, rng)
	if err != nil {
		return err
	}
	// Moving the images a little gives new variants in every epoch.
	train = data.Apply(train, rng, data.Shift(2))

	net, err := nn.New(nn.Config{
		Input:  []int{1, 28, 28},
		Layers: models.CNN(10),
		Labels: []string{"0", "1", "2", "3", "4", "5", "6", "7", "8", "9"},
		Rand:   rng,
	})
	if err != nil {
		return err
	}
	if err := net.WriteSummary(os.Stdout); err != nil {
		return err
	}
	if _, err := nn.Fit(ctx, net, train, val, nn.FitConfig{
		Epochs:       epochs,
		LearningRate: 0.003,
		Schedule:     nn.CosineDecay(epochs),
		Rand:         rng,
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %d  loss %.4f  validation %.2f %%  %.1fs\n", s.Epoch, s.TrainLoss, 100*s.ValAccuracy, s.Duration.Seconds())
			return true
		},
	}); err != nil {
		return err
	}
	e, err := nn.Evaluate(ctx, net, test)
	if err != nil {
		return err
	}
	fmt.Printf("test accuracy %.2f %% on %d images\n", 100*e.Accuracy, e.Samples)
	save := persist.SaveNetwork
	if compact {
		save = persist.SaveCompact
	}
	if err := save(out, net); err != nil {
		return err
	}

	b, err := test.Batch([]int{0, 1, 2})
	if err != nil {
		return err
	}
	for i, class := range b.Classes {
		img, err := b.X.Row(i)
		if err != nil {
			return err
		}
		label, err := net.Classify(img)
		if err != nil {
			return err
		}
		draw(img)
		fmt.Printf("this is a %d, the network says %s\n", class, label)
	}
	return nil
}

// draw prints an image, two rows of pixels per line.
func draw(img *tensor.Tensor) {
	const shades = " .:-=+*#%@"
	h, w := img.Dim(1), img.Dim(2)
	for y := 0; y+1 < h; y += 2 {
		for x := range w {
			v := (img.Data()[y*w+x] + img.Data()[(y+1)*w+x]) / 2
			fmt.Printf("%c", shades[min(max(int(v*9), 0), 9)])
		}
		fmt.Println()
	}
}
