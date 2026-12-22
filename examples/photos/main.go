// Command photos teaches a pretrained ResNet-18 to tell your own classes of
// photos apart. It needs a folder with one subfolder per class and the file
// model.safetensors from https://huggingface.co/timm/resnet18.tv_in1k.
//
//	go run ./examples/photos -weights model.safetensors -data pets unknown.jpg
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"os/signal"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
)

func main() {
	weights := flag.String("weights", "", "pretrained weights, model.safetensors")
	dir := flag.String("data", "", "folder with one subfolder of photos per class")
	out := flag.String("out", "photos.safetensors", "where to store the trained network")
	epochs := flag.Int("epochs", 10, "passes over the photos")
	flag.Parse()
	if *weights == "" || *dir == "" {
		flag.Usage()
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, *weights, *dir, *out, *epochs, flag.Args()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, weights, dir, out string, epochs int, photos []string) error {
	rng := rand.New(rand.NewPCG(1, 2))
	size := data.ImageSize{Width: 224, Height: 224, Crop: true}
	all, labels, err := data.ImageFolder(dir, size)
	if err != nil {
		return err
	}
	// Reads all photos once; every 1,000 of them need 600 MB of memory.
	if all, err = data.InMemory(all); err != nil {
		return err
	}
	train, val, err := data.Split(all, 0.2, rng)
	if err != nil {
		return err
	}
	fmt.Printf("%d photos of %v\n", all.Len(), labels)

	net, err := nn.New(nn.Config{Input: size.Shape(), Layers: models.ResNet18(len(labels)), Labels: labels, Rand: rng})
	if err != nil {
		return err
	}
	// All layers but the last one keep what they have learned from ImageNet.
	if _, err := persist.LoadPretrained(weights, net, models.ResNet18Names(false)); err != nil {
		return err
	}
	if err := net.Freeze(); err != nil {
		return err
	}
	if err := net.Unfreeze(models.ResNet18Head); err != nil {
		return err
	}
	if _, err := nn.Fit(ctx, net, train, val, nn.FitConfig{
		Epochs:       epochs,
		BatchSize:    8, // many small steps, for folders with few photos
		LearningRate: 0.002,
		CacheFrozen:  true, // compute the frozen layers only once
		Rand:         rng,
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %d  loss %.4f  validation %.1f %%  %v\n", s.Epoch, s.TrainLoss, 100*s.ValAccuracy, s.Duration.Round(time.Second/10))
			return true
		},
	}); err != nil {
		return err
	}
	if err := persist.SaveNetwork(out, net); err != nil {
		return err
	}
	for _, path := range photos {
		x, err := data.ReadImage(path, size)
		if err != nil {
			return err
		}
		label, err := net.Classify(x)
		if err != nil {
			return err
		}
		fmt.Printf("%s: %s\n", path, label)
	}
	return nil
}
