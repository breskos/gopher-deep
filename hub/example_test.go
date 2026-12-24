package hub_test

import (
	"context"
	"fmt"
	"log"
	"os"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/hub"
	"github.com/breskos/gopher-deep/nn"
)

// Says what is on a photo.
func ExamplePhotos() {
	net, err := hub.Photos(context.Background(), "efficientnet", hub.PhotoConfig{Config: hub.Config{Progress: os.Stderr}})
	if err != nil {
		log.Fatal(err)
	}
	x, err := data.ReadImage("photo.jpg", hub.PhotoSize())
	if err != nil {
		log.Fatal(err)
	}
	label, err := net.Classify(x)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(label)
}

// Teaches a network your own classes.
func ExamplePhotos_ownClasses() {
	ctx := context.Background()
	photos, labels, err := data.ImageFolder("pets", hub.PhotoSize())
	if err != nil {
		log.Fatal(err)
	}
	net, err := hub.Photos(ctx, "resnet18", hub.PhotoConfig{Labels: labels})
	if err != nil {
		log.Fatal(err)
	}
	// Only the last layer learns, so the others are computed once per photo.
	if _, err := nn.Fit(ctx, net, photos, nil, nn.FitConfig{Epochs: 10, BatchSize: 8, LearningRate: 0.002, CacheFrozen: true}); err != nil {
		log.Fatal(err)
	}
}
