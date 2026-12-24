package vision_test

import (
	"context"
	"fmt"
	"image"
	"log"

	"github.com/breskos/gopher-deep/vision"
)

func ExampleModel_Classify() {
	m, err := vision.Load("clip-vit-base-patch32", vision.Config{})
	if err != nil {
		log.Fatal(err)
	}
	var img image.Image // a photo, for example from image.Decode
	labels := []string{"a photo of a cat", "a photo of a dog"}
	shares, err := m.Classify(context.Background(), img, labels)
	if err != nil {
		log.Fatal(err)
	}
	for i, label := range labels {
		fmt.Printf("%.2f %s\n", shares[i], label)
	}
}

func ExampleSimilarity() {
	m, err := vision.Load("clip-vit-base-patch32", vision.Config{})
	if err != nil {
		log.Fatal(err)
	}
	ctx := context.Background()
	var img image.Image // a photo
	photo, err := m.Image(ctx, img)
	if err != nil {
		log.Fatal(err)
	}
	words, err := m.Text(ctx, "a dog on the beach")
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(vision.Similarity(photo, words))
}
