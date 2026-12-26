// This example searches photos with words and sorts them into classes that are only named,
// with a pretrained CLIP model. It needs a Hugging Face model folder with the model, such as
// openai/clip-vit-base-patch32; docs/vision.md tells which files.
//
//	go run ./examples/photowords search clip-folder photos/ "a dog on the beach"
//	go run ./examples/photowords classify clip-folder photo.jpg "a cat" "a dog" "a bird"
//
// search shows the five photos of a folder that fit the words best, classify the share of
// every label for one photo. Photos may be JPEG, PNG or GIF.
package main

import (
	"context"
	"errors"
	"fmt"
	"image"
	_ "image/gif"
	_ "image/jpeg"
	_ "image/png"
	"log"
	"os"
	"os/signal"
	"path/filepath"
	"slices"
	"strings"

	"github.com/breskos/gopher-deep/vision"
)

func main() {
	log.SetFlags(0)
	if err := run(os.Args[1:]); err != nil {
		log.Fatal(err)
	}
}

func run(args []string) error {
	if len(args) < 4 {
		return errors.New(`usage: photowords search model-folder photo-folder "words", or photowords classify model-folder photo "label" "label"`)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	m, err := vision.Load(args[1], vision.Config{})
	if err != nil {
		return err
	}
	fmt.Println(m)
	switch args[0] {
	case "search":
		return search(ctx, m, args[2], strings.Join(args[3:], " "))
	case "classify":
		return classify(ctx, m, args[2], args[3:])
	}
	return fmt.Errorf("unknown command %q", args[0])
}

func open(path string) (image.Image, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	img, _, err := image.Decode(f)
	err = errors.Join(err, f.Close())
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return img, nil
}

func search(ctx context.Context, m *vision.Model, folder, words string) error {
	query, err := m.Text(ctx, words)
	if err != nil {
		return err
	}
	type hit struct {
		name       string
		similarity float64
	}
	var hits []hit
	entries, err := os.ReadDir(folder)
	if err != nil {
		return err
	}
	for _, e := range entries {
		img, err := open(filepath.Join(folder, e.Name()))
		if err != nil {
			continue // not a photo
		}
		v, err := m.Image(ctx, img)
		if err != nil {
			return err
		}
		hits = append(hits, hit{e.Name(), vision.Similarity(query, v)})
	}
	slices.SortFunc(hits, func(a, b hit) int {
		switch {
		case a.similarity > b.similarity:
			return -1
		case a.similarity < b.similarity:
			return 1
		}
		return strings.Compare(a.name, b.name)
	})
	for _, h := range hits[:min(5, len(hits))] {
		fmt.Printf("%.3f  %s\n", h.similarity, h.name)
	}
	if len(hits) == 0 {
		return fmt.Errorf("no photos in %s", folder)
	}
	return nil
}

func classify(ctx context.Context, m *vision.Model, path string, labels []string) error {
	img, err := open(path)
	if err != nil {
		return err
	}
	shares, err := m.Classify(ctx, img, labels)
	if err != nil {
		return err
	}
	for i, label := range labels {
		fmt.Printf("%5.1f %%  %s\n", 100*shares[i], label)
	}
	return nil
}
