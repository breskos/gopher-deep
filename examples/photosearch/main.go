// Command photosearch learns from images and sentences about them, and then
// finds the image that a sentence describes.
package main

import (
	"context"
	"fmt"
	"log"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/explain"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
)

const (
	size  = 32 // width and height of the images
	words = 8  // per sentence
)

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

// pairs draws images of two shapes and describes them. Images with the same
// sentence have the same class.
func pairs(n int, seed uint64, v *data.Vocabulary) (data.Dataset, *data.Vocabulary, error) {
	x, scenes, err := synth.Scenes(n, size, 2, seed)
	if err != nil {
		return nil, nil, err
	}
	texts := make([]string, n)
	for i, s := range scenes {
		texts[i] = synth.Describe(s)
	}
	if v == nil {
		if v, err = data.NewVocabulary(data.Words, texts, 100); err != nil {
			return nil, nil, err
		}
	}
	classes, _ := data.Classes(texts)
	pictures, err := data.Classification(x, classes)
	if err != nil {
		return nil, nil, err
	}
	sentences, err := v.Texts(texts, classes, words)
	if err != nil {
		return nil, nil, err
	}
	set, err := data.Join(pictures, sentences)
	return set, v, err
}

func run() error {
	ctx, rng := context.Background(), rand.New(rand.NewPCG(1, 2))
	train, v, err := pairs(8000, 1, nil)
	if err != nil {
		return err
	}
	test, _, err := pairs(200, 2, v)
	if err != nil {
		return err
	}
	// One network for images and one for sentences, with rows of the same size.
	net, err := nn.New(nn.Config{Input: []int{3*size*size + words}, Rand: rng, Layers: []nn.Layer{nn.Towers(
		nn.Input{Shape: []int{3, size, size}, Layers: images()},
		nn.Input{Shape: []int{words}, Layers: models.TextTransformer(v.Len(), 32, models.TransformerConfig{Dropout: -1})},
	)}})
	if err != nil {
		return err
	}
	const epochs = 12
	if _, err := nn.Fit(ctx, net, train, test, nn.FitConfig{
		Epochs: epochs, BatchSize: 128, LearningRate: 0.002, WarmupSteps: 100, ClipNorm: 1, Schedule: nn.CosineDecay(epochs), Rand: rng,
		Loss: nn.MatchPairs(0.1), Metrics: []nn.Metric{evaluation.MatchRate(1)},
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %2d  loss %.3f  right sentence for %.0f %% of the images\n", s.Epoch, s.TrainLoss, 100*s.Metrics["match 1"])
			return true
		},
	}); err != nil {
		return err
	}
	fmt.Println()

	eye, err := net.Tower(0)
	if err != nil {
		return err
	}
	reader, err := net.Tower(1)
	if err != nil {
		return err
	}
	pictures, scenes, err := synth.Scenes(2000, size, 2, 3)
	if err != nil {
		return err
	}
	rows, err := eye.PredictBatch(pictures)
	if err != nil {
		return err
	}
	index, err := explain.NewIndex(rows)
	if err != nil {
		return err
	}
	for _, question := range []string{"a red circle above a blue square", "a yellow triangle", "a green square left of a red triangle"} {
		row, err := ask(reader, v, question)
		if err != nil {
			return err
		}
		found, err := index.Search(row, 3)
		if err != nil {
			return err
		}
		fmt.Printf("%q finds images of\n", question)
		for _, m := range found {
			fmt.Printf("   %.2f  %s\n", m.Similarity, synth.Describe(scenes[m.Row]))
		}
	}
	return nil
}

// images returns the network for images.
func images() []nn.Layer {
	return []nn.Layer{
		nn.Conv(16, 3, nn.Stride(2), nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
		nn.Conv(32, 3, nn.Stride(2), nn.NoBias()), nn.BatchNorm(), nn.ReLU(),
		nn.Conv(64, 3, nn.NoBias()), nn.BatchNorm(), nn.ReLU(), nn.MaxPool(2),
		nn.Flatten(), nn.Dense(128), nn.ReLU(), nn.Dense(32),
	}
}

func ask(reader *nn.Network, v *data.Vocabulary, question string) ([]float32, error) {
	x, err := v.Input(question, words)
	if err != nil {
		return nil, err
	}
	return reader.Predict(x)
}
