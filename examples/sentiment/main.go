// Command sentiment learns whether a short review is positive or negative. The
// order of the words matters: "not good", "but".
package main

import (
	"context"
	"encoding/json"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
)

const steps = 20 // tokens per review

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	dir, err := os.MkdirTemp("", "sentiment")
	if err != nil {
		return err
	}
	defer func() { _ = os.RemoveAll(dir) }()
	model, vocabulary := filepath.Join(dir, "model.safetensors"), filepath.Join(dir, "vocabulary.json")
	if err := train(model, vocabulary); err != nil {
		return err
	}
	return predict(model, vocabulary)
}

func train(model, vocabulary string) error {
	rng := rand.New(rand.NewPCG(1, 2))
	texts, classes := synth.Reviews(3000, 1)
	v, err := data.NewVocabulary(data.Words, texts, 0)
	if err != nil {
		return err
	}
	set, err := v.Texts(texts, classes, steps)
	if err != nil {
		return err
	}
	train, val, err := data.Split(set, 0.1, rng)
	if err != nil {
		return err
	}
	net, err := nn.New(nn.Config{
		Input:  []int{steps},
		Layers: models.TextCNN(v.Len(), 2),
		Labels: []string{"negative", "positive"},
		Rand:   rng,
	})
	if err != nil {
		return err
	}
	if _, err := nn.Fit(context.Background(), net, train, val, nn.FitConfig{
		Epochs: 5,
		Rand:   rng,
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %d  loss %.4f  validation %.1f %%\n", s.Epoch, s.TrainLoss, 100*s.ValAccuracy)
			return true
		},
	}); err != nil {
		return err
	}
	// Predictions need the network and the vocabulary.
	if err := persist.SaveNetwork(model, net); err != nil {
		return err
	}
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return os.WriteFile(vocabulary, b, 0o644)
}

func predict(model, vocabulary string) error {
	net, err := persist.LoadNetwork(model)
	if err != nil {
		return err
	}
	b, err := os.ReadFile(vocabulary)
	if err != nil {
		return err
	}
	var v data.Vocabulary
	if err := json.Unmarshal(b, &v); err != nil {
		return err
	}
	for _, text := range []string{
		"The pizza was good.",
		"The pizza was not good.",
		"The pizza was not good but the staff was friendly.",
		"The room was lovely but the soup was really awful.",
		"The soup was not bad and the music was nice.",
	} {
		x, err := v.Input(text, net.Input()[0])
		if err != nil {
			return err
		}
		label, err := net.Classify(x)
		if err != nil {
			return err
		}
		fmt.Printf("%-8s  %s\n", label, text)
	}
	return nil
}
