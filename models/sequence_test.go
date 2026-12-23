package models

import (
	"context"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
)

// forecastErrors returns the mean squared errors of a trained GRU and of two
// simple rules on the last 20 % of a series: the demand stays as it is, and it
// is the same as a day before.
func forecastErrors(t *testing.T, ahead int) (network, same, yesterday float64) {
	const steps = 24
	series, err := synth.Demand(24*200, 1)
	if err != nil {
		t.Fatal(err)
	}
	all, err := data.Windows(series, steps, ahead, 0)
	if err != nil {
		t.Fatal(err)
	}
	train, test, err := data.Cut(all, 0.2)
	if err != nil {
		t.Fatal(err)
	}
	n, err := nn.New(nn.Config{Input: []int{steps, 4}, Layers: GRU(1, 32), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	const epochs = 12
	if _, err := nn.Fit(context.Background(), n, train, nil, nn.FitConfig{Epochs: epochs, LearningRate: 0.005, ClipNorm: 1, Schedule: nn.CosineDecay(epochs), Rand: synth.Rand(2)}); err != nil {
		t.Fatal(err)
	}
	e, err := nn.Evaluate(context.Background(), n, test)
	if err != nil {
		t.Fatal(err)
	}
	for i := range test.Len() {
		b, err := test.Batch([]int{i})
		if err != nil {
			t.Fatal(err)
		}
		y := b.Y.Data()[0]
		d1, d2 := float64(y-b.X.Data()[4*(steps-1)]), float64(y-b.X.Data()[4*(ahead-1)])
		same, yesterday = same+d1*d1, yesterday+d2*d2
	}
	return e.Loss, same / float64(test.Len()), yesterday / float64(test.Len())
}

func TestForecast(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a real network")
	}
	t.Parallel()
	network, same, yesterday := forecastErrors(t, 3)
	t.Logf("mean squared error: GRU %.4f, same value %.4f, a day before %.4f", network, same, yesterday)
	if network > 0.5*min(same, yesterday) {
		t.Errorf("error %.4f, want at most half of the simple rules, %.4f and %.4f", network, same, yesterday)
	}
}

func TestReviews(t *testing.T) {
	if testing.Short() {
		t.Skip("trains real networks")
	}
	const steps = 20
	texts, classes := synth.Reviews(3000, 1)
	v, err := data.NewVocabulary(data.Words, texts, 0)
	if err != nil {
		t.Fatal(err)
	}
	train, err := v.Texts(texts, classes, steps)
	if err != nil {
		t.Fatal(err)
	}
	texts, classes = synth.Reviews(1000, 2)
	test, err := v.Texts(texts, classes, steps)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name      string
		layers    []nn.Layer
		low, high float64
	}{
		// Without the order of the words, the reviews cannot be understood.
		{"mean of words", []nn.Layer{nn.Embedding(v.Len(), 32), nn.MeanSteps(), nn.Dense(64), nn.ReLU(), nn.Dense(2)}, 0, 0.85},
		{"TextCNN", TextCNN(v.Len(), 2), 0.95, 1},
		{"TextTransformer", TextTransformer(v.Len(), 2, TransformerConfig{Width: 32, Heads: 4, Blocks: 2}), 0.95, 1},
		{"GRU", append([]nn.Layer{nn.Embedding(v.Len(), 32)}, GRU(2, 32)...), 0.95, 1},
		{"LSTM", []nn.Layer{nn.Embedding(v.Len(), 32), nn.LSTM(32), nn.LastStep(), nn.Dense(2)}, 0.95, 1},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			n, err := nn.New(nn.Config{Input: []int{steps}, Layers: c.layers, Rand: synth.Rand(1)})
			if err != nil {
				t.Fatal(err)
			}
			const epochs = 8
			h, err := nn.Fit(context.Background(), n, train, nil, nn.FitConfig{Epochs: epochs, LearningRate: 0.005, ClipNorm: 1, Schedule: nn.CosineDecay(epochs), Rand: synth.Rand(2)})
			if err != nil {
				t.Fatal(err)
			}
			e, err := nn.Evaluate(context.Background(), n, test)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%d parameters: accuracy %.4f, last epoch %v", n.NumParams(), e.Accuracy, h.Epochs[epochs-1].Duration)
			if e.Accuracy < c.low || e.Accuracy > c.high {
				t.Errorf("accuracy %.4f, want %.2f to %.2f", e.Accuracy, c.low, c.high)
			}
		})
	}
}
