package models

import (
	"bytes"
	"context"
	"errors"
	"testing"

	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
)

func TestDigits(t *testing.T) {
	if testing.Short() {
		t.Skip("trains real networks")
	}
	train, err := synth.Digits(3000, 1)
	if err != nil {
		t.Fatal(err)
	}
	test, err := synth.Digits(1000, 2)
	if err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		name   string
		layers []nn.Layer
		epochs int
		want   float64
	}{
		{"CNN", CNN(10), 5, 0.96},
		{"ResNet", ResNet(10, 1, 8), 3, 0.96},
	} {
		t.Run(c.name, func(t *testing.T) {
			t.Parallel()
			n, err := nn.New(nn.Config{Input: []int{1, synth.DigitSize, synth.DigitSize}, Layers: c.layers, Rand: synth.Rand(1)})
			if err != nil {
				t.Fatal(err)
			}
			h, err := nn.Fit(context.Background(), n, train, nil, nn.FitConfig{Epochs: c.epochs, LearningRate: 0.003, Schedule: nn.CosineDecay(c.epochs), Rand: synth.Rand(2)})
			if err != nil {
				t.Fatal(err)
			}
			e, err := nn.Evaluate(context.Background(), n, test)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%v: accuracy %.4f, last epoch %v", n, e.Accuracy, h.Epochs[len(h.Epochs)-1].Duration)
			if e.Accuracy < c.want {
				t.Errorf("accuracy %.4f, want at least %.2f", e.Accuracy, c.want)
			}

			// Weights as int8 make the file smaller and hardly change the result.
			var full, small bytes.Buffer
			if err := errors.Join(persist.WriteNetwork(&full, n), persist.WriteCompact(&small, n)); err != nil {
				t.Fatal(err)
			}
			m, err := persist.ReadNetwork(bytes.NewReader(small.Bytes()), int64(small.Len()))
			if err != nil {
				t.Fatal(err)
			}
			compact, err := nn.Evaluate(context.Background(), m, test)
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("int8: accuracy %.4f, %d instead of %d bytes", compact.Accuracy, small.Len(), full.Len())
			if compact.Accuracy < e.Accuracy-0.005 {
				t.Errorf("accuracy %.4f with int8 weights, %.4f without", compact.Accuracy, e.Accuracy)
			}
		})
	}
}

func TestShapes(t *testing.T) {
	for _, input := range [][]int{{3, 32, 32}, {1, 17, 23}} {
		if _, err := nn.New(nn.Config{Input: input, Layers: ResNet(4, 2, 4)}); err != nil {
			t.Errorf("ResNet %v: %v", input, err)
		}
		if _, err := nn.New(nn.Config{Input: input, Layers: CNN(4)}); err != nil {
			t.Errorf("CNN %v: %v", input, err)
		}
	}
}
