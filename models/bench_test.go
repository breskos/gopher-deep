package models

import (
	"context"
	"testing"

	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

var architectures = []struct {
	name   string
	layers func() []nn.Layer
}{
	{"CNN", func() []nn.Layer { return CNN(10) }},
	{"ResNet", func() []nn.Layer { return ResNet(10, 1, 8) }},
}

func digitNet(b *testing.B, layers []nn.Layer) *nn.Network {
	b.Helper()
	n, err := nn.New(nn.Config{Input: []int{1, synth.DigitSize, synth.DigitSize}, Layers: layers, Rand: synth.Rand(1)})
	if err != nil {
		b.Fatal(err)
	}
	return n
}

// BenchmarkFit trains on 256 images per operation.
func BenchmarkFit(b *testing.B) {
	set, err := synth.Digits(256, 1)
	if err != nil {
		b.Fatal(err)
	}
	for _, a := range architectures {
		b.Run(a.name, func(b *testing.B) {
			n := digitNet(b, a.layers())
			b.ReportAllocs()
			b.ResetTimer()
			if _, err := nn.Fit(context.Background(), n, set, nil, nn.FitConfig{Epochs: b.N, Rand: synth.Rand(1)}); err != nil {
				b.Fatal(err)
			}
			b.ReportMetric(256*float64(b.N)/b.Elapsed().Seconds(), "images/s")
		})
	}
}

func BenchmarkPredict(b *testing.B) {
	x, err := tensor.New(1, synth.DigitSize, synth.DigitSize)
	if err != nil {
		b.Fatal(err)
	}
	for _, a := range architectures {
		b.Run(a.name, func(b *testing.B) {
			p := digitNet(b, a.layers()).NewPredictor()
			b.ReportAllocs()
			for range b.N {
				if _, err := p.Predict(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
