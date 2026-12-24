package models

import (
	"context"
	"testing"

	"github.com/breskos/gopher-deep/data"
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

// BenchmarkFitTokens trains on 64 samples of 48 tokens per operation.
func BenchmarkFitTokens(b *testing.B) {
	const samples, steps = 64, 48
	tokens := make([]int, samples*steps+1)
	for i := range tokens {
		tokens[i] = 2 + i*i%28
	}
	next, err := data.NextTokens(tokens, steps, steps)
	if err != nil {
		b.Fatal(err)
	}
	for _, a := range []struct {
		name   string
		layers func() []nn.Layer
	}{
		{"LanguageModel", func() []nn.Layer { return LanguageModel(30, TransformerConfig{Width: 48, Heads: 4, Blocks: 2}) }},
		{"GRU", func() []nn.Layer { return []nn.Layer{nn.Embedding(30, 48), nn.GRU(64), nn.Dense(30)} }},
	} {
		b.Run(a.name, func(b *testing.B) {
			n, err := nn.New(nn.Config{Input: []int{steps}, Layers: a.layers(), Rand: synth.Rand(1)})
			if err != nil {
				b.Fatal(err)
			}
			b.ReportAllocs()
			b.ResetTimer()
			if _, err := nn.Fit(context.Background(), n, next, nil, nn.FitConfig{Epochs: b.N, BatchSize: 16, Rand: synth.Rand(1)}); err != nil {
				b.Fatal(err)
			}
			b.ReportMetric(samples*steps*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
		})
	}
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

// BenchmarkGenerate writes 100 tokens per operation.
func BenchmarkGenerate(b *testing.B) {
	n, err := nn.New(nn.Config{Input: []int{128}, Layers: LanguageModel(200, TransformerConfig{}), Rand: synth.Rand(1)})
	if err != nil {
		b.Fatal(err)
	}
	for range b.N {
		if _, err := Generate(context.Background(), n, []int{2}, GenerateConfig{Rand: synth.Rand(1)}); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(100*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
}

// BenchmarkMobileNet classifies one image of 224×224 pixels.
func BenchmarkMobileNet(b *testing.B) {
	for name, layers := range map[string]func(int) []nn.Layer{"MobileNet": MobileNet, "ResNet18": ResNet18} {
		b.Run(name, func(b *testing.B) {
			n, err := nn.New(nn.Config{Input: []int{3, 224, 224}, Layers: layers(1000), Rand: synth.Rand(1)})
			if err != nil {
				b.Fatal(err)
			}
			x, err := tensor.New(3, 224, 224)
			if err != nil {
				b.Fatal(err)
			}
			b.ResetTimer()
			for range b.N {
				if _, err := n.Predict(x); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
