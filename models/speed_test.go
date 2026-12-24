package models

import (
	"context"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// BenchmarkTrainResNet18 trains ResNet-18 on 16 images of 112×112 pixels per operation.
func BenchmarkTrainResNet18(b *testing.B) {
	const batch, size = 16, 112
	x, err := tensor.New(batch, 3, size, size)
	if err != nil {
		b.Fatal(err)
	}
	rng := synth.Rand(1)
	for i := range x.Data() {
		x.Data()[i] = float32(rng.NormFloat64())
	}
	classes := make([]int, batch)
	for i := range classes {
		classes[i] = i % 10
	}
	set, err := data.Classification(x, classes)
	if err != nil {
		b.Fatal(err)
	}
	n, err := nn.New(nn.Config{Input: []int{3, size, size}, Layers: ResNet18(10), Rand: synth.Rand(1)})
	if err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	if _, err := nn.Fit(context.Background(), n, set, nil, nn.FitConfig{Epochs: b.N, BatchSize: batch, Rand: synth.Rand(1)}); err != nil {
		b.Fatal(err)
	}
	b.ReportMetric(batch*float64(b.N)/b.Elapsed().Seconds(), "images/s")
}

// BenchmarkTrainTransformer trains a language model of width 256 with 4 blocks on 16
// samples of 128 tokens per operation.
func BenchmarkTrainTransformer(b *testing.B) {
	const samples, steps = 16, 128
	tokens := make([]int, samples*steps+1)
	for i := range tokens {
		tokens[i] = 2 + i*i%500
	}
	next, err := data.NextTokens(tokens, steps, steps)
	if err != nil {
		b.Fatal(err)
	}
	n, err := nn.New(nn.Config{Input: []int{steps}, Layers: LanguageModel(512, TransformerConfig{Width: 256, Heads: 4, Blocks: 4}), Rand: synth.Rand(1)})
	if err != nil {
		b.Fatal(err)
	}
	b.ResetTimer()
	if _, err := nn.Fit(context.Background(), n, next, nil, nn.FitConfig{Epochs: b.N, BatchSize: samples, Rand: synth.Rand(1)}); err != nil {
		b.Fatal(err)
	}
	b.ReportMetric(samples*steps*float64(b.N)/b.Elapsed().Seconds(), "tokens/s")
}
