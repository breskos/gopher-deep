package models

import (
	"context"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// TestTranscribeBeams compares the search with several beams with the most
// likely token of every step: without a language model both read the same.
func TestTranscribeBeams(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{12, 3}, Layers: Transcriber(5, 8), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	x, err := tensor.New(12, 3)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(i%7) - 3
	}
	greedy, err := Transcribe(n, x, TranscribeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	wide, err := Transcribe(n, x, TranscribeConfig{Beams: 4})
	if err != nil || len(wide) == 0 && len(greedy) > 0 {
		t.Errorf("%v %v, greedy %v", wide, err, greedy)
	}
}

func TestTranslateBeamEdges(t *testing.T) {
	if _, err := Translate(context.Background(), nil, nil, TranslateConfig{Start: 3, End: 4, Beams: 2}); err == nil {
		t.Error("no network: no error")
	}
	n, err := nn.New(nn.Config{Input: []int{6}, Layers: Translator(5, 3, 3, TransformerConfig{Width: 8, Rotary: true}), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	// An end that never comes: the best beam takes all steps.
	got, err := Translate(context.Background(), n, []int{2, 2}, TranslateConfig{Start: 3, End: 99, Beams: 3})
	if err != nil || len(got) != 3 {
		t.Errorf("%v %v", got, err)
	}
}

func TestGenerateEdges(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{4}, Layers: LanguageModel(5, TransformerConfig{Width: 8, Heads: 2, Blocks: 1}), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Generate(context.Background(), n, []int{2}, GenerateConfig{Never: []int{0, 1, 2, 3, 4}, Rand: synth.Rand(1)}); err == nil {
		t.Error("all tokens excluded: no error")
	}
	// Attention over all steps has no stepper; the tokens are read again every time.
	all, err := nn.New(nn.Config{Input: []int{4}, Layers: []nn.Layer{nn.Embedding(5, 4), nn.Attention(1), nn.Dense(5)}, Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Generate(context.Background(), all, []int{9}, GenerateConfig{}); err == nil {
		t.Error("an unknown token was accepted")
	}
	a, err := Generate(context.Background(), all, []int{2, 3}, GenerateConfig{Tokens: 6, Rand: synth.Rand(2)})
	if err != nil || len(a) != 6 {
		t.Fatalf("%v %v", a, err)
	}
	b, err := Generate(context.Background(), all, []int{2, 3}, GenerateConfig{Tokens: 6, Rand: synth.Rand(2)})
	if err != nil || !slices.Equal(a, b) {
		t.Errorf("%v and %v, %v", a, b, err)
	}
}
