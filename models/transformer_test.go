package models

import (
	"context"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// A character model must learn to spell the words of the training texts.
func TestLanguageModel(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a real network")
	}
	t.Parallel()
	const steps, epochs = 48, 6
	texts, _ := synth.Reviews(3000, 1)
	text := strings.Join(texts, "\n")
	v, err := data.NewVocabulary(data.Characters, []string{text}, 0)
	if err != nil {
		t.Fatal(err)
	}
	set, err := data.NextTokens(v.Encode(text), steps, steps)
	if err != nil {
		t.Fatal(err)
	}
	n, err := nn.New(nn.Config{Input: []int{steps}, Layers: LanguageModel(v.Len(), TransformerConfig{Width: 48, Heads: 4, Blocks: 2}), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	h, err := nn.Fit(context.Background(), n, set, nil, nn.FitConfig{Epochs: epochs, BatchSize: 16, LearningRate: 0.003, WarmupSteps: 100, ClipNorm: 1, Schedule: nn.CosineDecay(epochs), Rand: synth.Rand(2)})
	if err != nil {
		t.Fatal(err)
	}
	last := h.Epochs[epochs-1]
	tokens, err := Generate(context.Background(), n, v.Encode("the "), GenerateConfig{Tokens: 1500, Rand: synth.Rand(3)})
	if err != nil {
		t.Fatal(err)
	}
	words := map[string]bool{}
	for _, w := range strings.Fields(text) {
		words[strings.Trim(w, ".")] = true
	}
	written := strings.Fields("the " + v.Decode(tokens))
	known := 0
	for _, w := range written {
		if words[strings.Trim(w, ".")] {
			known++
		}
	}
	share := float64(known) / float64(len(written))
	t.Logf("%d parameters, loss %.3f, last epoch %v, %.3f of %d words are correct: %.200q", n.NumParams(), last.TrainLoss, last.Duration, share, len(written), v.Decode(tokens))
	if share < 0.95 {
		t.Errorf("only %.3f of the words are correct", share)
	}
}

// A causal network must not see later tokens; otherwise training is worthless.
func TestLanguageModelDoesNotLookAhead(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{5}, Layers: LanguageModel(6, TransformerConfig{Width: 8, Heads: 2, Blocks: 2}), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := tensor.New(5)
	copy(x.Data(), []float32{2, 3, 4, 5, 2})
	a, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	x.Data()[3], x.Data()[4] = 1, 5
	b, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(a[:18], b[:18]) || slices.Equal(a[18:], b[18:]) {
		t.Errorf("the first three steps must not change:\n%v\n%v", a, b)
	}
}

func TestGenerate(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{4}, Layers: LanguageModel(5, TransformerConfig{Width: 8, Heads: 2, Blocks: 1}), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	run := func(cfg GenerateConfig) []int {
		cfg.Rand = synth.Rand(5)
		tokens, err := Generate(context.Background(), n, []int{2, 3}, cfg)
		if err != nil {
			t.Fatal(err)
		}
		return tokens
	}
	all := run(GenerateConfig{})
	if len(all) != 100 || slices.Min(all) < 2 || slices.Max(all) > 4 || !slices.Equal(all, run(GenerateConfig{})) {
		t.Errorf("tokens %v", all)
	}
	count := 0
	if got := run(GenerateConfig{Temperature: 1e-9, OnToken: func(int) bool { count++; return count < 3 }}); len(got) != 3 {
		t.Errorf("stopped after %d tokens", len(got))
	}
	if _, err := Generate(context.Background(), n, nil, GenerateConfig{}); err == nil {
		t.Error("an empty prompt was accepted")
	}
	if _, err := Generate(context.Background(), n, []int{9}, GenerateConfig{}); err == nil {
		t.Error("an unknown token was accepted")
	}
	c, err := nn.New(nn.Config{Input: []int{4}, Layers: TextTransformer(5, 2, TransformerConfig{Width: 8, Heads: 2, Blocks: 1})})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Generate(context.Background(), c, []int{2}, GenerateConfig{}); err == nil {
		t.Error("a classifier was accepted as language model")
	}
}

func TestTransformerConfig(t *testing.T) {
	size := func(cfg TransformerConfig) int {
		n, err := nn.New(nn.Config{Input: []int{4}, Layers: LanguageModel(5, cfg)})
		if err != nil {
			t.Fatal(err)
		}
		return n.NumParams()
	}
	if a, b := size(TransformerConfig{}), size(TransformerConfig{Width: 64, Heads: 4, Blocks: 2, Dropout: -1}); a != b {
		t.Errorf("%d parameters by default, want %d", a, b)
	}
	if _, err := Generate(context.Background(), nil, []int{2}, GenerateConfig{}); err == nil {
		t.Error("Generate without a network: no error")
	}
}
