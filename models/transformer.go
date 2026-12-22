package models

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// TransformerBlock returns one block of a transformer for sequences
// [steps, width]: attention, then a dense network of four times the width for
// every step. Both are residual and normalize their input. dropout is the
// share of values that is dropped in training.
func TransformerBlock(width, heads int, dropout float64, opts ...nn.AttentionOption) nn.Layer {
	return nn.Sequential(
		nn.Residual(nn.LayerNorm(), nn.Attention(heads, opts...), nn.Dropout(dropout)),
		nn.Residual(nn.LayerNorm(), nn.Dense(4*width), nn.GELU(), nn.Dense(width), nn.Dropout(dropout)),
	)
}

// TextTransformer returns a small transformer encoder that classifies texts of
// token numbers. entries is the size of the vocabulary; width must be a
// multiple of heads. Without pretrained weights it needs more data than TextCNN.
func TextTransformer(entries, classes, width, heads, blocks int) []nn.Layer {
	layers := []nn.Layer{nn.Embedding(entries, width), nn.Positions()}
	for range blocks {
		layers = append(layers, TransformerBlock(width, heads, 0.1))
	}
	return append(layers, nn.LayerNorm(), nn.MeanSteps(), nn.Dense(classes))
}

// LanguageModel returns a small transformer that predicts the next token after
// every step. Train it with data.NextTokens and write texts with Generate.
// width must be a multiple of heads.
func LanguageModel(entries, width, heads, blocks int) []nn.Layer {
	layers := []nn.Layer{nn.Embedding(entries, width), nn.Positions()}
	for range blocks {
		layers = append(layers, TransformerBlock(width, heads, 0.1, nn.Causal()))
	}
	return append(layers, nn.LayerNorm(), nn.Dense(entries))
}

// GenerateConfig controls Generate.
type GenerateConfig struct {
	// Tokens is the number of new tokens. Default 100.
	Tokens int
	// Temperature controls the variety: with values near zero the most likely
	// token always wins, 1 follows the probabilities of the network. Default
	// 0.8.
	Temperature float64
	// Rand is the source of the choices. Nil uses a randomly seeded source.
	Rand *rand.Rand
	// OnToken is called with every new token. Returning false stops.
	OnToken func(token int) bool
}

// Generate continues prompt with a network made of the layers of
// LanguageModel and returns only the new tokens. Tokens 0 and 1, which stand
// for padding and unknown tokens in a data.Vocabulary, are never generated.
func Generate(net *nn.Network, prompt []int, cfg GenerateConfig) ([]int, error) {
	in, out := net.Input(), net.Output()
	if len(in) != 1 || len(out) != 2 || out[0] != in[0] || out[1] < 3 {
		return nil, fmt.Errorf("models: Generate needs a language model, not a network from %v to %v", in, out)
	}
	if len(prompt) == 0 {
		return nil, errors.New("models: Generate needs a prompt of at least one token")
	}
	if cfg.Tokens <= 0 {
		cfg.Tokens = 100
	}
	if cfg.Temperature <= 0 {
		cfg.Temperature = 0.8
	}
	if cfg.Rand == nil {
		cfg.Rand = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	steps, entries := in[0], out[1]
	x, err := tensor.New(steps)
	if err != nil {
		return nil, err
	}
	p := net.NewPredictor()
	text := append([]int(nil), prompt...)
	weights := make([]float64, entries)
	for range cfg.Tokens {
		// A step does not see later ones, so a short text can stand at the
		// start of the input.
		seen := text[max(0, len(text)-steps):]
		clear(x.Data())
		for i, token := range seen {
			x.Data()[i] = float32(token)
		}
		y, err := p.Predict(x)
		if err != nil {
			return nil, err
		}
		token := choose(y[(len(seen)-1)*entries:len(seen)*entries], weights, cfg)
		text = append(text, token)
		if cfg.OnToken != nil && !cfg.OnToken(token) {
			break
		}
	}
	return text[len(prompt):], nil
}

// choose draws a token from the scores of the network.
func choose(scores []float32, weights []float64, cfg GenerateConfig) int {
	const first = 2 // after padding and unknown
	top := scores[first]
	for _, s := range scores[first:] {
		top = max(top, s)
	}
	var sum float64
	for i, s := range scores[first:] {
		weights[i] = math.Exp(float64(s-top) / cfg.Temperature)
		sum += weights[i]
	}
	r := cfg.Rand.Float64() * sum
	best := 0
	for i, w := range weights[:len(scores)-first] {
		if r -= w; r < 0 {
			return first + i
		}
		if w > weights[best] {
			best = i
		}
	}
	return first + best // only after rounding errors
}
