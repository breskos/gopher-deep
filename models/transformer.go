package models

import (
	"cmp"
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

// TransformerConfig sets the size of a transformer. The zero value of every
// field selects its default.
type TransformerConfig struct {
	// Width is the number of values per step, a multiple of Heads. Default 64.
	Width int
	// Heads is the number of independent parts of the attention. Default 4.
	Heads int
	// Blocks is the number of transformer blocks. Default 2.
	Blocks int
	// Dropout is the share of values that is dropped in training. Default 0.1;
	// a negative value turns it off.
	Dropout float64
}

// layers returns an embedding, positions and the blocks.
func (c TransformerConfig) layers(entries int, opts ...nn.AttentionOption) []nn.Layer {
	c.Width, c.Heads, c.Blocks = cmp.Or(c.Width, 64), cmp.Or(c.Heads, 4), cmp.Or(c.Blocks, 2)
	c.Dropout = max(cmp.Or(c.Dropout, 0.1), 0)
	layers := []nn.Layer{nn.Embedding(entries, c.Width), nn.Positions()}
	for range c.Blocks {
		layers = append(layers, TransformerBlock(c.Width, c.Heads, c.Dropout, opts...))
	}
	return append(layers, nn.LayerNorm())
}

// TextTransformer returns a small transformer encoder that classifies texts of
// token numbers. entries is the size of the vocabulary. Without pretrained
// weights it needs more data than TextCNN.
func TextTransformer(entries, classes int, cfg TransformerConfig) []nn.Layer {
	return append(cfg.layers(entries), nn.MeanSteps(), nn.Dense(classes))
}

// LanguageModel returns a small transformer that predicts the next token after
// every step. Train it with data.NextTokens and write texts with Generate.
// entries is the size of the vocabulary.
func LanguageModel(entries int, cfg TransformerConfig) []nn.Layer {
	return append(cfg.layers(entries, nn.Causal()), nn.Dense(entries))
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
	if net == nil {
		return nil, errors.New("models: Generate needs a network, not nil")
	}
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
