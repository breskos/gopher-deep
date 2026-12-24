package models

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"runtime"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/kernels"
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
	// Rotary tells the network the order of the steps by turning values instead
	// of adding trained Positions, see nn.Rotary.
	Rotary bool
	// Padding is the number of the token that fills up short texts, see
	// data.Vocabulary.Padding. The networks for whole texts leave it out.
	Padding int
}

func (c TransformerConfig) defaults() TransformerConfig {
	c.Width, c.Heads, c.Blocks = cmp.Or(c.Width, 64), cmp.Or(c.Heads, 4), cmp.Or(c.Blocks, 2)
	c.Dropout = max(cmp.Or(c.Dropout, 0.1), 0)
	return c
}

// layers returns an embedding, positions and the blocks. If causal is false,
// the blocks see all steps but the padding.
func (c TransformerConfig) layers(entries int, causal bool) []nn.Layer {
	c = c.defaults()
	embedding, opts := nn.Embedding(entries, c.Width), []nn.AttentionOption{nn.Causal()}
	if !causal {
		embedding, opts = nn.Embedding(entries, c.Width, nn.MarkPadding(c.Padding)), []nn.AttentionOption{nn.IgnorePadding()}
	}
	layers := []nn.Layer{embedding}
	if c.Rotary {
		opts = append(opts, nn.Rotary())
	} else {
		layers = append(layers, nn.Positions())
	}
	for range c.Blocks {
		layers = append(layers, TransformerBlock(c.Width, c.Heads, c.Dropout, opts...))
	}
	return append(layers, nn.LayerNorm())
}

// TextTransformer returns a small transformer encoder that classifies texts of
// token numbers. entries is the size of the vocabulary. Without pretrained
// weights it needs more data than TextCNN; see MaskedLanguageModel for a way to
// get them from texts without labels.
func TextTransformer(entries, classes int, cfg TransformerConfig) []nn.Layer {
	return append(cfg.layers(entries, false), nn.MeanTokens(), nn.Dense(classes))
}

// MaskedLanguageModel returns a transformer that fills gaps in texts, as BERT
// does. Train it with data.MaskedTokens on many texts, save it, and continue
// with a TextTransformer of the same size: persist.LoadPretrained with nil as
// names takes over everything but the last layer.
func MaskedLanguageModel(entries int, cfg TransformerConfig) []nn.Layer {
	return append(cfg.layers(entries, false), nn.Dense(entries))
}

// Translator returns a transformer that turns one sequence of tokens into
// another: an encoder reads source tokens, a decoder writes target tokens and
// looks at the result of the encoder. Its input has source+target steps, as
// data.Pairs creates them; both sides share a vocabulary of entries tokens.
// Translate runs it.
func Translator(entries, source, target int, cfg TransformerConfig) []nn.Layer {
	cfg = cfg.defaults()
	drop := func() nn.Layer { return nn.Dropout(cfg.Dropout) }
	see, look := []nn.AttentionOption{nn.IgnorePadding()}, []nn.AttentionOption{nn.Causal()}
	layers := []nn.Layer{nn.Embedding(entries, cfg.Width, nn.MarkPadding(cfg.Padding))}
	if cfg.Rotary {
		see, look = append(see, nn.Rotary()), append(look, nn.Rotary())
	} else {
		layers = append(layers, nn.Positions())
	}
	encoder := make([]nn.Layer, 0, cfg.Blocks+1)
	for range cfg.Blocks {
		encoder = append(encoder, TransformerBlock(cfg.Width, cfg.Heads, cfg.Dropout, see...))
	}
	layers = append(layers, nn.Part(0, source, append(encoder, nn.LayerNorm())...))
	for range cfg.Blocks {
		layers = append(layers,
			nn.Part(source, source+target, nn.Residual(nn.LayerNorm(), nn.Attention(cfg.Heads, look...), drop())),
			nn.Residual(nn.LayerNorm(), nn.CrossAttention(cfg.Heads, source, nn.IgnorePadding()), drop()),
			nn.Part(source, source+target, nn.Residual(nn.LayerNorm(), nn.Dense(4*cfg.Width), nn.GELU(), nn.Dense(cfg.Width), drop())),
		)
	}
	return append(layers, nn.Steps(source, source+target), nn.LayerNorm(), nn.Dense(entries))
}

// Translate runs a network made of the layers of Translator for one source and
// returns the most likely target without start and end. start and end are the
// tokens used in data.Pairs.
func Translate(net *nn.Network, source []int, start, end int) ([]int, error) {
	from, target, entries, x, err := translation(net, source, start)
	if err != nil {
		return nil, err
	}
	p := net.NewPredictor()
	var tokens []int
	for i := range target {
		y, err := p.Predict(x)
		if err != nil {
			return nil, err
		}
		token := nn.ArgMax(y[i*entries : (i+1)*entries])
		if token == end {
			break
		}
		tokens = append(tokens, token)
		if i+1 < target {
			x.Data()[from+i+1] = float32(token)
		}
	}
	return tokens, nil
}

// translation prepares the input of a translator.
func translation(net *nn.Network, source []int, start int) (from, target, entries int, x *tensor.Tensor, err error) {
	if net == nil {
		return 0, 0, 0, nil, errors.New("models: Translate needs a network, not nil")
	}
	in, out := net.Input(), net.Output()
	if len(in) != 1 || len(out) != 2 || out[0] >= in[0] {
		return 0, 0, 0, nil, fmt.Errorf("models: Translate needs a translator, not a network from %v to %v", in, out)
	}
	target, entries = out[0], out[1]
	from = in[0] - target
	if x, err = tensor.New(in...); err != nil {
		return 0, 0, 0, nil, err
	}
	source = source[:min(len(source), from)]
	for i, token := range source {
		x.Data()[from-len(source)+i] = float32(token)
	}
	x.Data()[from] = float32(start)
	return from, target, entries, x, nil
}

// TranslateBeam is Translate with a wider search: it follows the beams most
// likely beginnings at the same time instead of only the best one and returns
// the target with the highest probability per token. 3 to 8 beams are common;
// the result is often a little better, and the time grows with the number.
func TranslateBeam(net *nn.Network, source []int, start, end, beams int) ([]int, error) {
	if beams < 1 {
		return nil, fmt.Errorf("models: TranslateBeam needs at least one beam, got %d", beams)
	}
	from, target, entries, x, err := translation(net, source, start)
	if err != nil {
		return nil, err
	}
	type beam struct {
		tokens []int
		score  float64 // sum of the logarithms of the probabilities
	}
	per := func(b beam, more int) float64 { return b.score / float64(len(b.tokens)+more) }
	open := []beam{{}}
	var best *beam
	logs := make([]float32, entries)
	t := grad.NewTape(grad.NoGrad(), grad.Workers(runtime.GOMAXPROCS(0)))
	for step := range target {
		batch, err := tensor.New(len(open), x.Len())
		if err != nil {
			return nil, err
		}
		for i, b := range open {
			row := batch.Data()[i*x.Len() : (i+1)*x.Len()]
			copy(row, x.Data())
			for k, token := range b.tokens {
				if from+k+1 < len(row) {
					row[from+k+1] = float32(token)
				}
			}
		}
		t.Reset()
		out := net.Forward(t, t.Const(batch))
		if err := t.Err(); err != nil {
			return nil, err
		}
		var next []beam
		for i, b := range open {
			at := (i*target + step) * entries
			kernels.LogSoftmax(logs, out.Data()[at:at+entries], entries)
			for token, l := range logs {
				n := beam{b.tokens, b.score + float64(l)}
				if token == end {
					if best == nil || per(n, 1) > per(*best, 1) {
						best = &n
					}
					continue
				}
				n.tokens = append(slices.Clip(b.tokens), token)
				if len(next) < beams || n.score > next[len(next)-1].score {
					k, _ := slices.BinarySearchFunc(next, n, func(a, b beam) int { return cmp.Compare(b.score, a.score) })
					next = slices.Insert(next, k, n)
					next = next[:min(len(next), beams)]
				}
			}
		}
		open = next
		// A longer target can only get less likely per step; stop when none is
		// better any more.
		if len(open) == 0 || best != nil && open[0].score/float64(target+1) < per(*best, 1) {
			break
		}
	}
	if best == nil {
		if len(open) == 0 {
			return nil, nil
		}
		best = &open[0]
	}
	return best.tokens, nil
}

// LanguageModel returns a small transformer that predicts the next token after
// every step. Train it with data.NextTokens and write texts with Generate.
// entries is the size of the vocabulary.
func LanguageModel(entries int, cfg TransformerConfig) []nn.Layer {
	return append(cfg.layers(entries, true), nn.Dense(entries))
}

// GenerateConfig controls Generate.
type GenerateConfig struct {
	// Tokens is the number of new tokens. Default 100.
	Tokens int
	// Temperature controls the variety: with values near zero the most likely
	// token always wins, 1 follows the probabilities of the network. Default
	// 0.8.
	Temperature float64
	// TopK considers only the most likely tokens, for example 40. Zero
	// considers all.
	TopK int
	// TopP considers only the most likely tokens that together reach this
	// probability, for example 0.9. Zero considers all.
	TopP float64
	// Stop ends the text when one of these tokens is chosen. The token is not
	// part of the result.
	Stop []int
	// Never lists tokens that are not generated. Nil excludes 0 and 1, which stand
	// for padding and unknown tokens in a data.Vocabulary. With a tokenizer from
	// data.ReadTokenizer, use an empty list or its special tokens.
	Never []int
	// Rand is the source of the choices. Nil uses a randomly seeded source.
	Rand *rand.Rand
	// OnToken is called with every new token. Returning false stops.
	OnToken func(token int) bool
}

// Generate continues prompt with a network made of the layers of
// LanguageModel, or any other whose output for every step is the next token, and
// returns only the new tokens.
//
// The network remembers the earlier tokens, see nn.Stepper, so a new one costs
// little. When it has read as many tokens as its input has steps, it forgets the
// oldest quarter.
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
	if cfg.TopK < 0 || !(cfg.TopP >= 0 && cfg.TopP <= 1) {
		return nil, fmt.Errorf("models: invalid TopK %d or TopP %v", cfg.TopK, cfg.TopP)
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
	if cfg.Never == nil {
		cfg.Never = []int{data.PadToken, data.UnknownToken}
	}
	next, err := reader(net, in[0], out[1])
	if err != nil {
		return nil, err
	}
	text := slices.Clone(prompt)
	c := chooser{cfg: cfg, options: make([]option, 0, out[1])}
	for range cfg.Tokens {
		scores, err := next(text)
		if err != nil {
			return nil, err
		}
		token, err := c.choose(scores)
		if err != nil {
			return nil, err
		}
		if slices.Contains(cfg.Stop, token) {
			break
		}
		text = append(text, token)
		if cfg.OnToken != nil && !cfg.OnToken(token) {
			break
		}
	}
	return text[len(prompt):], nil
}

// reader returns a function that computes the scores for the token after a
// text, which grows from call to call.
func reader(net *nn.Network, steps, entries int) (func(text []int) ([]float32, error), error) {
	s, err := net.NewStepper()
	if err == nil {
		read := 0 // tokens of the text
		return func(text []int) (y []float32, err error) {
			if read == 0 {
				read = max(0, len(text)-steps)
			}
			for ; read < len(text); read++ {
				if s.Len() == steps {
					s.Reset()
					read -= steps - max(steps/4, 1)
				}
				if y, err = s.Step(float32(text[read])); err != nil {
					return nil, err
				}
			}
			return y, nil
		}, nil
	}
	if !errors.Is(err, nn.ErrNoStepper) {
		return nil, err
	}
	// Networks with other layers compute all steps again for every token.
	x, err := tensor.New(steps)
	if err != nil {
		return nil, err
	}
	p := net.NewPredictor()
	return func(text []int) ([]float32, error) {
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
		return y[(len(seen)-1)*entries : len(seen)*entries], nil
	}, nil
}

type option struct {
	token  int
	weight float64
}

// chooser draws tokens from the scores of a network.
type chooser struct {
	cfg     GenerateConfig
	options []option
}

func (c *chooser) choose(scores []float32) (int, error) {
	c.options = c.options[:0]
	top := math.Inf(-1)
	for i, s := range scores {
		if !slices.Contains(c.cfg.Never, i) {
			c.options = append(c.options, option{i, float64(s)})
			top = max(top, float64(s))
		}
	}
	if len(c.options) == 0 || math.IsNaN(top) || math.IsInf(top, 0) {
		return 0, errors.New("models: no token can be chosen; the scores of the network are not finite or Never excludes all")
	}
	var sum float64
	for i, o := range c.options {
		w := math.Exp((o.weight - top) / c.cfg.Temperature)
		c.options[i].weight, sum = w, sum+w
	}
	options := c.options
	if c.cfg.TopK > 0 || c.cfg.TopP > 0 {
		slices.SortStableFunc(options, func(a, b option) int { return cmp.Compare(b.weight, a.weight) })
		if c.cfg.TopK > 0 {
			options = options[:min(c.cfg.TopK, len(options))]
		}
		reached, limit := 0.0, c.cfg.TopP*sum
		for i, o := range options {
			if reached += o.weight; limit > 0 && reached >= limit {
				options = options[:i+1]
				break
			}
		}
		sum = 0
		for _, o := range options {
			sum += o.weight
		}
	}
	r := c.cfg.Rand.Float64() * sum
	best := options[0]
	for _, o := range options {
		if r -= o.weight; r < 0 {
			return o.token, nil
		}
		if o.weight > best.weight {
			best = o
		}
	}
	return best.token, nil // only after rounding errors
}
