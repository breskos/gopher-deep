package language

import (
	"context"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

// AdaptConfig configures Model.Adapt.
type AdaptConfig struct {
	// Rank is the size of the corrections. Larger ones can learn more, but need more
	// examples. Default 8.
	Rank int
	// Steps is the number of tokens of every sample. Longer conversations lose their end.
	// Memory grows with it. Default 256.
	Steps int
	// Layers selects the dense layers of every block that get corrections, out of "query",
	// "key", "value", "output", "gate", "up" and "down". Nil selects all.
	Layers []string
	// Recompute saves most of the memory in training, which then takes about a third longer.
	Recompute bool
	// Rand is the source of the start values. Nil uses a randomly seeded source.
	Rand *rand.Rand
}

// Adaptation trains small corrections for a model whose weights stay as they are, known as
// LoRA. They need about a hundredth of the memory of the model.
type Adaptation struct {
	// Net has only the corrections as parameters. It reads Steps tokens and returns the
	// scores for the next one after each of them, so everything that works with networks
	// works with it.
	Net *nn.Network

	model   *Model
	adapter *adapter
}

// adapter is the network for training: one layer that contains the whole model.
type adapter struct {
	m         *Model
	rank      int
	kinds     []int
	recompute bool
	blocks    [][linears]correction
	turns     *turns
}

// correction adds up·down·x to the output of a dense layer.
type correction struct{ down, up *grad.Param }

// Adapt prepares the training of corrections. In the beginning, they change nothing.
func (m *Model) Adapt(cfg AdaptConfig) (*Adaptation, error) {
	if m.adapter != nil {
		return nil, errors.New("language: the model has corrections already; adapt the original")
	}
	if cfg.Rank == 0 {
		cfg.Rank = 8
	}
	if cfg.Steps == 0 {
		cfg.Steps = min(256, m.info.Context)
	}
	if cfg.Rank < 0 || cfg.Rank > m.info.Width || cfg.Steps < 1 || cfg.Steps > m.info.Context {
		return nil, fmt.Errorf("language: rank %d or %d steps are not possible", cfg.Rank, cfg.Steps)
	}
	a := &adapter{m: m, rank: cfg.Rank, recompute: cfg.Recompute, turns: m.newTurns(0, cfg.Steps)}
	if cfg.Layers == nil {
		cfg.Layers = linearNames[:]
	}
	for _, name := range cfg.Layers {
		kind := slices.Index(linearNames[:], name)
		if kind < 0 || slices.Contains(a.kinds, kind) {
			return nil, fmt.Errorf("language: no layer %q, or it is there twice; known are %s", name, strings.Join(linearNames[:], ", "))
		}
		a.kinds = append(a.kinds, kind)
	}
	n, err := nn.New(nn.Config{Input: []int{cfg.Steps}, Layers: []nn.Layer{a}, Rand: cfg.Rand})
	if err != nil {
		return nil, fmt.Errorf("language: %w", err)
	}
	return &Adaptation{Net: n, model: m, adapter: a}, nil
}

// Build implements nn.Layer.
func (a *adapter) Build(b *nn.Builder, in []int) ([]int, error) {
	a.blocks = make([][linears]correction, len(a.m.blocks))
	for i := range a.blocks {
		for _, kind := range a.kinds {
			w, name := a.m.blocks[i].linears[kind].w, fmt.Sprintf("blocks.%d.%s.", i, linearNames[kind])
			if w == nil { // experts instead of a dense part
				continue
			}
			a.blocks[i][kind] = correction{b.Weights(name+"down", w.In, a.rank, a.rank, w.In), b.Constant(name+"up", 0, w.Out, a.rank)}
		}
	}
	return []int{in[0], a.m.output.Out}, nil
}

// Forward implements nn.Layer.
func (a *adapter) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return a.m.scores(t, a.m.forward(t, x, []row{{turns: a.turns}}, a))
}

// add adds the correction for a layer with input x and output y.
func (a *adapter) add(t *grad.Tape, block, kind int, x, y *grad.Var) *grad.Var {
	c := a.blocks[block][kind]
	if c.down == nil {
		return y
	}
	return t.Add(y, t.Linear(t.Linear(x, t.Param(c.down), nil), t.Param(c.up), nil))
}

// Fit trains the corrections with nn.Fit. Unlike there, the defaults are 3 epochs, batches of
// 4, a learning rate of 0.0002 and gradients limited to a norm of 1, which suit language
// models.
func (a *Adaptation) Fit(ctx context.Context, train, val data.Dataset, cfg nn.FitConfig) (*nn.History, error) {
	if cfg.Epochs == 0 {
		cfg.Epochs = 3
	}
	if cfg.BatchSize == 0 {
		cfg.BatchSize = 4
	}
	if cfg.LearningRate == 0 {
		cfg.LearningRate = 2e-4
	}
	if cfg.ClipNorm == 0 {
		cfg.ClipNorm = 1
	}
	return nn.Fit(ctx, a.Net, train, val, cfg)
}

// Model returns the model with the corrections. It shares the weights with the original and
// follows further training, so do not use it while Fit runs.
func (a *Adaptation) Model() *Model {
	m := *a.model
	m.adapter, m.together = a.adapter, newTogether(m.writing())
	return &m
}

// Save writes the corrections to a small file for Model.WithCorrections.
func (a *Adaptation) Save(path string) error { return persist.SaveWeights(path, a.Net) }

// WithCorrections returns the model with the corrections of a file by Adaptation.Save. Both
// share their weights, so one program can offer many variants of a model.
func (m *Model) WithCorrections(path string) (*Model, error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, err
	}
	cfg := AdaptConfig{Steps: 1}
	for kind, name := range linearNames {
		if t, ok := f.Tensor("0.blocks.0." + name + ".down"); ok && len(t.Shape) == 2 {
			cfg.Rank, cfg.Layers = t.Shape[0], append(cfg.Layers, linearNames[kind])
		}
	}
	if err := f.Close(); err != nil {
		return nil, err
	}
	if cfg.Layers == nil {
		return nil, fmt.Errorf("%w: %s holds no corrections", ErrModel, path)
	}
	a, err := m.Adapt(cfg)
	if err != nil {
		return nil, err
	}
	if err := persist.LoadWeights(path, a.Net); err != nil {
		return nil, err
	}
	return a.Model(), nil
}

// conversations is a data set of tokens and of those that the model must learn to write.
type conversations struct {
	steps   int
	padding int
	x       [][]int
	classes [][]int
}

// Conversations returns a data set for Adaptation.Fit that teaches a model to answer like the
// assistant in the examples. Only what the assistant says counts for the loss. steps is
// that of AdaptConfig; what does not fit is left out.
func (m *Model) Conversations(examples [][]Message, steps int) (data.Dataset, error) {
	if steps < 1 || len(examples) == 0 {
		return nil, fmt.Errorf("language: %d conversations with %d steps", len(examples), steps)
	}
	set := &conversations{steps: steps, padding: m.words.Padding()}
	for i, messages := range examples {
		tokens, classes, err := m.answered(messages, steps)
		if err != nil {
			return nil, fmt.Errorf("conversation %d: %w", i, err)
		}
		set.x, set.classes = append(set.x, tokens), append(set.classes, classes)
	}
	return set, nil
}

// answered returns the first tokens of a conversation, at most steps, and for every step the
// token that follows if the assistant says it, or -1.
func (m *Model) answered(messages []Message, steps int) (tokens, classes []int, err error) {
	all, err := m.Tokens(messages, false)
	if err != nil {
		return nil, nil, err
	}
	classes, some := make([]int, steps), false
	for k := range classes {
		classes[k] = -1
	}
	for k, msg := range messages {
		if msg.Role != "assistant" {
			continue
		}
		before, err := m.Tokens(messages[:k], true)
		if err != nil {
			return nil, nil, err
		}
		after, err := m.Tokens(messages[:k+1], false)
		if err != nil {
			return nil, nil, err
		}
		for at := max(shared(before, all), 1); at < shared(after, all) && at <= steps; at++ {
			classes[at-1], some = all[at], true
		}
	}
	if !some {
		return nil, nil, fmt.Errorf("%w: no word of the assistant within %d tokens", ErrTooLong, steps)
	}
	return all[:min(len(all), steps)], classes, nil
}

// Text returns a data set for Adaptation.Fit that teaches a model to write like a text. steps
// is that of AdaptConfig.
func (m *Model) Text(text string, steps int) (data.Dataset, error) {
	return data.NextTokens(m.words.EncodeSpecial(text), steps, max(steps, 1))
}

func (c *conversations) Len() int { return len(c.x) }

func (c *conversations) Batch(indices []int) (data.Batch, error) {
	x, err := tensor.New(len(indices), c.steps)
	if err != nil {
		return data.Batch{}, fmt.Errorf("language: %w", err)
	}
	b := data.Batch{X: x}
	for k, i := range indices {
		if i < 0 || i >= len(c.x) {
			return data.Batch{}, fmt.Errorf("%w: no conversation %d of %d", data.ErrData, i, len(c.x))
		}
		row := x.Data()[k*c.steps : (k+1)*c.steps]
		for j := range row {
			row[j] = float32(c.padding)
		}
		for j, token := range c.x[i] {
			row[j] = float32(token)
		}
		b.Classes = append(b.Classes, c.classes[i]...)
	}
	return b, nil
}
