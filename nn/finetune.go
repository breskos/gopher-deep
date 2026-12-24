package nn

import (
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/kernels"
)

// ErrLoRA is returned for operations that are not possible while a network has
// LoRA adapters. Call MergeLoRA first.
var ErrLoRA = errors.New("nn: network has LoRA adapters; call MergeLoRA first")

// within reports whether a parameter or layer belongs to the layer prefix:
// "1.body" contains "1.body.0.weight", but "1" does not contain "10.weight".
func within(name, prefix string) bool {
	return name == prefix || strings.HasPrefix(name, prefix+".")
}

// Freeze excludes parameters from training, for example all but the last
// layers of a pretrained network. A name selects a parameter such as
// "0.weight" or everything inside a layer, such as "0" or "2.body". Without
// names, it freezes the whole network. The running averages of a frozen
// BatchNorm do not change either.
//
// Fit does not compute gradients for frozen parameters, so training gets
// faster. An unknown name is an error, and nothing is changed.
func (n *Network) Freeze(names ...string) error { return n.setFrozen(true, names) }

// Unfreeze is the reverse of Freeze. Without names, it applies to the whole
// network.
func (n *Network) Unfreeze(names ...string) error { return n.setFrozen(false, names) }

func (n *Network) setFrozen(frozen bool, names []string) error {
	var selected []*grad.Param
	if len(names) == 0 {
		selected = n.params
	}
	for _, name := range names {
		found := false
		for _, p := range n.params {
			if within(p.Name, name) {
				selected, found = append(selected, p), true
			}
		}
		if !found {
			return fmt.Errorf("nn: no layer or parameter %q", name)
		}
	}
	for _, p := range selected {
		p.Frozen = frozen
	}
	return nil
}

// lora is an adapter of a dense layer: it adds up·down·x.
type lora struct {
	down, up *grad.Param // [rank, in] and [out, rank]
}

func (l *lora) forward(t *grad.Tape, x, y *grad.Var) *grad.Var {
	return t.Add(y, t.Linear(t.Linear(x, t.Param(l.down), nil), t.Param(l.up), nil))
}

// AddLoRA prepares a pretrained network for low-rank adaptation: it freezes all
// parameters and adds a small trained correction of the given rank to dense
// layers, including those inside Attention. This needs far fewer trained
// values than the full network and less data. layers selects them by name as in
// Freeze; without names, all dense layers get an adapter.
//
// To train a new last layer as well, call Unfreeze for it. The rank is
// typically 4 to 16. A nil rng uses a randomly
// seeded source. Do not call it while predictions run.
func (n *Network) AddLoRA(rank int, rng *rand.Rand, layers ...string) error {
	if rank < 1 {
		return fmt.Errorf("nn: the rank of LoRA must be positive, got %d", rank)
	}
	if n.fixed {
		return ErrInt8
	}
	var selected []namedDense
	for _, d := range n.dense {
		if d.layer.adapter != nil {
			return ErrLoRA
		}
		if len(layers) == 0 || slices.ContainsFunc(layers, func(l string) bool { return within(d.name, l) }) {
			selected = append(selected, d)
		}
	}
	for _, l := range layers {
		if !slices.ContainsFunc(selected, func(d namedDense) bool { return within(d.name, l) }) {
			return fmt.Errorf("nn: no dense layer %q", l)
		}
	}
	if len(selected) == 0 {
		return errors.New("nn: the network has no dense layers for LoRA")
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	b := &Builder{rng: rng}
	adapters := make([]*lora, len(selected))
	for i, d := range selected {
		out, in := d.layer.weight.Value.Dim(0), d.layer.weight.Value.Dim(1)
		b.path = []string{d.name}
		// The correction starts with zero, so predictions do not change yet.
		adapters[i] = &lora{
			down: b.Weights("lora_down", in, rank, rank, in),
			up:   b.Constant("lora_up", 0, out, rank),
		}
	}
	if b.err != nil {
		return fmt.Errorf("nn: LoRA: %w", b.err)
	}
	for _, p := range n.params {
		p.Frozen = true
	}
	for i, d := range selected {
		d.layer.adapter = adapters[i]
	}
	n.params = append(n.params, b.params...)
	return nil
}

// MergeLoRA adds the trained corrections to the weights of the dense layers and
// removes the adapters. The network predicts the same, up to rounding, is as
// fast as before and can be saved as usual. All parameters can be trained again.
func (n *Network) MergeLoRA() {
	for _, d := range n.dense {
		l := d.layer.adapter
		if l == nil {
			continue
		}
		out, in, rank := l.up.Value.Dim(0), l.down.Value.Dim(1), l.down.Value.Dim(0)
		kernels.MatMul(d.layer.weight.Value.Data(), l.up.Value.Data(), l.down.Value.Data(), out, rank, in)
		n.params = slices.DeleteFunc(n.params, func(p *grad.Param) bool { return p == l.down || p == l.up })
		d.layer.adapter = nil
	}
	for _, p := range n.params {
		p.Frozen = false
	}
}

// adapted reports whether the network has LoRA adapters.
func (n *Network) adapted() bool {
	return slices.ContainsFunc(n.dense, func(d namedDense) bool { return d.layer.adapter != nil })
}
