package nn

import (
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

const (
	// maxParts is the largest number of parts of a batch. It does not depend on
	// the computer, so that all compute the same.
	maxParts = 8
	// partWork is the number of multiply-adds that is worth a part of its own.
	partWork = 800_000
	// partMemory limits the memory for the gradients of all parts, in values.
	partMemory = 32 << 20
)

// parts returns into how many parts a batch should be divided. The parts
// need time and memory to add up the gradients of trained parameters.
func (n *Network) parts(samples int, training bool) int {
	n.costOnce.Do(func() {
		if !complete(specsOf(n.body.layers)) {
			return // a layer of the user might look at several samples
		}
		x, _ := tensor.New(n.batchOfOne...) // the input of the network is valid
		t := grad.NewTape(grad.NoGrad())
		if n.Forward(t, t.Const(x)); t.Err() == nil {
			n.cost = t.Work()
		}
	})
	work := n.cost * int64(samples)
	if !training {
		return int(max(1, min(maxParts, work/partWork)))
	}
	work *= 3 // the way back costs twice as much
	parts := min(maxParts, work/partWork)
	trained := int64(0)
	for _, p := range n.params {
		if !p.Buffer && !p.Frozen {
			trained += int64(p.Value.Len())
		}
	}
	if trained > 0 {
		parts = min(parts, 1+partMemory/trained, work/(48*trained))
	}
	return int(max(1, parts))
}

// forward runs the network on a batch, divided into parts.
func (n *Network) forward(t *grad.Tape, x *grad.Var, parts int) *grad.Var {
	return t.Split(parts, x, n.Forward)
}
