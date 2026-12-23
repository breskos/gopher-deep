package nn

import (
	"slices"
	"strconv"

	"github.com/breskos/gopher-deep/grad"
)

// LayerInfo describes a layer of a network.
type LayerInfo struct {
	// Name is the start of the names of its parameters, such as "0". Freeze
	// takes it too.
	Name string `json:"name"`
	// Type is a short name such as "conv".
	Type string `json:"type"`
	// Output is the shape of the result for one sample.
	Output []int `json:"output"`
	// Params is the number of trained values.
	Params int `json:"params"`
}

// Layers describes the layers of the network in their order. Blocks such as
// Residual count as one layer.
func (n *Network) Layers() []LayerInfo {
	out := make([]LayerInfo, len(n.body.layers))
	for i, l := range n.body.layers {
		out[i] = LayerInfo{Name: strconv.Itoa(i), Type: layerName(l), Output: slices.Clone(n.body.shapes[i]), Params: n.body.counts[i]}
	}
	return out
}

// Trace is Forward that calls visit with the output of every layer. The number
// of the layer is its position in Layers. The values are valid until the tape
// is reset; their gradients can be read after Backward.
func (n *Network) Trace(t *grad.Tape, x *grad.Var, visit func(layer int, y *grad.Var)) *grad.Var {
	for i, l := range n.body.layers {
		x = l.Forward(t, x)
		visit(i, x)
	}
	return x
}
