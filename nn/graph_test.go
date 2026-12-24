package nn

import (
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

func in(k ...int) []int { return k }

// graphs contains every operation at least once.
func graphs() map[string]struct {
	input, output []int
	nodes         []Node
} {
	table := []float32{1, 2, 3, 4, 5, 6}
	return map[string]struct {
		input, output []int
		nodes         []Node
	}{
		"gate": {[]int{3}, []int{4}, []Node{
			{Op: "layer", In: in(0), Layer: Dense(4)}, {Op: "sigmoid", In: in(1)}, {Op: "layer", In: in(0), Layer: Dense(4)}, {Op: "multiply", In: in(2, 3)},
		}},
		"functions": {[]int{4}, []int{4}, []Node{
			{Op: "tanh", In: in(0)}, {Op: "exp", In: in(1)}, {Op: "log", In: in(2)}, {Op: "gelu", In: in(3)}, {Op: "silu", In: in(4)}, {Op: "erf", In: in(5)}, {Op: "softplus", In: in(6)}, {Op: "mish", In: in(7)}, {Op: "hardswish", In: in(8)},
			{Op: "abs", In: in(6)}, {Op: "scale", In: in(7), Args: []float64{3}}, {Op: "add", In: in(8, 2)}, {Op: "sqrt", In: in(9)}, {Op: "power", In: in(10), Args: []float64{3}},
			{Op: "relu", In: in(11)}, {Op: "clamp", In: in(12), Args: []float64{0.1, 50}},
		}},
		"rounded": {[]int{2, 5}, []int{2, 3}, []Node{
			{Op: "quantize", In: in(0), Args: []float64{0.1, 0, -128, 127}}, {Op: "topk", In: in(1), Dims: []int{3}},
			{Op: "topk", In: in(0), Dims: []int{3}, Args: []float64{1}}, {Op: "add", In: in(2, 3)},
		}},
		"softmax": {[]int{2, 3}, []int{2, 3}, []Node{{Op: "softmax", In: in(0)}, {Op: "logsoftmax", In: in(0)}, {Op: "multiply", In: in(1, 2)}}},
		"pairs": {[]int{2, 3}, []int{4, 2, 3}, []Node{
			{Op: "parameter", Dims: []int{3}, Values: []float32{1, 2, 3}}, {Op: "constant", Dims: []int{2, 1}, Values: []float32{0.5, -1}},
			{Op: "add", In: in(0, 1)}, {Op: "subtract", In: in(2, 3)}, {Op: "divide", In: in(4, 1)}, {Op: "maximum", In: in(5, 2)}, {Op: "minimum", In: in(0, 6)},
			{Op: "less", In: in(0, 7)}, {Op: "equal", In: in(0, 7)}, {Op: "add", In: in(8, 9)}, {Op: "multiply", In: in(10, 0)}, {Op: "add", In: in(11, 7)},
			{Op: "parameter", Dims: []int{4, 1, 1}}, {Op: "add", In: in(13, 12)},
		}},
		"shared values": {[]int{3}, []int{3}, []Node{ // computed without the input
			{Op: "parameter", Dims: []int{2, 3}, Values: table}, {Op: "reshape", In: in(1), Dims: []int{3, 2}}, {Op: "permute", In: in(2), Dims: []int{1, 0}},
			{Op: "slice", In: in(3), Dims: []int{0, 0, 1}}, {Op: "expand", In: in(4), Dims: []int{2, 3}}, {Op: "select", In: in(5), Dims: []int{0, 1}},
			{Op: "concat", In: in(6, 4), Dims: []int{0}}, {Op: "matmul", In: in(7, 2)}, {Op: "matmul", In: in(8, 3)}, {Op: "slice", In: in(9), Dims: []int{0, 0, 1}},
			{Op: "reshape", In: in(10), Dims: []int{3}}, {Op: "multiply", In: in(0, 11)},
		}},
		"shapes": {[]int{2, 3}, []int{4, 4}, []Node{
			{Op: "permute", In: in(0), Dims: []int{1, 0}}, {Op: "slice", In: in(1), Dims: []int{0, 1, 3}}, {Op: "select", In: in(2), Dims: []int{-1, 1, 0, 1, 1}},
			{Op: "reshape", In: in(3), Dims: []int{2, 1, 4}}, {Op: "expand", In: in(4), Dims: []int{2, 2, 4}}, {Op: "reshape", In: in(5), Dims: []int{4, 4}},
		}},
		"concat": {[]int{1, 3}, []int{4, 3}, []Node{
			{Op: "parameter", Dims: []int{2, 3}, Values: table}, {Op: "concat", In: in(1, 0), Dims: []int{0}}, {Op: "concat", In: in(2, 0), Dims: []int{-2}},
		}},
		"matmul": {[]int{2, 3}, []int{2, 5}, []Node{
			{Op: "permute", In: in(0), Dims: []int{1, 0}}, {Op: "matmul", In: in(0, 1)}, {Op: "parameter", Dims: []int{2, 2}}, {Op: "matmul", In: in(3, 2)}, {Op: "parameter", Dims: []int{2, 5}},
			{Op: "matmul", In: in(4, 5)},
		}},
		"row": {[]int{3}, []int{2}, []Node{{Op: "parameter", Dims: []int{3, 2}}, {Op: "matmul", In: in(0, 1)}}},
		"reduce": {[]int{2, 3, 4}, []int{2, 3, 4}, []Node{
			{Op: "mean", In: in(0), Dims: []int{0, 2}, Args: []float64{1}}, {Op: "max", In: in(0), Dims: []int{-1}, Args: []float64{1}}, {Op: "sum", In: in(0), Dims: []int{1}, Args: []float64{1}},
			{Op: "sum", In: in(0), Dims: []int{0, 1, 2}}, {Op: "mean", In: in(0), Dims: []int{0, 1}, Args: []float64{0}}, {Op: "add", In: in(1, 2)}, {Op: "add", In: in(6, 3)}, {Op: "add", In: in(7, 4)}, {Op: "add", In: in(8, 5)},
		}},
	}
}

func TestGraph(t *testing.T) {
	for name, g := range graphs() {
		t.Run(name, func(t *testing.T) {
			n := mustNew(t, g.input, Graph(g.nodes...))
			if !slices.Equal(n.Output(), g.output) {
				t.Fatalf("output %v, want %v", n.Output(), g.output)
			}
			x := random(t, seeded(3), append([]int{2}, g.input...)...)
			y, err := n.PredictBatch(x)
			if err != nil || !slices.Equal(y.Shape(), append([]int{2}, g.output...)) {
				t.Fatalf("%v, %v", y, err)
			}
			// Every sample gives the same alone.
			row, err := x.Row(1)
			if err != nil {
				t.Fatal(err)
			}
			alone, err := n.Predict(row)
			if err != nil {
				t.Fatal(err)
			}
			for i, v := range alone {
				if w := y.Data()[len(alone)+i]; math.Abs(float64(v-w)) > 1e-5 {
					t.Fatalf("value %d: %v alone, %v in a batch", i, v, w)
				}
			}
			checkRestore(t, n, row)
			checkSlope(t, n, x)
		})
	}
}

// checkSlope compares the gradient with the change of the output along it.
func checkSlope(t *testing.T, n *Network, x *tensor.Tensor) {
	t.Helper()
	loss := func(tp *grad.Tape) *grad.Var { return tp.Mean(n.Forward(tp, tp.Const(x))) }
	tp := grad.NewTape()
	if err := tp.Backward(loss(tp)); err != nil {
		t.Fatal(err)
	}
	var square float64
	var trained []*grad.Param
	for _, p := range n.Params() {
		if p.Grad == nil {
			continue
		}
		trained = append(trained, p)
		for _, g := range p.Grad.Data() {
			square += float64(g) * float64(g)
		}
	}
	if square == 0 {
		return // nothing to learn
	}
	at := func(step float64) float64 {
		for _, p := range trained {
			for i, g := range p.Grad.Data() {
				p.Value.Data()[i] += float32(step) * g
			}
		}
		defer func() {
			for _, p := range trained {
				for i, g := range p.Grad.Data() {
					p.Value.Data()[i] -= float32(step) * g
				}
			}
		}()
		return float64(loss(grad.NewTape(grad.NoGrad())).Data()[0])
	}
	step := 1e-2 / math.Sqrt(square)
	if slope := (at(step) - at(-step)) / (2 * step); math.Abs(slope-square) > 0.02*square+1e-3 {
		t.Errorf("slope %v, the gradient says %v", slope, square)
	}
}

func TestGraphErrors(t *testing.T) {
	constant := Node{Op: "constant", Dims: []int{2}, Values: []float32{1, 2}}
	for want, nodes := range map[string][]Node{
		"no nodes":                    {},
		"unknown operation":           {{Op: "cos", In: in(0)}},
		"got 1 inputs":                {{Op: "add", In: in(0)}},
		"got 0 inputs":                {{Op: "concat"}},
		"value 1 does not exist":      {{Op: "relu", In: in(1)}},
		"invalid number":              {{Op: "scale", In: in(0), Args: []float64{math.NaN()}}},
		"wrong settings":              {{Op: "scale", In: in(0)}},
		"node 1 (relu)":               {{Op: "relu", In: in(0), Layer: ReLU()}},
		"a layer needs":               {constant, {Op: "layer", In: in(1), Layer: Dense(2)}},
		"does not depend":             {constant},
		"do not fit":                  {{Op: "constant", Dims: []int{3}, Values: make([]float32, 3)}, {Op: "add", In: in(0, 1)}},
		"matrices":                    {{Op: "matmul", In: in(0, 0)}},
		"matrices [2 2] and [2 1 2]":  {{Op: "expand", In: in(0), Dims: []int{2, 2}}, {Op: "reshape", In: in(1), Dims: []int{2, 1, 2}}, {Op: "matmul", In: in(1, 2)}},
		"matrices [2 2 2] and":        {{Op: "expand", In: in(0), Dims: []int{2, 2, 2}}, {Op: "expand", In: in(0), Dims: []int{3, 2, 2}}, {Op: "matmul", In: in(1, 2)}},
		"needs a table":               {{Op: "lookup", In: in(0, 0)}},
		"invalid limits":              {{Op: "clamp", In: in(0), Args: []float64{1, 0}}},
		"invalid settings [0 0 0 1]":  {{Op: "quantize", In: in(0), Args: []float64{0, 0, 0, 1}}},
		"invalid settings [1 0 2 1]":  {{Op: "quantize", In: in(0), Args: []float64{1, 0, 2, 1}}},
		"invalid settings [1 0.5 0":   {{Op: "quantize", In: in(0), Args: []float64{1, 0.5, 0, 1}}},
		"invalid settings [1 0 0 2e":  {{Op: "quantize", In: in(0), Args: []float64{1, 0, 0, 2e9}}},
		"[3] values of [2]":           {{Op: "topk", In: in(0), Dims: []int{3}}},
		"[] values of [2]":            {{Op: "topk", In: in(0)}},
		"[1] values of [2]":           {{Op: "topk", In: in(0), Dims: []int{1}, Args: []float64{2}}},
		"(topk): wrong settings":      {{Op: "topk", In: in(0), Dims: []int{1}, Args: []float64{1, 1}}},
		"[2] to [3]":                  {{Op: "reshape", In: in(0), Dims: []int{3}}},
		"[2] to [1]":                  {{Op: "expand", In: in(0), Dims: []int{1}}},
		"order [0 1]":                 {{Op: "permute", In: in(0), Dims: []int{0, 1}}},
		"order [1]":                   {{Op: "permute", In: in(0), Dims: []int{1}}},
		"needs a dimension, the":      {{Op: "slice", In: in(0), Dims: []int{0}}},
		"has no dimension 1":          {{Op: "slice", In: in(0), Dims: []int{1, 0, 1}}},
		"entries 1 to 3":              {{Op: "slice", In: in(0), Dims: []int{0, 1, 3}}},
		"needs a dimension and":       {{Op: "select", In: in(0), Dims: []int{0}}},
		"has no dimension -2":         {{Op: "select", In: in(0), Dims: []int{-2, 0}}},
		"entries [2]":                 {{Op: "select", In: in(0), Dims: []int{0, 2}}},
		"needs one dimension":         {{Op: "concat", In: in(0, 0)}},
		"has no dimension 5":          {{Op: "concat", In: in(0, 0), Dims: []int{5}}},
		"[2] and [2 1] do not fit":    {{Op: "reshape", In: in(0), Dims: []int{2, 1}}, {Op: "concat", In: in(0, 1), Dims: []int{0}}},
		"needs dimensions":            {{Op: "mean", In: in(0)}},
		"has no dimension 3":          {{Op: "sum", In: in(0), Dims: []int{3}}},
		"occurs twice":                {{Op: "max", In: in(0), Dims: []int{0, -1}}},
		"invalid shape":               {{Op: "parameter"}},
		"1 values for the shape":      {{Op: "constant", Dims: []int{2}, Values: []float32{1}}},
		"0 values for the shape":      {{Op: "constant", Dims: []int{2}}},
		"node 1 (layer): invalid out": {{Op: "layer", In: in(0), Layer: Dense(0)}},
	} {
		_, err := New(Config{Input: []int{2}, Layers: []Layer{Graph(nodes...)}})
		if strings.HasPrefix(want, "node 1 (layer)") {
			want = "node 1 (layer)"
		}
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v, want %q", err, want)
		}
	}
	g := Graph(Node{Op: "relu", In: in(0)})
	mustNew(t, []int{2}, g)
	if _, err := New(Config{Input: []int{2}, Layers: []Layer{g}}); err == nil {
		t.Error("a graph was used twice")
	}
	for _, js := range []string{
		`{"input":[2],"layers":[{"type":"graph","nodes":[{"op":"layer","in":[0]}]}]}`,
		`{"input":[2],"layers":[{"type":"graph","nodes":[{"op":"relu","in":[0]}],"layers":[{"type":"relu"}]}]}`,
	} {
		if _, err := Restore([]byte(js), func(string, []int) ([]float32, error) { return nil, nil }); err == nil || !strings.Contains(err.Error(), "layers") {
			t.Errorf("%s: %v", js, err)
		}
	}
	// A layer that fails stops the graph.
	n := mustNew(t, []int{2}, Graph(Node{Op: "layer", In: in(0), Layer: Embedding(3, 2)}, Node{Op: "relu", In: in(1)}, Node{Op: "relu", In: in(2)}))
	x, err := tensor.FromSlice([]float32{1, 7}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := n.Predict(x); err == nil {
		t.Error("no error for a token that does not exist")
	}
}

func TestGraphLookup(t *testing.T) {
	n := mustNew(t, []int{2}, Graph(Node{Op: "constant", Dims: []int{3, 2}, Values: []float32{1, 2, 3, 4, 5, 6}}, Node{Op: "lookup", In: in(1, 0)}))
	x, err := tensor.FromSlice([]float32{2, 0}, 2)
	if err != nil {
		t.Fatal(err)
	}
	if y, err := n.Predict(x); err != nil || !slices.Equal(y, []float32{5, 6, 1, 2}) {
		t.Errorf("%v %v", y, err)
	}
	if n.NumParams() != 0 {
		t.Error("constants count as trained")
	}
}
