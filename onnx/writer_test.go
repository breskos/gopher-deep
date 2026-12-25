package onnx

import (
	"encoding/json"
	"math/rand/v2"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/nn"
)

// parts returns what Write starts from: the layers and the parameters.
func parts(t *testing.T, n *nn.Network) ([]layer, map[string]values, result) {
	t.Helper()
	js, err := n.Architecture()
	if err != nil {
		t.Fatal(err)
	}
	var a struct {
		Layers []layer `json:"layers"`
	}
	if err := json.Unmarshal(js, &a); err != nil {
		t.Fatal(err)
	}
	params := map[string]values{}
	for _, p := range n.Params() {
		params[p.Name] = values{p.Value.Shape(), p.Value.Data()}
	}
	in := result{name: "input", shape: n.Input()}
	if len(a.Layers) > 0 && a.Layers[0].Type == "embedding" {
		in.tokens = true
	}
	return a.Layers, params, in
}

// Every parameter that is missing is an error, never a crash, except for the
// bias of filters, which is optional.
func TestWriteMissingParameters(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for name, e := range examples() {
		n, err := nn.New(nn.Config{Input: e.input, Layers: e.layers, Rand: rng})
		if err != nil {
			t.Fatal(name, err)
		}
		layers, params, in := parts(t, n)
		for missing := range params {
			g := &graph{params: map[string]values{}}
			for k, v := range params {
				if k != missing {
					g.params[k] = v
				}
			}
			_, err := g.sequential(layers, "", in)
			if err == nil && strings.HasSuffix(missing, ".bias") {
				continue // filters may have no bias
			}
			if err == nil || !strings.Contains(err.Error(), "no parameter") {
				t.Errorf("%s without %s: %v", name, missing, err)
			}
		}
	}
}

// Layers that no network of package nn has are an error.
func TestWriteImpossibleLayers(t *testing.T) {
	attention := map[string]values{}
	for _, p := range []string{"query", "key", "value", "output"} {
		attention["0."+p+".weight"] = values{[]int{4, 4}, make([]float32, 16)}
		attention["0."+p+".bias"] = values{[]int{4}, make([]float32, 4)}
	}
	for _, c := range []struct {
		js     string
		in     result
		params map[string]values
		want   string
	}{
		{`[{"type":"dense","size":2}]`, result{shape: []int{3}, tokens: true}, nil, "tokens need an Embedding"},
		{`[{"type":"unknown"}]`, result{shape: []int{3}}, nil, "cannot be exported"},
		{`[{"type":"meantokens"}]`, result{shape: []int{3, 4}}, nil, "padding is not known"},
		{`[{"type":"attention","heads":2,"padding":true}]`, result{shape: []int{3, 4}}, attention, "padding is not known"},
		{`[{"type":"conditional","layers":[]}]`, result{shape: []int{3}}, nil, "needs two inputs"},
		{`[{"type":"conditional","layers":[{"shape":[1]},{"shape":[2],"layers":[{"type":"dense","size":2}]}]}]`, result{shape: []int{3}}, nil, "no parameter"},
		{`[{"type":"inputs","layers":[{"shape":[3],"layers":[{"type":"dense","size":2}]}]}]`, result{shape: []int{3}}, nil, "no parameter"},
		{`[{"type":"graph","nodes":[{"op":"slice","in":[0],"dims":[0,0,2]},{"op":"slice","in":[0],"dims":[0,0,3]},{"op":"add","in":[1,2]}]}]`,
			result{shape: []int{3}}, nil, "do not fit"},
		{`[{"type":"graph","nodes":[{"op":"reshape","in":[0],"dims":[2,2,1]},{"op":"reshape","in":[0],"dims":[3,1,4]},{"op":"matmul","in":[1,2]}]}]`,
			result{shape: []int{4}}, nil, "do not fit"},
		{`[{"type":"graph","nodes":[{"op":"unknown","in":[0]}]}]`, result{shape: []int{3}}, nil, `"unknown" cannot be exported`},
	} {
		var layers []layer
		if err := json.Unmarshal([]byte(c.js), &layers); err != nil {
			t.Fatal(err)
		}
		g := &graph{params: c.params}
		if _, err := g.sequential(layers, "", c.in); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want %q", c.js, err, c.want)
		}
	}
	// Inside of a graph, only the input could be tokens, which layer refuses
	// before.
	var l layer
	if err := json.Unmarshal([]byte(`{"type":"graph","nodes":[{"op":"gelu","in":[0]}]}`), &l); err != nil {
		t.Fatal(err)
	}
	if _, err := (&graph{}).block(l, "", result{shape: []int{3}, tokens: true}); err == nil {
		t.Error("no error for tokens")
	}
	if name := (&graph{}).samples([]node{{fixed: true}}); name != "" {
		t.Errorf("samples of constants: %q", name)
	}
}
