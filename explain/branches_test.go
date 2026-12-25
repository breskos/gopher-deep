package explain

import (
	"context"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/nn"
)

// A fill that is no token makes the covered text fail.
func TestOcclusionWithAWrongFill(t *testing.T) {
	n := network(t, []int{4}, nn.Embedding(5, 2), nn.Flatten(), nn.Dense(1))
	x := tensorOf(t, []float32{1, 2, 3, 4}, 4)
	if _, err := Occlusion(n, x, 0, 1, 0); err != nil {
		t.Fatal(err)
	}
	if out, err := Occlusion(n, x, 0, 1, 100); err == nil {
		t.Errorf("%v for the fill 100 of 5 tokens", out)
	}
}

func TestTSNEWithoutRows(t *testing.T) {
	if _, err := TSNE(context.Background(), nil, TSNEConfig{}); err == nil {
		t.Error("no error")
	}
}

// A network that ignores its inputs makes all columns equally unimportant.
func TestPermutationTies(t *testing.T) {
	n := network(t, []int{3}, nn.Dense(2))
	for _, p := range n.Params() {
		clear(p.Value.Data())
	}
	set, _ := data.Classification(random(t, seeded(2), 20, 3), make([]int, 20))
	r, err := Permutation(context.Background(), n, set, evaluation.Accuracy, 2, seeded(3))
	if err != nil || len(r) != 3 {
		t.Fatalf("%+v %v", r, err)
	}
	for i, c := range r {
		if c.Column != i || c.Drop != 0 {
			t.Errorf("%+v", r)
		}
	}
}
