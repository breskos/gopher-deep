package models

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Ratings follow from hidden tastes. The network must predict those it has not
// seen better than the mean does.
func TestRecommenderRatings(t *testing.T) {
	const users, items = 60, 40
	rng := synth.Rand(1)
	taste := func(n int) [][2]float64 {
		all := make([][2]float64, n)
		for i := range all {
			all[i] = [2]float64{rng.NormFloat64(), rng.NormFloat64()}
		}
		return all
	}
	a, b := taste(users), taste(items)
	x, err := tensor.New(users*items, 2)
	if err != nil {
		t.Fatal(err)
	}
	y, err := tensor.New(users*items, 1)
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range rng.Perm(users * items) {
		u, v := p/items, p%items
		x.Data()[2*i], x.Data()[2*i+1] = float32(u), float32(v)
		y.Data()[i] = float32(a[u][0]*b[v][0] + a[u][1]*b[v][1])
	}
	set, err := data.Regression(x, y)
	if err != nil {
		t.Fatal(err)
	}
	seen, fresh, err := data.Cut(set, 0.3)
	if err != nil {
		t.Fatal(err)
	}
	n, err := nn.New(nn.Config{Input: []int{2}, Layers: append(Recommender(users, items, 8), nn.Dot()), Rand: rng})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := nn.Fit(context.Background(), n, seen, nil, nn.FitConfig{Epochs: 40, LearningRate: 0.01, WeightDecay: 0.01, Rand: rng}); err != nil {
		t.Fatal(err)
	}
	e, err := nn.Evaluate(context.Background(), n, fresh)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("typical error %.3f, ratings vary by about 1.4", math.Sqrt(e.Loss))
	if e.Loss > 0.2 {
		t.Errorf("error %v", e.Loss)
	}
}

func TestDenseAutoencoder(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{4, 3}, Layers: DenseAutoencoder([]int{4, 3}, 2)})
	if err != nil {
		t.Fatal(err)
	}
	if out := n.Output(); len(out) != 2 || out[0] != 4 || out[1] != 3 {
		t.Errorf("output %v", out)
	}
}
