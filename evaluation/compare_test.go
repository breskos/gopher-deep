package evaluation

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// line returns a network that computes factor·x for every output.
func line(t *testing.T, factors ...float32) *nn.Network {
	t.Helper()
	n, err := nn.New(nn.Config{Input: []int{1}, Layers: []nn.Layer{nn.Dense(len(factors))}, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	for _, p := range n.Params() {
		clear(p.Value.Data())
		if p.Value.Dims() == 2 {
			copy(p.Value.Data(), factors)
		}
	}
	return n
}

func TestCompare(t *testing.T) {
	ctx := context.Background()
	rng := rand.New(rand.NewPCG(3, 1))
	const samples = 400
	x, _ := tensor.New(samples, 1)
	y, _ := tensor.New(samples, 1)
	classes := make([]int, samples)
	for i := range samples {
		v := rng.Float32()*2 - 1
		x.Data()[i], y.Data()[i] = v, 2*v
		if v > 0 {
			classes[i] = 1
		}
	}
	classes[7] = -1 // no target
	labeled, err := data.Classification(x, classes)
	if err != nil {
		t.Fatal(err)
	}
	good, bad := line(t, -1, 1), line(t, 1, -1)
	c, err := Compare(ctx, bad, good, labeled)
	if err != nil {
		t.Fatal(err)
	}
	if c.Samples != samples-1 || c.Current != 0 || c.Candidate != 1 || c.Gain != 1 || c.Error != 0 || !c.Better() {
		t.Errorf("%+v", c)
	}
	if c, err = Compare(ctx, good, good, labeled); err != nil || c.Gain != 0 || c.Better() {
		t.Errorf("the same network: %+v %v", c, err)
	}

	values, err := data.Regression(x, y)
	if err != nil {
		t.Fatal(err)
	}
	c, err = Compare(ctx, line(t, 1), line(t, 1.9), values)
	if err != nil {
		t.Fatal(err)
	}
	if !(math.Abs(c.Gain-(c.Current-c.Candidate)) < 1e-9) || !(math.Abs(c.Candidate/c.Current-0.1) < 1e-3) || !(c.Error > 0) || !c.Better() {
		t.Errorf("values: %+v", c)
	}
	if c, err = Compare(ctx, line(t, 1.9), line(t, 1), values); err != nil || c.Better() || !(c.Gain < 0) {
		t.Errorf("a worse candidate: %+v %v", c, err)
	}

	// Two more right answers of 400 can be chance.
	noisy := &Comparison{Samples: 400, Gain: 0.005, Error: 0.005}
	if noisy.Better() {
		t.Error("chance counts as better")
	}
	if _, err := Compare(ctx, nil, good, labeled); err == nil {
		t.Error("no error without a network")
	}
	if _, err := Compare(ctx, good, nil, labeled); err == nil {
		t.Error("no error without a candidate")
	}
	if _, err := Compare(ctx, good, line(t, 1), labeled); err == nil {
		t.Error("no error for other outputs")
	}
	if _, err := Compare(ctx, good, good, values); err == nil {
		t.Error("no error for other targets")
	}
}
