package detect

import (
	"context"
	"errors"
	"math"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

var errRefused = errors.New("refused")

// refuses passes its input on until now is set.
type refuses struct{ now *bool }

func (refuses) Build(_ *nn.Builder, in []int) ([]int, error) { return in, nil }

func (l refuses) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if *l.now {
		return t.Fail(errRefused)
	}
	return x
}

func TestNetworkThatFailsLater(t *testing.T) {
	set, err := data.Windows(plant(t, 60, 1), 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	now := false
	d, err := Train(context.Background(), set, Config{Layers: []nn.Layer{nn.Dense(values), refuses{&now}}, Fit: nn.FitConfig{Epochs: 1}})
	if err != nil {
		t.Fatal(err)
	}
	b, _ := set.Batch([]int{0})
	x, _ := tensor.FromSlice(b.X.Data(), d.Input()...)
	now = true
	if _, err := d.Check(x); !errors.Is(err, errRefused) {
		t.Errorf("check: %v", err)
	}
	if err := d.setLimits(context.Background(), set, 0.1); !errors.Is(err, errRefused) {
		t.Errorf("limits: %v", err)
	}
}

func TestHugeSample(t *testing.T) {
	set, err := data.Windows(plant(t, 60, 1), 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	d, err := Train(context.Background(), set, Config{Fit: nn.FitConfig{Epochs: 1}})
	if err != nil {
		t.Fatal(err)
	}
	x, _ := tensor.New(d.Input()...)
	for i := range x.Data() {
		x.Data()[i] = math.MaxFloat32
	}
	r, err := d.Check(x)
	if err != nil || !r.Unusual || r.Score != math.MaxFloat64 {
		t.Errorf("%+v %v", r, err)
	}
}
