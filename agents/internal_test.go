package agents

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
)

// walk is a world that never ends by itself.
type walk struct{ at float32 }

func (w *walk) Spec() ([]int, Actions)    { return []int{1}, Actions{Choices: 2} }
func (w *walk) Reset() ([]float32, error) { w.at = 0; return []float32{0}, nil }
func (w *walk) Step(a Action) ([]float32, float64, bool, error) {
	w.at += float32(2*a.Choice - 1)
	return []float32{w.at}, float64(w.at), false, nil
}

func walks() (World, error) { return &walk{}, nil }

// faulty is a custom layer that fails, or gives NaN, after some calls.
type faulty struct {
	left *atomic.Int64
	nan  bool
}

func (f faulty) Build(_ *nn.Builder, in []int) ([]int, error) { return in, nil }

func (f faulty) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if f.left.Add(-1) >= 0 {
		return x
	}
	if f.nan {
		return t.Scale(x, math.NaN())
	}
	return t.Fail(errors.New("broken layer"))
}

func body(f faulty) func() []nn.Layer {
	return func() []nn.Layer { return []nn.Layer{nn.Flatten(), f, nn.Dense(8), nn.Tanh()} }
}

func small(f faulty) Config {
	return Config{Steps: 160, Worlds: 2, MaxSteps: 3, Body: body(f), Rand: rand.New(rand.NewPCG(1, 2))}
}

// TrainDQN used to copy its network through Architecture, which fails for custom layers.
func TestDQNWithCustomLayers(t *testing.T) {
	var left atomic.Int64
	left.Store(math.MaxInt64)
	a, err := TrainDQN(context.Background(), walks, small(faulty{left: &left}))
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Act([]float32{1}); err != nil {
		t.Fatal(err)
	}
	// An agent whose network fails.
	left.Store(0)
	if _, err := a.Act([]float32{1}); err == nil {
		t.Error("Act hides the error of the network")
	}
}

// Every place where a network runs passes its error on.
func TestFailingNetworks(t *testing.T) {
	for name, how := range map[string]func(context.Context, func() (World, error), Config) (*Agent, error){"ppo": TrainPPO, "dqn": TrainDQN} {
		var left atomic.Int64
		left.Store(math.MaxInt64)
		if _, err := how(context.Background(), walks, small(faulty{left: &left})); err != nil {
			t.Fatal(err)
		}
		calls := math.MaxInt64 - left.Load()
		failed := 0
		for n := range calls {
			left.Store(n)
			if _, err := how(context.Background(), walks, small(faulty{left: &left})); err != nil {
				failed++
			}
		}
		t.Logf("%s: %d calls", name, calls)
		if failed != int(calls) {
			t.Errorf("%s: %d of %d failures found", name, failed, calls)
		}
	}
}

func TestUnstableDQN(t *testing.T) {
	var left atomic.Int64
	left.Store(200)
	if _, err := TrainDQN(context.Background(), walks, small(faulty{left: &left, nan: true})); err == nil || !strings.Contains(err.Error(), "unstable") {
		t.Error("NaN in the network: no error")
	}
}

func TestOddSettings(t *testing.T) {
	ctx := context.Background()
	for name, how := range map[string]func(context.Context, func() (World, error), Config) (*Agent, error){"ppo": TrainPPO, "dqn": TrainDQN} {
		if _, err := how(ctx, walks, Config{LearningRate: math.Inf(1)}); err == nil {
			t.Errorf("%s: infinite learning rate", name)
		}
		// Body gives other layers the second time.
		for _, second := range [][]nn.Layer{{nn.Dense(0)}, {nn.Dense(9)}, {nn.Dense(8), nn.Dense(8)}} {
			calls := 0
			change := func() []nn.Layer {
				if calls++; calls > 1 {
					return second
				}
				return []nn.Layer{nn.Dense(8)}
			}
			if _, err := how(ctx, walks, Config{Steps: 10, Body: change}); err == nil && name == "dqn" {
				t.Errorf("%s: Body changes: no error", name)
			}
		}
	}
	// An agent whose network does not fit its view.
	net, err := nn.New(nn.Config{Input: []int{3}, Layers: []nn.Layer{nn.Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	a := &Agent{net: net, see: []int{3}, actions: Actions{Choices: 2}, view: newView(2)}
	if _, err := a.Act([]float32{1, 2}); err == nil {
		t.Error("a view of the wrong size")
	}
	a.view.Count = math.NaN()
	if err := a.Save(filepath.Join(t.TempDir(), "a")); err == nil {
		t.Error("a count that is not a number")
	}
}
