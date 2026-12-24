package agents_test

import (
	"bytes"
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/breskos/gopher-deep/agents"
	"github.com/breskos/gopher-deep/internal/worlds"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
)

var ctx = context.Background()

type train = func(context.Context, func() (agents.World, error), agents.Config) (*agents.Agent, error)

func seeded(n uint64) *rand.Rand { return rand.New(rand.NewPCG(n, 1)) }

// starts returns a function that starts worlds with different seeds.
func starts(f func(seed uint64) agents.World) func() (agents.World, error) {
	seed := uint64(0)
	return func() (agents.World, error) { seed++; return f(seed), nil }
}

func pole(seed uint64) agents.World  { return worlds.NewPole(seed) }
func swing(seed uint64) agents.World { return worlds.NewSwing(seed) }
func maze(seed uint64) agents.World  { return worlds.NewMaze(5, seed) }

func learn(t *testing.T, how train, world func(uint64) agents.World, cfg agents.Config) (*agents.Agent, agents.Result) {
	t.Helper()
	if cfg.Rand == nil {
		cfg.Rand = seeded(1)
	}
	a, err := how(ctx, starts(world), cfg)
	if err != nil {
		t.Fatal(err)
	}
	r, err := a.Play(ctx, world(999), 50, cfg.MaxSteps)
	if err != nil {
		t.Fatal(err)
	}
	return a, r
}

func rule(t *testing.T, w agents.World, maxSteps int, f func(seen []float32, allowed []bool) (agents.Action, error)) agents.Result {
	t.Helper()
	r, err := agents.Play(ctx, w, f, 50, maxSteps)
	if err != nil {
		t.Fatal(err)
	}
	return r
}

func TestPole(t *testing.T) {
	t.Parallel()
	// The simple rule pushes to the side to which the pole leans.
	simple := rule(t, pole(999), 500, func(seen []float32, _ []bool) (agents.Action, error) {
		if seen[2] > 0 {
			return agents.Action{Choice: 1}, nil
		}
		return agents.Action{}, nil
	})
	_, ppo := learn(t, agents.TrainPPO, pole, agents.Config{Steps: 60_000, MaxSteps: 500})
	_, dqn := learn(t, agents.TrainDQN, pole, agents.Config{Steps: 30_000, MaxSteps: 500})
	t.Logf("steps: PPO %.0f, DQN %.0f, simple rule %.0f", ppo.Mean, dqn.Mean, simple.Mean)
	if ppo.Mean < 450 || dqn.Mean < 350 || simple.Mean > 100 {
		t.Errorf("steps: PPO %.0f, DQN %.0f, simple rule %.0f", ppo.Mean, dqn.Mean, simple.Mean)
	}
}

func TestSwing(t *testing.T) {
	t.Parallel()
	// The simple rule pushes in the direction of the movement.
	simple := rule(t, swing(999), 200, func(seen []float32, _ []bool) (agents.Action, error) {
		return agents.Action{Values: []float32{float32(math.Copysign(1, float64(seen[2])))}}, nil
	})
	a, r := learn(t, agents.TrainPPO, swing, agents.Config{Steps: 200_000, MaxSteps: 200, Discount: 0.95})
	t.Logf("rewards: %.0f, simple rule %.0f", r.Mean, simple.Mean)
	if r.Mean < -200 || simple.Mean > -400 {
		t.Errorf("rewards: %.0f, simple rule %.0f", r.Mean, simple.Mean)
	}
	path := filepath.Join(t.TempDir(), "swing.gdeep")
	if err := a.Save(path); err != nil {
		t.Fatal(err)
	}
	b, err := agents.Load(path)
	if err != nil {
		t.Fatal(err)
	}
	seen := []float32{0.5, -0.8, 1}
	want, _ := a.Act(seen)
	if got, err := b.Act(seen); err != nil || !slices.Equal(got.Values, want.Values) || len(got.Values) != 1 {
		t.Errorf("after loading: %v, want %v (%v)", got, want, err)
	}
	if see, actions := b.Spec(); !slices.Equal(see, []int{3}) || actions.Values != 1 {
		t.Errorf("spec %v %v", see, actions)
	}
}

func TestMaze(t *testing.T) {
	t.Parallel()
	rng := seeded(5)
	random := rule(t, maze(999), 50, func(_ []float32, allowed []bool) (agents.Action, error) {
		for {
			if c := rng.IntN(4); allowed[c] {
				return agents.Action{Choice: c}, nil
			}
		}
	})
	_, r := learn(t, agents.TrainPPO, maze, agents.Config{Steps: 50_000, MaxSteps: 50, Discount: 0.95})
	t.Logf("rewards: %.2f in %.1f steps, by chance %.2f in %.1f", r.Mean, r.Steps, random.Mean, random.Steps)
	if r.Mean < 0.5 || r.Mean < random.Mean+0.3 {
		t.Errorf("rewards: %.2f, by chance %.2f", r.Mean, random.Mean)
	}
	// Learning from memory with choices that are not allowed.
	_, d := learn(t, agents.TrainDQN, maze, agents.Config{Steps: 1500, MaxSteps: 20, Memory: 300, Width: 16})
	if len(d.Rewards) != 50 {
		t.Errorf("%d episodes", len(d.Rewards))
	}
}

// The same seed gives the same agent, even though the worlds run at the same time.
func TestRepeatable(t *testing.T) {
	t.Parallel()
	for _, how := range []train{agents.TrainPPO, agents.TrainDQN} {
		var first float32
		for i := range 2 {
			a, _ := learn(t, how, pole, agents.Config{Steps: 3000, MaxSteps: 30})
			path := filepath.Join(t.TempDir(), "a")
			if err := a.Save(path); err != nil {
				t.Fatal(err)
			}
			m, err := persist.LoadModel(path)
			if err != nil {
				t.Fatal(err)
			}
			if v := m.Network.Params()[0].Value.Data()[0]; i == 0 {
				first = v
			} else if v != first {
				t.Errorf("weights %v and %v", first, v)
			}
		}
	}
}

func TestProgress(t *testing.T) {
	var out bytes.Buffer
	calls := 0
	body := func() []nn.Layer { return []nn.Layer{nn.Dense(8), nn.ReLU()} }
	cfg := agents.Config{Steps: 100_000, Worlds: 2, Progress: &out, Body: body, OnUpdate: func(s agents.Stats) bool {
		calls++
		return s.Steps < 6000
	}}
	for _, how := range []train{agents.TrainPPO, agents.TrainDQN} {
		calls = 0
		out.Reset()
		if _, err := how(ctx, starts(pole), cfg); err != nil {
			t.Fatal(err)
		}
		if calls < 2 || !strings.Contains(out.String(), "of 100000 steps") || !strings.Contains(out.String(), "reward") {
			t.Errorf("%d calls, progress %q", calls, out.String())
		}
	}
}

// odd is a world with mistakes.
type odd struct {
	see     []int
	actions agents.Actions
	reset   []float32
	step    []float32
	reward  float64
	done    bool
	allowed []bool
	fails   error
	later   error
}

func (o *odd) Spec() ([]int, agents.Actions) { return o.see, o.actions }
func (o *odd) Reset() ([]float32, error)     { return o.reset, o.fails }
func (o *odd) Step(agents.Action) ([]float32, float64, bool, error) {
	return o.step, o.reward, o.done, o.later
}

type limited struct{ *odd }

func (l limited) Allowed() []bool { return l.allowed }

func fine() *odd {
	return &odd{see: []int{1}, actions: agents.Actions{Choices: 2}, reset: []float32{1}, step: []float32{1}, reward: 1}
}

func TestErrors(t *testing.T) {
	nan := float32(math.NaN())
	broken := errors.New("broken")
	for name, change := range map[string]func(o *odd) agents.World{
		"shape":        func(o *odd) agents.World { o.see = nil; return o },
		"no actions":   func(o *odd) agents.World { o.actions = agents.Actions{}; return o },
		"both":         func(o *odd) agents.World { o.actions.Values = 1; return o },
		"values":       func(o *odd) agents.World { o.reset = nil; return o },
		"NaN":          func(o *odd) agents.World { o.step = []float32{nan}; return o },
		"reward":       func(o *odd) agents.World { o.reward = math.Inf(1); return o },
		"reset":        func(o *odd) agents.World { o.fails = broken; return o },
		"step":         func(o *odd) agents.World { o.later = broken; return o },
		"length":       func(o *odd) agents.World { o.step = []float32{1, 2}; return o },
		"nothing":      func(o *odd) agents.World { o.allowed = make([]bool, 2); return limited{o} },
		"wrong number": func(o *odd) agents.World { o.allowed = []bool{true}; return limited{o} },
		"nil":          func(*odd) agents.World { return nil },
	} {
		for i, how := range []train{agents.TrainPPO, agents.TrainDQN} {
			for _, limit := range []int{0, 1} {
				start := func() (agents.World, error) { return change(fine()), nil }
				if _, err := how(ctx, start, agents.Config{Steps: 2000, MaxSteps: limit}); err == nil {
					t.Errorf("%s: no error from %d", name, i)
				}
			}
		}
	}
	start := func() (agents.World, error) { return fine(), nil }
	stopped, cancel := context.WithCancel(ctx)
	cancel()
	var n atomic.Int32
	differ := func() (agents.World, error) {
		o := fine()
		o.actions.Choices += int(n.Add(1))
		return o, nil
	}
	failing := func() (agents.World, error) { return nil, broken }
	image := func() []nn.Layer { return []nn.Layer{nn.Reshape(1, 1)} }
	for _, how := range []train{agents.TrainPPO, agents.TrainDQN} {
		for name, f := range map[string]func() error{
			"no start": func() error { _, err := how(ctx, nil, agents.Config{}); return err },
			"stopped":  func() error { _, err := how(stopped, start, agents.Config{}); return err },
			"differ":   func() error { _, err := how(ctx, differ, agents.Config{}); return err },
			"failing":  func() error { _, err := how(ctx, failing, agents.Config{}); return err },
			"settings": func() error { _, err := how(ctx, start, agents.Config{Discount: 2}); return err },
			"body":     func() error { _, err := how(ctx, start, agents.Config{Body: image}); return err },
			"layer": func() error {
				_, err := how(ctx, start, agents.Config{Body: func() []nn.Layer { return []nn.Layer{nn.Dense(0)} }})
				return err
			},
		} {
			if f() == nil {
				t.Errorf("%s: no error", name)
			}
		}
	}
	if _, err := agents.TrainDQN(ctx, starts(swing), agents.Config{}); err == nil {
		t.Error("TrainDQN accepts values")
	}

	a, err := agents.TrainPPO(ctx, start, agents.Config{Steps: 1})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := a.Act([]float32{1}, false, true); err != nil || got.Choice != 1 {
		t.Errorf("got %v, %v", got, err)
	}
	for _, allowed := range [][]bool{{true}, {false, false}} {
		if _, err := a.Act([]float32{1}, allowed...); err == nil {
			t.Errorf("allowed %v: no error", allowed)
		}
	}
	if _, err := a.Act(nil); err == nil {
		t.Error("Act without values")
	}
	bad := func(o *odd) error { _, err := a.Play(ctx, o, 1, 5); return err }
	resets, steps, sees := fine(), fine(), fine()
	resets.fails, steps.later, sees.reset = broken, broken, nil
	if bad(resets) == nil || bad(steps) == nil || bad(sees) == nil {
		t.Error("Play hides an error")
	}
	if _, err := a.Play(stopped, fine(), 1, 0); !errors.Is(err, context.Canceled) {
		t.Errorf("got %v", err)
	}
	if _, err := agents.Play(ctx, nil, nil, 0, 0); err == nil {
		t.Error("Play without a world")
	}
}

func TestLoadErrors(t *testing.T) {
	dir := t.TempDir()
	if _, err := agents.Load(filepath.Join(dir, "missing")); err == nil {
		t.Error("a missing file")
	}
	net, err := nn.New(nn.Config{Input: []int{1}, Layers: []nn.Layer{nn.Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	for i, notes := range []string{"", `{"kind":"other"}`, `{"kind":"agent","see":[1],"actions":{"choices":3},"view":{"mean":[0],"squares":[0]}}`} {
		path := filepath.Join(dir, "model")
		if err := persist.SaveModel(path, &persist.Model{Network: net, Notes: notes}); err != nil {
			t.Fatal(err)
		}
		if _, err := agents.Load(path); err == nil {
			t.Errorf("notes %d: no error", i)
		}
	}
}
