package nn

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// memory is a team within one program. Package cluster has the real one.
type memory struct {
	*meeting
	rank  int
	calls int
	fail  int // the call that fails, counted from 1
}

type meeting struct {
	size    int
	mu      sync.Mutex
	changed *sync.Cond
	waiting int
	round   int
	closed  bool
	values  [][]float32 // of every member
	exact   [][]float64
	shared  []byte
	result  struct {
		values []float32
		exact  []float64
		shared []byte
	}
}

func newMemory(size int) []*memory {
	m := &meeting{size: size, values: make([][]float32, size), exact: make([][]float64, size)}
	m.changed = sync.NewCond(&m.mu)
	team := make([]*memory, size)
	for i := range team {
		team[i] = &memory{meeting: m, rank: i}
	}
	return team
}

var errGone = errors.New("the team is gone")

func (m *memory) Rank() int { return m.rank }
func (m *memory) Size() int { return m.size }
func (m *memory) Part(n int) (lo, hi int) {
	return n * m.rank / m.size, n * (m.rank + 1) / m.size
}

func (m *memory) Close() error {
	m.mu.Lock()
	defer m.mu.Unlock()
	m.closed = true
	m.changed.Broadcast()
	return nil
}

func (m *memory) wait(add func()) error {
	if m.calls++; m.calls == m.fail {
		return errGone
	}
	m.mu.Lock()
	defer m.mu.Unlock()
	add()
	round := m.round
	if m.waiting++; m.waiting == m.size {
		// Always in the same order, because sums of rounded numbers depend on it.
		m.result.values, m.result.exact, m.result.shared = addAll(m.values), addAll(m.exact), m.shared
		m.waiting = 0
		m.round++
		m.changed.Broadcast()
	}
	for m.round == round && !m.closed {
		m.changed.Wait()
	}
	if m.round == round {
		return errGone
	}
	return nil
}

func addAll[T float32 | float64](parts [][]T) []T {
	sum := make([]T, len(parts[0]))
	for _, p := range parts {
		for i, v := range p {
			sum[i] += v
		}
	}
	return sum
}

func (m *memory) Sum(ctx context.Context, values []float32, exact []float64) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	err := m.wait(func() { m.values[m.rank], m.exact[m.rank] = slices.Clone(values), slices.Clone(exact) })
	copy(values, m.result.values)
	copy(exact, m.result.exact)
	return err
}

func (m *memory) Share(_ context.Context, b []byte) ([]byte, error) {
	err := m.wait(func() {
		m.values[m.rank], m.exact[m.rank] = nil, nil
		if m.rank == 0 {
			m.shared = slices.Clone(b)
		}
	})
	return m.result.shared, err
}

// blobs are two clouds of points.
func blobs(t *testing.T, n int) data.Dataset {
	t.Helper()
	rng := rand.New(rand.NewPCG(3, 4))
	x, classes := make([]float32, 0, 2*n), make([]int, n)
	for i := range classes {
		classes[i] = i % 2
		x = append(x, float32(rng.NormFloat64()+float64(2*classes[i])), float32(rng.NormFloat64()))
	}
	set, err := data.Classification(must(tensor.FromSlice(x, n, 2)), classes)
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

type fitted struct {
	net     *Network
	history *History
	err     error
}

// fitTogether trains on every member at the same time. change adapts the configuration.
func fitTogether(t *testing.T, team []*memory, layers func() []Layer, train, val data.Dataset, change func(rank int, n *Network, cfg *FitConfig)) []fitted {
	t.Helper()
	out := make([]fitted, len(team))
	var wg sync.WaitGroup
	for i, m := range team {
		// The weights at the start differ; those of the leader count.
		n, err := New(Config{Input: []int{2}, Layers: layers(), Rand: rand.New(rand.NewPCG(uint64(i), 5))})
		if err != nil {
			t.Fatal(err)
		}
		cfg := FitConfig{Epochs: 3, BatchSize: 10, LearningRate: 0.01, Rand: rand.New(rand.NewPCG(uint64(i), 6)), Team: m, Workers: 2}
		if change != nil {
			change(i, n, &cfg)
		}
		out[i].net = n
		wg.Add(1)
		go func() {
			defer wg.Done()
			out[i].history, out[i].err = Fit(context.Background(), n, train, val, cfg)
		}()
	}
	wg.Wait()
	return out
}

func flat(n *Network) (w []float32) {
	for _, p := range n.params {
		w = append(w, p.Value.Data()...)
	}
	return w
}

func twoDense() []Layer { return []Layer{Dense(8), Tanh(), Dense(2)} }

func TestTeam(t *testing.T) {
	train, val := blobs(t, 57), blobs(t, 33) // the last batches are smaller than the team
	accuracy := Metric{Name: "mean", Higher: true, Value: func(out *tensor.Tensor, want data.Batch) (float64, error) {
		if out.Dim(0) != 33 || len(want.Classes) != 33 {
			return 0, fmt.Errorf("%v outputs, %d classes", out.Shape(), len(want.Classes))
		}
		var sum float64
		for _, v := range out.Data() {
			sum += float64(v)
		}
		return sum, nil
	}}
	for name, c := range map[string]struct {
		layers func() []Layer
		change func(rank int, n *Network, cfg *FitConfig)
		exact  bool // as good as on one computer
	}{
		"plain":       {twoDense, nil, true},
		"accumulate":  {twoDense, func(_ int, n *Network, c *FitConfig) { c.Accumulate, c.Prefetch = 3, 2 }, true},
		"few samples": {twoDense, func(_ int, n *Network, c *FitConfig) { c.BatchSize, c.WeightDecay, c.Epochs = 3, 0.01, 1 }, true},
		"everything": {twoDense, func(_ int, n *Network, c *FitConfig) {
			c.Average, c.ClipNorm, c.WeightDecay, c.Patience = 0.9, 0.5, 0.01, 2
			c.Metrics, c.Monitor = []Metric{accuracy}, "mean"
		}, true},
		"random": {func() []Layer { return []Layer{Dense(8), BatchNorm(), ReLU(), Dropout(0.3), Dense(2)} },
			func(_ int, n *Network, c *FitConfig) { c.Average = 0.9 }, false},
		"frozen": {func() []Layer { return []Layer{Dense(8), Tanh(), Dense(2)} },
			func(_ int, n *Network, c *FitConfig) {
				c.CacheFrozen = true
				if err := n.Freeze(n.params[0].Name, n.params[1].Name); err != nil {
					t.Error(err)
				}
			}, true},
	} {
		var alone fitted
		for _, size := range []int{1, 2, 4} {
			all := fitTogether(t, newMemory(size), c.layers, train, val, c.change)
			for i, f := range all {
				if f.err != nil {
					t.Fatalf("%s, computer %d of %d: %v", name, i, size, f.err)
				}
				if !slices.Equal(flat(f.net), flat(all[0].net)) {
					t.Errorf("%s: computer %d of %d has other weights", name, i, size)
				}
				if a, b := f.history.Epochs, all[0].history.Epochs; len(a) != len(b) || a[len(a)-1].ValLoss != b[len(b)-1].ValLoss {
					t.Errorf("%s: computer %d of %d has another history", name, i, size)
				}
			}
			if size == 1 {
				alone = all[0]
				continue
			}
			if !c.exact {
				continue
			}
			for i, w := range flat(all[0].net) {
				if d := math.Abs(float64(w - flat(alone.net)[i])); d > 1e-4 {
					t.Errorf("%s: %d computers: weight %d differs by %v", name, size, i, d)
					break
				}
			}
			a, b := alone.history.Epochs[0], all[0].history.Epochs[0]
			if math.Abs(a.TrainLoss-b.TrainLoss) > 1e-5 || math.Abs(a.ValLoss-b.ValLoss) > 1e-5 || a.ValAccuracy != b.ValAccuracy ||
				math.Abs(a.Metrics["mean"]-b.Metrics["mean"]) > 1e-3 {
				t.Errorf("%s: %d computers: %+v, alone %+v", name, size, b, a)
			}
		}
	}
}

// Without a team, a run with a checkpoint uses the same random numbers as a team.
func TestTeamAsAlone(t *testing.T) {
	train := blobs(t, 40)
	n := must(New(Config{Input: []int{2}, Layers: twoDense(), Rand: rand.New(rand.NewPCG(0, 5))}))
	if _, err := Fit(context.Background(), n, train, nil, FitConfig{
		Epochs: 3, BatchSize: 10, LearningRate: 0.01, Rand: rand.New(rand.NewPCG(0, 6)), Checkpoint: &storage{},
	}); err != nil {
		t.Fatal(err)
	}
	all := fitTogether(t, newMemory(3), twoDense, train, nil, nil)
	for i, w := range flat(all[2].net) {
		if d := math.Abs(float64(w - flat(n)[i])); d > 1e-4 {
			t.Fatalf("weight %d differs by %v", i, d)
		}
	}
}

// storage is a checkpoint in memory.
type storage struct {
	state *TrainingState
	err   error
}

func (s *storage) Load() (*TrainingState, error) { return s.state, s.err }
func (s *storage) Save(state *TrainingState) error {
	c := &TrainingState{Values: map[string][]float32{}, Info: bytes.Clone(state.Info)}
	for name, v := range state.Values {
		c.Values[name] = slices.Clone(v)
	}
	s.state = c
	return nil
}

func TestTeamCheckpoint(t *testing.T) {
	train, val := blobs(t, 40), blobs(t, 20)
	layers := func() []Layer { return []Layer{Dense(8), ReLU(), Dropout(0.2), Dense(2)} }
	run := func(s *storage, epochs int) []fitted {
		return fitTogether(t, newMemory(3), layers, train, val, func(rank int, n *Network, c *FitConfig) {
			c.Epochs = epochs
			if rank == 0 {
				c.Checkpoint = s
			}
		})
	}
	whole := run(&storage{}, 4)
	s := &storage{}
	run(s, 2)
	resumed := run(s, 4)
	for i := range whole {
		if whole[i].err != nil || resumed[i].err != nil {
			t.Fatal(whole[i].err, resumed[i].err)
		}
		if !slices.Equal(flat(whole[i].net), flat(resumed[i].net)) || len(resumed[i].history.Epochs) != 4 {
			t.Errorf("computer %d continues differently", i)
		}
	}
	for _, f := range run(&storage{err: errGone}, 1) {
		if f.err == nil {
			t.Error("a checkpoint that cannot be read gives no error")
		}
	}
	// One of the others has an optimizer that cannot continue.
	for _, f := range fitTogether(t, newMemory(2), layers, train, val, func(rank int, n *Network, c *FitConfig) {
		c.Epochs = 6
		if rank == 0 {
			c.Checkpoint = s
		} else {
			c.Optimizer = stateless{SGD()}
		}
	}) {
		if f.err == nil {
			t.Error("an optimizer without a state gives no error")
		}
	}
}

type stateless struct{ Optimizer }

func TestTeamStops(t *testing.T) {
	train := blobs(t, 40)
	for name, change := range map[string]func(rank int, n *Network, c *FitConfig){
		"step": func(rank int, n *Network, c *FitConfig) {
			if rank == 1 {
				c.OnStep = func(s StepStats) bool { return s.Step < 1 }
			}
		},
		"last step": func(rank int, n *Network, c *FitConfig) {
			if rank == 1 {
				c.OnStep = func(s StepStats) bool { return s.Step < s.Steps-1 }
			}
		},
		"epoch": func(rank int, n *Network, c *FitConfig) {
			if rank == 2 {
				c.OnEpoch = func(EpochStats) bool { return false }
			}
		},
	} {
		all := fitTogether(t, newMemory(3), twoDense, train, nil, change)
		for i, f := range all {
			if f.err != nil || f.history.Stop != StopCallback || len(f.history.Epochs) != 1 || !slices.Equal(flat(f.net), flat(all[0].net)) {
				t.Errorf("%s: computer %d: %v, %+v", name, i, f.err, f.history)
			}
		}
	}
}

type broken struct{ data.Dataset }

func (broken) Batch([]int) (data.Batch, error) { return data.Batch{}, errGone }

func TestTeamErrors(t *testing.T) {
	train := blobs(t, 40)
	for name, change := range map[string]func(rank int, n *Network, c *FitConfig){
		"configuration": func(rank int, n *Network, c *FitConfig) { c.LearningRate += float64(rank) },
		"invalid": func(rank int, n *Network, c *FitConfig) {
			if rank == 1 {
				c.BatchSize = -1
			}
		},
	} {
		for i, f := range fitTogether(t, newMemory(3), twoDense, train, nil, change) {
			if f.err == nil || name == "configuration" && !errors.Is(f.err, errTeam) {
				t.Errorf("%s: computer %d: %v", name, i, f.err)
			}
			if name == "configuration" && i > 0 && !strings.Contains(f.err.Error(), "LearningRate") {
				t.Errorf("the message does not name the difference: %v", f.err)
			}
		}
	}
	for i, f := range fitTogether(t, newMemory(2), twoDense, broken{train}, nil, nil) {
		if f.err == nil {
			t.Errorf("computer %d: no error", i)
		}
	}
	// Wherever the connection breaks, everybody gets an error.
	layers := func() []Layer { return []Layer{Dense(4), BatchNorm(), Dense(2)} }
	for fail := 1; ; fail++ {
		team := newMemory(2)
		team[1].fail = fail
		all := fitTogether(t, team, layers, train, train, func(rank int, n *Network, c *FitConfig) { c.Epochs, c.BatchSize = 1, 20 })
		if all[0].err == nil && all[1].err == nil {
			if fail < 10 {
				t.Errorf("only %d calls", fail)
			}
			break
		}
		// After the last call, the other one has all it needs.
		if all[1].err == nil || all[0].err == nil && team[1].calls < fail {
			t.Errorf("call %d: %v, %v", fail, all[0].err, all[1].err)
		}
	}
}

// Rounding differs between processors. After every epoch, all have the same weights again.
func TestTeamDrift(t *testing.T) {
	all := fitTogether(t, newMemory(2), twoDense, blobs(t, 40), nil, func(rank int, n *Network, c *FitConfig) {
		c.OnStep = func(StepStats) bool {
			n.params[0].Value.Data()[0] += float32(rank) * 1e-3
			return true
		}
	})
	if all[0].err != nil || all[1].err != nil || !slices.Equal(flat(all[0].net), flat(all[1].net)) {
		t.Errorf("%v, %v, or the weights differ", all[0].err, all[1].err)
	}
}

func TestTrainerTeam(t *testing.T) {
	train := blobs(t, 40)
	layers := func() []Layer { return []Layer{Dense(4), BatchNorm(), Dense(2)} }
	for fail := range 7 {
		team := newMemory(2)
		team[1].fail = fail
		nets, errs := make([]*Network, 2), make([]error, 2)
		var wg sync.WaitGroup
		for i, m := range team {
			nets[i] = must(New(Config{Input: []int{2}, Layers: layers(), Rand: rand.New(rand.NewPCG(uint64(i), 5))}))
			wg.Add(1)
			go func() {
				defer wg.Done()
				defer func() { _ = m.Close() }()
				tr, err := NewTrainer(nets[i], FitConfig{Team: m})
				if errs[i] = err; err != nil {
					return
				}
				b := must(train.Batch([]int{4 * i, 4*i + 1, 4*i + 2, 4*i + 3}))
				if _, errs[i] = tr.Step(func(t *grad.Tape) *grad.Var {
					return defaultLoss(t, tr.Forward(t, t.Const(b.X)), b)
				}); errs[i] != nil {
					return
				}
			}()
		}
		wg.Wait()
		if fail == 0 {
			if errs[0] != nil || errs[1] != nil || !slices.Equal(flat(nets[0]), flat(nets[1])) {
				t.Errorf("%v, weights are the same: %v", errs, slices.Equal(flat(nets[0]), flat(nets[1])))
			}
		} else if fail < 6 && errs[1] == nil {
			t.Errorf("call %d: no error", fail)
		}
	}
}
