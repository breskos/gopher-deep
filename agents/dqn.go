package agents

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

const (
	ahead   = 3   // steps whose rewards are known before a guess follows
	sample  = 64  // remembered steps per change of the weights
	refresh = 250 // changes of the weights until the guesses use the new ones
)

// TrainDQN learns how much reward to expect after every choice, and takes the best one
// (deep Q-learning, with double estimates and rewards over three steps). It learns from
// remembered steps many times, so it needs fewer steps in the world than TrainPPO but more
// time for each. It works with Choices only.
func TrainDQN(ctx context.Context, start func() (World, error), cfg Config) (*Agent, error) {
	cfg, err := cfg.check(50_000, 4, 0.05, 0.001)
	if err != nil {
		return nil, err
	}
	c, err := newCrowd(start, cfg)
	if err != nil {
		return nil, err
	}
	if c.actions.Choices == 0 {
		return nil, errors.New("agents: TrainDQN needs Choices; TrainPPO can set values")
	}
	a := &Agent{see: c.see, actions: c.actions, view: newView(c.size)}
	if a.net, err = cfg.network(c.see, c.actions.Choices); err != nil {
		return nil, err
	}
	trainer, err := nn.NewTrainer(a.net, nn.FitConfig{LearningRate: cfg.LearningRate, ClipNorm: 10, Rand: cfg.Rand})
	// A second network for the guesses, built like the first, so that Body may hold
	// custom layers. Its weights are copied, so its seed does not matter.
	same := cfg
	same.Rand = rand.New(rand.NewPCG(0, 0))
	calm, other := same.network(c.see, c.actions.Choices)
	if err := errors.Join(err, other); err != nil {
		return nil, err
	}
	if !sameShapes(calm, a.net) {
		return nil, errors.New("agents: Body must return the same layers every time")
	}
	copyWeights(calm, a.net)
	m := &memory{size: c.size, room: max(cfg.Memory, 2*sample), choices: c.actions.Choices, limited: c.allowed != nil}
	warm := min(cfg.Steps/20, 1000)
	pending := make([][]moment, cfg.Worlds)
	actions, changes := make([]Action, cfg.Worlds), 0
	for c.stats.Steps < cfg.Steps {
		done := float64(c.stats.Steps) / float64(cfg.Steps)
		random := max(cfg.Explore, 1-done*4) // only chance at first, then less and less
		if err := choose(a, c, actions, random, cfg); err != nil {
			return nil, err
		}
		for i := range pending {
			pending[i] = append(pending[i], moment{seen: append([]float32(nil), c.seen[i*c.size:(i+1)*c.size]...), choice: actions[i].Choice, worth: 1})
		}
		a.view.learn(c.seen)
		if err := c.step(ctx, actions); err != nil {
			return nil, err
		}
		for i, e := range c.ends {
			// Every waiting step gets its share of the reward.
			for k := range pending[i] {
				s := &pending[i][k]
				s.reward += s.worth * c.rewards[i]
				s.worth *= cfg.Discount
			}
			next, all := c.seen, e != goesOn
			if e == cut {
				next = c.last
			}
			for len(pending[i]) > 0 && (all || len(pending[i]) >= ahead) {
				s := pending[i][0]
				pending[i] = pending[i][1:]
				if e == over {
					s.worth = 0
				}
				var allowed []bool
				if m.limited && e == goesOn {
					allowed = c.allowed[i*m.choices : (i+1)*m.choices]
				}
				m.add(s, next[i*c.size:(i+1)*c.size], allowed)
			}
		}
		if m.count < max(warm, sample) {
			continue
		}
		// One change of the weights for four steps.
		for range max(1, cfg.Worlds/4) {
			if err := errors.Join(trainer.SetLearningRate(cfg.LearningRate*(1-0.9*done)), m.learn(a, calm, trainer, cfg)); err != nil {
				return nil, err
			}
			if changes++; changes%refresh == 0 {
				copyWeights(calm, a.net)
			}
		}
		if !c.report(cfg) {
			break
		}
	}
	return a, nil
}

// choose takes the best choice in every world, or any with the chance random.
func choose(a *Agent, c *crowd, actions []Action, random float64, cfg Config) error {
	out, err := a.view.ask(a.net, c.seen)
	if err != nil {
		return err
	}
	n := c.actions.Choices
	for i := range actions {
		row := out[i*n : (i+1)*n]
		if cfg.Rand.Float64() < random {
			for k := range row {
				row[k] = cfg.Rand.Float32()
			}
		}
		if c.allowed != nil {
			forbid(row, c.allowed[i*n:(i+1)*n])
		}
		actions[i].Choice = highest(row)
	}
	return nil
}

// moment is a step whose consequences are still to come.
type moment struct {
	seen   []float32
	choice int
	reward float64
	worth  float64 // of what follows
}

// memory remembers steps, the oldest ones are forgotten first.
type memory struct {
	size, room, choices int
	limited             bool
	count, next         int
	seen, after         []float32
	choice              []int
	reward, worth       []float64
	allowed             []bool
}

func (m *memory) add(s moment, after []float32, allowed []bool) {
	at := m.next
	if m.count < m.room {
		m.count++
		m.seen, m.after = append(m.seen, s.seen...), append(m.after, after...)
		m.choice, m.reward, m.worth = append(m.choice, s.choice), append(m.reward, s.reward), append(m.worth, s.worth)
		if m.limited {
			m.allowed = append(m.allowed, make([]bool, m.choices)...)
		}
	} else {
		copy(m.seen[at*m.size:], s.seen)
		copy(m.after[at*m.size:(at+1)*m.size], after)
		m.choice[at], m.reward[at], m.worth[at] = s.choice, s.reward, s.worth
	}
	if m.limited {
		for k := range m.choices {
			m.allowed[at*m.choices+k] = allowed == nil || allowed[k]
		}
	}
	m.next = (at + 1) % m.room
}

// learn changes the weights once with a random choice of remembered steps.
func (m *memory) learn(a *Agent, calm *nn.Network, trainer *nn.Trainer, cfg Config) error {
	seen, after := make([]float32, sample*m.size), make([]float32, sample*m.size)
	picks := make([]int, sample)
	for k := range picks {
		i := cfg.Rand.IntN(m.count)
		picks[k] = i
		copy(seen[k*m.size:(k+1)*m.size], m.seen[i*m.size:])
		copy(after[k*m.size:(k+1)*m.size], m.after[i*m.size:])
	}
	// One network chooses, the other one says what that is worth. A single one would
	// believe its own mistakes.
	best, err1 := a.view.ask(a.net, after)
	worth, err2 := a.view.ask(calm, after)
	a.view.apply(seen, seen)
	x, err3 := rows(seen, sample, a.see...)
	done, err4 := tensor.New(sample, m.choices)
	want, err5 := tensor.New(sample)
	if err := errors.Join(err1, err2, err3, err4, err5); err != nil {
		return err
	}
	for k, i := range picks {
		row := best[k*m.choices : (k+1)*m.choices]
		if m.limited {
			forbid(row, m.allowed[i*m.choices:(i+1)*m.choices])
		}
		want.Data()[k] = float32(m.reward[i] + m.worth[i]*float64(worth[k*m.choices+highest(row)]))
		done.Data()[k*m.choices+m.choice[i]] = float32(m.choices)
	}
	s, err := trainer.Step(func(t *grad.Tape) *grad.Var {
		return t.Huber(t.MeanLast(t.Mul(trainer.Forward(t, t.Const(x)), t.Const(done)), 1), t.Const(want), 1)
	})
	if err == nil && math.IsNaN(s.Loss) {
		return errors.New("agents: the training has become unstable; use a smaller LearningRate or smaller rewards")
	}
	return err
}

// sameShapes reports whether two networks have parameters of the same sizes.
func sameShapes(a, b *nn.Network) bool {
	pa, pb := a.Params(), b.Params()
	if len(pa) != len(pb) {
		return false
	}
	for i, p := range pa {
		if !slices.Equal(p.Value.Shape(), pb[i].Value.Shape()) {
			return false
		}
	}
	return true
}

func copyWeights(to, from *nn.Network) {
	params := from.Params()
	for i, p := range to.Params() {
		copy(p.Value.Data(), params[i].Value.Data())
	}
}
