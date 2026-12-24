// Package agents learns by reward: nobody shows the right answer, but every action has
// consequences that are good or bad. That suits games, control, and decisions whose
// result comes later.
//
// Describe the task as a World, then let an agent try:
//
//	agent, err := agents.TrainPPO(ctx, func() (agents.World, error) { return NewElevator(), nil }, agents.Config{})
//	action, err := agent.Act(seen)
//
// TrainPPO is the way to start with; it can choose among actions or set values such as
// a speed. TrainDQN learns from old experience again and again, which pays off when
// every step in the world is slow or expensive.
package agents

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"slices"
	"sync"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

// Actions tells what an agent can do. Exactly one of the fields must be positive.
type Actions struct {
	// Choices is the number of actions of which the agent takes one.
	Choices int `json:"choices,omitempty"`
	// Values is the number of values that the agent sets, each from -1 to 1.
	Values int `json:"values,omitempty"`
}

// Action is what an agent does in one step.
type Action struct {
	// Choice is the chosen action, from 0.
	Choice int
	// Values are the values that the agent sets, from -1 to 1. They are only valid until
	// the next step.
	Values []float32
}

// World is what an agent acts in. A world is used by one goroutine at a time.
type World interface {
	// Spec returns the shape of what the agent sees, for example [4] for four values or
	// [1, 20, 20] for an image, and what it can do. It must always be the same.
	Spec() (see []int, actions Actions)
	// Reset starts a new episode and returns what the agent sees first.
	Reset() (seen []float32, err error)
	// Step carries out an action. It returns what the agent sees next, how good that was,
	// and whether the episode is over.
	Step(a Action) (seen []float32, reward float64, done bool, err error)
}

// Limited is a World in which some choices are sometimes not allowed, for example in a
// board game.
type Limited interface {
	World
	// Allowed returns for every choice whether it is possible now. At least one must be.
	Allowed() []bool
}

// Config sets how an agent learns. The zero value of every field selects its default.
type Config struct {
	// Steps is the number of steps in all worlds together. Default 200,000 for TrainPPO
	// and 50,000 for TrainDQN.
	Steps int
	// Worlds is the number of worlds that run at the same time. Default 8 for TrainPPO
	// and 4 for TrainDQN.
	Worlds int
	// MaxSteps ends episodes after so many steps, if they do not end on their own. The
	// agent does not take that for a failure. Zero means no limit.
	MaxSteps int
	// Discount is what a reward is worth one step later. 0.99 looks about 100 steps ahead,
	// 0.9 about 10. Default 0.99.
	Discount float64
	// Explore is how much the agent values trying different things. Default 0.01 for
	// TrainPPO. For TrainDQN, it is the share of random actions at the end, 0.05 by default.
	Explore float64
	// Width is the size of the network. Default 64.
	Width int
	// Body returns the layers of the network without the last one, for example to see
	// images better. It may be called several times. Nil uses two dense layers, with
	// convolutions before them for images.
	Body func() []nn.Layer
	// LearningRate is the rate at the start; it decreases to a tenth. Default 0.002
	// for TrainPPO and 0.001 for TrainDQN.
	LearningRate float64
	// Memory is the number of steps that TrainDQN remembers. Default 50,000.
	Memory int
	// Rand decides about everything random except in the worlds. Nil uses a random seed.
	Rand *rand.Rand
	// Progress receives a line for every twentieth of the training, for example os.Stderr.
	Progress io.Writer
	// OnUpdate is called after every change of the network. Returning false ends the
	// training.
	OnUpdate func(Stats) bool
}

// Stats describes the training so far.
type Stats struct {
	// Steps is the number of steps in all worlds together.
	Steps int
	// Episodes is the number of episodes that are over.
	Episodes int
	// Reward is the mean sum of rewards of the last up to 100 episodes, NaN before the
	// first one.
	Reward float64
	// Length is their mean number of steps.
	Length float64
}

// Agent decides what to do. It can be used by several goroutines at the same time.
type Agent struct {
	net     *nn.Network
	see     []int
	actions Actions
	view    view
}

// view brings what an agent sees to mean 0 and deviation 1.
type view struct {
	Count   float64   `json:"count"`
	Mean    []float64 `json:"mean"`
	Squares []float64 `json:"squares"` // sums of the squares of the distances from the mean
}

func newView(n int) view { return view{Mean: make([]float64, n), Squares: make([]float64, n)} }

// learn adds what was seen.
func (v *view) learn(seen []float32) {
	for at := 0; at < len(seen); at += len(v.Mean) {
		v.Count++
		for i := range v.Mean {
			x := float64(seen[at+i])
			d := x - v.Mean[i]
			v.Mean[i] += d / v.Count
			v.Squares[i] += d * (x - v.Mean[i])
		}
	}
}

func (v *view) apply(dst, seen []float32) {
	for i, x := range seen {
		k := i % len(v.Mean)
		deviation := math.Sqrt(v.Squares[k]/max(v.Count, 1)) + 1e-4
		dst[i] = float32(min(max((float64(x)-v.Mean[k])/deviation, -10), 10))
	}
}

// ask returns what a network answers to what several worlds show, one row for each.
func (v *view) ask(net *nn.Network, seen []float32) ([]float32, error) {
	in := make([]float32, len(seen))
	v.apply(in, seen)
	x, err := rows(in, len(seen)/len(v.Mean), net.Input()...)
	if err != nil {
		return nil, err
	}
	y, err := net.PredictBatch(x)
	if err != nil {
		return nil, err
	}
	return y.Data(), nil
}

// rows returns n samples of the given shape.
func rows(data []float32, n int, shape ...int) (*tensor.Tensor, error) {
	return tensor.FromSlice(data, append([]int{n}, shape...)...)
}

func (c Config) check(steps, worlds int, explore, rate float64) (Config, error) {
	if min(c.Steps, c.Worlds, c.MaxSteps, c.Width, c.Memory) < 0 || !(c.Discount >= 0 && c.Discount <= 1) || !(c.Explore >= 0 && c.Explore <= 1) || !(c.LearningRate >= 0) {
		return c, errors.New("agents: the settings must not be negative, and Discount and Explore at most 1")
	}
	c.Steps, c.Worlds, c.Explore = cmp.Or(c.Steps, steps), cmp.Or(c.Worlds, worlds), cmp.Or(c.Explore, explore)
	c.Discount, c.Width = cmp.Or(c.Discount, 0.99), cmp.Or(c.Width, 64)
	c.LearningRate, c.Memory = cmp.Or(c.LearningRate, rate), cmp.Or(c.Memory, 50_000)
	if c.Rand == nil {
		c.Rand = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	return c, nil
}

// network returns a network with the given number of outputs.
func (c Config) network(see []int, outputs int) (*nn.Network, error) {
	var layers []nn.Layer
	switch {
	case c.Body != nil:
		layers = c.Body()
	case len(see) == 3:
		layers = []nn.Layer{nn.Conv(16, 3, nn.Stride(2)), nn.ReLU(), nn.Conv(32, 3, nn.Stride(2)), nn.ReLU(), nn.Flatten(), nn.Dense(c.Width), nn.ReLU()}
	default:
		layers = []nn.Layer{nn.Flatten(), nn.Dense(c.Width), nn.Tanh(), nn.Dense(c.Width), nn.Tanh()}
	}
	net, err := nn.New(nn.Config{Input: see, Layers: append(slices.Clone(layers), nn.Dense(outputs)), Rand: c.Rand})
	if err != nil {
		return nil, err
	}
	if !slices.Equal(net.Output(), []int{outputs}) {
		return nil, fmt.Errorf("agents: Body must end with one row of values, not %v", net.Output())
	}
	return net, nil
}

// checkSpec returns the number of values that an agent sees.
func checkSpec(see []int, a Actions) (int, error) {
	n, err := tensor.Size(see)
	if err != nil || len(see) == 0 {
		return 0, fmt.Errorf("agents: invalid shape %v", see)
	}
	if min(a.Choices, a.Values) < 0 || (a.Choices > 0) == (a.Values > 0) || a.Choices == 1 {
		return 0, fmt.Errorf("agents: needs at least two choices or one value, got %+v", a)
	}
	return n, nil
}

// crowd is a number of worlds that run at the same time.
type crowd struct {
	worlds  []World
	see     []int
	size    int // values that one world shows
	actions Actions
	seen    []float32 // what all worlds show now
	allowed []bool    // for all worlds, nil if everything is
	limit   int

	rewards []float64 // of the last step
	ends    []end
	last    []float32 // what worlds showed whose episode ended by the limit
	errs    []error

	sums    []float64 // of the current episodes
	lengths []int
	recent  [][2]float64 // sum of rewards and length of the last episodes
	stats   Stats
	printed int
}

type end int

const (
	goesOn end = iota
	over
	cut // by MaxSteps
)

func newCrowd(start func() (World, error), cfg Config) (*crowd, error) {
	if start == nil {
		return nil, errors.New("agents: no worlds")
	}
	c := &crowd{limit: cfg.MaxSteps, rewards: make([]float64, cfg.Worlds), ends: make([]end, cfg.Worlds), errs: make([]error, cfg.Worlds), sums: make([]float64, cfg.Worlds), lengths: make([]int, cfg.Worlds)}
	c.stats.Reward, c.stats.Length = math.NaN(), math.NaN()
	for i := range cfg.Worlds {
		w, err := start()
		if err != nil {
			return nil, err
		}
		if w == nil {
			return nil, errors.New("agents: a world is nil")
		}
		see, actions := w.Spec()
		if i == 0 {
			if c.size, err = checkSpec(see, actions); err != nil {
				return nil, err
			}
			c.see, c.actions = slices.Clone(see), actions
			c.seen, c.last = make([]float32, cfg.Worlds*c.size), make([]float32, cfg.Worlds*c.size)
			if _, ok := w.(Limited); ok && actions.Choices > 0 {
				c.allowed = make([]bool, cfg.Worlds*actions.Choices)
			}
		} else if !slices.Equal(see, c.see) || actions != c.actions {
			return nil, errors.New("agents: the worlds differ in what one sees or can do")
		}
		c.worlds = append(c.worlds, w)
		if err := c.reset(i); err != nil {
			return nil, err
		}
	}
	return c, nil
}

// put stores what a world shows.
func (c *crowd) put(dst []float32, i int, seen []float32) error {
	if len(seen) != c.size {
		return fmt.Errorf("agents: the world shows %d values instead of %d", len(seen), c.size)
	}
	for _, v := range seen {
		if v-v != 0 {
			return errors.New("agents: the world shows a value that is not finite")
		}
	}
	copy(dst[i*c.size:], seen)
	return nil
}

func (c *crowd) reset(i int) error {
	c.sums[i], c.lengths[i] = 0, 0
	seen, err := c.worlds[i].Reset()
	if err != nil {
		return err
	}
	if err := c.put(c.seen, i, seen); err != nil {
		return err
	}
	return c.limits(i)
}

func (c *crowd) limits(i int) error {
	w, ok := c.worlds[i].(Limited)
	if !ok || c.allowed == nil {
		return nil
	}
	allowed := w.Allowed()
	if len(allowed) != c.actions.Choices || !slices.Contains(allowed, true) {
		return fmt.Errorf("agents: %v does not allow any of %d choices", allowed, c.actions.Choices)
	}
	copy(c.allowed[i*c.actions.Choices:], allowed)
	return nil
}

// step lets every world take a step at the same time and starts new episodes.
func (c *crowd) step(ctx context.Context, actions []Action) error {
	if err := ctx.Err(); err != nil {
		return err
	}
	type result struct {
		sum    float64
		length int
	}
	finished := make([]result, len(c.worlds))
	one := func(i int) error {
		seen, reward, done, err := c.worlds[i].Step(actions[i])
		if err != nil {
			return err
		}
		if reward-reward != 0 {
			return fmt.Errorf("agents: the reward %v is not finite", reward)
		}
		c.rewards[i], c.ends[i] = reward, goesOn
		c.sums[i] += reward
		c.lengths[i]++
		if !done && (c.limit == 0 || c.lengths[i] < c.limit) {
			if err := c.put(c.seen, i, seen); err != nil {
				return err
			}
			return c.limits(i)
		}
		if c.ends[i] = over; !done {
			c.ends[i] = cut
			if err := c.put(c.last, i, seen); err != nil {
				return err
			}
		}
		finished[i] = result{c.sums[i], c.lengths[i]}
		return c.reset(i)
	}
	var wg sync.WaitGroup
	for i := range c.worlds[1:] {
		wg.Add(1)
		go func() { defer wg.Done(); c.errs[i+1] = one(i + 1) }()
	}
	c.errs[0] = one(0)
	wg.Wait()
	if err := errors.Join(c.errs...); err != nil {
		return err
	}
	c.stats.Steps += len(c.worlds)
	for _, f := range finished {
		if f.length > 0 {
			c.stats.Episodes++
			if c.recent = append(c.recent, [2]float64{f.sum, float64(f.length)}); len(c.recent) > 100 {
				c.recent = c.recent[1:]
			}
		}
	}
	if len(c.recent) > 0 {
		c.stats.Reward, c.stats.Length = 0, 0
		for _, r := range c.recent {
			c.stats.Reward += r[0] / float64(len(c.recent))
			c.stats.Length += r[1] / float64(len(c.recent))
		}
	}
	return nil
}

// report tells how the training goes and whether it goes on.
func (c *crowd) report(cfg Config) bool {
	if part := c.stats.Steps * 20 / cfg.Steps; cfg.Progress != nil && part > c.printed {
		c.printed = part
		_, _ = fmt.Fprintf(cfg.Progress, "%d of %d steps  %d episodes  reward %.4g  length %.4g\n", c.stats.Steps, cfg.Steps, c.stats.Episodes, c.stats.Reward, c.stats.Length)
	}
	return cfg.OnUpdate == nil || cfg.OnUpdate(c.stats)
}

// forbid makes the scores of choices that are not allowed very small.
func forbid(scores []float32, allowed []bool) {
	for i, ok := range allowed {
		if !ok {
			scores[i] = -1e9
		}
	}
}

func highest(x []float32) (best int) {
	for i, v := range x {
		if v > x[best] {
			best = i
		}
	}
	return best
}

func clip(x []float32) []float32 {
	for i, v := range x {
		x[i] = min(max(v, -1), 1)
	}
	return x
}

// Spec returns the shape of what the agent sees and what it can do.
func (a *Agent) Spec() (see []int, actions Actions) { return slices.Clone(a.see), a.actions }

// Act returns what the agent thinks is best. The optional argument tells for every choice
// whether it is allowed.
func (a *Agent) Act(seen []float32, allowed ...bool) (Action, error) {
	if len(seen) != len(a.view.Mean) {
		return Action{}, fmt.Errorf("agents: %d values instead of %d", len(seen), len(a.view.Mean))
	}
	if len(allowed) > 0 && (len(allowed) != a.actions.Choices || !slices.Contains(allowed, true)) {
		return Action{}, fmt.Errorf("agents: %v does not allow any of %d choices", allowed, a.actions.Choices)
	}
	out, err := a.view.ask(a.net, seen)
	if err != nil {
		return Action{}, err
	}
	if a.actions.Values > 0 {
		return Action{Values: clip(out[:a.actions.Values])}, nil
	}
	forbid(out, allowed)
	return Action{Choice: highest(out)}, nil
}

// Result tells how well an agent plays.
type Result struct {
	// Rewards holds the sum of rewards of every episode, Mean is their mean.
	Rewards []float64
	Mean    float64
	// Steps is the mean length of the episodes.
	Steps float64
}

// Play lets the agent act for some episodes and returns the rewards. An episode ends after
// at most maxSteps steps; zero means no limit.
func (a *Agent) Play(ctx context.Context, w World, episodes, maxSteps int) (Result, error) {
	return Play(ctx, w, func(seen []float32, allowed []bool) (Action, error) { return a.Act(seen, allowed...) }, episodes, maxSteps)
}

// Play lets any rule act in a world, to compare it with an agent. allowed is nil unless
// the world is Limited.
func Play(ctx context.Context, w World, rule func(seen []float32, allowed []bool) (Action, error), episodes, maxSteps int) (Result, error) {
	var r Result
	if w == nil || rule == nil || episodes < 1 || maxSteps < 0 {
		return r, errors.New("agents: Play needs a world, a rule and a positive number of episodes")
	}
	for range episodes {
		seen, err := w.Reset()
		if err != nil {
			return r, err
		}
		sum, done := 0.0, false
		for step := 0; !done && (maxSteps == 0 || step < maxSteps); step++ {
			if err := ctx.Err(); err != nil {
				return r, err
			}
			var allowed []bool
			if l, ok := w.(Limited); ok {
				allowed = l.Allowed()
			}
			action, err := rule(seen, allowed)
			if err != nil {
				return r, err
			}
			var reward float64
			if seen, reward, done, err = w.Step(action); err != nil {
				return r, err
			}
			sum += reward
			r.Steps += 1 / float64(episodes)
		}
		r.Rewards = append(r.Rewards, sum)
		r.Mean += sum / float64(episodes)
	}
	return r, nil
}

type notes struct {
	Kind    string  `json:"kind"`
	See     []int   `json:"see"`
	Actions Actions `json:"actions"`
	View    view    `json:"view"`
}

// Save writes the agent to one file, a model of package persist.
func (a *Agent) Save(path string) error {
	b, err := json.Marshal(notes{"agent", a.see, a.actions, a.view})
	if err != nil {
		return fmt.Errorf("agents: %w", err)
	}
	return persist.SaveModel(path, &persist.Model{Network: a.net, Notes: string(b)})
}

// Load reads an agent that Save has written.
func Load(path string) (*Agent, error) {
	m, err := persist.LoadModel(path)
	if err != nil {
		return nil, err
	}
	var n notes
	if err := json.Unmarshal([]byte(m.Notes), &n); err != nil || n.Kind != "agent" {
		return nil, fmt.Errorf("agents: %s does not contain an agent", path)
	}
	size, err := checkSpec(n.See, n.Actions)
	outputs := n.Actions.Choices + 2*n.Actions.Values
	if err != nil || len(n.View.Mean) != size || len(n.View.Squares) != size || !slices.Equal(m.Network.Input(), n.See) || !slices.Equal(m.Network.Output(), []int{outputs}) {
		return nil, fmt.Errorf("agents: %s does not contain a valid agent", path)
	}
	return &Agent{m.Network, n.See, n.Actions, n.View}, nil
}
