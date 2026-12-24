package agents

import (
	"context"
	"errors"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

const (
	stretch  = 128  // steps in every world between two updates
	passes   = 6    // over the steps of a stretch
	portion  = 256  // steps per change of the weights
	smoothed = 0.95 // how far the consequences of an action are followed step by step
	leash    = 0.2  // how much the agent may change its mind in one update
)

// TrainPPO learns which actions lead to high rewards (proximal policy optimization). It
// starts cfg.Worlds worlds with start, acts in all of them at the same time and makes
// actions more likely that turned out better than expected.
//
// The way to a good agent often leads through long times without any progress. If nothing
// happens at all, check that the agent sees what it needs, and give small rewards for steps
// in the right direction.
func TrainPPO(ctx context.Context, start func() (World, error), cfg Config) (*Agent, error) {
	cfg, err := cfg.check(200_000, 8, 0.01, 0.002)
	if err != nil {
		return nil, err
	}
	c, err := newCrowd(start, cfg)
	if err != nil {
		return nil, err
	}
	p := &ppo{cfg: cfg, c: c, agent: &Agent{see: c.see, actions: c.actions, view: newView(c.size)}}
	if p.agent.net, err = cfg.network(c.see, c.actions.Choices+2*c.actions.Values); err != nil {
		return nil, err
	}
	// Nearly equal chances for all actions at the start.
	for _, param := range p.agent.net.Params()[len(p.agent.net.Params())-2:] {
		for i := range param.Value.Data() {
			param.Value.Data()[i] *= 0.01
		}
	}
	if p.judge, err = cfg.network(c.see, 1); err != nil {
		return nil, err
	}
	fit := nn.FitConfig{LearningRate: cfg.LearningRate, ClipNorm: 0.5, Rand: cfg.Rand}
	var other error
	p.acting, err = nn.NewTrainer(p.agent.net, fit)
	p.judging, other = nn.NewTrainer(p.judge, fit)
	if err := errors.Join(err, other); err != nil {
		return nil, err
	}
	// First impressions, so that the first inputs have a sensible size.
	p.agent.view.learn(c.seen)
	p.returns = make([]float64, cfg.Worlds)
	p.spread = newView(1)
	for c.stats.Steps < cfg.Steps {
		if err := p.collect(ctx); err != nil {
			return nil, err
		}
		if err := p.learn(); err != nil {
			return nil, err
		}
		if !c.report(cfg) {
			break
		}
	}
	return p.agent, nil
}

type ppo struct {
	cfg             Config
	c               *crowd
	agent           *Agent
	judge           *nn.Network // guesses the rewards that are still to come
	acting, judging *nn.Trainer

	seen           []float32 // [steps, worlds, size]
	choices        []int
	values         []float32 // actions with values
	chances        []float32 // logarithms of the chances of the actions
	allowed        []bool
	rewards        []float64
	ends           []end
	later          []float64 // guess for the rewards after episodes that were cut
	better, target []float32 // than expected, and the rewards to come

	returns []float64 // discounted rewards so far, to scale rewards
	spread  view
}

// collect lets the agent act in all worlds.
func (p *ppo) collect(ctx context.Context) error {
	c, n := p.c, p.cfg.Worlds
	p.seen, p.choices, p.values, p.chances = p.seen[:0], p.choices[:0], p.values[:0], p.chances[:0]
	p.allowed, p.rewards, p.ends, p.later = p.allowed[:0], p.rewards[:0], p.ends[:0], p.later[:0]
	actions := make([]Action, n)
	for range stretch {
		p.seen = append(p.seen, c.seen...)
		p.allowed = append(p.allowed, c.allowed...)
		out, err := p.agent.view.ask(p.agent.net, c.seen)
		if err != nil {
			return err
		}
		for i := range actions {
			wide := len(out) / n
			actions[i] = p.try(out[i*wide:(i+1)*wide], i)
		}
		if err := c.step(ctx, actions); err != nil {
			return err
		}
		later := make([]float64, n)
		for i, e := range c.ends {
			// Rewards of any size become about 1.
			p.returns[i] = p.returns[i]*p.cfg.Discount + c.rewards[i]
			p.spread.learn([]float32{float32(p.returns[i])})
			if e != goesOn {
				p.returns[i] = 0
			}
			if e == cut {
				guess, err := p.agent.view.ask(p.judge, c.last[i*c.size:(i+1)*c.size])
				if err != nil {
					return err
				}
				later[i] = float64(guess[0])
			}
		}
		p.rewards, p.ends, p.later = append(p.rewards, c.rewards...), append(p.ends, c.ends...), append(p.later, later...)
	}
	return nil
}

// try draws an action with the chances that the network gives.
func (p *ppo) try(out []float32, world int) Action {
	rng := p.cfg.Rand
	if k := p.c.actions.Values; k > 0 {
		values, chance := make([]float32, k), 0.0
		for i := range values {
			wide := min(max(float64(out[k+i]), narrowest), widest)
			z := rng.NormFloat64()
			values[i] = out[i] + float32(z*math.Exp(wide))
			chance -= z*z/2 + wide
		}
		p.values, p.chances = append(p.values, values...), append(p.chances, float32(chance))
		return Action{Values: clip(values)}
	}
	if p.c.allowed != nil {
		forbid(out, p.c.allowed[world*len(out):(world+1)*len(out)])
	}
	top := float64(out[highest(out)])
	var sum float64
	for _, v := range out {
		sum += math.Exp(float64(v) - top)
	}
	choice, left := highest(out), rng.Float64()*sum
	for i, v := range out {
		if left -= math.Exp(float64(v) - top); left < 0 {
			choice = i
			break
		}
	}
	p.choices, p.chances = append(p.choices, choice), append(p.chances, float32(float64(out[choice])-top-math.Log(sum)))
	return Action{Choice: choice}
}

// Limits for the logarithm of the deviation of actions with values.
const narrowest, widest = -3, 0.5

// learn changes both networks.
func (p *ppo) learn() error {
	c, n, size := p.c, p.cfg.Worlds, p.c.size
	total := len(p.rewards)
	// What the judge expects at every step and after the last one.
	all := append(p.seen, c.seen...)
	guess, err := p.agent.view.ask(p.judge, all)
	if err != nil {
		return err
	}
	x := make([]float32, len(all))
	p.agent.view.apply(x, all)
	scale := 1 / (math.Sqrt(p.spread.Squares[0]/p.spread.Count) + 1e-4)
	p.better, p.target = make([]float32, total), make([]float32, total)
	for w := range n {
		var ahead float64
		for i := total - n + w; i >= 0; i -= n {
			next := float64(guess[i+n])
			switch p.ends[i] {
			case over:
				next, ahead = 0, 0
			case cut:
				next, ahead = p.later[i], 0
			}
			surprise := p.rewards[i]*scale + p.cfg.Discount*next - float64(guess[i])
			ahead = surprise + p.cfg.Discount*smoothed*ahead
			p.better[i], p.target[i] = float32(ahead), float32(ahead+float64(guess[i]))
		}
	}
	rate := p.cfg.LearningRate * (0.1 + 0.9*max(0, 1-float64(c.stats.Steps)/float64(p.cfg.Steps)))
	if err := errors.Join(p.acting.SetLearningRate(rate), p.judging.SetLearningRate(rate)); err != nil {
		return err
	}
	for range passes {
		order := p.cfg.Rand.Perm(total)
		for at := 0; at < total; at += portion {
			some := order[at:min(at+portion, total)]
			seen := make([]float32, 0, len(some)*size)
			for _, i := range some {
				seen = append(seen, x[i*size:(i+1)*size]...)
			}
			in, err := rows(seen, len(some), c.see...)
			want, other := rows(column(p.target, some), len(some), 1)
			if err := errors.Join(err, other); err != nil {
				return err
			}
			_, err = p.judging.Step(func(t *grad.Tape) *grad.Var {
				return t.Huber(p.judging.Forward(t, t.Const(in)), t.Const(want), 1)
			})
			if err := errors.Join(err, p.improve(in, some)); err != nil {
				return err
			}
		}
	}
	p.agent.view.learn(p.seen)
	return nil
}

// column returns the values at some places.
func column(from []float32, some []int) []float32 {
	out := make([]float32, len(some))
	for k, i := range some {
		out[k] = from[i]
	}
	return out
}

// improve makes good actions more likely.
func (p *ppo) improve(in *tensor.Tensor, some []int) error {
	m, choices, values := len(some), p.c.actions.Choices, p.c.actions.Values
	better := column(p.better, some)
	var mean, squares float64
	for _, v := range better {
		mean += float64(v) / float64(m)
	}
	for _, v := range better {
		squares += (float64(v) - mean) * (float64(v) - mean) / float64(m)
	}
	for i := range better {
		better[i] = float32((float64(better[i]) - mean) / (math.Sqrt(squares) + 1e-8))
	}
	wide := max(choices, values)
	good, err1 := rows(better, m)
	before, err2 := rows(column(p.chances, some), m)
	done, err3 := tensor.New(m, wide) // the actions
	if err := errors.Join(err1, err2, err3); err != nil {
		return err
	}
	var limits *tensor.Tensor
	if len(p.allowed) > 0 {
		limits = done.Clone()
	}
	for k, i := range some {
		if values > 0 {
			copy(done.Data()[k*wide:(k+1)*wide], p.values[i*wide:])
			continue
		}
		done.Data()[k*wide+p.choices[i]] = 1
		if limits != nil {
			forbid(limits.Data()[k*wide:(k+1)*wide], p.allowed[i*wide:(i+1)*wide])
		}
	}
	_, err := p.acting.Step(func(t *grad.Tape) *grad.Var {
		out := p.acting.Forward(t, t.Const(in))
		var chance, spread *grad.Var
		if values > 0 {
			spreads := t.Clamp(t.Slice(out, 1, values, 2*values), narrowest, widest)
			z := t.Mul(t.Sub(t.Const(done), t.Slice(out, 1, 0, values)), t.Exp(t.Scale(spreads, -1)))
			chance = t.Scale(t.MeanLast(t.Add(t.Scale(t.Mul(z, z), 0.5), spreads), 1), -float64(values))
			spread = t.Scale(t.Mean(spreads), float64(values))
		} else {
			if limits != nil {
				out = t.Add(out, t.Const(limits))
			}
			logs := t.LogSoftmax(out)
			chance = t.Scale(t.MeanLast(t.Mul(logs, t.Const(done)), 1), float64(choices))
			// Choices without any chance do not count.
			spread = t.Scale(t.Mean(t.Mul(t.Exp(logs), t.Clamp(logs, -20, 0))), -float64(choices))
		}
		ratio := t.Exp(t.Clamp(t.Sub(chance, t.Const(before)), -20, 20))
		free := t.Mul(ratio, t.Const(good))
		held := t.Mul(t.Clamp(ratio, 1-leash, 1+leash), t.Const(good))
		// The smaller one of both, so that nothing is gained by large changes.
		gain := t.Sub(free, t.ReLU(t.Sub(free, held)))
		return t.Scale(t.Add(t.Mean(gain), t.Scale(spread, p.cfg.Explore)), -1)
	})
	return err
}

// clone returns a network with the same layers and weights.
func clone(n *nn.Network) (*nn.Network, error) {
	arch, err := n.Architecture()
	if err != nil {
		return nil, err
	}
	weights := map[string][]float32{}
	for _, p := range n.Params() {
		weights[p.Name] = p.Value.Data()
	}
	return nn.Restore(arch, func(name string, _ []int) ([]float32, error) { return slices.Clone(weights[name]), nil })
}
