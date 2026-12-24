package nn

import (
	"context"
	"errors"

	"github.com/breskos/gopher-deep/grad"
)

// Trainer trains a network step by step with a loss of any kind. Use it when Fit
// does not suit, for example for several networks that learn from each other or
// for data that depends on what the network does. Fit is simpler for everything
// else. A Trainer must not be used by several goroutines at the same time.
//
//	tr, err := nn.NewTrainer(net, nn.FitConfig{LearningRate: 0.001})
//	stats, err := tr.Step(func(t *grad.Tape) *grad.Var {
//		return t.MSE(tr.Forward(t, t.Const(x)), t.Const(want))
//	})
type Trainer struct {
	tr   *trainer
	rate float64
}

// NewTrainer returns a Trainer. From cfg, it uses Optimizer, LearningRate,
// RateFor, WarmupSteps, WeightDecay, ClipNorm, KeepZeros, Average, Rand, Workers,
// Shards, Device and Team. The other fields concern whole epochs and are ignored.
func NewTrainer(n *Network, cfg FitConfig) (*Trainer, error) {
	if n == nil {
		return nil, errNoNetwork
	}
	if n.fixed {
		return nil, ErrInt8
	}
	if err := cfg.check(); err != nil {
		return nil, err
	}
	cfg.defaults()
	if cfg.Team != nil {
		if err := meet(context.Background(), n, cfg, 0, 0); err != nil {
			return nil, err
		}
	}
	tr := &trainer{n: n, cfg: cfg, tape: grad.NewTape(grad.Training(cfg.Rand), grad.Workers(cfg.Workers), grad.On(cfg.Device))}
	if cfg.Average > 0 {
		tr.average = tr.snapshot(nil)
	}
	if cfg.KeepZeros {
		tr.findZeros()
	}
	return &Trainer{tr: tr, rate: cfg.LearningRate}, nil
}

// Step calls loss, which returns a single value computed on the tape, and
// changes the weights of the network by one step to make it smaller. Other
// networks that take part stay as they are. If the loss or a gradient is not
// finite, nothing changes and StepStats.Skipped is true.
//
// With a Team, every computer calls Step with samples of its own, and the step follows the
// mean of their gradients.
func (t *Trainer) Step(loss func(t *grad.Tape) *grad.Var) (StepStats, error) {
	s := StepStats{Step: t.tr.calls}
	if loss == nil {
		return s, errors.New("nn: Step needs a loss")
	}
	t.tr.calls++
	for _, p := range t.tr.n.params {
		p.ZeroGrad()
	}
	t.tr.tape.Reset()
	l := loss(t.tr.tape)
	team := t.tr.cfg.Team
	if team != nil {
		l = t.tr.tape.Scale(l, 1/float64(team.Size()))
	}
	if err := t.tr.tape.Backward(l); err != nil {
		return s, err
	}
	s.Loss = l.Item()
	if team != nil {
		ctx := context.Background()
		if err := errors.Join(t.tr.reduce(ctx, &s), t.tr.meanBuffers(ctx)); err != nil {
			return s, err
		}
	}
	t.tr.apply(t.rate, &s)
	if !s.Skipped && t.tr.average != nil {
		t.tr.updateAverage()
	}
	return s, nil
}

// Forward runs the network on a tape, divided among goroutines like in Fit.
func (t *Trainer) Forward(tape *grad.Tape, x *grad.Var) *grad.Var {
	parts := t.tr.cfg.Shards
	if parts == 0 {
		parts = t.tr.n.parts(max(x.Dim(0), 1), true)
	}
	return t.tr.n.forward(tape, x, parts)
}

// SetLearningRate changes the learning rate for the next steps.
func (t *Trainer) SetLearningRate(rate float64) error {
	if !(rate >= 0) || !finite(rate) {
		return errors.New("nn: the learning rate must not be negative")
	}
	t.rate = rate
	return nil
}

// SwapAverage exchanges the weights of the network and their running average,
// see FitConfig.Average. Call it before using the network and once more before
// training on. Without Average, it does nothing.
func (t *Trainer) SwapAverage() { t.tr.swapAverage() }
