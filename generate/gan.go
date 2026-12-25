package generate

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// GAN generates samples in a single step. It can be used by several goroutines at
// the same time.
type GAN struct {
	net   *nn.Network
	shape []int
	code  int
	scale scale
}

// TrainGAN learns to generate samples like those of a data set with two networks
// that compete: one draws samples from random codes, the other one tries to tell
// them from real ones.
//
// Neither loss tells how good the samples are, so look at them from time to time.
// If they all look the same, use a smaller learning rate, a larger batch size, or
// TrainDiffusion.
func TrainGAN(ctx context.Context, train data.Dataset, cfg Config) (*GAN, error) {
	cfg, shape, err := cfg.check(train)
	if err != nil {
		return nil, err
	}
	g := &GAN{shape: shape, code: cfg.Code}
	if g.scale, err = measure(train); err != nil {
		return nil, err
	}
	var critic *nn.Network
	if g.net, err = nn.New(nn.Config{Input: []int{cfg.Code}, Layers: unfold(shape, cfg.Width), Rand: cfg.Rand}); err == nil {
		critic, err = nn.New(nn.Config{Input: shape, Layers: judge(shape, cfg.Width), Rand: cfg.Rand})
	}
	if err != nil {
		return nil, err
	}
	fit := cfg.Fit
	fit.LearningRate = cmp.Or(fit.LearningRate, 0.0005)
	if fit.Optimizer == nil {
		// Both networks change all the time, so old gradients mislead.
		fit.Optimizer = nn.Adam(0.5, 0.99, 1e-8)
	}
	epochs, batch, onStep := cmp.Or(fit.Epochs, 50), min(cmp.Or(fit.BatchSize, 32), train.Len()), fit.OnStep
	judging := fit
	judging.Average = 0
	fit.Average = cmp.Or(fit.Average, 0.995)
	artist, err1 := nn.NewTrainer(g.net, fit)
	referee, err2 := nn.NewTrainer(critic, judging)
	codes, err3 := tensor.New(batch, cfg.Code)
	if err := errors.Join(err1, err2, err3); err != nil {
		return nil, err
	}
	set := scaled{train, g.scale}
	for range epochs {
		order := cfg.Rand.Perm(train.Len())
		for start := 0; start+batch <= len(order); start += batch {
			if err := ctx.Err(); err != nil {
				return nil, err
			}
			real, err := set.Batch(order[start : start+batch])
			if err != nil {
				return nil, err
			}
			normal(codes.Data(), cfg.Rand)
			fake, err := g.net.PredictBatch(codes)
			if err == nil {
				fake, err = fake.Reshape(real.X.Shape()...) // fails for samples of another size
			}
			if err != nil {
				return nil, err
			}
			if _, err := referee.Step(func(t *grad.Tape) *grad.Var {
				a, b := referee.Forward(t, t.Const(real.X)), referee.Forward(t, t.Const(fake))
				// Every real sample must look more real than a drawn one. That
				// keeps the judge from rejecting everything that is drawn.
				return t.Mean(softplus(t, t.Sub(b, a)))
			}); err != nil {
				return nil, err
			}
			// The critic has just judged the same samples, so this does not fail.
			scores, err := critic.PredictBatch(real.X)
			var stats nn.StepStats
			if err == nil {
				stats, err = artist.Step(func(t *grad.Tape) *grad.Var {
					drawn := t.Reshape(artist.Forward(t, t.Const(codes)), real.X.Shape()...)
					return t.Mean(softplus(t, t.Sub(t.Const(scores), critic.Forward(t, drawn))))
				})
			}
			if err != nil {
				return nil, err
			}
			if onStep != nil && !onStep(stats) {
				artist.SwapAverage()
				return g, nil
			}
		}
	}
	artist.SwapAverage()
	return g, nil
}

// softplus is log(1+exp(x)).
func softplus(t *grad.Tape, x *grad.Var) *grad.Var {
	zero := t.Scale(x, 0)
	return t.Scale(t.Slice(t.LogSoftmax(t.Concat(1, x, zero)), 1, 1, 2), -1)
}

func judge(shape []int, width int) []nn.Layer {
	if len(shape) != 3 {
		return []nn.Layer{nn.Flatten(), nn.Dense(2 * width), nn.LeakyReLU(0.2), nn.Dense(width), nn.LeakyReLU(0.2), nn.Dense(1)}
	}
	layers := []nn.Layer{nn.Conv(width, 3), nn.LeakyReLU(0.2)}
	for i := range halvings(shape, 2) {
		layers = append(layers, nn.Conv(width<<(i+1), 3, nn.Stride(2)), nn.LeakyReLU(0.2))
	}
	return append(layers, nn.Flatten(), nn.Dropout(0.2), nn.Dense(1))
}

// Shape returns the shape of one sample.
func (g *GAN) Shape() []int { return slices.Clone(g.shape) }

// Sample generates samples [Count, ...] from random codes. It uses Count and Rand of cfg: the
// same seed gives the same samples.
func (g *GAN) Sample(ctx context.Context, cfg SampleConfig) (*tensor.Tensor, error) {
	return drawRandom(ctx, g.net, g.scale, g.shape, g.code, cfg)
}

// Save writes the generator to one file, a model of package persist.
func (g *GAN) Save(path string) error {
	return save(path, g.net, notes{Kind: "gan", Shape: g.shape, Code: g.code, Scale: g.scale})
}

// LoadGAN reads a generator that Save has written.
func LoadGAN(path string) (*GAN, error) {
	net, n, err := load(path, "gan")
	if err != nil {
		return nil, err
	}
	if !slices.Equal(net.Input(), []int{n.Code}) || !slices.Equal(net.Output(), n.Shape) {
		return nil, fmt.Errorf("generate: %s does not contain a valid generator", path)
	}
	return &GAN{net: net, shape: n.Shape, code: n.Code, scale: n.Scale}, nil
}
