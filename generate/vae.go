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

// VAE is a variational autoencoder: it squeezes samples into a code of a few
// values and draws them again. The codes have no gaps, so any code gives a sample.
// It can be used by several goroutines at the same time.
type VAE struct {
	net     *nn.Network // both halves, as it was trained
	encoder *nn.Network // ends with means and logarithms of variances
	decoder *nn.Network
	shape   []int
	code    int
	scale   scale
}

// TrainVAE learns to generate samples like those of train. val may be nil.
func TrainVAE(ctx context.Context, train, val data.Dataset, cfg Config) (*VAE, *nn.History, error) {
	cfg, shape, err := cfg.check(train)
	if err != nil {
		return nil, nil, err
	}
	v := &VAE{shape: shape, code: cfg.Code}
	if v.scale, err = measure(train); err != nil {
		return nil, nil, err
	}
	layers := append(squeeze(shape, cfg.Width), nn.Dense(2*cfg.Code), nn.Variational(), nn.Inputs(
		nn.Input{Shape: []int{cfg.Code}, Layers: append(unfold(shape, cfg.Width), nn.Flatten())},
		nn.Input{Shape: []int{2 * cfg.Code}},
	))
	if v.net, err = nn.New(nn.Config{Input: shape, Layers: layers, Rand: cfg.Rand}); err != nil {
		return nil, nil, err
	}
	fit := cfg.Fit
	fit.LearningRate, fit.ClipNorm = cmp.Or(fit.LearningRate, 0.002), cmp.Or(fit.ClipNorm, 1)
	fit.Loss = variationalLoss(volume(shape), cfg.Code, cfg.Beta)
	var check data.Dataset
	if val != nil {
		check = scaled{val, v.scale}
	}
	history, err := nn.Fit(ctx, v.net, scaled{train, v.scale}, check, fit)
	if err != nil {
		return nil, nil, err
	}
	return v, history, v.split(len(layers))
}

// split takes the two halves out of the network.
func (v *VAE) split(layers int) (err error) {
	if v.encoder, err = v.net.Slice(0, layers-2); err != nil {
		return err
	}
	last, err := v.net.Slice(layers-1, layers)
	if err != nil {
		return err
	}
	v.decoder, err = last.Tower(0)
	return err
}

// variationalLoss adds the error of the samples to the distance of the codes from
// a normal distribution.
func variationalLoss(size, code int, beta float64) nn.Loss {
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		if t.Err() != nil {
			return out
		}
		n := max(out.Dim(0), 1)
		mean, spread := t.Slice(out, 1, size, size+code), t.Slice(out, 1, size+code, size+2*code)
		off := t.MSE(t.Slice(out, 1, 0, size), t.Reshape(t.Const(b.Y), n, size))
		// Half of mean² + variance - 1 - log(variance), summed over the code.
		far := t.Sub(t.Add(t.Mul(mean, mean), t.Exp(spread)), t.AddScalar(spread, 1))
		// Errors of a third of the deviation of the data are fine.
		const variance = 0.1
		return t.Add(off, t.Scale(t.Sum(far), beta*variance/float64(n*size)))
	}
}

// squeeze returns layers from a sample to a row.
func squeeze(shape []int, width int) []nn.Layer {
	if len(shape) != 3 {
		return []nn.Layer{nn.Flatten(), nn.Dense(2 * width), nn.SiLU(), nn.Dense(width), nn.SiLU()}
	}
	layers := []nn.Layer{nn.Conv(width, 3), nn.SiLU()}
	for i := range halvings(shape, 2) {
		layers = append(layers, nn.Conv(width<<min(i+1, 2), 3, nn.Stride(2)), nn.GroupNorm(groups(width<<min(i+1, 2))), nn.SiLU())
	}
	return append(layers, nn.Flatten(), nn.Dense(4*width), nn.SiLU())
}

// unfold returns layers from a code to a sample.
func unfold(shape []int, width int) []nn.Layer {
	if len(shape) != 3 {
		return []nn.Layer{nn.Dense(width), nn.SiLU(), nn.Dense(2 * width), nn.SiLU(), nn.Dense(volume(shape)), nn.Reshape(shape...)}
	}
	levels := halvings(shape, 2)
	channels, h, w := width<<levels, shape[1]>>levels, shape[2]>>levels
	layers := []nn.Layer{nn.Dense(4 * width), nn.SiLU(), nn.Dense(channels * h * w), nn.Reshape(channels, h, w), nn.GroupNorm(groups(channels)), nn.SiLU()}
	for i := levels - 1; i >= 0; i-- {
		layers = append(layers, nn.Upsample(2), nn.Conv(width<<i, 3), nn.GroupNorm(groups(width<<i)), nn.SiLU())
	}
	return append(layers, nn.Conv(shape[0], 3))
}

// Shape returns the shape of one sample.
func (v *VAE) Shape() []int { return slices.Clone(v.shape) }

// Encode returns the codes [n, code] of samples [n, ...].
func (v *VAE) Encode(x *tensor.Tensor) (*tensor.Tensor, error) {
	if x == nil || x.Dims() < 2 {
		return nil, fmt.Errorf("generate: Encode needs samples [n, ...], got %v", x)
	}
	x = x.Clone()
	v.scale.in(x.Data())
	both, err := v.encoder.PredictBatch(x)
	if err != nil {
		return nil, err
	}
	out, err := tensor.New(both.Dim(0), v.code)
	if err != nil {
		return nil, err
	}
	for i := range both.Dim(0) {
		copy(out.Data()[i*v.code:(i+1)*v.code], both.Data()[2*i*v.code:])
	}
	return out, nil
}

// Decode draws samples [n, ...] from codes [n, code]. Codes between those of two
// samples give something between them.
func (v *VAE) Decode(codes *tensor.Tensor) (*tensor.Tensor, error) {
	if codes == nil || codes.Dims() != 2 || codes.Dim(1) != v.code {
		return nil, fmt.Errorf("generate: Decode needs codes [n, %d], got %v", v.code, codes)
	}
	return draw(v.decoder, v.scale, v.shape, codes)
}

func draw(net *nn.Network, s scale, shape []int, codes *tensor.Tensor) (*tensor.Tensor, error) {
	out, err := net.PredictBatch(codes)
	if err != nil {
		return nil, err
	}
	s.out(out.Data())
	return out.Reshape(with(codes.Dim(0), shape)...)
}

func drawRandom(ctx context.Context, net *nn.Network, s scale, shape []int, code int, cfg SampleConfig) (*tensor.Tensor, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	if cfg.Classes != nil || cfg.Known != nil || cfg.Keep != nil {
		return nil, errors.New("generate: only Diffusion knows Classes, Known and Keep")
	}
	count := cmp.Or(cfg.Count, 1)
	if count < 1 {
		return nil, errors.New("generate: the number of samples must be positive")
	}
	codes, err := tensor.New(count, code)
	if err != nil {
		return nil, err
	}
	normal(codes.Data(), fixed(cfg.Rand))
	return draw(net, s, shape, codes)
}

// Sample generates samples [Count, ...] from random codes. It uses Count and Rand of cfg: the
// same seed gives the same samples.
func (v *VAE) Sample(ctx context.Context, cfg SampleConfig) (*tensor.Tensor, error) {
	return drawRandom(ctx, v.decoder, v.scale, v.shape, v.code, cfg)
}

// Save writes the autoencoder to one file, a model of package persist.
func (v *VAE) Save(path string) error {
	return save(path, v.net, notes{Kind: "vae", Shape: v.shape, Code: v.code, Scale: v.scale})
}

// LoadVAE reads an autoencoder that Save has written.
func LoadVAE(path string) (*VAE, error) {
	net, n, err := load(path, "vae")
	if err != nil {
		return nil, err
	}
	v := &VAE{net: net, shape: n.Shape, code: n.Code, scale: n.Scale}
	if err := v.split(len(net.Layers())); err != nil {
		return nil, fmt.Errorf("generate: %s: %w", path, err)
	}
	if !slices.Equal(net.Input(), v.shape) || !slices.Equal(v.encoder.Output(), []int{2 * v.code}) || !slices.Equal(v.decoder.Input(), []int{v.code}) {
		return nil, fmt.Errorf("generate: %s does not contain a valid autoencoder", path)
	}
	return v, nil
}
