package generate

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Diffusion turns noise into samples in small steps. It can be used by several
// goroutines at the same time.
type Diffusion struct {
	net     *nn.Network
	shape   []int
	classes int
	scale   scale
}

// TrainDiffusion learns to generate samples like those of train. val may be nil.
//
// The network sees mixtures of a sample and noise and learns in which direction
// the sample lies (flow matching). Sample then follows these directions from
// noise on. Width and height of images should be multiples of 4.
//
// Training takes longer than for a classifier: thousands of steps for simple
// images. The loss falls quickly to a value above zero and then hardly changes,
// while the samples still get better.
func TrainDiffusion(ctx context.Context, train, val data.Dataset, cfg Config) (*Diffusion, *nn.History, error) {
	cfg, shape, err := cfg.check(train)
	if err != nil {
		return nil, nil, err
	}
	d := &Diffusion{shape: shape, classes: cfg.Classes}
	if d.scale, err = measure(train); err != nil {
		return nil, nil, err
	}
	if d.net, err = nn.New(nn.Config{Input: []int{d.input()}, Layers: d.layers(cfg.Width), Rand: cfg.Rand}); err != nil {
		return nil, nil, err
	}
	fit := cfg.Fit
	fit.LearningRate, fit.ClipNorm = cmp.Or(fit.LearningRate, 0.003), cmp.Or(fit.ClipNorm, 1)
	fit.WarmupSteps, fit.Average = cmp.Or(fit.WarmupSteps, 100), cmp.Or(fit.Average, 0.995)
	mixed := &mixtures{d: d, set: train, rng: rand.New(rand.NewPCG(cfg.Rand.Uint64(), cfg.Rand.Uint64()))}
	var check data.Dataset
	if val != nil {
		check = &mixtures{d: d, set: val}
	}
	history, err := nn.Fit(ctx, d.net, mixed, check, fit)
	if err != nil {
		return nil, nil, err
	}
	return d, history, nil
}

// clock is the number of values that tell how much noise is left.
const clock = 7

// input returns the number of values that the network sees: a noisy sample, the
// share of the sample in it, and one value per class.
func (d *Diffusion) input() int { return volume(d.shape) + clock + d.classes }

func (d *Diffusion) layers(width int) []nn.Layer {
	var body []nn.Layer
	if len(d.shape) == 3 {
		body = []nn.Layer{
			nn.Conv(width, 3), drawing(width, halvings(d.shape, 2), true),
			nn.GroupNorm(groups(width)), nn.SiLU(), nn.Conv(d.shape[0], 3),
		}
	} else {
		block := func() nn.Layer {
			return nn.Residual(nn.LayerNorm(), nn.Modulate(), nn.Dense(2*width), nn.SiLU(), nn.Dense(width))
		}
		body = []nn.Layer{nn.Dense(width), block()}
		if len(d.shape) == 2 { // the steps must agree with each other
			body = append(body, nn.Residual(nn.LayerNorm(), nn.Modulate(), nn.GRU(width, nn.Bidirectional()), nn.Dense(width)))
		}
		body = append(body, block(), block(), nn.LayerNorm(), nn.Modulate(), nn.SiLU(), nn.Dense(d.shape[len(d.shape)-1]))
	}
	return []nn.Layer{nn.Conditional(
		nn.Input{Shape: d.shape, Layers: body},
		nn.Input{Shape: []int{clock + d.classes}, Layers: []nn.Layer{nn.Dense(4 * width), nn.SiLU(), nn.Dense(2 * width), nn.SiLU()}},
	)}
}

// drawing is a U-Net: it looks at the image in several sizes. top is true for the
// full size.
func drawing(width, levels int, top bool) nn.Layer {
	block := func() nn.Layer {
		return nn.Residual(
			nn.GroupNorm(groups(width)), nn.SiLU(), nn.Conv(width, 3),
			nn.GroupNorm(groups(width)), nn.Modulate(), nn.SiLU(), nn.Conv(width, 3),
		)
	}
	if levels == 0 {
		return nn.Sequential(block(), block())
	}
	layers := []nn.Layer{
		nn.Skip(nn.Conv(2*width, 3, nn.Stride(2)), drawing(2*width, levels-1, false), nn.Upsample(2), nn.Conv(width, 1)),
		nn.Conv(width, 1), block(),
	}
	if !top { // at full size, every layer is expensive
		layers = append([]nn.Layer{block()}, layers...)
	}
	return nn.Sequential(layers...)
}

// place writes one input of the network. t is the share of the sample, from 0 to
// 1; class may be -1 for any.
func (d *Diffusion) place(dst, x []float32, t float64, class int) {
	about := dst[copy(dst, x):]
	clear(about)
	about[0] = float32(2*t - 1)
	for k := range clock / 2 {
		sin, cos := math.Sincos(math.Pi * t * float64(int(1)<<k))
		about[1+2*k], about[2+2*k] = float32(sin), float32(cos)
	}
	if class >= 0 {
		about[clock+class] = 1
	}
}

// mixtures is the data set of samples mixed with noise. The wanted output is the
// way from the noise to the sample.
type mixtures struct {
	d   *Diffusion
	set data.Dataset
	rng *rand.Rand // nil gives the same noise every time
}

func (m *mixtures) Len() int { return m.set.Len() }

func (m *mixtures) Batch(indices []int) (data.Batch, error) {
	b, err := m.set.Batch(indices)
	if err != nil {
		return b, err
	}
	if !slices.Equal(b.X.Shape()[1:], m.d.shape) {
		return b, fmt.Errorf("generate: samples of the shape %v, want %v", b.X.Shape()[1:], m.d.shape)
	}
	if m.d.classes > 0 && len(b.Classes) != len(indices) {
		return b, fmt.Errorf("generate: %d samples have %d classes; Classes needs one for each", len(indices), len(b.Classes))
	}
	x, err := tensor.New(len(indices), m.d.input())
	if err != nil {
		return b, err
	}
	y, err := tensor.New(b.X.Shape()...)
	if err != nil {
		return b, err
	}
	size, wide := y.Len()/len(indices), x.Len()/len(indices)
	mix := make([]float32, size)
	for k, i := range indices {
		rng := m.rng
		if rng == nil {
			rng = rand.New(rand.NewPCG(uint64(i), 1))
		}
		way := y.Data()[k*size : (k+1)*size]
		copy(way, b.X.Data()[k*size:])
		m.d.scale.in(way)
		// Mixtures in the middle are the hardest. For images, those with more noise
		// matter most, because they decide what the image shows.
		shift := 0.0
		if len(m.d.shape) == 3 {
			shift = 1
		}
		t := 1 / (1 + math.Exp(shift-rng.NormFloat64()))
		for j, v := range way {
			noise := float32(rng.NormFloat64())
			mix[j] = noise + float32(t)*(v-noise)
			way[j] = v - noise
		}
		class := -1
		if m.d.classes > 0 {
			class = b.Classes[k]
			if class >= m.d.classes {
				return b, fmt.Errorf("generate: class %d of %d", class, m.d.classes)
			}
			// Sometimes the network must do without, for Guidance.
			if m.rng != nil && rng.IntN(8) == 0 {
				class = -1
			}
		}
		m.d.place(x.Data()[k*wide:(k+1)*wide], mix, t, class)
	}
	return data.Batch{X: x, Y: y}, nil
}

// SampleConfig says what to generate. GAN and VAE use only Count and Rand.
type SampleConfig struct {
	// Count is the number of samples. Default 1, or the number of Classes.
	Count int
	// Classes holds the wanted class of every sample. Nil or -1 lets the network
	// choose. It needs a generator that was trained with Config.Classes.
	Classes []int
	// Guidance exaggerates what is typical of a class. 1 is what the network has
	// learned and twice as fast; larger values give clearer samples with less
	// variety. Default 1.5. It has no effect without Classes.
	Guidance float64
	// Steps is the number of steps from noise to the sample. More are more exact
	// and take longer. Default 8.
	Steps int
	// Known and Keep fill gaps: Keep has the shape of one sample and is 1 where
	// the values of Known stay as they are and 0 where new ones are generated.
	Known, Keep *tensor.Tensor
	// Rand chooses the noise. The same seed gives the same samples. Nil uses a
	// random seed.
	Rand *rand.Rand
}

// Shape returns the shape of one sample.
func (d *Diffusion) Shape() []int { return slices.Clone(d.shape) }

// Sample generates samples [count, ...].
func (d *Diffusion) Sample(ctx context.Context, cfg SampleConfig) (*tensor.Tensor, error) {
	cfg.Count = cmp.Or(cfg.Count, max(len(cfg.Classes), 1))
	cfg.Steps, cfg.Guidance = cmp.Or(cfg.Steps, 8), cmp.Or(cfg.Guidance, 1.5)
	if cfg.Count < 0 || cfg.Steps < 0 || !(cfg.Guidance >= 0) || math.IsInf(cfg.Guidance, 0) {
		return nil, errors.New("generate: Count, Steps and Guidance must not be negative")
	}
	if cfg.Classes != nil && len(cfg.Classes) != cfg.Count {
		return nil, fmt.Errorf("generate: %d classes for %d samples", len(cfg.Classes), cfg.Count)
	}
	for _, c := range cfg.Classes {
		if c < -1 || c >= d.classes {
			return nil, fmt.Errorf("generate: class %d of %d", c, d.classes)
		}
	}
	if (cfg.Known != nil || cfg.Keep != nil) && (!sameShape(d.shape, cfg.Known) || !sameShape(d.shape, cfg.Keep)) {
		return nil, fmt.Errorf("generate: Known and Keep must both have the shape %v", d.shape)
	}
	out, err := tensor.New(with(cfg.Count, d.shape)...)
	if err != nil {
		return nil, err
	}
	normal(out.Data(), fixed(cfg.Rand))
	size := volume(d.shape)
	var known, start []float32
	if cfg.Known != nil {
		known, start = slices.Clone(cfg.Known.Data()), slices.Clone(out.Data())
		d.scale.in(known)
	}
	// keep puts the known values into x, as noisy as everything else.
	keep := func(x []float32, t float64) {
		for i := range start {
			if k := cfg.Keep.Data()[i%size]; k > 0 {
				x[i] += k * (start[i] + float32(t)*(known[i%size]-start[i]) - x[i])
			}
		}
	}
	guided := cfg.Classes != nil && cfg.Guidance != 1
	half := slices.Clone(out.Data())
	x := out.Data()
	for s := range cfg.Steps {
		// The direction in the middle of a step is much more exact than that at
		// its start.
		t, h := float64(s)/float64(cfg.Steps), 1/float64(cfg.Steps)
		way, err := d.direction(ctx, x, t, cfg, guided)
		if err != nil {
			return nil, err
		}
		for i, v := range way {
			half[i] = x[i] + float32(h/2)*v
		}
		keep(half, t+h/2)
		if way, err = d.direction(ctx, half, t+h/2, cfg, guided); err != nil {
			return nil, err
		}
		for i, v := range way {
			x[i] += float32(h) * v
		}
		keep(x, t+h)
	}
	d.scale.out(x)
	return out, nil
}

// direction asks the network for the way to the samples.
func (d *Diffusion) direction(ctx context.Context, x []float32, t float64, cfg SampleConfig, guided bool) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	count := cfg.Count
	if guided {
		count *= 2 // with and without the class
	}
	in, err := tensor.New(count, d.input())
	if err != nil {
		return nil, err
	}
	size, wide := volume(d.shape), in.Len()/count
	for i := range count {
		class := -1
		if cfg.Classes != nil && i < cfg.Count {
			class = cfg.Classes[i]
		}
		k := i % cfg.Count
		d.place(in.Data()[i*wide:(i+1)*wide], x[k*size:(k+1)*size], t, class)
	}
	out, err := d.net.PredictBatch(in)
	if err != nil {
		return nil, err
	}
	way := out.Data()
	if guided {
		free := way[len(x):]
		way = way[:len(x)]
		for i, v := range way {
			way[i] = free[i] + float32(cfg.Guidance)*(v-free[i])
		}
	}
	return way, nil
}

// Save writes the generator to one file, a model of package persist.
func (d *Diffusion) Save(path string) error {
	return save(path, d.net, notes{Kind: "diffusion", Shape: d.shape, Classes: d.classes, Scale: d.scale})
}

// LoadDiffusion reads a generator that Save has written.
func LoadDiffusion(path string) (*Diffusion, error) {
	net, n, err := load(path, "diffusion")
	if err != nil {
		return nil, err
	}
	d := &Diffusion{net: net, shape: n.Shape, classes: n.Classes, scale: n.Scale}
	if !slices.Equal(net.Input(), []int{d.input()}) || !slices.Equal(net.Output(), d.shape) {
		return nil, fmt.Errorf("generate: %s does not contain a valid generator", path)
	}
	return d, nil
}
