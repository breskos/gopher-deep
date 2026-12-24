package nn

import (
	"errors"
	"fmt"
	"slices"
	"strconv"
	"strings"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

type towers struct{ inputs }

// Towers is a layer for networks that place different kinds of things in the
// same space, for example customers and products, or photos and texts. Like
// Inputs, it takes one row with the values of all inputs one after another. The
// result has one row per input, [inputs, size], so all towers must return
// equally many values. Train it with MatchPairs, or add Dot to get a single
// score. Network.Tower takes out one tower for use on its own.
func Towers(in ...Input) Layer { return &towers{inputs{inputs: slices.Clone(in)}} }

func (l *towers) Build(b *Builder, in []int) ([]int, error) {
	out, err := l.build(b, in)
	if err != nil {
		return nil, err
	}
	for i, n := range out {
		if n != out[0] {
			return nil, fmt.Errorf("the towers return rows of different length: tower 0 %d values, tower %d %d", out[0], i, n)
		}
	}
	return []int{len(out), out[0]}, nil
}

func (l *towers) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	out := l.inputs.Forward(t, x)
	return t.Reshape(out, max(x.Dim(0), 1), len(l.bodies), -1)
}

func (l *towers) spec() spec {
	s := l.inputs.spec()
	s.Type = "towers"
	return s
}

type twins struct{ body *sequential }

// Twins applies the same layers with the same weights to several things of one
// kind, for example two photos, to compare them. The input is [things, ...] and
// the result has one entry per thing. Networks like this are also called
// siamese. data.Views creates pairs without any labels.
func Twins(layers ...Layer) Layer { return &twins{&sequential{layers: slices.Clone(layers)}} }

func (w *twins) Build(b *Builder, in []int) ([]int, error) {
	if len(in) < 2 {
		return nil, fmt.Errorf("Twins needs an input [things, ...], got %v", in)
	}
	out, err := b.Build("body", w.body, in[1:])
	return append([]int{in[0]}, out...), err
}

func (w *twins) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if t.Err() != nil {
		return x
	}
	in := x.Shape()
	y := w.body.Forward(t, t.Reshape(x, append([]int{in[0] * in[1]}, in[2:]...)...))
	if t.Err() != nil {
		return y
	}
	t.SetPadding(nil) // it belongs to the single things
	return t.Reshape(y, append(in[:2:2], y.Shape()[1:]...)...)
}
func (w *twins) spec() spec { return spec{Type: "twins", Layers: specsOf(w.body.layers)} }

// Tower returns a network that consists only of the tower with the given number
// of a network that starts with Towers, of the layers for one input of Inputs, or
// of the shared layers of Twins, for which i must be 0. It is a copy with its own
// weights. Use it to compute the vectors of new things and explain.Index to find
// the most similar ones. Layers after the towers are left out.
func (n *Network) Tower(i int) (*Network, error) {
	var in *inputs
	switch l := n.body.layers[0].(type) {
	case *towers:
		in = &l.inputs
	case *inputs:
		in = l
	case *twins:
		if i != 0 {
			return nil, fmt.Errorf("nn: Twins has only the tower 0, not %d", i)
		}
		return n.copyOf(l.body.layers, n.input[1:], func(name string) string { return "0.body." + name })
	default:
		return nil, errors.New("nn: Tower needs a network that starts with Towers, Inputs or Twins")
	}
	if i < 0 || i >= len(in.bodies) {
		return nil, fmt.Errorf("nn: no tower %d of %d", i, len(in.bodies))
	}
	layers := in.inputs[i].Layers
	if len(layers) == 0 {
		layers = []Layer{Flatten()}
	}
	return n.copyOf(layers, in.inputs[i].Shape, func(name string) string { return fmt.Sprintf("0.%d.%s", i, name) })
}

// Slice returns a network of the layers from (included) to to (excluded), with
// the numbers of WriteSummary, for example one half of an autoencoder. It is a
// copy with its own weights.
func (n *Network) Slice(from, to int) (*Network, error) {
	if from < 0 || to > len(n.body.layers) || from >= to {
		return nil, fmt.Errorf("nn: no layers %d to %d of %d", from, to, len(n.body.layers))
	}
	in := n.input
	if from > 0 {
		in = n.body.shapes[from-1]
	}
	return n.copyOf(n.body.layers[from:to], in, func(name string) string {
		number, rest, _ := strings.Cut(name, ".")
		k, _ := strconv.Atoi(number) // the layers of a network have numbers
		return fmt.Sprintf("%d.%s", from+k, rest)
	})
}

// copyOf returns a network of some layers of n with copies of their weights.
// from returns the name of a parameter in n.
func (n *Network) copyOf(layers []Layer, input []int, from func(name string) string) (*Network, error) {
	if n.adapted() {
		return nil, ErrLoRA
	}
	specs := specsOf(layers)
	if !complete(specs) {
		return nil, ErrCustomLayer
	}
	fresh, err := layersFrom(specs, 0)
	if err != nil {
		return nil, err
	}
	values := map[string][]float32{}
	for _, p := range n.params {
		values[p.Name] = p.Value.Data()
	}
	return build(Config{Input: input, Layers: fresh}, &Builder{source: func(name string, _ []int) ([]float32, error) {
		return slices.Clone(values[from(name)]), nil
	}})
}

type variational struct{}

// Variational returns the middle layer of a variational autoencoder. It reads a
// row with a mean and the logarithm of a variance for every value of the code, and
// returns three rows side by side: a random code drawn from them, the means and
// the logarithms. Outside of training, the code is the mean. Package generate has
// complete autoencoders.
func Variational() Layer { return variational{} }

func (variational) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 1 || in[0]%2 != 0 {
		return nil, fmt.Errorf("Variational needs a row of means and as many logarithms of variances, got %v", in)
	}
	return []int{in[0] / 2 * 3}, nil
}

func (variational) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	if t.Err() != nil {
		return x
	}
	n := x.Dim(1) / 2
	mean, spread := t.Slice(x, 1, 0, n), t.Clamp(t.Slice(x, 1, n, 2*n), -20, 10)
	code := t.Add(mean, t.Mul(t.Exp(t.Scale(spread, 0.5)), t.Noise(max(x.Dim(0), 1), n)))
	return t.Concat(1, code, mean, spread)
}
func (variational) spec() spec { return spec{Type: "variational"} }

type unitLength struct{}

// UnitLength scales every row of the last dimension to the length 1. The
// product of two such rows, see Dot, is their cosine similarity.
func UnitLength() Layer { return unitLength{} }

func (unitLength) Build(_ *Builder, in []int) ([]int, error)   { return in, nil }
func (unitLength) Forward(t *grad.Tape, x *grad.Var) *grad.Var { return unit(t, x) }
func (unitLength) spec() spec                                  { return spec{Type: "unitlength"} }

// unit scales rows to the length 1.
func unit(t *grad.Tape, x *grad.Var) *grad.Var {
	if t.Err() != nil {
		return x
	}
	shape := x.Shape()
	n := shape[len(shape)-1]
	// The small value protects rows of zeros.
	size := t.Sqrt(t.AddScalar(t.Scale(t.MeanLast(t.Mul(x, x), 1), float64(n)), 1e-12))
	size = t.Expand(t.Reshape(size, append(shape[:len(shape)-1:len(shape)-1], 1)...), shape...)
	return t.Div(x, size)
}

type dot struct{}

// Dot turns two rows [2, size], as Towers returns them, into a single value: the
// sum of their products. It is large if both point in the same direction. The
// result is a rating with MeanSquaredError or a yes or no with
// BinaryCrossEntropy.
func Dot() Layer { return dot{} }

func (dot) Build(_ *Builder, in []int) ([]int, error) {
	if len(in) != 2 || in[0] != 2 {
		return nil, fmt.Errorf("Dot needs two rows [2, size], got %v", in)
	}
	return []int{1}, nil
}

func (dot) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	size := max(x.Dim(2), 1)
	return t.Scale(t.MeanLast(t.Mul(t.Slice(x, 1, 0, 1), t.Slice(x, 1, 1, 2)), 1), float64(size))
}
func (dot) spec() spec { return spec{Type: "dot"} }

// embeddings returns all rows of the outputs with length 1, and a number per
// row that is the same for rows that belong together.
func embeddings(t *grad.Tape, name string, out *grad.Var, b data.Batch) (rows *grad.Var, groups []int) {
	if t.Err() != nil {
		return out, nil
	}
	n, per := out.Dim(0), 1
	if out.Dims() == 3 {
		per = out.Dim(1)
	}
	if out.Dims() < 2 || out.Dims() > 3 || b.Classes != nil && len(b.Classes) != n {
		return t.Fail(fmt.Errorf("nn: %s needs rows [size] or [things, size] per sample and at most one class, got outputs %v and %d classes", name, out.Shape(), len(b.Classes))), nil
	}
	groups = make([]int, 0, n*per)
	for i := range n {
		g := i
		if b.Classes != nil {
			g = b.Classes[i]
		}
		for range per {
			groups = append(groups, g)
		}
	}
	return unit(t, t.Reshape(out, n*per, -1)), groups
}

func validTemperature(t *grad.Tape, temperature float64) bool {
	if !(temperature > 0) || !finite(temperature) {
		t.Fail(fmt.Errorf("nn: the temperature must be positive, got %v", temperature))
	}
	return t.Err() == nil
}

// Contrastive returns a loss that moves the outputs of samples of the same class
// together and those of different classes apart. The network returns one row of
// any size per sample, not class scores; similar samples can then be found with
// explain.Index, also for classes that were not part of the training. A
// temperature of 0.1 to 0.5 is common; smaller values care more about the most
// similar samples of other classes.
//
// With Twins, all things of a sample belong together. Without classes in the
// data, only they do. This way a network learns from images without labels, see
// data.Views.
//
// Every batch must contain several samples of a class, so use a large BatchSize.
// Accumulate does not replace it, because only samples of the same batch are
// compared. The accuracy that Fit reports has no meaning; use
// evaluation.NearestNeighbor.
func Contrastive(temperature float64) Loss {
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		x, groups := embeddings(t, "Contrastive", out, b)
		if !validTemperature(t, temperature) {
			return out
		}
		n := len(groups)
		// A row must not find itself.
		self, want := tensorOf(t, n, n), tensorOf(t, n, n)
		if t.Err() != nil {
			return out
		}
		used := 0
		for i, g := range groups {
			self.Data()[i*n+i] = -1e9
			same := 0
			for k, h := range groups {
				if k != i && g == h && g >= 0 {
					same++
				}
			}
			if same == 0 {
				continue
			}
			used++
			for k, h := range groups {
				if k != i && g == h {
					want.Data()[i*n+k] = 1 / float32(same)
				}
			}
		}
		scores := t.Add(t.Scale(t.MatMul(x, t.Transpose(x, 0, 1)), 1/temperature), t.Const(self))
		return t.Scale(t.SoftCrossEntropy(scores, t.Const(want)), float64(n)/float64(max(used, 1)))
	}
}

func tensorOf(t *grad.Tape, shape ...int) *tensor.Tensor {
	x, err := tensor.New(shape...)
	if err != nil {
		t.Fail(fmt.Errorf("nn: %w", err))
	}
	return x
}

// MatchPairs returns a loss for Towers with two inputs: the two rows of a sample
// belong together, and all others in the batch do not. The network learns to
// find the right product for a customer or the right text for a photo, and the
// other way round. A temperature of 0.05 to 0.2 is common.
//
// If the data has classes, samples of the same class are not treated as wrong
// for each other. Use the number of the product as class if several customers of
// a batch can have bought the same one. As with Contrastive, large batches help.
func MatchPairs(temperature float64) Loss {
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		if t.Err() == nil && (out.Dims() != 3 || out.Dim(1) != 2) {
			return t.Fail(fmt.Errorf("nn: MatchPairs needs two rows [2, size] per sample, got outputs %v", out.Shape()))
		}
		x, groups := embeddings(t, "MatchPairs", out, b)
		if !validTemperature(t, temperature) {
			return out
		}
		n := out.Dim(0)
		x = t.Reshape(x, n, 2, -1)
		left, right := t.Reshape(t.Slice(x, 1, 0, 1), n, -1), t.Reshape(t.Slice(x, 1, 1, 2), n, -1)
		skip, classes := tensorOf(t, n, n), make([]int, n)
		if t.Err() != nil {
			return out
		}
		for i := range n {
			classes[i] = i
			for k := range n {
				if i != k && groups[2*i] == groups[2*k] && groups[2*i] >= 0 {
					skip.Data()[i*n+k] = -1e9
				}
			}
		}
		scores := t.Add(t.Scale(t.MatMul(left, t.Transpose(right, 0, 1)), 1/temperature), t.Const(skip))
		return t.Scale(t.Add(t.CrossEntropy(scores, classes), t.CrossEntropy(t.Transpose(scores, 0, 1), classes)), 0.5)
	}
}

// Triplet returns a loss with the same aim as Contrastive: every sample must be
// closer to those of its own class than to the next ones of other classes, by at
// least margin. The distance is that of rows with length
// 1, so it is at most 2; a margin of 0.2 is common. Contrastive usually learns
// faster; Triplet stops pushing once the margin is reached, which leaves more
// differences within a class.
func Triplet(margin float64) Loss {
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		x, groups := embeddings(t, "Triplet", out, b)
		if t.Err() != nil {
			return out
		}
		if !(margin > 0) || !finite(margin) {
			return t.Fail(fmt.Errorf("nn: the margin must be positive, got %v", margin))
		}
		// Rows of length 1: the squared distance is 2 - 2 · similarity.
		similar := t.MatMul(x, t.Transpose(x, 0, 1))
		if t.Err() != nil {
			return out
		}
		n := len(groups)
		var near, far []int
		for i, g := range groups {
			if g < 0 {
				continue
			}
			row := similar.Data()[i*n : (i+1)*n]
			for k, s := range row {
				if k == i || groups[k] != g {
					continue
				}
				// Always taking the nearest sample of another class makes all
				// rows collapse into one. The nearest one that is farther than
				// this sample of the same class does not; if there is none, the
				// farthest of all is the easiest place to start.
				next, last := -1, -1
				for j, o := range row {
					if groups[j] == g || groups[j] < 0 {
						continue
					}
					if o < s && (next < 0 || o > row[next]) {
						next = j
					}
					if last < 0 || o < row[last] {
						last = j
					}
				}
				if next < 0 {
					next = last
				}
				if next >= 0 {
					near, far = append(near, i*n+k), append(far, i*n+next)
				}
			}
		}
		if len(near) == 0 {
			return t.Scale(t.Sum(x), 0) // nothing to compare in this batch
		}
		distance := func(at []int) *grad.Var {
			s := t.Select(t.Reshape(similar, n*n), 0, at...)
			return t.Sqrt(t.AddScalar(t.Scale(t.Clamp(s, -1, 1), -2), 2+1e-6))
		}
		return t.Mean(t.ReLU(t.AddScalar(t.Sub(distance(near), distance(far)), margin)))
	}
}

// Quantiles returns a loss for predictions with a range instead of one value.
// For every target, the network returns one value per level: with the levels
// 0.1, 0.5 and 0.9, 80 % of all targets should lie between the first and the
// last, and the one in the middle is the prediction. evaluation.NewIntervals
// checks whether that is true.
func Quantiles(levels ...float64) Loss {
	levels = slices.Clone(levels)
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		if b.Y == nil {
			return t.Fail(errors.New("nn: this loss needs targets in Batch.Y"))
		}
		return t.Quantiles(t.Reshape(out, -1, max(len(levels), 1)), t.Reshape(t.Const(b.Y), -1), levels...)
	}
}

// Gaussian is a loss for predictions that say how sure they are. For every
// target, the network returns two values: the mean and the logarithm of the
// variance, so the deviation is exp(value/2). It suits errors that are normally
// distributed; Quantiles makes no such assumption.
func Gaussian(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	if b.Y == nil {
		return t.Fail(errors.New("nn: this loss needs targets in Batch.Y"))
	}
	x := t.Reshape(out, -1, 2)
	want := t.Reshape(t.Const(b.Y), -1, 1)
	// Extreme values at the start must not make the loss infinite.
	mean, spread := t.Slice(x, 1, 0, 1), t.Clamp(t.Slice(x, 1, 1, 2), -14, 14)
	d := t.Sub(mean, want)
	return t.Scale(t.Mean(t.Add(spread, t.Mul(t.Mul(d, d), t.Exp(t.Scale(spread, -1))))), 0.5)
}

// oneHot returns the classes as rows with a 1, and the number of rows that have
// one.
func oneHot(t *grad.Tape, name string, out *grad.Var, b data.Batch) (want *tensor.Tensor, count int) {
	if t.Err() != nil {
		return nil, 0
	}
	n := max(out.Dim(-1), 1)
	if want = tensorOf(t, out.Shape()...); want == nil {
		return nil, 0
	}
	if len(b.Classes)*n != want.Len() {
		t.Fail(fmt.Errorf("nn: %s: %d classes for outputs %v", name, len(b.Classes), out.Shape()))
		return nil, 0
	}
	for r, c := range b.Classes {
		if c >= n {
			t.Fail(fmt.Errorf("nn: %s: class %d of %d", name, c, n))
			return nil, 0
		}
		if c >= 0 {
			want.Data()[r*n+c] = 1
			count++
		}
	}
	return want, count
}

// Focal returns a loss for classes of which one is much more frequent, such as
// the background of images. Samples that the network already gets right hardly
// count. gamma is the strength, usually 2; with 0 it is CrossEntropy.
func Focal(gamma float64) Loss {
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		if t.Err() == nil && !(gamma >= 0 && gamma <= 100) {
			return t.Fail(fmt.Errorf("nn: gamma must be in [0, 100], got %v", gamma))
		}
		want, count := oneHot(t, "Focal", out, b)
		if want == nil {
			return out
		}
		p := t.LogSoftmax(out)
		loss := t.Mul(p, t.Const(want))
		if gamma > 0 {
			rest := t.Clamp(t.AddScalar(t.Scale(t.Exp(p), -1), 1), 1e-6, 1)
			loss = t.Mul(loss, t.Pow(rest, gamma))
		}
		return t.Scale(t.Sum(loss), -1/float64(max(count, 1)))
	}
}

// Dice is a loss for networks that assign a class to every pixel. It measures
// how well the areas of every class overlap, so a small area counts as much as a
// large one. Together with CrossEntropy it is often better than either alone:
// Combine(CrossEntropy, Dice).
func Dice(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
	want, count := oneHot(t, "Dice", out, b)
	if want == nil {
		return out
	}
	n := out.Dim(-1)
	size, seen, ones := make([]float32, n), make([]bool, n), tensorOf(t, 1, want.Len()/n)
	for i, v := range want.Data() {
		size[i%n] += v
	}
	for r, c := range b.Classes {
		if c >= 0 {
			ones.Data()[r] = 1 // rows without a class do not count
			seen[c] = true
		}
	}
	p := t.Reshape(t.Softmax(out), -1, n)
	area := t.MatMul(t.Const(ones), p) // [1, classes]
	both := t.MatMul(t.Const(ones), t.Mul(p, t.Reshape(t.Const(want), -1, n)))
	// The overlap of a class that does not occur says nothing.
	scale, all, present := tensorOf(t, 1, n), tensorOf(t, 1, n), 0
	for c := range n {
		all.Data()[c] = size[c] + 1e-6
		if seen[c] {
			scale.Data()[c] = 2
			present++
		}
	}
	if t.Err() != nil || count == 0 {
		return t.Scale(t.Sum(out), 0)
	}
	overlap := t.Div(t.Mul(both, t.Const(scale)), t.Add(area, t.Const(all)))
	return t.AddScalar(t.Scale(t.Sum(overlap), -1/float64(present)), 1)
}

// Combine returns the sum of several losses.
func Combine(losses ...Loss) Loss {
	losses = slices.Clone(losses)
	return func(t *grad.Tape, out *grad.Var, b data.Batch) *grad.Var {
		if len(losses) == 0 || slices.ContainsFunc(losses, func(l Loss) bool { return l == nil }) {
			return t.Fail(errors.New("nn: Combine needs losses"))
		}
		total := losses[0](t, out, b)
		for _, l := range losses[1:] {
			total = t.Add(total, l(t, out, b))
		}
		return total
	}
}

type recompute struct{ body *sequential }

// Recompute returns a block of layers that forgets its results between and
// computes them again for the gradients. Training needs much less memory and
// about a third more time. Use it around the blocks of deep networks if large
// batches do not fit into memory.
func Recompute(layers ...Layer) Layer {
	return &recompute{&sequential{layers: slices.Clone(layers)}}
}

func (r *recompute) Build(b *Builder, in []int) ([]int, error) { return b.Build("body", r.body, in) }
func (r *recompute) Forward(t *grad.Tape, x *grad.Var) *grad.Var {
	return t.Recompute(x, r.body.Forward)
}
func (r *recompute) spec() spec { return spec{Type: "recompute", Layers: specsOf(r.body.layers)} }
