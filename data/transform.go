package data

import (
	"fmt"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/tensor"
)

// Transform changes one sample in place. rng is the source of random changes.
type Transform func(rng *rand.Rand, x *tensor.Tensor)

type transformed struct {
	set Dataset
	rng *rand.Rand
	f   []Transform
}

// Apply returns a data set whose samples go through the transforms every time
// they are read. Random changes of the training images, called augmentation,
// give the network new variants in every epoch and reduce overfitting. Do not
// use random changes for validation data. A nil rng uses a randomly seeded
// source.
func Apply(set Dataset, rng *rand.Rand, transforms ...Transform) Dataset {
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	return &transformed{set: set, rng: rng, f: transforms}
}

func (t *transformed) Len() int { return t.set.Len() }

func (t *transformed) Batch(indices []int) (Batch, error) {
	b, err := t.set.Batch(indices)
	if err == nil {
		err = valid(b, len(indices))
	}
	if err != nil {
		return b, err
	}
	b.X = b.X.Clone()
	for i := range b.X.Dim(0) {
		x, _ := b.X.Row(i) // cannot fail: i is a row
		for _, f := range t.f {
			f(t.rng, x)
		}
	}
	return b, nil
}

type reconstruction struct{ Dataset }

// Reconstruction returns a data set whose targets are the inputs, for
// autoencoders such as models.Autoencoder. Apply changes only the inputs, so
// with Noise a network learns to remove it.
func Reconstruction(set Dataset) Dataset { return reconstruction{set} }

func (r reconstruction) Batch(indices []int) (Batch, error) {
	b, err := r.Dataset.Batch(indices)
	return Batch{X: b.X, Y: b.X}, err
}

// Normalize subtracts mean from every value and divides it by deviation.
func Normalize(mean, deviation float64) Transform {
	m, d := float32(mean), float32(deviation)
	return func(_ *rand.Rand, x *tensor.Tensor) {
		for i, v := range x.Data() {
			x.Data()[i] = (v - m) / d
		}
	}
}

// Flip mirrors half of the images from left to right. Do not use it if the
// direction matters, for example for digits.
func Flip() Transform {
	return func(rng *rand.Rand, x *tensor.Tensor) {
		w := x.Dim(-1)
		if w == 0 || rng.IntN(2) == 0 {
			return
		}
		for o := 0; o < x.Len(); o += w {
			row := x.Data()[o : o+w]
			for i, j := 0, w-1; i < j; i, j = i+1, j-1 {
				row[i], row[j] = row[j], row[i]
			}
		}
	}
}

// Shift moves every image by up to n pixels in each direction and fills the
// border with zeros.
func Shift(n int) Transform {
	return func(rng *rand.Rand, x *tensor.Tensor) {
		h, w := x.Dim(-2), x.Dim(-1)
		if n <= 0 || h == 0 {
			return
		}
		dy, dx := rng.IntN(2*n+1)-n, rng.IntN(2*n+1)-n
		plane := make([]float32, h*w)
		for o := 0; o < x.Len(); o += h * w {
			dst := x.Data()[o : o+h*w]
			copy(plane, dst)
			clear(dst)
			for y := max(0, dy); y < min(h, h+dy); y++ {
				for i := max(0, dx); i < min(w, w+dx); i++ {
					dst[y*w+i] = plane[(y-dy)*w+i-dx]
				}
			}
		}
	}
}

// Noise adds random values from a normal distribution.
func Noise(deviation float64) Transform {
	return func(rng *rand.Rand, x *tensor.Tensor) {
		for i := range x.Data() {
			x.Data()[i] += float32(rng.NormFloat64() * deviation)
		}
	}
}

// InMemory reads all samples of a data set into memory. It speeds up training on
// data that is read from disk. Call it before Apply, or random changes happen
// only once.
func InMemory(set Dataset) (Dataset, error) {
	if set == nil {
		return nil, errNoSet
	}
	all := make([]int, set.Len())
	for i := range all {
		all[i] = i
	}
	b, err := set.Batch(all)
	if err != nil {
		return nil, fmt.Errorf("data: read into memory: %w", err)
	}
	if b.Y != nil {
		return Regression(b.X, b.Y)
	}
	if len(b.Classes) == 0 {
		return Unlabeled(b.X)
	}
	return Classification(b.X, b.Classes)
}

type views struct {
	Dataset
	n   int
	rng *rand.Rand
	f   []Transform
}

// Views returns a data set for learning without labels: every sample is read
// once and changed n times at random, so the input becomes [n, ...]. A network
// that starts with nn.Twins learns with nn.Contrastive to recognize what the
// variants have in common. Use strong changes, for example Crop, Color and Cut
// for photos. The classes and targets of set are left out. A nil rng uses a
// randomly seeded source.
func Views(set Dataset, n int, rng *rand.Rand, transforms ...Transform) (Dataset, error) {
	if set == nil {
		return nil, errNoSet
	}
	if n < 2 {
		return nil, fmt.Errorf("%w: at least two views are needed, got %d", ErrData, n)
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	return &views{Dataset: set, n: n, rng: rng, f: transforms}, nil
}

func (v *views) Batch(indices []int) (Batch, error) {
	b, err := v.Dataset.Batch(indices)
	if err == nil {
		err = valid(b, len(indices))
	}
	if err != nil {
		return b, err
	}
	shape := b.X.Shape()
	x, err := tensor.New(append([]int{shape[0] * v.n}, shape[1:]...)...)
	if err != nil {
		return Batch{}, fmt.Errorf("data: batch: %w", err)
	}
	size := b.X.Len() / shape[0]
	for i := range x.Dim(0) {
		row, _ := x.Row(i) // cannot fail: i is a row
		from := i / v.n * size
		copy(row.Data(), b.X.Data()[from:from+size])
		for _, f := range v.f {
			f(v.rng, row)
		}
	}
	x, err = x.Reshape(append([]int{shape[0], v.n}, shape[1:]...)...)
	return Batch{X: x}, err
}
