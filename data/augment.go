package data

import (
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/tensor"
)

// sample replaces every plane of an image [..., height, width] by its values at
// the places that from returns for a pixel, mixed from the four neighbors.
// Places outside the image are zero.
func sample(x *tensor.Tensor, from func(row, column float64) (float64, float64)) {
	h, w := x.Dim(-2), x.Dim(-1)
	if h == 0 || w == 0 {
		return
	}
	type place struct {
		at     int // index of the upper left neighbor in an image with a border
		fy, fx float32
	}
	places := make([]place, h*w)
	stride := w + 2
	for r := range h {
		for c := range w {
			y, x := from(float64(r), float64(c))
			// Everything beyond the border is the same.
			y, x = min(max(y, -1), float64(h)), min(max(x, -1), float64(w))
			y0, x0 := min(math.Floor(y), float64(h-1)), min(math.Floor(x), float64(w-1))
			places[r*w+c] = place{(int(y0)+1)*stride + int(x0) + 1, float32(y - y0), float32(x - x0)}
		}
	}
	src := make([]float32, (h+2)*stride)
	for o := 0; o < x.Len(); o += h * w {
		dst := x.Data()[o : o+h*w]
		for r := range h {
			copy(src[(r+1)*stride+1:], dst[r*w:(r+1)*w])
		}
		for i, p := range places {
			top := src[p.at]*(1-p.fx) + src[p.at+1]*p.fx
			bottom := src[p.at+stride]*(1-p.fx) + src[p.at+stride+1]*p.fx
			dst[i] = top*(1-p.fy) + bottom*p.fy
		}
	}
}

// Crop cuts out a random part of every image and enlarges it to the full size.
// The part has the same proportions and at least the share smallest of the width
// and height, for example 0.7. The network learns to recognize things of
// different size anywhere in the image.
func Crop(smallest float64) Transform {
	return func(rng *rand.Rand, x *tensor.Tensor) {
		h, w := float64(x.Dim(-2)), float64(x.Dim(-1))
		scale := 1 - rng.Float64()*(1-min(max(smallest, 0.01), 1))
		top, left := rng.Float64()*(1-scale)*h, rng.Float64()*(1-scale)*w
		sample(x, func(r, c float64) (float64, float64) {
			// Keep half a pixel away from the border, which is black.
			return min(max(top+(r+0.5)*scale-0.5, 0), h-1), min(max(left+(c+0.5)*scale-0.5, 0), w-1)
		})
	}
}

// Rotate turns every image by a random angle of up to degrees in both
// directions and fills the corners with zeros.
func Rotate(degrees float64) Transform {
	return func(rng *rand.Rand, x *tensor.Tensor) {
		sin, cos := math.Sincos((2*rng.Float64() - 1) * degrees * math.Pi / 180)
		cy, cx := float64(x.Dim(-2)-1)/2, float64(x.Dim(-1)-1)/2
		sample(x, func(r, c float64) (float64, float64) {
			r, c = r-cy, c-cx
			return cy + r*cos - c*sin, cx + r*sin + c*cos
		})
	}
}

// Light changes the brightness and contrast of every image at random. With an
// amount of 0.2, all values are multiplied by a factor from 0.8 to 1.2, and the
// differences to the mean by another one.
func Light(amount float64) Transform {
	return func(rng *rand.Rand, x *tensor.Tensor) {
		if x.Len() == 0 {
			return
		}
		brightness, contrast := 1+(2*rng.Float64()-1)*amount, 1+(2*rng.Float64()-1)*amount
		var mean float64
		for _, v := range x.Data() {
			mean += float64(v)
		}
		mean /= float64(x.Len())
		for i, v := range x.Data() {
			x.Data()[i] = float32(brightness * (mean + contrast*(float64(v)-mean)))
		}
	}
}

// Color changes the share of red, green and blue of every image at random, as
// under different lamps. With an amount of 0.1, every channel is multiplied by a
// factor of its own from 0.9 to 1.1.
func Color(amount float64) Transform {
	return func(rng *rand.Rand, x *tensor.Tensor) {
		if x.Dims() < 3 {
			return
		}
		c := x.Dim(0)
		n := x.Len() / c
		for k := range c {
			f := float32(1 + (2*rng.Float64()-1)*amount)
			for i := k * n; i < (k+1)*n; i++ {
				x.Data()[i] *= f
			}
		}
	}
}

type mixed struct {
	set     Dataset
	classes int
	alpha   float64
	rng     *rand.Rand
	cut     bool
}

// MixUp returns a data set for training in which every sample is mixed with
// another random one: 0.7 of a cat and 0.3 of a dog. The targets are the shares
// of the classes in Batch.Y, so train with nn.CrossEntropyWith as loss. This
// reduces overfitting and makes networks less sure of themselves.
//
// alpha controls the shares: with 0.2, one of the two mostly dominates, with 1
// all shares are equally likely. A nil rng uses a randomly seeded source.
func MixUp(set Dataset, classes int, alpha float64, rng *rand.Rand) (Dataset, error) {
	return mix(set, classes, alpha, rng, false)
}

// CutMix is like MixUp for images, but replaces a random rectangle by the same
// part of the other image. An alpha of 1 is usual.
func CutMix(set Dataset, classes int, alpha float64, rng *rand.Rand) (Dataset, error) {
	return mix(set, classes, alpha, rng, true)
}

func mix(set Dataset, classes int, alpha float64, rng *rand.Rand, cut bool) (Dataset, error) {
	if set == nil {
		return nil, errNoSet
	}
	if classes < 1 || !(alpha > 0) || math.IsInf(alpha, 0) {
		return nil, fmt.Errorf("%w: cannot mix %d classes with alpha %v", ErrData, classes, alpha)
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	return &mixed{set, classes, alpha, rng, cut}, nil
}

func (m *mixed) Len() int                      { return m.set.Len() }
func (m *mixed) sampleClasses() ([]int, error) { return SampleClasses(m.set) }

func (m *mixed) Batch(indices []int) (Batch, error) {
	n := len(indices)
	all := append(make([]int, 0, 2*n), indices...)
	for range n {
		all = append(all, m.rng.IntN(m.set.Len()))
	}
	b, err := m.set.Batch(all)
	if err == nil {
		err = valid(b, len(all))
	}
	if err != nil {
		return b, err
	}
	if len(b.Classes) != 2*n {
		return b, fmt.Errorf("%w: mixing needs one class per sample", ErrData)
	}
	if m.cut && b.X.Dims() < 3 {
		return b, fmt.Errorf("%w: CutMix needs images, got samples of %v", ErrData, b.X.Shape()[1:])
	}
	own := make([]int, n)
	for i := range own {
		own[i] = i
	}
	x, _ := gather(b.X, own) // cannot fail: valid has checked the rows
	y, err := tensor.New(n, m.classes)
	if err != nil {
		return b, fmt.Errorf("data: batch: %w", err)
	}
	size := x.Len() / n
	for i := range n {
		a, o := b.Classes[i], b.Classes[n+i]
		if max(a, o) >= m.classes || min(a, o) < 0 {
			return b, fmt.Errorf("%w: classes %d and %d of %d", ErrData, a, o, m.classes)
		}
		share := beta(m.rng, m.alpha)
		mine, other := x.Data()[i*size:(i+1)*size], b.X.Data()[(n+i)*size:(n+i+1)*size]
		if m.cut {
			share = m.paste(mine, other, x.Dim(-2), x.Dim(-1), share)
		} else {
			for k, v := range other {
				mine[k] = float32(share)*mine[k] + float32(1-share)*v
			}
		}
		y.Data()[i*m.classes+a] += float32(share)
		y.Data()[i*m.classes+o] += float32(1 - share)
	}
	return Batch{X: x, Y: y}, nil
}

// paste copies a rectangle of about 1-share of the area and returns the exact
// share that is left.
func (m *mixed) paste(dst, src []float32, h, w int, share float64) float64 {
	side := math.Sqrt(1 - share)
	ch, cw := int(side*float64(h)+0.5), int(side*float64(w)+0.5)
	top, left := m.rng.IntN(h-ch+1), m.rng.IntN(w-cw+1)
	for o := 0; o < len(dst); o += h * w {
		for r := top; r < top+ch; r++ {
			copy(dst[o+r*w+left:o+r*w+left+cw], src[o+r*w+left:])
		}
	}
	return 1 - float64(ch*cw)/float64(h*w)
}

// beta draws from the distribution Beta(a, a), whose values are between 0 and 1.
func beta(rng *rand.Rand, a float64) float64 {
	x, y := logGamma(rng, a), logGamma(rng, a)
	return 1 / (1 + math.Exp(y-x))
}

// logGamma draws the logarithm of a value from the gamma distribution with the
// method of Marsaglia and Tsang. The logarithm keeps tiny values apart from 0.
func logGamma(rng *rand.Rand, a float64) float64 {
	boost := 0.0
	if a < 1 {
		boost = math.Log(1-rng.Float64()) / a
		a++
	}
	d := a - 1.0/3
	c := 1 / math.Sqrt(9*d)
	for {
		z := rng.NormFloat64()
		v := 1 + c*z
		if v <= 0 {
			continue
		}
		v = v * v * v
		if math.Log(1-rng.Float64()) < z*z/2+d*(1-v+math.Log(v)) {
			return boost + math.Log(d*v)
		}
	}
}
