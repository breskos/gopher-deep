package serve

import (
	"errors"
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrStrange is returned for inputs outside of what the network knows.
var ErrStrange = errors.New("serve: the input is unlike the training data")

// Limits know the smallest and largest values of the training data. A network
// answers every input, also one that makes no sense, and often sounds sure.
type Limits struct {
	low, high []float32
	images    bool
}

// NewLimits learns the limits from all samples of the training data. There is
// one pair for every column of a row or step, and for every channel of an image.
// margin widens them by a share of the distance between both: with 0.5, a column
// from 0 to 10 allows -5 to 15.
func NewLimits(set data.Dataset, margin float64) (*Limits, error) {
	if set == nil || set.Len() == 0 {
		return nil, errors.New("serve: NewLimits needs data")
	}
	if !(margin >= 0) || math.IsInf(margin, 0) {
		return nil, fmt.Errorf("serve: margin %g", margin)
	}
	l := &Limits{}
	for i := range set.Len() {
		b, err := set.Batch([]int{i})
		if err != nil {
			return nil, err
		}
		x, err := b.X.Row(0)
		if err != nil {
			return nil, err
		}
		if l.low == nil {
			l.images = x.Dims() == 3
			for range l.columns(x) {
				l.low, l.high = append(l.low, float32(math.Inf(1))), append(l.high, float32(math.Inf(-1)))
			}
		}
		if n := l.columns(x); n == 0 || n != len(l.low) {
			return nil, errors.New("serve: samples of different shapes, or without a shape")
		}
		for i, v := range x.Data() {
			if c := l.column(x, i); math.IsNaN(float64(v)) {
				return nil, fmt.Errorf("serve: column %d contains NaN", c)
			} else {
				l.low[c], l.high[c] = min(l.low[c], v), max(l.high[c], v)
			}
		}
	}
	for c := range l.low {
		more := float32(margin * (float64(l.high[c]) - float64(l.low[c])))
		l.low[c], l.high[c] = l.low[c]-more, l.high[c]+more
	}
	return l, nil
}

func (l *Limits) columns(x *tensor.Tensor) int {
	if l.images {
		return x.Dim(0)
	}
	return x.Dim(-1)
}

// column returns the column of value i.
func (l *Limits) column(x *tensor.Tensor, i int) int {
	if l.images {
		return i / (x.Len() / x.Dim(0))
	}
	return i % x.Dim(-1)
}

// Check returns ErrStrange for the first value outside of the limits, also for
// NaN.
func (l *Limits) Check(x *tensor.Tensor) error {
	if x == nil || x.Dims() == 0 || l.images != (x.Dims() == 3) || l.columns(x) != len(l.low) {
		return fmt.Errorf("%w: got %v, expected %d columns", ErrStrange, x, len(l.low))
	}
	for i, v := range x.Data() {
		if c := l.column(x, i); !(v >= l.low[c] && v <= l.high[c]) {
			return fmt.Errorf("%w: column %d is %g, allowed is %g to %g", ErrStrange, c, v, l.low[c], l.high[c])
		}
	}
	return nil
}
