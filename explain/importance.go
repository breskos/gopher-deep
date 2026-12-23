package explain

import (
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

// Importance tells how much a network depends on one column.
type Importance struct {
	// Column is the position of the value in a row or step.
	Column int
	// Drop is how much worse the metric gets on average without the information
	// of the column, Deviation how much this varies.
	Drop, Deviation float64
}

// Permutation measures the importance of every column of the data, the most
// important first: it shuffles the values of one column among the samples and
// computes a metric again, such as evaluation.Accuracy. It works for rows and,
// with whole sequences exchanged, for time series. Use data that the network was
// not trained on, and 5 or more repeats.
//
// If two columns say the same, both seem unimportant, because the network still
// has the other one. A nil rng uses a randomly seeded source.
func Permutation(ctx context.Context, n *nn.Network, set data.Dataset, metric nn.Metric, repeats int, rng *rand.Rand) ([]Importance, error) {
	if n == nil || set == nil || set.Len() < 2 || metric.Value == nil || repeats < 1 {
		return nil, errors.New("explain: Permutation needs a network, at least 2 samples, a metric and 1 repeat")
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	all := make([]int, set.Len())
	for i := range all {
		all[i] = i
	}
	b, err := set.Batch(all)
	if err != nil {
		return nil, err
	}
	if b.X.Dims() > 3 {
		return nil, fmt.Errorf("explain: Permutation needs rows or sequences, got samples of %v; use Occlusion for images", b.X.Shape()[1:])
	}
	measure := func(x *tensor.Tensor) (float64, error) {
		out, want, err := nn.Outputs(ctx, n, fixed{data.Batch{X: x, Y: b.Y, Classes: b.Classes}})
		if err != nil {
			return 0, err
		}
		return metric.Value(out, want)
	}
	base, err := measure(b.X)
	if err != nil {
		return nil, err
	}
	columns := b.X.Dim(-1)
	size := b.X.Len() / len(all)
	out := make([]Importance, columns)
	x := b.X.Clone()
	for c := range out {
		drops := make([]float64, repeats)
		var mean float64
		for r := range drops {
			for i, from := range rng.Perm(len(all)) {
				for o := c; o < size; o += columns {
					x.Data()[i*size+o] = b.X.Data()[from*size+o]
				}
			}
			v, err := measure(x)
			if err != nil {
				return nil, err
			}
			drops[r] = base - v
			if !metric.Higher {
				drops[r] = v - base
			}
			mean += drops[r] / float64(repeats)
		}
		var squares float64
		for _, d := range drops {
			squares += (d - mean) * (d - mean)
		}
		out[c] = Importance{Column: c, Drop: mean, Deviation: math.Sqrt(squares / float64(max(repeats-1, 1)))}
		for i := c; i < x.Len(); i += columns {
			x.Data()[i] = b.X.Data()[i]
		}
	}
	slices.SortStableFunc(out, func(a, b Importance) int {
		switch {
		case a.Drop > b.Drop:
			return -1
		case a.Drop < b.Drop:
			return 1
		}
		return 0
	})
	return out, nil
}

// fixed is a data set made of one large batch that is read in order.
type fixed struct{ all data.Batch }

func (f fixed) Len() int { return f.all.X.Dim(0) }

func (f fixed) Batch(indices []int) (data.Batch, error) {
	n := f.Len()
	from, to := indices[0], indices[len(indices)-1]+1
	cut := func(t *tensor.Tensor) (*tensor.Tensor, error) {
		size := t.Len() / n
		return tensor.FromSlice(t.Data()[from*size:to*size], append([]int{to - from}, t.Shape()[1:]...)...)
	}
	var b data.Batch
	var err error
	if b.X, err = cut(f.all.X); err != nil {
		return b, err
	}
	if f.all.Y != nil {
		b.Y, err = cut(f.all.Y)
	}
	if f.all.Classes != nil {
		k := len(f.all.Classes) / n
		b.Classes = f.all.Classes[from*k : to*k]
	}
	return b, err
}
