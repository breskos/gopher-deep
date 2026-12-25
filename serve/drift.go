package serve

import (
	"errors"
	"fmt"
	"math"
	"slices"
	"sync"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

// bins is the number of ranges into which the values of a column are divided.
const bins = 10

// Drift compares the inputs of a network in use with its training data. If they
// change, for example because of a new camera, the predictions become worse
// without any error. It is safe for concurrent use.
type Drift struct {
	limits   [][]float64 // upper limits of the bins per column, without the last
	expected [][]float64 // share of every bin
	images   bool

	mu    sync.Mutex
	seen  [][]float64 // counts, which fade slowly
	count int
	fade  float64
}

// Change tells how much the values of a column have changed.
type Change struct {
	// Column is the position of the value in a row or step, or the channel of an
	// image.
	Column int
	// Change is the population stability index. Below 0.1 is normal, above 0.25 is
	// a clear change. It is NaN before 100 samples.
	Change float64
}

// NewDrift learns the usual values from the training data. It compares the last
// samples, about window of them, for example 1000.
func NewDrift(set data.Dataset, window int) (*Drift, error) {
	if set == nil || set.Len() < 100 || window < 100 {
		return nil, errors.New("serve: NewDrift needs at least 100 samples and a window of at least 100")
	}
	// 5,000 samples are enough to know the usual values.
	n := min(set.Len(), 5000)
	d := &Drift{fade: 1 - 1/float64(window)}
	var columns [][]float64
	for start := 0; start < n; start += 64 {
		var indices []int
		for i := start; i < min(start+64, n); i++ {
			indices = append(indices, i*set.Len()/n)
		}
		b, err := set.Batch(indices)
		if err != nil {
			return nil, err
		}
		for i := range indices {
			x, err := b.X.Row(i)
			if err != nil {
				return nil, err
			}
			if columns == nil {
				d.images = x.Dims() == 3
				columns = make([][]float64, d.columns(x))
			}
			if n := d.columns(x); n == 0 || n != len(columns) {
				return nil, errors.New("serve: samples of different shapes, or without a shape")
			}
			for c, v := range d.describe(x) {
				columns[c] = append(columns[c], v)
			}
		}
	}
	for c, v := range columns {
		slices.Sort(v)
		if math.IsNaN(v[0]) {
			return nil, fmt.Errorf("serve: column %d contains NaN", c)
		}
		var limits []float64
		for b := 1; b < bins; b++ {
			if l := v[b*len(v)/bins]; len(limits) == 0 || l > limits[len(limits)-1] {
				limits = append(limits, l)
			}
		}
		share := make([]float64, len(limits)+1)
		for _, x := range v {
			share[bin(limits, x)] += 1 / float64(len(v))
		}
		d.limits, d.expected = append(d.limits, limits), append(d.expected, share)
		d.seen = append(d.seen, make([]float64, len(share)))
	}
	return d, nil
}

func (d *Drift) columns(x *tensor.Tensor) int {
	if d.images {
		return x.Dim(0)
	}
	return x.Dim(-1)
}

// describe returns one value per column: the mean over the pixels or steps.
func (d *Drift) describe(x *tensor.Tensor) []float64 {
	n := d.columns(x)
	out := make([]float64, n)
	per := x.Len() / n
	for i, v := range x.Data() {
		c := i % n
		if d.images {
			c = i / per
		}
		out[c] += float64(v) / float64(per)
	}
	return out
}

// bin returns the range of a value. A value equal to a limit belongs to the
// range above.
func bin(limits []float64, v float64) int {
	i, found := slices.BinarySearch(limits, v)
	if found {
		i++
	}
	return i
}

// Observe adds an input of the network. Inputs of another shape are ignored.
func (d *Drift) Observe(x *tensor.Tensor) {
	if x == nil || d.images != (x.Dims() == 3) || x.Dims() == 0 || d.columns(x) != len(d.limits) {
		return
	}
	values := d.describe(x)
	d.mu.Lock()
	defer d.mu.Unlock()
	d.count++
	for c, v := range values {
		for b := range d.seen[c] {
			d.seen[c][b] *= d.fade
		}
		d.seen[c][bin(d.limits[c], v)]++
	}
}

// Changes returns the change of every column, the largest first.
func (d *Drift) Changes() []Change {
	d.mu.Lock()
	defer d.mu.Unlock()
	out := make([]Change, len(d.seen))
	for c, seen := range d.seen {
		out[c] = Change{c, math.NaN()}
		if d.count < 100 {
			continue
		}
		var total, sum float64
		for _, k := range seen {
			total += k
		}
		// Half a sample more per range avoids infinite values for empty ones.
		smooth := 0.5 / total
		for b, k := range seen {
			got := (k/total + smooth) / (1 + smooth*float64(len(seen)))
			want := (d.expected[c][b] + smooth) / (1 + smooth*float64(len(seen)))
			sum += (got - want) * math.Log(got/want)
		}
		out[c].Change = sum
	}
	slices.SortStableFunc(out, func(a, b Change) int {
		switch {
		case a.Change > b.Change:
			return -1
		case a.Change < b.Change:
			return 1
		}
		return 0
	})
	return out
}

// Worst returns the column with the largest change.
func (d *Drift) Worst() Change { return d.Changes()[0] }
