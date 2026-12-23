package explain

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Features returns the values that a layer computes for every sample, one row
// per sample. The output of the layer before the last one is a good description
// of a sample: similar samples have similar features. layer is a name from
// nn.Network.Layers.
func Features(ctx context.Context, n *nn.Network, set data.Dataset, layer string) (*tensor.Tensor, error) {
	if n == nil || set == nil || set.Len() == 0 {
		return nil, errors.New("explain: a network and samples are needed")
	}
	at := slices.IndexFunc(n.Layers(), func(l nn.LayerInfo) bool { return l.Name == layer })
	if at < 0 {
		return nil, fmt.Errorf("explain: no layer %q", layer)
	}
	t := grad.NewTape(grad.NoGrad(), grad.Workers(4))
	var all []float32
	for start := 0; start < set.Len(); start += 64 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		var indices []int
		for i := start; i < min(start+64, set.Len()); i++ {
			indices = append(indices, i)
		}
		b, err := set.Batch(indices)
		if err != nil {
			return nil, err
		}
		if b.X == nil || !slices.Equal(b.X.Shape()[1:], n.Input()) {
			return nil, fmt.Errorf("%w: got batch %v, the network expects samples of %v", nn.ErrShape, b.X, n.Input())
		}
		t.Reset()
		n.Trace(t, t.Const(b.X), func(i int, y *grad.Var) {
			if i == at {
				all = append(all, y.Data()...)
			}
		})
		if err := t.Err(); err != nil {
			return nil, err
		}
	}
	return tensor.FromSlice(all, set.Len(), len(all)/set.Len())
}

func table(x *tensor.Tensor) (n, d int, err error) {
	if x == nil || x.Dims() != 2 || x.Dim(0) < 2 {
		return 0, 0, fmt.Errorf("explain: at least 2 rows are needed, got %v", x)
	}
	for _, v := range x.Data() {
		if math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) {
			return 0, 0, errors.New("explain: the rows contain values that are not finite")
		}
	}
	return x.Dim(0), x.Dim(1), nil
}

// PCA describes rows by a few new values that keep as much of the differences
// between them as possible, known as principal component analysis. Two
// components can be drawn as a map. share tells how much of the variance each
// component explains.
func PCA(x *tensor.Tensor, components int) (points *tensor.Tensor, share []float64, err error) {
	n, d, err := table(x)
	if err != nil {
		return nil, nil, err
	}
	if components < 1 || components > min(n, d) {
		return nil, nil, fmt.Errorf("explain: %d components from %d rows of %d values", components, n, d)
	}
	mean, rows := make([]float64, d), make([]float64, n*d)
	for i, v := range x.Data() {
		mean[i%d] += float64(v) / float64(n)
	}
	var total float64
	for i, v := range x.Data() {
		rows[i] = float64(v) - mean[i%d]
		total += rows[i] * rows[i]
	}
	if points, err = tensor.New(n, components); err != nil {
		return nil, nil, err
	}
	rng := rand.New(rand.NewPCG(1, 1)) // any start leads to the same result
	axis, next, scores := make([]float64, d), make([]float64, d), make([]float64, n)
	for c := range components {
		for i := range axis {
			axis[i] = rng.NormFloat64()
		}
		normalize(axis)
		var variance float64
		for range 1000 {
			// next = rowsᵀ·rows·axis; the largest direction grows fastest.
			clear(next)
			for i := range n {
				row := rows[i*d : (i+1)*d]
				scores[i] = dot(row, axis)
				for k, v := range row {
					next[k] += scores[i] * v
				}
			}
			variance = normalize(next)
			moved := 1 - math.Abs(dot(next, axis))
			copy(axis, next)
			if moved < 1e-12 || variance == 0 {
				break
			}
		}
		// The sign is arbitrary; make the largest value positive.
		top := 0
		for i, v := range axis {
			if math.Abs(v) > math.Abs(axis[top]) {
				top = i
			}
		}
		if axis[top] < 0 {
			for i := range axis {
				axis[i] = -axis[i]
			}
		}
		for i := range n {
			row := rows[i*d : (i+1)*d]
			s := dot(row, axis)
			points.Data()[i*components+c] = float32(s)
			for k := range row {
				row[k] -= s * axis[k]
			}
		}
		if total > 0 {
			variance /= total
		}
		share = append(share, variance)
	}
	return points, share, nil
}

func dot(a, b []float64) float64 {
	var s float64
	for i, v := range a {
		s += v * b[i]
	}
	return s
}

// normalize gives v the length 1 and returns its former length.
func normalize(v []float64) float64 {
	length := math.Sqrt(dot(v, v))
	if length > 0 {
		for i := range v {
			v[i] /= length
		}
	}
	return length
}

// TSNEConfig controls TSNE. The zero value of every field selects its default.
type TSNEConfig struct {
	// Perplexity is about the number of neighbors that belong together. Default
	// 30, less for few rows.
	Perplexity float64
	// Iterations is the number of steps. Default 500.
	Iterations int
	// Rand is the source of the start positions. Nil uses a randomly seeded
	// source.
	Rand *rand.Rand
}

// TSNE arranges rows on a map [n, 2] so that similar ones are neighbors, even if
// they form complicated shapes. Groups on the map are real; distances between
// groups and their sizes mean little. The time grows with the square of the
// number of rows: up to about 2,000 are practical. For rows of more than 50
// values, apply PCA first.
func TSNE(ctx context.Context, x *tensor.Tensor, cfg TSNEConfig) (*tensor.Tensor, error) {
	n, d, err := table(x)
	if err != nil {
		return nil, err
	}
	if n < 4 {
		return nil, fmt.Errorf("explain: TSNE needs at least 4 rows, got %d", n)
	}
	if cfg.Perplexity <= 0 {
		cfg.Perplexity = 30
	}
	cfg.Perplexity = min(cfg.Perplexity, float64(n-1)/3)
	if cfg.Iterations <= 0 {
		cfg.Iterations = 500
	}
	if cfg.Rand == nil {
		cfg.Rand = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	p := neighbors(x.Data(), n, d, cfg.Perplexity)
	y, speed, gain, force := make([]float64, 2*n), make([]float64, 2*n), make([]float64, 2*n), make([]float64, 2*n)
	for i := range y {
		y[i], gain[i] = cfg.Rand.NormFloat64()*1e-4, 1
	}
	q := make([]float64, n*n)
	rate := max(float64(n)/12, 50)
	for step := range cfg.Iterations {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		var total float64
		for i := range n {
			for j := range i {
				a, b := y[2*i]-y[2*j], y[2*i+1]-y[2*j+1]
				q[i*n+j] = 1 / (1 + a*a + b*b)
				total += 2 * q[i*n+j]
			}
		}
		// Exaggerated attraction first forms the groups.
		pull, momentum := 1.0, 0.8
		if step < cfg.Iterations/4 {
			pull, momentum = 12, 0.5
		}
		clear(force)
		for i := range n {
			for j := range i {
				w := q[i*n+j]
				f := 4 * (pull*p[i*n+j] - w/total) * w
				a, b := f*(y[2*i]-y[2*j]), f*(y[2*i+1]-y[2*j+1])
				force[2*i] += a
				force[2*i+1] += b
				force[2*j] -= a
				force[2*j+1] -= b
			}
		}
		for i, f := range force {
			if (f > 0) == (speed[i] > 0) {
				gain[i] = max(gain[i]*0.8, 0.01)
			} else {
				gain[i] += 0.2
			}
			speed[i] = momentum*speed[i] - rate*gain[i]*f
			y[i] += speed[i]
		}
	}
	out, err := tensor.New(n, 2)
	if err != nil {
		return nil, err
	}
	var mean [2]float64
	for i, v := range y {
		mean[i%2] += v / float64(n)
	}
	for i, v := range y {
		out.Data()[i] = float32(v - mean[i%2])
	}
	return out, nil
}

// neighbors returns the probabilities that two rows are neighbors. The width of
// the bell curve of every row is chosen so that it has as many neighbors as the
// perplexity says.
func neighbors(x []float32, n, d int, perplexity float64) []float64 {
	p, squared, row := make([]float64, n*n), make([]float64, n*n), make([]float64, n)
	for i := range n {
		for j := range i {
			var s float64
			for k := range d {
				v := float64(x[i*d+k]) - float64(x[j*d+k])
				s += v * v
			}
			squared[i*n+j], squared[j*n+i] = s, s
		}
	}
	want := math.Log(perplexity)
	for i := range n {
		dist := squared[i*n : (i+1)*n]
		nearest := math.Inf(1)
		for j, s := range dist {
			if j != i {
				nearest = min(nearest, s)
			}
		}
		low, high, width := 0.0, math.Inf(1), 1.0
		for range 100 {
			var sum, weighted float64
			for j, s := range dist {
				row[j] = 0
				if j != i {
					row[j] = math.Exp(-(s - nearest) * width)
					sum, weighted = sum+row[j], weighted+(s-nearest)*row[j]
				}
			}
			entropy := math.Log(sum) + width*weighted/sum
			for j := range row {
				row[j] /= sum
			}
			if math.Abs(entropy-want) < 1e-5 {
				break
			}
			if entropy > want {
				low = width
				if math.IsInf(high, 1) {
					width *= 2
				} else {
					width = (low + high) / 2
				}
			} else {
				high = width
				width = (low + high) / 2
			}
		}
		for j, v := range row {
			p[i*n+j] += v / float64(2*n)
			p[j*n+i] += v / float64(2*n)
		}
	}
	return p
}

// Match is a result of Index.Search.
type Match struct {
	// Row is the number of the row in the index.
	Row int
	// Similarity is the cosine of the angle between the rows: 1 for the same
	// direction, 0 for nothing in common.
	Similarity float64
}

// Index finds similar rows, for example the features of images. It compares with
// every row, which is fast enough for a few 100,000. It is safe for concurrent
// use.
type Index struct {
	rows []float32 // of length 1
	size int
}

// NewIndex returns an index of the rows of x.
func NewIndex(x *tensor.Tensor) (*Index, error) {
	if x == nil || x.Dims() != 2 {
		return nil, fmt.Errorf("explain: an index needs rows, got %v", x)
	}
	i := &Index{rows: slices.Clone(x.Data()), size: x.Dim(1)}
	for o := 0; o < len(i.rows); o += i.size {
		unit(i.rows[o : o+i.size])
	}
	return i, nil
}

func unit(row []float32) {
	var s float64
	for _, v := range row {
		s += float64(v) * float64(v)
	}
	if s > 0 {
		f := float32(1 / math.Sqrt(s))
		for i := range row {
			row[i] *= f
		}
	}
}

// Search returns the n most similar rows, the best first.
func (i *Index) Search(row []float32, n int) ([]Match, error) {
	if len(row) != i.size {
		return nil, fmt.Errorf("explain: got %d values, the rows of the index have %d", len(row), i.size)
	}
	row = slices.Clone(row)
	unit(row)
	all := make([]Match, len(i.rows)/i.size)
	for k := range all {
		var s float32
		for j, v := range i.rows[k*i.size : (k+1)*i.size] {
			s += v * row[j]
		}
		all[k] = Match{k, float64(s)}
	}
	slices.SortStableFunc(all, func(a, b Match) int {
		switch {
		case a.Similarity > b.Similarity:
			return -1
		case a.Similarity < b.Similarity:
			return 1
		}
		return 0
	})
	return all[:max(min(n, len(all)), 0)], nil
}
