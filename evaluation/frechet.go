package evaluation

import (
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/tensor"
)

// Frechet compares two groups of rows [n, values], for example the features of
// real and of generated images: 0 means that mean and spread are the same. It
// judges generated samples as the FID does, but with features of your choice, so
// compare only numbers that were computed with the same ones, for example the
// outputs of a classifier without its last layer. Every group needs more rows than
// values, better ten times as many.
func Frechet(a, b *tensor.Tensor) (float64, error) {
	if a == nil || b == nil || a.Dims() != 2 || b.Dims() != 2 || a.Dim(1) != b.Dim(1) || a.Dim(0) < 2 || b.Dim(0) < 2 {
		return 0, fmt.Errorf("%w: need two groups of rows with as many values, got %v and %v", ErrTargets, a, b)
	}
	n := a.Dim(1)
	ma, ca := spread(a)
	mb, cb := spread(b)
	var sum float64
	for i := range n {
		d := ma[i] - mb[i]
		sum += d*d + ca[i*n+i] + cb[i*n+i]
	}
	if math.IsNaN(sum) || math.IsInf(sum, 0) {
		return 0, fmt.Errorf("%w: the rows are not finite", ErrTargets)
	}
	// The trace of the root of ca·cb is that of root(root(ca)·cb·root(ca)).
	values, axes := symmetric(ca, n)
	root := make([]float64, n*n)
	for k, v := range values {
		v = math.Sqrt(max(v, 0))
		for i := range n {
			for j := range n {
				root[i*n+j] += v * axes[i*n+k] * axes[j*n+k]
			}
		}
	}
	values, _ = symmetric(product(product(root, cb, n), root, n), n)
	for _, v := range values {
		sum -= 2 * math.Sqrt(max(v, 0))
	}
	return max(sum, 0), nil
}

// spread returns the mean and the covariance of rows.
func spread(x *tensor.Tensor) (mean, covariance []float64) {
	rows, n := x.Dim(0), x.Dim(1)
	mean, covariance = make([]float64, n), make([]float64, n*n)
	for i, v := range x.Data() {
		mean[i%n] += float64(v) / float64(rows)
	}
	off := make([]float64, n)
	for r := range rows {
		for i, v := range x.Data()[r*n : (r+1)*n] {
			off[i] = float64(v) - mean[i]
		}
		for i, u := range off {
			for j, v := range off {
				covariance[i*n+j] += u * v / float64(rows-1)
			}
		}
	}
	return mean, covariance
}

func product(a, b []float64, n int) []float64 {
	out := make([]float64, n*n)
	for i := range n {
		for k := range n {
			f := a[i*n+k]
			for j := range n {
				out[i*n+j] += f * b[k*n+j]
			}
		}
	}
	return out
}

// symmetric returns the eigenvalues of a symmetric matrix and its eigenvectors as
// columns. It turns away the values beside the diagonal, one after another
// (Jacobi).
func symmetric(m []float64, n int) (values, axes []float64) {
	a, axes := append([]float64(nil), m...), make([]float64, n*n)
	for i := range n {
		axes[i*n+i] = 1
	}
	for range 100 {
		var off, all float64
		for i, v := range a {
			if all += v * v; i/n != i%n {
				off += v * v
			}
		}
		if off <= 1e-24*all {
			break
		}
		for p := range n {
			for q := p + 1; q < n; q++ {
				if a[p*n+q] == 0 {
					continue
				}
				theta := (a[q*n+q] - a[p*n+p]) / (2 * a[p*n+q])
				t := 1 / (math.Abs(theta) + math.Sqrt(theta*theta+1))
				if theta < 0 {
					t = -t
				}
				c := 1 / math.Sqrt(t*t+1)
				s := t * c
				for k := range n {
					x, y := a[k*n+p], a[k*n+q]
					a[k*n+p], a[k*n+q] = c*x-s*y, s*x+c*y
				}
				for k := range n {
					x, y := a[p*n+k], a[q*n+k]
					a[p*n+k], a[q*n+k] = c*x-s*y, s*x+c*y
				}
				for k := range n {
					x, y := axes[k*n+p], axes[k*n+q]
					axes[k*n+p], axes[k*n+q] = c*x-s*y, s*x+c*y
				}
			}
		}
	}
	values = make([]float64, n)
	for i := range values {
		values[i] = a[i*n+i]
	}
	return values, axes
}
