// Package kernels holds the numeric functions behind the operations of
// package grad: a forward function and its gradient for each.
//
// The functions are generic. The library runs them in float32; tests run them
// in float64, where numerical gradient checks are precise.
//
// Conventions: gradient functions add to the gradients of their inputs, so a
// value used twice collects both parts. Slices must have the documented
// lengths; callers check shapes.
package kernels

// Float is the constraint of all kernels.
type Float interface{ ~float32 | ~float64 }

// Axpy computes y += alpha·x for y[:len(x)].
func Axpy[T Float](alpha T, x, y []T) {
	y = y[:len(x)]
	if vector && len(x) > 0 {
		if x, ok := any(x).([]float32); ok {
			if y, ok := any(y).([]float32); ok && axpy32(float32(alpha), x, y) {
				return
			}
		}
	}
	i := 0
	for ; i+4 <= len(x); i += 4 {
		u, v := x[i:i+4:i+4], y[i:i+4:i+4]
		v[0] += alpha * u[0]
		v[1] += alpha * u[1]
		v[2] += alpha * u[2]
		v[3] += alpha * u[3]
	}
	for ; i < len(x); i++ {
		y[i] += alpha * x[i]
	}
}

// Transpose writes the transpose of the m×n matrix a to the n×m matrix t. It
// works in blocks, which keeps large matrices in the cache.
func Transpose[T Float](t, a []T, m, n int) {
	const block = 16
	for ii := 0; ii < m; ii += block {
		for jj := 0; jj < n; jj += block {
			for i := ii; i < min(ii+block, m); i++ {
				row := a[i*n : (i+1)*n]
				for j := jj; j < min(jj+block, n); j++ {
					t[j*m+i] = row[j]
				}
			}
		}
	}
}

// MatMulTA adds aᵀ·b to c, where a is k×m, b is k×n and c is m×n. scratch holds m·k
// values for the turned a, which the matrix extension does not need.
func MatMulTA[T Float](c, a, b, scratch []T, m, k, n int) {
	turnedProduct(Workers(1), c, a, b, scratch, m, k, n)
}

// turnedProduct is MatMulTA with workers, which divide the rows of c.
func turnedProduct[T Float](run Workers, c, a, b, scratch []T, m, k, n int) {
	if c32, a32, b32, ok := asFloat32(c, a, b); ok && smeWorth(k, n) {
		run.Do(m, k*n, func(lo, hi int) {
			if !smeMatMul(c32[lo*n:hi*n], a32[lo:], b32, hi-lo, k, n, m, false) {
				for p := range k {
					for r := lo; r < hi; r++ {
						Axpy(a32[p*m+r], b32[p*n:(p+1)*n], c32[r*n:(r+1)*n])
					}
				}
			}
		})
		return
	}
	aT := scratch[:m*k]
	Transpose(aT, a, k, m)
	run.Do(m, k*n, func(lo, hi int) {
		MatMul(c[lo*n:hi*n], aT[lo*k:hi*k], b, hi-lo, k, n)
	})
}

// Linear computes y = x·wᵀ + b for m samples, where x is m×in, w is out×in and
// y is m×out. b may be nil.
func Linear[T Float](run Workers, y, x, w, b []T, m, in, out int) {
	if m < 4 {
		// Few rows, such as one token at a time: the workers divide the outputs. The ranges
		// start at multiples of four, so every value is computed as with one worker.
		if run.Serial(out, m*in) {
			fewLinear(y, x, w, b, m, in, out, 0, out)
			return
		}
		run.Do(out, m*in, func(lo, hi int) { fewLinear(y, x, w, b, m, in, out, lo, hi) })
		return
	}
	if smeWorth(in, out) {
		if m < matrixRows {
			// Too few rows for the matrix unit, which turns all of w for every call: the
			// workers divide the rows with vector instructions. The choice depends on m, in
			// and out only, so every number of workers gives the same bits.
			run.Do(m, in*out, func(lo, hi int) { vectorLinear(y[lo*out:hi*out], x[lo*in:hi*in], w, b, hi-lo, in, out) })
			return
		}
		// The cores share the matrix unit: a few large parts of the rows.
		parts := max(min(int(run), m/matrixRows), 1)
		step := (m/parts + 15) / 16 * 16
		Workers(parts).Each((m+step-1)/step, func(_, i int) {
			lo, hi := i*step, min((i+1)*step, m)
			linear(y[lo*out:hi*out], x[lo*in:hi*in], w, b, hi-lo, in, out)
		})
		return
	}
	if run.Serial(m, in*out) {
		linear(y, x, w, b, m, in, out)
		return
	}
	run.Do(m, in*out, func(lo, hi int) {
		linear(y[lo*out:hi*out], x[lo*in:hi*in], w, b, hi-lo, in, out)
	})
}

// matrixRows is the number of rows from which Linear uses the matrix unit, and the least
// number of rows for each core that shares it.
const matrixRows = 256

// vectorLinear is linear without the matrix unit.
func vectorLinear[T Float](y, x, w, b []T, m, in, out int) {
	clear(y)
	if c, a, wt, ok := asFloat32(y, x, w); !ok || !vectorMatMulT32(c, a, wt, m, out, in) {
		MatMulT(y, x, w, m, out, in)
	}
	if b != nil {
		for i := range m {
			Axpy(1, b[:out], y[i*out:(i+1)*out])
		}
	}
}

// fewLinear computes the outputs lo to hi of Linear for a few rows.
func fewLinear[T Float](y, x, w, b []T, m, in, out, lo, hi int) {
	for r := range m {
		yr := y[r*out+lo : r*out+hi]
		clear(yr)
		fewRowsT(yr, x[r*in:(r+1)*in], w[lo*in:hi*in], hi-lo, in)
		if b != nil {
			Axpy(1, b[lo:hi], yr)
		}
	}
}

func linear[T Float](y, x, w, b []T, m, in, out int) {
	clear(y)
	MatMulT(y, x, w, m, out, in)
	if b != nil {
		for i := range m {
			Axpy(1, b[:out], y[i*out:(i+1)*out])
		}
	}
}

// LinearGrad adds the gradients of Linear to gx, gw and gb. Each of them may
// be nil if it is not needed. scratch holds m·out values.
func LinearGrad[T Float](run Workers, gx, gw, gb, gy, x, w, scratch []T, m, in, out int) {
	if gx != nil { // gx += gy·w
		run.Do(m, in*out, func(lo, hi int) {
			MatMul(gx[lo*in:hi*in], gy[lo*out:hi*out], w, hi-lo, out, in)
		})
	}
	if gw != nil { // gw += gyᵀ·x
		turnedProduct(run, gw, gy, x, scratch, out, m, in)
	}
	if gb != nil {
		for i := range m {
			Axpy(1, gy[i*out:(i+1)*out], gb)
		}
	}
}

// Product computes y = a·b, where a is m×k, b is k×n and y is m×n.
func Product[T Float](run Workers, y, a, b []T, m, k, n int) {
	run.Do(m, k*n, func(lo, hi int) {
		clear(y[lo*n : hi*n])
		MatMul(y[lo*n:hi*n], a[lo*k:hi*k], b, hi-lo, k, n)
	})
}

// ProductGrad adds the gradients of Product to ga and gb. Both may be nil.
// scratch holds m·k values.
func ProductGrad[T Float](run Workers, ga, gb, gy, a, b, scratch []T, m, k, n int) {
	if ga != nil { // ga += gy·bᵀ
		run.Do(m, k*n, func(lo, hi int) {
			MatMulT(ga[lo*k:hi*k], gy[lo*n:hi*n], b, hi-lo, k, n)
		})
	}
	if gb != nil { // gb += aᵀ·gy
		turnedProduct(run, gb, a, gy, scratch, k, m, n)
	}
}
