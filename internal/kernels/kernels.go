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

// Linear computes y = x·wᵀ + b for m samples, where x is m×in, w is out×in and
// y is m×out. b may be nil.
func Linear[T Float](run Workers, y, x, w, b []T, m, in, out int) {
	if run.Serial(m, in*out) {
		linear(y, x, w, b, m, in, out)
		return
	}
	run.Do(m, in*out, func(lo, hi int) {
		linear(y[lo*out:hi*out], x[lo*in:hi*in], w, b, hi-lo, in, out)
	})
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
		gyT := scratch[:m*out]
		Transpose(gyT, gy, m, out)
		run.Do(out, m*in, func(lo, hi int) {
			MatMul(gw[lo*in:hi*in], gyT[lo*m:hi*m], x, hi-lo, m, in)
		})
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
		aT := scratch[:m*k]
		Transpose(aT, a, m, k)
		run.Do(k, m*n, func(lo, hi int) {
			MatMul(gb[lo*n:hi*n], aT[lo*m:hi*m], gy, hi-lo, m, n)
		})
	}
}
