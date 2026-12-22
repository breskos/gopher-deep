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

// Dot returns the dot product of a and b[:len(a)]. Eight independent
// accumulators let the CPU overlap the multiply-adds.
func Dot[T Float](a, b []T) T {
	b = b[:len(a)]
	var s0, s1, s2, s3, s4, s5, s6, s7 T
	i := 0
	for ; i+8 <= len(a); i += 8 {
		x, y := a[i:i+8:i+8], b[i:i+8:i+8]
		s0 += x[0] * y[0]
		s1 += x[1] * y[1]
		s2 += x[2] * y[2]
		s3 += x[3] * y[3]
		s4 += x[4] * y[4]
		s5 += x[5] * y[5]
		s6 += x[6] * y[6]
		s7 += x[7] * y[7]
	}
	for ; i < len(a); i++ {
		s0 += a[i] * b[i]
	}
	return ((s0 + s1) + (s2 + s3)) + ((s4 + s5) + (s6 + s7))
}

// Axpy computes y += alpha·x for y[:len(x)].
func Axpy[T Float](alpha T, x, y []T) {
	y = y[:len(x)]
	for i, v := range x {
		y[i] += alpha * v
	}
}

// MatMulT computes c += a·bᵀ, where a is m×k, b is n×k and c is m×n. Every
// value is a dot product of two contiguous rows, so all matrix products of
// the library are brought into this form.
func MatMulT[T Float](c, a, b []T, m, n, k int) {
	for i := range m {
		ai, ci := a[i*k:(i+1)*k], c[i*n:(i+1)*n]
		for j := range ci {
			ci[j] += Dot(ai, b[j*k:(j+1)*k])
		}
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
func Linear[T Float](y, x, w, b []T, m, in, out int) {
	clear(y)
	MatMulT(y, x, w, m, out, in)
	if b != nil {
		for i := range m {
			for j, v := range b[:out] {
				y[i*out+j] += v
			}
		}
	}
}

// LinearGrad adds the gradients of Linear to gx, gw and gb. Each of them may
// be nil if it is not needed.
func LinearGrad[T Float](gx, gw, gb, gy, x, w []T, m, in, out int) {
	if gx != nil { // gx += gy·w
		wt := make([]T, in*out)
		Transpose(wt, w, out, in)
		MatMulT(gx, gy, wt, m, in, out)
	}
	if gw != nil { // gw += gyᵀ·x
		if m == 1 {
			for j := range out {
				Axpy(gy[j], x[:in], gw[j*in:])
			}
		} else {
			gyt, xt := make([]T, m*out), make([]T, m*in)
			Transpose(gyt, gy, m, out)
			Transpose(xt, x, m, in)
			MatMulT(gw, gyt, xt, out, in, m)
		}
	}
	if gb != nil {
		for i := range m {
			Axpy(1, gy[i*out:(i+1)*out], gb)
		}
	}
}

// MatMul computes y = a·b, where a is m×k, b is k×n and y is m×n.
func MatMul[T Float](y, a, b []T, m, k, n int) {
	clear(y)
	bt := make([]T, k*n)
	Transpose(bt, b, k, n)
	MatMulT(y, a, bt, m, n, k)
}

// MatMulGrad adds the gradients of MatMul to ga and gb. Both may be nil.
func MatMulGrad[T Float](ga, gb, gy, a, b []T, m, k, n int) {
	if ga != nil { // ga += gy·bᵀ
		MatMulT(ga, gy, b, m, k, n)
	}
	if gb != nil { // gb += aᵀ·gy
		at, gyt := make([]T, m*k), make([]T, m*n)
		Transpose(at, a, m, k)
		Transpose(gyt, gy, m, n)
		MatMulT(gb, at, gyt, k, n, m)
	}
}
