package kernels

// Two matrix products cover the whole library:
//
//	MatMulT: c += a·bᵀ, dot products of long rows
//	MatMul:  c += a·b,  many short sums side by side
//
// Both have a version for float32 with vector instructions: in assembly for
// arm64 and amd64, and with package simd in other builds with
// GOEXPERIMENT=simd. The build tag purego leaves out the assembly.
//
// In both, a value depends only on its own row of a, not on the other rows.
// Splitting the rows of a among several goroutines, or adding samples to a
// batch, therefore does not change a single bit of the result.

// blockK is the number of steps along k that are added up before the sum goes
// to c. The part of b that a tile needs then stays in the fastest cache.
const blockK = 256

// worthPacking reports whether it pays to copy the columns of b that a tile
// needs into one piece of memory: b does not fit in the fastest cache, and
// enough rows of a use the copy.
func worthPacking(m, k, n int) bool { return m >= 16 && min(k, blockK)*n > 1<<16 }

// asFloat32 returns the slices as []float32 if that is their type.
func asFloat32[T Float](c, a, b []T) (c32, a32, b32 []float32, ok bool) {
	if c32, ok = any(c).([]float32); ok {
		a32, _ = any(a).([]float32)
		b32, _ = any(b).([]float32)
	}
	return c32, a32, b32, ok
}

// MatMulT computes c += a·bᵀ, where a is m×k, b is n×k and c is m×n.
func MatMulT[T Float](c, a, b []T, m, n, k int) {
	if vector {
		if c, a, b, ok := asFloat32(c, a, b); ok && matMulT32(c, a, b, m, n, k) {
			return
		}
	}
	a, b, c = a[:m*k], b[:n*k], c[:m*n]
	i := 0
	for ; i+4 <= m; i += 4 {
		a0, a1, a2, a3 := a[i*k:(i+1)*k], a[(i+1)*k:(i+2)*k], a[(i+2)*k:(i+3)*k], a[(i+3)*k:(i+4)*k]
		c0, c1, c2, c3 := c[i*n:(i+1)*n], c[(i+1)*n:(i+2)*n], c[(i+2)*n:(i+3)*n], c[(i+3)*n:(i+4)*n]
		j := 0
		for ; j+4 <= n; j += 4 {
			tile4x4(c0[j:j+4], c1[j:j+4], c2[j:j+4], c3[j:j+4], a0, a1, a2, a3,
				b[j*k:(j+1)*k], b[(j+1)*k:(j+2)*k], b[(j+2)*k:(j+3)*k], b[(j+3)*k:(j+4)*k])
		}
		for ; j < n; j++ {
			bj := b[j*k : (j+1)*k]
			c0[j] += dot(a0, bj)
			c1[j] += dot(a1, bj)
			c2[j] += dot(a2, bj)
			c3[j] += dot(a3, bj)
		}
	}
	for ; i < m; i++ {
		ai, ci := a[i*k:(i+1)*k], c[i*n:(i+1)*n]
		j := 0
		for ; j+4 <= n; j += 4 {
			tile1x4(ci[j:j+4], ai, b[j*k:(j+1)*k], b[(j+1)*k:(j+2)*k], b[(j+2)*k:(j+3)*k], b[(j+3)*k:(j+4)*k])
		}
		for ; j < n; j++ {
			ci[j] += dot(ai, b[j*k:(j+1)*k])
		}
	}
}

// fewRowsT computes c += a·bᵀ for one row a of k values and n rows of b, as MatMulT does for
// a few rows: with vector instructions, but without the matrix unit.
func fewRowsT[T Float](c, a, b []T, n, k int) {
	if vector {
		if c, a, b, ok := asFloat32(c, a, b); ok && fewRowsT32(c, a, b, 1, n, k) {
			return
		}
	}
	MatMulT(c, a, b, 1, n, k)
}

// shapedMatMulT is MatMulT for a number of rows that the shape of a problem fixes, never the
// division among workers: below four rows, such as one new token, it keeps away from the
// matrix unit, which fills every block up to 16 rows and is slow to start.
func shapedMatMulT[T Float](c, a, b []T, m, n, k int) {
	if m >= 4 {
		MatMulT(c, a, b, m, n, k)
		return
	}
	for r := range m {
		fewRowsT(c[r*n:(r+1)*n], a[r*k:(r+1)*k], b, n, k)
	}
}

// shapedMatMul is MatMul as shapedMatMulT is MatMulT.
func shapedMatMul[T Float](c, a, b []T, m, k, n int) {
	if m >= 4 {
		MatMul(c, a, b, m, k, n)
		return
	}
	for r := range m {
		cr := c[r*n : (r+1)*n]
		for p := range k {
			Axpy(a[r*k+p], b[p*n:(p+1)*n], cr)
		}
	}
}

// dot adds the products in order, like the tiles, so all give the same bits.
func dot[T Float](a, b []T) T {
	b = b[:len(a)]
	var s T
	for i, x := range a {
		s += x * b[i]
	}
	return s
}

// tile1x4 adds the dot products of a0 with four rows to c0.
func tile1x4[T Float](c0, a0, b0, b1, b2, b3 []T) {
	k := len(a0)
	b0, b1, b2, b3 = b0[:k], b1[:k], b2[:k], b3[:k]
	var s0, s1, s2, s3 T
	for i, x := range a0 {
		s0 += x * b0[i]
		s1 += x * b1[i]
		s2 += x * b2[i]
		s3 += x * b3[i]
	}
	c0[0] += s0
	c0[1] += s1
	c0[2] += s2
	c0[3] += s3
}

// tile4x4 adds the dot products of four rows with four others. Sixteen
// independent sums keep all multiply-add units of the CPU busy, and every
// loaded value is used four times.
func tile4x4[T Float](c0, c1, c2, c3, a0, a1, a2, a3, b0, b1, b2, b3 []T) {
	k := len(a0)
	a1, a2, a3 = a1[:k], a2[:k], a3[:k]
	b0, b1, b2, b3 = b0[:k], b1[:k], b2[:k], b3[:k]
	var s00, s01, s02, s03 T
	var s10, s11, s12, s13 T
	var s20, s21, s22, s23 T
	var s30, s31, s32, s33 T
	for i, x0 := range a0 {
		x1, x2, x3 := a1[i], a2[i], a3[i]
		y0 := b0[i]
		s00 += x0 * y0
		s10 += x1 * y0
		s20 += x2 * y0
		s30 += x3 * y0
		y1 := b1[i]
		s01 += x0 * y1
		s11 += x1 * y1
		s21 += x2 * y1
		s31 += x3 * y1
		y2 := b2[i]
		s02 += x0 * y2
		s12 += x1 * y2
		s22 += x2 * y2
		s32 += x3 * y2
		y3 := b3[i]
		s03 += x0 * y3
		s13 += x1 * y3
		s23 += x2 * y3
		s33 += x3 * y3
	}
	c0[0] += s00
	c0[1] += s01
	c0[2] += s02
	c0[3] += s03
	c1[0] += s10
	c1[1] += s11
	c1[2] += s12
	c1[3] += s13
	c2[0] += s20
	c2[1] += s21
	c2[2] += s22
	c2[3] += s23
	c3[0] += s30
	c3[1] += s31
	c3[2] += s32
	c3[3] += s33
}

// MatMul computes c += a·b, where a is m×k, b is k×n and c is m×n.
func MatMul[T Float](c, a, b []T, m, k, n int) {
	if vector {
		if c, a, b, ok := asFloat32(c, a, b); ok && matMul32(c, a, b, m, k, n) {
			return
		}
	}
	a, b, c = a[:m*k], b[:k*n], c[:m*n]
	for p := 0; p < k; p += blockK {
		matMulBlock(c, a, b[p*n:], m, k, n, p, min(p+blockK, k))
	}
}

// matMulBlock adds the products of the columns from to to of a. b starts with
// row from.
func matMulBlock[T Float](c, a, b []T, m, k, n, from, to int) {
	var packed []T
	pack := worthPacking(m, k, n)
	if pack {
		packed = make([]T, 4*blockK) // stays on the stack
	}
	j := 0
	for ; j+4 <= n; j += 4 {
		cols, stride := b[j:], n
		if pack {
			for p := range to - from {
				*(*[4]T)(packed[4*p:]) = [4]T(b[p*n+j:])
			}
			cols, stride = packed[:4*(to-from)], 4
		}
		i := 0
		for ; i+4 <= m; i += 4 {
			panel4x4(c[i*n+j:][:4], c[(i+1)*n+j:][:4], c[(i+2)*n+j:][:4], c[(i+3)*n+j:][:4],
				a[i*k+from:i*k+to], a[(i+1)*k+from:(i+1)*k+to], a[(i+2)*k+from:(i+2)*k+to], a[(i+3)*k+from:(i+3)*k+to], cols, stride)
		}
		for ; i < m; i++ {
			panel1x4(c[i*n+j:][:4], a[i*k+from:i*k+to], cols, stride)
		}
	}
	for ; j < n; j++ {
		for i := range m {
			c[i*n+j] += column(a[i*k+from:i*k+to], b[j:], n)
		}
	}
}

// column adds the products of a with every stride-th value of b.
func column[T Float](a, b []T, stride int) T {
	var s T
	o := 0
	for _, x := range a {
		s += x * b[o]
		o += stride
	}
	return s
}

func panel1x4[T Float](c0, a0, b []T, stride int) {
	var s0, s1, s2, s3 T
	o := 0
	for _, x := range a0 {
		y := b[o : o+4 : o+4]
		s0 += x * y[0]
		s1 += x * y[1]
		s2 += x * y[2]
		s3 += x * y[3]
		o += stride
	}
	c0[0] += s0
	c0[1] += s1
	c0[2] += s2
	c0[3] += s3
}

func panel4x4[T Float](c0, c1, c2, c3, a0, a1, a2, a3, b []T, stride int) {
	k := len(a0)
	a1, a2, a3 = a1[:k], a2[:k], a3[:k]
	var s00, s01, s02, s03, s10, s11, s12, s13 T
	var s20, s21, s22, s23, s30, s31, s32, s33 T
	o := 0
	for i, x0 := range a0 {
		x1, x2, x3 := a1[i], a2[i], a3[i]
		y := b[o : o+4 : o+4]
		y0, y1, y2, y3 := y[0], y[1], y[2], y[3]
		s00 += x0 * y0
		s10 += x1 * y0
		s20 += x2 * y0
		s30 += x3 * y0
		s01 += x0 * y1
		s11 += x1 * y1
		s21 += x2 * y1
		s31 += x3 * y1
		s02 += x0 * y2
		s12 += x1 * y2
		s22 += x2 * y2
		s32 += x3 * y2
		s03 += x0 * y3
		s13 += x1 * y3
		s23 += x2 * y3
		s33 += x3 * y3
		o += stride
	}
	c0[0] += s00
	c0[1] += s01
	c0[2] += s02
	c0[3] += s03
	c1[0] += s10
	c1[1] += s11
	c1[2] += s12
	c1[3] += s13
	c2[0] += s20
	c2[1] += s21
	c2[2] += s22
	c2[3] += s23
	c3[0] += s30
	c3[1] += s31
	c3[2] += s32
	c3[3] += s33
}
