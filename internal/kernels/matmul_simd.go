//go:build goexperiment.simd && go1.27 && (purego || !(arm64 || amd64))

package kernels

import (
	"runtime"
	"simd"
	"sync"
)

// vector reports whether the kernels with vector instructions can be used.
const vector = true

// sameRounding is true if the compiler rounds scalar and vector sums of
// products alike, so a row may be computed either way.
const sameRounding = runtime.GOARCH == "arm64"

// packs holds memory for the columns of b that a tile needs.
var packs = sync.Pool{New: func() any { return new([4 * 16 * blockK]float32) }}

// lanes returns the values per vector and the vectors per tile: 32 registers
// of 128 bits hold tiles of four rows and four vectors, wider vectors come
// with fewer free registers.
func lanes() (w, vectors int) {
	w = simd.Float32s{}.Len()
	if w == 4 && runtime.GOARCH == "arm64" {
		return w, 4
	}
	return w, 2
}

// matMul32 is MatMul with vector instructions.
func matMul32(c, a, b []float32, m, k, n int) bool {
	if m == 0 || k == 0 || n == 0 {
		return true
	}
	a, b, c = a[:m*k], b[:k*n], c[:m*n]
	w, vectors := lanes()
	var packed []float32
	if worthPacking(m, k, n) {
		p := packs.Get().(*[4 * 16 * blockK]float32)
		defer packs.Put(p)
		packed = p[:]
	}
	for from := 0; from < k; from += blockK {
		to := min(from+blockK, k)
		rows := b[from*n:]
		j := 0
		for tile := vectors * w; j < n; {
			for tile > w && j+tile > n {
				tile /= 2
			}
			if j+tile > n {
				break
			}
			cols, stride := rows[j:], n
			if packed != nil {
				for p := range to - from {
					copy(packed[p*tile:(p+1)*tile], rows[p*n+j:])
				}
				cols, stride = packed[:(to-from)*tile], tile
			}
			tiles(c[j:], a, cols, m, k, n, from, to, stride, tile/w)
			j += tile
		}
		for ; j < n; j++ {
			for i := range m {
				c[i*n+j] += column(a[i*k+from:i*k+to], rows[j:], n)
			}
		}
	}
	return true
}

// matMulT32 is MatMulT with vector instructions. It turns the rows of b that a
// tile needs into columns. It returns false if plain Go is at least as fast.
// fewRowsT32 is matMulT32; it has no matrix unit to avoid.
func fewRowsT32(c, a, b []float32, m, n, k int) bool { return matMulT32(c, a, b, m, n, k) }

// vectorMatMulT32 is matMulT32; it has no matrix unit to avoid.
func vectorMatMulT32(c, a, b []float32, m, n, k int) bool { return matMulT32(c, a, b, m, n, k) }

func matMulT32(c, a, b []float32, m, n, k int) bool {
	if m == 0 || k == 0 || n == 0 {
		return true
	}
	w, vectors := lanes()
	if sameRounding && m < 4 || n < w {
		return false
	}
	a, b, c = a[:m*k], b[:n*k], c[:m*n]
	p := packs.Get().(*[4 * 16 * blockK]float32)
	defer packs.Put(p)
	for from := 0; from < k; from += blockK {
		to := min(from+blockK, k)
		j := 0
		for tile := vectors * w; j < n; {
			for tile > w && j+tile > n {
				tile /= 2
			}
			if j+tile > n {
				break
			}
			for q := 0; q < tile; q += 4 {
				turn(p[q:], b[(j+q)*k+from:(j+q)*k+to], b[(j+q+1)*k+from:(j+q+1)*k+to],
					b[(j+q+2)*k+from:(j+q+2)*k+to], b[(j+q+3)*k+from:(j+q+3)*k+to], tile)
			}
			tiles(c[j:], a, p[:(to-from)*tile], m, k, n, from, to, tile, tile/w)
			j += tile
		}
		for ; j < n; j++ {
			for i := range m {
				c[i*n+j] += dot(a[i*k+from:i*k+to], b[j*k+from:j*k+to])
			}
		}
	}
	return true
}

// turn writes four rows as columns.
func turn(dst, b0, b1, b2, b3 []float32, stride int) {
	b1, b2, b3 = b1[:len(b0)], b2[:len(b0)], b3[:len(b0)]
	o := 0
	for i, v := range b0 {
		d := dst[o : o+4 : o+4]
		d[0], d[1], d[2], d[3] = v, b1[i], b2[i], b3[i]
		o += stride
	}
}

// tiles computes all rows of c for one, two or four vectors of columns.
func tiles(c, a, b []float32, m, k, n, from, to, stride, vectors int) {
	i := 0
	for ; i+4 <= m; i += 4 {
		c0, c1, c2, c3 := c[i*n:], c[(i+1)*n:], c[(i+2)*n:], c[(i+3)*n:]
		a0, a1, a2, a3 := a[i*k+from:i*k+to], a[(i+1)*k+from:(i+1)*k+to], a[(i+2)*k+from:(i+2)*k+to], a[(i+3)*k+from:(i+3)*k+to]
		switch vectors {
		case 4:
			panel4x4v(c0, c1, c2, c3, a0, a1, a2, a3, b, stride)
		case 2:
			panel4x2(c0, c1, c2, c3, a0, a1, a2, a3, b, stride)
		default:
			panel1x1(c0, a0, b, stride)
			panel1x1(c1, a1, b, stride)
			panel1x1(c2, a2, b, stride)
			panel1x1(c3, a3, b, stride)
		}
	}
	w := simd.Float32s{}.Len()
	for ; i < m; i++ {
		for v := range vectors {
			panel1x1(c[i*n+v*w:], a[i*k+from:i*k+to], b[v*w:], stride)
		}
	}
}

func panel4x4v(c0, c1, c2, c3, a0, a1, a2, a3, b []float32, stride int) {
	var p0, p1, p2, p3, q0, q1, q2, q3, r0, r1, r2, r3, s0, s1, s2, s3 simd.Float32s
	w, k := p0.Len(), len(a0)
	a1, a2, a3 = a1[:k], a2[:k], a3[:k]
	o := 0
	for i, x0 := range a0 {
		row := b[o:]
		y0, y1, y2, y3 := simd.LoadFloat32s(row), simd.LoadFloat32s(row[w:]), simd.LoadFloat32s(row[2*w:]), simd.LoadFloat32s(row[3*w:])
		x := simd.BroadcastFloat32s(x0)
		p0, p1, p2, p3 = x.MulAdd(y0, p0), x.MulAdd(y1, p1), x.MulAdd(y2, p2), x.MulAdd(y3, p3)
		x = simd.BroadcastFloat32s(a1[i])
		q0, q1, q2, q3 = x.MulAdd(y0, q0), x.MulAdd(y1, q1), x.MulAdd(y2, q2), x.MulAdd(y3, q3)
		x = simd.BroadcastFloat32s(a2[i])
		r0, r1, r2, r3 = x.MulAdd(y0, r0), x.MulAdd(y1, r1), x.MulAdd(y2, r2), x.MulAdd(y3, r3)
		x = simd.BroadcastFloat32s(a3[i])
		s0, s1, s2, s3 = x.MulAdd(y0, s0), x.MulAdd(y1, s1), x.MulAdd(y2, s2), x.MulAdd(y3, s3)
		o += stride
	}
	addTo(c0, p0)
	addTo(c0[w:], p1)
	addTo(c0[2*w:], p2)
	addTo(c0[3*w:], p3)
	addTo(c1, q0)
	addTo(c1[w:], q1)
	addTo(c1[2*w:], q2)
	addTo(c1[3*w:], q3)
	addTo(c2, r0)
	addTo(c2[w:], r1)
	addTo(c2[2*w:], r2)
	addTo(c2[3*w:], r3)
	addTo(c3, s0)
	addTo(c3[w:], s1)
	addTo(c3[2*w:], s2)
	addTo(c3[3*w:], s3)
}

func panel4x2(c0, c1, c2, c3, a0, a1, a2, a3, b []float32, stride int) {
	var p0, p1, q0, q1, r0, r1, s0, s1 simd.Float32s
	w, k := p0.Len(), len(a0)
	a1, a2, a3 = a1[:k], a2[:k], a3[:k]
	o := 0
	for i, x0 := range a0 {
		row := b[o:]
		y0, y1 := simd.LoadFloat32s(row), simd.LoadFloat32s(row[w:])
		x := simd.BroadcastFloat32s(x0)
		p0, p1 = x.MulAdd(y0, p0), x.MulAdd(y1, p1)
		x = simd.BroadcastFloat32s(a1[i])
		q0, q1 = x.MulAdd(y0, q0), x.MulAdd(y1, q1)
		x = simd.BroadcastFloat32s(a2[i])
		r0, r1 = x.MulAdd(y0, r0), x.MulAdd(y1, r1)
		x = simd.BroadcastFloat32s(a3[i])
		s0, s1 = x.MulAdd(y0, s0), x.MulAdd(y1, s1)
		o += stride
	}
	addTo(c0, p0)
	addTo(c0[w:], p1)
	addTo(c1, q0)
	addTo(c1[w:], q1)
	addTo(c2, r0)
	addTo(c2[w:], r1)
	addTo(c3, s0)
	addTo(c3[w:], s1)
}

func panel1x1(c, a, b []float32, stride int) {
	var s simd.Float32s
	o := 0
	for _, x := range a {
		s = simd.BroadcastFloat32s(x).MulAdd(simd.LoadFloat32s(b[o:]), s)
		o += stride
	}
	addTo(c, s)
}

func addTo(c []float32, v simd.Float32s) { simd.LoadFloat32s(c).Add(v).Store(c) }

func axpy32(_ float32, _, _ []float32) bool { return false }

// windows is only faster in assembly.
func windows[T Float](Conv, []T, []T, []T, []T) bool { return false }
