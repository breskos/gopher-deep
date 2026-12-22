//go:build goexperiment.simd && go1.27

package kernels

import "simd"

// SIMD reports whether the vector kernels are part of this build.
const SIMD = true

// matMul32 is MatMul with vector instructions. It computes tiles of four rows
// and two vectors; columns that do not fill a vector are computed one by one.
func matMul32(c, a, b []float32, m, k, n int) {
	a, b, c = a[:m*k], b[:k*n], c[:m*n]
	var v simd.Float32s
	w := v.Len()
	i := 0
	for ; i+4 <= m; i += 4 {
		a0, a1, a2, a3 := a[i*k:(i+1)*k], a[(i+1)*k:(i+2)*k], a[(i+2)*k:(i+3)*k], a[(i+3)*k:(i+4)*k]
		c0, c1, c2, c3 := c[i*n:(i+1)*n], c[(i+1)*n:(i+2)*n], c[(i+2)*n:(i+3)*n], c[(i+3)*n:(i+4)*n]
		j := 0
		for ; j+2*w <= n; j += 2 * w {
			panel4x2(c0[j:], c1[j:], c2[j:], c3[j:], a0, a1, a2, a3, b[j:], n)
		}
		for ; j+w <= n; j += w {
			panel1x1(c0[j:], a0, b[j:], n)
			panel1x1(c1[j:], a1, b[j:], n)
			panel1x1(c2[j:], a2, b[j:], n)
			panel1x1(c3[j:], a3, b[j:], n)
		}
		for ; j < n; j++ {
			c0[j] += column(a0, b[j:], n)
			c1[j] += column(a1, b[j:], n)
			c2[j] += column(a2, b[j:], n)
			c3[j] += column(a3, b[j:], n)
		}
	}
	for ; i < m; i++ {
		ai, ci := a[i*k:(i+1)*k], c[i*n:(i+1)*n]
		j := 0
		for ; j+w <= n; j += w {
			panel1x1(ci[j:], ai, b[j:], n)
		}
		for ; j < n; j++ {
			ci[j] += column(ai, b[j:], n)
		}
	}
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
