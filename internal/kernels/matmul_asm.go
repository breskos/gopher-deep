//go:build (arm64 || amd64) && !purego

package kernels

import "sync"

// packs holds memory for the columns of b that a tile needs.
var packs = sync.Pool{New: func() any { return new([16 * blockK]float32) }}

// matMul32 is MatMul with vector instructions.
func matMul32(c, a, b []float32, m, k, n int) bool {
	if m == 0 || k == 0 || n == 0 {
		return true
	}
	a, b, c = a[:m*k], b[:k*n], c[:m*n]
	pack := worthPacking(m, k, n)
	var small [16 * 80]float32 // on the stack
	packed := small[:]
	if pack || n%16 != 0 && k > 80 {
		p := packs.Get().(*[16 * blockK]float32)
		defer packs.Put(p)
		packed = p[:]
	}
	for from := 0; from < k; from += blockK {
		size := min(blockK, k-from)
		rows := b[from*n:]
		j := 0
		for ; j+16 <= n; j += 16 {
			cols, stride := &rows[j], n
			if pack {
				for p := range size {
					*(*[16]float32)(packed[16*p:]) = [16]float32(rows[p*n+j:])
				}
				cols, stride = &packed[0], 16
			}
			i := 0
			for ; i+4 <= m; i += 4 {
				tile4x16(&c[i*n+j], n, &a[i*k+from], k, cols, stride, size)
			}
			for ; i < m; i++ {
				tile1x16(&c[i*n+j], n, &a[i*k+from], k, cols, stride, size)
			}
		}
		if j == n {
			continue
		}
		if sameRounding && m < 4 {
			for ; j < n; j++ {
				for i := range m {
					c[i*n+j] += column(a[i*k+from:i*k+from+size], rows[j:], n)
				}
			}
			continue
		}
		// The last columns are computed as part of a full tile.
		for p := range size {
			clear(packed[16*p+copy(packed[16*p:16*p+16], rows[p*n+j:(p+1)*n]) : 16*p+16])
		}
		for i := 0; i < m; i += 4 {
			var t [4 * 16]float32
			if i+4 <= m {
				tile4x16(&t[0], 16, &a[i*k+from], k, &packed[0], 16, size)
			} else {
				for q := i; q < m; q++ {
					tile1x16(&t[(q-i)*16], 16, &a[q*k+from], k, &packed[0], 16, size)
				}
			}
			for q := i; q < min(i+4, m); q++ {
				for x, v := range t[(q-i)*16:][:n-j] {
					c[q*n+j+x] += v
				}
			}
		}
	}
	return true
}

// matMulT32 is MatMulT with vector instructions.
func matMulT32(c, a, b []float32, m, n, k int) bool {
	if m == 0 || k == 0 || n == 0 {
		return true
	}
	a, b, c = a[:m*k], b[:n*k], c[:m*n]
	i := 0
	for ; i+dotRows <= m; i += dotRows {
		j := 0
		for ; j+4 <= n; j += 4 {
			dotsMx4(&c[i*n+j], n, &a[i*k], k, &b[j*k], k, k)
		}
		for ; j < n; j++ {
			var t [dotRows * 4]float32
			dotsMx4(&t[0], 4, &a[i*k], k, &b[j*k], 0, k)
			for q := range dotRows {
				c[(i+q)*n+j] += t[4*q]
			}
		}
	}
	for ; i < m; i++ {
		j := 0
		for ; j+4 <= n; j += 4 {
			dots1x4(&c[i*n+j], n, &a[i*k], k, &b[j*k], k, k)
		}
		for ; j < n; j++ {
			var t [4]float32
			dots1x4(&t[0], 4, &a[i*k], k, &b[j*k], 0, k)
			c[i*n+j] += t[0]
		}
	}
	return true
}

// axpy32 is Axpy with vector instructions. x is not empty.
func axpy32(alpha float32, x, y []float32) bool {
	if sameRounding && len(x) < 8 {
		return false
	}
	axpy(alpha, &x[0], &y[0], len(x))
	return true
}
