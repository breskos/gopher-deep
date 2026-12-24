//go:build !purego

package kernels

import (
	"runtime"
	"sync"
)

//go:noescape
func smeTile(c *float32, cs int, a *float32, b *float32, bs int, k, rows, cols int)

// sme reports whether the processor has the Scalable Matrix Extension with vectors of 512
// bits, as the M4 of Apple. Its outer products are about three times as fast as the vector
// instructions on every core.
var sme = smeVectors() == 64

// smeBreath is the number of multiply-adds after which smeMatMul lets the signals of its
// thread come, about a tenth of a millisecond.
const smeBreath = 1 << 25

// smePanels holds packed parts of the matrices.
var smePanels = sync.Pool{New: func() any { return new([]float32) }}

// smeWorth reports whether a product with these sizes uses the matrix extension. It depends
// on k and n only, so that every division of the rows among workers computes the same.
func smeWorth(k, n int) bool { return sme && n >= 16 && k >= 8 }

// smeMatMul computes c += a·b like matMul32. If turnA > 0, a has k rows of turnA values,
// whose first m stand for aᵀ; if transposed, b is n×k and stands for bᵀ. It returns false if
// it could not, and then changes nothing.
func smeMatMul(c, a, b []float32, m, k, n, turnA int, transposed bool) bool {
	p := smePanels.Get().(*[]float32)
	defer smePanels.Put(p)
	blocks := (m + 15) / 16
	need := blocks*16*blockK + 64*blockK
	if cap(*p) < need {
		*p = make([]float32, need)
	}
	buf := (*p)[:need]
	// The goroutine stays on its thread, whose signals wait until the end: the operating
	// system does not keep the registers of the extension for a signal handler.
	runtime.LockOSThread()
	defer runtime.UnlockOSThread()
	old, ok := smeQuiet()
	if !ok {
		return false
	}
	defer func() { smeLoud(old) }()
	// Now and then the signals may come, so that the garbage collector and the scheduler
	// wait for a fraction of a millisecond at most.
	work := 0
	breathe := func(n int) {
		if work += n; work >= smeBreath {
			smeLoud(old)
			old, _ = smeQuiet()
			work = 0
		}
	}
	panels, cols := buf[:blocks*16*blockK], buf[blocks*16*blockK:]
	for from := 0; from < k; from += blockK {
		size := min(blockK, k-from)
		// a, 16 rows at a time: column after column.
		for i := range blocks {
			panel := panels[i*16*size : (i+1)*16*size]
			rows := min(16, m-16*i)
			if turnA > 0 {
				for q := range size {
					copy(panel[q*16:q*16+rows], a[(from+q)*turnA+16*i:])
				}
			} else {
				for r := range rows {
					src := a[(16*i+r)*k+from:][:size]
					for q, v := range src {
						panel[q*16+r] = v
					}
				}
			}
			for r := rows; r < 16; r++ {
				for q := range size {
					panel[q*16+r] = 0
				}
			}
		}
		for j := 0; j < n; j += 64 {
			width := min(64, n-j)
			bp, bs := &b[from*n+j], n
			if transposed {
				for q := range size {
					row := cols[q*64 : q*64+width]
					for x := range row {
						row[x] = b[(j+x)*k+from+q]
					}
				}
				bp, bs = &cols[0], 64
			}
			for i := range blocks {
				smeTile(&c[16*i*n+j], n, &panels[i*16*size], bp, bs, size, min(16, m-16*i), width)
			}
			breathe(blocks * 16 * width * size)
		}
	}
	return true
}
