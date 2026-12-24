//go:build !purego

package kernels

// vector reports whether the kernels in assembly can be used.
var vector = hasAVX2()

// dotRows is the number of rows that dotsMx4 computes together.
const dotRows = 2

// sameRounding is true if Go rounds sums of products once, like the vector
// instructions.
const sameRounding = false

func dotsMx4(c *float32, cs int, a *float32, as int, b *float32, bs int, k int) {
	dots2x4(c, cs, a, as, b, bs, k)
}

// hasAVX2 asks the processor for AVX2 and FMA, and the operating system
// whether it saves the vector registers.
func hasAVX2() bool {
	const fma, osxsave, avx, avx2, saved = 1 << 12, 1 << 27, 1 << 28, 1 << 5, 2 | 4
	if leaves, _, _, _ := cpuid(0, 0); leaves < 7 {
		return false
	}
	_, _, c, _ := cpuid(1, 0)
	if c&fma == 0 || c&osxsave == 0 || c&avx == 0 || xgetbv()&saved != saved {
		return false
	}
	_, b, _, _ := cpuid(7, 0)
	return b&avx2 != 0
}

func cpuid(leaf, sub uint32) (a, b, c, d uint32)

func xgetbv() uint32

//go:noescape
func tile4x16(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)

//go:noescape
func tile1x16(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)

//go:noescape
func dots2x4(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)

//go:noescape
func dots1x4(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)

//go:noescape
func axpy(alpha float32, x, y *float32, n int)

//go:noescape
func window16(y, x *float32, xs int, w *float32, size, blocks int)
