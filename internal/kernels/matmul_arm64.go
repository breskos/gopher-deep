//go:build !purego

package kernels

// vector reports whether the kernels in assembly can be used.
const vector = true

// dotRows is the number of rows that dotsMx4 computes together.
const dotRows = 4

// sameRounding is true if Go rounds sums of products once, like the vector
// instructions.
const sameRounding = true

func dotsMx4(c *float32, cs int, a *float32, as int, b *float32, bs int, k int) {
	dots4x4(c, cs, a, as, b, bs, k)
}

//go:noescape
func tile4x16(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)

//go:noescape
func tile1x16(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)

//go:noescape
func dots4x4(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)

//go:noescape
func dots1x4(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)

//go:noescape
func axpy(alpha float32, x, y *float32, n int)

//go:noescape
func window16(y, x *float32, xs int, w *float32, size, blocks int)
