//go:build !purego

package kernels

// int8Vector reports whether there are kernels for integers.
var int8Vector = vector

func int8Tile(c *int32, a *uint8, as int, b *int8, k, rows int) bool {
	if !vector {
		return false
	}
	if rows == 4 {
		dot4x16(c, a, as, b, k)
	} else {
		dot1x16(c, a, as, b, k)
	}
	return true
}

//go:noescape
func dot4x16(c *int32, a *uint8, as int, b *int8, k int)

//go:noescape
func dot1x16(c *int32, a *uint8, as int, b *int8, k int)

//go:noescape
func measure16(x *float32, n int) (low, high float32, odd uint32)

//go:noescape
func round16(dst *uint8, x *float32, n int, inverse, zero float32)

//go:noescape
func finish16(y *float32, c, sums *int32, scales, add *float32, zero int32, size float32)
