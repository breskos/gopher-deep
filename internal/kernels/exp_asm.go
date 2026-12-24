//go:build (arm64 || amd64) && !purego

package kernels

//go:noescape
func exp16(y, x *float32, blocks int)

// exps computes y = exp(x). Both may be the same.
func exps(y, x []float32) {
	y = y[:len(x)]
	if !vector {
		for i, v := range x {
			y[i] = exp32(v)
		}
		return
	}
	n := len(x) &^ 15
	if n > 0 {
		exp16(&y[0], &x[0], n/16)
	}
	if n < len(x) {
		var rest [16]float32
		copy(rest[:], x[n:])
		exp16(&rest[0], &rest[0], 1)
		copy(y[n:], rest[:])
	}
}
