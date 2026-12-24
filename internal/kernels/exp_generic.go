//go:build purego || !(arm64 || amd64)

package kernels

// exps computes y = exp(x). Both may be the same.
func exps(y, x []float32) {
	y = y[:len(x)]
	for i, v := range x {
		y[i] = exp32(v)
	}
}
