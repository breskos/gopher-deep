//go:build !purego

package kernels

// smeWorth is false: the matrix extension exists on arm64 only.
func smeWorth(k, n int) bool { return false }

func smeMatMul(c, a, b []float32, m, k, n, turnA int, transposed bool) bool { return false }

// smeQuiet is never needed without the extension.
var smeQuiet = func() (uint32, bool) { return 0, false }
