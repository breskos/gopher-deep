//go:build !purego && !darwin

package kernels

// smeVectors returns 0: the matrix extension is used on macOS only, where the length of its
// vectors and the handling of signals are known.
func smeVectors() int { return 0 }

var smeQuiet = func() (uint32, bool) { return 0, false }

func smeLoud(uint32) {}
