//go:build !purego

package kernels

// blockVector reports whether there are kernels for blocks of weights.
var blockVector = vector && hasF16C()

// hasF16C asks the processor for conversions of float16.
func hasF16C() bool {
	_, _, c, _ := cpuid(1, 0)
	return c&(1<<29) != 0
}

//go:noescape
func block4x16(y *float32, a *int8, f *float32, w *byte, blocks, planes int)

//go:noescape
func block1x16(y *float32, a *int8, f *float32, w *byte, blocks, planes, apart int)

//go:noescape
func round32(a *int8, f, x *float32, blocks, apart int, unit float32)
