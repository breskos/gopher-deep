//go:build !purego

package kernels

// blockVector reports whether there are kernels for blocks of weights.
const blockVector = true

func block4x16(y *float32, a *int8, f *float32, w *byte, blocks, planes int) {
	if sdot {
		sdotBlock4x16(y, a, f, w, blocks, planes)
	} else {
		wideBlock4x16(y, a, f, w, blocks, planes)
	}
}

func block1x16(y *float32, a *int8, f *float32, w *byte, blocks, planes, apart int) {
	if sdot {
		sdotBlock1x16(y, a, f, w, blocks, planes, apart)
	} else {
		wideBlock1x16(y, a, f, w, blocks, planes, apart)
	}
}

//go:noescape
func sdotBlock4x16(y *float32, a *int8, f *float32, w *byte, blocks, planes int)

//go:noescape
func sdotBlock1x16(y *float32, a *int8, f *float32, w *byte, blocks, planes, apart int)

//go:noescape
func wideBlock4x16(y *float32, a *int8, f *float32, w *byte, blocks, planes int)

//go:noescape
func wideBlock1x16(y *float32, a *int8, f *float32, w *byte, blocks, planes, apart int)

//go:noescape
func round32(a *int8, f, x *float32, blocks, apart int, unit float32)
