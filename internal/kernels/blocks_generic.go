//go:build purego || !(arm64 || amd64)

package kernels

// blockVector reports whether there are kernels for blocks of weights.
const blockVector = false

// blockVector is false and these are never called.
func block4x16(*float32, *int8, *float32, *byte, int, int)      {}
func block1x16(*float32, *int8, *float32, *byte, int, int, int) {}
func round32(*int8, *float32, *float32, int, int, float32)      {}
