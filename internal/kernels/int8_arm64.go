//go:build !purego

package kernels

import (
	"encoding/binary"
	"os"
	"runtime"
)

// int8Vector reports whether there are kernels for integers.
const int8Vector = true

// sdot reports whether the processor has the instruction SDOT. Apple's all have it, most
// others since about 2018. The Raspberry Pi has it from version 5.
var sdot = hasSDOT()

func hasSDOT() bool {
	switch runtime.GOOS {
	case "darwin", "ios":
		return true
	case "linux":
		b, _ := os.ReadFile("/proc/self/auxv")
		return capability(b)
	}
	return false
}

// capability looks for SDOT in the list of pairs of numbers that Linux gives to every
// program.
func capability(b []byte) bool {
	const features, asimddp = 16, 1 << 20
	for ; len(b) >= 16; b = b[16:] {
		if binary.LittleEndian.Uint64(b) == features {
			return binary.LittleEndian.Uint64(b[8:])&asimddp != 0
		}
	}
	return false
}

func int8Tile(c *int32, a *uint8, as int, b *int8, k, rows int) bool {
	switch {
	case sdot && rows == 4:
		dot4x16(c, a, as, b, k)
	case sdot:
		dot1x16(c, a, as, b, k)
	case rows == 4:
		wide4x16(c, a, as, b, k)
	default:
		wide1x16(c, a, as, b, k)
	}
	return true
}

//go:noescape
func dot4x16(c *int32, a *uint8, as int, b *int8, k int)

//go:noescape
func dot1x16(c *int32, a *uint8, as int, b *int8, k int)

//go:noescape
func wide4x16(c *int32, a *uint8, as int, b *int8, k int)

//go:noescape
func wide1x16(c *int32, a *uint8, as int, b *int8, k int)

//go:noescape
func measure16(x *float32, n int) (low, high float32, odd uint32)

//go:noescape
func round16(dst *uint8, x *float32, n int, inverse, zero float32)

//go:noescape
func finish16(y *float32, c, sums *int32, scales, add *float32, zero int32, size float32)
