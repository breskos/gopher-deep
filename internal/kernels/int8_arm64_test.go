//go:build !purego

package kernels

import (
	"encoding/binary"
	"testing"
)

// Processors without SDOT compute the same.
func TestWithoutSDOT(t *testing.T) {
	defer func(old bool) { sdot = old }(sdot)
	sdot = false
	TestInt8Sums(t)
}

func TestCapability(t *testing.T) {
	list := func(numbers ...uint64) (b []byte) {
		for _, n := range numbers {
			b = binary.LittleEndian.AppendUint64(b, n)
		}
		return b
	}
	if !capability(list(6, 4096, 16, 1<<20|3, 0, 0)) || capability(list(16, 3)) || capability(list(1<<20, 1<<20)) || capability(nil) {
		t.Error("SDOT is not recognized")
	}
}

// The kernels for blocks without SDOT compute the same.
func TestBlocksWithoutSDOT(t *testing.T) {
	defer func(old bool) { sdot = old }(sdot)
	sdot = false
	TestLinearBlocks(t)
}
