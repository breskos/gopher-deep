package gpu

import (
	"errors"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/internal/device"
)

// TestOpen opens the fastest card as programs do.
func TestOpen(t *testing.T) {
	c, err := Open()
	if errors.Is(err, ErrNoCard) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	if c.Name() == "" {
		t.Error("no name")
	}
	c.Close()
}

// TestScratchFailures lets kernels run out of memory for the work they need besides their
// memories.
func TestScratchFailures(t *testing.T) {
	c := card(t)
	for _, k := range []call{
		{kernel: device.MatMul, sizes: []int{16, 12, 12}, ints: []int{1, 4, 3, 4, 0, 0, 0}},
		{kernel: device.MatMul, sizes: []int{16, 16, 12}, ints: []int{1, 4, 4, 3, 0, 0, 0}},
		{kernel: device.Conv, sizes: []int{36, 64, 9, 0}, ints: []int{1, 1, 8, 8, 1, 3, 1, 0, 1, 0}},
		{kernel: device.ConvWeights, sizes: []int{9, 198 * 6, 200 * 8}, ints: []int{1, 1, 200, 8, 1, 3, 1, 0, 1, 0}},
		{kernel: device.SumOuter, sizes: []int{4, 400}, ints: []int{0}, floats: []float32{1}},
	} {
		m := make([]device.Memory, len(k.sizes))
		for i, n := range k.sizes {
			if n > 0 {
				var err error
				if m[i], err = c.Alloc(n); err != nil {
					t.Fatal(err)
				}
			}
		}
		largest := c.largest
		c.largest = 4
		clear(c.free)
		err := c.Run(device.Call{Kernel: k.kernel, Memory: m, Ints: k.ints, Floats: k.floats})
		c.largest = largest
		if !errors.Is(err, ErrMemory) {
			t.Errorf("kernel %d %v: %v", k.kernel, k.ints, err)
		}
	}
	if _, err := c.layout(strings.Repeat("w", 64)); err == nil {
		t.Error("64 memories in one kernel")
	}
}
