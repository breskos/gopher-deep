package device

import (
	"errors"
	"math"
	"slices"
	"testing"
)

// TestReference checks a few results by hand. The tests of package grad compare
// all kernels with the operations on the CPU.
func TestReference(t *testing.T) {
	d := &Reference{Limit: 100}
	if d.Name() == "" {
		t.Error("no name")
	}
	memory := func(x ...float32) Memory {
		t.Helper()
		m, err := d.Alloc(len(x))
		if err != nil {
			t.Fatal(err)
		}
		if err := d.Write(m, x); err != nil {
			t.Fatal(err)
		}
		return m
	}
	a, b := memory(1, 2, 3, 4), memory(5, 6, 7, 8)
	root := float32(math.Sqrt(0.5))
	for name, c := range map[string]struct {
		call Call
		want []float32
	}{
		"product":  {Call{Kernel: MatMul, Memory: []Memory{nil, a, b}, Ints: []int{1, 2, 2, 2, 0, 0, 0}}, []float32{19, 22, 43, 50}},
		"turned":   {Call{Kernel: MatMul, Memory: []Memory{nil, a, b}, Ints: []int{1, 2, 2, 2, 1, 0, 0}}, []float32{26, 30, 38, 44}},
		"sum":      {Call{Kernel: Binary, Memory: []Memory{nil, a, b}, Ints: []int{Add, 0, 1}, Floats: []float32{1}}, []float32{6, 8, 10, 12}},
		"maximum":  {Call{Kernel: MaxPool, Memory: []Memory{nil, a, nil}, Ints: []int{1, 2, 2, 2, 1, 0}}, []float32{4}},
		"moments":  {Call{Kernel: Moments, Memory: []Memory{nil, a}, Ints: []int{2}}, []float32{1.5, 0.25, 3.5, 0.25}},
		"rotation": {Call{Kernel: Rotate, Memory: []Memory{nil, memory(1, 0), memory(root, root)}, Ints: []int{0, 0}}, []float32{root, root}},
	} {
		y, err := d.Alloc(len(c.want))
		if err != nil {
			t.Fatal(err)
		}
		c.call.Memory[0] = y
		if err := d.Run(c.call); err != nil {
			t.Errorf("%s: %v", name, err)
		}
		got := make([]float32, len(c.want))
		if err := d.Read([][]float32{got}, []Memory{y}); err != nil {
			t.Fatal(err)
		}
		if !slices.EqualFunc(got, c.want, func(a, b float32) bool { return math.Abs(float64(a-b)) < 1e-6 }) {
			t.Errorf("%s: %v, want %v", name, got, c.want)
		}
	}
	if _, err := d.Alloc(101); !errors.Is(err, ErrMemory) {
		t.Errorf("too much memory: %v", err)
	}
}
