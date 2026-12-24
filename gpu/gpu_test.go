package gpu

import (
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"os"
	"testing"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/gogpu/wgpu"
)

// card opens the graphics card or skips the test. With GOPHER_DEEP_SOFTWARE=1, the
// tests run without a card, in a slow program that behaves like one.
func card(t testing.TB) *Card {
	t.Helper()
	c, err := open(&wgpu.RequestAdapterOptions{ForceFallbackAdapter: os.Getenv("GOPHER_DEEP_SOFTWARE") != ""})
	if errors.Is(err, ErrNoCard) {
		t.Skip(err)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(c.Close)
	return c
}

// call is a run of a kernel with the lengths of its memories. The first one is
// the result.
type call struct {
	kernel device.Kernel
	sizes  []int // 0 for a missing memory
	ints   []int
	floats []float32
	// change makes the inputs valid, for example positive.
	change func(m [][]float32)
}

// calls returns random runs of all kernels.
func calls(rng *rand.Rand) []call {
	some := func(most int) int { return 1 + rng.IntN(most) }
	bit := func() int { return rng.IntN(2) }
	var all []call
	add := func(c call) { all = append(all, c) }

	batch, m, k, n := some(3), some(40), some(40), some(40)
	if bit() == 0 {
		m, k, n = 4*m, 4*k, 4*n
	}
	for turn := range 4 {
		add(call{kernel: device.MatMul, sizes: []int{batch * m * n, batch * m * k, batch * k * n}, ints: []int{batch, m, k, n, turn & 1, turn >> 1, bit()}})
		add(call{kernel: device.MatMul, sizes: []int{batch * m * n, batch * m * k, k * n}, ints: []int{batch, m, k, n, turn & 1, turn >> 1, bit()}})
	}
	for _, groups := range []int{1, 1, some(5)} {
		in, out, size, stride := some(20), some(20), some(5), some(3)
		filters := out * in
		if groups > 1 {
			in, out, filters = groups, groups, groups
		}
		pad, images := rng.IntN(size), some(3)
		h, w := size+rng.IntN(20), size+rng.IntN(20)
		oh, ow := (h+2*pad-size)/stride+1, (w+2*pad-size)/stride+1
		x, y, f := images*in*h*w, images*out*oh*ow, filters*size*size
		ints := func() []int { return []int{images, in, h, w, out, size, stride, pad, groups, bit()} }
		add(call{kernel: device.Conv, sizes: []int{y, x, f, 0}, ints: ints()})
		add(call{kernel: device.Conv, sizes: []int{y, x, f, out}, ints: ints()})
		add(call{kernel: device.ConvBack, sizes: []int{x, y, f}, ints: ints()})
		add(call{kernel: device.ConvWeights, sizes: []int{f, y, x}, ints: ints()})
	}
	size := some(3000)
	positive := func(m [][]float32) {
		for _, x := range m[1:] {
			for i, v := range x {
				x[i] = 0.1 + max(v, -v)
			}
		}
	}
	for f := range device.Unaries {
		c := call{kernel: device.Unary, sizes: []int{size, size}, ints: []int{f, bit()}, floats: []float32{-0.5, 0.7}}
		back := call{kernel: device.UnaryBack, sizes: []int{size, size, size, size}, ints: []int{f, bit()}, floats: c.floats}
		if f == device.Log || f == device.Sqrt {
			c.change, back.change = positive, positive
		}
		add(c)
		add(back)
	}
	for f := range device.Binaries {
		short, every, times := some(30), some(5), some(9)
		n := short * every * times
		c := call{kernel: device.Binary, sizes: []int{n, n, short}, ints: []int{f, bit(), every}, floats: []float32{0.5}}
		if f == device.Div || f == device.DivBack {
			c.change = positive
		}
		add(c)
	}
	many := some(300)
	add(call{kernel: device.SumOuter, sizes: []int{size, size * some(5)}, ints: []int{bit()}, floats: []float32{2}})
	add(call{kernel: device.SumOuter, sizes: []int{many, many * (60 + some(300))}, ints: []int{bit()}, floats: []float32{2}})
	add(call{kernel: device.SumInner, sizes: []int{size, size * some(5)}, ints: []int{bit()}, floats: []float32{2}})
	add(call{kernel: device.Spread, sizes: []int{size * many / 50, size}, ints: []int{bit()}, floats: []float32{2}})
	if last := &all[len(all)-1]; last.sizes[0] < size {
		last.sizes[0] = size
	} else {
		last.sizes[0] = last.sizes[0] / size * size
	}
	d, e, f := some(8), some(8), some(8)
	add(call{kernel: device.Copy, sizes: []int{d*e*f + 3, d*e*f + 2}, ints: []int{1, 3, 2, d, e * f, 1, e, f, d * f, f, 1, d}})
	add(call{kernel: device.Copy, sizes: []int{d * e, d * e}, ints: []int{0, 0, 0, d, e, 1, e, 1, d}})
	rows, values := some(20)*6, some(50)
	for logarithm := range 2 {
		add(call{kernel: device.Softmax, sizes: []int{rows * values, rows * values, 0}, ints: []int{values, logarithm, 0, 0}})
		add(call{kernel: device.SoftmaxBack, sizes: []int{rows * values, rows * values, rows * values}, ints: []int{values, logarithm, bit()}})
	}
	hide := func(m [][]float32) {
		for i := range m[2] {
			m[2][i] = float32(rng.IntN(2))
		}
	}
	add(call{kernel: device.Softmax, sizes: []int{rows * values, rows * values, 0}, ints: []int{values, 0, 3, some(4) - 1}})
	add(call{kernel: device.Softmax, sizes: []int{rows * values, rows * values, 2 * values}, ints: []int{values, 0, 3, some(4) - 1}, change: hide})
	classes := func(m [][]float32) {
		for i := range m[2] {
			m[2][i] = float32(rng.IntN(values+1) - 1)
		}
	}
	add(call{kernel: device.CrossEntropy, sizes: []int{rows, rows * values, rows}, ints: []int{values}, change: classes})
	add(call{kernel: device.CrossEntropyBack, sizes: []int{rows * values, rows * values, rows}, ints: []int{values, bit()}, floats: []float32{0.3}, change: classes})
	per, blocks, times := some(200), some(20), some(3)
	total := per * blocks * times
	variance := func(at int) func(m [][]float32) {
		return func(m [][]float32) {
			for i := 1; i < len(m[at]); i += 2 {
				m[at][i] = 0.1 + max(m[at][i], -m[at][i])
			}
		}
	}
	add(call{kernel: device.Moments, sizes: []int{2 * blocks, per * blocks}, ints: []int{per}})
	add(call{kernel: device.JoinMoments, sizes: []int{2 * blocks, 2 * blocks * times}, change: variance(1)})
	add(call{kernel: device.Norm, sizes: []int{total, total, 2 * blocks, 0, 0}, ints: []int{per, 1}, floats: []float32{1e-5}, change: variance(2)})
	add(call{kernel: device.Norm, sizes: []int{total, total, 2 * blocks, blocks, blocks}, ints: []int{per, per}, floats: []float32{1e-5}, change: variance(2)})
	each := []int{1, per}[bit()] // values per entry of gain
	add(call{kernel: device.NormSums, sizes: []int{2 * blocks * times, total, total, 2 * blocks, 0}, ints: []int{per, per, 1}, floats: []float32{1e-5}, change: variance(3)})
	add(call{kernel: device.NormSums, sizes: []int{2 * blocks * times, total, total, 2 * blocks, some(9)}, ints: []int{per, per, each}, floats: []float32{1e-5}, change: variance(3)})
	for share := range 2 {
		add(call{kernel: device.NormBack, sizes: []int{total, total, total, 2 * blocks, some(9), 2 * blocks}, ints: []int{per, each, share, bit()}, floats: []float32{1e-5, 0.01}, change: variance(3)})
	}
	window, stride, images := some(5), some(4), some(4)
	pad, h, w := rng.IntN(window/2+1), window+rng.IntN(15), window+rng.IntN(15)
	x, y := images*h*w, images*((h+2*pad-window)/stride+1)*((w+2*pad-window)/stride+1)
	add(call{kernel: device.AvgPool, sizes: []int{y, x}, ints: []int{images, h, w, window, stride, pad}})
	add(call{kernel: device.AvgPoolBack, sizes: []int{x, y}, ints: []int{images, h, w, window, stride, pad, bit()}})
	add(call{kernel: device.MaxPool, sizes: []int{y, x, 0}, ints: []int{images, h, w, window, stride, pad}})
	turned := 2 * some(20)
	add(call{kernel: device.Rotate, sizes: []int{turned * times, turned * times, turned}, ints: []int{bit(), bit()}})

	// Packed weights need valid words: they come from weights rounded to 4 or 8 bits.
	rows, in, out, bits := some(5), some(100), some(40), 4*(1+bit())
	packed := kernels.NewBlocks(out, in, bits, 4)
	for o := range out {
		row := make([]float32, in)
		for i := range row {
			row[i] = float32(rng.NormFloat64())
		}
		packed.SetRow(o, row)
	}
	words := packed.Words()
	for _, bias := range []int{0, out} {
		add(call{kernel: device.LinearBlocks, sizes: []int{rows * out, rows * in, len(words), bias}, ints: []int{rows, in, out, bits},
			floats: []float32{packed.Unit()}, change: func(m [][]float32) { copy(m[2], words) }})
	}
	rows, size = some(4), some(3000)
	add(call{kernel: device.RMSNorm, sizes: []int{rows * size, rows * size, size}, ints: []int{rows, size}, floats: []float32{1e-5}})
	heads, shared, d, past, steps := 2*some(3), 1+bit(), some(70), rng.IntN(80), some(4)
	keys := (past + steps) * shared * d
	add(call{kernel: device.Attend, sizes: []int{steps * heads * d, steps * heads * d, keys, keys, heads * steps * (past + steps)},
		ints: []int{steps, heads, shared, d, past, bit(), rng.IntN(3) * 10}, floats: []float32{0.3}})
	return all
}

// compute runs a kernel on a device and returns the first memory.
func compute(d device.Device, c call, values [][]float32) ([]float32, error) {
	m := make([]device.Memory, len(c.sizes))
	for i, n := range c.sizes {
		if n == 0 {
			continue
		}
		var err error
		if m[i], err = d.Alloc(n); err != nil {
			return nil, err
		}
		if err := d.Write(m[i], values[i]); err != nil {
			return nil, err
		}
	}
	if err := d.Run(device.Call{Kernel: c.kernel, Memory: m, Ints: c.ints, Floats: c.floats}); err != nil {
		return nil, err
	}
	y := make([]float32, c.sizes[0])
	return y, d.Read([][]float32{y}, m[:1])
}

// TestKernels compares all kernels with those in plain Go, for many sizes.
func TestKernels(t *testing.T) {
	c, rng := card(t), rand.New(rand.NewPCG(1, 1))
	t.Log(c.Name())
	seen := map[device.Kernel]bool{device.MaxPoolBack: true} // has a test of its own
	wrong := map[string]bool{}
	for range 30 {
		for _, k := range calls(rng) {
			seen[k.kernel] = true
			values := make([][]float32, len(k.sizes))
			for i, n := range k.sizes {
				values[i] = make([]float32, n)
				for j := range values[i] {
					values[i][j] = float32(rng.NormFloat64())
				}
			}
			if k.change != nil {
				k.change(values)
			}
			want, err := compute(&device.Reference{}, k, values)
			if err != nil {
				t.Fatal(err)
			}
			name := fmt.Sprintf("kernel %d %v %v", k.kernel, k.sizes, k.ints)
			got, err := compute(c, k, values)
			if err != nil {
				t.Fatalf("%s: %v", name, err)
			}
			var worst, size float64
			at := 0
			for i, v := range want {
				size = max(size, math.Abs(float64(v)))
				if d := math.Abs(float64(v - got[i])); !(d <= worst) {
					worst, at = d, i
				}
			}
			if id := fmt.Sprint(k.kernel, k.ints[:min(1, len(k.ints))]); !(worst <= 2e-5*max(size, 1)) && !wrong[id] {
				wrong[id] = true
				t.Errorf("%s: value %d is %v, want %v", name, at, got[at], want[at])
			}
		}
	}
	for k := range device.Kernels {
		if !seen[k] {
			t.Errorf("kernel %d has no test", k)
		}
	}
}

// TestFailures lets kernels run out of memory at different places. They must say
// so, and the card must still work afterwards.
func TestFailures(t *testing.T) {
	c, rng := card(t), rand.New(rand.NewPCG(5, 5))
	largest, failed := c.largest, 0
	for range 3 {
		for _, k := range calls(rng) {
			m, values := make([]device.Memory, len(k.sizes)), make([][]float32, len(k.sizes))
			for i, n := range k.sizes {
				if n == 0 {
					continue
				}
				values[i] = make([]float32, n)
				var err error
				if m[i], err = c.Alloc(n); err != nil {
					t.Fatal(err)
				}
				if err := c.Write(m[i], values[i]); err != nil {
					t.Fatal(err)
				}
			}
			for limit := uint64(4); limit < 1<<20; limit *= 4 {
				c.largest = limit
				clear(c.free) // or the kernels take what is already there
				err := c.Run(device.Call{Kernel: k.kernel, Memory: m, Ints: k.ints, Floats: k.floats})
				if err != nil && !errors.Is(err, ErrMemory) {
					t.Fatalf("kernel %d: %v", k.kernel, err)
				}
				if err != nil {
					failed++
				}
			}
			c.largest = largest
			if _, err := compute(c, k, values); err != nil {
				t.Fatalf("kernel %d after a failure: %v", k.kernel, err)
			}
		}
	}
	if failed == 0 {
		t.Error("nothing has failed")
	}
	y, err := c.alloc(1)
	if err != nil {
		t.Fatal(err)
	}
	if err := (run{c: c, name: "broken", p: program{"y:w", "1", "nonsense"}, m: []*memory{y}}).each(1, 1); err == nil {
		t.Error("a broken shader must be an error")
	}
}

// TestLong runs a kernel with more values than one dimension of a dispatch has.
func TestLong(t *testing.T) {
	c := card(t)
	k := call{kernel: device.Unary, sizes: []int{9_000_001, 9_000_001}, ints: []int{device.Linear, 0}, floats: []float32{2, 1}}
	x := make([]float32, k.sizes[1])
	for i := range x {
		x[i] = float32(i % 1000)
	}
	y, err := compute(c, k, [][]float32{x, x})
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range y {
		if v != 2*x[i]+1 {
			t.Fatalf("value %d is %v, want %v", i, v, 2*x[i]+1)
		}
	}
}

// TestLost takes the card away at different moments, as when a driver crashes.
// Everything must return errors.
func TestLost(t *testing.T) {
	for moment := range 4 {
		c := card(t)
		x := make([]float32, 100)
		a, err := c.Alloc(100)
		if err != nil {
			t.Fatal(err)
		}
		b, err := c.Alloc(100)
		if err != nil {
			t.Fatal(err)
		}
		double := device.Call{Kernel: device.Unary, Memory: []device.Memory{b, a}, Ints: []int{device.Linear, 0}, Floats: []float32{2, 0}}
		if moment > 0 {
			if err := c.Run(double); err != nil {
				t.Fatal(err)
			}
		}
		if moment > 1 {
			if err := c.Read([][]float32{x}, []device.Memory{b}); err != nil {
				t.Fatal(err)
			}
		}
		if moment > 2 {
			if err := c.Run(double); err != nil {
				t.Fatal(err)
			}
		}
		c.dev.Release()
		_, err = c.Alloc(77)
		results := []error{err, c.Run(double), c.Write(b, x), c.Read([][]float32{x}, []device.Memory{b})}
		if results[0] == nil || results[3] == nil || errors.Is(results[0], ErrMemory) {
			t.Errorf("moment %d: %v", moment, results)
		}
	}
}

func TestRefused(t *testing.T) {
	if err := refused(wgpu.ErrOutOfMemory); !errors.Is(err, ErrMemory) {
		t.Error(err)
	}
}
