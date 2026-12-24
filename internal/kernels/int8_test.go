package kernels

import (
	"hash/crc32"
	"math"
	"math/rand/v2"
	"testing"
)

func randoms(rng *rand.Rand, n int) []float32 {
	x := make([]float32, n)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	return x
}

func same(i int) int { return i }

// The results are near those with float32, and the integers are the same on every
// processor.
func TestLinearInt8(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, s := range [][3]int{{1, 1, 1}, {3, 5, 7}, {4, 64, 16}, {9, 130, 33}, {40, 256, 100}} {
		m, in, out := s[0], s[1], s[2]
		x, w, b := randoms(rng, m*in), randoms(rng, out*in), randoms(rng, out)
		want, got, more := make([]float32, m*out), make([]float32, m*out), make([]float32, m*out)
		Linear(1, want, x, w, b, m, in, out)
		q := NewInt8(w, out, in, same)
		LinearInt8(1, got, x, q, b, m)
		LinearInt8(4, more, x, q, b, m)
		limit := 0.06 * math.Sqrt(float64(in))
		for i := range want {
			if math.Abs(float64(got[i]-want[i])) > limit || got[i] != more[i] {
				t.Fatalf("%v: value %d is %v and %v, want %v", s, i, got[i], more[i], want[i])
			}
		}
	}
}

func TestConv2DInt8(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	for _, c := range []Conv{
		{InC: 1, H: 5, W: 6, OutC: 1, Size: 3, Stride: 1, Pad: 1}, {InC: 3, H: 9, W: 7, OutC: 20, Size: 3, Stride: 2, Pad: 1},
		{InC: 5, H: 8, W: 8, OutC: 17, Size: 1, Stride: 1}, {InC: 2, H: 12, W: 11, OutC: 4, Size: 5, Stride: 1, Pad: 2}, {InC: 32, H: 40, W: 40, OutC: 32, Size: 3, Stride: 1, Pad: 1},
	} {
		x, w, b := randoms(rng, c.InC*c.H*c.W), randoms(rng, c.OutC*c.patch()), randoms(rng, c.OutC)
		n, _ := c.Scratch()
		size := c.OutC * c.OutH() * c.OutW()
		want, got, more := make([]float32, size), make([]float32, size), make([]float32, size)
		for _, bias := range [][]float32{b, nil} {
			Conv2D(c, want, x, w, bias, make([]float32, n))
			q := NewConvInt8(w, c.OutC, c.InC, c.Size)
			Conv2DInt8(1, c, got, x, q, bias)
			Conv2DInt8(4, c, more, x, q, bias)
			limit := 0.12 * math.Sqrt(float64(c.patch()))
			for i := range want {
				if math.Abs(float64(got[i]-want[i])) > limit || got[i] != more[i] {
					t.Fatalf("%+v: value %d is %v and %v, want %v", c, i, got[i], more[i], want[i])
				}
			}
		}
	}
}

// Every kernel must give these sums, even with the largest numbers.
func TestInt8Sums(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	hash := crc32.NewIEEE()
	for _, groups := range []int{1, 2, 7, 64} {
		for _, extreme := range []bool{true, false} {
			q := &Int8{groups: groups}
			a, w := make([]uint8, 16*groups), make([]int8, 64*groups)
			for i := range a {
				if a[i] = 127; !extreme {
					a[i] = uint8(rng.IntN(128))
				}
			}
			for i := range w {
				if w[i] = int8(127 - i/4%2*254); !extreme {
					w[i] = int8(rng.IntN(255) - 127)
				}
			}
			var c [64]int32
			q.tile(&c, a, 4*groups, 4, w)
			for r := range 4 {
				var one [64]int32
				q.tile(&one, a[4*groups*r:], 4*groups, 1, w)
				for o := range 16 {
					var want int32
					for i := range 4 * groups {
						want += int32(a[4*groups*r+i]) * int32(w[i/4*64+4*o+i%4])
					}
					if c[16*r+o] != want || one[o] != want {
						t.Fatalf("%d groups, row %d, output %d: %d and %d, want %d", groups, r, o, c[16*r+o], one[o], want)
					}
					_, _ = hash.Write([]byte{byte(want), byte(want >> 8), byte(want >> 16)})
				}
			}
		}
	}
}

// Rounding and finishing give the same bits with and without vector instructions.
func TestInt8Steps(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	for _, n := range []int{1, 15, 16, 33, 160} {
		x := randoms(rng, n)
		s := measure(x)
		var low, high float32
		for _, v := range x {
			low, high = min(low, v), max(high, v)
		}
		if s.size != (high-low)/127 || !s.valid {
			t.Fatalf("%d values: %+v for %v to %v", n, s, low, high)
		}
		dst := make([]uint8, n)
		s.round(dst, x)
		inverse := 1 / s.size
		for i, v := range x {
			if want := int32(float32(v*inverse) + (float32(s.zero) + 0.5)); int32(dst[i]) != min(want, 127) {
				t.Errorf("%v becomes %d, want %d", v, dst[i], want)
			}
		}
		x[n/2] = float32(math.NaN())
		if measure(x).valid {
			t.Error("NaN is not noticed")
		}
	}
	q := &Int8{Out: 16, sums: make([]int32, 16), scales: make([]float32, 16)}
	var c [16]int32
	var y, add [16]float32
	for i := range c {
		c[i], q.sums[i], q.scales[i], add[i] = rng.Int32N(1<<20)-1<<19, rng.Int32N(2000)-1000, rng.Float32(), rng.Float32()
	}
	s := steps{size: 0.3, zero: 77, valid: true}
	q.finish(&y, &c, 0, s, &add)
	for i, v := range y {
		scale := s.size * q.scales[i]
		if want := float32(float32(c[i]-77*q.sums[i])*scale) + add[i]; v != want {
			t.Errorf("value %d: %v, want %v", i, v, want)
		}
	}
}

func TestInt8Edges(t *testing.T) {
	nan, inf := float32(math.NaN()), float32(math.Inf(1))
	if NewInt8([]float32{nan}, 1, 1, same) != nil || NewInt8([]float32{inf}, 1, 1, same) != nil || NewInt8(nil, 0, maxInt8In+1, same) != nil {
		t.Error("impossible weights are accepted")
	}
	q := NewInt8([]float32{2, 0, 0, 0}, 2, 2, same)
	y := make([]float32, 8)
	LinearInt8(1, y, []float32{0, 0, 3, 1, nan, 1, 1, inf}, q, nil, 4)
	if y[0] != 0 || y[1] != 0 || math.Abs(float64(y[2]-6)) > 0.05 || y[3] != 0 {
		t.Errorf("got %v", y)
	}
	for _, v := range y[4:] {
		if v == v {
			t.Errorf("values that are not finite give %v", y[4:])
		}
	}
	c := Conv{InC: 1, H: 1, W: 1, OutC: 1, Size: 1, Stride: 1}
	Conv2DInt8(1, c, y[:1], []float32{nan}, NewConvInt8([]float32{1}, 1, 1, 1), nil)
	if y[0] == y[0] {
		t.Errorf("a convolution of NaN gives %v", y[0])
	}
}

func BenchmarkInt8(b *testing.B) {
	rng := rand.New(rand.NewPCG(7, 8))
	c := Conv{InC: 64, H: 28, W: 28, OutC: 64, Size: 3, Stride: 1, Pad: 1}
	x, w := randoms(rng, c.InC*c.H*c.W), randoms(rng, c.OutC*c.patch())
	n, _ := c.Scratch()
	y, scratch := make([]float32, c.OutC*c.H*c.W), make([]float32, n)
	b.Run("conv float32", func(b *testing.B) {
		for b.Loop() {
			Conv2D(c, y, x, w, nil, scratch)
		}
	})
	q := NewConvInt8(w, c.OutC, c.InC, c.Size)
	b.Run("conv int8", func(b *testing.B) {
		for b.Loop() {
			Conv2DInt8(1, c, y, x, q, nil)
		}
	})
	const m, in, out = 64, 256, 128
	b.Run("dense float32", func(b *testing.B) {
		for b.Loop() {
			Linear(1, y[:m*out], x[:m*in], w[:in*out], nil, m, in, out)
		}
	})
	d := NewInt8(w[:in*out], out, in, same)
	b.Run("dense int8", func(b *testing.B) {
		for b.Loop() {
			LinearInt8(1, y[:m*out], x[:m*in], d, nil, m)
		}
	})
}
