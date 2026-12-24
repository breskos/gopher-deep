package onnx

import (
	"encoding/binary"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

// whole adds a constant with whole numbers of a type: 8, 16 or 32 bits.
func (b *builder) whole(name string, kind int, shape []int, v ...int) *builder {
	var m message
	for _, d := range shape {
		m.int(1, int64(d))
	}
	m.int(2, int64(kind))
	m.string(8, name)
	var raw []byte
	for _, x := range v {
		switch kind {
		case kindUint8, kindInt8:
			raw = append(raw, byte(x))
		case kindUint16, kindInt16:
			raw = binary.LittleEndian.AppendUint16(raw, uint16(x))
		default:
			raw = binary.LittleEndian.AppendUint32(raw, uint32(x))
		}
	}
	m.bytes(9, raw)
	b.weights = append(b.weights, m)
	return b
}

// grid8 rounds like QuantizeLinear and back.
func grid8(v, scale, zero float64, low, high int) float64 {
	q := math.RoundToEven(v/scale) + zero
	return (min(max(q, float64(low)), float64(high)) - zero) * scale
}

func randoms(rng *rand.Rand, n int, low, high int) []int {
	v := make([]int, n)
	for i := range v {
		v[i] = low + rng.IntN(high-low+1)
	}
	return v
}

// compute8 reads a model and computes it for samples of a shape.
func compute8(t *testing.T, b *builder, c Config, rng *rand.Rand, shape ...int) (x, y []float32) {
	t.Helper()
	n, err := b.read(c)
	if err != nil {
		t.Fatal(err)
	}
	x = make([]float32, product(shape))
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	in, err := tensor.FromSlice(x, shape...)
	if err != nil {
		t.Fatal(err)
	}
	out, err := n.PredictBatch(in)
	if err != nil {
		t.Fatal(err)
	}
	return x, out.Data()
}

func near(t *testing.T, name string, got []float32, want []float64, tolerance float64) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", name, len(got), len(want))
	}
	for i := range got {
		if math.Abs(float64(got[i])-want[i]) > tolerance {
			t.Fatalf("%s: value %d is %v, want %v", name, i, got[i], want[i])
		}
	}
}

func TestQuantizeLinear(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 2))
	for _, c := range []struct {
		kind, zero, low, high int
	}{{kindUint8, 128, 0, 255}, {kindInt8, 3, -128, 127}, {kindUint16, 30000, 0, 65535}, {kindInt16, 0, -32768, 32767}} {
		b := (&builder{}).port(11, "x", kindFloat, 0, 6).port(12, "y", kindFloat).weight("s", nil, 0.02).
			whole("z", c.kind, nil, c.zero).
			op("QuantizeLinear", []string{"x", "s", "z"}, []string{"a"}).op("DequantizeLinear", []string{"a", "s", "z"}, []string{"y"})
		x, y := compute8(t, b, Config{}, rng, 5, 6)
		want := make([]float64, len(x))
		for i, v := range x {
			want[i] = grid8(float64(v), float64(float32(0.02)), float64(c.zero), c.low, c.high)
		}
		near(t, "QuantizeLinear", y, want, 1e-6)
	}
	// Without a zero, as uint8, and with another scale afterwards.
	b := (&builder{}).port(11, "x", kindFloat, 0, 6).port(12, "y", kindFloat).weight("s", nil, 0.02).weight("s2", nil, 0.04).
		whole("z2", kindUint8, nil, 10).
		op("QuantizeLinear", []string{"x", "s"}, []string{"a"}).op("DequantizeLinear", []string{"a", "s2", "z2"}, []string{"y"})
	x, y := compute8(t, b, Config{}, rng, 5, 6)
	want := make([]float64, len(x))
	for i, v := range x {
		q := math.RoundToEven(float64(v)/float64(float32(0.02))) + 0
		want[i] = (min(max(q, 0), 255) - 10) * float64(float32(0.04))
	}
	near(t, "other scale", y, want, 1e-6)
}

// conv2 computes a convolution of [c, h, w] with filters [f, c, 3, 3] and a
// border of one.
func conv2(x []float64, c, h, w int, filters []float64, f int, bias []float64) []float64 {
	out := make([]float64, f*h*w)
	for o := range f {
		for i := range h {
			for j := range w {
				sum := 0.0
				if bias != nil {
					sum = bias[o]
				}
				for k := range c {
					for a := range 3 {
						for b := range 3 {
							if y, z := i+a-1, j+b-1; y >= 0 && y < h && z >= 0 && z < w {
								sum += x[(k*h+y)*w+z] * filters[((o*c+k)*3+a)*3+b]
							}
						}
					}
				}
				out[(o*h+i)*w+j] = sum
			}
		}
	}
	return out
}

func TestQuantizedConv(t *testing.T) {
	rng := rand.New(rand.NewPCG(3, 4))
	const c, h, w, f = 2, 4, 4, 3
	q := randoms(rng, f*c*9, -127, 127)
	scales := []float32{0.01, 0.02, 0.015}
	filters := make([]float64, len(q))
	for i, v := range q {
		filters[i] = float64(v) * float64(scales[i/(c*9)])
	}
	bias := randoms(rng, f, -500, 500)
	pads := attribute{"pads", []int{1, 1, 1, 1}}
	kernel := attribute{"kernel_shape", []int{3, 3}}
	// Operators with values in between, as the quantization tools of ONNX Runtime
	// write them.
	qdq := (&builder{}).port(11, "x", kindFloat, 0, c, h, w).port(12, "y", kindFloat).weight("s", nil, 0.03).weight("s2", nil, 0.05).
		weight("ws", []int{f}, scales...).whole("z", kindUint8, nil, 128).whole("q", kindInt8, []int{f, c, 3, 3}, q...).
		op("QuantizeLinear", []string{"x", "s", "z"}, []string{"a"}).op("DequantizeLinear", []string{"a", "s", "z"}, []string{"b"}).
		op("DequantizeLinear", []string{"q", "ws"}, []string{"wf"}, attribute{"axis", 0}).
		op("Conv", []string{"b", "wf"}, []string{"c"}, kernel, pads).
		op("QuantizeLinear", []string{"c", "s2", "z"}, []string{"d"}).op("DequantizeLinear", []string{"d", "s2", "z"}, []string{"y"})
	// One operator for all of it.
	qlinear := (&builder{}).port(11, "x", kindFloat, 0, c, h, w).port(12, "y", kindFloat).weight("s", nil, 0.03).weight("s2", nil, 0.05).
		weight("ws", []int{f}, scales...).whole("z", kindUint8, nil, 128).whole("q", kindInt8, []int{f, c, 3, 3}, q...).
		whole("wz", kindInt8, []int{f}, 0, 0, 0).whole("bias", kindInt32, []int{f}, bias...).
		op("QuantizeLinear", []string{"x", "s", "z"}, []string{"a"}).
		op("QLinearConv", []string{"a", "s", "z", "q", "ws", "wz", "s2", "z", "bias"}, []string{"d"}, kernel, pads).
		op("DequantizeLinear", []string{"d", "s2", "z"}, []string{"y"})
	for name, b := range map[string]*builder{"QDQ": qdq, "QLinearConv": qlinear} {
		x, y := compute8(t, b, Config{}, rng, 2, c, h, w)
		s, s2 := float64(float32(0.03)), float64(float32(0.05))
		var want []float64
		for n := range 2 {
			in := make([]float64, c*h*w)
			for i := range in {
				in[i] = grid8(float64(x[n*len(in)+i]), s, 128, 0, 255)
			}
			var b []float64
			if name == "QLinearConv" {
				b = make([]float64, f)
				for i := range b {
					b[i] = float64(bias[i]) * s * float64(scales[i])
				}
			}
			for _, v := range conv2(in, c, h, w, filters, f, b) {
				want = append(want, grid8(v, s2, 128, 0, 255))
			}
		}
		// A value can land on the other side of a rounding border.
		wrong := 0
		for i := range y {
			if d := math.Abs(float64(y[i]) - want[i]); d > 1e-5 && math.Abs(d-s2) > 1e-5 {
				t.Fatalf("%s: value %d is %v, want %v", name, i, y[i], want[i])
			} else if d > 1e-5 {
				wrong++
			}
		}
		if wrong > len(y)/50 {
			t.Errorf("%s: %d of %d values one step off", name, wrong, len(y))
		}
	}
}

func TestQuantizedMatMul(t *testing.T) {
	rng := rand.New(rand.NewPCG(5, 6))
	q := randoms(rng, 4*3, 0, 255)
	qlinear := (&builder{}).port(11, "x", kindFloat, 0, 4).port(12, "y", kindFloat).weight("s", nil, 0.03).weight("s2", nil, 0.05).
		weight("ws", nil, 0.01).whole("z", kindUint8, nil, 128).whole("wz", kindUint8, nil, 120).whole("q", kindUint8, []int{4, 3}, q...).
		op("QuantizeLinear", []string{"x", "s", "z"}, []string{"a"}).
		op("QLinearMatMul", []string{"a", "s", "z", "q", "ws", "wz", "s2", "z"}, []string{"b"}).
		op("DequantizeLinear", []string{"b", "s2", "z"}, []string{"y"})
	x, y := compute8(t, qlinear, Config{}, rng, 6, 4)
	s, s2, ws := float64(float32(0.03)), float64(float32(0.05)), float64(float32(0.01))
	want := make([]float64, 0, len(y))
	for n := range 6 {
		for j := range 3 {
			sum := 0.0
			for k := range 4 {
				sum += grid8(float64(x[n*4+k]), s, 128, 0, 255) * float64(q[k*3+j]-120) * ws
			}
			want = append(want, grid8(sum, s2, 128, 0, 255))
		}
	}
	near(t, "QLinearMatMul", y, want, 1e-5)

	// DynamicQuantizeLinear with MatMulInteger, as quantize_dynamic writes it. The
	// values are not rounded here, so the result is that of the weights alone.
	wq := randoms(rng, 4*3, -127, 127)
	dynamic := (&builder{}).port(11, "x", kindFloat, 0, 4).port(12, "y", kindFloat).weight("ws", nil, 0.01).weight("bias", []int{3}, 0.5, -1, 2).
		whole("q", kindInt8, []int{4, 3}, wq...).
		op("DynamicQuantizeLinear", []string{"x"}, []string{"a", "sa", "za"}).
		op("MatMulInteger", []string{"a", "q", "za"}, []string{"b"}).
		op("Cast", []string{"b"}, []string{"c"}, attribute{"to", kindFloat}).
		op("Mul", []string{"sa", "ws"}, []string{"m"}).
		op("Mul", []string{"c", "m"}, []string{"d"}).op("Add", []string{"d", "bias"}, []string{"y"})
	x, y = compute8(t, dynamic, Config{}, rng, 6, 4)
	want = want[:0]
	for n := range 6 {
		for j := range 3 {
			sum := []float64{0.5, -1, 2}[j]
			for k := range 4 {
				sum += float64(x[n*4+k]) * float64(wq[k*3+j]) * ws
			}
			want = append(want, sum)
		}
	}
	near(t, "MatMulInteger", y, want, 1e-4)

	// ConvInteger with weights without a scale and the scale later.
	cq := randoms(rng, 2*2*9, -127, 127)
	conv := (&builder{}).port(11, "x", kindFloat, 0, 2, 4, 4).port(12, "y", kindFloat).weight("ws", nil, 0.01).
		whole("q", kindInt8, []int{2, 2, 3, 3}, cq...).whole("qz", kindInt8, nil, 0).
		op("DynamicQuantizeLinear", []string{"x"}, []string{"a", "sa", "za"}).
		op("ConvInteger", []string{"a", "q", "za", "qz"}, []string{"b"}, attribute{"kernel_shape", []int{3, 3}}, attribute{"pads", []int{1, 1, 1, 1}}).
		op("Cast", []string{"b"}, []string{"c"}, attribute{"to", kindFloat}).
		op("Mul", []string{"sa", "ws"}, []string{"m"}).op("Mul", []string{"m", "c"}, []string{"y"})
	x, y = compute8(t, conv, Config{}, rng, 2, 2, 4, 4)
	filters := make([]float64, len(cq))
	for i, v := range cq {
		filters[i] = float64(v) * ws
	}
	want = want[:0]
	for n := range 2 {
		in := make([]float64, 32)
		for i := range in {
			in[i] = float64(x[n*32+i])
		}
		want = append(want, conv2(in, 2, 4, 4, filters, 2, nil)...)
	}
	near(t, "ConvInteger", y, want, 1e-4)
}

func TestTopK(t *testing.T) {
	rng := rand.New(rand.NewPCG(7, 8))
	for _, c := range []struct {
		axis, largest int
		output        string
	}{{-1, 1, "y"}, {-1, 1, "i"}, {1, 0, "y"}, {1, 0, "i"}} {
		b := (&builder{}).port(11, "x", kindFloat, 0, 3, 5).port(12, c.output, kindFloat)
		list(t, b, "k", 2)
		b.op("TopK", []string{"x", "k"}, []string{"y", "i"}, attribute{"axis", c.axis}, attribute{"largest", c.largest})
		if c.output == "i" {
			b.op("Cast", []string{"i"}, []string{"f"}, attribute{"to", kindFloat})
		}
		out := c.output
		if out == "i" {
			out = "f"
		}
		x, y := compute8(t, b, Config{Output: out}, rng, 4, 3, 5)
		var want []float64
		for n := range 4 {
			at := func(r, k int) int { return n*15 + r*5 + k }
			if c.axis == -1 {
				for r := range 3 {
					want = append(want, best(x, 5, 2, c.largest == 1, c.output == "i", func(k int) int { return at(r, k) })...)
				}
				continue
			}
			// Along the rows: the results are [2, 5].
			cols := make([][]float64, 5)
			for k := range 5 {
				cols[k] = best(x, 3, 2, false, c.output == "i", func(r int) int { return at(r, k) })
			}
			for m := range 2 {
				for k := range 5 {
					want = append(want, cols[k][m])
				}
			}
		}
		near(t, "TopK", y, want, 0)
	}
	// Constants are computed while reading.
	b := (&builder{}).port(11, "x", kindFloat, 0, 2).port(12, "y", kindFloat).weight("c", []int{2}, 3, 7)
	list(t, b, "k", 1)
	b.op("TopK", []string{"c", "k"}, []string{"v", "i"}).op("Add", []string{"x", "v"}, []string{"y"})
	_, y := compute8(t, b, Config{}, rng, 1, 2)
	if y[0] == 0 || y[1] == 0 {
		t.Error(y)
	}
}

// best returns the k largest or smallest of n values, or their positions.
func best(x []float32, n, k int, largest, positions bool, at func(int) int) []float64 {
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	slices.SortStableFunc(order, func(a, b int) int {
		va, vb := x[at(a)], x[at(b)]
		if !largest {
			va, vb = vb, va
		}
		switch {
		case va > vb:
			return -1
		case va < vb:
			return 1
		}
		return 0
	})
	out := make([]float64, k)
	for i, p := range order[:k] {
		out[i] = float64(x[at(p)])
		if positions {
			out[i] = float64(p)
		}
	}
	return out
}

func TestQuantizeErrors(t *testing.T) {
	base := func() *builder {
		return (&builder{}).port(11, "x", kindFloat, 0, 3).port(12, "y", kindFloat).weight("s", nil, 0.1).weight("s3", []int{3}, 0.1, 0.2, 0.3).
			weight("bad", nil, -1).whole("z", kindUint8, nil, 1).whole("z3", kindUint8, []int{2}, 1, 2).whole("big", kindInt32, nil, 1)
	}
	for _, c := range []struct {
		name string
		ops  func(b *builder)
		want string
	}{
		{"channels", func(b *builder) {
			b.op("QuantizeLinear", []string{"x", "s3"}, []string{"y"})
		}, "every channel"},
		{"scale", func(b *builder) {
			b.op("QuantizeLinear", []string{"x", "bad"}, []string{"a"}).op("DequantizeLinear", []string{"a", "bad"}, []string{"y"})
		}, "scales"},
		{"type", func(b *builder) {
			b.op("QuantizeLinear", []string{"x", "s", "big"}, []string{"a"}).op("DequantizeLinear", []string{"a", "s"}, []string{"y"})
		}, "type"},
		{"zeros", func(b *builder) {
			b.op("QuantizeLinear", []string{"x", "s", "z3"}, []string{"y"})
		}, "zeros"},
		{"add", func(b *builder) {
			b.op("QuantizeLinear", []string{"x", "s"}, []string{"a"}).op("Add", []string{"a", "a"}, []string{"y"})
		}, "8 bits"},
		{"dynamic add", func(b *builder) {
			b.op("DynamicQuantizeLinear", []string{"x"}, []string{"a", "sa", "za"}).op("Add", []string{"sa", "x"}, []string{"y"})
		}, "DynamicQuantizeLinear"},
		{"dynamic dequantize", func(b *builder) {
			b.op("DynamicQuantizeLinear", []string{"x"}, []string{"a", "sa", "za"}).op("DequantizeLinear", []string{"a", "s"}, []string{"y"})
		}, "own"},
		{"two grids", func(b *builder) {
			b.op("QuantizeLinear", []string{"x", "s"}, []string{"a"}).op("QuantizeLinear", []string{"x", "s", "z"}, []string{"c"}).
				op("Concat", []string{"a", "c"}, []string{"y"}, attribute{"axis", 1})
		}, "grids"},
		{"top k", func(b *builder) {
			list(t, b, "k", 4)
			b.op("TopK", []string{"x", "k"}, []string{"y", "i"})
		}, "4 of 3"},
		{"top k input", func(b *builder) {
			b.op("TopK", []string{"x", "x"}, []string{"y", "i"})
		}, "constant"},
	} {
		b := base()
		c.ops(b)
		_, err := b.read(Config{})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want %q", c.name, err, c.want)
		}
		if errors.Is(err, ErrUnsupported) == errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v is neither or both", c.name, err)
		}
	}
}

// More ways in which files use values with 8 bits.
func TestQuantizeMore(t *testing.T) {
	rng := rand.New(rand.NewPCG(9, 9))
	// Weights that the file rounds itself, with a scale for every column.
	b := (&builder{}).port(11, "x", kindFloat, 0, 3).port(12, "y", kindFloat).weight("w", []int{3, 2}, 0.11, -0.52, 0.3, 0.07, -0.26, 0.9).
		weight("s", []int{2}, 0.01, 0.02).whole("z", kindInt8, []int{2}, 1, -2).
		op("QuantizeLinear", []string{"w", "s", "z"}, []string{"q"}, attribute{"axis", -1}).
		op("DequantizeLinear", []string{"q", "s", "z"}, []string{"wq"}, attribute{"axis", -1}).
		op("MatMul", []string{"x", "wq"}, []string{"y"})
	x, y := compute8(t, b, Config{}, rng, 2, 3)
	w := []float64{0.11, -0.52, 0.3, 0.07, -0.26, 0.9}
	var want []float64
	for n := range 2 {
		for j := range 2 {
			sum := 0.0
			for k := range 3 {
				scale, zero := []float64{float64(float32(0.01)), float64(float32(0.02))}[j], []float64{1, -2}[j]
				sum += float64(x[n*3+k]) * grid8(float64(float32(w[k*2+j])), scale, zero, -128, 127)
			}
			want = append(want, sum)
		}
	}
	near(t, "constants", y, want, 1e-5)

	// Values with 8 bits keep their grid through Reshape, and DynamicQuantizeLinear
	// followed by DequantizeLinear changes nothing.
	b = (&builder{}).port(11, "x", kindFloat, 0, 4).port(12, "y", kindFloat).weight("s", nil, 0.05).whole("z", kindUint8, nil, 128)
	list(t, b, "shape", -1, 2, 2)
	b.op("QuantizeLinear", []string{"x", "s", "z"}, []string{"a"}).op("Reshape", []string{"a", "shape"}, []string{"r"}).
		op("DequantizeLinear", []string{"r", "s", "z"}, []string{"d"}).
		op("DynamicQuantizeLinear", []string{"d"}, []string{"e", "se", "ze"}).op("DequantizeLinear", []string{"e", "se", "ze"}, []string{"y"})
	x, y = compute8(t, b, Config{}, rng, 3, 4)
	want = want[:0]
	for _, v := range x {
		want = append(want, grid8(float64(v), float64(float32(0.05)), 128, 0, 255))
	}
	near(t, "reshape", y, want, 1e-6)

	// MatMulInteger after QuantizeLinear with a fixed scale.
	q := randoms(rng, 4*2, -127, 127)
	b = (&builder{}).port(11, "x", kindFloat, 0, 4).port(12, "y", kindFloat).weight("s", nil, 0.05).weight("m", nil, 0.05*0.01).
		whole("z", kindUint8, nil, 128).whole("z2", kindUint8, nil, 120).whole("q", kindInt8, []int{4, 2}, q...).
		op("QuantizeLinear", []string{"x", "s", "z"}, []string{"a"}).op("MatMulInteger", []string{"a", "q", "z2"}, []string{"b"}).
		op("Cast", []string{"b"}, []string{"c"}, attribute{"to", kindFloat}).op("Mul", []string{"c", "m"}, []string{"y"})
	x, y = compute8(t, b, Config{}, rng, 3, 4)
	want = want[:0]
	for n := range 3 {
		for j := range 2 {
			sum := 0.0
			for k := range 4 {
				r := math.RoundToEven(float64(x[n*4+k]/0.05)) + 128
				sum += (min(max(r, 0), 255) - 120) * float64(q[k*2+j])
			}
			want = append(want, sum*float64(float32(0.05*0.01)))
		}
	}
	near(t, "fixed scale", y, want, 1e-4)
}

func TestQuantizeMoreErrors(t *testing.T) {
	base := func() *builder {
		b := (&builder{}).port(11, "x", kindFloat, 0, 3).port(12, "y", kindFloat).weight("s", nil, 0.1).weight("s3", []int{3}, 0.1, 0.2, 0.3).
			weight("w", []int{3, 3}, 1, 2, 3, 4, 5, 6, 7, 8, 9).whole("z", kindUint8, nil, 1).whole("z3", kindUint8, []int{3}, 1, 2, 3).
			whole("q", kindInt8, []int{3, 3}, 1, 2, 3, 4, 5, 6, 7, 8, 9).whole("z32", kindInt32, nil, 1)
		list(t, b, "ks", 1, 2)
		return b
	}
	for _, c := range []struct {
		name string
		ops  func(b *builder)
		want string
	}{
		{"scale of the input", func(b *builder) {
			b.op("QuantizeLinear", []string{"x", "s"}, []string{"a"}).op("DequantizeLinear", []string{"a", "x"}, []string{"y"})
		}, "constant"},
		{"channels of the input", func(b *builder) {
			b.op("QuantizeLinear", []string{"x", "s"}, []string{"a"}).op("DequantizeLinear", []string{"a", "s3", "z3"}, []string{"y"})
		}, "every channel"},
		{"zeros of constants", func(b *builder) {
			b.op("QuantizeLinear", []string{"w", "s3", "z"}, []string{"a"}).op("DequantizeLinear", []string{"a", "s3"}, []string{"b"}).op("MatMul", []string{"x", "b"}, []string{"y"})
		}, "zeros"},
		{"scales of constants", func(b *builder) {
			b.op("QuantizeLinear", []string{"w", "s3", "z3"}, []string{"a"}, attribute{"axis", 5}).op("DequantizeLinear", []string{"a", "s3", "z3"}, []string{"b"}).op("MatMul", []string{"x", "b"}, []string{"y"})
		}, "scales"},
		{"own zero", func(b *builder) {
			b.op("DynamicQuantizeLinear", []string{"x"}, []string{"a", "sa", "za"}).op("MatMulInteger", []string{"a", "q", "z"}, []string{"y"})
		}, "own"},
		{"dynamic weights", func(b *builder) {
			b.op("DynamicQuantizeLinear", []string{"x"}, []string{"a", "sa", "za"}).op("MatMulInteger", []string{"q", "a", "", "za"}, []string{"y"})
		}, "weights with a scale"},
		{"constant", func(b *builder) {
			b.op("DynamicQuantizeLinear", []string{"w"}, []string{"a", "sa", "za"}).op("Add", []string{"x", "sa"}, []string{"y"})
		}, "constant values"},
		{"two scales", func(b *builder) {
			b.op("DynamicQuantizeLinear", []string{"x"}, []string{"a", "sa", "za"}).op("DynamicQuantizeLinear", []string{"x"}, []string{"c", "sc", "zc"}).
				op("Mul", []string{"sa", "sc"}, []string{"m"}).op("Add", []string{"x", "m"}, []string{"y"})
		}, "two values"},
		{"QLinearMatMul of 32 bits", func(b *builder) {
			b.op("QuantizeLinear", []string{"x", "s", "z"}, []string{"a"}).
				op("QLinearMatMul", []string{"a", "s", "z", "q", "s", "z", "s", "z32"}, []string{"y"})
		}, "type"},
		{"top k numbers", func(b *builder) {
			b.op("TopK", []string{"x", "ks"}, []string{"y", "i"})
		}, "2 numbers"},
		{"top k axis", func(b *builder) {
			list(t, b, "k", 1)
			b.op("TopK", []string{"x", "k"}, []string{"y", "i"}, attribute{"axis", 4})
		}, "dimension"},
	} {
		b := base()
		c.ops(b)
		_, err := b.read(Config{})
		if err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want %q", c.name, err, c.want)
		}
	}
}
