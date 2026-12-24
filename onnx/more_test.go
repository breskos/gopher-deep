package onnx

import (
	"math"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

// moreModel has an image x, whole numbers t and constants of many shapes.
func moreModel(t *testing.T) *builder {
	t.Helper()
	b := (&builder{}).port(11, "x", kindFloat, 0, 4, 5, 5).port(12, "y", kindFloat).
		weight("m", []int{2, 3}, 1, 2, 3, 4, 5, 6).weight("f3", []int{3}, 1, 2, 3).weight("f1", []int{1}, 2).weight("s3", []int{4, 1, 1}, 1, 2, 3, 4).
		weight("up", []int{4}, 1, 1, 2, 3).weight("many", []int{4}, 2, 1, 1, 1).weight("tiny", []int{4}, 1, 1, 0.01, 1).weight("depth", []int{4, 1, 1, 1}, 1, 2, 3, 4)
	for name, v := range map[string][]int{"i0": {0}, "i1": {1}, "i5": {5}, "i9": {9}, "i34": {3, 4}, "huge": {1 << 20}, "none": {0}, "r0": {2, 1, 1, 1}, "r1": {1, 0, 1, 1}, "r2": {1, 2, 1, 1}, "axis": {-1}, "size": {8}} {
		list(t, b, name, v...)
	}
	return b
}

func TestMoreErrors(t *testing.T) {
	a := func(name string, v any) attribute { return attribute{name, v} }
	for _, c := range []struct {
		want, op string
		in       []string
		settings []attribute
	}{
		{"invalid file", "Celu", []string{"x"}, []attribute{a("alpha", float32(0))}},
		{"every sample", "PRelu", []string{"x", "depth"}, nil},
		{"every sample", "Mean", []string{"x", "depth"}, nil},
		{"every sample", "Xor", []string{"x", "depth"}, nil},
		{"must be constant", "ReduceL1", []string{"x", "x"}, nil},
		{"must be constant", "ReduceLogSumExp", []string{"x", "x"}, nil},
		{"across the samples", "ArgMax", []string{"x"}, nil},
		{"must be constant", "CumSum", []string{"x", "x"}, nil},
		{"this dimension", "CumSum", []string{"x", "i34"}, nil},
		{"across the samples", "CumSum", []string{"x", "i0"}, nil},
		{"the shape", "CumSum", []string{"m", "i0"}, nil},
		{"must be constant", "Tile", []string{"x", "x"}, nil},
		{"copies of", "Tile", []string{"x", "i34"}, nil},
		{"across the samples", "Tile", []string{"x", "r0"}, nil},
		{"0 copies", "Tile", []string{"x", "r1"}, nil},
		{"must be constant", "OneHot", []string{"x", "x", "f3"}, nil},
		{"these settings", "OneHot", []string{"x", "i5", "f3"}, nil},
		{"0 classes", "OneHot", []string{"i5", "none", "i34"}, nil},
		{"the shape", "DepthToSpace", []string{"m"}, []attribute{a("blocksize", 2)}},
		{"blocks of 3", "DepthToSpace", []string{"x"}, []attribute{a("blocksize", 3)}},
		{"blocks of 2", "SpaceToDepth", []string{"x"}, []attribute{a("blocksize", 2)}},
		{"only weights", "DequantizeLinear", []string{"x", "f1"}, nil},
		{"the zero must", "DequantizeLinear", []string{"m", "f1", "x"}, nil},
		{"these settings", "DequantizeLinear", []string{"m", "f1"}, []attribute{a("block_size", 2)}},
		{"no dimension 7", "DequantizeLinear", []string{"m", "f3"}, []attribute{a("axis", 7)}},
		{"3 scales", "DequantizeLinear", []string{"m", "f3"}, []attribute{a("axis", 0)}},
		{"across the samples", "LpNormalization", []string{"x"}, []attribute{a("axis", 0)}},
		{"the equation", "Einsum", []string{"x"}, []attribute{a("equation", "...i->i")}},
		{"the equation", "Einsum", []string{"x"}, []attribute{a("equation", "abcd->abce")}},
		{"the equation", "Einsum", []string{"x", "x"}, []attribute{a("equation", "abcd,abcd->a,b")}},
		{"the equation", "Einsum", []string{"x"}, []attribute{a("equation", "abc->abc")}},
		{"every sample", "Einsum", []string{"x", "m"}, []attribute{a("equation", "abcd,ae->abcde")}},
		{"invalid file", "Einsum", []string{"x", "m"}, []attribute{a("equation", "abcd,db->ac")}},
		{"only constant", "Einsum", []string{"m", "m"}, []attribute{a("equation", "ab,ab->a")}},
		{"must be constant", "Resize", []string{"x", "", "x"}, nil},
		{"number of samples", "Resize", []string{"x", "", "many"}, nil},
		{"new size", "Resize", []string{"x", "", "tiny"}, nil},
		{"no dimension 9", "Resize", []string{"x", "", "f1"}, []attribute{a("axes", []int{9})}},
		{"these settings", "Resize", []string{"x", "", "up"}, []attribute{a("antialias", 1)}},
		{"tf_crop", "Resize", []string{"x", "", "up"}, []attribute{a("coordinate_transformation_mode", "tf_crop_and_resize")}},
		{"mode up", "Resize", []string{"x", "", "up"}, []attribute{a("nearest_mode", "up")}},
		{"mode best", "Resize", []string{"x", "", "up"}, []attribute{a("mode", "best")}},
		{"dilations", "MaxPool", []string{"x"}, []attribute{a("kernel_shape", []int{2, 2}), a("dilations", []int{2, 2})}},
	} {
		b := moreModel(t).op(c.op, c.in, []string{"a"}, c.settings...).op("Mul", []string{"a", "x"}, []string{"y"})
		if _, err := b.read(Config{}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s %v %v: got %v, want %q", c.op, c.in, c.settings, err, c.want)
		}
	}
}

// ONNX Runtime does not know these operators yet, so their formulas are here.
func TestNewestOperators(t *testing.T) {
	predict := func(b *builder) []float32 {
		t.Helper()
		n, err := b.read(Config{})
		if err != nil {
			t.Fatal(err)
		}
		x, err := tensor.New(4, 5, 5)
		if err != nil {
			t.Fatal(err)
		}
		for i := range x.Data() {
			x.Data()[i] = float32(i%7) - 2.5
		}
		y, err := n.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		return y
	}
	same := func(name string, got []float32, want func(i int) float64) {
		t.Helper()
		for i, v := range got {
			if math.Abs(float64(v)-want(i)) > 1e-5 {
				t.Fatalf("%s: value %d is %v, want %v", name, i, v, want(i))
			}
		}
	}
	in := func(i int) float64 { return float64(i%7) - 2.5 }
	same("Swish", predict(moreModel(t).op("Swish", []string{"x"}, []string{"y"}, attribute{"alpha", float32(1.5)})), func(i int) float64 {
		return in(i) / (1 + math.Exp(-1.5*in(i)))
	})
	same("RMSNormalization", predict(moreModel(t).op("RMSNormalization", []string{"x", "f1"}, []string{"y"}, attribute{"axis", 2})), func(i int) float64 {
		var sum float64
		for k := range 25 {
			sum += in(i/25*25+k) * in(i/25*25+k)
		}
		return 2 * in(i) / math.Sqrt(sum/25+1e-5)
	})
	// Only the last dimension, given by its number from the end.
	got := predict(moreModel(t).op("Resize", []string{"x", "", "", "size"}, []string{"y"}, attribute{"axes", []int{-1}}, attribute{"coordinate_transformation_mode", "asymmetric"}, attribute{"nearest_mode", "floor"}))
	if len(got) != 4*5*8 {
		t.Fatalf("%d values", len(got))
	}
	same("Resize", got, func(i int) float64 { return in(i/8*5 + i%8*5/8) })
	got = predict(moreModel(t).op("Upsample", []string{"x", "up"}, []string{"y"}, attribute{"mode", "linear"}))
	if len(got) != 4*10*15 {
		t.Fatalf("%d values", len(got))
	}
}
