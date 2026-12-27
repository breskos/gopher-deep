package onnx

import (
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/nn"
)

// readAt reads a file as if constant operators had already created folded
// values, so that the limit is reached without large files.
func readAt(b *builder, c Config, folded int) (*nn.Network, error) {
	f, err := decodeFile(b.bytes(), nil)
	if err != nil {
		return nil, err
	}
	r := &importer{file: f, config: c, values: map[string]value{}, users: map[string][]int{}, done: map[int]bool{}, folded: folded}
	out, err := r.run()
	if err != nil {
		return nil, err
	}
	return r.network(out)
}

// paths is a model with the input x and constants for the cases below.
func paths(t *testing.T, input []int) *builder {
	t.Helper()
	if input == nil {
		input = []int{4, 5}
	}
	b := (&builder{}).port(11, "x", kindFloat, append([]int{0}, input...)...).port(12, "y", kindFloat).
		weight("m", []int{2, 3}, 1, 2, 3, 4, 5, 6).weight("m1", []int{1, 2, 3}, 1, 2, 3, 4, 5, 6).weight("mt", []int{3, 2}, 1, 2, 3, 4, 5, 6).
		weight("f3", []int{3}, 1, 2, 3).weight("f4", []int{4}, 1, 2, 3, 4).weight("f5", []int{5}, 1, -2, 3, -4, 5).
		weight("m45", []int{4, 5}, make([]float32, 20)...).weight("w253", []int{2, 5, 3}, make([]float32, 30)...).
		weight("w356", []int{3, 5, 6}, make([]float32, 90)...).weight("w43", []int{4, 3}, make([]float32, 12)...).
		weight("ties", []int{4}, 1, 3, 3, 2).weight("wide", []int{16384, 1}, make([]float32, 16384)...).weight("long", []int{1, 8192}, make([]float32, 8192)...)
	for name, v := range map[string][]int{"i0": {0}, "i1": {1}, "i2": {2}, "i9": {9}, "i34": {3, 4}, "none": {}, "b111": {batch, 1, 1, 1},
		"b45": {4, batch, 5}, "r2225": {0, 2, 2, 5}, "s423": {4, 2, 3}, "d3": {3}, "len": {4}, "len2": {3}, "p": {1, 4, 5}} {
		list(t, b, name, v...)
	}
	return b
}

// The importer refuses what it cannot translate with an error, also in
// unusual combinations, and never crashes.
func TestImportPaths(t *testing.T) {
	a := func(name string, v any) attribute { return attribute{name, v} }
	output := false
	op := func(b *builder, name string, in []string, out string, settings ...attribute) {
		b.op(name, in, []string{out}, settings...)
		output = output || out == "y"
	}
	full := maxFolded
	for _, c := range []struct {
		name   string
		input  []int
		ops    func(b *builder)
		folded int
		want   string // empty for no error
	}{
		{"rounded fractions", nil, func(b *builder) {
			op(b, "Cast", []string{"x"}, "c", a("to", kindInt64))
			op(b, "Relu", []string{"c"}, "y")
		}, 0, "rounded"},
		{"less or equal", nil, func(b *builder) { op(b, "LessOrEqual", []string{"x", "f3"}, "y") }, 0, "do not fit"},
		{"value of another type", nil, func(b *builder) {
			op(b, "Constant", nil, "c", a("value", 3))
			op(b, "Mul", []string{"x", "c"}, "y")
		}, 0, "invalid file"},
		{"range", nil, func(b *builder) {
			op(b, "Range", []string{"i0", "i9", "i1"}, "c")
			op(b, "Add", []string{"x", "c"}, "y")
		}, full, "too many"},
		{"cast to bool", nil, func(b *builder) { op(b, "Cast", []string{"m"}, "c", a("to", kindBool)) }, full, "too many"},
		{"exp", nil, func(b *builder) { op(b, "Exp", []string{"m"}, "c") }, full, "too many"},
		{"add", nil, func(b *builder) { op(b, "Add", []string{"m", "m"}, "c") }, full, "too many"},
		{"add of different samples", nil, func(b *builder) {
			op(b, "IsNaN", []string{"x"}, "n1")
			op(b, "Transpose", []string{"x"}, "t", a("perm", []int{1, 0, 2}))
			op(b, "IsNaN", []string{"t"}, "n2")
			op(b, "Add", []string{"n1", "n2"}, "y")
		}, 0, "mixing"},
		{"where of different samples", nil, func(b *builder) {
			op(b, "IsNaN", []string{"x"}, "n1")
			op(b, "Transpose", []string{"x"}, "t", a("perm", []int{1, 0, 2}))
			op(b, "IsNaN", []string{"t"}, "n2")
			op(b, "Where", []string{"n1", "n2", "n1"}, "y")
		}, 0, "mixing"},
		{"where of constants", nil, func(b *builder) { op(b, "Where", []string{"m", "m", "f4"}, "c") }, 0, "do not fit"},
		{"where of many constants", nil, func(b *builder) { op(b, "Where", []string{"m", "m", "m"}, "c") }, full, "too many"},
		{"where yes", nil, func(b *builder) { op(b, "Where", []string{"x", "f3", "m"}, "y") }, 0, "do not fit"},
		{"where no", nil, func(b *builder) { op(b, "Where", []string{"x", "x", "f3"}, "y") }, 0, "do not fit"},
		{"where rest", nil, func(b *builder) { op(b, "Where", []string{"f5", "x", "x"}, "y") }, full, "too many"},
		{"product of constants", nil, func(b *builder) { op(b, "MatMul", []string{"m1", "mt"}, "c") }, 0, "large constants"},
		{"product with a row", nil, func(b *builder) { op(b, "MatMul", []string{"f4", "x"}, "y") }, 0, "the shapes"},
		{"product with values for every sample", nil, func(b *builder) { op(b, "MatMul", []string{"x", "w253"}, "y") }, 0, "every sample"},
		{"product of stacks", nil, func(b *builder) {
			op(b, "Reshape", []string{"x", "r2225"}, "r")
			op(b, "MatMul", []string{"r", "w356"}, "y")
		}, 0, "do not fit"},
		{"gemm shapes", []int{4}, func(b *builder) { op(b, "Gemm", []string{"x", "m"}, "y") }, 0, "the shapes"},
		{"gemm bias input", []int{4}, func(b *builder) { op(b, "Gemm", []string{"x", "w43", "x"}, "y", a("transB", 0)) }, 0, "constant"},
		{"gemm bias", []int{4}, func(b *builder) { op(b, "Gemm", []string{"x", "w43", "f4"}, "y") }, 0, "a bias"},

		{"elu", nil, func(b *builder) { op(b, "Elu", []string{"m"}, "c") }, full, "too many"},
		{"reduce l1", nil, func(b *builder) { op(b, "ReduceL1", []string{"m"}, "c") }, full, "too many"},
		{"arg max", nil, func(b *builder) { op(b, "ArgMax", []string{"m"}, "c") }, full, "too many"},
		{"cumulative sum", nil, func(b *builder) { op(b, "CumSum", []string{"x", "i1"}, "y") }, full, "too many"},
		{"tile", nil, func(b *builder) {
			list(t, b, "twice", 2, 1)
			op(b, "Tile", []string{"m", "twice"}, "c")
		}, full, "too many"},
		{"one hot", nil, func(b *builder) {
			b.weight("onoff", []int{2}, 0, 1)
			op(b, "OneHot", []string{"i34", "d3", "onoff"}, "c")
		}, full, "too many"},
		{"one pixel", []int{1, 4, 5}, func(b *builder) {
			list(t, b, "sizes", 1, 1, 4, 1)
			op(b, "Resize", []string{"x", "", "", "sizes"}, "y", a("coordinate_transformation_mode", "align_corners"))
		}, 0, ""},
		{"large image", []int{1, 1, 2048}, func(b *builder) {
			list(t, b, "sizes", 1, 1, 1, 1<<16)
			op(b, "Resize", []string{"x", "", "", "sizes"}, "y", a("mode", "linear"))
		}, 0, "of this size"},
		{"resize", []int{1, 4, 5}, func(b *builder) {
			list(t, b, "sizes", 1, 1, 4, 10)
			op(b, "Resize", []string{"x", "", "", "sizes"}, "y", a("mode", "linear"))
		}, full, "too many"},

		{"groups over a sequence", nil, func(b *builder) {
			b.weight("g", []int{2, 2, 1}, 1, 2, 3, 4)
			op(b, "Conv", []string{"x", "g", "x"}, "y", a("group", 2))
		}, 0, "constant"},
		{"filters with large gaps", []int{1, 2, 65537}, func(b *builder) {
			b.weight("g", []int{1, 1, 2, 2}, 1, 2, 3, 4)
			op(b, "Conv", []string{"x", "g"}, "y", a("dilations", []int{1, 1 << 16}))
		}, 0, "gaps"},
		{"filters with gaps", []int{1, 4, 5}, func(b *builder) {
			b.weight("g", []int{1, 1, 2, 2}, 1, 2, 3, 4)
			op(b, "Conv", []string{"x", "g"}, "y", a("dilations", []int{1, 2}))
		}, full, "too many"},
		{"transposed with extra border", []int{1, 4, 5}, func(b *builder) {
			b.weight("g", []int{1, 1, 2, 2}, 1, 2, 3, 4)
			op(b, "ConvTranspose", []string{"x", "g"}, "y", a("output_padding", []int{1, 1}))
		}, 0, "these settings"},
		{"transposed without extra border", []int{1, 4, 5}, func(b *builder) {
			b.weight("g", []int{1, 1, 2, 2}, 1, 2, 3, 4)
			op(b, "ConvTranspose", []string{"x", "g"}, "y", a("output_padding", []int{0, 0}))
		}, 0, ""},
		{"groups over volumes", []int{2, 3, 3, 3}, func(b *builder) {
			b.weight("g", []int{2, 1, 1, 1, 1}, 1, 2)
			op(b, "Conv", []string{"x", "g"}, "y", a("group", 2))
		}, 0, "volumes in 2 groups"},
		{"many windows", []int{1, 1 << 20}, func(b *builder) {
			op(b, "MaxPool", []string{"x"}, "y", a("kernel_shape", []int{128}))
		}, 0, "windows"},
		{"averages over volumes", []int{1, 4, 4, 4}, func(b *builder) {
			op(b, "AveragePool", []string{"x"}, "y", a("kernel_shape", []int{2, 2, 2}), a("pads", []int{1, 1, 1, 1, 1, 1}))
		}, 0, "over volumes"},
		{"layer norm with other shifts", nil, func(b *builder) {
			op(b, "LayerNormalization", []string{"x", "f3", "f4"}, "y")
		}, 0, "invalid file"},
		{"no axes", nil, func(b *builder) {
			op(b, "ReduceSum", []string{"x"}, "s", a("noop_with_empty_axes", 1))
			op(b, "Add", []string{"x", "s"}, "y")
		}, 0, ""},
		{"reduce l2", nil, func(b *builder) { op(b, "ReduceL2", []string{"m"}, "c") }, full, "too many"},
		{"reduce l2 root", nil, func(b *builder) { op(b, "ReduceL2", []string{"m"}, "c") }, full - 6, "too many"},
		{"recurrent layout", nil, func(b *builder) {
			op(b, "GRU", []string{"x", "x", "x"}, "y", a("layout", 1), a("linear_before_reset", 1))
		}, 0, "constant"},
		{"recurrent weights", nil, func(b *builder) {
			op(b, "GRU", []string{"x", "m", "m"}, "y", a("layout", 1), a("hidden_size", 2), a("linear_before_reset", 1))
		}, 0, "wrong number"},
		{"sequence lengths", nil, func(b *builder) {
			op(b, "GRU", []string{"x", "m", "m", "", "len"}, "y", a("layout", 1), a("hidden_size", 2), a("linear_before_reset", 1))
		}, 0, "wrong number"},
		{"other sequence lengths", nil, func(b *builder) {
			op(b, "GRU", []string{"x", "m", "m", "", "len2"}, "y", a("layout", 1), a("hidden_size", 2), a("linear_before_reset", 1))
		}, 0, "different length"},
		{"peepholes", nil, func(b *builder) {
			op(b, "LSTM", []string{"x", "m", "m", "", "", "", "", "m"}, "y", a("layout", 1), a("hidden_size", 2))
		}, 0, "these settings"},

		{"one part", nil, func(b *builder) {
			op(b, "Split", []string{"x"}, "s", a("axis", 1))
			op(b, "Mul", []string{"s", "x"}, "y")
		}, 0, ""},
		{"concat", nil, func(b *builder) { op(b, "Concat", []string{"m", "m"}, "c") }, full, "too many"},
		{"expand with samples", nil, func(b *builder) { op(b, "Expand", []string{"x", "b111"}, "y") }, 0, "mixing"},
		{"expand", nil, func(b *builder) { op(b, "Expand", []string{"m", "s423"}, "c") }, full, "too many"},
		{"flatten from the end", nil, func(b *builder) { op(b, "Flatten", []string{"x"}, "y", a("axis", -1)) }, 0, "mixing"},
		{"flatten constants", nil, func(b *builder) {
			op(b, "Flatten", []string{"m45"}, "f", a("axis", 1))
			op(b, "Add", []string{"x", "f"}, "y")
		}, 0, ""},
		{"reshape samples", nil, func(b *builder) { op(b, "Reshape", []string{"x", "b45"}, "y") }, 0, "mixing"},
		{"concat of different samples", nil, func(b *builder) {
			op(b, "IsNaN", []string{"x"}, "n1")
			op(b, "Transpose", []string{"x"}, "t", a("perm", []int{1, 0, 2}))
			op(b, "IsNaN", []string{"t"}, "n2")
			op(b, "Concat", []string{"n1", "n2"}, "y", a("axis", 2))
		}, 0, "mixing"},
		{"gather nothing", nil, func(b *builder) { op(b, "Gather", []string{"x", "none"}, "y", a("axis", 1)) }, 0, "the shapes"},
		{"gather constants", nil, func(b *builder) { op(b, "Gather", []string{"m", "i0"}, "c") }, full, "too many"},
		{"gather for every sample", nil, func(b *builder) {
			op(b, "IsNaN", []string{"x"}, "n")
			op(b, "Cast", []string{"n"}, "i", a("to", kindInt64))
			b.weight("g3", []int{3}, 2, 3, 4)
			op(b, "Gather", []string{"g3", "i"}, "g")
			op(b, "Mul", []string{"x", "g"}, "y")
		}, 0, ""},

		{"softplus of constants", nil, func(b *builder) {
			op(b, "Softplus", []string{"f5"}, "s")
			op(b, "Mish", []string{"s"}, "t")
			op(b, "Add", []string{"x", "t"}, "y")
		}, 0, ""},
		{"constants that do not fit", nil, func(b *builder) { op(b, "Add", []string{"m", "f4"}, "c") }, 0, "do not fit"},
		{"too many constants", nil, func(b *builder) { op(b, "Add", []string{"wide", "long"}, "c") }, 0, "too many"},
		{"top k of constants", nil, func(b *builder) {
			op(b, "TopK", []string{"ties", "d3"}, "k", a("largest", 0))
			b.nodes[len(b.nodes)-1].string(2, "i")
			op(b, "Gather", []string{"x", "i"}, "y", a("axis", 2))
		}, 0, ""},
		{"output without input", nil, func(b *builder) { op(b, "Shape", []string{"x"}, "y") }, 0, "does not depend"},
		{"bias of filters", nil, func(b *builder) {
			b.weight("g", []int{1, 4, 1}, 1, 2, 3, 4)
			op(b, "Conv", []string{"x", "g", "f3"}, "y")
		}, 0, "3 values for"},
		{"mean of images", []int{2, 3, 3}, func(b *builder) {
			list(t, b, "axes", 2, 3)
			op(b, "ReduceMean", []string{"x", "axes"}, "y", a("keepdims", 0))
		}, 0, ""},
	} {
		b := paths(t, c.input)
		output = false
		if c.ops(b); !output { // the result c of constants must meet the input
			op(b, "Mul", []string{"x", "c"}, "y")
		}
		_, err := readAt(b, Config{}, c.folded)
		switch {
		case c.want == "" && err != nil:
			t.Errorf("%s: %v", c.name, err)
		case c.want != "" && (err == nil || !strings.Contains(err.Error(), c.want)):
			t.Errorf("%s: got %v, want %q", c.name, err, c.want)
		case errors.Is(err, ErrUnsupported) && errors.Is(err, ErrFormat):
			t.Errorf("%s: %v is both", c.name, err)
		}
	}
}

// Values with 8 bits that come from where they cannot.
func TestQuantizePaths(t *testing.T) {
	for _, c := range []struct {
		name string
		in   []string
		want string
	}{
		{"QuantizeLinear", []string{"x", "x"}, "the scale"},
		{"QuantizeLinear", []string{"x", "s", "x"}, "the zero"},
		{"DequantizeLinear", []string{"a", "s", "z3"}, "every channel"},
		{"QLinearMatMul", []string{"a", "s", "z", "q", "s2", "z2", "s", "z"}, "2 scales"},
		{"QLinearMatMul", []string{"a", "s", "z", "q", "s3", "z", "s", "z"}, "1 zeros for 3 scales"},
		{"QLinearMatMul", []string{"x", "s", "z", "q", "s", "z", "s", "z"}, "without a scale"},
		{"QLinearMatMul", []string{"q", "x", "z", "q", "s", "z", "s", "z"}, "the scale"},
		{"QLinearMatMul", []string{"q", "s", "x", "q", "s", "z", "s", "z"}, "the zero"},
		{"QLinearMatMul", []string{"a", "s", "z", "x", "s", "z", "s", "z"}, "without a scale"},
		{"QLinearMatMul", []string{"a", "s", "z", "q2", "s", "z", "s", "z"}, "the shapes"},
		{"QLinearMatMul", []string{"a", "s", "z", "q", "s", "z", "x", "z"}, "the scale"},
		{"QLinearMatMul", []string{"a", "s", "z", "q", "s", "z", "s3", "z3"}, "every channel"},
		{"QLinearConv", []string{"a", "s", "z", "q", "s", "z", "s", "z", "x"}, "the bias"},
		{"QLinearConv", []string{"q", "s3", "z3", "q", "s", "z", "s", "z", "b"}, "every channel"},
		{"MatMulInteger", []string{"a", "q", "z3"}, "every channel"},
		{"MatMulInteger", []string{"x", "q"}, "without a scale"},
		{"MatMulInteger", []string{"q", "q", "x"}, "the zero"},
		{"MatMulInteger", []string{"a", "x"}, "without a scale"},
		{"MatMulInteger", []string{"a", "q", "", "z2"}, "2 scales"},
	} {
		b := (&builder{}).port(11, "x", kindFloat, 0, 3).port(12, "y", kindFloat).weight("s", nil, 0.1).weight("s2", []int{2}, 0.1, 0.2).
			weight("s3", []int{3}, 0.1, 0.2, 0.3).weight("b", []int{3}, 1, 2, 3).whole("z", kindUint8, nil, 1).whole("z2", kindUint8, []int{2}, 1, 2).
			whole("z3", kindUint8, []int{3}, 1, 2, 3).whole("q", kindInt8, []int{3, 3}, 1, 2, 3, 4, 5, 6, 7, 8, 9).whole("q2", kindInt8, []int{2, 2}, 1, 2, 3, 4).
			op("QuantizeLinear", []string{"x", "s", "z"}, []string{"a"}).op(c.name, c.in, []string{"c"}).op("Mul", []string{"x", "c"}, []string{"y"})
		if _, err := b.read(Config{}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s %v: got %v, want %q", c.name, c.in, err, c.want)
		}
	}
}

// Parts of files that are unusual, but not wrong.
func TestDecodePaths(t *testing.T) {
	softmax := func() *builder {
		return (&builder{}).port(11, "x", kindFloat, 0, 2, 2).port(12, "y", kindFloat).op("Softmax", []string{"x"}, []string{"y"}, attribute{"axis", 1})
	}
	// The version of other operators does not change that of the standard ones.
	var set message
	set.string(1, "com.example")
	set.int(2, 1)
	b := message(softmax().bytes())
	b.bytes(8, set)
	n, err := Read(bytes.NewReader(b), Config{})
	if err != nil {
		t.Fatal(err)
	}
	if y := predict(t, n, 0, 5, 0, 5); !slices.Equal(y, []float32{0.5, 0.5, 0.5, 0.5}) {
		t.Errorf("other operators: %v", y)
	}
	// Entries of a shape other than dimensions are left out.
	var dims, samples, d, typ, tensor, p message
	samples.string(2, "N")
	d.int(1, 2)
	dims.bytes(1, samples)
	dims.bytes(1, d)
	dims.int(3, 7)
	tensor.int(1, kindFloat)
	tensor.bytes(2, dims)
	typ.bytes(1, tensor)
	p.string(1, "x")
	p.bytes(2, typ)
	s := (&builder{}).port(12, "y", kindFloat).op("Relu", []string{"x"}, []string{"y"})
	var in message
	in.bytes(11, p)
	s.ports = append(s.ports, in)
	if n, err := s.read(Config{}); err != nil || !slices.Equal(n.Input(), []int{2}) {
		t.Errorf("shape with other entries: %v", err)
	}

	sparse := softmax()
	var w message
	w.bytes(15, message{})
	sparse.ports = append(sparse.ports, w)
	broken := softmax()
	broken.nodes[0].bytes(5, message{0xff})
	for name, b := range map[string]*builder{"sparse weights": sparse, "setting": broken} {
		if _, err := b.read(Config{}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := sparse.read(Config{}); !errors.Is(err, ErrUnsupported) {
		t.Errorf("sparse weights: %v", err)
	}
}

// Weights that no layer takes are an error.
func TestWeightsThatBelongNowhere(t *testing.T) {
	f, err := decodeFile(small().bytes(), nil)
	if err != nil {
		t.Fatal(err)
	}
	r := &importer{file: f, values: map[string]value{}, users: map[string][]int{}, done: map[int]bool{}}
	out, err := r.run()
	if err != nil {
		t.Fatal(err)
	}
	for i := range r.params {
		if len(r.params[i]) > 0 {
			r.params[i]["other"] = []float32{1}
		}
	}
	if _, err := r.network(out); !errors.Is(err, ErrFormat) || !strings.Contains(err.Error(), "belong nowhere") {
		t.Errorf("%v", err)
	}
}

// A folder that cannot be listed hides the weights of a file in it.
func TestHiddenFolder(t *testing.T) {
	if os.Geteuid() == 0 {
		t.Skip("the superuser opens every folder")
	}
	if runtime.GOOS == "js" {
		t.Skip("the file system of WebAssembly has no rights of folders")
	}
	dir := filepath.Join(t.TempDir(), "hidden")
	if err := os.Mkdir(dir, 0o700); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(dir, "m.onnx")
	if err := os.WriteFile(path, outside("w.bin", "", "").bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := os.Chmod(dir, 0o100); err != nil {
		t.Fatal(err)
	}
	defer func() { _ = os.Chmod(dir, 0o700) }()
	if _, err := Load(path, Config{}); !errors.Is(err, os.ErrPermission) {
		t.Errorf("%v", err)
	}
}
