package onnx

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// builder writes files for tests that the Python packages cannot write or that
// are wrong on purpose.
type builder struct {
	nodes, weights, ports []message
	version               int
	metadata              map[string]string
}

func (b *builder) op(op string, in, out []string, settings ...attribute) *builder {
	g := graph{}
	g.node(op, in, out[0], settings...)
	m := g.nodes[0]
	for _, name := range out[1:] {
		m.string(2, name)
	}
	b.nodes = append(b.nodes, m)
	return b
}

func (b *builder) weight(name string, shape []int, v ...float32) *builder {
	g := graph{}
	g.floats(name, values{shape, v})
	b.weights = append(b.weights, g.constants[0])
	return b
}

func (b *builder) port(field int, name string, kind int, shape ...int) *builder {
	var dims, t, inner, p message
	for _, d := range shape {
		var e message
		if d > 0 {
			e.int(1, int64(d))
		} else {
			e.string(2, "N")
		}
		dims.bytes(1, e)
	}
	t.int(1, int64(kind))
	if shape != nil {
		t.bytes(2, dims)
	}
	inner.bytes(1, t)
	p.string(1, name)
	p.bytes(2, inner)
	var m message
	m.bytes(field, p)
	b.ports = append(b.ports, m)
	return b
}

func (b *builder) bytes() []byte {
	var g, m, set message
	for _, n := range b.nodes {
		g.bytes(1, n)
	}
	for _, w := range b.weights {
		g.bytes(5, w)
	}
	for _, p := range b.ports {
		g = append(g, p...)
	}
	set.int(2, int64(max(b.version, 17)))
	m.bytes(7, g)
	m.bytes(8, set)
	for k, v := range b.metadata {
		var e message
		e.string(1, k)
		e.string(2, v)
		m.bytes(14, e)
	}
	return m
}

func (b *builder) read(c Config) (*nn.Network, error) { return Read(bytes.NewReader(b.bytes()), c) }

// small is a network with two layers: y = softmax(relu(x·v)·w + b).
func small() *builder {
	b := &builder{}
	b.port(11, "x", kindFloat, 0, 2).port(12, "y", kindFloat).port(12, "h", kindFloat)
	b.weight("v", []int{2, 3}, 1, 2, 3, 4, 5, 6).weight("vb", []int{3}, 0, 0, 1)
	b.weight("w", []int{3, 2}, 1, -1, 0.5, 2, -1, 1).weight("b", []int{2}, 0.1, 0.2)
	b.op("MatMul", []string{"x", "v"}, []string{"a"}).op("Add", []string{"a", "vb"}, []string{"a1"}).op("Relu", []string{"a1"}, []string{"h"})
	return b.op("MatMul", []string{"h", "w"}, []string{"c"}).op("Add", []string{"c", "b"}, []string{"d"}).op("Softmax", []string{"d"}, []string{"y"})
}

func predict(t *testing.T, n *nn.Network, v ...float32) []float32 {
	t.Helper()
	x, err := tensor.FromSlice(v, n.Input()...)
	if err != nil {
		t.Fatal(err)
	}
	y, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	return y
}

func TestConfig(t *testing.T) {
	n, err := small().read(Config{})
	if err != nil {
		t.Fatal(err)
	}
	if y := predict(t, n, 1, 1); math.Abs(float64(y[0]+y[1]-1)) > 1e-6 {
		t.Errorf("softmax: %v", y)
	}
	// Labels make the softmax superfluous.
	if n, err = small().read(Config{Labels: []string{"no", "yes"}}); err != nil {
		t.Fatal(err)
	}
	// h = (5, 7, 10), so y = (5+3.5-10+0.1, -5+14+10+0.2)
	if y := predict(t, n, 1, 1); math.Abs(float64(y[0]+1.4)) > 1e-5 || math.Abs(float64(y[1]-19.2)) > 1e-5 {
		t.Errorf("raw outputs: %v", y)
	}
	// Any result can be the output.
	for _, name := range []string{"h", "a1"} {
		if n, err = small().read(Config{Output: name}); err != nil {
			t.Fatal(err)
		}
		if y := predict(t, n, 1, 1); !slices.Equal(y, []float32{5, 7, 10}) {
			t.Errorf("%s: %v", name, y)
		}
	}
	// Labels and temperature of files from this package.
	b := small()
	b.metadata = map[string]string{"labels": `["a","b"]`, "temperature": "2"}
	if n, err = b.read(Config{}); err != nil || !slices.Equal(n.Labels(), []string{"a", "b"}) || n.Temperature() != 2 {
		t.Errorf("%v %v", n, err)
	}
	for name, metadata := range map[string]map[string]string{"labels": {"labels": "{"}, "temperature": {"temperature": "-1"}} {
		b := small()
		b.metadata = metadata
		if _, err = b.read(Config{}); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v", name, err)
		}
	}
}

func TestConfigErrors(t *testing.T) {
	open := func() *builder {
		return (&builder{}).port(11, "x", kindInt64, 0, 0).port(11, "m", kindBool, 0, 3).port(12, "y", kindFloat).
			weight("w", []int{4, 2}, 1, 2, 3, 4, 5, 6, 7, 8).op("Gather", []string{"w", "x"}, []string{"e"}).
			op("Cast", []string{"m"}, []string{"m1"}, attribute{"to", kindFloat}).op("Unsqueeze", []string{"m1", "axis"}, []string{"m2"}).
			op("Mul", []string{"e", "m2"}, []string{"y"})
	}
	withAxis := func() *builder {
		b := open()
		g := graph{}
		name := g.ints(2)
		b.weights = append(b.weights, g.constants[0])
		b.nodes = nil
		return b.op("Gather", []string{"w", "x"}, []string{"e"}).op("Cast", []string{"m"}, []string{"m1"}, attribute{"to", kindFloat}).
			op("Unsqueeze", []string{"m1", name}, []string{"m2"}).op("Mul", []string{"e", "m2"}, []string{"y"})
	}
	n, err := withAxis().read(Config{Inputs: map[string][]int{"x": {3}}, Fixed: map[string]float64{"m": 1}})
	if err != nil {
		t.Fatal(err)
	}
	if y := predict(t, n, 1, 0, 3); !slices.Equal(y, []float32{3, 4, 1, 2, 7, 8}) {
		t.Errorf("fixed input: %v", y)
	}
	if n, err = withAxis().read(Config{Inputs: map[string][]int{"x": {3}}}); err != nil {
		t.Fatal(err)
	}
	if y := predict(t, n, 1, 0, 3, 1, 0, 1); !slices.Equal(y, []float32{3, 4, 0, 0, 7, 8}) {
		t.Errorf("two inputs: %v", y)
	}
	relu := func(kind int, shape ...int) *builder {
		return (&builder{}).port(11, "x", kind, shape...).port(12, "y", kindFloat).op("Relu", []string{"x"}, []string{"y"})
	}
	for want, f := range map[string]func() (*nn.Network, error){
		"open dimension":  func() (*nn.Network, error) { return withAxis().read(Config{}) },
		`does not exist`:  func() (*nn.Network, error) { return open().read(Config{Inputs: map[string][]int{"x": {3}}}) },
		`no input "z"`:    func() (*nn.Network, error) { return small().read(Config{Inputs: map[string][]int{"z": {3}}}) },
		`no input "q"`:    func() (*nn.Network, error) { return small().read(Config{Fixed: map[string]float64{"q": 3}}) },
		`no result "z"`:   func() (*nn.Network, error) { return small().read(Config{Output: "z"}) },
		"does not depend": func() (*nn.Network, error) { return small().read(Config{Fixed: map[string]float64{"x": 1}}) },
		"unique":          func() (*nn.Network, error) { return small().read(Config{Labels: []string{"a", "a"}}) },
		"no shape":        func() (*nn.Network, error) { return relu(kindFloat).read(Config{}) },
		"too large":       func() (*nn.Network, error) { return relu(kindFloat, 1, 1<<20, 1<<9).read(Config{}) },
		"type 8":          func() (*nn.Network, error) { return relu(8, 1, 2).read(Config{}) },
		"no operators": func() (*nn.Network, error) {
			return relu(kindFloat, 0, 2).op("Identity", []string{"x"}, []string{"i"}).read(Config{Output: "i"})
		},
		"no layer with weights": func() (*nn.Network, error) { return relu(kindFloat, 0, 2).read(Config{Head: []nn.Layer{nn.Dense(2)}}) },
		"exists twice":          func() (*nn.Network, error) { return relu(kindFloat, 0, 2).weight("y", []int{1}, 2).read(Config{}) },
		"inside of others":      func() (*nn.Network, error) { return withSubgraph().read(Config{}) },
		"no output":             func() (*nn.Network, error) { return (&builder{}).port(11, "x", kindFloat, 0, 2).read(Config{}) },
		"no graph":              func() (*nn.Network, error) { return Read(bytes.NewReader(nil), Config{}) },
		"use Load":              func() (*nn.Network, error) { return outside("w.bin", "", "").read(Config{}) },
		"broken":                func() (*nn.Network, error) { return Read(brokenReader{}, Config{}) },
	} {
		if _, err := f(); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v, want %q", err, want)
		}
	}
}

type brokenReader struct{}

func (brokenReader) Read([]byte) (int, error) { return 0, errors.New("broken") }

func withSubgraph() *builder {
	b := (&builder{}).port(11, "x", kindFloat, 0, 2).port(12, "y", kindFloat).op("If", []string{"x"}, []string{"y"})
	var a message
	a.string(1, "then_branch")
	a.bytes(6, message{})
	b.nodes[0].bytes(5, a)
	return b
}

// outside is a model whose weights are in another file.
func outside(file, offset, length string) *builder {
	var w message
	w.int(1, 2)
	w.int(2, kindFloat)
	w.string(8, "w")
	for k, v := range map[string]string{"location": file, "offset": offset, "length": length} {
		if v == "" {
			continue
		}
		var e message
		e.string(1, k)
		e.string(2, v)
		w.bytes(13, e)
	}
	w.int(14, 1)
	b := (&builder{}).port(11, "x", kindFloat, 0, 2).port(12, "y", kindFloat).op("Mul", []string{"x", "w"}, []string{"y"})
	b.weights = append(b.weights, w)
	return b
}

func TestWeightsInAnotherFile(t *testing.T) {
	dir := t.TempDir()
	weights := binary.LittleEndian.AppendUint32(make([]byte, 4), math.Float32bits(2))
	weights = binary.LittleEndian.AppendUint32(weights, math.Float32bits(3))
	secret := filepath.Join(filepath.Dir(dir), "secret.bin")
	for path, b := range map[string][]byte{filepath.Join(dir, "w.bin"): weights, secret: weights, filepath.Join(dir, "m.onnx"): outside("w.bin", "4", "8").bytes()} {
		if err := os.WriteFile(path, b, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	n, err := Load(filepath.Join(dir, "m.onnx"), Config{})
	if err != nil {
		t.Fatal(err)
	}
	if y := predict(t, n, 1, 1); !slices.Equal(y, []float32{2, 3}) {
		t.Errorf("%v", y)
	}
	for name, b := range map[string]*builder{
		"outside of the folder": outside("../secret.bin", "4", "8"), "whole path": outside(secret, "4", "8"), "no such file": outside("v.bin", "", ""),
		"too short": outside("w.bin", "8", "8"), "negative": outside("w.bin", "-4", ""), "no number": outside("w.bin", "x", ""), "length": outside("w.bin", "", "4"),
	} {
		if err := os.WriteFile(filepath.Join(dir, "bad.onnx"), b.bytes(), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(filepath.Join(dir, "bad.onnx"), Config{}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := Load(filepath.Join(dir, "none.onnx"), Config{}); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("no file: %v", err)
	}
}

// An imported network learns a new task: all layers, or only a new last one.
func TestFineTune(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	x, err := tensor.New(64, 2)
	if err != nil {
		t.Fatal(err)
	}
	classes := make([]int, 64)
	for i := range classes {
		a, b := rng.Float32(), rng.Float32()
		x.Data()[2*i], x.Data()[2*i+1] = a, b
		if a > b {
			classes[i] = 1
		}
	}
	set, err := data.Classification(x, classes)
	if err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]Config{
		"all layers": {Labels: []string{"smaller", "larger"}, Rand: rng},
		"new head":   {Labels: []string{"smaller", "larger"}, Head: []nn.Layer{nn.BatchNorm(), nn.Dense(8), nn.ReLU(), nn.Dense(2)}, Rand: rng},
	} {
		n, err := small().read(c)
		if err != nil {
			t.Fatal(name, err)
		}
		if c.Head != nil {
			if err := n.Freeze("0"); err != nil {
				t.Fatal(err)
			}
		}
		if _, err := nn.Fit(context.Background(), n, set, nil, nn.FitConfig{Epochs: 60, LearningRate: 0.02, Rand: rng}); err != nil {
			t.Fatal(name, err)
		}
		e, err := nn.Evaluate(context.Background(), n, set)
		if err != nil || e.Accuracy < 0.9 {
			t.Errorf("%s: %+v %v", name, e, err)
		}
	}
}

// The operators say what is wrong instead of failing later.
func TestOperatorErrors(t *testing.T) {
	type op struct {
		name     string
		in       []string
		settings []attribute
	}
	list := func(b *builder, name string, v ...int) {
		g := graph{}
		g.ints(v...)
		m := g.constants[0]
		// The name of the constant is the last field.
		var w message
		all, err := entries(m)
		if err != nil {
			t.Fatal(err)
		}
		for _, e := range all {
			switch {
			case e.id == 8:
				w.string(8, name)
			case e.wire == 0:
				w.int(e.id, int64(e.number))
			default:
				w.bytes(e.id, e.data)
			}
		}
		b.weights = append(b.weights, w)
	}
	a := func(name string, v any) attribute { return attribute{name, v} }
	for _, c := range []struct {
		want string
		op   op
	}{
		{"0 inputs", op{"Relu", nil, nil}}, {"1 inputs", op{"Add2", []string{"x"}, nil}}, {"1 inputs", op{"Sub", []string{"x"}, nil}},
		{"type of", op{"Constant", nil, []attribute{a("value_string", "a")}}}, {"constants of the type", op{"Constant", nil, []attribute{a("value_string", "a")}}},
		{"must be constant", op{"Range", []string{"x", "i0", "i0"}, nil}}, {"this range", op{"Range", []string{"i34", "i0", "i0"}, nil}}, {"over the samples", op{"Range", []string{"i0", "big", "i1"}, nil}},
		{"must be constant", op{"Trilu", []string{"x"}, nil}}, {"other than a matrix", op{"Trilu", []string{"i34"}, nil}}, {"this diagonal", op{"Trilu", []string{"m", "x"}, nil}},
		{"all samples", op{"Size", []string{"x"}, nil}}, {"must be constant", op{"ConstantOfShape", []string{"x"}, nil}}, {"too large", op{"ConstantOfShape", []string{"huge"}, nil}},
		{"number of samples", op{"ConstantOfShape", []string{"minus"}, nil}}, {"type 8", op{"Cast", []string{"x"}, []attribute{a("to", 8)}}},
		{"one constant number", op{"Pow", []string{"x", "f3"}, nil}}, {"do not fit", op{"Add", []string{"x", "f3"}, nil}}, {"do not fit", op{"Add", []string{"f3", "m"}, nil}},
		{"by zero", op{"Div", []string{"i34", "i0"}, nil}}, {"must be constant", op{"Clip", []string{"x", "x"}, nil}}, {"these limits", op{"Clip", []string{"x", "f3"}, nil}},
		{"limits 2", op{"Clip", []string{"x"}, []attribute{a("min", float32(2)), a("max", float32(1))}}}, {"slope", op{"LeakyRelu", []string{"x"}, []attribute{a("alpha", float32(2))}}},
		{"constant values", op{"Gelu", []string{"m"}, nil}}, {"constant values", op{"Softmax", []string{"m"}, nil}}, {"no dimension 9", op{"Softmax", []string{"x"}, []attribute{a("axis", 9)}}},
		{"the shapes", op{"MatMul", []string{"x", "f3"}, nil}}, {"the shapes", op{"MatMul", []string{"x", "m"}, nil}}, {"the shapes", op{"MatMul", []string{"f3", "x"}, nil}},
		{"must be constant", op{"Gemm", []string{"x", "x"}, nil}}, {"the shapes", op{"Gemm", []string{"x", "m"}, nil}}, {"invalid file", op{"Reshape", []string{"x"}, nil}},
		{"must be constant", op{"Reshape", []string{"x", "x"}, nil}}, {"new shape", op{"Reshape", []string{"x", "minus2"}, nil}}, {"cannot get", op{"Reshape", []string{"m", "i34"}, nil}},
		{"mixing", op{"Flatten", []string{"x"}, []attribute{a("axis", 2)}}}, {"invalid file", op{"Unsqueeze", []string{"x"}, nil}}, {"must be constant", op{"Unsqueeze", []string{"x", "x"}, nil}},
		{"dimensions [9]", op{"Unsqueeze", []string{"x", "i9"}, nil}}, {"size 4", op{"Squeeze", []string{"x", "i1"}, nil}}, {"order", op{"Transpose", []string{"x"}, []attribute{a("perm", []int{0, 0, 1})}}},
		{"must be constant", op{"Expand", []string{"x", "x"}, nil}}, {"do not fit", op{"Expand", []string{"x", "i34"}, nil}}, {"the shapes", op{"Concat", []string{"x", "f3"}, nil}},
		{"joining samples", op{"Concat", []string{"x", "x"}, nil}}, {"do not fit", op{"Concat", []string{"x", "m1"}, []attribute{a("axis", 1)}}},
		{"across the samples", op{"Gather", []string{"x", "i0"}, nil}}, {"entry 9 of 4", op{"Gather", []string{"x", "i9"}, []attribute{a("axis", 1)}}},
		{"must be constant", op{"Gather", []string{"x", "x"}, []attribute{a("axis", 1)}}}, {"the shapes", op{"Gather", []string{"m", "x"}, nil}},
		{"invalid file", op{"Slice", []string{"x"}, nil}}, {"must be constant", op{"Slice", []string{"x", "x", "i0"}, nil}}, {"must be constant", op{"Slice", []string{"x", "i0", "i0", "x"}, nil}},
		{"must be constant", op{"Slice", []string{"x", "i0", "i0", "i1", "x"}, nil}}, {"invalid file", op{"Slice", []string{"x", "i0", "i0", "i34"}, nil}}, {"without values", op{"Slice", []string{"x", "i0", "i0", "i1"}, nil}},
		{"invalid file", op{"Slice", []string{"x", "i0", "i9", "i1", "i0"}, nil}}, {"without values", op{"Slice", []string{"x", "i9", "i0", "i1", "i34a"}, nil}}, {"no dimension 9", op{"Slice", []string{"x", "i0", "i1", "i9"}, nil}},
		{"invalid file", op{"Pad", []string{"x"}, nil}}, {"must be constant", op{"Pad", []string{"x", "i0", "", "x"}, nil}}, {"borders", op{"Pad", []string{"x", "i34"}, nil}},
		{"invalid file", op{"Pad", []string{"x", "six", "f3"}, nil}}, {"across the samples", op{"Pad", []string{"x", "six"}, nil}}, {"borders of", op{"Pad", []string{"x", "pminus"}, nil}},
		{"type wrap", op{"Pad", []string{"x", "p1"}, []attribute{a("mode", "wrap")}}}, {"type reflect", op{"Pad", []string{"x", "p9"}, []attribute{a("mode", "reflect")}}},
		{"must be constant", op{"ReduceSum", []string{"x", "x"}, nil}}, {"across the samples", op{"ReduceMean", []string{"x"}, nil}}, {"invalid file", op{"ReduceMean", []string{"x"}, []attribute{a("axes", []int{1, 1})}}},
		{"this operator", op{"ReduceProd", []string{"x"}, []attribute{a("axes", []int{1})}}}, {"the shape", op{"GlobalMaxPool", []string{"m"}, nil}},
		{"must be constant", op{"Conv", []string{"x", "x"}, nil}}, {"weights of the shape", op{"Conv", []string{"x", "m"}, nil}}, {"windows of the shape", op{"MaxPool", []string{"m"}, []attribute{a("kernel_shape", []int{1})}}},
		{"invalid file", op{"MaxPool", []string{"x"}, []attribute{a("kernel_shape", []int{1}), a("strides", []int{1, 1})}}}, {"windows of", op{"MaxPool", []string{"x"}, []attribute{a("kernel_shape", []int{0})}}},
		{"invalid file", op{"MaxPool", []string{"x"}, []attribute{a("kernel_shape", []int{1}), a("pads", []int{1})}}}, {"auto_pad", op{"MaxPool", []string{"x"}, []attribute{a("kernel_shape", []int{1}), a("auto_pad", "BEST")}}},
		{"borders of", op{"MaxPool", []string{"x"}, []attribute{a("kernel_shape", []int{1}), a("pads", []int{-1, 0})}}}, {"larger than the input", op{"MaxPool", []string{"x"}, []attribute{a("kernel_shape", []int{9})}}},
		{"averages", op{"AveragePool", []string{"x"}, []attribute{a("kernel_shape", []int{2}), a("pads", []int{1, 1})}}}, {"incomplete windows", op{"AveragePool", []string{"x"}, []attribute{a("kernel_shape", []int{2}), a("strides", []int{2}), a("ceil_mode", 1)}}},
		{"in 4 groups", op{"Conv", []string{"x", "depth"}, []attribute{a("group", 4)}}}, {"invalid file", op{"Conv", []string{"x", "cw"}, []attribute{a("group", 3)}}}, {"must be constant", op{"Conv", []string{"x", "cw", "x"}, nil}},
		{"these settings", op{"ConvTranspose", []string{"x", "depth"}, nil}}, {"auto_pad", op{"ConvTranspose", []string{"x", "cw"}, []attribute{a("auto_pad", "SAME_UPPER")}}},
		{"the shape", op{"Resize", []string{"x"}, nil}}, {"the shape", op{"BatchNormalization", []string{"m", "f3", "f3", "f3", "f3"}, nil}}, {"must be constant", op{"BatchNormalization", []string{"x", "x", "f3", "f3", "f3"}, nil}},
		{"channels", op{"BatchNormalization", []string{"x", "f3", "f3", "f3", "f3"}, nil}}, {"the shape", op{"LayerNormalization", []string{"m", "f3"}, nil}}, {"must be constant", op{"LayerNormalization", []string{"x", "x"}, nil}},
		{"must be constant", op{"LayerNormalization", []string{"x", "f3", "x"}, nil}}, {"across the samples", op{"LayerNormalization", []string{"x", "f3"}, []attribute{a("axis", 0)}}}, {"invalid file", op{"LayerNormalization", []string{"x", "m"}, nil}},
		{"do not fit", op{"LayerNormalization", []string{"x", "f4"}, nil}}, {"gains", op{"InstanceNormalization", []string{"x", "f3", "f3"}, nil}}, {"groups", op{"GroupNormalization", []string{"x", "f4", "f4"}, nil}},
		{"the shape", op{"GRU", []string{"m", "m", "m"}, nil}}, {"across the samples", op{"Split", []string{"x"}, nil}}, {"must be constant", op{"Split", []string{"x", "x"}, []attribute{a("axis", 1)}}},
		{"2 parts for 1", op{"Split", []string{"x", "i34"}, []attribute{a("axis", 1)}}}, {"parts [9]", op{"Split", []string{"x", "i9"}, []attribute{a("axis", 1)}}},
	} {
		b := (&builder{}).port(11, "x", kindFloat, 0, 4, 5).port(12, "y", kindFloat).weight("m", []int{2, 3}, 1, 2, 3, 4, 5, 6).weight("m1", []int{1, 2, 3}, 1, 2, 3, 4, 5, 6).
			weight("f3", []int{3}, 1, 2, 3).weight("f4", []int{4}, 1, 2, 3, 4).weight("depth", []int{4, 1, 1}, 1, 2, 3, 4).weight("cw", []int{1, 4, 1}, 1, 2, 3, 4)
		for name, v := range map[string][]int{"i0": {0}, "big": {batch}, "i1": {1}, "i9": {9}, "i34": {3, 4}, "i34a": {2}, "huge": {1 << 20, 1 << 10}, "minus": {-5}, "minus2": {-1, -1}, "six": {1, 0, 0, 0, 0, 0},
			"pminus": {0, -1, 0, 0, 0, 0}, "p1": {0, 1, 0, 0, 0, 0}, "p9": {0, 0, 9, 0, 0, 0}} {
			list(b, name, v...)
		}
		b.op(c.op.name, c.op.in, []string{"a"}, c.op.settings...).op("Mul", []string{"a", "x"}, []string{"y"})
		want := c.want
		if want == "type of" {
			want = "constants"
		}
		if c.op.name == "Add2" {
			want = "this operator"
		}
		if _, err := b.read(Config{}); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("%s %v %v: got %v, want %q", c.op.name, c.op.in, c.op.settings, err, want)
		}
	}
}

// Damaged files are an error, never a crash.
func TestDamagedFiles(t *testing.T) {
	whole := small().bytes()
	for i := range whole {
		_, _ = Read(bytes.NewReader(whole[:i]), Config{})
		b := slices.Clone(whole)
		b[i] ^= 0xff
		_, _ = Read(bytes.NewReader(b), Config{})
	}
}

func FuzzRead(f *testing.F) {
	for _, c := range operatorCases(f) {
		f.Add(c.Model)
	}
	f.Add(small().bytes())
	f.Fuzz(func(t *testing.T, b []byte) {
		n, err := Read(bytes.NewReader(b), Config{})
		if err != nil {
			return
		}
		size, err := tensor.Size(n.Input())
		if err != nil || size > 1<<16 || n.NumParams() > 1<<16 {
			return
		}
		x, err := tensor.New(n.Input()...)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = n.Predict(x) // may fail, but must not crash
	})
}
