package onnx

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
)

// own is a layer that only this test knows.
type own struct{}

func (own) Build(_ *nn.Builder, in []int) ([]int, error) { return in, nil }
func (own) Forward(_ *grad.Tape, x *grad.Var) *grad.Var  { return x }

// What cannot be exported is an error that tells the reason, and never a file
// that computes something else.
func TestWriteErrors(t *testing.T) {
	for _, c := range []struct {
		want   string
		input  []int
		layers []nn.Layer
	}{
		{"custom layers", []int{2}, []nn.Layer{nn.Dense(2), own{}}},
		{"custom layers", []int{2}, []nn.Layer{nn.Residual(own{})}},
	} {
		n, err := nn.New(nn.Config{Input: c.input, Layers: c.layers})
		if err != nil {
			t.Fatal(err)
		}
		if err := Write(io.Discard, n); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%T: got %v, want %q", c.layers[len(c.layers)-1], err, c.want)
		}
	}
	n, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	if err := n.AddLoRA(1, nil); err != nil {
		t.Fatal(err)
	}
	if err := Write(io.Discard, n); err == nil {
		t.Error("no error for LoRA that is not merged")
	}
	if err := Write(io.Discard, nil); err == nil {
		t.Error("no error without a network")
	}
}

func TestSaveErrors(t *testing.T) {
	dir := t.TempDir()
	good, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	bad, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{own{}}})
	if err != nil {
		t.Fatal(err)
	}
	if err := Save(filepath.Join(dir, "missing", "m.onnx"), good); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("missing folder: %v", err)
	}
	// A failure must leave the old file and nothing else.
	path := filepath.Join(dir, "m.onnx")
	if err := os.WriteFile(path, []byte("old"), 0o600); err != nil {
		t.Fatal(err)
	}
	if err := Save(path, bad); err == nil {
		t.Error("no error for a layer that cannot be exported")
	}
	files, err := os.ReadDir(dir)
	if b, _ := os.ReadFile(path); err != nil || len(files) != 1 || string(b) != "old" {
		t.Errorf("%d files, content %q, %v", len(files), b, err)
	}
}

// All ways to store numbers, and files whose numbers do not fit.
func TestArrays(t *testing.T) {
	array := func(kind int64, f func(m *message)) (*array, error) {
		var m message
		m.string(8, "w")
		m.int(1, 2)
		m.int(2, kind)
		f(&m)
		_, a, err := decodeArray(m, nil)
		return a, err
	}
	for _, c := range []struct {
		kind int64
		f    func(m *message)
	}{
		{kindInt64, func(m *message) { m.bytes(7, []byte{3, 5}) }},                        // packed
		{kindInt32, func(m *message) { m.int(5, 3); m.int(5, 5) }},                        // one by one
		{kindHalf, func(m *message) { m.int(5, 0x4200); m.int(5, 0x4500) }},               // 16 bits
		{kindUint8, func(m *message) { m.bytes(9, []byte{3, 5}) }},                        // raw
		{kindFloat, func(m *message) { m.bytes(4, []byte{0, 0, 64, 64, 0, 0, 160, 64}) }}, // packed
		{kindDouble, func(m *message) { m.bytes(10, []byte{0, 0, 0, 0, 0, 0, 8, 64, 0, 0, 0, 0, 0, 0, 20, 64}) }},
	} {
		if a, err := array(c.kind, c.f); err != nil || !slices.Equal(a.float32s(), []float32{3, 5}) {
			t.Errorf("type %d: %+v %v", c.kind, a, err)
		}
	}
	for name, c := range map[string]struct {
		kind int64
		f    func(m *message)
	}{
		"too few values":      {kindInt64, func(m *message) { m.int(7, 3) }},
		"too few bytes":       {kindFloat, func(m *message) { m.bytes(9, []byte{1, 2, 3}) }},
		"half a value":        {kindFloat, func(m *message) { m.bytes(4, []byte{1, 2, 3}) }},
		"number without end":  {kindInt64, func(m *message) { m.bytes(7, []byte{0xff}) }},
		"unknown type":        {8, func(m *message) { m.int(7, 3) }},
		"negative dimension":  {kindInt64, func(m *message) { m.int(1, -4) }},
		"too many values":     {kindInt64, func(m *message) { m.int(1, 1<<19); m.int(1, 1<<19) }},
		"damaged description": {kindInt64, func(m *message) { m.bytes(13, []byte{0xff}) }},
	} {
		if a, err := array(c.kind, c.f); err == nil {
			t.Errorf("%s: %+v", name, a)
		}
	}
	// The same damage in the settings of an operator.
	for id, b := range map[int][]byte{5: {0xff}, 7: {1, 2, 3}, 8: {0xff}} {
		var a, m message
		a.string(1, "x")
		a.bytes(id, b)
		m.bytes(5, a)
		if _, err := decodeOperator(m, nil); err == nil {
			t.Errorf("a damaged setting of type %d was accepted", id)
		}
	}
}

// Operators of other makers must not be confused with the standard ones.
func TestForeignOperator(t *testing.T) {
	b := (&builder{}).port(11, "x", kindFloat, 0, 2).port(12, "y", kindFloat).op("Relu", []string{"x"}, []string{"y"})
	b.nodes[0].string(7, "com.example")
	if _, err := b.read(Config{}); !errors.Is(err, ErrUnsupported) || !strings.Contains(err.Error(), "com.example.Relu") {
		t.Errorf("%v", err)
	}
	b = (&builder{}).port(11, "x", kindFloat, 0, 2).port(12, "y", kindFloat).op("Add", []string{"x", "z"}, []string{"y"})
	if _, err := b.read(Config{}); !errors.Is(err, ErrFormat) {
		t.Errorf("a value that does not exist: %v", err)
	}
}

// Before version 13, Softmax worked on all dimensions from one on together.
func TestOldSoftmax(t *testing.T) {
	b := (&builder{}).port(11, "x", kindFloat, 0, 2, 2).port(12, "y", kindFloat).op("Softmax", []string{"x"}, []string{"y"}, attribute{"axis", 1})
	data := b.bytes()
	n, err := Read(bytes.NewReader(data), Config{})
	if err != nil {
		t.Fatal(err)
	}
	if y := predict(t, n, 0, 5, 0, 5); !slices.Equal(y, []float32{0.5, 0.5, 0.5, 0.5}) {
		t.Errorf("new: %v", y)
	}
	old := bytes.Replace(data, []byte{2, 16, 17}, []byte{2, 16, 11}, 1) // the version of the operators
	if bytes.Equal(old, data) {
		t.Fatal("the version was not found")
	}
	if n, err = Read(bytes.NewReader(old), Config{}); err != nil {
		t.Fatal(err)
	}
	if y := predict(t, n, 1, 1, 1, 1); !slices.Equal(y, []float32{0.25, 0.25, 0.25, 0.25}) {
		t.Errorf("old: %v", y)
	}
}
