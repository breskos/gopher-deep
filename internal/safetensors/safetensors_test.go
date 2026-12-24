package safetensors

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

// file builds a file from a header and raw data.
func file(header string, data []byte) []byte {
	b := binary.LittleEndian.AppendUint64(nil, uint64(len(header)))
	return append(append(b, header...), data...)
}

func read(b []byte) (*File, error) { return Read(bytes.NewReader(b), int64(len(b))) }

func TestRoundTrip(t *testing.T) {
	var buf bytes.Buffer
	entries := []Entry{
		{Name: "b", Shape: []int{2, 2}, Data: []float32{1, 2, 3, float32(math.Inf(1))}},
		{Name: "a", Data: []float32{-5}},
	}
	if err := Write(&buf, map[string]string{"k": "v"}, entries); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "x.safetensors")
	if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	if f.Metadata["k"] != "v" || len(f.Tensors()) != 2 || f.Tensors()[0].Name != "a" {
		t.Errorf("%v %v", f.Metadata, f.Tensors())
	}
	for _, e := range entries {
		data, shape, err := f.Float32(e.Name)
		if err != nil || !slices.Equal(data, e.Data) || !slices.Equal(shape, e.Shape) {
			t.Errorf("%s: %v %v %v", e.Name, data, shape, err)
		}
	}
	if d, ok := f.Tensor("b"); !ok || d.NumElements() != 4 {
		t.Error("Tensor(b) is wrong")
	}
	if _, _, err := f.Float32("c"); err == nil {
		t.Error("missing tensor: no error")
	}
}

func TestInt8(t *testing.T) {
	var buf bytes.Buffer
	if err := Write(&buf, nil, []Entry{{Name: "x", Shape: []int{3}, Int8: []int8{-128, 0, 127}}, {Name: "y", Data: []float32{2}}}); err != nil {
		t.Fatal(err)
	}
	f, err := read(buf.Bytes())
	if err != nil {
		t.Fatal(err)
	}
	x, _, err := f.Float32("x")
	if d, _ := f.Tensor("x"); err != nil || d.DType != "I8" || !slices.Equal(x, []float32{-128, 0, 127}) {
		t.Errorf("%v %v %v", d, x, err)
	}
	if y, _, err := f.Float32("y"); err != nil || y[0] != 2 {
		t.Errorf("%v %v", y, err)
	}
}

func TestWriteErrors(t *testing.T) {
	one := []float32{1}
	for name, entries := range map[string][]Entry{
		"twice":    {{Name: "a", Data: one}, {Name: "a", Data: one}},
		"reserved": {{Name: "__metadata__", Data: one}},
		"length":   {{Name: "a", Shape: []int{2}, Data: one}},
	} {
		if err := Write(&bytes.Buffer{}, nil, entries); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestDataTypes(t *testing.T) {
	for dtype, raw := range map[string][]byte{
		"F16":  {0x00, 0xC0, 0x01, 0x00, 0x00, 0x7C},
		"BF16": {0x00, 0xC0, 0x80, 0x33, 0x80, 0x7F},
	} {
		f, err := read(file(`{"x":{"dtype":"`+dtype+`","shape":[3],"data_offsets":[0,6]}}`, raw))
		if err != nil {
			t.Fatal(err)
		}
		got, _, err := f.Float32("x")
		if err != nil || got[0] != -2 || math.Abs(float64(got[1])-5.960464e-08) > 1e-13 || !math.IsInf(float64(got[2]), 1) {
			t.Errorf("%s: %v %v", dtype, got, err)
		}
	}
	raw := binary.LittleEndian.AppendUint64(nil, math.Float64bits(0.5))
	f, err := read(file(`{"x":{"dtype":"F64","shape":[1],"data_offsets":[0,8]}}`, raw))
	if err != nil {
		t.Fatal(err)
	}
	if got, _, err := f.Float32("x"); err != nil || got[0] != 0.5 {
		t.Errorf("F64: %v %v", got, err)
	}
	f, err = read(file(`{"x":{"dtype":"I64","shape":[1],"data_offsets":[0,8]}}`, raw))
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := f.Float32("x"); !errors.Is(err, ErrUnsupported) {
		t.Errorf("I64: %v", err)
	}
	if Float16ToFloat32(0x8000) != 0 || Float16ToFloat32(0x3C00) != 1 {
		t.Error("wrong float16 values")
	}
}

func TestCorrupt(t *testing.T) {
	data := make([]byte, 8)
	for name, b := range map[string][]byte{
		"empty":       nil,
		"header size": binary.LittleEndian.AppendUint64(nil, 1<<40),
		"no JSON":     file(`{`, nil),
		"metadata":    file(`{"__metadata__":1}`, nil),
		"entry":       file(`{"x":1}`, nil),
		"offsets":     file(`{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,80]}}`, data),
		"shape":       file(`{"x":{"dtype":"F32","shape":[3],"data_offsets":[0,8]}}`, data),
		"negative":    file(`{"x":{"dtype":"F32","shape":[-2],"data_offsets":[0,8]}}`, data),
		"huge":        file(`{"x":{"dtype":"F32","shape":[2000000000,2000000000],"data_offsets":[0,8]}}`, data),
		"overlap":     file(`{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]},"y":{"dtype":"F32","shape":[1],"data_offsets":[4,8]}}`, data),
	} {
		if _, err := read(b); !errors.Is(err, ErrCorrupt) {
			t.Errorf("%s: got %v", name, err)
		}
	}
	if _, err := read(file(`{"x":{"dtype":"Q7","shape":[1],"data_offsets":[0,8]}}`, data)); !errors.Is(err, ErrUnsupported) {
		t.Errorf("data type: %v", err)
	}
	if _, err := Open(filepath.Join(t.TempDir(), "none")); err == nil {
		t.Error("missing file: no error")
	}
	path := filepath.Join(t.TempDir(), "bad")
	if err := os.WriteFile(path, []byte("no"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(path); !errors.Is(err, ErrCorrupt) {
		t.Errorf("Open: %v", err)
	}
}

func FuzzRead(f *testing.F) {
	var buf bytes.Buffer
	if err := Write(&buf, map[string]string{"k": "v"}, []Entry{{Name: "a", Shape: []int{2}, Data: []float32{1, 2}}}); err != nil {
		f.Fatal(err)
	}
	f.Add(buf.Bytes())
	f.Add(file(`{"x":{"dtype":"F16","shape":[2,1],"data_offsets":[0,4]}}`, make([]byte, 4)))
	f.Fuzz(func(t *testing.T, b []byte) {
		sf, err := read(b)
		if err != nil {
			return
		}
		for _, e := range sf.Tensors() {
			if v, _, err := sf.Float32(e.Name); err == nil && len(v) != e.NumElements() {
				t.Errorf("%q: %d values for %v", e.Name, len(v), e.Shape)
			}
		}
	})
}

func TestDamagedFiles(t *testing.T) {
	dir := t.TempDir()
	bad := filepath.Join(dir, "bad")
	if err := os.WriteFile(bad, []byte("short"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(bad); !errors.Is(err, ErrCorrupt) {
		t.Errorf("open: %v", err)
	}
	b := file(`{"x":{"dtype":"F32","shape":[2],"data_offsets":[0,8]}}`, make([]byte, 8))
	if _, err := Read(bytes.NewReader(b[:20]), int64(len(b))); !errors.Is(err, ErrCorrupt) {
		t.Errorf("cut header: %v", err)
	}
	f, err := Read(bytes.NewReader(b[:len(b)-3]), int64(len(b)))
	if err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil { // nothing was opened
		t.Error(err)
	}
	if _, _, err := f.Float32("x"); !errors.Is(err, ErrCorrupt) {
		t.Errorf("cut values: %v", err)
	}
	if err := f.Part("y", 0, nil); err == nil {
		t.Error("no error for an unknown tensor")
	}
	if err := f.Part("x", 1, make([]float32, 2)); err == nil {
		t.Error("no error for values behind the end")
	}
}
