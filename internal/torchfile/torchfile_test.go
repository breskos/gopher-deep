package torchfile

import (
	"archive/zip"
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestRead(t *testing.T) {
	base := []float32{0, 0.25, 0.5, 0.75, 1, 1.25, 1.5, 1.75, 2, 2.25, 2.5, 2.75}
	for _, file := range []string{"testdata/state.pt", "testdata/state_v2.pt"} {
		f, err := Open(file)
		if err != nil {
			t.Fatal(err)
		}
		want := map[string]struct {
			values []float32
			shape  []int
		}{
			"f32": {base, []int{3, 4}}, "f16": {base, []int{3, 4}}, "bf16": {base, []int{3, 4}}, "f64": {base, []int{3, 4}},
			"i64": {[]float32{0, 1, 2, 3, 4}, []int{5}}, "i32": {[]float32{-2, -1, 0, 1, 2}, []int{5}},
			"i16": {[]float32{0, 1, 2}, []int{3}}, "i8": {[]float32{-3, 4}, []int{2}}, "u8": {[]float32{200, 7}, []int{2}},
			"bool":       {[]float32{1, 0}, []int{2}},
			"transposed": {[]float32{0, 1, 2, 0.25, 1.25, 2.25, 0.5, 1.5, 2.5, 0.75, 1.75, 2.75}, []int{4, 3}},
			"part":       {[]float32{1.5, 1.75, 2.5, 2.75}, []int{2, 2}},
			"shared":     {base, []int{3, 4}},
			"scalar":     {[]float32{2.5}, []int{}},
			"param":      {base[:4], []int{4}},
		}
		if len(f.Names()) != len(want) || f.Has("not a tensor") || !f.Has("f32") {
			t.Fatalf("%s: names %v", file, f.Names())
		}
		for name, w := range want {
			got, shape, err := f.Float32(name)
			if err != nil {
				t.Fatal(name, err)
			}
			if !slices.Equal(got, w.values) || !slices.Equal(shape, w.shape) {
				t.Errorf("%s %s: %v %v, want %v %v", file, name, got, shape, w.values, w.shape)
			}
		}
		if _, _, err := f.Float32("nothing"); !errors.Is(err, ErrFormat) {
			t.Error(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
}

// archive writes a zip archive with the given entries.
func archive(t *testing.T, entries map[string][]byte) string {
	t.Helper()
	var buf bytes.Buffer
	w := zip.NewWriter(&buf)
	names := make([]string, 0, len(entries))
	for n := range entries {
		names = append(names, n)
	}
	slices.Sort(names)
	for _, n := range names {
		e, err := w.Create(n)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := e.Write(entries[n]); err != nil {
			t.Fatal(err)
		}
	}
	if err := w.Close(); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "file.bin")
	if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	return path
}

// The pickle of a dictionary with one tensor of four values of float32 in storage "0".
func onePickle(class string, shape, stride []byte) []byte {
	p := []byte{0x80, 2, '}', 'q', 0, '(', 'X', 1, 0, 0, 0, 'w', 'c'}
	p = append(p, "torch._utils\n_rebuild_tensor_v2\n"...)
	p = append(p, '(', '(', 'X', 7, 0, 0, 0)
	p = append(p, "storage"...)
	p = append(p, 'c')
	p = append(p, "torch\n"+class+"\n"...)
	p = append(p, 'X', 1, 0, 0, 0, '0', 'X', 3, 0, 0, 0)
	p = append(p, "cpu"...)
	p = append(p, 'K', 4, 't', 'Q', 'K', 0)
	p = append(p, shape...)
	p = append(p, stride...)
	p = append(p, 0x89, 'c')
	p = append(p, "collections\nOrderedDict\n"...)
	p = append(p, ')', 'R', 't', 'R', 'u', '.')
	return p
}

func TestHandMade(t *testing.T) {
	values := []byte{0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 0, 0, 128, 64} // 1 2 3 4
	path := archive(t, map[string][]byte{
		"m/data.pkl": onePickle("FloatStorage", []byte{'K', 2, 'K', 2, 0x86}, []byte{'K', 2, 'K', 1, 0x86}),
		"m/data/0":   values, "m/byteorder": []byte("little"),
	})
	f, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	got, shape, err := f.Float32("w")
	if err != nil || !slices.Equal(got, []float32{1, 2, 3, 4}) || !slices.Equal(shape, []int{2, 2}) {
		t.Fatal(got, shape, err)
	}
	_ = f.Close()

	for name, entries := range map[string]map[string][]byte{
		"no pickle":   {"m/other": nil},
		"big endian":  {"m/data.pkl": onePickle("FloatStorage", nil, nil), "m/byteorder": []byte("big")},
		"no dict":     {"m/data.pkl": {0x80, 2, 'K', 1, '.'}},
		"code":        {"m/data.pkl": append([]byte{'c'}, "os\nsystem\n(X\x02\x00\x00\x00lstR."...)},
		"stack code":  {"m/data.pkl": append([]byte{0x8c, 2, 'o', 's', 0x8c, 6}, "system\x93."...)},
		"storage":     {"m/data.pkl": onePickle("UnknownStorage", nil, nil)},
		"unknown op":  {"m/data.pkl": {0x80, 2, 0xff}},
		"no end":      {"m/data.pkl": {0x80, 2, '}'}},
		"empty stop":  {"m/data.pkl": {'.'}},
		"cut":         {"m/data.pkl": {'X', 9, 0, 0, 0, 'a'}},
		"memo":        {"m/data.pkl": {'h', 3}},
		"bad tensor":  {"m/data.pkl": onePickle("FloatStorage", []byte{'K', 2, 0x85}, []byte{'K', 2, 'K', 1, 0x86})},
		"call class":  {"m/data.pkl": append([]byte{'c'}, "torch\nFloatStorage\n)R."...)},
		"not a call":  {"m/data.pkl": {'K', 1, ')', 'R', '.'}},
		"setitem":     {"m/data.pkl": {'K', 1, 'K', 1, 'K', 1, 's', '.'}},
		"append":      {"m/data.pkl": {'K', 1, 'K', 1, 'a', '.'}},
		"appends":     {"m/data.pkl": {'K', 1, '(', 'K', 1, 'e', '.'}},
		"tuple":       {"m/data.pkl": {0x87, '.'}},
		"marks":       {"m/data.pkl": {'t', '.'}},
		"persistent":  {"m/data.pkl": {'K', 1, 'Q', '.'}},
		"long number": {"m/data.pkl": {0x8a, 9}},
		"global name": {"m/data.pkl": {'K', 1, 'K', 1, 0x93, '.'}},
		"global cut":  {"m/data.pkl": append([]byte{'c'}, "torch"...)},
		"global cut2": {"m/data.pkl": append([]byte{'c'}, "torch\nX"...)},
	} {
		if _, err := Open(archive(t, entries)); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := Open(filepath.Join(t.TempDir(), "missing")); !errors.Is(err, ErrFormat) {
		t.Error(err)
	}

	// Values that are missing or too short, and a tensor beyond its storage.
	for name, entries := range map[string]map[string][]byte{
		"missing": {"m/data.pkl": onePickle("FloatStorage", []byte{'K', 4, 0x85}, []byte{'K', 1, 0x85})},
		"short":   {"m/data.pkl": onePickle("FloatStorage", []byte{'K', 4, 0x85}, []byte{'K', 1, 0x85}), "m/data/0": values[:8]},
		"beyond":  {"m/data.pkl": onePickle("FloatStorage", []byte{'K', 4, 0x85}, []byte{'K', 2, 0x85}), "m/data/0": values},
	} {
		f, err := Open(archive(t, entries))
		if err != nil {
			t.Fatal(name, err)
		}
		if _, _, err := f.Float32("w"); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v", name, err)
		}
		_ = f.Close()
	}
}

// TestOpcodes runs the instructions that the files of the tests do not use.
func TestOpcodes(t *testing.T) {
	p := []byte{0x95, 0, 0, 0, 0, 0, 0, 0, 0, ']', 'K', 1, 'a', '(', 'K', 2, 'e', 'M', 2, 0, 'J', 0xff, 0xff, 0xff, 0xff, 0x8a, 1, 0xff, 0x8a, 0}
	p = append(p, 'G', 64, 9, 33, 251, 84, 68, 45, 24, 'C', 1, 'x', 'B', 1, 0, 0, 0, 'y', 'N', 0x88, ')', 0x94, 'r', 1, 0, 0, 0, 'j', 1, 0, 0, 0)
	p = append(p, '}', '(', 'K', 1, 'K', 2, 'u', 'K', 0, 'b')
	p = append(p, 0x86, '.')
	v, err := unpickle(p)
	if err != nil {
		t.Fatal(err)
	}
	pair, ok := v.(tuple)
	if !ok || len(pair) != 2 {
		t.Fatalf("%#v", v)
	}
	if _, err := call(global{"torch._utils", "_rebuild_parameter"}, tuple{}); err == nil {
		t.Error("parameter without tensor")
	}
	if _, err := call(global{"torch._utils", "_rebuild_parameter"}, tuple{1}); err == nil {
		t.Error("parameter of a number")
	}
	if _, err := call(global{"torch._utils", "_rebuild_tensor_v2"}, tuple{&storage{}, int64(0), tuple{int64(1 << 39), int64(1 << 39)}, tuple{int64(1), int64(1)}}); err == nil {
		t.Error("huge tensor")
	}
	if _, ok := ints(tuple{"a"}); ok {
		t.Error("ints of a string")
	}
	// Every instruction that reads a number or text stops at the end of the program.
	for _, op := range []byte{0x80, 0x95, 'K', 'M', 'J', 0x8a, 'G', 'X', 0x8c, 'q', 'r', 'h', 'j'} {
		if _, err := unpickle([]byte{op}); !errors.Is(err, ErrFormat) {
			t.Errorf("0x%02x: %v", op, err)
		}
	}
	for _, p := range [][]byte{{0x8a, 2, 1}, {'X', 1, 0, 0, 0}, {0x8c, 3, 'a'}, {'q', 0}, {0x94}, {'s'}, {'u'}, {'(', 'K', 1, 'u'}, {'b'}, {'R'}, {'a'}, {'e'}, {'(', 'e'}} {
		if _, err := unpickle(p); !errors.Is(err, ErrFormat) {
			t.Errorf("%v: %v", p, err)
		}
	}
}

func FuzzUnpickle(f *testing.F) {
	for _, file := range []string{"testdata/state.pt", "testdata/state_v2.pt"} {
		z, err := zip.OpenReader(file)
		if err != nil {
			f.Fatal(err)
		}
		for _, e := range z.File {
			if filepath.Base(e.Name) == "data.pkl" {
				b, err := readAll(e, 1<<20)
				if err != nil {
					f.Fatal(err)
				}
				f.Add(b)
			}
		}
		_ = z.Close()
	}
	f.Fuzz(func(t *testing.T, b []byte) {
		_, _ = unpickle(b) // must neither panic nor hang
	})
}
