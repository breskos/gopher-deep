package torchfile

import (
	"archive/zip"
	"bytes"
	"errors"
	"os"
	"path/filepath"
	"strconv"
	"testing"
)

// rawArchive writes a zip archive whose entries use a compression method that zip cannot read.
func rawArchive(t *testing.T, plain map[string][]byte, broken ...string) string {
	t.Helper()
	var buf bytes.Buffer
	w := zip.NewWriter(&buf)
	for n, b := range plain {
		e, err := w.Create(n)
		if err != nil {
			t.Fatal(err)
		}
		_, _ = e.Write(b)
	}
	for _, n := range broken {
		e, err := w.CreateRaw(&zip.FileHeader{Name: n, Method: 99, CompressedSize64: 1, UncompressedSize64: 1})
		if err != nil {
			t.Fatal(err)
		}
		_, _ = e.Write([]byte{0})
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

func TestEntriesThatCannotBeRead(t *testing.T) {
	good := onePickle("FloatStorage", []byte{'K', 4, 0x85}, []byte{'K', 1, 0x85})
	for name, path := range map[string]string{
		"long byte order": archive(t, map[string][]byte{"m/data.pkl": good, "m/byteorder": bytes.Repeat([]byte("little"), 3)}),
		"byte order":      rawArchive(t, map[string][]byte{"m/data.pkl": good}, "m/byteorder"),
		"pickle":          rawArchive(t, nil, "m/data.pkl"),
	} {
		if _, err := Open(path); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	f, err := Open(rawArchive(t, map[string][]byte{"m/data.pkl": good}, "m/data/0"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	if _, _, err := f.Float32("w"); err == nil {
		t.Error("values that cannot be read")
	}
}

// A stride so large that the last element wraps around to the start of the storage.
func TestStrideOverflow(t *testing.T) {
	shape := []byte{0x8a, 4, 1, 0, 0, 1, 0x85}        // 2^24 + 1
	stride := []byte{0x8a, 6, 0, 0, 0, 0, 0, 1, 0x85} // 2^40
	values := make([]byte, 16)
	f, err := Open(archive(t, map[string][]byte{"m/data.pkl": onePickle("FloatStorage", shape, stride), "m/data/0": values}))
	if strconv.IntSize == 32 { // the stride does not fit into an int
		if !errors.Is(err, ErrFormat) {
			t.Fatal(err)
		}
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	if _, _, err := f.Float32("w"); !errors.Is(err, ErrFormat) {
		t.Fatal(err)
	}
}

func TestMoreBrokenPickles(t *testing.T) {
	other := []byte{'(', 'X', 5, 0, 0, 0}
	other = append(other, "other"...)
	other = append(other, 'c')
	other = append(other, "torch\nFloatStorage\n"...)
	other = append(other, 'X', 1, 0, 0, 0, '0', 'X', 3, 0, 0, 0, 'c', 'p', 'u', 'K', 4, 't', 'Q', '.')
	for name, p := range map[string][]byte{
		"persistent kind": other,
		"setitem":         {'K', 1, 'K', 1, 's'},
		"setitems":        {'(', 'u'},
		"too large":       bytes.Repeat([]byte{'N'}, most+2),
	} {
		if _, err := unpickle(p); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := call(global{"torch._utils", "_rebuild_tensor_v2"}, tuple{}); err == nil {
		t.Error("tensor without arguments")
	}
	if _, ok := ints(int64(1)); ok {
		t.Error("ints of a number")
	}
}
