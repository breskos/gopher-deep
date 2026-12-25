package persist

import (
	"bytes"
	"errors"
	"io"
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
)

// file writes a safetensors file and gives the named tensors the dtype I32,
// which has the size of F32 but is not a float.
func file(t *testing.T, metadata map[string]string, entries []safetensors.Entry, ints ...string) []byte {
	t.Helper()
	var b bytes.Buffer
	if err := safetensors.Write(&b, metadata, entries); err != nil {
		t.Fatal(err)
	}
	out := b.Bytes()
	for _, name := range ints {
		old := []byte(`"` + name + `":{"dtype":"F32"`)
		if !bytes.Contains(out, old) {
			t.Fatalf("no tensor %s", name)
		}
		out = bytes.Replace(out, old, []byte(`"`+name+`":{"dtype":"I32"`), 1)
	}
	return out
}

func parse(t *testing.T, b []byte) *safetensors.File {
	t.Helper()
	f, err := safetensors.Read(bytes.NewReader(b), int64(len(b)))
	if err != nil {
		t.Fatal(err)
	}
	return f
}

func TestCheckpointOfOtherFiles(t *testing.T) {
	dir := t.TempDir()
	entries := []safetensors.Entry{{Name: "w", Shape: []int{2}, Data: []float32{1, 2}}}
	for name, c := range map[string]struct {
		metadata map[string]string
		ints     []string
	}{
		"other":   {map[string]string{"format": "gopher-deep", "version": formatVersion}, nil},
		"integer": {map[string]string{"format": "gopher-deep", "version": formatVersion, "training": "{}"}, []string{"w"}},
	} {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, file(t, c.metadata, entries, c.ints...), 0o644); err != nil {
			t.Fatal(err)
		}
		if s, err := Checkpoint(path).Load(); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v, %v", name, s, err)
		}
	}
}

func TestValuesOfIntegers(t *testing.T) {
	f := parse(t, file(t, nil, []safetensors.Entry{{Name: "w", Shape: []int{2}, Data: []float32{1, 2}}}, "w"))
	if v, err := values(f, "w", []int{2}); err == nil {
		t.Errorf("values %v of an integer tensor", v)
	}
}

func TestScalesThatCannotBeRead(t *testing.T) {
	b := file(t, nil, []safetensors.Entry{
		{Name: "w", Shape: []int{2, 2}, Int8: []int8{1, 2, 3, 4}},
		{Name: "w" + scaleSuffix, Shape: []int{2}, Data: []float32{1, 2}},
	})
	// The header promises more bytes than the reader has.
	f, err := safetensors.Read(bytes.NewReader(b[:len(b)-2]), int64(len(b)))
	if err != nil {
		t.Fatal(err)
	}
	w, _ := f.Tensor("w")
	if err := scaled(f, w, make([]float32, 4)); err == nil {
		t.Error("a short file gave no error")
	}
}

func TestPositionsOfIntegers(t *testing.T) {
	c := encoderConfig{Width: 2}
	positions := safetensors.Entry{Name: "position_embeddings.weight", Shape: []int{3, 2}, Data: make([]float32, 6)}
	kinds := safetensors.Entry{Name: "token_type_embeddings.weight", Shape: []int{1, 2}, Data: make([]float32, 2)}
	dst := make([]float32, 4)
	if err := c.positions(parse(t, file(t, nil, []safetensors.Entry{positions}, positions.Name)), "", 0, 2, dst); err == nil {
		t.Error("integer positions were read")
	}
	if err := c.positions(parse(t, file(t, nil, []safetensors.Entry{positions, kinds}, kinds.Name)), "", 0, 2, dst); err == nil {
		t.Error("integer kinds of texts were read")
	}
	kinds.Shape, kinds.Data = []int{1, 3}, make([]float32, 3)
	if err := c.positions(parse(t, file(t, nil, []safetensors.Entry{positions, kinds})), "", 0, 2, dst); err == nil {
		t.Error("kinds of texts of the wrong width were read")
	}
}

func TestModelThatFailsItsTest(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{1}, Layers: []nn.Layer{nn.Embedding(4, 2), nn.Flatten()}})
	if err != nil {
		t.Fatal(err)
	}
	arch, _ := n.Architecture()
	// The test sample is token 100 of 4 entries, which the network refuses.
	about := `{"tests":[{"input":"AADIQg==","output":"AAAAAAAAAAA="}]}`
	var b bytes.Buffer
	if err := write(&b, n, map[string]string{"architecture": string(arch), "model": about, "sha256": checksum(string(arch), about, n)}); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadModel(bytes.NewReader(b.Bytes()), int64(b.Len())); !errors.Is(err, ErrSelfTest) {
		t.Errorf("token out of range: %v", err)
	}
	// A model file without a network.
	path := filepath.Join(t.TempDir(), "empty")
	if err := os.WriteFile(path, file(t, map[string]string{"model": "{}"}, nil), 0o644); err != nil {
		t.Fatal(err)
	}
	if m, err := LoadModel(path); err == nil {
		t.Errorf("model %v without a network", m)
	}
}

func TestSaveOfAClosedFile(t *testing.T) {
	path := filepath.Join(t.TempDir(), "closed")
	err := save(path, func(w io.Writer) error { return w.(*os.File).Close() })
	if err == nil {
		t.Error("no error for a file closed while writing")
	}
	if left, _ := filepath.Glob(path + "*"); len(left) != 0 {
		t.Errorf("files left: %v", left)
	}
}
