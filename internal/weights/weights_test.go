package weights

import (
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-deep/internal/safetensors"
)

func TestOpen(t *testing.T) {
	dir := t.TempDir()
	if _, err := Open(dir); err == nil {
		t.Fatal("an empty folder")
	}
	b, err := os.ReadFile("../torchfile/testdata/state.pt")
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(filepath.Join(dir, "pytorch_model.bin"), b, 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := Open(dir)
	if err != nil || !f.Has("f32") {
		t.Fatal(err)
	}
	_ = f.Close()
	out, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(out, nil, []safetensors.Entry{{Name: "x", Shape: []int{1}, Data: []float32{1}}}); err != nil {
		t.Fatal(err)
	}
	_ = out.Close()
	f, err = Open(dir)
	if err != nil || !f.Has("x") || f.Has("f32") {
		t.Fatal(err)
	}
	_ = f.Close()
	// A broken file of either kind is an error.
	if err := os.WriteFile(filepath.Join(dir, "model.safetensors"), []byte("broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(dir); err == nil {
		t.Fatal("broken safetensors")
	}
	other := t.TempDir()
	if err := os.WriteFile(filepath.Join(other, "pytorch_model.bin"), []byte("broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(other); err == nil {
		t.Fatal("broken pytorch_model.bin")
	}
}
