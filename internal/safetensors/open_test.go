package safetensors

import (
	"os"
	"path/filepath"
	"runtime"
	"testing"
)

func TestOpenFailures(t *testing.T) {
	dir := t.TempDir()
	if _, err := Open(filepath.Join(dir, "missing.safetensors")); err == nil {
		t.Error("a missing file opened")
	}
	if os.Geteuid() == 0 || runtime.GOOS == "windows" {
		t.Skip("root, and Windows, read every file")
	}
	path := filepath.Join(dir, "locked.safetensors")
	if err := os.WriteFile(path, []byte("x"), 0o000); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(path); err == nil {
		t.Error("a file without the right to read it opened")
	}
}
