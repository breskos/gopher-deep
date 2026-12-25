package safetensors

import (
	"errors"
	"io"
	"os"
	"path/filepath"
	"runtime"
	"strings"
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

// A short file is corrupt, and the error keeps its cause.
func TestReadWrapsCause(t *testing.T) {
	_, err := Read(strings.NewReader("abc"), 3)
	if !errors.Is(err, ErrCorrupt) || !errors.Is(err, io.EOF) {
		t.Errorf("got %v", err)
	}
}
