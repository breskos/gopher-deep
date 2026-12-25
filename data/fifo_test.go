//go:build unix

package data

import (
	"os"
	"path/filepath"
	"syscall"
	"testing"
)

// A pipe cannot go back to the start of an image.
func TestReadImageFromPipe(t *testing.T) {
	fifo := filepath.Join(t.TempDir(), "pipe.png")
	if err := syscall.Mkfifo(fifo, 0o600); err != nil {
		t.Skip(err)
	}
	full := pngOf(t, 2, 2)
	go func() {
		f, err := os.OpenFile(fifo, os.O_WRONLY, 0)
		if err == nil {
			_, _ = f.Write(full)
			_ = f.Close()
		}
	}()
	if _, err := ReadImage(fifo, ImageSize{Width: 2, Height: 2}); err == nil {
		t.Error("a pipe: no error")
	}
}
