package sound

import (
	"os"
	"path/filepath"
	"testing"
	"time"
)

func TestFolderWithALockedClass(t *testing.T) {
	if os.Getuid() == 0 {
		t.Skip("root reads everywhere")
	}
	dir := t.TempDir()
	locked := filepath.Join(dir, "yes")
	if err := os.Mkdir(locked, 0o000); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(locked, 0o750) })
	f, err := NewFeatures(Config{Rate: 8000})
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := Folder(dir, f, time.Second/2); err == nil {
		t.Error("a class folder that cannot be read")
	}
}
