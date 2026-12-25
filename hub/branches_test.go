package hub

import (
	"bytes"
	"net/http"
	"os"
	"path/filepath"
	"testing"
)

// A server that ends early, and then does not know Range and ends even earlier.
func TestFetchAfterShortAnswers(t *testing.T) {
	content := bytes.Repeat([]byte("0123456789"), 500)
	calls := 0
	url := serve(t, func(w http.ResponseWriter, _ *http.Request) {
		calls++
		switch calls {
		case 1: // a clean end without all bytes
			_, _ = w.Write(content[:2000])
		case 2: // starts again, but ends before the bytes that are there
			_, _ = w.Write(content[:100])
		default:
			_, _ = w.Write(content)
		}
	})
	dir, err := one(url, content, sha(content)).Fetch(t.Context(), Config{Dir: t.TempDir()})
	if err != nil {
		t.Fatal(err)
	}
	if got, _ := os.ReadFile(filepath.Join(dir, "a.bin")); !bytes.Equal(got, content) || calls != 3 {
		t.Errorf("%d calls, %d bytes", calls, len(got))
	}
}

// A folder that cannot be written, for the file and for a folder of it.
func TestFetchWithoutRights(t *testing.T) {
	if os.Getuid() == 0 {
		t.Skip("root writes everywhere")
	}
	content := []byte("content")
	url := serve(t, func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(content) })
	for _, name := range []string{"a.bin", "sub/a.bin"} {
		dir := t.TempDir()
		locked := filepath.Join(dir, "mine")
		if err := os.MkdirAll(locked, 0o500); err != nil {
			t.Fatal(err)
		}
		t.Cleanup(func() { _ = os.Chmod(locked, 0o750) })
		m := one(url, content, sha(content))
		m.Files[0].Name = name
		if _, err := m.Fetch(t.Context(), Config{Dir: dir}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestPhotosWithBrokenClasses(t *testing.T) {
	m, _ := tiny(t)
	list := []byte("no list")
	url := serve(t, func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(list) })
	m.Files[1] = File{Name: classes.Name, URL: url, Size: int64(len(list)), Hash: sha(list)}
	if _, err := m.network(t.Context(), PhotoConfig{Config: Config{Dir: t.TempDir()}}); err == nil {
		t.Error("classes that are no list")
	}
}
