package sound

import (
	"os"
	"path/filepath"
	"slices"
	"testing"
	"time"
)

func TestReadTranscripts(t *testing.T) {
	dir := t.TempDir()
	list := filepath.Join(dir, "list.tsv")
	write := func(content string) {
		t.Helper()
		if err := os.WriteFile(list, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write("a.wav\tstop it\r\n\n/b.wav\t go \n")
	files, texts, err := ReadTranscripts(list)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(texts, []string{"stop it", "go"}) || files[0] != filepath.Join(dir, "a.wav") || files[1] != "/b.wav" && files[1] != filepath.Join(dir, "/b.wav") {
		t.Errorf("%q %q", files, texts)
	}
	for _, bad := range []string{"", "a.wav stop", "a.wav\t "} {
		write(bad)
		if _, _, err := ReadTranscripts(list); err == nil {
			t.Errorf("no error for %q", bad)
		}
	}
	if _, _, err := ReadTranscripts(filepath.Join(dir, "none")); err == nil {
		t.Error("no file")
	}

	f, err := NewFeatures(Config{Rate: 8000})
	if err != nil {
		t.Fatal(err)
	}
	if err := Save(filepath.Join(dir, "a.wav"), &Clip{Rate: 8000, Samples: make([]float32, 4000)}); err != nil {
		t.Fatal(err)
	}
	files = []string{filepath.Join(dir, "a.wav"), filepath.Join(dir, "none.wav")}
	set, err := Transcripts(files, [][]int{{1, 2}, {3}}, f, time.Second)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := set.Batch([]int{0}); err != nil || !slices.Equal(b.Classes, []int{1, 2}) {
		t.Errorf("%v %v", b.Classes, err)
	}
	if _, err := set.Batch([]int{1}); err == nil {
		t.Error("missing recording")
	}
	short, err := Transcripts(files, [][]int{{1, 2}, {3}}, f, 100*time.Millisecond)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := short.Batch([]int{0}); err == nil {
		t.Error("a recording that is too long")
	}
	if _, err := Transcripts(files, nil, nil, time.Second); err == nil {
		t.Error("no features")
	}
	if _, err := Transcripts(files, nil, f, 0); err == nil {
		t.Error("no length")
	}
	if _, err := Transcripts(nil, nil, f, time.Second); err == nil {
		t.Error("no files")
	}
}
