package data

import (
	"image"
	"image/color"
	"image/png"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

func TestFrameFolder(t *testing.T) {
	dir := t.TempDir()
	write := func(brightness uint8, path ...string) {
		t.Helper()
		full := filepath.Join(append([]string{dir}, path...)...)
		if err := os.MkdirAll(filepath.Dir(full), 0o750); err != nil {
			t.Fatal(err)
		}
		f, err := os.Create(full)
		if err != nil {
			t.Fatal(err)
		}
		img := image.NewGray(image.Rect(0, 0, 2, 2))
		for i := range 4 {
			img.SetGray(i%2, i/2, color.Gray{Y: brightness})
		}
		if err := png.Encode(f, img); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	size := ImageSize{Width: 1, Height: 1, Gray: true}
	if _, _, err := FrameFolder(dir, 3, size); err == nil {
		t.Error("an empty folder")
	}
	for i := range 5 {
		write(uint8(51*i), "clap", "one", string(rune('a'+i))+".png")
	}
	write(255, "wave", "short", "1.png")
	set, labels, err := FrameFolder(dir, 3, size)
	if err != nil {
		t.Fatal(err)
	}
	b, err := set.Batch([]int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(labels, []string{"clap", "wave"}) || !slices.Equal(b.X.Shape(), []int{2, 3, 1, 1, 1}) || !slices.Equal(b.Classes, []int{0, 1}) || set.Len() != 2 {
		t.Errorf("%v, %v, %v", labels, b.X.Shape(), b.Classes)
	}
	want := []float32{0, 0.4, 0.8, 1, 1, 1}
	for i, v := range b.X.Data() {
		if d := v - want[i]; d > 1e-3 || d < -1e-3 {
			t.Fatalf("frames %v, want %v", b.X.Data(), want)
		}
	}
	if c, err := SampleClasses(set); err != nil || !slices.Equal(c, []int{0, 1}) {
		t.Errorf("classes %v, %v", c, err)
	}
	one, _, err := FrameFolder(dir, 1, size)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := one.Batch([]int{0}); err != nil || b.X.Len() != 1 {
		t.Errorf("a single frame: %v", err)
	}
	if _, err := set.Batch([]int{2}); err == nil {
		t.Error("no error for sample 2 of 2")
	}
	if err := os.WriteFile(filepath.Join(dir, "clap", "one", "a.png"), []byte("no image"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := set.Batch([]int{0}); err == nil {
		t.Error("no error for a broken image")
	}
	if err := os.Mkdir(filepath.Join(dir, "wave", "empty"), 0o750); err != nil {
		t.Fatal(err)
	}
	if _, _, err := FrameFolder(dir, 3, size); err == nil {
		t.Error("a sample without images")
	}
	if _, _, err := FrameFolder(dir, 0, size); err == nil {
		t.Error("no frames")
	}
	if _, _, err := FrameFolder(filepath.Join(dir, "nowhere"), 3, size); err == nil {
		t.Error("no folder")
	}
}
