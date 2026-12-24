package objects

import (
	"image"
	"image/color"
	"image/png"
	"math"
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-deep/data"
)

func write(t *testing.T, path, content string) {
	t.Helper()
	if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
		t.Fatal(err)
	}
}

func picture(t *testing.T, path string) image.Image {
	t.Helper()
	img := image.NewGray(image.Rect(0, 0, 40, 20))
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = f.Close() }()
	if err := png.Encode(f, img); err != nil {
		t.Fatal(err)
	}
	return img
}

var size = data.ImageSize{Width: 32, Height: 16}

func TestReadCOCO(t *testing.T) {
	dir := t.TempDir()
	picture(t, filepath.Join(dir, "a.png"))
	picture(t, filepath.Join(dir, "b.png"))
	file := filepath.Join(dir, "boxes.json")
	const images = `{"images":[{"id":7,"file_name":"a.png","width":40,"height":20},{"id":9,"file_name":"b.png","width":40,"height":20}],"categories":[{"id":3,"name":"cat"},{"id":18,"name":"dog"}],"annotations":[`
	write(t, file, images+`{"image_id":9,"category_id":18,"bbox":[10,5,20,10]},{"image_id":9,"category_id":3,"bbox":[0,0,40,20],"iscrowd":1},{"image_id":7,"category_id":3,"bbox":[0,0,0,5]}]}`)
	set, labels, err := ReadCOCO(file, dir, size)
	if err != nil {
		t.Fatal(err)
	}
	if len(labels) != 2 || labels[1] != "dog" || set.Len() != 2 || len(set.Boxes(0)) != 0 {
		t.Errorf("%v %v", labels, set)
	}
	if b := set.Boxes(1); len(b) != 1 || b[0] != (Box{0.25, 0.25, 0.5, 0.5, 1}) {
		t.Errorf("%v", b)
	}
	if b, err := set.Batch([]int{0, 1}); err != nil || b.X.Dim(3) != 32 || b.Y.Dim(3) != 6 {
		t.Errorf("%v %v", b, err)
	}
	for _, bad := range []string{
		`{`, images + `{"image_id":1,"category_id":3,"bbox":[0,0,1,1]}]}`, images + `{"image_id":7,"category_id":3,"bbox":[0,0]}]}`,
		`{"images":[{"id":1,"file_name":"../a.png","width":4,"height":4}]}`, `{"images":[{"id":1,"file_name":"a.png"}]}`, `{}`,
	} {
		write(t, file, bad)
		if _, _, err := ReadCOCO(file, dir, size); err == nil {
			t.Errorf("no error for %s", bad)
		}
	}
	if _, _, err := ReadCOCO(filepath.Join(dir, "none"), dir, size); err == nil {
		t.Error("no file")
	}
}

func TestReadYOLO(t *testing.T) {
	images, texts := t.TempDir(), t.TempDir()
	picture(t, filepath.Join(images, "a.png"))
	picture(t, filepath.Join(images, "b.png"))
	write(t, filepath.Join(images, "notes.md"), "")
	write(t, filepath.Join(texts, "b.txt"), "1 0.5 0.5 0.5 0.25\n\n0 0.1 0.1 0.2 0.2\n")
	set, err := ReadYOLO(images, texts, 2, size)
	if err != nil {
		t.Fatal(err)
	}
	if b := set.Boxes(1); set.Len() != 2 || len(b) != 2 || b[0] != (Box{0.25, 0.375, 0.5, 0.25, 1}) || len(set.Boxes(0)) != 0 {
		t.Errorf("%v", b)
	}
	crop := size
	crop.Crop = true
	if _, err := ReadYOLO(images, texts, 2, crop); err == nil {
		t.Error("cropped images")
	}
	for _, bad := range []string{"1 2 3", "0 0.5 0.5 x 0.1", "7 0.5 0.5 0.1 0.1"} {
		write(t, filepath.Join(texts, "b.txt"), bad)
		if _, err := ReadYOLO(images, texts, 2, size); err == nil {
			t.Errorf("no error for %q", bad)
		}
	}
	if _, err := ReadYOLO(filepath.Join(images, "none"), texts, 2, size); err == nil {
		t.Error("no folder")
	}
	if err := os.Mkdir(filepath.Join(texts, "a.txt"), 0o700); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadYOLO(images, texts, 2, size); err == nil {
		t.Error("a folder instead of a text file")
	}
}

func TestDraw(t *testing.T) {
	img := Draw(image.NewGray(image.Rect(5, 5, 45, 25)), []Object{{Box{0.25, 0.25, 0.5, 0.5, 1}, 1}, {Box{0.9, 0.9, 5, 5, 0}, 1}})
	if b := img.Bounds(); b.Dx() != 40 || b.Dy() != 20 || b.Min != (image.Point{}) {
		t.Fatal(b)
	}
	for p, want := range map[image.Point]color.RGBA{{10, 5}: frames[1], {29, 14}: frames[1], {20, 10}: {A: 255}, {9, 5}: {A: 255}} {
		if got := img.At(p.X, p.Y); got != want {
			t.Errorf("%v: %v, want %v", p, got, want)
		}
	}
	if math.IsNaN((Box{}).Overlap(Box{})) {
		t.Error("empty boxes")
	}
}
