package data

import (
	"bytes"
	"compress/gzip"
	"errors"
	"fmt"
	"image"
	"image/color"
	"image/png"
	"io/fs"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func writePNG(t *testing.T, path string, c color.Color) {
	t.Helper()
	img := image.NewRGBA(image.Rect(0, 0, 4, 6))
	for i := range 24 {
		img.Set(i%4, i/4, c)
	}
	var buf bytes.Buffer
	if err := png.Encode(&buf, img); err != nil {
		t.Fatal(err)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o755); err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, buf.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
}

func TestImageFolder(t *testing.T) {
	dir := t.TempDir()
	writePNG(t, filepath.Join(dir, "red", "a.png"), color.RGBA{255, 0, 0, 255})
	writePNG(t, filepath.Join(dir, "blue", "b.PNG"), color.RGBA{0, 0, 255, 255})
	writePNG(t, filepath.Join(dir, ".hidden", "c.png"), color.White)
	if err := os.WriteFile(filepath.Join(dir, "red", "notes.txt"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	size := ImageSize{Width: 2, Height: 3}
	set, labels, err := ImageFolder(dir, size)
	if err != nil {
		t.Fatal(err)
	}
	if set.Len() != 2 || !slices.Equal(labels, []string{"blue", "red"}) {
		t.Fatalf("%d images, labels %v", set.Len(), labels)
	}
	memory, err := InMemory(set)
	if err != nil {
		t.Fatal(err)
	}
	for _, s := range []Dataset{set, memory} {
		b, err := s.Batch([]int{1})
		if err != nil {
			t.Fatal(err)
		}
		if !slices.Equal(b.X.Shape(), []int{1, 3, 3, 2}) || b.X.Data()[0] != 1 || b.X.Data()[6] != 0 || b.Classes[0] != 1 {
			t.Errorf("%v %v %v", b.X, b.X.Data(), b.Classes)
		}
	}
	if _, err := set.Batch([]int{2}); !errors.Is(err, ErrData) {
		t.Errorf("missing sample: %v", err)
	}
	if _, err := set.Batch(nil); err == nil {
		t.Error("empty batch: no error")
	}
	if err := os.WriteFile(filepath.Join(dir, "red", "a.png"), []byte("broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := InMemory(set); err == nil {
		t.Error("broken image: no error")
	}
	if _, _, err := ImageFolder(t.TempDir(), size); !errors.Is(err, ErrData) {
		t.Errorf("empty folder: %v", err)
	}
	if _, _, err := ImageFolder(filepath.Join(dir, "none"), size); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing folder: %v", err)
	}
	if _, _, err := ImageFolder(dir, ImageSize{}); !errors.Is(err, tensor.ErrShape) {
		t.Errorf("no size: %v", err)
	}
	if _, err := ReadImage(filepath.Join(dir, "none"), size); !errors.Is(err, fs.ErrNotExist) {
		t.Errorf("missing image: %v", err)
	}
}

func TestFromImage(t *testing.T) {
	img := image.NewGray(image.Rect(5, 5, 9, 7)) // bounds need not start at 0
	for i := range img.Pix {
		img.Pix[i] = uint8(i * 30)
	}
	x, err := FromImage(img, ImageSize{Width: 2, Height: 1, Gray: true})
	if err != nil {
		t.Fatal(err)
	}
	for i, want := range []float64{75.0 / 255, 135.0 / 255} { // means of 0 30 120 150 and 60 90 180 210
		if math.Abs(float64(x.Data()[i])-want) > 1e-6 {
			t.Errorf("pixel %d: %v, want %v", i, x.Data()[i], want)
		}
	}
	if x, err = FromImage(img, ImageSize{Width: 8, Height: 4}); err != nil || x.Len() != 96 {
		t.Errorf("enlarged: %v %v", x, err)
	}
	if _, err := FromImage(image.NewGray(image.Rectangle{}), ImageSize{Width: 1, Height: 1}); !errors.Is(err, ErrData) {
		t.Errorf("empty image: %v", err)
	}
	if _, err := FromImage(img, ImageSize{}); err == nil {
		t.Error("no size: no error")
	}
}

func TestMNIST(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, b []byte) string {
		path := filepath.Join(dir, name)
		if filepath.Ext(name) == ".gz" {
			var buf bytes.Buffer
			w := gzip.NewWriter(&buf)
			_, _ = w.Write(b)
			_ = w.Close()
			b = buf.Bytes()
		}
		if err := os.WriteFile(path, b, 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	images := []byte{0, 0, 8, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0, 2, 0, 255, 51, 0}
	good := write("images.gz", images)
	labels := write("labels", []byte{0, 0, 8, 1, 0, 0, 0, 2, 7, 3})
	set, err := MNIST(good, labels)
	if err != nil {
		t.Fatal(err)
	}
	b, err := set.Batch([]int{1, 0})
	if err != nil || !slices.Equal(b.X.Data(), []float32{0.2, 0, 0, 1}) || !slices.Equal(b.Classes, []int{3, 7}) || !slices.Equal(b.X.Shape(), []int{2, 1, 1, 2}) {
		t.Errorf("%v %v %v", b.X.Data(), b.Classes, err)
	}
	for name, path := range map[string]string{
		"short data":  write("a", images[:18]),
		"header":      write("b", images[:9]),
		"type":        write("c", append([]byte{0, 0, 9}, images[3:]...)),
		"empty":       write("d", append([]byte{0, 0, 8, 3, 0, 0, 0, 0}, images[8:]...)),
		"huge":        write("e", []byte{0, 0, 8, 3, 1, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0}),
		"labels":      labels,
		"no gzip":     func() string { p := filepath.Join(dir, "f.gz"); _ = os.WriteFile(p, images, 0o600); return p }(),
		"missing":     filepath.Join(dir, "none"),
		"other count": write("g", []byte{0, 0, 8, 3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 1, 5}),
	} {
		if _, err := MNIST(path, labels); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := MNIST(good, good); err == nil {
		t.Error("images as labels: no error")
	}
}

func FuzzReadIDX(f *testing.F) {
	f.Add([]byte{0, 0, 8, 3, 0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 2, 1, 2})
	f.Fuzz(func(t *testing.T, b []byte) {
		if data, shape, err := readIDX(bytes.NewReader(b), 3); err == nil && len(data) != shape[0]*shape[1]*shape[2] {
			t.Errorf("%d values for %v", len(data), shape)
		}
	})
}

func TestTransforms(t *testing.T) {
	x := rows(t, 1, 6)
	x, _ = x.Reshape(1, 1, 2, 3) // 0 1 2 / 3 4 5
	set, _ := Classification(x, []int{0})
	seen := map[[6]float32]bool{}
	random := Apply(set, rand.New(rand.NewPCG(1, 1)), Flip(), Shift(1))
	for range 200 {
		b, err := random.Batch([]int{0})
		if err != nil {
			t.Fatal(err)
		}
		seen[[6]float32(b.X.Data())] = true
	}
	for _, want := range [][6]float32{{0, 1, 2, 3, 4, 5}, {2, 1, 0, 5, 4, 3}, {0, 0, 0, 0, 0, 1}, {4, 5, 0, 0, 0, 0}} {
		if !seen[want] {
			t.Errorf("%v never appeared", want)
		}
	}
	if len(seen) > 18 {
		t.Errorf("%d variants, at most 18 are possible", len(seen))
	}
	b, err := Apply(set, nil, Normalize(1, 2), Noise(0), Shift(0)).Batch([]int{0})
	if err != nil || !slices.Equal(b.X.Data(), []float32{-0.5, 0, 0.5, 1, 1.5, 2}) {
		t.Errorf("Normalize: %v %v", b.X.Data(), err)
	}
	if x.Data()[5] != 5 {
		t.Error("the original data was changed")
	}
	if _, err := random.Batch([]int{1}); err == nil || random.Len() != 1 {
		t.Error("missing sample: no error")
	}
	r, _ := Regression(rows(t, 2, 1), rows(t, 2, 1))
	if l, err := InMemory(r); err != nil || l.Len() != 2 {
		t.Errorf("Load: %v", err)
	}
}

func TestCrop(t *testing.T) {
	// The value of a pixel is its column plus ten times its row.
	img := image.NewGray(image.Rect(5, 5, 11, 7)) // 6×2 pixels
	for y := range 2 {
		for x := range 6 {
			img.SetGray(5+x, 5+y, color.Gray{Y: uint8(10*y + x)})
		}
	}
	for _, tc := range []struct {
		w, h int
		want []float32
	}{
		{2, 2, []float32{2, 3, 12, 13}},
		{3, 1, []float32{5.5, 7.5, 9.5}},
		{1, 2, []float32{2, 12}},
	} {
		x, err := FromImage(img, ImageSize{Width: tc.w, Height: tc.h, Gray: true, Crop: true})
		if err != nil {
			t.Fatal(err)
		}
		for i, v := range x.Data() {
			if d := 255*v - tc.want[i]; d > 1e-3 || d < -1e-3 {
				t.Errorf("%d×%d: pixel %d is %v, want %v", tc.w, tc.h, i, 255*v, tc.want[i])
			}
		}
	}
}

// BenchmarkParallel reads 64 photos of 640×480 pixels per operation.
func BenchmarkParallel(b *testing.B) {
	dir := b.TempDir()
	if err := os.Mkdir(filepath.Join(dir, "a"), 0o700); err != nil {
		b.Fatal(err)
	}
	img := image.NewRGBA(image.Rect(0, 0, 640, 480))
	for i := range img.Pix {
		img.Pix[i] = uint8(i * i / 1000)
	}
	indices := make([]int, 64)
	for i := range indices {
		indices[i] = i
		f, err := os.Create(filepath.Join(dir, "a", fmt.Sprintf("%d.png", i)))
		if err != nil {
			b.Fatal(err)
		}
		if err := errors.Join(png.Encode(f, img), f.Close()); err != nil {
			b.Fatal(err)
		}
	}
	set, _, err := ImageFolder(dir, ImageSize{Width: 64, Height: 64})
	if err != nil {
		b.Fatal(err)
	}
	for _, workers := range []int{1, 4, 8} {
		b.Run(fmt.Sprint(workers), func(b *testing.B) {
			for range b.N {
				if _, err := Parallel(set, workers).Batch(indices); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
