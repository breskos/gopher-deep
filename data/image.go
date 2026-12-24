package data

import (
	"bufio"
	"compress/gzip"
	"encoding/binary"
	"fmt"
	"image"
	_ "image/gif" // register the decoders for ImageFolder
	_ "image/jpeg"
	_ "image/png"
	"io"
	"os"
	"path/filepath"
	"slices"
	"strings"

	"github.com/breskos/gopher-deep/tensor"
)

// ImageSize describes the images a network expects.
type ImageSize struct {
	// Width and Height are in pixels. Images of other sizes are scaled.
	Width, Height int
	// Gray uses one channel for the brightness instead of three for red, green
	// and blue.
	Gray bool
	// Crop keeps the proportions of an image and cuts off what does not fit on
	// both sides. Without it, the image is stretched or squeezed.
	Crop bool
}

// Shape returns the input shape for a network: [channels, height, width].
func (s ImageSize) Shape() []int {
	if s.Gray {
		return []int{1, s.Height, s.Width}
	}
	return []int{3, s.Height, s.Width}
}

// FromImage converts an image to a tensor of the given size with values from 0
// to 1. The image is scaled to the size, see ImageSize.Crop for the proportions;
// every result pixel is the mean of the pixels it covers.
func FromImage(img image.Image, size ImageSize) (*tensor.Tensor, error) {
	t, err := tensor.New(size.Shape()...)
	if err != nil {
		return nil, err
	}
	b := img.Bounds()
	if b.Empty() {
		return nil, fmt.Errorf("%w: empty image", ErrData)
	}
	if size.Crop {
		// The largest part in the middle with the proportions of size.
		w := min(b.Dx(), max(b.Dy()*size.Width/size.Height, 1))
		h := min(b.Dy(), max(b.Dx()*size.Height/size.Width, 1))
		b.Min = b.Min.Add(image.Pt((b.Dx()-w)/2, (b.Dy()-h)/2))
		b.Max = b.Min.Add(image.Pt(w, h))
	}
	plane := size.Width * size.Height
	for y := range size.Height {
		y0 := b.Min.Y + y*b.Dy()/size.Height
		y1 := max(b.Min.Y+(y+1)*b.Dy()/size.Height, y0+1)
		for x := range size.Width {
			x0 := b.Min.X + x*b.Dx()/size.Width
			x1 := max(b.Min.X+(x+1)*b.Dx()/size.Width, x0+1)
			var red, green, blue float64
			for py := y0; py < y1; py++ {
				for px := x0; px < x1; px++ {
					r, g, b, _ := img.At(px, py).RGBA()
					red, green, blue = red+float64(r), green+float64(g), blue+float64(b)
				}
			}
			scale := 1 / (65535 * float64((y1-y0)*(x1-x0)))
			i := y*size.Width + x
			if size.Gray {
				t.Data()[i] = float32((0.299*red + 0.587*green + 0.114*blue) * scale)
				continue
			}
			t.Data()[i] = float32(red * scale)
			t.Data()[plane+i] = float32(green * scale)
			t.Data()[2*plane+i] = float32(blue * scale)
		}
	}
	return t, nil
}

// maxPixels limits the size of image files, because a small file can describe
// a huge image.
const maxPixels = 100_000_000

// ReadImage reads a PNG, JPEG or GIF file as FromImage does.
func ReadImage(path string, size ImageSize) (*tensor.Tensor, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	cfg, _, err := image.DecodeConfig(bufio.NewReader(f))
	if err != nil {
		return nil, fmt.Errorf("data: %s: %w", path, err)
	}
	if cfg.Width <= 0 || cfg.Height <= 0 || cfg.Width > maxPixels/cfg.Height {
		return nil, fmt.Errorf("%w: %s has %d×%d pixels", ErrData, path, cfg.Width, cfg.Height)
	}
	if _, err := f.Seek(0, io.SeekStart); err != nil {
		return nil, err
	}
	img, _, err := image.Decode(bufio.NewReader(f))
	if err != nil {
		return nil, fmt.Errorf("data: %s: %w", path, err)
	}
	return FromImage(img, size)
}

type folder struct {
	files   []string
	classes []int
	size    ImageSize
}

// ImageFolder returns the images of a folder that has one subfolder per class:
//
//	pets/cat/1.jpg
//	pets/cat/2.png
//	pets/dog/1.jpg
//
// labels holds the names of the subfolders in alphabetical order. The images
// are read and scaled every time they are used; InMemory keeps them.
func ImageFolder(dir string, size ImageSize) (set Dataset, labels []string, err error) {
	if _, err := tensor.Size(size.Shape()); err != nil {
		return nil, nil, fmt.Errorf("data: image size: %w", err)
	}
	entries, err := os.ReadDir(dir) // sorted by name
	if err != nil {
		return nil, nil, err
	}
	s := &folder{size: size}
	for _, e := range entries {
		if !e.IsDir() || strings.HasPrefix(e.Name(), ".") {
			continue
		}
		files, err := os.ReadDir(filepath.Join(dir, e.Name()))
		if err != nil {
			return nil, nil, err
		}
		for _, f := range files {
			switch strings.ToLower(filepath.Ext(f.Name())) {
			case ".png", ".jpg", ".jpeg", ".gif":
				s.files = append(s.files, filepath.Join(dir, e.Name(), f.Name()))
				s.classes = append(s.classes, len(labels))
			}
		}
		labels = append(labels, e.Name())
	}
	if len(s.files) == 0 {
		return nil, nil, fmt.Errorf("%w: no images in subfolders of %s", ErrData, dir)
	}
	return s, labels, nil
}

// ImageFiles returns the images of the given files without classes. They are read
// and scaled every time they are used; InMemory keeps them.
func ImageFiles(files []string, size ImageSize) (Dataset, error) {
	if _, err := tensor.Size(size.Shape()); err != nil {
		return nil, fmt.Errorf("data: image size: %w", err)
	}
	if len(files) == 0 {
		return nil, fmt.Errorf("%w: no images", ErrData)
	}
	return &folder{files: slices.Clone(files), size: size}, nil
}

func (s *folder) Len() int { return len(s.files) }

func (s *folder) Batch(indices []int) (Batch, error) {
	x, err := tensor.New(append([]int{len(indices)}, s.size.Shape()...)...)
	if err != nil {
		return Batch{}, fmt.Errorf("data: batch: %w", err)
	}
	b := Batch{X: x}
	for k, i := range indices {
		if i < 0 || i >= len(s.files) {
			return Batch{}, fmt.Errorf("%w: no sample %d of %d", ErrData, i, len(s.files))
		}
		img, err := ReadImage(s.files[i], s.size)
		if err != nil {
			return Batch{}, err
		}
		copy(x.Data()[k*img.Len():], img.Data())
		if s.classes != nil {
			b.Classes = append(b.Classes, s.classes[i])
		}
	}
	return b, nil
}

// MNIST reads a pair of files in the IDX format of the MNIST digits, which
// Fashion-MNIST and other data sets use as well. Files that end in .gz are
// decompressed. The samples have the shape [1, height, width] with values from
// 0 to 1.
func MNIST(imageFile, labelFile string) (Dataset, error) {
	pixels, shape, err := readIDXFile(imageFile, 3)
	if err != nil {
		return nil, err
	}
	labels, count, err := readIDXFile(labelFile, 1)
	if err != nil {
		return nil, err
	}
	if shape[0] != count[0] {
		return nil, fmt.Errorf("%w: %d images and %d labels", ErrData, shape[0], count[0])
	}
	x, err := tensor.New(shape[0], 1, shape[1], shape[2])
	if err != nil {
		return nil, err
	}
	for i, v := range pixels {
		x.Data()[i] = float32(v) / 255
	}
	classes := make([]int, len(labels))
	for i, v := range labels {
		classes[i] = int(v)
	}
	return Classification(x, classes)
}

func readIDXFile(path string, dims int) ([]byte, []int, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer func() { _ = f.Close() }()
	var r io.Reader = bufio.NewReader(f)
	if strings.HasSuffix(path, ".gz") {
		if r, err = gzip.NewReader(r); err != nil {
			return nil, nil, fmt.Errorf("data: %s: %w", path, err)
		}
	}
	data, shape, err := readIDX(r, dims)
	if err != nil {
		return nil, nil, fmt.Errorf("%s: %w", path, err)
	}
	return data, shape, nil
}

// readIDX reads an IDX file with bytes as values and the given number of
// dimensions.
func readIDX(r io.Reader, dims int) ([]byte, []int, error) {
	head := make([]byte, 4+4*dims)
	if _, err := io.ReadFull(r, head); err != nil {
		return nil, nil, fmt.Errorf("%w: IDX header: %v", ErrData, err)
	}
	if head[0] != 0 || head[1] != 0 || head[2] != 8 || int(head[3]) != dims {
		return nil, nil, fmt.Errorf("%w: not an IDX file with bytes in %d dimensions", ErrData, dims)
	}
	shape, size := make([]int, dims), int64(1)
	for i := range shape {
		d := binary.BigEndian.Uint32(head[4+4*i:])
		if d == 0 || d > 1<<30 || size > (1<<31)/int64(d) {
			return nil, nil, fmt.Errorf("%w: IDX file with dimension %d", ErrData, d)
		}
		shape[i], size = int(d), size*int64(d)
	}
	// ReadAll grows with the data, so a wrong header cannot reserve memory.
	data, err := io.ReadAll(io.LimitReader(r, size))
	if err != nil {
		return nil, nil, fmt.Errorf("%w: IDX data: %v", ErrData, err)
	}
	if int64(len(data)) != size {
		return nil, nil, fmt.Errorf("%w: IDX file has %d values, its header says %d", ErrData, len(data), size)
	}
	return data, shape, nil
}
