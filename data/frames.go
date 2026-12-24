package data

import (
	"fmt"
	"os"
	"path/filepath"
	"strings"

	"github.com/breskos/gopher-deep/tensor"
)

type frames struct {
	images  *folder // the images of all samples one after another
	classes []int
	count   int
}

// FrameFolder returns samples that consist of several images: videos as single
// frames, or the layers of a scan. The folder has one subfolder per class, and in it
// one folder with images per sample:
//
//	moves/wave/video1/001.jpg
//	moves/wave/video1/002.jpg
//	moves/clap/video7/001.jpg
//
// A sample has the shape [count, channels, height, width]. Its images are taken in
// the order of their names, count of them, evenly spread from the first to the last;
// from shorter folders, some are taken several times. They are read every time they
// are used; InMemory keeps them, and Parallel reads several samples at once.
func FrameFolder(dir string, count int, size ImageSize) (set Dataset, labels []string, err error) {
	if _, err := tensor.Size(append([]int{count}, size.Shape()...)); err != nil {
		return nil, nil, fmt.Errorf("data: frames: %w", err)
	}
	s := &frames{images: &folder{size: size}, count: count}
	kinds, err := folders(dir)
	if err != nil {
		return nil, nil, err
	}
	for class, kind := range kinds {
		samples, err := folders(filepath.Join(dir, kind))
		if err != nil {
			return nil, nil, err
		}
		for _, sample := range samples {
			files, err := images(filepath.Join(dir, kind, sample))
			if err != nil {
				return nil, nil, err
			}
			if len(files) == 0 {
				return nil, nil, fmt.Errorf("%w: no images in %s", ErrData, filepath.Join(dir, kind, sample))
			}
			for i := range count {
				at := 0
				if count > 1 {
					at = (i*(len(files)-1) + (count-1)/2) / (count - 1)
				}
				s.images.files = append(s.images.files, files[at])
			}
			s.classes = append(s.classes, class)
		}
	}
	if len(s.classes) == 0 {
		return nil, nil, fmt.Errorf("%w: no folders with images in the subfolders of %s", ErrData, dir)
	}
	return s, kinds, nil
}

// folders returns the names of the visible folders in dir in alphabetical order.
func folders(dir string) (names []string, err error) {
	entries, err := os.ReadDir(dir)
	for _, e := range entries {
		if e.IsDir() && !strings.HasPrefix(e.Name(), ".") {
			names = append(names, e.Name())
		}
	}
	return names, err
}

// images returns the paths of the images in dir in alphabetical order.
func images(dir string) (files []string, err error) {
	entries, err := os.ReadDir(dir)
	for _, e := range entries {
		switch strings.ToLower(filepath.Ext(e.Name())) {
		case ".png", ".jpg", ".jpeg", ".gif":
			files = append(files, filepath.Join(dir, e.Name()))
		}
	}
	return files, err
}

func (s *frames) Len() int { return len(s.classes) }

func (s *frames) sampleClasses() ([]int, error) { return s.classes, nil }

func (s *frames) Batch(indices []int) (Batch, error) {
	all := make([]int, 0, len(indices)*s.count)
	classes := make([]int, 0, len(indices))
	for _, i := range indices {
		if i < 0 || i >= len(s.classes) {
			return Batch{}, fmt.Errorf("%w: no sample %d of %d", ErrData, i, len(s.classes))
		}
		classes = append(classes, s.classes[i])
		for f := range s.count {
			all = append(all, i*s.count+f)
		}
	}
	b, err := s.images.Batch(all)
	if err != nil {
		return Batch{}, err
	}
	x, err := b.X.Reshape(append([]int{len(indices), s.count}, s.images.size.Shape()...)...)
	return Batch{X: x, Classes: classes}, err
}
