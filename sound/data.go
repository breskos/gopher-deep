package sound

import (
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

// Folder returns the recordings of a folder that has one subfolder per class:
//
//	words/yes/1.wav
//	words/yes/2.wav
//	words/no/1.wav
//
// All samples have the same length and the shape f.Shape(length), see Fit. labels
// holds the names of the subfolders in alphabetical order. The files are read
// every time they are used; data.InMemory keeps them.
func Folder(dir string, f *Features, length time.Duration) (set data.Dataset, labels []string, err error) {
	if f == nil {
		return nil, nil, fmt.Errorf("sound: Folder needs features")
	}
	if shape := f.Shape(length); shape[0] < 1 {
		return nil, nil, fmt.Errorf("sound: %v are shorter than one window", length)
	}
	entries, err := os.ReadDir(dir) // sorted by name
	if err != nil {
		return nil, nil, err
	}
	var files []string
	var classes []int
	for _, e := range entries {
		if !e.IsDir() || strings.HasPrefix(e.Name(), ".") {
			continue
		}
		inside, err := os.ReadDir(filepath.Join(dir, e.Name()))
		if err != nil {
			return nil, nil, err
		}
		for _, file := range inside {
			if strings.EqualFold(filepath.Ext(file.Name()), ".wav") && !strings.HasPrefix(file.Name(), ".") {
				files, classes = append(files, filepath.Join(dir, e.Name(), file.Name())), append(classes, len(labels))
			}
		}
		labels = append(labels, e.Name())
	}
	if len(files) == 0 {
		return nil, nil, fmt.Errorf("sound: no WAV files in subfolders of %s", dir)
	}
	return data.Func(len(files), func(i int) (data.Sample, error) {
		c, err := Load(files[i])
		if err != nil {
			return data.Sample{}, err
		}
		x, err := f.Fit(c, length)
		return data.Sample{X: x, Class: classes[i]}, err
	}), labels, nil
}

// Fit computes the features of a recording for a network that expects a certain
// length. Of longer recordings, the loudest part is used; shorter ones get
// silence on both sides.
func (f *Features) Fit(c *Clip, length time.Duration) (*tensor.Tensor, error) {
	if c == nil {
		return nil, fmt.Errorf("sound: Fit needs a clip, not nil")
	}
	c, err := c.Resample(f.config.Rate)
	if err != nil {
		return nil, err
	}
	n := f.samples(length)
	if f.Steps(n) < 1 {
		return nil, fmt.Errorf("sound: %v are shorter than one window", length)
	}
	samples := make([]float32, n)
	if len(c.Samples) > n {
		copy(samples, c.Samples[loudest(c.Samples, n):])
	} else {
		copy(samples[(n-len(c.Samples))/2:], c.Samples)
	}
	return f.Compute(&Clip{Rate: c.Rate, Samples: samples})
}

// loudest returns the start of the n neighboring samples with the most energy.
func loudest(samples []float32, n int) int {
	var sum, most float64
	best := 0
	for i, v := range samples {
		sum += float64(v) * float64(v)
		if i >= n {
			old := float64(samples[i-n])
			sum -= old * old
		}
		if i >= n-1 && sum > most {
			most, best = sum, i-n+1
		}
	}
	return best
}

// Delay returns a transformation for data.Apply that moves the features by up to
// n steps, earlier or later, because words do not always start at the same time.
// The gap repeats the first or last step.
func Delay(n int) data.Transform {
	return func(rng *rand.Rand, x *tensor.Tensor) {
		steps, bands, ok := sequence(x)
		if !ok || n < 1 {
			return
		}
		by, old := rng.IntN(2*n+1)-n, append([]float32(nil), x.Data()...)
		for i := range steps {
			from := min(max(i-by, 0), steps-1)
			copy(x.Data()[i*bands:(i+1)*bands], old[from*bands:])
		}
	}
}

// Mask returns a transformation for data.Apply that replaces up to the given
// numbers of neighboring steps and bands by the mean of the sample. The network
// learns not to rely on a single moment or frequency (SpecAugment).
func Mask(steps, bands int) data.Transform {
	return func(rng *rand.Rand, x *tensor.Tensor) {
		rows, columns, ok := sequence(x)
		if !ok {
			return
		}
		var sum float64
		for _, v := range x.Data() {
			sum += float64(v)
		}
		mean := float32(sum / float64(x.Len()))
		hide := func(size, most int) (from, to int) {
			n := rng.IntN(min(max(most, 0), size) + 1)
			from = rng.IntN(size - n + 1)
			return from, from + n
		}
		top, bottom := hide(rows, steps)
		left, right := hide(columns, bands)
		for i := range rows {
			for k := range columns {
				if i >= top && i < bottom || k >= left && k < right {
					x.Data()[i*columns+k] = mean
				}
			}
		}
	}
}

func sequence(x *tensor.Tensor) (steps, values int, ok bool) {
	if x.Dims() != 2 || x.Len() == 0 {
		return 0, 0, false
	}
	return x.Dim(0), x.Dim(1), true
}
