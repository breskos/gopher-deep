package data

import (
	"bufio"
	"encoding/csv"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
	"strconv"
	"strings"
	"sync"

	"github.com/breskos/gopher-deep/tensor"
)

type parallel struct {
	Dataset
	workers int
}

// Parallel returns a data set that reads the samples of a batch with several
// goroutines. It makes data that is slow to read or decode, such as
// ImageFolder, several times faster. The data set must allow calls of Batch
// from several goroutines, like all in this package except those with random
// changes; put Apply around Parallel, not inside.
func Parallel(set Dataset, workers int) Dataset { return parallel{set, max(workers, 1)} }

func (p parallel) sampleClasses() ([]int, error) { return SampleClasses(p.Dataset) }

func (p parallel) Batch(indices []int) (Batch, error) {
	workers := min(p.workers, len(indices))
	if workers <= 1 {
		return p.Dataset.Batch(indices)
	}
	parts, errs := make([]Batch, workers), make([]error, workers)
	var wg sync.WaitGroup
	for i := range workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			parts[i], errs[i] = p.Dataset.Batch(indices[i*len(indices)/workers : (i+1)*len(indices)/workers])
		}()
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		return Batch{}, err
	}
	var x, y []*tensor.Tensor
	var classes []int
	for _, b := range parts {
		x, classes = append(x, b.X), append(classes, b.Classes...)
		if b.Y != nil {
			y = append(y, b.Y)
		}
	}
	b := Batch{Classes: classes}
	var err error
	if b.X, err = stack(x); err == nil && len(y) > 0 {
		b.Y, err = stack(y)
	}
	return b, err
}

// stack puts batches of the same sample shape one after another.
func stack(parts []*tensor.Tensor) (*tensor.Tensor, error) {
	var all []float32
	n := 0
	for _, p := range parts {
		if p == nil || !slices.Equal(p.Shape()[1:], parts[0].Shape()[1:]) {
			return nil, fmt.Errorf("%w: samples of different shapes", ErrData)
		}
		all, n = append(all, p.Data()...), n+p.Dim(0)
	}
	return tensor.FromSlice(all, append([]int{n}, parts[0].Shape()[1:]...)...)
}

// Sample is one sample for Func.
type Sample struct {
	// X is the input.
	X *tensor.Tensor
	// Class is the class index, if Y is nil.
	Class int
	// Y holds the target values for regression, or nil.
	Y []float32
}

type function struct {
	n    int
	read func(i int) (Sample, error)
}

// Func returns a data set of n samples that a function reads or creates on
// demand, for example from a database. All samples must have the same shape.
// Use Parallel if the function is slow and can run in several goroutines.
func Func(n int, read func(i int) (Sample, error)) Dataset { return function{n, read} }

func (f function) Len() int { return f.n }

func (f function) Batch(indices []int) (Batch, error) {
	var b Batch
	var x, y []float32
	var shape []int
	values := -1
	for _, i := range indices {
		if i < 0 || i >= f.n {
			return b, fmt.Errorf("%w: no sample %d of %d", ErrData, i, f.n)
		}
		s, err := f.read(i)
		if err != nil {
			return b, fmt.Errorf("data: sample %d: %w", i, err)
		}
		if s.X == nil || shape != nil && !slices.Equal(shape, s.X.Shape()) || values >= 0 && values != len(s.Y) {
			return b, fmt.Errorf("%w: sample %d has another shape than those before", ErrData, i)
		}
		shape, values = s.X.Shape(), len(s.Y)
		x, y = append(x, s.X.Data()...), append(y, s.Y...)
		if s.Y == nil {
			b.Classes = append(b.Classes, s.Class)
		}
	}
	var err error
	if b.X, err = tensor.FromSlice(x, append([]int{len(indices)}, shape...)...); err != nil {
		return b, fmt.Errorf("data: batch: %w", err)
	}
	if y != nil {
		b.Y, err = tensor.FromSlice(y, len(indices), values)
	}
	return b, err
}

type joined struct{ sets []Dataset }

// Join returns a data set for networks with several inputs, see nn.Inputs. All
// sets describe the same samples in the same order. The inputs of a sample stand
// one after another in a row, and the targets are those of the first set.
func Join(sets ...Dataset) (Dataset, error) {
	if len(sets) == 0 {
		return nil, errNoSet
	}
	for _, s := range sets {
		if s == nil {
			return nil, errNoSet
		}
		if s.Len() != sets[0].Len() {
			return nil, fmt.Errorf("%w: sets of %d and %d samples cannot be joined", ErrData, sets[0].Len(), s.Len())
		}
	}
	return joined{slices.Clone(sets)}, nil
}

func (j joined) Len() int                      { return j.sets[0].Len() }
func (j joined) sampleClasses() ([]int, error) { return SampleClasses(j.sets[0]) }

func (j joined) Batch(indices []int) (Batch, error) {
	parts, width := make([]Batch, len(j.sets)), 0
	for i, s := range j.sets {
		var err error
		if parts[i], err = s.Batch(indices); err == nil {
			err = valid(parts[i], len(indices))
		}
		if err != nil {
			return Batch{}, err
		}
		width += parts[i].X.Len() / len(indices)
	}
	x, _ := tensor.New(len(indices), width) // cannot fail: valid has checked the parts
	row := x.Data()
	for i := range indices {
		for _, p := range parts {
			n := p.X.Len() / len(indices)
			copy(row, p.X.Data()[i*n:(i+1)*n])
			row = row[n:]
		}
	}
	return Batch{X: x, Y: parts[0].Y, Classes: parts[0].Classes}, nil
}

// Moments returns the mean and the deviation of every channel of images, or of
// every value of rows and sequences, over a whole data set. Use them for
// nn.Normalize, and compute them on the training data only. The deviation of a
// constant channel is reported as 1.
func Moments(set Dataset) (mean, deviation []float32, err error) {
	if set == nil {
		return nil, nil, errNoSet
	}
	var count float64
	var m, s []float64 // running mean and sum of squared differences
	err = eachBatch(set, func(b Batch) error {
		shape := b.X.Shape()
		c, size := shape[len(shape)-1], 1
		if len(shape) >= 4 { // images
			c = shape[1]
			size = b.X.Len() / (shape[0] * c)
		}
		if m == nil {
			m, s = make([]float64, c), make([]float64, c)
		}
		if len(m) != c {
			return fmt.Errorf("%w: samples of different shapes", ErrData)
		}
		for o := 0; o < b.X.Len(); o += c * size {
			for i := range size {
				count++
				for k := range c {
					v := float64(b.X.Data()[o+k*size+i])
					d := v - m[k]
					m[k] += d / count
					s[k] += d * (v - m[k])
				}
			}
		}
		return nil
	})
	if err != nil {
		return nil, nil, err
	}
	for k := range m {
		d := math.Sqrt(s[k] / count)
		if !(d > 1e-12) {
			d = 1
		}
		mean, deviation = append(mean, float32(m[k])), append(deviation, float32(d))
	}
	return mean, deviation, nil
}

// valid checks that a data set, perhaps one of the user, has returned the inputs of n samples.
func valid(b Batch, n int) error {
	if b.X == nil || b.X.Dims() < 2 || b.X.Dim(0) != n {
		return fmt.Errorf("%w: a batch of %d samples has the inputs %v", ErrData, n, b.X)
	}
	return nil
}

// eachBatch reads a data set once from start to end.
func eachBatch(set Dataset, f func(b Batch) error) error {
	const size = 64
	n := set.Len()
	if n == 0 {
		return fmt.Errorf("%w: no samples", ErrData)
	}
	for start := 0; start < n; start += size {
		indices := make([]int, 0, size)
		for i := start; i < min(start+size, n); i++ {
			indices = append(indices, i)
		}
		b, err := set.Batch(indices)
		if err != nil {
			return err
		}
		if err := valid(b, len(indices)); err != nil {
			return err
		}
		if err := f(b); err != nil {
			return err
		}
	}
	return nil
}

// CSVConfig describes the columns of a CSV file.
type CSVConfig struct {
	// Inputs are the columns with the input values. Empty selects all others.
	Inputs []string
	// Targets are the columns with the target values, for regression.
	Targets []string
	// Class is the column with the name of the class, for classification.
	Class string
	// Comma separates the values. Default ','.
	Comma rune
}

// CSVFile is a data set in a CSV file. It keeps only the positions of the rows
// in memory and reads the rows when they are needed, so the file can be larger
// than the memory. InMemory makes small files faster. Close it at the end.
type CSVFile struct {
	f               *os.File
	comma           rune
	offsets         []int64 // of every row, and the end of the last one
	columns         int
	inputs, targets []int
	names           []string
	classes         []int
	labels          []string
}

// OpenCSV opens a CSV file whose first row holds the names of the columns. It
// reads the file once to find the rows and checks that every value is a number.
// Rows with missing values are an error that names the line.
//
//	set, err := data.OpenCSV("houses.csv", data.CSVConfig{Targets: []string{"price"}})
func OpenCSV(path string, cfg CSVConfig) (*CSVFile, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	c := &CSVFile{f: f, comma: cfg.Comma}
	if c.comma == 0 {
		c.comma = ','
	}
	if err := c.index(cfg); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return c, nil
}

func (c *CSVFile) index(cfg CSVConfig) error {
	r := csv.NewReader(bufio.NewReaderSize(c.f, 1<<16))
	r.Comma, r.ReuseRecord = c.comma, true
	head, err := r.Read()
	if err != nil {
		return fmt.Errorf("%w: names of the columns: %v", ErrData, err)
	}
	c.columns = len(head)
	head = slices.Clone(head)
	head[0] = strings.TrimPrefix(head[0], "\uFEFF") // written by some spreadsheets
	class := -1
	find := func(name string) (int, error) {
		i := slices.Index(head, name)
		if i < 0 {
			return 0, fmt.Errorf("%w: no column %q in %q", ErrData, name, head)
		}
		return i, nil
	}
	if (cfg.Class == "") == (len(cfg.Targets) == 0) {
		return fmt.Errorf("%w: choose either Class or Targets", ErrData)
	}
	if cfg.Class != "" {
		if class, err = find(cfg.Class); err != nil {
			return err
		}
	}
	for _, name := range cfg.Targets {
		i, err := find(name)
		if err != nil {
			return err
		}
		c.targets = append(c.targets, i)
	}
	for _, name := range cfg.Inputs {
		i, err := find(name)
		if err != nil {
			return err
		}
		c.inputs = append(c.inputs, i)
	}
	if len(cfg.Inputs) == 0 {
		for i := range head {
			if i != class && !slices.Contains(c.targets, i) {
				c.inputs = append(c.inputs, i)
			}
		}
	}
	if len(c.inputs) == 0 {
		return fmt.Errorf("%w: no input columns", ErrData)
	}
	for _, i := range c.inputs {
		c.names = append(c.names, head[i])
	}
	var names []string
	c.offsets = []int64{r.InputOffset()}
	x, y := make([]float32, len(c.inputs)), make([]float32, len(c.targets))
	for {
		row, err := r.Read()
		if err == io.EOF {
			break
		}
		if err != nil {
			return fmt.Errorf("%w: %v", ErrData, err)
		}
		if err := errors.Join(numbers(x, row, c.inputs), numbers(y, row, c.targets)); err != nil {
			line, _ := r.FieldPos(0)
			return fmt.Errorf("line %d: %w", line, err)
		}
		if class >= 0 {
			names = append(names, strings.Clone(row[class]))
		}
		c.offsets = append(c.offsets, r.InputOffset())
	}
	if len(c.offsets) == 1 {
		return fmt.Errorf("%w: no rows", ErrData)
	}
	if class >= 0 {
		c.classes, c.labels = Classes(names)
	}
	return nil
}

func numbers(dst []float32, row []string, columns []int) error {
	for k, i := range columns {
		v, err := strconv.ParseFloat(strings.TrimSpace(row[i]), 32)
		if err != nil || math.IsNaN(v) || math.IsInf(v, 0) {
			return fmt.Errorf("%w: column %d: %q is not a number", ErrData, i+1, row[i])
		}
		dst[k] = float32(v)
	}
	return nil
}

// Close closes the file.
func (c *CSVFile) Close() error { return c.f.Close() }

// Columns returns the names of the input columns.
func (c *CSVFile) Columns() []string { return slices.Clone(c.names) }

// Labels returns the names of the classes in alphabetical order, for
// nn.Config.Labels.
func (c *CSVFile) Labels() []string { return slices.Clone(c.labels) }

// Len returns the number of rows.
func (c *CSVFile) Len() int { return len(c.offsets) - 1 }

func (c *CSVFile) sampleClasses() ([]int, error) {
	if c.classes == nil {
		return nil, fmt.Errorf("%w: the file has no classes", ErrData)
	}
	return c.classes, nil
}

// Batch reads some rows. It is safe for concurrent use.
func (c *CSVFile) Batch(indices []int) (Batch, error) {
	x, err := tensor.New(len(indices), len(c.inputs))
	b := Batch{X: x}
	if err == nil && len(c.targets) > 0 {
		b.Y, err = tensor.New(len(indices), len(c.targets))
	}
	if err != nil {
		return Batch{}, fmt.Errorf("data: batch: %w", err)
	}
	for k, i := range indices {
		if i < 0 || i >= c.Len() {
			return Batch{}, fmt.Errorf("%w: no sample %d of %d", ErrData, i, c.Len())
		}
		r := csv.NewReader(io.NewSectionReader(c.f, c.offsets[i], c.offsets[i+1]-c.offsets[i]))
		r.Comma, r.FieldsPerRecord = c.comma, c.columns
		row, err := r.Read()
		if err != nil {
			return Batch{}, fmt.Errorf("data: row %d: %w", i, err)
		}
		if err := numbers(x.Data()[k*len(c.inputs):(k+1)*len(c.inputs)], row, c.inputs); err != nil {
			return Batch{}, err
		}
		if b.Y != nil {
			if err := numbers(b.Y.Data()[k*len(c.targets):(k+1)*len(c.targets)], row, c.targets); err != nil {
				return Batch{}, err
			}
			continue
		}
		b.Classes = append(b.Classes, c.classes[i])
	}
	return b, nil
}
