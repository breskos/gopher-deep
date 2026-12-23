package data

import (
	"errors"
	"fmt"
	"hash/maphash"
	"io"
	"math"
	"slices"
	"text/tabwriter"
)

// Column describes the values of one channel of images, or of one value of rows
// and sequences.
type Column struct {
	// Mean, Deviation, Low and High ignore values that are not finite.
	Mean, Deviation, Low, High float64
	// Invalid counts values that are NaN or infinite.
	Invalid int
	// Outliers counts values more than 6 deviations away from the mean.
	Outliers int
}

// Analysis is the result of Analyze.
type Analysis struct {
	// Samples is the number of samples, Shape the shape of one.
	Samples int
	Shape   []int
	// Columns describes the input values.
	Columns []Column
	// Classes counts the samples of every class. It is nil for regression.
	Classes []int
	// Duplicates holds groups of samples with exactly the same input.
	Duplicates [][]int
	// Conflicts holds those of the groups whose classes differ, so at least one
	// of the labels is wrong.
	Conflicts [][]int
	// Outliers holds the samples with outliers or invalid values, at most 100.
	Outliers []int
}

// Analyze reads a whole data set twice and looks for common problems: rare
// classes, values that are missing, constant or extreme, and samples that occur
// more than once. Duplicates are a trap if they end up in both the training and
// the test data. It finds them among all samples, so call it before Split. For
// texts, only the classes and duplicates mean something, not the columns.
func Analyze(set Dataset) (*Analysis, error) {
	if set == nil {
		return nil, errNoSet
	}
	a := &Analysis{Samples: set.Len()}
	var classes []int
	seed := maphash.MakeSeed()
	same := map[uint64][]int{}
	var count, squares []float64
	size := 1 // values of a channel that follow each other
	column := func(i int) *Column { return &a.Columns[i/size%len(a.Columns)] }
	n := 0
	err := eachBatch(set, func(b Batch) error {
		shape := b.X.Shape()
		if a.Shape == nil {
			a.Shape = shape[1:]
			c := shape[len(shape)-1]
			if len(shape) >= 4 { // images
				c = shape[1]
				size = b.X.Len() / (shape[0] * c)
			}
			a.Columns, count, squares = make([]Column, c), make([]float64, c), make([]float64, c)
			for i := range a.Columns {
				a.Columns[i].Low, a.Columns[i].High = math.Inf(1), math.Inf(-1)
			}
		}
		if !slices.Equal(a.Shape, shape[1:]) {
			return fmt.Errorf("%w: samples of different shapes", ErrData)
		}
		if len(b.Classes) == shape[0] {
			classes = append(classes, b.Classes...)
		}
		per := b.X.Len() / shape[0]
		for k := range shape[0] {
			var h maphash.Hash
			h.SetSeed(seed)
			for i, f := range b.X.Data()[k*per : (k+1)*per] {
				bits := math.Float32bits(f + 0) // -0 is the same as 0
				_, _ = h.Write([]byte{byte(bits), byte(bits >> 8), byte(bits >> 16), byte(bits >> 24)})
				v, c := float64(f), column(i)
				if math.IsNaN(v) || math.IsInf(v, 0) {
					c.Invalid++
					continue
				}
				at := i / size % len(a.Columns)
				count[at]++
				d := v - c.Mean
				c.Mean += d / count[at]
				squares[at] += d * (v - c.Mean)
				c.Low, c.High = min(c.Low, v), max(c.High, v)
			}
			same[h.Sum64()] = append(same[h.Sum64()], n)
			n++
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	for i := range a.Columns {
		c := &a.Columns[i]
		if count[i] == 0 {
			c.Mean, c.Low, c.High = math.NaN(), math.NaN(), math.NaN()
			c.Deviation = math.NaN()
			continue
		}
		c.Deviation = math.Sqrt(squares[i] / count[i])
	}
	n = 0
	err = eachBatch(set, func(b Batch) error {
		per := b.X.Len() / b.X.Dim(0)
		if b.X.Len() == 0 {
			return errors.New("data: samples without values")
		}
		for o := 0; o < b.X.Len(); o += per {
			odd := false
			for i, f := range b.X.Data()[o : o+per] {
				v, c := float64(f), column(i)
				if math.IsNaN(v) || math.IsInf(v, 0) {
					odd = true
				} else if math.Abs(v-c.Mean) > 6*c.Deviation && c.Deviation > 0 {
					c.Outliers++
					odd = true
				}
			}
			if odd && len(a.Outliers) < 100 {
				a.Outliers = append(a.Outliers, n)
			}
			n++
		}
		return nil
	})
	if err != nil {
		return nil, err
	}
	for _, group := range same {
		if len(group) > 1 {
			a.Duplicates = append(a.Duplicates, group)
		}
	}
	slices.SortFunc(a.Duplicates, func(x, y []int) int { return x[0] - y[0] })
	if len(classes) == a.Samples {
		a.Classes = make([]int, max(slices.Max(classes)+1, 0))
		for _, c := range classes {
			if c >= 0 {
				a.Classes[c]++
			}
		}
		for _, group := range a.Duplicates {
			if slices.ContainsFunc(group, func(i int) bool { return classes[i] != classes[group[0]] }) {
				a.Conflicts = append(a.Conflicts, group)
			}
		}
	}
	return a, nil
}

// Findings describes the problems in plain words. It is empty if there are none.
func (a *Analysis) Findings() []string {
	var out []string
	add := func(format string, args ...any) { out = append(out, fmt.Sprintf(format, args...)) }
	invalid, constant, outliers := 0, 0, 0
	low, high := math.Inf(1), 0.0
	for _, c := range a.Columns {
		invalid += c.Invalid
		outliers += c.Outliers
		switch {
		case c.Deviation == 0:
			constant++
		case c.Deviation > 0:
			scale := max(math.Abs(c.Mean), c.Deviation)
			low, high = min(low, scale), max(high, scale)
		}
	}
	if invalid > 0 {
		add("%d values are NaN or infinite; training will fail. Remove or replace them.", invalid)
	}
	if constant > 0 {
		add("%d of %d columns always have the same value and say nothing.", constant, len(a.Columns))
	}
	if high > 100*low || high > 100 {
		add("The columns are on very different or large scales, from about %.3g to %.3g. Use Moments and nn.Normalize.", low, high)
	}
	if outliers > 0 {
		add("%d values are more than 6 deviations away from the mean. Look at the samples in Outliers.", outliers)
	}
	if extra := a.extra(); extra > 0 {
		add("%d samples are copies of others. Remove them before Split, or the test looks better than it is.", extra)
	}
	if len(a.Conflicts) > 0 {
		add("%d groups of equal samples have different classes, so some labels are wrong.", len(a.Conflicts))
	}
	if len(a.Classes) > 1 {
		least, most := slices.Min(a.Classes), slices.Max(a.Classes)
		switch {
		case least == 0:
			add("Class %d has no samples.", slices.Index(a.Classes, 0))
		case most > 10*least:
			add("Class %d has only %d samples, the largest class has %d. Use ClassWeights or Balance.", slices.Index(a.Classes, least), least, most)
		}
	}
	return out
}

// extra returns the number of samples that could be removed as copies.
func (a *Analysis) extra() int {
	n := 0
	for _, g := range a.Duplicates {
		n += len(g) - 1
	}
	return n
}

// WriteSummary writes the numbers and findings as text. labels names the
// classes and may be nil. Of many columns, it shows the first 20.
func (a *Analysis) WriteSummary(w io.Writer, labels []string) error {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0) // Flush returns the errors
	_, _ = fmt.Fprintf(tw, "%d samples of %v, %d copies\n\ncolumn\tmean\tdeviation\tlow\thigh\tinvalid\toutliers\n", a.Samples, a.Shape, a.extra())
	for i, c := range a.Columns[:min(len(a.Columns), 20)] {
		_, _ = fmt.Fprintf(tw, "%d\t%.4g\t%.4g\t%.4g\t%.4g\t%d\t%d\n", i, c.Mean, c.Deviation, c.Low, c.High, c.Invalid, c.Outliers)
	}
	if len(a.Classes) > 0 {
		_, _ = fmt.Fprint(tw, "\nclass\tsamples\tshare\n")
		for i, k := range a.Classes {
			name := fmt.Sprint(i)
			if i < len(labels) {
				name = labels[i]
			}
			_, _ = fmt.Fprintf(tw, "%s\t%d\t%.1f %%\n", name, k, 100*float64(k)/float64(a.Samples))
		}
	}
	if f := a.Findings(); len(f) > 0 {
		_, _ = fmt.Fprint(tw, "\n")
		for _, s := range f {
			_, _ = fmt.Fprintf(tw, "- %s\n", s)
		}
	}
	return tw.Flush()
}
