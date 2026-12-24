package objects

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"text/tabwriter"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Evaluation tells how well a network finds things.
type Evaluation struct {
	// Images, Things and Found count the images, the things in them, and the
	// things that the network has found with a score of at least 0.3.
	Images, Things, Found int
	// Classes holds the results of every class.
	Classes []ClassEvaluation
}

// ClassEvaluation holds the results of one class.
type ClassEvaluation struct {
	// Things is the number of things of this class in the images.
	Things int
	// Precision is the share of right ones among the things that were found with
	// a score of at least 0.3, Recall the share of all things that were found. A
	// thing is found if its box overlaps by at least 0.5.
	Precision, Recall float64
	// AP50 is the average precision over all scores, from 0 to 1, for an overlap
	// of at least 0.5. AP is the mean for overlaps from 0.5 to 0.95 in steps of
	// 0.05, which also judges how exact the boxes are.
	AP50, AP float64
}

// lowest is the smallest score that counts for the average precision.
const lowest = 0.01

// Evaluate runs a network on all images of a set. The average precision is
// computed as for the COCO data set.
func Evaluate(ctx context.Context, net *nn.Network, set *Set) (*Evaluation, error) {
	if set == nil {
		return nil, errors.New("objects: no data set")
	}
	out, _, err := nn.Outputs(ctx, net, set.images)
	if err != nil {
		return nil, err
	}
	found, err := readAll(out, set.classes)
	if err != nil {
		return nil, err
	}
	return Compare(found, set.boxes, set.classes)
}

func readAll(out *tensor.Tensor, classes int) ([][]Object, error) {
	if out == nil || out.Dims() != 4 || out.Dim(3) != classes+4 {
		return nil, fmt.Errorf("%w: outputs %v for %d classes", ErrShape, out, classes)
	}
	found, size := make([][]Object, out.Dim(0)), out.Len()/out.Dim(0)
	for i := range found {
		var err error
		if found[i], err = Decode(out.Data()[i*size:(i+1)*size], out.Shape()[1:], lowest); err != nil {
			return nil, err
		}
	}
	return found, nil
}

// Compare compares what was found in some images with what is in them.
func Compare(found [][]Object, want [][]Box, classes int) (*Evaluation, error) {
	if len(found) != len(want) || classes < 1 {
		return nil, fmt.Errorf("%w: results for %d images, boxes for %d, %d classes", ErrShape, len(found), len(want), classes)
	}
	e := &Evaluation{Images: len(want), Classes: make([]ClassEvaluation, classes)}
	type hit struct {
		image int
		Object
	}
	hits, things := make([][]hit, classes), make([][][]Box, classes)
	for c := range things {
		things[c] = make([][]Box, len(want))
	}
	for i := range want {
		for _, b := range want[i] {
			if b.Class < 0 || b.Class >= classes {
				return nil, fmt.Errorf("%w: class %d of %d", ErrShape, b.Class, classes)
			}
			things[b.Class][i] = append(things[b.Class][i], b)
			e.Classes[b.Class].Things++
			e.Things++
		}
		for _, o := range found[i] {
			if o.Class < 0 || o.Class >= classes {
				return nil, fmt.Errorf("%w: class %d of %d", ErrShape, o.Class, classes)
			}
			hits[o.Class] = append(hits[o.Class], hit{i, o})
			if o.Score >= 0.3 {
				e.Found++
			}
		}
	}
	for c := range e.Classes {
		r := &e.Classes[c]
		slices.SortStableFunc(hits[c], func(a, b hit) int { return cmp.Compare(b.Score, a.Score) })
		for step := range 10 {
			need := 0.5 + 0.05*float64(step)
			taken := make([][]bool, len(want))
			for i := range taken {
				taken[i] = make([]bool, len(things[c][i]))
			}
			right := 0
			var precision, recall []float64
			for k, h := range hits[c] {
				best, at := need-1e-9, -1
				for j, b := range things[c][h.image] {
					if o := h.Overlap(b); !taken[h.image][j] && o >= best {
						best, at = o, j
					}
				}
				if at >= 0 {
					taken[h.image][at] = true
					right++
				}
				precision = append(precision, float64(right)/float64(k+1))
				recall = append(recall, float64(right)/float64(max(r.Things, 1)))
				if step == 0 && h.Score >= 0.3 {
					r.Precision, r.Recall = precision[k], recall[k]
				}
			}
			ap := averagePrecision(precision, recall)
			if step == 0 {
				r.AP50 = ap
			}
			r.AP += ap / 10
		}
	}
	return e, nil
}

// averagePrecision is the mean of the best precision at 101 values of recall.
func averagePrecision(precision, recall []float64) float64 {
	for k := len(precision) - 2; k >= 0; k-- {
		precision[k] = max(precision[k], precision[k+1])
	}
	var sum float64
	k := 0
	for step := range 101 {
		for k < len(recall) && recall[k] < float64(step)/100-1e-9 {
			k++
		}
		if k == len(recall) {
			break
		}
		sum += precision[k]
	}
	return sum / 101
}

// AP50 returns the mean of AP50 over all classes that occur, often called mAP50.
func (e *Evaluation) AP50() float64 {
	return e.mean(func(c ClassEvaluation) float64 { return c.AP50 })
}

// AP returns the mean of AP over all classes that occur, often called mAP.
func (e *Evaluation) AP() float64 { return e.mean(func(c ClassEvaluation) float64 { return c.AP }) }

func (e *Evaluation) mean(f func(ClassEvaluation) float64) float64 {
	var sum float64
	n := 0
	for _, c := range e.Classes {
		if c.Things > 0 {
			sum += f(c)
			n++
		}
	}
	return sum / float64(max(n, 1))
}

// WriteSummary writes a table with the results of every class. labels names them
// and may be nil.
func (e *Evaluation) WriteSummary(w io.Writer, labels []string) error {
	t := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0) // keeps the first error for Flush
	_, _ = fmt.Fprintf(t, "%d things in %d images, %d found\n\nclass\tthings\tprecision\trecall\tAP50\tAP\n", e.Things, e.Images, e.Found)
	for i, c := range e.Classes {
		name := fmt.Sprint(i)
		if i < len(labels) {
			name = labels[i]
		}
		_, _ = fmt.Fprintf(t, "%s\t%d\t%.3f\t%.3f\t%.3f\t%.3f\n", name, c.Things, c.Precision, c.Recall, c.AP50, c.AP)
	}
	_, _ = fmt.Fprintf(t, "mean\t\t\t\t%.3f\t%.3f\n", e.AP50(), e.AP())
	return t.Flush()
}

// AP50 is the mean average precision as a metric for nn.FitConfig. The accuracy
// that Fit reports has no meaning for detectors.
var AP50 = nn.Metric{Name: "AP50", Higher: true, Value: func(out *tensor.Tensor, want data.Batch) (float64, error) {
	if out == nil || want.Y == nil || out.Dims() != 4 || !slices.Equal(out.Shape(), want.Y.Shape()) || out.Dim(3) < 5 {
		return 0, fmt.Errorf("%w: outputs %v and targets %v", ErrShape, out, want.Y)
	}
	h, w, width := out.Dim(1), out.Dim(2), out.Dim(3)
	found, err := readAll(out, width-4)
	if err != nil {
		return 0, err
	}
	things := make([][]Box, out.Dim(0))
	for i, v := range want.Y.Data() {
		if c := i % width; c < width-4 && v == 1 {
			square := i / width
			image, y, x := square/(h*w), square/w%h, square%w
			things[image] = append(things[image], box(want.Y.Data()[i-c+width-4:], x, y, w, h, c))
		}
	}
	e, err := Compare(found, things, width-4)
	if err != nil {
		return 0, err
	}
	return e.AP50(), nil
}}
