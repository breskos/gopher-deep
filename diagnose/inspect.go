// Package diagnose shows what happens inside a network and explains it in
// words: dead neurons, vanishing gradients, the origin of a NaN, overfitting.
//
//	monitor := diagnose.NewMonitor(net, val)
//	history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{OnEpoch: monitor.OnEpoch})
//	report := monitor.Report(history)
//	for _, f := range report.Findings {
//		fmt.Println(f)
//	}
//	err = report.Save("training.html")
//
// Profile measures the time and memory of every layer.
package diagnose

import (
	"context"
	"errors"
	"fmt"
	"io"
	"math"
	"strings"
	"text/tabwriter"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
)

// Layer holds the statistics of one layer for a batch.
type Layer struct {
	nn.LayerInfo
	// Mean and Deviation describe the output values.
	Mean      float64 `json:"mean"`
	Deviation float64 `json:"deviation"`
	// Largest is the largest absolute output value.
	Largest float64 `json:"largest"`
	// Zeros is the share of output values that are exactly zero.
	Zeros float64 `json:"zeros"`
	// Units is the number of channels of an image or values of a row, and Dead
	// the number of those that are zero for every sample.
	Units int `json:"units"`
	Dead  int `json:"dead"`
	// Weight and Gradient are the root mean squares of the parameters and their
	// gradients. They are zero for layers without trained values.
	Weight   float64 `json:"weight"`
	Gradient float64 `json:"gradient"`
	// Bad counts output values and gradients that are NaN or infinite.
	Bad int `json:"bad,omitempty"`
}

// Inspection holds the statistics of all layers for a batch.
type Inspection struct {
	Loss   float64 `json:"loss"`
	Layers []Layer `json:"layers"`
}

// Inspect runs the network forward and backward on up to 64 samples of a data
// set, without training it, and measures every layer. A nil loss uses the
// default of nn.Fit. It overwrites Param.Grad, so do not call it between
// Backward and the step of a training loop of your own.
func Inspect(ctx context.Context, n *nn.Network, set data.Dataset, loss nn.Loss) (*Inspection, error) {
	if n == nil || set == nil || set.Len() == 0 {
		return nil, errors.New("diagnose: needs a network and data")
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	// Samples from everywhere, because many data sets are sorted by class.
	indices := make([]int, min(set.Len(), 64))
	for i := range indices {
		indices[i] = i * set.Len() / len(indices)
	}
	b, err := set.Batch(indices)
	if err != nil {
		return nil, err
	}
	if loss == nil {
		loss = nn.CrossEntropy
		if b.Classes == nil {
			loss = nn.MeanSquaredError
		}
	}
	params := n.Params()
	for _, p := range params {
		p.ZeroGrad()
	}
	t := grad.NewTape()
	r := &Inspection{}
	for _, l := range n.Layers() {
		r.Layers = append(r.Layers, Layer{LayerInfo: l})
	}
	out := n.Trace(t, t.Const(b.X), func(i int, y *grad.Var) { r.Layers[i].output(y) })
	l := loss(t, out, b)
	if err := t.Backward(l); err != nil {
		return nil, err
	}
	r.Loss = l.Item()
	for i := range r.Layers {
		r.Layers[i].params(params)
	}
	for _, p := range params {
		p.ZeroGrad()
	}
	return r, nil
}

func finite(x float64) bool { return !math.IsNaN(x) && !math.IsInf(x, 0) }

func (l *Layer) output(y *grad.Var) {
	v := y.Data()
	if len(v) == 0 {
		return
	}
	var sum, square float64
	zeros, good := 0, 0
	for _, x := range v {
		x := float64(x)
		if !finite(x) {
			l.Bad++
			continue
		}
		good++
		sum += x
		square += x * x
		l.Largest = max(l.Largest, math.Abs(x))
		if x == 0 {
			zeros++
		}
	}
	if good > 0 {
		l.Mean = sum / float64(good)
		l.Deviation = math.Sqrt(max(square/float64(good)-l.Mean*l.Mean, 0))
	}
	l.Zeros = float64(zeros) / float64(len(v))

	// A unit is a channel [samples, channels, height, width] or a value of the
	// last dimension.
	l.Units = y.Dim(-1)
	unit := func(i int) int { return i % l.Units }
	if y.Dims() == 4 {
		l.Units = y.Dim(1)
		area := y.Dim(2) * y.Dim(3)
		unit = func(i int) int { return i / area % l.Units }
	}
	alive := make([]bool, l.Units)
	for i, x := range v {
		if x != 0 {
			alive[unit(i)] = true
		}
	}
	for _, a := range alive {
		if !a {
			l.Dead++
		}
	}
}

func (l *Layer) params(all []*grad.Param) {
	var w, g float64
	n, trained := 0, 0
	for _, p := range all {
		if p.Buffer || !strings.HasPrefix(p.Name, l.Name+".") {
			continue
		}
		for _, x := range p.Value.Data() {
			w += float64(x) * float64(x)
			n++
		}
		if p.Grad == nil || p.Frozen {
			continue
		}
		for _, x := range p.Grad.Data() {
			trained++
			if !finite(float64(x)) {
				l.Bad++
				continue
			}
			g += float64(x) * float64(x)
		}
	}
	l.Weight, l.Gradient = math.Sqrt(w/float64(max(n, 1))), math.Sqrt(g/float64(max(trained, 1)))
}

// Bad returns the first layer whose output is NaN or infinite, or whose
// gradients are, and nil if all values are fine.
func (r *Inspection) Bad() *Layer {
	for i := range r.Layers {
		if r.Layers[i].Bad > 0 {
			return &r.Layers[i]
		}
	}
	return nil
}

// WriteSummary writes a table with all layers.
func (r *Inspection) WriteSummary(w io.Writer) error {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	_, _ = fmt.Fprintf(tw, "layer\toutput\tmean\tdeviation\tzeros\tdead units\tweights\tgradients\n")
	for _, l := range r.Layers {
		weight, gradient := "", ""
		if l.Params > 0 {
			weight, gradient = fmt.Sprintf("%.2g", l.Weight), fmt.Sprintf("%.2g", l.Gradient)
		}
		_, _ = fmt.Fprintf(tw, "%s %s\t%v\t%.2g\t%.2g\t%.0f %%\t%d of %d\t%s\t%s\n",
			l.Name, l.Type, l.Output, l.Mean, l.Deviation, 100*l.Zeros, l.Dead, l.Units, weight, gradient)
	}
	return tw.Flush()
}
