package diagnose

import (
	"context"
	"errors"
	"fmt"
	"io"
	"slices"
	"text/tabwriter"
	"time"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// LayerProfile tells what one layer costs for a prediction.
type LayerProfile struct {
	nn.LayerInfo
	// Time is the median time of the layer.
	Time time.Duration `json:"time"`
	// Work is the number of multiply-adds.
	Work int64 `json:"work"`
	// Memory is the size of the output in bytes.
	Memory int `json:"memory"`
}

// Costs holds the costs of all layers.
type Costs struct {
	Layers []LayerProfile `json:"layers"`
	// Time and Work are the sums over all layers.
	Time time.Duration `json:"time"`
	Work int64         `json:"work"`
}

// Profile measures which layers of a network take the time. It predicts one
// sample several times, usually 20, on one goroutine, after one run to warm up. It stops with
// the error of ctx when ctx ends.
func Profile(ctx context.Context, n *nn.Network, runs int) (*Costs, error) {
	if n == nil || runs < 1 {
		return nil, errors.New("diagnose: Profile needs a network and at least one run")
	}
	x, err := tensor.New(append([]int{1}, n.Input()...)...)
	if err != nil {
		return nil, err
	}
	layers := n.Layers()
	c := &Costs{Layers: make([]LayerProfile, len(layers))}
	times := make([][]time.Duration, len(layers))
	t := grad.NewTape(grad.NoGrad())
	for run := range runs + 1 {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		t.Reset()
		var work int64
		start := time.Now()
		n.Trace(t, t.Const(x), func(i int, y *grad.Var) {
			if run > 0 {
				times[i] = append(times[i], time.Since(start))
			}
			c.Layers[i] = LayerProfile{LayerInfo: layers[i], Work: t.Work() - work, Memory: 4 * len(y.Data())}
			work = t.Work()
			start = time.Now()
		})
		if err := t.Err(); err != nil {
			return nil, err
		}
	}
	for i := range c.Layers {
		slices.Sort(times[i])
		c.Layers[i].Time = times[i][len(times[i])/2]
		c.Time += c.Layers[i].Time
		c.Work += c.Layers[i].Work
	}
	return c, nil
}

// WriteSummary writes a table with the costs of every layer.
func (c *Costs) WriteSummary(w io.Writer) error {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0) // Flush returns the errors
	_, _ = fmt.Fprint(tw, "layer\toutput\ttime\tshare\tmultiply-adds\tmemory\tparameters\n")
	for _, l := range c.Layers {
		_, _ = fmt.Fprintf(tw, "%s %s\t%v\t%v\t%.0f %%\t%s\t%sB\t%d\n", l.Name, l.Type, l.Output, l.Time.Round(100*time.Nanosecond),
			100*float64(l.Time)/float64(max(c.Time, 1)), short(l.Work), short(int64(l.Memory)), l.Params)
	}
	_, _ = fmt.Fprintf(tw, "total\t\t%v\t\t%s\n", c.Time.Round(100*time.Nanosecond), short(c.Work))
	return tw.Flush()
}

// short formats large numbers, for example 1.8 G.
func short(n int64) string {
	v := float64(n)
	for _, unit := range []string{"", "k", "M", "G"} {
		if v < 1000 || unit == "G" {
			if unit == "" {
				return fmt.Sprintf("%.0f ", v)
			}
			return fmt.Sprintf("%.3g %s", v, unit)
		}
		v /= 1000
	}
	return ""
}
