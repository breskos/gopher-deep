package diagnose

import (
	"context"
	_ "embed" // for the template
	"fmt"
	"html/template"
	"io"
	"math"
	"os"
	"strings"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/nn"
)

// Monitor inspects a network after every epoch of a training.
type Monitor struct {
	// Loss is used for the gradients. Nil uses the default of nn.Fit.
	Loss nn.Loss

	n           *nn.Network
	probe       data.Dataset
	inspections []*Inspection
	err         error
}

// NewMonitor returns a monitor for a network. It looks at the same 64 samples
// of the data set every time, preferably validation data.
func NewMonitor(n *nn.Network, probe data.Dataset) *Monitor { return &Monitor{n: n, probe: probe} }

// OnEpoch is made for nn.FitConfig.OnEpoch. It always returns true; to do more
// after an epoch, call it from a function of your own.
func (m *Monitor) OnEpoch(nn.EpochStats) bool {
	r, err := Inspect(context.Background(), m.n, m.probe, m.Loss)
	if err != nil {
		m.err = err // a problem of the monitor must not stop the training
		return true
	}
	m.inspections = append(m.inspections, r)
	return true
}

// Err returns the last error of OnEpoch.
func (m *Monitor) Err() error { return m.err }

// Inspections returns the statistics after every epoch.
func (m *Monitor) Inspections() []*Inspection { return m.inspections }

// Report puts everything together. h is the result of nn.Fit.
func (m *Monitor) Report(h *nn.History) *Report {
	r := &Report{History: h, Inspections: m.inspections}
	var last *Inspection
	if len(m.inspections) > 0 {
		last = m.inspections[len(m.inspections)-1]
	}
	r.Findings = Explain(h, last)
	return r
}

// Report describes a training run. Every field is optional.
type Report struct {
	Title       string
	History     *nn.History
	Inspections []*Inspection
	Findings    []Finding
	// Classification or Regression adds the results on test data.
	Classification *evaluation.Classification
	Regression     *evaluation.Regression
}

//go:embed report.html
var page string

var reportTemplate = template.Must(template.New("report").Funcs(template.FuncMap{
	"percent": func(x float64) string {
		if math.IsNaN(x) {
			return "–"
		}
		return fmt.Sprintf("%.1f %%", 100*x)
	},
	"short": func(x float64) string {
		if math.IsNaN(x) {
			return "–"
		}
		return fmt.Sprintf("%.3g", x)
	},
	"inc": func(i int) int { return i + 1 },
}).Parse(page))

// Save writes the report to an HTML file.
func (r *Report) Save(path string) error {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	if err := r.WriteHTML(f); err != nil {
		_ = f.Close()
		return err
	}
	return f.Close()
}

type cell struct {
	Count int
	Shade template.CSS
}

type labelRow struct {
	Label                      string
	Samples                    int
	Precision, Recall, F1, AUC float64
	Cells                      []cell
}

type view struct {
	*Report
	Charts   []chart
	Last     *Inspection
	Labels   []labelRow
	Worst    []evaluation.Prediction
	Mistakes []evaluation.Mistake
}

// WriteHTML writes the report as one HTML page without scripts and without
// anything from the network.
func (r *Report) WriteHTML(w io.Writer) error {
	v := view{Report: r}
	if r.Title == "" {
		c := *r
		c.Title = "Training report"
		v.Report = &c
	}
	if h := r.History; h != nil && len(h.Epochs) > 0 {
		v.Charts = historyCharts(h)
	}
	if n := len(r.Inspections); n > 0 {
		v.Last = r.Inspections[n-1]
		if n > 1 {
			v.Charts = append(v.Charts, gradientChart(r.Inspections))
		}
	}
	if e := r.Classification; e != nil {
		v.Worst, v.Mistakes = e.Worst(20), e.Mistakes(10)
		for a, l := range e.Labels {
			row := labelRow{Label: l, Precision: e.Precision(l), Recall: e.Recall(l), F1: e.F1(l), AUC: e.AUC(l)}
			for _, k := range e.Confusion[a] {
				row.Samples += k
			}
			for p, k := range e.Confusion[a] {
				color := "220,60,40"
				if a == p {
					color = "40,120,200"
				}
				share := 0.0
				if row.Samples > 0 {
					share = float64(k) / float64(row.Samples)
				}
				row.Cells = append(row.Cells, cell{k, template.CSS(fmt.Sprintf("background:rgba(%s,%.2f)", color, 0.7*share))})
			}
			v.Labels = append(v.Labels, row)
		}
	}
	return reportTemplate.Execute(w, v)
}

func historyCharts(h *nn.History) []chart {
	pick := func(f func(nn.EpochStats) float64) []float64 {
		out := make([]float64, len(h.Epochs))
		for i, e := range h.Epochs {
			out[i] = f(e)
		}
		return out
	}
	loss := chart{Title: "Loss", Marker: h.BestEpoch, Lines: []line{{Name: "training", Values: pick(func(e nn.EpochStats) float64 { return e.TrainLoss })}}}
	hasVal := h.Epochs[0].HasVal
	if hasVal {
		loss.Lines = append(loss.Lines, line{Name: "validation", Values: pick(func(e nn.EpochStats) float64 { return e.ValLoss })})
	}
	out := []chart{loss}
	scores := chart{Title: "Metrics on validation data", Marker: h.BestEpoch}
	if accuracy := pick(func(e nn.EpochStats) float64 { return e.ValAccuracy }); hasVal && accuracy[len(accuracy)-1] > 0 {
		scores.Lines = append(scores.Lines, line{Name: "accuracy", Values: accuracy})
	}
	names := map[string]bool{}
	for _, e := range h.Epochs {
		for name := range e.Metrics {
			names[name] = true
		}
	}
	for _, name := range sorted(names) {
		scores.Lines = append(scores.Lines, line{Name: name, Values: pick(func(e nn.EpochStats) float64 {
			if v, ok := e.Metrics[name]; ok {
				return v
			}
			return math.NaN()
		})})
	}
	if len(scores.Lines) > 0 {
		out = append(out, scores)
	}
	rate := pick(func(e nn.EpochStats) float64 { return e.LearningRate })
	for _, r := range rate {
		if r != rate[0] {
			return append(out, chart{Title: "Learning rate", Marker: -1, Lines: []line{{Name: "learning rate", Values: rate}}})
		}
	}
	return out
}

func gradientChart(all []*Inspection) chart {
	c := chart{Title: "Size of the gradients per layer", Marker: -1, Log: true}
	for i, l := range all[0].Layers {
		if l.Params == 0 {
			continue
		}
		values := make([]float64, len(all))
		for k, r := range all {
			values[k] = r.Layers[i].Gradient
		}
		c.Lines = append(c.Lines, line{Name: strings.TrimSpace(l.Name + " " + l.Type), Values: values})
	}
	return c
}
