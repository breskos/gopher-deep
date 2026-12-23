package evaluation

import (
	"fmt"
	"io"
	"math"
	"text/tabwriter"
)

// number formats a metric; undefined values become a dash.
func number(v float64) string {
	if math.IsNaN(v) {
		return "-"
	}
	return fmt.Sprintf("%.3f", v)
}

// table collects a table; Flush of the tabwriter reports the errors.
func table(w io.Writer, f func(row func(cells ...any))) error {
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0)
	f(func(cells ...any) {
		for i, c := range cells {
			end := "\t"
			if i == len(cells)-1 {
				end = "\n"
			}
			_, _ = fmt.Fprint(tw, c, end)
		}
	})
	return tw.Flush()
}

// WriteSummary writes a table with the metrics of every label and of all
// together.
func (e *Classification) WriteSummary(w io.Writer) error {
	return table(w, func(row func(cells ...any)) {
		row("label", "samples", "precision", "recall", "f1", "auc")
		for c, l := range e.Labels {
			right, _, missed := e.counts(c)
			row(l, right+missed, number(e.Precision(l)), number(e.Recall(l)), number(e.F1(l)), number(e.AUC(l)))
		}
		row("mean", e.rows, "", number(e.BalancedAccuracy()), number(e.MacroF1()), number(e.MacroAUC()))
		row("accuracy", number(e.Accuracy()))
		row("log loss", number(e.LogLoss()))
	})
}

// WriteConfusionMatrix writes how often every label (rows) was predicted as
// which one (columns).
func (e *Classification) WriteConfusionMatrix(w io.Writer) error {
	return table(w, func(row func(cells ...any)) {
		head := []any{"actual \\ predicted"}
		for _, l := range e.Labels {
			head = append(head, l)
		}
		row(head...)
		for c, l := range e.Labels {
			cells := []any{l}
			for _, k := range e.Confusion[c] {
				cells = append(cells, k)
			}
			row(cells...)
		}
	})
}

// WriteSummary writes a table with all metrics.
func (e *Regression) WriteSummary(w io.Writer) error {
	return table(w, func(row func(cells ...any)) {
		row("samples", e.Actual.Dim(0))
		row("mean absolute error", number(e.MAE()))
		row("root mean squared error", number(e.RMSE()))
		row("bias", number(e.Bias()))
		row("r2", number(e.R2()))
	})
}

// WriteSummary writes a table with the metrics of every label and of all
// together.
func (e *MultiLabel) WriteSummary(w io.Writer) error {
	return table(w, func(row func(cells ...any)) {
		row("label", "samples", "precision", "recall", "f1", "auc")
		for c, l := range e.Labels {
			right, _, missed := e.counts(c)
			row(l, right+missed, number(e.Precision(l)), number(e.Recall(l)), number(e.F1(l)), number(e.AUC(l)))
		}
		row("micro f1", number(e.MicroF1()))
		row("macro f1", number(e.MacroF1()))
		row("exact match", number(e.ExactMatch()))
	})
}
