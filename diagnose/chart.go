package diagnose

import (
	"fmt"
	"html/template"
	"math"
	"slices"
	"strings"
)

type line struct {
	Name   string
	Values []float64
}

// chart is a line chart over the epochs.
type chart struct {
	Title  string
	Lines  []line
	Marker int  // epoch with a vertical line, or -1
	Log    bool // logarithmic values
}

var colors = []string{"#1f77b4", "#d95f02", "#2a9d5c", "#8e5bb5", "#b8860b", "#c2417f", "#4d4d4d", "#17a2b8"}

func sorted(names map[string]bool) []string {
	out := make([]string, 0, len(names))
	for n := range names {
		out = append(out, n)
	}
	slices.Sort(out)
	return out
}

// SVG draws the chart.
func (c chart) SVG() template.HTML {
	const width, height, left, right, top, bottom = 640.0, 280.0, 60.0, 14.0, 12.0, 32.0
	scale := func(v float64) float64 { return v }
	if c.Log {
		scale = func(v float64) float64 {
			if v <= 0 {
				return math.NaN()
			}
			return math.Log10(v)
		}
	}
	lo, hi, n := math.Inf(1), math.Inf(-1), 1
	for _, l := range c.Lines {
		n = max(n, len(l.Values))
		for _, v := range l.Values {
			if v = scale(v); finite(v) {
				lo, hi = min(lo, v), max(hi, v)
			}
		}
	}
	if lo > hi {
		return ""
	}
	if lo == hi {
		lo, hi = lo-0.5, hi+0.5
	}
	x := func(i int) float64 { return left + (width-left-right)*float64(i)/float64(max(n-1, 1)) }
	y := func(v float64) float64 { return top + (height-top-bottom)*(hi-v)/(hi-lo) }
	var b strings.Builder
	fmt.Fprintf(&b, `<svg viewBox="0 0 %g %g" role="img" aria-label="%s">`, width, height, template.HTMLEscapeString(c.Title))
	for i := range 5 {
		v := lo + (hi-lo)*float64(i)/4
		text := v
		if c.Log {
			text = math.Pow(10, v)
		}
		fmt.Fprintf(&b, `<line class="grid" x1="%g" x2="%g" y1="%.1f" y2="%.1f"/><text x="%g" y="%.1f" text-anchor="end">%.3g</text>`,
			left, width-right, y(v), y(v), left-8, y(v)+4, text)
	}
	step := max((n+9)/10, 1)
	for i := 0; i < n; i += step {
		fmt.Fprintf(&b, `<text x="%.1f" y="%g" text-anchor="middle">%d</text>`, x(i), height-10, i+1)
	}
	if c.Marker >= 0 && c.Marker < n {
		fmt.Fprintf(&b, `<line class="best" x1="%.1f" x2="%.1f" y1="%g" y2="%g"/>`, x(c.Marker), x(c.Marker), top, height-bottom)
	}
	for k, l := range c.Lines {
		fmt.Fprintf(&b, `<path fill="none" stroke="%s" stroke-width="2" d="`, colors[k%len(colors)])
		pen := "M"
		for i, v := range l.Values {
			if v = scale(v); !finite(v) {
				pen = "M"
				continue
			}
			fmt.Fprintf(&b, "%s%.1f %.1f", pen, x(i), y(v))
			pen = "L"
		}
		b.WriteString(`"/>`)
		if len(l.Values) == 1 && finite(scale(l.Values[0])) {
			fmt.Fprintf(&b, `<circle cx="%.1f" cy="%.1f" r="3" fill="%s"/>`, x(0), y(scale(l.Values[0])), colors[k%len(colors)])
		}
	}
	b.WriteString("</svg>")
	return template.HTML(b.String()) // built from numbers and escaped text only
}

// Legend returns the names of the lines with their colors.
func (c chart) Legend() []struct {
	Name  string
	Color template.CSS
} {
	out := make([]struct {
		Name  string
		Color template.CSS
	}, len(c.Lines))
	for i, l := range c.Lines {
		out[i].Name, out[i].Color = l.Name, template.CSS("background:"+colors[i%len(colors)])
	}
	return out
}
