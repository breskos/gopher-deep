package explain

import (
	"bufio"
	"errors"
	"fmt"
	"html"
	"image"
	"image/color"
	"io"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/tensor"
)

// Overlay draws an explanation over a pale copy of an image [channels, height,
// width] with values from 0 to 1. heat has the shape [height, width] or that of
// the image. Red regions speak for the output, blue ones against it. Encode the
// result with image/png.
func Overlay(x, heat *tensor.Tensor) (image.Image, error) {
	if x == nil || heat == nil || x.Dims() != 3 || heat.Dims() < 2 || heat.Dim(-1) != x.Dim(2) || heat.Dim(-2) != x.Dim(1) {
		return nil, fmt.Errorf("explain: the explanation %v does not fit the image %v", heat, x)
	}
	c, h, w := x.Dim(0), x.Dim(1), x.Dim(2)
	sum := make([]float64, h*w)
	for i, v := range heat.Data() {
		sum[i%(h*w)] += float64(v)
	}
	var top float64
	for _, v := range sum {
		top = max(top, math.Abs(v))
	}
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for i, v := range sum {
		var gray float64
		for k := range c {
			gray += float64(x.Data()[k*h*w+i]) / float64(c)
		}
		gray = 0.35 + 0.65*min(max(gray, 0), 1)
		strength := 0.0
		if top > 0 {
			strength = math.Abs(v) / top
		}
		mix := func(target float64) uint8 { return uint8(255 * (gray*(1-strength) + target*strength)) }
		pixel := color.RGBA{mix(0.85), mix(0.1), mix(0.1), 255}
		if v < 0 {
			pixel = color.RGBA{mix(0.1), mix(0.3), mix(0.9), 255}
		}
		img.SetRGBA(i%w, i/w, pixel)
	}
	return img, nil
}

// colors has enough entries for the most frequent case of ten classes.
var colors = []string{"#1f77b4", "#d95f02", "#2a9d5c", "#8e5bb5", "#b8860b", "#e377c2", "#4d4d4d", "#17a2b8", "#d62728", "#9acd32", "#7b4b2a", "#0b2e6b"}

// WriteMap draws points [n, 2], for example of PCA or TSNE, as an SVG image.
// classes holds the class of every point, or is nil; labels names them.
func WriteMap(w io.Writer, points *tensor.Tensor, classes []int, labels []string) error {
	if points == nil || points.Dims() != 2 || points.Dim(1) != 2 || classes != nil && len(classes) != points.Dim(0) {
		return errors.New("explain: a map needs points [n, 2] and one class per point")
	}
	p := points.Data()
	low, high := [2]float32{p[0], p[1]}, [2]float32{p[0], p[1]}
	for i, v := range p {
		low[i%2], high[i%2] = min(low[i%2], v), max(high[i%2], v)
	}
	const size, border = 640.0, 20.0
	scale := (size - 2*border) / max(float64(high[0]-low[0]), float64(high[1]-low[1]), 1e-9)
	legend := 0.0
	if len(labels) > 0 {
		legend = 160
	}
	b := bufio.NewWriter(w) // keeps the first error for Flush
	_, _ = fmt.Fprintf(b, `<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 %g %g" font-family="sans-serif" font-size="13"><rect width="100%%" height="100%%" fill="#fff"/>`, size+legend, size)
	for i := range points.Dim(0) {
		c := 0
		if classes != nil {
			c = classes[i]
		}
		name := fmt.Sprint(i)
		if c >= 0 && c < len(labels) {
			name += " " + labels[c]
		}
		_, _ = fmt.Fprintf(b, `<circle cx="%.1f" cy="%.1f" r="4" fill="%s" fill-opacity="0.7"><title>%s</title></circle>`,
			border+float64(p[2*i]-low[0])*scale, size-border-float64(p[2*i+1]-low[1])*scale, colors[max(c, 0)%len(colors)], html.EscapeString(name))
	}
	for c, l := range slices.Clone(labels) {
		y := border + 20*float64(c)
		_, _ = fmt.Fprintf(b, `<circle cx="%g" cy="%g" r="5" fill="%s"/><text x="%g" y="%g" fill="#222">%s</text>`, size+10, y, colors[c%len(colors)], size+22, y+4, html.EscapeString(l))
	}
	_, _ = b.WriteString("</svg>\n")
	return b.Flush()
}
