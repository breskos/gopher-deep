package persist

import (
	"fmt"
	"io"
	"math"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
)

// scaleSuffix marks the tensor with the scales of an int8 tensor.
const scaleSuffix = ".int8_scale"

// SaveCompact writes a network like SaveNetwork, but stores the weights as
// int8 values, which makes the file almost four times smaller. LoadNetwork and
// the other functions of this package read it like any other file and convert
// the weights to float32, so predictions are as fast as before and need as much
// memory.
//
// The weights lose precision. Every row, for example the weights of one output
// or one filter, is rounded to 255 steps of its own size. This rarely changes
// predictions much, but compare the accuracy with nn.Evaluate. Keep the
// original for further training.
func SaveCompact(path string, n *nn.Network) error {
	return save(path, func(w io.Writer) error { return WriteCompact(w, n) })
}

// WriteCompact writes the content of SaveCompact to w.
func WriteCompact(w io.Writer, n *nn.Network) error {
	arch, err := n.Architecture()
	if err != nil {
		return fmt.Errorf("persist: %w (or save it with SaveWeights)", err)
	}
	var floats, ints []safetensors.Entry // floats first, to keep them aligned
	for _, p := range n.Params() {
		e := safetensors.Entry{Name: p.Name, Shape: p.Value.Shape(), Data: p.Value.Data()}
		rows := p.Value.Dim(0)
		// Biases and the like are small and need the precision; so do constants.
		if p.Buffer || p.Value.Dims() < 2 || len(e.Data) < 8*rows {
			floats = append(floats, e)
			continue
		}
		scales := make([]float32, rows)
		e.Int8, e.Data = quantize(e.Data, scales), nil
		ints = append(ints, e)
		floats = append(floats, safetensors.Entry{Name: p.Name + scaleSuffix, Shape: []int{rows}, Data: scales})
	}
	return safetensors.Write(w, header(map[string]string{"architecture": string(arch)}), append(floats, ints...))
}

// quantize divides x into as many rows as there are scales and rounds every
// value to a multiple of the scale of its row.
func quantize(x, scales []float32) []int8 {
	out := make([]int8, len(x))
	n := len(x) / len(scales)
	for r := range scales {
		row := x[r*n : (r+1)*n]
		var top float32
		for _, v := range row {
			top = max(top, v, -v)
		}
		scale := top / 127
		if !(scale > 0) || math.IsInf(float64(scale), 0) {
			continue // a row of zeros; invalid values are rejected on loading
		}
		scales[r] = scale
		for i, v := range row {
			out[r*n+i] = int8(math.Round(float64(v) / float64(scale)))
		}
	}
	return out
}

// scaled reads the scales of an int8 tensor and applies them to x.
func scaled(f *safetensors.File, t safetensors.Tensor, x []float32) error {
	s, ok := f.Tensor(t.Name + scaleSuffix)
	if !ok || s.DType != "F32" || len(t.Shape) == 0 || len(s.Shape) != 1 || s.Shape[0] != t.Shape[0] || s.Shape[0] == 0 {
		return fmt.Errorf("int8 tensor %q has no matching scales", t.Name)
	}
	scales, _, err := f.Float32(s.Name)
	if err != nil {
		return err
	}
	n := len(x) / len(scales)
	for r, scale := range scales {
		for i := r * n; i < (r+1)*n; i++ {
			x[i] *= scale
		}
	}
	return nil
}
