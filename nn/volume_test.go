package nn

import (
	"slices"
	"strings"
	"testing"
)

func TestVolumes(t *testing.T) {
	in := []int{2, 4, 6, 8}
	for name, c := range map[string]struct {
		layers []Layer
		want   []int
		params int
	}{
		"conv":       {[]Layer{Conv(3, 3)}, []int{3, 4, 6, 8}, 3*2*27 + 3},
		"stride":     {[]Layer{Conv(3, 3, Stride(2))}, []int{3, 2, 3, 4}, 3*2*27 + 3},
		"flat":       {[]Layer{Conv(3, 3, Stride(2), Flat())}, []int{3, 4, 3, 4}, 3*2*9 + 3},
		"transpose":  {[]Layer{ConvTranspose(3, 2, Stride(2))}, []int{3, 8, 12, 16}, 2*3*8 + 3},
		"wider":      {[]Layer{ConvTranspose(3, 2, Stride(2), Flat())}, []int{3, 4, 12, 16}, 2*3*4 + 3},
		"max":        {[]Layer{MaxPool(2)}, []int{2, 2, 3, 4}, 0},
		"flat max":   {[]Layer{MaxPool(2, Flat())}, []int{2, 4, 3, 4}, 0},
		"mean":       {[]Layer{AvgPool(2)}, []int{2, 2, 3, 4}, 0},
		"flat mean":  {[]Layer{AvgPool(2, Flat())}, []int{2, 4, 3, 4}, 0},
		"all":        {[]Layer{GlobalAvgPool()}, []int{2}, 0},
		"upsample":   {[]Layer{Upsample(2)}, []int{2, 8, 12, 16}, 0},
		"last":       {[]Layer{ChannelsLast()}, []int{4, 6, 8, 2}, 0},
		"steps":      {[]Layer{PixelSteps()}, []int{4 * 6 * 8, 2}, 0},
		"side":       {[]Layer{Skip(Conv(3, 1))}, []int{5, 4, 6, 8}, 9},
		"residual":   {[]Layer{Residual(Conv(4, 3, Stride(2)))}, []int{4, 2, 3, 4}, 4*2*27 + 4 + 8 + 8},
		"wide block": {[]Layer{Residual(Conv(4, 3, Stride(2), Flat()))}, []int{4, 4, 3, 4}, 4*2*9 + 4 + 8 + 8},
		"norms":      {[]Layer{Normalize([]float32{0, 1}, []float32{1, 2}), BatchNorm(), GroupNorm(2)}, in, 8},
	} {
		n := mustNew(t, in, c.layers...)
		if !slices.Equal(n.Output(), c.want) || n.NumParams() != c.params {
			t.Errorf("%s: %v with %d parameters, want %v with %d", name, n.Output(), n.NumParams(), c.want, c.params)
			continue
		}
		x := random(t, seeded(1), in...)
		want, err := n.Predict(x)
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		arch, err := n.Architecture()
		if err != nil {
			t.Fatal(err)
		}
		i := 0
		m, err := Restore(arch, func(string, []int) ([]float32, error) { i++; return n.Params()[i-1].Value.Data(), nil })
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if got, err := m.Predict(x); err != nil || !slices.Equal(got, want) {
			t.Errorf("%s: another result after saving (%v)", name, err)
		}
	}
	image := []int{2, 6, 6}
	for want, c := range map[string]struct {
		in []int
		l  Layer
	}{
		"option for volumes":   {image, Conv(3, 3, Flat())},
		"is an option for vol": {[]int{6, 2}, Conv1D(3, 3, Flat())},
		"option for":           {image, MaxPool(2, Flat())},
		"work with volumes":    {in, Conv(2, 3, Groups(2))},
		"larger than":          {in, Conv(2, 7, Padding(0))},
		"window size 5":        {in, MaxPool(5)},
		"leaves nothing":       {in, ConvTranspose(2, 2, Padding(4))},
		"or volumes":           {[]int{4}, Upsample(2)},
	} {
		if _, err := New(Config{Input: c.in, Layers: []Layer{c.l}}); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v, want %q", err, want)
		}
	}
}
