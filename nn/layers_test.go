package nn

import (
	"context"
	"errors"
	"math"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

func mustNew(t *testing.T, input []int, layers ...Layer) *Network {
	t.Helper()
	n, err := New(Config{Input: input, Layers: layers, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	return n
}

// Every new layer must have the announced shape, survive saving and learn.
func TestNewLayers(t *testing.T) {
	image, sequence := []int{4, 6, 6}, []int{6, 4}
	for name, c := range map[string]struct {
		input, output []int
		layers        func() []Layer
	}{
		"groupnorm":     {image, image, func() []Layer { return []Layer{GroupNorm(2)} }},
		"grouped":       {image, []int{8, 3, 3}, func() []Layer { return []Layer{Conv(8, 3, Groups(4), Stride(2))} }},
		"upsample":      {image, []int{4, 12, 12}, func() []Layer { return []Layer{Conv(4, 1), Upsample(2)} }},
		"convtranspose": {image, []int{3, 12, 12}, func() []Layer { return []Layer{ConvTranspose(3, 4, Stride(2))} }},
		"nobias":        {image, []int{3, 6, 6}, func() []Layer { return []Layer{ConvTranspose(3, 3, NoBias())} }},
		"parallel":      {image, []int{5, 6, 6}, func() []Layer { return []Layer{Parallel(Conv(2, 1), Conv(3, 3))} }},
		"skip":          {image, []int{6, 6, 6}, func() []Layer { return []Layer{Skip(Conv(2, 3), SiLU())} }},
		"skip steps":    {sequence, []int{6, 7}, func() []Layer { return []Layer{Skip(Dense(3), LeakyReLU(0.1))} }},
		"reshape":       {[]int{4}, []int{2, 3, 1}, func() []Layer { return []Layer{Dense(6), Reshape(2, 3, 1)} }},
		"both gru":      {sequence, []int{6, 6}, func() []Layer { return []Layer{GRU(3, Bidirectional())} }},
		"both lstm":     {sequence, []int{6, 6}, func() []Layer { return []Layer{LSTM(3, Bidirectional())} }},
		"rotary":        {sequence, sequence, func() []Layer { return []Layer{Attention(2, Rotary(), Causal())} }},
		"modern":        {sequence, sequence, func() []Layer { return []Layer{RMSNorm(), Attention(2, KeyHeads(1), Causal()), SwiGLU(5)} }},
		"part":          {sequence, sequence, func() []Layer { return []Layer{Part(1, 4, Dense(4))} }},
		"steps":         {sequence, []int{2, 5}, func() []Layer { return []Layer{Dense(5), Steps(4, 0)} }},
		"cross":         {sequence, sequence, func() []Layer { return []Layer{Residual(CrossAttention(2, 4))} }},
		"variational":   {[]int{4}, []int{6}, func() []Layer { return []Layer{Dense(4), Variational()} }},
		"conditional": {[]int{30}, []int{2, 3, 3}, func() []Layer {
			return []Layer{Conditional(Input{Shape: []int{3, 3, 3}, Layers: []Layer{Conv(2, 3), GroupNorm(1), Modulate()}}, Input{Shape: []int{3}, Layers: []Layer{Dense(4), SiLU()}})}
		}},
		"inputs": {[]int{30}, []int{5}, func() []Layer {
			return []Layer{Inputs(Input{Shape: []int{3, 3, 3}, Layers: []Layer{Conv(2, 3), GlobalAvgPool()}}, Input{Shape: []int{3}})}
		}},
	} {
		t.Run(name, func(t *testing.T) {
			n := mustNew(t, c.input, c.layers()...)
			if !slices.Equal(n.Output(), c.output) {
				t.Fatalf("output %v, want %v", n.Output(), c.output)
			}
			arch, err := n.Architecture()
			if err != nil {
				t.Fatal(err)
			}
			params := map[string]*grad.Param{}
			for _, p := range n.Params() {
				params[p.Name] = p
			}
			m, err := Restore(arch, func(name string, _ []int) ([]float32, error) { return params[name].Value.Data(), nil })
			if err != nil {
				t.Fatal(err)
			}
			x := random(t, seeded(2), c.input...)
			a, err := n.Predict(x)
			if err != nil {
				t.Fatal(err)
			}
			if b, err := m.Predict(x); err != nil || !slices.Equal(a, b) {
				t.Errorf("after saving: %v %v", b, err)
			}
			size, _ := tensor.Size(c.output)
			set, err := data.Regression(random(t, seeded(3), append([]int{4}, c.input...)...), random(t, seeded(4), 4, size))
			if err != nil {
				t.Fatal(err)
			}
			h, err := Fit(context.Background(), n, set, nil, FitConfig{Epochs: 30, LearningRate: 0.03, Rand: seeded(1)})
			if err != nil {
				t.Fatal(err)
			}
			if first, last := h.Epochs[0].TrainLoss, h.Epochs[29].TrainLoss; !(last < first) {
				t.Errorf("loss %v, then %v", first, last)
			}
		})
	}
}

func TestLayerErrors(t *testing.T) {
	image, sequence, row := []int{4, 6, 6}, []int{6, 4}, []int{4}
	twice := []Layer{GroupNorm(2), ConvTranspose(4, 3)}
	for name, c := range map[string]struct {
		input  []int
		layers []Layer
		want   string
	}{
		"groups":          {image, []Layer{GroupNorm(3)}, "3 groups"},
		"norm twice":      {image, []Layer{twice[0], twice[0]}, ErrBuilt.Error()},
		"conv groups":     {image, []Layer{Conv(8, 3, Groups(3))}, "3 groups"},
		"channels":        {image, []Layer{Conv(9, 3, Groups(3))}, "4 channels"},
		"transpose":       {row, []Layer{ConvTranspose(1, 2)}, "[channels, height, width]"},
		"transpose twice": {image, []Layer{twice[1], twice[1]}, ErrBuilt.Error()},
		"transpose group": {image, []Layer{ConvTranspose(4, 2, Groups(2))}, "no Groups"},
		"transpose size":  {image, []Layer{ConvTranspose(4, 1<<17)}, "invalid size"},
		"nothing left":    {[]int{1, 1, 1}, []Layer{ConvTranspose(1, 2, Padding(1))}, "leaves nothing"},
		"conv1d groups":   {sequence, []Layer{Conv1D(4, 3, Groups(2))}, "no Groups"},
		"upsample":        {image, []Layer{Upsample(0)}, "invalid factor"},
		"upsample row":    {row, []Layer{Upsample(2)}, "[channels, height, width]"},
		"slope":           {row, []Layer{LeakyReLU(2)}, "slope"},
		"reshape":         {row, []Layer{Reshape(3)}, "as many values"},
		"parallel":        {row, []Layer{Parallel()}, "no layers"},
		"branch":          {row, []Layer{Parallel(nil)}, "nil"},
		"branch error":    {row, []Layer{Parallel(Dense(0))}, "branch 0 (dense)"},
		"side by side":    {image, []Layer{Skip(MaxPool(2))}, "side by side"},
		"skip":            {image, []Layer{Skip()}, "no layers"},
		"rotary":          {sequence, []Layer{Attention(4, Rotary())}, "even number"},
		"shared keys":     {sequence, []Layer{Attention(4, KeyHeads(3))}, "cannot share"},
		"no keys":         {sequence, []Layer{Attention(4, KeyHeads(0))}, "cannot share"},
		"swiglu":          {sequence, []Layer{SwiGLU(0)}, "positive"},
		"source":          {sequence, []Layer{CrossAttention(2, 6)}, "source"},
		"cross causal":    {sequence, []Layer{CrossAttention(2, 3, Causal())}, "not possible"},
		"part":            {sequence, []Layer{Part(3, 7, Dense(4))}, "do not exist"},
		"part shape":      {sequence, []Layer{Part(3, 4, Dense(5))}, "keep the shape"},
		"part row":        {row, []Layer{Part(0, 1, Dense(4))}, "[steps, values]"},
		"part body":       {sequence, []Layer{Part(0, 1)}, "no layers"},
		"steps":           {sequence, []Layer{Steps(4, 4)}, "do not exist"},
		"steps row":       {row, []Layer{Steps(0, 1)}, "[steps, values]"},
		"no padding":      {sequence, []Layer{Attention(2, IgnorePadding())}, "MarkPadding"},
		"no tokens":       {sequence, []Layer{MeanTokens()}, "MarkPadding"},
		"other steps":     {row, []Layer{Embedding(3, 4, MarkPadding(0)), Conv1D(4, 3, Stride(2)), MeanTokens()}, "changed the number"},
		"inputs":          {row, []Layer{Inputs()}, "no inputs"},
		"input size":      {row, []Layer{Inputs(Input{Shape: []int{3}})}, "one row of 3"},
		"input shape":     {row, []Layer{Inputs(Input{})}, "invalid shape"},
		"input result":    {row, []Layer{Inputs(Input{Shape: []int{2, 2}, Layers: []Layer{Dense(2)}})}, "add Flatten"},
		"input layers":    {row, []Layer{Inputs(Input{Shape: []int{4}, Layers: []Layer{Dense(0)}})}, "input 0"},
	} {
		if _, err := New(Config{Input: c.input, Layers: c.layers}); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: got %v, want %q", name, err, c.want)
		}
	}
}

func row(t *testing.T, values ...float32) *tensor.Tensor {
	t.Helper()
	x, err := tensor.FromSlice(values, len(values))
	if err != nil {
		t.Fatal(err)
	}
	return x
}

func near(a, b []float32, tolerance float64) bool {
	return slices.EqualFunc(a, b, func(x, y float32) bool { return math.Abs(float64(x-y)) <= tolerance })
}

// The result for a text must not depend on the entry of the padding token.
func TestPaddingIsIgnored(t *testing.T) {
	n := mustNew(t, []int{5}, Embedding(6, 4, MarkPadding(0)), Residual(Attention(2, IgnorePadding(), Rotary())), Part(1, 0, Residual(Attention(2, IgnorePadding()))), MeanTokens(), Dense(2))
	x := row(t, 0, 0, 3, 4, 5)
	a, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 4 {
		n.Params()[0].Value.Data()[i] += 10
	}
	if b, _ := n.Predict(x); !near(a, b, 1e-6) {
		t.Errorf("%v, then %v", a, b)
	}
	if b, err := n.Predict(row(t, 0, 0, 0, 0, 0)); err != nil || slices.ContainsFunc(b, func(v float32) bool { return v != v }) {
		t.Errorf("only padding: %v %v", b, err)
	}
}

// The second direction must see later steps, the first must not.
func TestBidirectional(t *testing.T) {
	n := mustNew(t, []int{4, 2}, GRU(3, Bidirectional()))
	x := random(t, seeded(3), 4, 2)
	a, _ := n.Predict(x)
	x.Data()[7]++ // the last step
	b, _ := n.Predict(x)
	if !slices.Equal(a[:3], b[:3]) || slices.Equal(a[3:6], b[3:6]) {
		t.Errorf("first step %v, then %v", a[:6], b[:6])
	}
}

func TestCrossAttentionSeesOnlyTheSource(t *testing.T) {
	n := mustNew(t, []int{5, 4}, CrossAttention(2, 3))
	x := random(t, seeded(3), 5, 4)
	a, _ := n.Predict(x)
	if slices.ContainsFunc(a[:12], func(v float32) bool { return v != 0 }) {
		t.Errorf("source %v", a[:12])
	}
	x.Data()[19]++ // the last step changes only itself
	b, _ := n.Predict(x)
	if !slices.Equal(a[:16], b[:16]) || slices.Equal(a[16:], b[16:]) {
		t.Errorf("%v, then %v", a, b)
	}
}

func TestStepper(t *testing.T) {
	for name, c := range map[string]struct {
		input  []int
		layers []Layer
	}{
		"transformer": {[]int{6}, []Layer{
			Embedding(9, 8), Positions(), Residual(LayerNorm(), Attention(2, Causal()), Dropout(0.1)),
			Residual(LayerNorm(), Attention(4, Causal(), Rotary())), Skip(Dense(3), GELU()), Dense(9),
		}},
		"modern": {[]int{6}, []Layer{
			Embedding(9, 8), Residual(RMSNorm(), Attention(4, Causal(), Rotary(), KeyHeads(2))), Residual(RMSNorm(), SwiGLU(12)), Dense(9),
		}},
		"recurrent": {[]int{6, 3}, []Layer{Normalize([]float32{1, 2, 3}, []float32{1, 2, 4}), GRU(5), Residual(LSTM(4)), Parallel(Dense(2), Sequential(Dense(3), LeakyReLU(0.1)))}},
		"past":      {[]int{6, 3}, []Layer{Conv1D(4, 3, PastOnly()), ReLU(), Residual(Conv1D(4, 2, PastOnly(), Dilation(3), NoBias()), Tanh()), Conv1D(3, 1, PastOnly())}},
		"mean":      {[]int{6, 3}, []Layer{Conv1D(4, 3, PastOnly(), Dilation(2)), MeanSteps(), Dense(2)}},
		"max":       {[]int{6, 3}, []Layer{GRU(3), MaxSteps(), ReLU(), Dense(2)}},
		"last":      {[]int{6, 3}, []Layer{LSTM(5), LastStep(), Dense(2), Tanh()}},
	} {
		t.Run(name, func(t *testing.T) {
			n := mustNew(t, c.input, c.layers...)
			s, err := n.NewStepper()
			if err != nil {
				t.Fatal(err)
			}
			x := random(t, seeded(5), c.input...)
			if len(c.input) == 1 {
				copy(x.Data(), []float32{3, 1, 8, 0, 2, 2})
			}
			want, err := n.Predict(x)
			if err != nil {
				t.Fatal(err)
			}
			for range 2 {
				var all []float32
				size := x.Len() / 6
				for i := range 6 {
					y, err := s.Step(x.Data()[i*size : (i+1)*size]...)
					if err != nil {
						t.Fatal(err)
					}
					all = append(all, y...)
				}
				if s.Len() != 6 || !near(all[len(all)-len(want):], want, 1e-5) {
					t.Errorf("%d steps:\n%v\n%v", s.Len(), all, want)
				}
				s.Reset()
			}
		})
	}
}

func TestStepperErrors(t *testing.T) {
	for name, n := range map[string]*Network{
		"image":         mustNew(t, []int{1, 4, 4}, Flatten()),
		"attention":     mustNew(t, []int{4, 4}, Attention(2)),
		"bidirectional": mustNew(t, []int{4, 4}, Residual(GRU(2, Bidirectional()))),
		"mean":          mustNew(t, []int{4, 4}, MeanSteps()),
		"future":        mustNew(t, []int{4, 4}, Conv1D(2, 3)),
		"stride":        mustNew(t, []int{4, 4}, Conv1D(2, 3, PastOnly(), Stride(2))),
		"after mean":    mustNew(t, []int{4, 4}, Dense(4), MeanSteps(), Reshape(2, 2), GRU(2)),
		"after last":    mustNew(t, []int{4, 4}, LastStep(), Reshape(2, 2), GRU(2)),
	} {
		if _, err := n.NewStepper(); !errors.Is(err, ErrNoStepper) {
			t.Errorf("%s: %v", name, err)
		}
	}
	s, err := mustNew(t, []int{2}, Embedding(4, 2), Positions()).NewStepper()
	if err != nil {
		t.Fatal(err)
	}
	if _, err := s.Step(1, 2); !errors.Is(err, ErrShape) {
		t.Errorf("two values: %v", err)
	}
	if _, err := s.Step(9); err == nil {
		t.Error("an unknown token was accepted")
	}
	for i := range 3 {
		if _, err := s.Step(1); (i == 2) != errors.Is(err, ErrFull) {
			t.Errorf("step %d: %v", i, err)
		}
	}
}

// One network predicts a class and a value from two inputs.
func TestInputsAndHeads(t *testing.T) {
	const n = 200
	rng := seeded(7)
	image, numbers, y := random(t, rng, n, 1, 4, 4), random(t, rng, n, 2), random(t, rng, n, 2)
	for i := range n {
		var sum float32
		for _, v := range image.Data()[i*16 : (i+1)*16] {
			sum += v
		}
		y.Data()[2*i] = 0
		if sum > 0 {
			y.Data()[2*i] = 1
		}
		y.Data()[2*i+1] = numbers.Data()[2*i] - numbers.Data()[2*i+1]
	}
	a, err := data.Regression(image, y)
	if err != nil {
		t.Fatal(err)
	}
	b, err := data.Regression(numbers, y)
	if err != nil {
		t.Fatal(err)
	}
	set, err := data.Join(a, b)
	if err != nil {
		t.Fatal(err)
	}
	net := mustNew(t, []int{18},
		Inputs(Input{Shape: []int{1, 4, 4}, Layers: []Layer{Conv(4, 3), ReLU(), Flatten(), Dense(8)}}, Input{Shape: []int{2}}),
		Dense(16), ReLU(), Dense(3))
	loss := Heads(Head{Outputs: 2, Classes: true}, Head{Outputs: 1, Weight: 0.5})
	h, err := Fit(context.Background(), net, set, nil, FitConfig{Loss: loss, Epochs: 60, LearningRate: 0.01, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	if last := h.Epochs[59].TrainLoss; last > 0.15 {
		t.Errorf("loss %v", last)
	}

	x, _ := tensor.New(2, 3)
	for name, c := range map[string]struct {
		heads []Head
		y     *tensor.Tensor
	}{
		"no heads":  {nil, x},
		"outputs":   {[]Head{{Outputs: 2}}, x},
		"empty":     {[]Head{{Outputs: 3}, {}}, x},
		"weight":    {[]Head{{Outputs: 3, Weight: -1}}, x},
		"targets":   {[]Head{{Outputs: 3, Classes: true}}, x},
		"no target": {[]Head{{Outputs: 3}}, nil},
	} {
		tape := grad.NewTape()
		Heads(c.heads...)(tape, tape.Const(x), data.Batch{Y: c.y})
		if tape.Err() == nil {
			t.Errorf("%s: no error", name)
		}
	}
}
