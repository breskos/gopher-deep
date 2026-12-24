package nn

import (
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/grad"
)

func TestSlice(t *testing.T) {
	n := mustNew(t, []int{4}, Dense(6), Tanh(), Residual(Dense(6)), Dense(3))
	x := random(t, seeded(1), 4)
	want, err := n.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	a, err := n.Slice(0, 2)
	if err != nil {
		t.Fatal(err)
	}
	b, err := n.Slice(2, 4)
	if err != nil {
		t.Fatal(err)
	}
	mid, err := a.Predict(x)
	if err != nil {
		t.Fatal(err)
	}
	if got, err := b.Predict(row(t, mid...)); err != nil || !slices.Equal(got, want) {
		t.Errorf("both halves give %v (%v), want %v", got, err, want)
	}
	b.Params()[0].Value.Data()[0]++
	if again, _ := n.Predict(x); !slices.Equal(again, want) {
		t.Error("the part shares its weights")
	}
	for _, r := range [][2]int{{-1, 2}, {0, 5}, {2, 2}} {
		if _, err := n.Slice(r[0], r[1]); err == nil {
			t.Errorf("no error for %v", r)
		}
	}
}

func TestTowerOfInputs(t *testing.T) {
	n := mustNew(t, []int{5}, Inputs(Input{Shape: []int{3}, Layers: []Layer{Dense(2)}}, Input{Shape: []int{2}}), Dense(1))
	tower, err := n.Tower(0)
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(tower.Input(), []int{3}) || !slices.Equal(tower.Output(), []int{2}) {
		t.Errorf("%v to %v", tower.Input(), tower.Output())
	}
}

func TestVariational(t *testing.T) {
	n := mustNew(t, []int{4}, Variational())
	y, err := n.Predict(row(t, 1, 2, 0, 50))
	if err != nil || !slices.Equal(y, []float32{1, 2, 1, 2, 0, 10}) {
		t.Errorf("got %v, %v", y, err)
	}
	tape := grad.NewTape(grad.Training(seeded(1)))
	x := random(t, seeded(2), 3, 4)
	out := n.Forward(tape, tape.Const(x))
	if tape.Err() != nil || out.Data()[0] == out.Data()[2] {
		t.Errorf("no noise in training: %v %v", out.Data(), tape.Err())
	}
	broken := tape.Fail(ErrBuilt)
	for _, l := range []Layer{Variational(), Modulate(), Conditional(Input{}, Input{})} {
		if l.Forward(tape, broken) == nil {
			t.Error("a failed tape returns nil")
		}
	}
}

func TestConditional(t *testing.T) {
	layers := func(in ...Layer) Layer {
		return Conditional(Input{Shape: []int{2, 4, 4}, Layers: in}, Input{Shape: []int{3}, Layers: []Layer{Dense(5), SiLU()}})
	}
	n := mustNew(t, []int{35}, layers(Conv(4, 3), Residual(GroupNorm(2), Modulate(), Conv(4, 3)), GlobalAvgPool()))
	// Without training, Modulate has no effect. With other weights, it has.
	x := random(t, seeded(1), 35)
	before, _ := n.Predict(x)
	for i := 32; i < 35; i++ {
		x.Data()[i]++
	}
	if same, _ := n.Predict(x); !slices.Equal(before, same) {
		t.Error("the condition matters from the start")
	}
	for _, p := range n.Params() {
		if strings.Contains(p.Name, "body.1.body.1.weight") {
			for i := range p.Value.Data() {
				p.Value.Data()[i] = float32(i%3) - 1
			}
		}
	}
	before, _ = n.Predict(x)
	x.Data()[33] += 2
	if other, _ := n.Predict(x); slices.Equal(before, other) {
		t.Error("the condition has no effect")
	}
	for want, c := range map[string]struct {
		input int
		l     Layer
	}{
		"inside Conditional": {4, Modulate()},
		"one row of 32":      {34, layers()},
		"invalid shape":      {4, Conditional(Input{}, Input{Shape: []int{1}})},
		"condition has the":  {4, Conditional(Input{Shape: []int{3}}, Input{})},
		"add Flatten":        {4, Conditional(Input{Shape: []int{2}}, Input{Shape: []int{1, 2}, Layers: []Layer{Tanh()}})},
		"condition: ":        {4, Conditional(Input{Shape: []int{2}}, Input{Shape: []int{2}, Layers: []Layer{Dense(0)}})},
		"row of means":       {5, Variational()},
	} {
		if _, err := New(Config{Input: []int{c.input}, Layers: []Layer{c.l}}); err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v, want %q", err, want)
		}
	}
	twice, m := layers(Flatten()), Modulate()
	if _, err := New(Config{Input: []int{35}, Layers: []Layer{twice, Dense(35), twice}}); err == nil {
		t.Error("the same layer twice")
	}
	if _, err := New(Config{Input: []int{35}, Layers: []Layer{layers(Flatten(), m, m)}}); err == nil {
		t.Error("the same Modulate twice")
	}
	tape := grad.NewTape()
	if m.Forward(tape, tape.Const(x)); tape.Err() == nil {
		t.Error("Modulate without a condition")
	}
	if _, err := layersFrom([]spec{{Type: "conditional"}}, 0); err == nil {
		t.Error("a saved Conditional without inputs")
	}
}
