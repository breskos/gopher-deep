package language

import (
	"context"
	"math"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/nn"
)

// The model learns to prefer the chosen answers, and only as far as beta allows.
func TestPrefer(t *testing.T) {
	ctx, m := context.Background(), tinyModel(t)
	examples := []Preference{
		{Messages: []Message{{Role: "user", Text: "red"}}, Chosen: "stop", Rejected: "go"},
		{Messages: []Message{{Role: "user", Text: "green"}}, Chosen: "go", Rejected: "stop"},
	}
	set, err := m.Preferences(ctx, examples, 32)
	if err != nil {
		t.Fatal(err)
	}
	if set.Len() != 2 {
		t.Fatalf("%d pairs", set.Len())
	}
	b, err := set.Batch([]int{1, 0})
	if err != nil || b.X.Dim(0) != 4 || b.Y.Len() != 4 || len(b.Classes) != 4*32 {
		t.Fatalf("batch: %v", err)
	}
	a, err := m.Adapt(AdaptConfig{Rank: 4, Steps: 32, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	h, err := a.Prefer(ctx, set, set, 0, nn.FitConfig{Epochs: 40, LearningRate: 0.01, Rand: rand.New(rand.NewPCG(2, 1))})
	if err != nil {
		t.Fatal(err)
	}
	// At the start, the corrections change nothing: σ(0) gives log 2.
	if first := h.Epochs[0].TrainLoss; math.Abs(first-math.Ln2) > 0.1 {
		t.Errorf("first loss %.3f, want about %.3f", first, math.Ln2)
	}
	if last := h.Epochs[len(h.Epochs)-1].ValLoss; !(last < 0.2) {
		t.Errorf("last loss %.3f", last)
	}
	adapted := a.Model()
	for _, e := range examples {
		p, err := adapted.Choose(ctx, e.Messages, []string{e.Chosen, e.Rejected})
		if err != nil || !(p[0] > 0.6) {
			t.Errorf("%q: %v %v", e.Messages[0].Text, p, err)
		}
	}
}

func TestPreferErrors(t *testing.T) {
	ctx, m := context.Background(), tinyModel(t)
	one := []Preference{{Messages: []Message{{Role: "user", Text: "red"}}, Chosen: "stop", Rejected: "go"}}
	for name, f := range map[string]func() error{
		"no steps": func() error { _, err := m.Preferences(ctx, one, 0); return err },
		"same":     func() error { _, err := m.Preferences(ctx, []Preference{{Chosen: "a", Rejected: "a"}}, 8); return err },
		"too long": func() error { _, err := m.Preferences(ctx, one, 1); return err },
		"no context": func() error {
			c, cancel := context.WithCancel(ctx)
			cancel()
			_, err := m.Preferences(c, one, 32)
			return err
		},
	} {
		if err := f(); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	set, err := m.Preferences(ctx, one, 32)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := set.Batch([]int{1}); err == nil {
		t.Error("index out of range")
	}
	a, err := m.Adapt(AdaptConfig{Rank: 2, Steps: 32})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Prefer(ctx, set, nil, -1, nn.FitConfig{Epochs: 1}); err == nil {
		t.Error("negative beta")
	}
	conversations, err := m.Conversations([][]Message{{{Role: "user", Text: "red"}, {Role: "assistant", Text: "stop"}}}, 32)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := a.Prefer(ctx, conversations, nil, 0, nn.FitConfig{Epochs: 1}); err == nil {
		t.Error("a data set of conversations")
	}
}
