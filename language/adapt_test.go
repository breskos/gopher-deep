package language

import (
	"context"
	"errors"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/gguf"
	"github.com/breskos/gopher-deep/nn"
)

// Even a model with random weights learns a few answers through its corrections.
func TestAdapt(t *testing.T) {
	ctx, m := context.Background(), tinyModel(t)
	examples := [][]Message{
		{{Role: "user", Text: "red"}, {Role: "assistant", Text: "stop"}},
		{{Role: "user", Text: "green"}, {Role: "assistant", Text: "go"}},
		{{Role: "user", Text: "red"}, {Role: "assistant", Text: "stop"}, {Role: "user", Text: "green"}, {Role: "assistant", Text: "go"}},
	}
	set, err := m.Conversations(examples, 48)
	if err != nil {
		t.Fatal(err)
	}
	var texts []string
	for _, recompute := range []bool{false, true} {
		a, err := m.Adapt(AdaptConfig{Rank: 8, Steps: 48, Recompute: recompute, Rand: rand.New(rand.NewPCG(1, 1))})
		if err != nil {
			t.Fatal(err)
		}
		before, err := m.Chat(ctx, examples[0][:1], Options{Greedy: true, Tokens: 9})
		if err != nil {
			t.Fatal(err)
		}
		if same, err := a.Model().Chat(ctx, examples[0][:1], Options{Greedy: true, Tokens: 9}); err != nil || same.Text != before.Text {
			t.Errorf("new corrections change the answer from %q to %q, %v", before.Text, same.Text, err)
		}
		h, err := a.Fit(ctx, set, nil, nn.FitConfig{Epochs: 60, LearningRate: 0.02, Rand: rand.New(rand.NewPCG(2, 1))})
		if err != nil {
			t.Fatal(err)
		}
		t.Logf("loss %.3f, then %.3f", h.Epochs[0].TrainLoss, h.Epochs[59].TrainLoss)
		adapted := a.Model()
		for _, e := range examples[:2] {
			answer, err := adapted.Chat(ctx, e[:1], Options{Greedy: true, Tokens: 9})
			if err != nil || answer.Text != e[1].Text || !answer.Complete {
				t.Errorf("%q: %+v, want %q, %v", e[0].Text, answer, e[1].Text, err)
			}
			p, err := adapted.Choose(ctx, e[:1], []string{"stop", "go"})
			if err != nil || (p[0] > 0.9) != (e[1].Text == "stop") || (p[1] > 0.9) != (e[1].Text == "go") {
				t.Errorf("%q: %v %v", e[0].Text, p, err)
			}
		}
		path := filepath.Join(t.TempDir(), "corrections.safetensors")
		if err := a.Save(path); err != nil {
			t.Fatal(err)
		}
		loaded, err := m.WithCorrections(path)
		if err != nil {
			t.Fatal(err)
		}
		x, err1 := adapted.Generate(ctx, "the", Options{Greedy: true, Tokens: 20})
		y, err2 := loaded.Generate(ctx, "the", Options{Greedy: true, Tokens: 20})
		if err1 != nil || err2 != nil || x.Text != y.Text {
			t.Errorf("%q, loaded %q; %v %v", x.Text, y.Text, err1, err2)
		}
		texts = append(texts, x.Text)
		if _, err := adapted.Adapt(AdaptConfig{}); err == nil {
			t.Error("two corrections: no error")
		}
		if after, err := m.Chat(ctx, examples[0][:1], Options{Greedy: true, Tokens: 9}); err != nil || after.Text != before.Text {
			t.Errorf("the original has changed: %q, %v", after.Text, err)
		}
	}
	if texts[0] != texts[1] {
		t.Errorf("with Recompute: %q, want %q", texts[1], texts[0])
	}
}

func TestSomeLayers(t *testing.T) {
	m := tinyModel(t)
	a, err := m.Adapt(AdaptConfig{Layers: []string{"value", "query"}, Rank: 2})
	if err != nil {
		t.Fatal(err)
	}
	if n := len(a.Net.Params()); n != 2*2*2 || a.Net.Input()[0] != 200 {
		t.Errorf("%d parameters, input %v", n, a.Net.Input())
	}
	path := filepath.Join(t.TempDir(), "x")
	if err := a.Save(path); err != nil {
		t.Fatal(err)
	}
	b, err := m.WithCorrections(path)
	if err != nil || b.adapter.rank != 2 || !slices.Equal(b.adapter.kinds, []int{query, value}) {
		t.Errorf("%v", err)
	}
	if _, err := b.WithCorrections(path); err == nil {
		t.Error("corrections of corrections: no error")
	}
	other := newTiny("qwen3")
	if _, err := open(t, other.writeGGUF(t, gguf.F32, other.settings()), Config{}).WithCorrections(path); err == nil {
		t.Error("corrections of another model: no error")
	}
	if _, err := m.WithCorrections("missing"); err == nil {
		t.Error("missing file: no error")
	}
	if _, err := m.WithCorrections(filepath.Join(newTiny("llama").writeFolder(t, false, nil), "model.safetensors")); !errors.Is(err, ErrModel) {
		t.Error(err)
	}
	for name, cfg := range map[string]AdaptConfig{"rank": {Rank: -1}, "steps": {Steps: 201}, "layer": {Layers: []string{"x"}}, "twice": {Layers: []string{"up", "up"}}} {
		if _, err := m.Adapt(cfg); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestConversations(t *testing.T) {
	m := tinyModel(t)
	messages := conversation("a", "xy", "b", "z")
	set, err := m.Conversations([][]Message{messages}, 80)
	if err != nil {
		t.Fatal(err)
	}
	b, err := set.Batch([]int{0})
	if err != nil {
		t.Fatal(err)
	}
	// Only the answers count, with their ends.
	var learned []int
	for i, class := range b.Classes {
		if class >= 0 {
			learned = append(learned, class)
			if next := int(b.X.Data()[i+1]); next != class {
				t.Errorf("step %d has class %d, but %d follows", i, class, next)
			}
		}
	}
	if got := m.Vocabulary().Decode(learned); got != "xy\nz\n" {
		t.Errorf("%q", got)
	}
	if last := b.X.Data()[79]; int(last) != m.Vocabulary().Padding() || set.Len() != 1 {
		t.Errorf("padding %v", last)
	}
	if _, err := set.Batch([]int{1}); !errors.Is(err, data.ErrData) {
		t.Error(err)
	}
	if _, err := set.Batch(nil); err == nil {
		t.Error("empty batch: no error")
	}
	for name, c := range map[string]struct {
		examples [][]Message
		steps    int
	}{
		"steps": {[][]Message{messages}, 0}, "nothing": {nil, 5}, "role": {[][]Message{{{Role: "x", Text: ""}}}, 5}, "short": {[][]Message{messages}, 9},
	} {
		if _, err := m.Conversations(c.examples, c.steps); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	text, err := m.Text(strings.Repeat("the end. ", 20), 16)
	if err != nil || text.Len() < 5 {
		t.Error(err)
	}
	if _, err := m.Text("a", 0); err == nil {
		t.Error("no steps: no error")
	}
}
