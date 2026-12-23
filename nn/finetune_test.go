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
)

// weights copies all parameters by name.
func weights(n *Network) map[string][]float32 {
	out := map[string][]float32{}
	for _, p := range n.Params() {
		out[p.Name] = slices.Clone(p.Value.Data())
	}
	return out
}

func fitFor(t *testing.T, n *Network, set data.Dataset, cfg FitConfig) {
	t.Helper()
	cfg.Epochs, cfg.LearningRate, cfg.WeightDecay, cfg.Rand = 2, 0.01, 0.1, seeded(3)
	if _, err := Fit(context.Background(), n, set, nil, cfg); err != nil {
		t.Fatal(err)
	}
}

// changed returns the names of the parameters that differ from before.
func changed(n *Network, before map[string][]float32) []string {
	var out []string
	for _, p := range n.Params() {
		if !slices.Equal(p.Value.Data(), before[p.Name]) {
			out = append(out, p.Name)
		}
	}
	return out
}

func TestFreeze(t *testing.T) {
	n := imageNet(t)
	set, err := data.Classification(random(t, seeded(2), 12, 2, 9, 8), slices.Repeat([]int{0, 1, 2}, 4))
	if err != nil {
		t.Fatal(err)
	}
	fitFor(t, n, set, FitConfig{}) // leaves gradients behind
	if err := n.Freeze(); err != nil {
		t.Fatal(err)
	}
	if err := n.Unfreeze("11", "7.bias"); err != nil {
		t.Fatal(err)
	}
	before := weights(n)
	fitFor(t, n, set, FitConfig{})
	if got := changed(n, before); !slices.Equal(got, []string{"7.bias", "11.weight", "11.bias"}) {
		t.Errorf("changed parameters: %v", got)
	}
	// "1" must not match layers 10 and 11.
	if err := n.Unfreeze(); err != nil {
		t.Fatal(err)
	}
	if err := n.Freeze("1"); err != nil {
		t.Fatal(err)
	}
	for _, p := range n.Params() {
		if p.Frozen != strings.HasPrefix(p.Name, "1.") {
			t.Errorf("%s: frozen %v", p.Name, p.Frozen)
		}
	}
	if err := n.Freeze("0", "99"); err == nil || n.Params()[0].Frozen {
		t.Errorf("unknown layer: %v", err)
	}
}

func TestRateFor(t *testing.T) {
	n := xorNet(t)
	before := weights(n)
	first := n.Params()[0].Name
	fitFor(t, n, xor(t), FitConfig{RateFor: func(name string) float64 {
		if name == first {
			return 0
		}
		return 1
	}})
	if got := changed(n, before); len(got) != len(before)-1 || slices.Contains(got, first) {
		t.Errorf("changed parameters: %v", got)
	}
}

func TestLoRA(t *testing.T) {
	n := sequenceNet(t)
	x := tokens(t, 24)
	row, _ := x.Row(0)
	set, err := data.Classification(x, slices.Repeat([]int{0, 1, 2}, 8))
	if err != nil {
		t.Fatal(err)
	}
	start, _ := n.Predict(row)
	if err := n.AddLoRA(2, seeded(5), "2", "3.query"); err != nil {
		t.Fatal(err)
	}
	if err := n.Unfreeze("10"); err != nil {
		t.Fatal(err)
	}
	if y, err := n.Predict(row); err != nil || !slices.Equal(y, start) {
		t.Errorf("new adapters change the prediction: %v, want %v (%v)", y, start, err)
	}
	before := weights(n)
	fitFor(t, n, set, FitConfig{})
	got := changed(n, before)
	if len(got) != 2*5+2 {
		t.Errorf("changed parameters: %v", got)
	}
	for _, name := range got {
		if !strings.Contains(name, ".lora_") && !strings.HasPrefix(name, "10.") {
			t.Errorf("%s was trained", name)
		}
	}
	if _, err := n.Architecture(); !errors.Is(err, ErrLoRA) {
		t.Errorf("architecture with adapters: %v", err)
	}
	if err := n.AddLoRA(2, nil); !errors.Is(err, ErrLoRA) {
		t.Errorf("second adapter: %v", err)
	}
	trained, _ := n.Predict(row)
	n.MergeLoRA()
	merged, err := n.Predict(row)
	if err != nil {
		t.Fatal(err)
	}
	for i := range trained {
		if math.Abs(float64(trained[i]-merged[i])) > 1e-4 {
			t.Errorf("merged network: %v, want %v", merged, trained)
			break
		}
	}
	if slices.Equal(trained, start) || len(n.Params()) != len(before)-10 || slices.ContainsFunc(n.params, func(p *grad.Param) bool { return p.Frozen }) {
		t.Errorf("%d parameters after the merge", len(n.Params()))
	}
	checkRestore(t, n, row)

	if err := n.AddLoRA(0, nil); err == nil {
		t.Error("rank 0 was accepted")
	}
	if err := n.AddLoRA(1, nil, "0"); err == nil {
		t.Error("an embedding got an adapter")
	}
	plain, err := New(Config{Input: []int{3}, Layers: []Layer{ReLU()}})
	if err != nil {
		t.Fatal(err)
	}
	if err := plain.AddLoRA(1, nil); err == nil {
		t.Error("a network without dense layers got adapters")
	}
}

// counting counts how often samples are read.
type counting struct {
	data.Dataset
	read int
}

func (c *counting) Batch(indices []int) (data.Batch, error) {
	c.read += len(indices)
	return c.Dataset.Batch(indices)
}

func TestCacheFrozen(t *testing.T) {
	x := random(t, seeded(2), 30, 2, 9, 8)
	classes, err := data.Classification(x, slices.Repeat([]int{0, 1, 2}, 10))
	if err != nil {
		t.Fatal(err)
	}
	values, err := data.Regression(x, random(t, seeded(4), 30, 3))
	if err != nil {
		t.Fatal(err)
	}
	for name, set := range map[string]data.Dataset{"classes": classes, "values": values} {
		var want map[string][]float32
		var history *History
		for _, cache := range []bool{false, true} {
			n := imageNet(t)
			if err := n.Freeze("0", "1", "4", "5"); err != nil { // up to the average pooling
				t.Fatal(err)
			}
			if got := n.frozenLayers(); got != 7 {
				t.Fatalf("%d frozen layers", got)
			}
			c := &counting{Dataset: set}
			h, err := Fit(context.Background(), n, c, set, FitConfig{Epochs: 4, BatchSize: 7, Rand: seeded(3), CacheFrozen: cache})
			if err != nil {
				t.Fatal(err)
			}
			if !cache {
				want, history = weights(n), h
				continue
			}
			if got := changed(n, want); got != nil {
				t.Errorf("%s: other parameters with cache: %v", name, got)
			}
			for i, e := range h.Epochs {
				if w := history.Epochs[i]; e.TrainLoss != w.TrainLoss || e.ValLoss != w.ValLoss || e.ValAccuracy != w.ValAccuracy {
					t.Errorf("%s, epoch %d: %+v, want %+v", name, i, e, w)
				}
			}
			if c.read != 30 {
				t.Errorf("%s: %d samples were read, want every one once", name, c.read)
			}
		}
	}
}

// The first layers of a text encoder mark the padding. The cache must end before
// them if a later layer that is trained still needs to know it.
func TestCacheFrozenWithPadding(t *testing.T) {
	x := tokens(t, 12)
	for i := range x.Data() {
		if i%6 > i/6%5 {
			x.Data()[i] = 0
		}
	}
	set, err := data.Classification(x, slices.Repeat([]int{0, 1, 2}, 4))
	if err != nil {
		t.Fatal(err)
	}
	encoder := func(last ...Layer) *Network {
		layers := []Layer{Sequential(Embedding(8, 6, MarkPadding(0))), Residual(LayerNorm(), Attention(2, IgnorePadding()))}
		n, err := New(Config{Input: x.Shape()[1:], Layers: append(layers, last...), Rand: seeded(5)})
		if err != nil {
			t.Fatal(err)
		}
		if err := n.Freeze("0", "1"); err != nil {
			t.Fatal(err)
		}
		return n
	}
	var want map[string][]float32
	for _, cache := range []bool{false, true} {
		n := encoder(MeanTokens(), Dense(3))
		if got := n.frozenLayers(); got != 3 {
			t.Fatalf("%d frozen layers, want 3", got)
		}
		fitFor(t, n, set, FitConfig{Epochs: 3, BatchSize: 5, Rand: seeded(3), CacheFrozen: cache})
		if want == nil {
			want = weights(n)
		} else if got := changed(n, want); got != nil {
			t.Errorf("other parameters with cache: %v", got)
		}
	}
	for name, n := range map[string]*Network{
		"MeanTokens": encoder(Dense(6), MeanTokens(), Dense(3)),
		"Attention":  encoder(Dense(6), Residual(Attention(2, IgnorePadding())), LastStep()),
	} {
		if got := n.frozenLayers(); got != 0 {
			t.Errorf("%s: %d layers would lose the padding", name, got)
		}
	}
	if got := encoder(Dense(6), LastStep()).frozenLayers(); got != 2 {
		t.Errorf("%d frozen layers, want 2", got)
	}
}

func TestCacheFrozenErrors(t *testing.T) {
	set, err := data.Classification(random(t, seeded(2), 4, 3), []int{0, 1, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	fit := func(ctx context.Context, set data.Dataset, freeze bool, layers ...Layer) error {
		n, err := New(Config{Input: []int{3}, Layers: layers})
		if err != nil {
			t.Fatal(err)
		}
		if freeze {
			if err := n.Freeze("0"); err != nil {
				t.Fatal(err)
			}
		}
		_, err = Fit(ctx, n, set, nil, FitConfig{Epochs: 1, CacheFrozen: true})
		return err
	}
	ctx := context.Background()
	if err := fit(ctx, set, true, Dense(3), Dense(2)); err != nil {
		t.Error(err)
	}
	if err := fit(ctx, set, false, Dense(3), Dense(2)); err == nil {
		t.Error("no frozen layer: no error")
	}
	if err := fit(ctx, set, true, Sequential(Dense(3), Dropout(0.5)), Dense(2)); err == nil {
		t.Error("frozen layer with dropout: no error")
	}
	if err := fit(ctx, set, true, Dense(2)); err == nil {
		t.Error("only one layer: no error")
	}
	cancelled, cancel := context.WithCancel(ctx)
	cancel()
	if err := fit(cancelled, set, true, Dense(3), Dense(2)); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled: %v", err)
	}
	if err := fit(ctx, brokenData{set}, true, Dense(3), Dense(2)); err == nil {
		t.Error("broken data: no error")
	}
}

type brokenData struct{ data.Dataset }

func (brokenData) Batch([]int) (data.Batch, error) { return data.Batch{}, errors.New("disk error") }
