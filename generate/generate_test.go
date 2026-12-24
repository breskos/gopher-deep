package generate

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

func seeded(n uint64) *rand.Rand { return rand.New(rand.NewPCG(n, 1)) }

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

// bars returns images [1, 8, 8] with one bright row (class 0) or one bright
// column (class 1).
func bars(n int, seed uint64) data.Dataset {
	rng, x, classes := seeded(seed), must(tensor.New(n, 1, 8, 8)), make([]int, n)
	for i := range n {
		classes[i] = rng.IntN(2)
		at := 1 + rng.IntN(6)
		for k := range 8 {
			p := at*8 + k
			if classes[i] == 1 {
				p = k*8 + at
			}
			x.Data()[i*64+p] = 1
		}
	}
	return must(data.Classification(x, classes))
}

// barsRight returns the share of images that are a bar of the wanted class.
func barsRight(x *tensor.Tensor, classes []int) float64 {
	right := 0
	for i, class := range classes {
		var rows, cols [8]float64
		img := x.Data()[i*64 : (i+1)*64]
		for p, v := range img {
			rows[p/8] += float64(v) / 8
			cols[p%8] += float64(v) / 8
		}
		row, col := slices.Max(rows[:]), slices.Max(cols[:])
		if class == 1 {
			row, col = col, row
		}
		if row > 0.75 && col < 0.45 {
			right++
		}
	}
	return float64(right) / float64(len(classes))
}

// ring returns points around a circle, which no mean and spread describes.
func ring(n int, seed uint64) data.Dataset {
	rng, x := seeded(seed), must(tensor.New(n, 2))
	for i := range n {
		sin, cos := math.Sincos(2 * math.Pi * rng.Float64())
		x.Data()[2*i], x.Data()[2*i+1] = float32(5+3*cos), float32(5+3*sin)
	}
	return must(data.Unlabeled(x))
}

// offRing returns the mean distance of points from the circle.
func offRing(x *tensor.Tensor) float64 {
	var sum float64
	for i := range x.Dim(0) {
		sum += math.Abs(math.Hypot(float64(x.Data()[2*i])-5, float64(x.Data()[2*i+1])-5) - 3)
	}
	return sum / float64(x.Dim(0))
}

// covers returns how many of 8 directions around the center have points.
func covers(x *tensor.Tensor) int {
	seen := map[int]bool{}
	for i := range x.Dim(0) {
		seen[int(4+4*math.Atan2(float64(x.Data()[2*i+1])-5, float64(x.Data()[2*i])-5)/math.Pi)%8] = true
	}
	return len(seen)
}

func alternating(n int) []int {
	out := make([]int, n)
	for i := range out {
		out[i] = i % 2
	}
	return out
}

func TestDiffusionImages(t *testing.T) {
	ctx, train := context.Background(), bars(1000, 1)
	d, history, err := TrainDiffusion(ctx, train, bars(100, 2), Config{Classes: 2, Width: 16, Rand: seeded(3), Fit: nn.FitConfig{Epochs: 12}})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(d.Shape(), []int{1, 8, 8}) || !history.Epochs[0].HasVal {
		t.Error("wrong shape or no validation")
	}
	want := alternating(60)
	x := must(d.Sample(ctx, SampleConfig{Classes: want, Rand: seeded(4)}))
	right := barsRight(x, want)
	t.Logf("%.2f right", right)
	if right < 0.85 {
		t.Errorf("only %.2f show what was asked for", right)
	}
	path := filepath.Join(t.TempDir(), "d.model")
	if err := d.Save(path); err != nil {
		t.Fatal(err)
	}
	again := must(LoadDiffusion(path))
	y := must(again.Sample(ctx, SampleConfig{Classes: want, Rand: seeded(4)}))
	if !slices.Equal(x.Data(), y.Data()) {
		t.Error("a saved generator draws something else")
	}
	// Given the left half of a row, it finds the rest.
	known, keep := must(tensor.New(1, 8, 8)), must(tensor.New(1, 8, 8))
	for p := range 64 {
		if p%8 < 4 {
			keep.Data()[p] = 1
			if p/8 == 3 {
				known.Data()[p] = 1
			}
		}
	}
	x = must(d.Sample(ctx, SampleConfig{Count: 10, Known: known, Keep: keep, Steps: 20, Rand: seeded(5)}))
	var on, off float64
	for i := range 10 {
		for p, v := range x.Data()[i*64 : (i+1)*64] {
			switch {
			case p%8 < 4 && math.Abs(float64(v-known.Data()[p])) > 1e-4:
				t.Fatalf("a known value changed from %v to %v", known.Data()[p], v)
			case p%8 >= 4 && p/8 == 3:
				on += float64(v) / 40
			case p%8 >= 4:
				off += float64(v) / 280
			}
		}
	}
	t.Logf("continued row %.2f, elsewhere %.2f", on, off)
	if on < 0.6 || off > 0.2 {
		t.Errorf("the row does not go on: %.2f, elsewhere %.2f", on, off)
	}
	stop, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := d.Sample(stop, SampleConfig{}); !errors.Is(err, context.Canceled) {
		t.Errorf("Sample did not stop: %v", err)
	}
	for name, cfg := range map[string]SampleConfig{
		"count": {Count: -1}, "steps": {Steps: -1}, "guidance": {Guidance: math.NaN()}, "number": {Count: 3, Classes: []int{1}},
		"class": {Classes: []int{2}}, "keep": {Known: known}, "shape": {Known: must(tensor.New(3)), Keep: keep},
	} {
		if _, err := d.Sample(ctx, cfg); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestRing(t *testing.T) {
	ctx, train := context.Background(), ring(2000, 1)
	// The simple method draws from the mean and the spread of every value.
	simple := must(tensor.New(500, 2))
	normal(simple.Data(), seeded(2))
	scale{5, 3 / math.Sqrt2}.out(simple.Data())
	limit := offRing(simple)
	check := func(name string, x *tensor.Tensor, factor float64) {
		off, directions := offRing(x), covers(x)
		t.Logf("%s: %.3f from the ring, %d of 8 directions; simple method %.3f", name, off, directions, limit)
		if off > limit*factor || directions < 7 {
			t.Errorf("%s: %.3f from the ring in %d directions", name, off, directions)
		}
	}
	d, _, err := TrainDiffusion(ctx, train, nil, Config{Width: 64, Rand: seeded(3), Fit: nn.FitConfig{Epochs: 40}})
	if err != nil {
		t.Fatal(err)
	}
	check("diffusion", must(d.Sample(ctx, SampleConfig{Count: 500, Rand: seeded(4)})), 0.25)

	v, _, err := TrainVAE(ctx, train, ring(100, 5), Config{Width: 64, Code: 2, Rand: seeded(3), Fit: nn.FitConfig{Epochs: 40}})
	if err != nil {
		t.Fatal(err)
	}
	check("vae", must(v.Sample(context.Background(), SampleConfig{Count: 500, Rand: seeded(4)})), 0.65)

	g, err := TrainGAN(ctx, train, Config{Width: 64, Code: 4, Rand: seeded(3), Fit: nn.FitConfig{Epochs: 40}})
	if err != nil {
		t.Fatal(err)
	}
	check("gan", must(g.Sample(context.Background(), SampleConfig{Count: 500, Rand: seeded(4)})), 0.5)
}

func TestVAEImages(t *testing.T) {
	ctx, train := context.Background(), bars(1000, 1)
	v, _, err := TrainVAE(ctx, train, nil, Config{Width: 8, Code: 4, Rand: seeded(3), Fit: nn.FitConfig{Epochs: 15}})
	if err != nil {
		t.Fatal(err)
	}
	b := must(bars(50, 9).Batch([]int{0, 1, 2, 3, 4, 5, 6, 7, 8, 9}))
	codes := must(v.Encode(b.X))
	back := must(v.Decode(codes))
	if !slices.Equal(codes.Shape(), []int{10, 4}) || !back.SameShape(b.X) || !slices.Equal(v.Shape(), []int{1, 8, 8}) {
		t.Fatalf("shapes %v and %v", codes.Shape(), back.Shape())
	}
	right := barsRight(back, b.Classes)
	t.Logf("%.2f drawn again", right)
	if right < 0.8 {
		t.Errorf("only %.2f are drawn again", right)
	}
	path := filepath.Join(t.TempDir(), "v.model")
	if err := v.Save(path); err != nil {
		t.Fatal(err)
	}
	again := must(LoadVAE(path))
	if x, y := must(v.Sample(context.Background(), SampleConfig{Count: 3, Rand: seeded(1)})), must(again.Sample(context.Background(), SampleConfig{Count: 3, Rand: seeded(1)})); !slices.Equal(x.Data(), y.Data()) {
		t.Error("a saved autoencoder draws something else")
	}
	if _, err := v.Encode(must(tensor.New(4))); err == nil {
		t.Error("Encode takes a single row")
	}
	if _, err := v.Encode(must(tensor.New(2, 5))); err == nil {
		t.Error("Encode takes other shapes")
	}
	if _, err := v.Decode(must(tensor.New(2, 5))); err == nil {
		t.Error("Decode takes other codes")
	}
	if _, err := v.Sample(context.Background(), SampleConfig{Count: -1}); err == nil {
		t.Error("Sample draws a negative number")
	}
	if _, err := v.Sample(context.Background(), SampleConfig{Classes: []int{1}}); err == nil {
		t.Error("an autoencoder takes classes")
	}
	ended, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := v.Sample(ended, SampleConfig{}); !errors.Is(err, context.Canceled) {
		t.Errorf("after the end: %v", err)
	}
}

func TestSmallRuns(t *testing.T) {
	ctx := context.Background()
	steps := must(tensor.New(40, 6, 2))
	normal(steps.Data(), seeded(1))
	d, _, err := TrainDiffusion(ctx, must(data.Unlabeled(steps)), nil, Config{Width: 12, Fit: nn.FitConfig{Epochs: 1}})
	if err != nil {
		t.Fatal(err)
	}
	if x := must(d.Sample(ctx, SampleConfig{Count: 2, Steps: 2})); !slices.Equal(x.Shape(), []int{2, 6, 2}) {
		t.Errorf("shape %v", x.Shape())
	}
	count := 0
	fit := nn.FitConfig{BatchSize: 16, OnStep: func(nn.StepStats) bool { count++; return count < 3 }}
	g, err := TrainGAN(ctx, bars(64, 1), Config{Width: 4, Fit: fit})
	if err != nil || count != 3 {
		t.Fatalf("%d steps, %v", count, err)
	}
	path := filepath.Join(t.TempDir(), "g.model")
	if err := g.Save(path); err != nil {
		t.Fatal(err)
	}
	again := must(LoadGAN(path))
	if x, y := must(g.Sample(context.Background(), SampleConfig{Count: 2, Rand: seeded(1)})), must(again.Sample(context.Background(), SampleConfig{Count: 2, Rand: seeded(1)})); !slices.Equal(x.Data(), y.Data()) || !slices.Equal(again.Shape(), []int{1, 8, 8}) {
		t.Error("a saved generator draws something else")
	}
}

type broken struct {
	data.Dataset
	from int
}

func (b broken) Batch(i []int) (data.Batch, error) {
	if i[0] >= b.from {
		return data.Batch{}, errors.New("disk on fire")
	}
	return b.Dataset.Batch(i)
}

// failing works for some calls of Batch.
type failing struct {
	data.Dataset
	calls *int
}

func (f failing) Batch(i []int) (data.Batch, error) {
	if *f.calls--; *f.calls < 0 {
		return data.Batch{}, errors.New("disk on fire")
	}
	return f.Dataset.Batch(i)
}

func TestLateErrors(t *testing.T) {
	ctx, set, one := context.Background(), bars(64, 1), nn.FitConfig{Epochs: 1}
	late := func() data.Dataset { calls := 66; return failing{set, &calls} } // after measuring the scale
	cfg := Config{Width: 4, Fit: one}
	if _, _, err := TrainDiffusion(ctx, late(), nil, cfg); err == nil {
		t.Error("diffusion: no error")
	}
	if _, _, err := TrainVAE(ctx, late(), nil, cfg); err == nil {
		t.Error("vae: no error")
	}
	if _, err := TrainGAN(ctx, late(), cfg); err == nil {
		t.Error("gan: no error")
	}
	// Too many samples at once and weights of another network.
	d, _, err := TrainDiffusion(ctx, set, nil, Config{Width: 3, Fit: one})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Sample(ctx, SampleConfig{Count: math.MaxInt / 2}); err == nil {
		t.Error("diffusion draws too many")
	}
	v, _, err := TrainVAE(ctx, set, nil, Config{Width: 4, Fit: one})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := v.Sample(context.Background(), SampleConfig{Count: math.MaxInt / 2}); err == nil {
		t.Error("the autoencoder draws too many")
	}
	v.shape = []int{8, 8}
	path := filepath.Join(t.TempDir(), "v.model")
	if err := v.Save(path); err != nil {
		t.Fatal(err)
	}
	if _, err := LoadVAE(path); err == nil {
		t.Error("a file with the wrong shape")
	}
}

func TestLargerImages(t *testing.T) {
	x := must(tensor.New(8, 1, 16, 16))
	normal(x.Data(), seeded(1))
	d, _, err := TrainDiffusion(context.Background(), must(data.Unlabeled(x)), nil, Config{Width: 4, Fit: nn.FitConfig{Epochs: 1}})
	if err != nil {
		t.Fatal(err)
	}
	if y := must(d.Sample(context.Background(), SampleConfig{Steps: 1, Guidance: 1})); !slices.Equal(y.Shape(), []int{1, 1, 16, 16}) {
		t.Errorf("shape %v", y.Shape())
	}
}

func TestErrors(t *testing.T) {
	ctx, set, one := context.Background(), bars(64, 1), nn.FitConfig{Epochs: 1}
	stop, cancel := context.WithCancel(ctx)
	cancel()
	odd := must(data.Classification(must(tensor.New(4, 3)), []int{0, 1, 2, 5}))
	odd.(interface{ Len() int }).Len()
	flat := must(data.Unlabeled(must(tensor.New(4, 3))))
	for name, c := range map[string]struct {
		ctx context.Context
		set data.Dataset
		cfg Config
	}{
		"no data": {ctx, nil, Config{}}, "one sample": {ctx, bars(1, 1), Config{}}, "beta": {ctx, set, Config{Beta: -1}},
		"width": {ctx, set, Config{Width: -1}}, "too wide": {ctx, set, Config{Width: math.MaxInt / 8, Fit: one}}, "constant": {ctx, flat, Config{}}, "first": {ctx, broken{set, 0}, Config{}},
		"later": {ctx, broken{set, 1}, Config{}}, "stopped": {stop, set, Config{Width: 4, Fit: one}},
		"rate": {ctx, set, Config{Width: 4, Fit: nn.FitConfig{LearningRate: -1}}},
	} {
		if _, _, err := TrainDiffusion(c.ctx, c.set, nil, c.cfg); err == nil {
			t.Errorf("diffusion, %s: no error", name)
		}
		if _, _, err := TrainVAE(c.ctx, c.set, nil, c.cfg); err == nil {
			t.Errorf("vae, %s: no error", name)
		}
		if _, err := TrainGAN(c.ctx, c.set, c.cfg); err == nil {
			t.Errorf("gan, %s: no error", name)
		}
	}
	if _, _, err := TrainDiffusion(ctx, set, nil, Config{Classes: 1, Width: 4, Fit: one}); err == nil || !strings.Contains(err.Error(), "class 1 of 1") {
		t.Errorf("too few classes: %v", err)
	}
	x, _ := tensor.New(8, 2)
	normal(x.Data(), seeded(1))
	if _, _, err := TrainDiffusion(ctx, must(data.Unlabeled(x)), nil, Config{Classes: 2, Width: 4, Fit: one}); err == nil {
		t.Error("no classes: no error")
	}
	if _, _, err := TrainDiffusion(ctx, set, must(data.Unlabeled(x)), Config{Width: 4, Fit: one}); err == nil {
		t.Error("validation data of another shape: no error")
	}
}

func TestLoadErrors(t *testing.T) {
	dir := t.TempDir()
	net := must(nn.New(nn.Config{Input: []int{3}, Layers: []nn.Layer{nn.Dense(3)}, Rand: seeded(1)}))
	write := func(name, notes string) string {
		path := filepath.Join(dir, name)
		if err := persist.SaveModel(path, &persist.Model{Network: net, Notes: notes}); err != nil {
			t.Fatal(err)
		}
		return path
	}
	text := filepath.Join(dir, "text")
	if err := os.WriteFile(text, []byte("hello"), 0o600); err != nil {
		t.Fatal(err)
	}
	tail := `","shape":[3],"code":2,"scale":{"mean":0,"deviation":1}}`
	for kind, load := range map[string]func(string) error{
		"diffusion": func(p string) error { _, err := LoadDiffusion(p); return err },
		"vae":       func(p string) error { _, err := LoadVAE(p); return err },
		"gan":       func(p string) error { _, err := LoadGAN(p); return err },
	} {
		for name, path := range map[string]string{
			"text": text, "notes": write(kind+"1", "a note"), "kind": write(kind+"2", `{"kind":"other`+tail),
			"scale":   write(kind+"3", `{"kind":"`+kind+`","shape":[3]}`),
			"shape":   write(kind+"4", `{"kind":"`+kind+`","shape":[-3],"scale":{"mean":0,"deviation":1}}`),
			"network": write(kind+"5", `{"kind":"`+kind+tail),
		} {
			if load(path) == nil {
				t.Errorf("%s, %s: no error", kind, name)
			}
		}
	}
}
