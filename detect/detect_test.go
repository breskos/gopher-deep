package detect

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

const (
	steps  = 24
	values = 3
)

// plant returns a series of three sensors: a temperature that follows a rhythm,
// a pressure that follows the temperature, and a switch that never changes.
func plant(t testing.TB, n int, seed uint64) *tensor.Tensor {
	t.Helper()
	x, err := tensor.New(n, values)
	if err != nil {
		t.Fatal(err)
	}
	rng := synth.Rand(seed)
	phase := rng.Float64() * 10
	for i := range n {
		warm := math.Sin(phase + float64(i)/5)
		copy(x.Data()[i*values:], []float32{float32(20 + 5*warm + 0.4*rng.NormFloat64()), float32(3 + 0.5*warm + 0.05*rng.NormFloat64()), 1})
	}
	return x
}

func trained(t testing.TB, seed uint64) *Detector {
	t.Helper()
	set, err := data.Windows(plant(t, 2500, seed), steps, 1)
	if err != nil {
		t.Fatal(err)
	}
	d, err := Train(context.Background(), set, Config{Rand: synth.Rand(seed), Code: 4, Fit: nn.FitConfig{Epochs: 12}})
	if err != nil {
		t.Fatal(err)
	}
	return d
}

func TestDetector(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a real network")
	}
	d := trained(t, 1)
	path := filepath.Join(t.TempDir(), "detector.safetensors")
	if err := d.Save(path); err != nil {
		t.Fatal(err)
	}
	loaded, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	// A column of -1 means that the result cannot tell which sensor is wrong: if
	// two of them contradict each other, it can be either. All faults keep every single value in its normal range.
	for name, c := range map[string]struct {
		column int
		change func(i int, row []float32)
	}{
		"normal":      {-1, func(int, []float32) {}},
		"stuck":       {0, func(_ int, row []float32) { row[0] = 23 }},
		"other way":   {-1, func(_ int, row []float32) { row[1] = 6 - row[1] }},
		"trembling":   {0, func(i int, row []float32) { row[0] += float32(1.8 * float64(i%2*2-1)) }},
		"switched":    {2, func(_ int, row []float32) { row[2] = 0 }},
		"other speed": {0, func(i int, row []float32) { row[0] = float32(20 + 5*math.Sin(float64(i))) }},
	} {
		series := plant(t, 1000, 7)
		for i := range 1000 {
			c.change(i, series.Data()[i*values:(i+1)*values])
		}
		s, err := loaded.NewStream()
		if err != nil {
			t.Fatal(err)
		}
		found, right, count := 0, 0, 0
		for i := range 1000 {
			r, ok, err := s.Step(series.Data()[i*values : (i+1)*values]...)
			if err != nil {
				t.Fatal(err)
			}
			if ok != (i >= steps-1) {
				t.Fatalf("step %d: ready %v", i, ok)
			}
			if !ok {
				continue
			}
			count++
			if i == 500 {
				x, err := tensor.FromSlice(slices.Clone(series.Data()[(i+1-steps)*values:(i+1)*values]), steps, values)
				if err != nil {
					t.Fatal(err)
				}
				if again, err := d.Check(x); err != nil || again.Score != r.Score || len(r.Values) != values {
					t.Errorf("%s: %v at once, %v in the stream, %v", name, again, r, err)
				}
			}
			if r.Unusual {
				found++
				if slices.Index(r.Values, r.Score) == c.column {
					right++
				}
			}
		}
		share := float64(found) / float64(count)
		t.Logf("%-12s %5.1f %% unusual, %5.1f %% of them with the right sensor", name, 100*share, 100*float64(right)/float64(max(found, 1)))
		if name == "normal" {
			if share > 0.04 {
				t.Errorf("%.1f %% false alarms", 100*share)
			}
		} else if share < 0.9 || c.column >= 0 && right < found*8/10 {
			t.Errorf("%s: found %d of %d, %d with the right sensor", name, found, count, right)
		}
	}
}

func TestShapes(t *testing.T) {
	rng := synth.Rand(2)
	for name, c := range map[string]struct {
		shape  []int
		layers []nn.Layer
		moment int
	}{
		"row":    {[]int{6}, nil, 6},
		"images": {[]int{2, 8, 8}, models.Autoencoder([]int{2, 8, 8}, 4), 2},
	} {
		x, err := tensor.New(append([]int{40}, c.shape...)...)
		if err != nil {
			t.Fatal(err)
		}
		for i := range x.Data() {
			x.Data()[i] = float32(5 + rng.NormFloat64())
		}
		set, err := data.Classification(x, make([]int, 40))
		if err != nil {
			t.Fatal(err)
		}
		d, err := Train(context.Background(), set, Config{Layers: c.layers, Alarms: 0.2, Fit: nn.FitConfig{Epochs: 2, Schedule: nn.CosineDecay(2), Rand: rng}, Rand: rng})
		if err != nil {
			t.Fatal(name, err)
		}
		if len(d.mean) != c.moment || len(d.limits) != 1 || !slices.Equal(d.Input(), c.shape) {
			t.Errorf("%s: %d means, %d limits, input %v", name, len(d.mean), len(d.limits), d.Input())
		}
		path := filepath.Join(t.TempDir(), "d")
		if err := d.Save(path); err != nil {
			t.Fatal(err)
		}
		if d, err = Load(path); err != nil {
			t.Fatal(err)
		}
		usual, err := x.Row(0)
		if err != nil {
			t.Fatal(err)
		}
		if r, err := d.Check(usual); err != nil || r.Score > 3 {
			t.Errorf("%s: %v %v", name, r, err)
		}
		for i := range usual.Data() {
			usual.Data()[i] = float32(i%2) * 1e30
		}
		if r, err := d.Check(usual); err != nil || !r.Unusual || r.Score != math.MaxFloat64 && r.Score < 1e9 {
			t.Errorf("%s with huge values: %v %v", name, r, err)
		}
		if _, err := d.NewStream(); err == nil {
			t.Errorf("%s: a stream of samples that are no sequences", name)
		}
	}
}

// broken fails after some batches.
type broken struct {
	data.Dataset
	from int
}

var errBroken = errors.New("broken")

func (b broken) Batch(indices []int) (data.Batch, error) {
	if slices.Max(indices) >= b.from {
		return data.Batch{}, errBroken
	}
	return b.Dataset.Batch(indices)
}

func TestErrors(t *testing.T) {
	set, err := data.Windows(plant(t, 60, 1), 4, 1)
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	quick := nn.FitConfig{Epochs: 1}
	for want, f := range map[string]func() (*Detector, error){
		"invalid data set": func() (*Detector, error) { return Train(ctx, nil, Config{}) },
		"Alarms 2":         func() (*Detector, error) { return Train(ctx, set, Config{Alarms: 2}) },
		"Code -1":          func() (*Detector, error) { return Train(ctx, set, Config{Code: -1}) },
		"cannot cut":       func() (*Detector, error) { return Train(ctx, set, Config{Holdout: 2}) },
		"both must":        func() (*Detector, error) { return Train(ctx, set, Config{Layers: []nn.Layer{nn.Dense(2)}}) },
		"layer 0":          func() (*Detector, error) { return Train(ctx, set, Config{Layers: []nn.Layer{nn.Dense(-2)}}) },
		"BatchSize":        func() (*Detector, error) { return Train(ctx, set, Config{Fit: nn.FitConfig{BatchSize: -1}}) },
		"broken":           func() (*Detector, error) { return Train(ctx, broken{set, 0}, Config{}) },
		"broken ":          func() (*Detector, error) { return Train(ctx, broken{set, 1}, Config{}) },
		"broken  ":         func() (*Detector, error) { return Train(ctx, broken{set, 50}, Config{Fit: quick}) },
		"canceled": func() (*Detector, error) {
			stopped, cancel := context.WithCancel(ctx)
			cancel()
			return Train(stopped, set, Config{Fit: quick})
		},
	} {
		if _, err := f(); err == nil || !strings.Contains(err.Error(), strings.TrimSpace(want)) {
			t.Errorf("got %v, want %q", err, want)
		}
	}

	d, err := Train(ctx, set, Config{Fit: quick})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := d.Check(nil); !errors.Is(err, nn.ErrShape) {
		t.Error(err)
	}
	stopped, cancel := context.WithCancel(ctx)
	cancel()
	if err := d.setLimits(stopped, set, 0.1); !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
	s, err := d.NewStream()
	if err != nil {
		t.Fatal(err)
	}
	if _, _, err := s.Step(1); !errors.Is(err, nn.ErrShape) {
		t.Error(err)
	}
	nan := float32(math.NaN())
	for i := range 4 {
		if _, ok, err := s.Step(1, nan, 1); (i == 3) != (err != nil) || ok {
			t.Errorf("step %d with NaN: %v %v", i, ok, err)
		}
	}
	s.Reset()
	for i := range 4 {
		if _, ok, err := s.Step(20, 3, 1); err != nil || ok != (i == 3) {
			t.Errorf("step %d after Reset: %v %v", i, ok, err)
		}
	}

	dir := t.TempDir()
	if _, err := Load(filepath.Join(dir, "none")); err == nil {
		t.Error("a missing file was loaded")
	}
	for name, notes := range map[string]string{"text": "hello", "empty": "{}", "limit": `{"mean":[0,0,0],"scale":[1,1,1],"limits":[1,0,1]}`} {
		path := filepath.Join(dir, name)
		if err := persist.SaveModel(path, &persist.Model{Network: d.network, Notes: notes}); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(path); err == nil {
			t.Errorf("%s was loaded", name)
		}
	}
	d.limits[0] = math.Inf(1)
	if err := d.Save(filepath.Join(dir, "inf")); err == nil {
		t.Error("an infinite limit was saved")
	}
}

func BenchmarkStream(b *testing.B) {
	set, err := data.Windows(plant(b, 200, 1), steps, 1)
	if err != nil {
		b.Fatal(err)
	}
	d, err := Train(context.Background(), set, Config{Rand: rand.New(rand.NewPCG(1, 1)), Fit: nn.FitConfig{Epochs: 1}})
	if err != nil {
		b.Fatal(err)
	}
	s, err := d.NewStream()
	if err != nil {
		b.Fatal(err)
	}
	for b.Loop() {
		if _, _, err := s.Step(20, 3, 1); err != nil {
			b.Fatal(err)
		}
	}
}
