package tune

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"hash/crc32"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func TestGrid(t *testing.T) {
	r, err := Search(context.Background(), Space{"a": Choice(1, 2, 3), "b": Choice(10, 20)}, func(_ context.Context, t *Trial) (float64, error) {
		if t.Int("a") == 3 {
			return 0, errors.New("broken")
		}
		return t.Get("a") * t.Get("b"), nil
	}, Config{Higher: true, Parallel: 3})
	if err != nil {
		t.Fatal(err)
	}
	if b := r.Best(); len(r.Trials) != 6 || b.Value != 40 || b.Settings["a"] != 2 || r.Trials[3].Value != 10 || r.Trials[4].Err == nil {
		t.Errorf("%+v", r.Trials)
	}
}

func TestRandomSearch(t *testing.T) {
	space := Space{"rate": Log(1e-4, 1), "x": Range(-1, 3)}
	run := func(_ context.Context, t *Trial) (float64, error) {
		return math.Abs(math.Log10(t.Get("rate"))+2) + math.Abs(t.Get("x")-1) + 1e-9*t.Rand.Float64(), nil
	}
	one, err := Search(context.Background(), space, run, Config{Trials: 400, Rand: rand.New(rand.NewPCG(7, 0))})
	if err != nil {
		t.Fatal(err)
	}
	var seen int
	four, err := Search(context.Background(), space, run, Config{Trials: 400, Rand: rand.New(rand.NewPCG(7, 0)), Parallel: 4, OnTrial: func(Trial) bool { seen++; return true }})
	if err != nil {
		t.Fatal(err)
	}
	// OnTrial stops the search.
	few, err := Search(context.Background(), space, run, Config{Trials: 400, OnTrial: func(t Trial) bool { return t.Number < 4 }})
	if err != nil || len(few.Trials) != 5 {
		t.Errorf("stopped: %v, %d trials", err, len(few.Trials))
	}
	if one.Best().Value > 0.3 || one.Best().Value != four.Best().Value || seen != 400 {
		t.Errorf("best %v and %v after %d trials", one.Best(), four.Best(), seen)
	}
	small := 0
	for _, x := range one.Trials {
		if v := x.Settings["rate"]; v < 1e-4 || v > 1 || x.Settings["x"] < -1 || x.Settings["x"] > 3 {
			t.Fatalf("out of range: %v", x.Settings)
		} else if v < 1e-2 {
			small++
		}
	}
	if small < 160 || small > 240 {
		t.Errorf("%d of 400 values in the lower half", small)
	}
}

func TestSearchErrors(t *testing.T) {
	ok := func(context.Context, *Trial) (float64, error) { return 1, nil }
	for name, c := range map[string]struct {
		space Space
		run   func(context.Context, *Trial) (float64, error)
		cfg   Config
	}{
		"empty":    {Space{}, ok, Config{}},
		"function": {Space{"a": Choice(1)}, nil, Config{}},
		"range":    {Space{"a": Range(2, 1)}, ok, Config{Trials: 1}},
		"log":      {Space{"a": Log(0, 1)}, ok, Config{Trials: 1}},
		"grid":     {Space{"a": Range(0, 1)}, ok, Config{}},
		"NaN":      {Space{"a": Choice(1)}, func(context.Context, *Trial) (float64, error) { return math.NaN(), nil }, Config{}},
		"large":    {Space{"a": Choice(make([]float64, 1000)...), "b": Choice(make([]float64, 1000)...)}, ok, Config{}},
	} {
		if _, err := Search(context.Background(), c.space, c.run, c.cfg); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	ctx, cancel := context.WithCancel(context.Background())
	r, err := Search(ctx, Space{"a": Choice(1, 2, 3)}, func(ctx context.Context, t *Trial) (float64, error) {
		if t.Number == 1 {
			cancel()
			return 0, ctx.Err()
		}
		return 5, nil
	}, Config{})
	if !errors.Is(err, context.Canceled) || len(r.Trials) != 1 || r.Best().Value != 5 {
		t.Errorf("canceled: %v %v", r, err)
	}
}

func TestOnEpochStopsBadTrials(t *testing.T) {
	epochs := make([]int, 10)
	r, err := Search(context.Background(), Space{"loss": Choice(1, 2, 3, 4, 5, 6, 7, 8, 9, 0.5)}, func(_ context.Context, t *Trial) (float64, error) {
		for e := range 20 {
			epochs[t.Number]++
			if !t.OnEpoch(nn.EpochStats{Epoch: e, HasVal: true, ValLoss: t.Get("loss")}) {
				break
			}
		}
		return t.Get("loss"), nil
	}, Config{Patience: 3})
	if err != nil {
		t.Fatal(err)
	}
	// Four trials to compare with, then only better ones may go on.
	if !slices.Equal(epochs, []int{20, 20, 20, 20, 3, 3, 3, 3, 3, 20}) || r.Best().Value != 0.5 || !r.Trials[9].Stopped {
		t.Errorf("epochs %v", epochs)
	}
	if !(&Trial{}).OnEpoch(nn.EpochStats{HasVal: true}) {
		t.Error("a trial without a search is stopped")
	}
}

func classes(t *testing.T, n int) data.Dataset {
	t.Helper()
	rng := rand.New(rand.NewPCG(1, 1))
	x, err := tensor.New(n, 2)
	if err != nil {
		t.Fatal(err)
	}
	c := make([]int, n)
	for i := range n {
		if i%5 == 0 {
			c[i] = 1
		}
		x.Data()[2*i], x.Data()[2*i+1] = float32(rng.NormFloat64()+4*float64(c[i])), float32(i)
	}
	set, err := data.Classification(x, c)
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func TestFolds(t *testing.T) {
	set := classes(t, 103)
	folds, err := Folds(set, 5, nil)
	if err != nil {
		t.Fatal(err)
	}
	var all []int
	for _, f := range folds {
		all = append(all, f.Indices...)
		if f.Train.Len()+f.Test.Len() != 103 || f.Test.Len() < 20 {
			t.Errorf("%d and %d samples", f.Train.Len(), f.Test.Len())
		}
		c, err := data.SampleClasses(f.Test)
		if err != nil {
			t.Fatal(err)
		}
		if n := slices.Max(c); n != 1 {
			t.Errorf("classes %v", c)
		}
		rare := 0
		for _, k := range c {
			rare += k
		}
		if rare < 4 || rare > 5 {
			t.Errorf("%d rare samples", rare)
		}
	}
	slices.Sort(all)
	for i, k := range all {
		if i != k {
			t.Fatalf("samples %v", all)
		}
	}
	if _, err := Folds(set, 1, nil); err == nil {
		t.Error("no error for one fold")
	}

	s, err := CrossValidate(context.Background(), set, 4, nil, func(_ context.Context, fold int, _ Fold) (float64, error) { return float64(fold), nil })
	if err != nil || s.Mean != 1.5 || math.Abs(s.Deviation-math.Sqrt(5.0/3)) > 1e-12 || len(s.Values) != 4 {
		t.Errorf("%+v %v", s, err)
	}
	broken := errors.New("broken")
	if _, err := CrossValidate(context.Background(), set, 4, nil, func(context.Context, int, Fold) (float64, error) { return 0, broken }); !errors.Is(err, broken) {
		t.Errorf("%v", err)
	}
}

// Wrong labels are found by networks that have not seen them.
func TestCrossPredictFindsWrongLabels(t *testing.T) {
	set := classes(t, 200)
	b, err := set.Batch(func() []int {
		out := make([]int, 200)
		for i := range out {
			out[i] = i
		}
		return out
	}())
	if err != nil {
		t.Fatal(err)
	}
	for i := range 200 {
		b.X.Data()[2*i] = 3 * b.X.Data()[2*i] // well separated
		b.X.Data()[2*i+1] = 0
	}
	b.Classes[17], b.Classes[50] = 1, 0
	set, _ = data.Classification(b.X, b.Classes)
	rng := rand.New(rand.NewPCG(2, 2))
	e, err := CrossPredict(context.Background(), set, 4, rng, func(ctx context.Context, train data.Dataset) (*nn.Network, error) {
		n, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(8), nn.Tanh(), nn.Dense(2)}, Labels: []string{"a", "b"}, Rand: rng})
		if err != nil {
			return nil, err
		}
		_, err = nn.Fit(ctx, n, train, nil, nn.FitConfig{Epochs: 20, LearningRate: 0.02, Rand: rng})
		return n, err
	})
	if err != nil {
		t.Fatal(err)
	}
	var found []int
	for _, s := range e.Suspects(5) {
		found = append(found, s.Sample)
	}
	if !slices.Contains(found, 17) || !slices.Contains(found, 50) || e.Accuracy() < 0.95 {
		t.Errorf("suspects %v, accuracy %v", found, e.Accuracy())
	}
}

func history() *nn.History {
	return &nn.History{Epochs: []nn.EpochStats{
		{Epoch: 0, LearningRate: 0.1, TrainLoss: 2, ValLoss: 3, HasVal: true, ValAccuracy: 0.5, Metrics: map[string]float64{"f1": 0.4}, Duration: time.Second},
		{Epoch: 1, LearningRate: 0.1, TrainLoss: 1, ValLoss: 1.5, HasVal: true, ValAccuracy: 0.7, Metrics: map[string]float64{"f1": 0.6}, Duration: time.Second},
	}, Stop: nn.StopEpochs}
}

func TestLog(t *testing.T) {
	path := filepath.Join(t.TempDir(), "runs.jsonl")
	for _, r := range []Run{
		{Name: "first", Settings: map[string]float64{"rate": 0.01, "hidden": 8}, Results: map[string]float64{"loss": 0.5}, History: history()},
		{Name: "second", Results: map[string]float64{"loss": 0.25}},
		{Name: "third"},
	} {
		if err := Append(path, r); err != nil {
			t.Fatal(err)
		}
	}
	runs, err := Runs(path)
	if err != nil || len(runs) != 3 || runs[0].Time.IsZero() || runs[0].History.Epochs[1].ValLoss != 1.5 {
		t.Fatalf("%+v %v", runs, err)
	}
	var b bytes.Buffer
	if err := WriteRuns(&b, runs, "loss", false); err != nil {
		t.Fatal(err)
	}
	lines := strings.Split(b.String(), "\n")
	if !strings.HasPrefix(lines[1], "0.25  second") || !strings.Contains(lines[2], "hidden=8 rate=0.01") || !strings.HasPrefix(lines[3], "-     third") {
		t.Errorf("table:\n%s", b.String())
	}
	b.Reset()
	if err := WriteRuns(&b, runs, "loss", true); err != nil || !strings.HasPrefix(strings.Split(b.String(), "\n")[1], "0.5") {
		t.Errorf("table:\n%s", b.String())
	}
	if err := Append(path, Run{Results: map[string]float64{"loss": math.NaN()}}); err == nil {
		t.Error("no error for NaN")
	}
	if err := os.WriteFile(path, []byte("{}\n{broken"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Runs(path); err == nil || !strings.Contains(err.Error(), "run 2") {
		t.Errorf("broken file: %v", err)
	}
	if _, err := Runs(path + "x"); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("missing file: %v", err)
	}
}

// The checksum of the format masks CRC-32C; "123456789" has the known CRC
// 0xe3069283.
func TestTensorBoard(t *testing.T) {
	if c := crc32.Checksum([]byte("123456789"), castagnoli); c != 0xe3069283 {
		t.Fatalf("checksum %#x", c)
	}
	dir := filepath.Join(t.TempDir(), "runs", "first")
	if err := WriteTensorBoard(dir, history()); err != nil {
		t.Fatal(err)
	}
	files, err := filepath.Glob(filepath.Join(dir, "events.out.tfevents.*"))
	if err != nil || len(files) != 1 {
		t.Fatal(files, err)
	}
	b, err := os.ReadFile(files[0])
	if err != nil {
		t.Fatal(err)
	}
	unmask := func(b []byte) uint32 {
		r := binary.LittleEndian.Uint32(b) - 0xa282ead8
		return r>>17 | r<<15
	}
	var records [][]byte
	for len(b) > 0 {
		n := binary.LittleEndian.Uint64(b)
		if unmask(b[8:]) != crc32.Checksum(b[:8], castagnoli) || unmask(b[12+n:]) != crc32.Checksum(b[12:12+n], castagnoli) {
			t.Fatal("wrong checksum")
		}
		records, b = append(records, b[12:12+n]), b[16+n:]
	}
	// The version, then five values per epoch.
	if len(records) != 11 || !bytes.Contains(records[0], []byte("brain.Event:2")) || !bytes.Contains(records[10], []byte("metrics/f1")) {
		t.Errorf("%d records: %q", len(records), records)
	}
	if v := math.Float32frombits(binary.LittleEndian.Uint32(records[10][len(records[10])-4:])); v != 0.6 {
		t.Errorf("value %v", v)
	}
	if err := WriteTensorBoard(dir, nil); err == nil {
		t.Error("no error without a history")
	}
}
