package tune

import (
	"bytes"
	"context"
	"errors"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
)

type broken struct{ data.Dataset }

var errDisk = errors.New("disk error")

func (broken) Batch([]int) (data.Batch, error) { return data.Batch{}, errDisk }

func TestRandomChoices(t *testing.T) {
	seen := map[float64]int{}
	_, err := Search(context.Background(), Space{"a": Choice(1, 2, 4)}, func(_ context.Context, t *Trial) (float64, error) {
		seen[t.Get("a")]++
		return 0, nil
	}, Config{Trials: 60})
	if err != nil || len(seen) != 3 || seen[1] < 5 || seen[2] < 5 || seen[4] < 5 {
		t.Errorf("%v %v", seen, err)
	}
	defer func() {
		if r := recover(); r == nil || !strings.Contains(r.(string), `"b"`) {
			t.Errorf("a setting that does not exist: %v", r)
		}
	}()
	(&Trial{}).Get("b")
}

func TestCanceledFromTheStart(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if r, err := Search(ctx, Space{"a": Choice(1)}, func(context.Context, *Trial) (float64, error) { return 1, nil }, Config{}); !errors.Is(err, context.Canceled) {
		t.Errorf("%v %v", r, err)
	}
	if _, err := CrossValidate(ctx, classes(t, 20), 2, nil, func(context.Context, int, Fold) (float64, error) { return 1, nil }); !errors.Is(err, context.Canceled) {
		t.Errorf("CrossValidate: %v", err)
	}
}

func TestCrossErrors(t *testing.T) {
	ctx, set := context.Background(), classes(t, 20)
	network := func(input []int, layers ...nn.Layer) *nn.Network {
		n, err := nn.New(nn.Config{Input: input, Layers: layers, Rand: rand.New(rand.NewPCG(1, 1))})
		if err != nil {
			t.Fatal(err)
		}
		return n
	}
	predict := func(set data.Dataset, k int, train func(call int) (*nn.Network, error)) error {
		call := 0
		_, err := CrossPredict(ctx, set, k, nil, func(context.Context, data.Dataset) (*nn.Network, error) {
			call++
			return train(call)
		})
		return err
	}
	dense := func(units func(call int) int) func(int) (*nn.Network, error) {
		return func(call int) (*nn.Network, error) { return network([]int{2}, nn.Dense(units(call))), nil }
	}
	b, err := set.Batch([]int{0, 1, 2, 3})
	if err != nil {
		t.Fatal(err)
	}
	values, err := data.Regression(b.X, b.X)
	if err != nil {
		t.Fatal(err)
	}
	two := func(int) int { return 2 }
	for name, err := range map[string]error{
		"folds":    predict(set, 1, dense(two)),
		"training": predict(set, 2, func(int) (*nn.Network, error) { return nil, errDisk }),
		"shape":    predict(set, 2, func(int) (*nn.Network, error) { return network([]int{3}, nn.Dense(2)), nil }),
		"values":   predict(values, 2, dense(two)),
		"outputs":  predict(set, 2, dense(func(call int) int { return 1 + call })),
	} {
		if err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := Folds(broken{set}, 2, nil); !errors.Is(err, errDisk) {
		t.Errorf("Folds: %v", err)
	}
	if _, err := CrossValidate(ctx, set, 1, nil, nil); err == nil {
		t.Error("CrossValidate with one fold")
	}
}

func TestLogErrors(t *testing.T) {
	dir := t.TempDir()
	if err := Append(dir, Run{}); err == nil {
		t.Error("a folder is no log")
	}
	file := filepath.Join(dir, "file")
	if err := os.WriteFile(file, nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if err := WriteTensorBoard(filepath.Join(file, "runs"), history()); err == nil {
		t.Error("a file is no folder")
	}
	// Equal runs stay in their order.
	var b bytes.Buffer
	runs := []Run{{Name: "one", Results: map[string]float64{"loss": 1}}, {Name: "two", Results: map[string]float64{"loss": 1}}}
	if err := WriteRuns(&b, runs, "loss", false); err != nil || strings.Index(b.String(), "one") > strings.Index(b.String(), "two") {
		t.Errorf("%v\n%s", err, b.String())
	}
}
