package evaluation

import (
	"context"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// The labels are drawn from the probabilities at temperature 3, so a network
// that returns the plain scores is too sure by this factor.
func TestCalibrationAndTemperature(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	const n, k = 20000, 4
	x, _ := tensor.New(n, k)
	classes := make([]int, n)
	for i := range n {
		row := x.Data()[i*k : (i+1)*k]
		var sum float64
		for j := range row {
			row[j] = float32(5 * rng.NormFloat64())
			sum += math.Exp(float64(row[j]) / 3)
		}
		u := rng.Float64() * sum
		for classes[i] = 0; classes[i] < k-1; classes[i]++ {
			if u -= math.Exp(float64(row[classes[i]]) / 3); u < 0 {
				break
			}
		}
	}
	set, err := data.Classification(x, classes)
	if err != nil {
		t.Fatal(err)
	}
	net, err := nn.New(nn.Config{Input: []int{k}, Layers: []nn.Layer{nn.Flatten()}, Labels: []string{"a", "b", "c", "d"}})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	before, err := Classify(ctx, net, set)
	if err != nil {
		t.Fatal(err)
	}
	temperature, err := Temperature(ctx, net, set)
	if err != nil || math.Abs(temperature-3) > 0.1 {
		t.Fatalf("temperature %v %v, want 3", temperature, err)
	}
	if err := net.SetTemperature(temperature); err != nil {
		t.Fatal(err)
	}
	after, err := Classify(ctx, net, set)
	if err != nil {
		t.Fatal(err)
	}
	_, gapBefore := before.Calibration(10)
	table, gapAfter := after.Calibration(10)
	if gapBefore < 0.1 || gapAfter > 0.02 || before.Accuracy() != after.Accuracy() {
		t.Errorf("gap %v before and %v after", gapBefore, gapAfter)
	}
	total := 0
	for _, b := range table {
		total += b.Count
	}
	if total != n || !math.IsNaN(table[0].Accuracy) { // 4 classes: at least 25 %
		t.Errorf("table %+v", table)
	}
	values, _ := data.Regression(x, x)
	if _, err := Temperature(ctx, net, values); err == nil {
		t.Error("no error without classes")
	}
}

func TestBestThreshold(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 2))
	const n = 300
	out, _ := tensor.New(n, 2)
	classes := make([]int, n)
	for i := range n {
		classes[i] = rng.IntN(2)
		out.Data()[2*i+1] = float32(math.Round(4*(rng.NormFloat64()+float64(classes[i])))) / 4 // with ties
	}
	e, err := NewClassification([]string{"good", "defect"}, out, classes)
	if err != nil {
		t.Fatal(err)
	}
	costs := func(threshold, falseAlarm, miss float64) float64 {
		var sum float64
		for i, c := range classes {
			switch said := float64(e.Probabilities.Data()[2*i+1]) >= threshold; {
			case said && c == 0:
				sum += falseAlarm
			case !said && c == 1:
				sum += miss
			}
		}
		return sum
	}
	for _, c := range [][2]float64{{1, 1}, {1, 50}, {50, 1}, {0, 1}, {1, 0}} {
		threshold, cost, err := e.BestThreshold("defect", c[0], c[1])
		if err != nil {
			t.Fatal(err)
		}
		if got := costs(threshold, c[0], c[1]); got != cost {
			t.Errorf("costs %v: the threshold %v costs %v, not %v", c, threshold, got, cost)
		}
		for k := range 1001 {
			if got := costs(float64(k)/1000, c[0], c[1]); got < cost {
				t.Errorf("costs %v: threshold %v is better: %v < %v", c, float64(k)/1000, got, cost)
				break
			}
		}
	}
	if _, _, err := e.BestThreshold("bird", 1, 1); err == nil {
		t.Error("no error for an unknown label")
	}
	if _, _, err := e.BestThreshold("good", -1, 1); err == nil {
		t.Error("no error for negative costs")
	}
}

func TestSuspects(t *testing.T) {
	const n = 200
	rng := rand.New(rand.NewPCG(3, 3))
	out, _ := tensor.New(n, 2)
	classes := make([]int, n)
	for i := range n {
		classes[i] = i % 2
		out.Data()[2*i+classes[i]] = float32(3 + rng.Float64())
	}
	classes[20], classes[33] = 1, 0 // wrong labels
	e, err := NewClassification(nil, out, classes)
	if err != nil {
		t.Fatal(err)
	}
	var got []int
	for _, s := range e.Suspects(10) {
		got = append(got, s.Sample)
		if s.Given > 0.1 {
			t.Errorf("%+v", s)
		}
	}
	slices.Sort(got)
	if !slices.Equal(got, []int{20, 33}) || len(e.Suspects(1)) != 1 || len(e.Suspects(-1)) != 0 {
		t.Errorf("suspects %v", got)
	}
}

func TestUncertainty(t *testing.T) {
	rng := rand.New(rand.NewPCG(4, 4))
	net, err := nn.New(nn.Config{Input: []int{2}, Rand: rng, Labels: []string{"a", "b"},
		Layers: []nn.Layer{nn.Dense(64), nn.ReLU(), nn.Dropout(0.3), nn.Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	near, _ := tensor.FromSlice([]float32{0.01, 0.01}, 2)
	far, _ := tensor.FromSlice([]float32{3, -2}, 2)
	mean, small, err := Uncertainty(context.Background(), net, near, 50, rng)
	if err != nil || math.Abs(mean[0]+mean[1]-1) > 1e-5 {
		t.Fatalf("mean %v: %v", mean, err)
	}
	if _, large, err := Uncertainty(context.Background(), net, far, 50, rng); err != nil || !(large[0] > 3*small[0]) {
		t.Errorf("deviation %v and %v: %v", large, small, err)
	}
	plain, _ := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(2)}})
	if _, _, err := Uncertainty(context.Background(), plain, near, 5, nil); err == nil {
		t.Error("no error without Dropout")
	}
	if _, _, err := Uncertainty(context.Background(), net, near, 1, nil); err == nil {
		t.Error("no error for one run")
	}
	if _, _, err := Uncertainty(context.Background(), net, nil, 5, nil); err == nil {
		t.Error("no error without a sample")
	}
}
