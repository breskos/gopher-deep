package usecases

import (
	"context"
	"encoding/csv"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// table reads a CSV file with a header.
func table(path string) (rows []map[string]string, err error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	all, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, err
	}
	for _, r := range all[1:] {
		row := map[string]string{}
		for i, name := range all[0] {
			row[name] = r[i]
		}
		rows = append(rows, row)
	}
	return rows, nil
}

// bikeDemand predicts how many bikes are rented three hours later.
func bikeDemand(ctx context.Context, dir string) (Result, error) {
	rows, err := table(dir + "/hours.csv")
	if err != nil {
		return Result{}, err
	}
	const steps, ahead, testHours = 24, 3, 24 * 91 // the last quarter
	var bikes []float64
	var series [][]float64
	for i, r := range rows {
		num := map[string]float64{}
		for _, k := range []string{"hour", "weekday", "workingday", "weather", "temperature", "humidity", "windspeed", "bikes"} {
			if num[k], err = strconv.ParseFloat(r[k], 64); err != nil {
				return Result{}, fmt.Errorf("row %d: %w", i+1, err)
			}
		}
		bikes = append(bikes, num["bikes"])
		// What is known about the hour of the forecast: its time and the
		// demand one week earlier.
		later := 2 * math.Pi * (num["hour"] + ahead) / 24
		week := num["bikes"]
		if k := i + ahead - 168; k >= 0 {
			week = bikes[k]
		}
		series = append(series, []float64{
			math.Sqrt(num["bikes"]), math.Sqrt(week), math.Sin(later), math.Cos(later), math.Sin(2 * later), math.Cos(2 * later),
			num["workingday"], num["weather"], num["temperature"], num["humidity"], num["windspeed"],
		})
	}
	x, err := tensor.FromRows(series)
	if err != nil {
		return Result{}, err
	}
	split := len(bikes) - testHours
	var mean, square float64
	for _, b := range bikes[:split] {
		mean += math.Sqrt(b) / float64(split)
		square += b / float64(split)
	}
	deviation := math.Sqrt(square - mean*mean)
	scale(x, split)
	all, err := data.Windows(x, steps, ahead, 0)
	if err != nil {
		return Result{}, err
	}
	// Sample i forecasts hour i+steps+ahead-1. All targets of the training
	// data are before the first hour of the test data.
	first := split - (steps + ahead - 1)
	training, err := data.Subset(all, span(0, first))
	if err != nil {
		return Result{}, err
	}
	const epochs = 10
	n, r, err := train(ctx, models.GRU(1, 48), []int{steps, x.Dim(1)}, training,
		nn.FitConfig{Epochs: epochs, LearningRate: 0.003, ClipNorm: 1, Schedule: nn.CosineDecay(epochs)})
	if err != nil {
		return r, err
	}
	var network, same, week float64
	p := n.NewPredictor()
	for i := first; i < all.Len(); i++ {
		b, err := all.Batch([]int{i})
		if err != nil {
			return r, err
		}
		row, err := b.X.Row(0)
		if err != nil {
			return r, err
		}
		y, err := p.Predict(row)
		if err != nil {
			return r, err
		}
		target := i + steps + ahead - 1
		root := max(float64(y[0])*deviation+mean, 0)
		network += math.Abs(root*root - bikes[target])
		same += math.Abs(bikes[target-ahead] - bikes[target])
		week += math.Abs(bikes[target-168] - bikes[target])
	}
	r.Score = network / testHours
	r.Baseline, r.Simple = week/testHours, "same hour one week before"
	r.Note = fmt.Sprintf("same value as now: %.1f", same/testHours)
	return r, nil
}

func span(from, to int) []int {
	out := make([]int, to-from)
	for i := range out {
		out[i] = from + i
	}
	return out
}

// machineFaults recognizes the state of a machine from its vibration.
func machineFaults(ctx context.Context, dir string) (Result, error) {
	load := func(name string) (*tensor.Tensor, []string, error) { return vibrations(filepath.Join(dir, name)) }
	x, states, err := load("train.csv")
	if err != nil {
		return Result{}, err
	}
	tx, tstates, err := load("test.csv")
	if err != nil {
		return Result{}, err
	}
	classes, _ := data.Classes(states)
	tclasses, _ := data.Classes(tstates)
	return signals(ctx, x, tx, classes, tclasses)
}

// vibrations reads recordings [samples, steps, 1] and the state of the machine.
func vibrations(path string) (*tensor.Tensor, []string, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, nil, err
	}
	defer func() { _ = f.Close() }()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return nil, nil, err
	}
	var states []string
	var v []float32
	for _, r := range rows[1:] {
		states = append(states, r[0])
		for _, s := range r[1:] {
			f, err := strconv.ParseFloat(s, 32)
			if err != nil {
				return nil, nil, err
			}
			v = append(v, float32(f))
		}
	}
	x, err := tensor.FromSlice(v, len(states), len(rows[0])-1, 1)
	return x, states, err
}

// activity recognizes movements from the sensors of a smartphone.
func activity(ctx context.Context, dir string) (Result, error) {
	const steps, channels = 128, 9
	load := func(part string) (*tensor.Tensor, []int, error) {
		root := filepath.Join(dir, "UCI HAR Dataset", part)
		b, err := os.ReadFile(filepath.Join(root, "y_"+part+".txt"))
		if err != nil {
			return nil, nil, err
		}
		var classes []int
		for _, s := range strings.Fields(string(b)) {
			c, err := strconv.Atoi(s)
			if err != nil {
				return nil, nil, err
			}
			classes = append(classes, c-1)
		}
		x, err := tensor.New(len(classes), steps, channels)
		if err != nil {
			return nil, nil, err
		}
		ch := 0
		for _, sensor := range []string{"body_acc", "body_gyro", "total_acc"} {
			for _, axis := range []string{"x", "y", "z"} {
				b, err := os.ReadFile(filepath.Join(root, "Inertial Signals", sensor+"_"+axis+"_"+part+".txt"))
				if err != nil {
					return nil, nil, err
				}
				values := strings.Fields(string(b))
				if len(values) != len(classes)*steps {
					return nil, nil, fmt.Errorf("%s_%s: %d values", sensor, axis, len(values))
				}
				for i, s := range values {
					f, err := strconv.ParseFloat(s, 32)
					if err != nil {
						return nil, nil, err
					}
					x.Data()[i*channels+ch] = float32(f)
				}
				ch++
			}
		}
		return x, classes, nil
	}
	x, classes, err := load("train")
	if err != nil {
		return Result{}, err
	}
	tx, tclasses, err := load("test")
	if err != nil {
		return Result{}, err
	}
	return signals(ctx, x, tx, classes, tclasses)
}

// signals trains a convolutional network on sensor signals [samples, steps,
// channels] and compares it with the strength of every channel alone.
func signals(ctx context.Context, x, tx *tensor.Tensor, classes, tclasses []int) (Result, error) {
	// Scale both parts with the values of the training data.
	joint, err := tensor.FromSlice(append(append([]float32{}, x.Data()...), tx.Data()...), (x.Dim(0)+tx.Dim(0))*x.Dim(1), x.Dim(2))
	if err != nil {
		return Result{}, err
	}
	simple, tsimple := strength(x), strength(tx)
	scale(joint, x.Dim(0)*x.Dim(1))
	copy(x.Data(), joint.Data())
	copy(tx.Data(), joint.Data()[x.Len():])
	training, err := data.Classification(x, classes)
	if err != nil {
		return Result{}, err
	}
	test, err := data.Classification(tx, tclasses)
	if err != nil {
		return Result{}, err
	}
	outputs := 0
	for _, c := range classes {
		outputs = max(outputs, c+1)
	}
	const epochs = 10
	n, r, err := train(ctx, []nn.Layer{
		nn.Conv1D(32, 7, nn.Stride(2)), nn.ReLU(),
		nn.Conv1D(64, 5, nn.Stride(2)), nn.ReLU(),
		nn.Conv1D(64, 5, nn.Stride(2)), nn.ReLU(),
		nn.MeanSteps(), nn.Dropout(0.3), nn.Dense(outputs),
	}, x.Shape()[1:], training, nn.FitConfig{Epochs: epochs, BatchSize: 64, LearningRate: 0.003, WeightDecay: 0.01, Schedule: nn.CosineDecay(epochs)})
	if err != nil {
		return r, err
	}
	a, err := data.Classification(simple, classes)
	if err != nil {
		return r, err
	}
	b, err := data.Classification(tsimple, tclasses)
	if err != nil {
		return r, err
	}
	if r.Baseline, err = nearestMean(a, b); err != nil {
		return r, err
	}
	r.Simple = "mean and strength of the signals"
	r.Score, err = accuracy(ctx, n, test)
	return r, err
}

// strength returns the mean and the deviation of every channel per sample.
func strength(x *tensor.Tensor) *tensor.Tensor {
	n, steps, c := x.Dim(0), x.Dim(1), x.Dim(2)
	out := make([]float32, 2*n*c)
	for i := range n {
		for j := range c {
			var s, q float64
			for k := range steps {
				v := float64(x.Data()[(i*steps+k)*c+j])
				s, q = s+v, q+v*v
			}
			s /= float64(steps)
			out[2*(i*c+j)], out[2*(i*c+j)+1] = float32(s), float32(math.Sqrt(max(q/float64(steps)-s*s, 0)))
		}
	}
	t, err := tensor.FromSlice(out, n, 2*c)
	if err != nil {
		panic(err) // the shape is computed above
	}
	return t
}
