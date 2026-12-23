package usecases

import (
	"context"
	"math"
	"path/filepath"
	"slices"
	"strconv"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/detect"
	"github.com/breskos/gopher-deep/sound"
	"github.com/breskos/gopher-deep/tensor"
)

// unusual learns only from healthy machines and must notice the faults. The
// score is the area under the ROC curve: how often a faulty machine is judged
// more unusual than a healthy one.
func unusual(ctx context.Context, dir string) (Result, error) {
	f, err := sound.NewFeatures(sound.Config{Rate: 1000, Window: 128 * time.Millisecond, Bands: 24, Lowest: 5})
	if err != nil {
		return Result{}, err
	}
	// spectra returns the strength of the frequencies of every recording.
	spectra := func(name string) (*tensor.Tensor, []float64, []string, error) {
		x, states, err := vibrations(filepath.Join(dir, name))
		if err != nil {
			return nil, nil, nil, err
		}
		var all []float32
		var strength []float64
		for wave := range slices.Chunk(x.Data(), x.Dim(1)) {
			y, err := f.Compute(&sound.Clip{Rate: 1000, Samples: wave})
			if err != nil {
				return nil, nil, nil, err
			}
			all = append(all, y.Data()...)
			var sum float64
			for _, v := range wave {
				sum += float64(v) * float64(v)
			}
			strength = append(strength, math.Sqrt(sum))
		}
		y, err := tensor.FromSlice(all, len(states), f.Bands())
		return y, strength, states, err
	}
	x, _, states, err := spectra("train.csv")
	if err != nil {
		return Result{}, err
	}
	var healthy []int
	for i, s := range states {
		if s == "ok" {
			healthy = append(healthy, i)
		}
	}
	all, err := data.Classification(x, make([]int, len(states)))
	if err != nil {
		return Result{}, err
	}
	normal, err := data.Subset(all, healthy)
	if err != nil {
		return Result{}, err
	}
	start := time.Now()
	d, err := detect.Train(ctx, normal, detect.Config{Alarms: 0.05, Rand: random(1)})
	if err != nil {
		return Result{}, err
	}
	r := Result{Samples: len(healthy), Epochs: 30, Train: time.Since(start), Simple: "strength of the signal"}

	tx, strength, tstates, err := spectra("test.csv")
	if err != nil {
		return Result{}, err
	}
	var scores []float64
	start = time.Now()
	alarms, found, faults := 0, 0, 0
	for i, s := range tstates {
		row, err := tx.Row(i)
		if err != nil {
			return Result{}, err
		}
		c, err := d.Check(row)
		if err != nil {
			return Result{}, err
		}
		scores = append(scores, c.Score)
		if s != "ok" {
			faults++
		}
		if c.Unusual && s == "ok" {
			alarms++
		} else if c.Unusual {
			found++
		}
	}
	r.Predict = time.Since(start) / time.Duration(len(tstates))
	r.Score, r.Baseline = area(scores, tstates), area(strength, tstates)
	r.Note = percent(found, faults) + " of the faults found with " + percent(alarms, len(tstates)-faults) + " false alarms"
	return r, nil
}

// area returns the share of pairs in which the faulty machine has the higher
// score.
func area(scores []float64, states []string) float64 {
	right, pairs := 0.0, 0.0
	for i, a := range scores {
		for j, b := range scores {
			if states[i] != "ok" && states[j] == "ok" {
				pairs++
				if a > b {
					right++
				} else if a == b {
					right += 0.5
				}
			}
		}
	}
	return right / pairs
}

func percent(n, of int) string { return strconv.Itoa((100*n+of/2)/of) + " %" }
