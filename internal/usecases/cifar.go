package usecases

import (
	"context"
	"fmt"
	"os"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

const (
	cifarSide   = 32
	cifarRecord = 1 + 3*cifarSide*cifarSide // the class and the pixels
)

// cifarSet reads files of the binary version: one byte for the class and
// 3·32·32 for the pixels of every photo.
func cifarSet(paths ...string) (data.Dataset, error) {
	var all []byte
	for _, p := range paths {
		b, err := os.ReadFile(p)
		if err != nil {
			return nil, err
		}
		if len(b) == 0 || len(b)%cifarRecord != 0 {
			return nil, fmt.Errorf("%s: %d bytes are not a whole number of photos", p, len(b))
		}
		all = append(all, b...)
	}
	return data.Func(len(all)/cifarRecord, func(i int) (data.Sample, error) {
		record := all[i*cifarRecord : (i+1)*cifarRecord]
		x, err := tensor.New(3, cifarSide, cifarSide)
		if err != nil {
			return data.Sample{}, err
		}
		for k, v := range record[1:] {
			x.Data()[k] = float32(v) / 255
		}
		return data.Sample{X: x, Class: int(record[0])}, nil
	}), nil
}

func cifar(ctx context.Context, dir string) (Result, error) {
	var files []string
	for i := range 5 {
		files = append(files, fmt.Sprintf("%s/data_batch_%d.bin", dir, i+1))
	}
	training, err := cifarSet(files...)
	if err != nil {
		return Result{}, err
	}
	test, err := cifarSet(dir + "/test_batch.bin")
	if err != nil {
		return Result{}, err
	}
	mean, deviation, err := data.Moments(training)
	if err != nil {
		return Result{}, err
	}
	const epochs = 30
	layers := append([]nn.Layer{nn.Normalize(mean, deviation)}, models.ResNet(10, 3, 16)...)
	n, r, err := train(ctx, layers, []int{3, cifarSide, cifarSide}, data.Apply(training, random(3), data.Shift(4), data.Flip()),
		nn.FitConfig{Epochs: epochs, BatchSize: 128, LearningRate: 0.01, WeightDecay: 0.005, Schedule: nn.OneCycle(epochs), Progress: os.Stderr})
	if err != nil {
		return r, err
	}
	if r.Baseline, err = nearestMean(training, test); err != nil {
		return r, err
	}
	r.Simple = "nearest mean image"
	r.Score, err = accuracy(ctx, n, test)
	return r, err
}
