package usecases

import (
	"context"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
)

func random(seed uint64) *rand.Rand { return rand.New(rand.NewPCG(seed, 0xdee9)) }

func digits(ctx context.Context, dir string) (Result, error) {
	training, err := data.MNIST(dir+"/train-images-idx3-ubyte.gz", dir+"/train-labels-idx1-ubyte.gz")
	if err != nil {
		return Result{}, err
	}
	test, err := data.MNIST(dir+"/t10k-images-idx3-ubyte.gz", dir+"/t10k-labels-idx1-ubyte.gz")
	if err != nil {
		return Result{}, err
	}
	const epochs = 8
	n, r, err := train(ctx, models.CNN(10), []int{1, 28, 28}, data.Apply(training, random(3), data.Shift(1)),
		nn.FitConfig{Epochs: epochs, LearningRate: 0.002, Schedule: nn.CosineDecay(epochs)})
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

// nearestMean returns the accuracy of choosing the class with the most similar
// mean sample.
func nearestMean(training, test data.Dataset) (float64, error) {
	all := func(set data.Dataset) (data.Batch, error) {
		i := make([]int, set.Len())
		for k := range i {
			i[k] = k
		}
		return set.Batch(i)
	}
	a, err := all(training)
	if err != nil {
		return 0, err
	}
	b, err := all(test)
	if err != nil {
		return 0, err
	}
	size := a.X.Len() / len(a.Classes)
	means, count := map[int][]float64{}, map[int]float64{}
	for i, c := range a.Classes {
		if means[c] == nil {
			means[c] = make([]float64, size)
		}
		count[c]++
		for k, v := range a.X.Data()[i*size : (i+1)*size] {
			means[c][k] += float64(v)
		}
	}
	right := 0
	for i, c := range b.Classes {
		best, choice := math.Inf(1), -1
		for class, m := range means {
			var d float64
			for k, v := range b.X.Data()[i*size : (i+1)*size] {
				e := float64(v) - m[k]/count[class]
				d += e * e
			}
			if d < best {
				best, choice = d, class
			}
		}
		if choice == c {
			right++
		}
	}
	return float64(right) / float64(len(b.Classes)), nil
}

func fewPhotos(ctx context.Context, dir string) (Result, error) {
	size := data.ImageSize{Width: 224, Height: 224, Crop: true}
	training, labels, err := data.ImageFolder(dir+"/train", size)
	if err != nil {
		return Result{}, err
	}
	test, _, err := data.ImageFolder(dir+"/val", size)
	if err != nil {
		return Result{}, err
	}
	if training, err = data.InMemory(training); err != nil {
		return Result{}, err
	}
	n, err := nn.New(nn.Config{Input: size.Shape(), Layers: models.ResNet18(len(labels)), Rand: random(1)})
	if err != nil {
		return Result{}, err
	}
	if _, err := persist.LoadPretrained(dir+"/model.safetensors", n, models.ResNet18Names(false)); err != nil {
		return Result{}, err
	}
	if err := n.Freeze(); err != nil {
		return Result{}, err
	}
	if err := n.Unfreeze(models.ResNet18Head); err != nil {
		return Result{}, err
	}
	r, err := fit(ctx, n, training, nn.FitConfig{Epochs: 10, BatchSize: 8, LearningRate: 0.002, CacheFrozen: true})
	if err != nil {
		return r, err
	}
	classes := func(set data.Dataset) []int {
		var out []int
		for i := range set.Len() {
			b, err := set.Batch([]int{i})
			if err != nil {
				return nil
			}
			out = append(out, b.Classes...)
		}
		return out
	}
	r.Baseline, r.Simple = majority(classes(training), classes(test)), "most frequent class"
	r.Score, err = accuracy(ctx, n, test)
	return r, err
}
