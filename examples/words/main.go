// Command words learns to recognize spoken words and then listens to a stream of
// sound, piece by piece, as it would arrive from a microphone. Without arguments
// it uses artificial words; pass recordings of your own with -data, one folder of
// WAV files per word.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"math"
	"math/rand/v2"
	"slices"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/sound"
)

func main() {
	dir := flag.String("data", "", "folder with one subfolder of WAV files per word")
	testDir := flag.String("test", "", "folder like -data for testing, best with other speakers (default: a fifth of -data)")
	epochs := flag.Int("epochs", 15, "passes over the training data")
	flag.Parse()
	if err := run(*dir, *testDir, *epochs); err != nil {
		log.Fatal(err)
	}
}

const length = time.Second // of every word

func run(dir, testDir string, epochs int) error {
	features, err := sound.NewFeatures(sound.Config{Rate: 8000, Step: 20 * time.Millisecond, Bands: 32})
	if err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(1, 2))
	train, test, labels, err := load(dir, testDir, features, rng)
	if err != nil {
		return err
	}
	mean, deviation, err := data.Moments(train)
	if err != nil {
		return err
	}
	net, err := nn.New(nn.Config{
		Input: features.Shape(length), Labels: labels, Rand: rng,
		Layers: append([]nn.Layer{nn.Normalize(mean, deviation)}, models.TCN(len(labels), 32, 4)...),
	})
	if err != nil {
		return err
	}
	// Words that start earlier or later, with hidden moments and frequencies.
	varied := data.Apply(train, rng, sound.Delay(5), sound.Mask(8, 4))
	if _, err := nn.Fit(context.Background(), net, varied, test, nn.FitConfig{
		Epochs: epochs, BatchSize: 16, LearningRate: 0.003, Schedule: nn.CosineDecay(epochs), Rand: rng,
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %2d  loss %.4f  accuracy on test data %.1f %%\n", s.Epoch, s.TrainLoss, 100*s.ValAccuracy)
			return true
		},
	}); err != nil {
		return err
	}
	return listen(net, features, test, rng)
}

// load returns the training and test data.
func load(dir, testDir string, f *sound.Features, rng *rand.Rand) (train, test data.Dataset, labels []string, err error) {
	if dir == "" {
		sets := make([]data.Dataset, 2)
		for i, n := range []int{500, 200} {
			clips, classes := synth.Words(n, uint64(i+1))
			sets[i], err = data.InMemory(data.Func(n, func(k int) (data.Sample, error) {
				x, err := f.Fit(&sound.Clip{Rate: synth.WordRate, Samples: clips[k]}, length)
				return data.Sample{X: x, Class: classes[k]}, err
			}))
			if err != nil {
				return nil, nil, nil, err
			}
		}
		return sets[0], sets[1], synth.WordNames, nil
	}
	if train, labels, err = sound.Folder(dir, f, length); err != nil {
		return nil, nil, nil, err
	}
	if testDir == "" {
		train, test, err = data.Split(train, 0.8, rng)
	} else {
		var others []string
		test, others, err = sound.Folder(testDir, f, length)
		if err == nil && !slices.Equal(labels, others) {
			err = errors.New("-data and -test have different words")
		}
	}
	if err != nil {
		return nil, nil, nil, err
	}
	if train, err = data.InMemory(train); err != nil {
		return nil, nil, nil, err
	}
	test, err = data.InMemory(test)
	return train, test, labels, err
}

// listen gives the network one step after the other. Every result costs the same,
// however long the stream is.
func listen(net *nn.Network, f *sound.Features, test data.Dataset, rng *rand.Rand) error {
	stepper, err := net.NewStepper()
	if err != nil {
		return err
	}
	fmt.Println("\nlistening to one stream of words:")
	steps := net.Input()[0]
	step := f.Config().Step
	var worked time.Duration
	const words = 10
	for i := range words {
		b, err := test.Batch([]int{rng.IntN(test.Len())})
		if err != nil {
			return err
		}
		var y []float32
		start := time.Now()
		for row := range slices.Chunk(b.X.Data(), f.Bands()) {
			if y, err = stepper.Step(row...); err != nil {
				return err
			}
		}
		worked += time.Since(start)
		heard := slices.Index(y, slices.Max(y))
		var sum float64
		for _, v := range y {
			sum += math.Exp(float64(v - y[heard]))
		}
		at := time.Duration(i+1) * time.Duration(steps) * step
		fmt.Printf("%6.2f s  said %-10s heard %-10s %3.0f %%\n", at.Seconds(), net.Labels()[b.Classes[0]], net.Labels()[heard], 100/sum)
	}
	fmt.Printf("\n%.0f µs of work for every %v of sound\n", float64(worked.Microseconds())/float64(words*steps), step)
	return nil
}
