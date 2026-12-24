// Command transcribe learns to write down whole sentences. Nobody has to mark
// when each letter is spoken. Without arguments it uses artificial speech; pass
// recordings of your own with -data, a list of WAV files and their texts.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/sound"
)

func main() {
	list := flag.String("data", "", "file with a WAV file, a tab and its text per line")
	testList := flag.String("test", "", "file like -data for testing, best with other speakers")
	length := flag.Duration("length", 4*time.Second, "length of the longest recording")
	epochs := flag.Int("epochs", 6, "passes over the training data")
	width := flag.Int("width", 48, "size of the network")
	flag.Parse()
	if err := run(*list, *testList, *length, *epochs, *width); err != nil {
		log.Fatal(err)
	}
}

func run(list, testList string, length time.Duration, epochs, width int) error {
	if list == "" {
		dir, err := os.MkdirTemp("", "transcribe")
		if err != nil {
			return err
		}
		defer func() { _ = os.RemoveAll(dir) }()
		// The test consists only of words that the network has never heard.
		if list, err = speak(dir, "train", 1000, synth.KnownWords, 1); err != nil {
			return err
		}
		if testList, err = speak(dir, "test", 100, synth.NewWords, 2); err != nil {
			return err
		}
	}
	features, err := sound.NewFeatures(sound.Config{Rate: 8000, Window: 40 * time.Millisecond, Step: 25 * time.Millisecond, Bands: 32})
	if err != nil {
		return err
	}
	files, texts, err := sound.ReadTranscripts(list)
	if err != nil {
		return err
	}
	testFiles, want, err := sound.ReadTranscripts(testList)
	if err != nil {
		return err
	}
	letters, err := data.NewVocabulary(data.Characters, texts, 100)
	if err != nil {
		return err
	}
	train, tokens, err := load(files, texts, letters, features, length)
	if err != nil {
		return err
	}
	test, _, err := load(testFiles, want, letters, features, length)
	if err != nil {
		return err
	}
	mean, deviation, err := data.Moments(train)
	if err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(1, 2))
	net, err := nn.New(nn.Config{
		Input: features.Shape(length), Rand: rng,
		Layers: append([]nn.Layer{nn.Normalize(mean, deviation)}, models.Transcriber(letters.Len(), width)...),
	})
	if err != nil {
		return err
	}
	if _, err := nn.Fit(context.Background(), net, data.Apply(train, rng, sound.Delay(4), sound.Mask(1, 4)), test, nn.FitConfig{
		Epochs: epochs, BatchSize: 8, LearningRate: 0.003, ClipNorm: 1, Schedule: nn.CosineDecay(epochs), Rand: rng,
		Loss: nn.CTC, Metrics: []nn.Metric{evaluation.TokenErrors},
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %2d  loss %.3f  wrong letters %.1f %%\n", s.Epoch, s.TrainLoss, 100*s.Metrics["token errors"])
			return true
		},
	}); err != nil {
		return err
	}

	// Which letters often follow each other helps with unclear ones, but not with
	// words that never occurred, like those of the artificial test.
	language, err := models.NewNGram(tokens, 4, letters.Len())
	if err != nil {
		return err
	}
	fmt.Println()
	for _, way := range []struct {
		name string
		cfg  models.TranscribeConfig
	}{
		{"most likely letters", models.TranscribeConfig{}},
		{"16 beams", models.TranscribeConfig{Beams: 16}},
		{"16 beams and the language", models.TranscribeConfig{Beams: 16, Next: language.Score, Weight: 0.4}},
	} {
		got := make([]string, len(want))
		for i := range want {
			b, err := test.Batch([]int{i})
			if err != nil {
				return err
			}
			x, err := b.X.Row(0)
			if err != nil {
				return err
			}
			text, err := models.Transcribe(net, x, way.cfg)
			if err != nil {
				return err
			}
			got[i] = letters.Decode(text)
		}
		wrongLetters, err := evaluation.CharacterErrors(got, want)
		if err != nil {
			return err
		}
		wrongWords, err := evaluation.WordErrors(got, want)
		if err != nil {
			return err
		}
		fmt.Printf("%-26s wrong letters %4.1f %%, wrong words %4.1f %%, e.g. %q for %q\n", way.name, 100*wrongLetters, 100*wrongWords, got[0], want[0])
	}
	return nil
}

func load(files, texts []string, v *data.Vocabulary, f *sound.Features, length time.Duration) (data.Dataset, [][]int, error) {
	tokens := make([][]int, len(texts))
	for i, t := range texts {
		tokens[i] = v.Encode(t)
	}
	set, err := sound.Transcripts(files, tokens, f, length)
	if err != nil {
		return nil, nil, err
	}
	if set, err = data.InMemory(set); err != nil {
		return nil, nil, err
	}
	return set, tokens, nil
}

// speak writes artificial sentences and a list of them.
func speak(dir, name string, n int, words []string, seed uint64) (string, error) {
	clips, texts := synth.Sentences(n, words, seed)
	var list strings.Builder
	for i, c := range clips {
		file := fmt.Sprintf("%s%d.wav", name, i)
		if err := sound.Save(filepath.Join(dir, file), &sound.Clip{Rate: synth.WordRate, Samples: c}); err != nil {
			return "", err
		}
		fmt.Fprintf(&list, "%s\t%s\n", file, texts[i])
	}
	path := filepath.Join(dir, name+".tsv")
	return path, os.WriteFile(path, []byte(list.String()), 0o600)
}
