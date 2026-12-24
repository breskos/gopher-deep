package sound

import (
	"context"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func spoken(t *testing.T, f *Features, words []string, n int, seed uint64) (*tensor.Tensor, []string) {
	t.Helper()
	clips, texts := synth.Sentences(n, words, seed)
	x, err := tensor.New(append([]int{n}, f.Shape(4*time.Second)...)...)
	if err != nil {
		t.Fatal(err)
	}
	for i, c := range clips {
		row, err := f.Compute(&Clip{Rate: synth.WordRate, Samples: c})
		if err != nil {
			t.Fatal(err)
		}
		copy(x.Data()[i*row.Len():], row.Data())
	}
	return x, texts
}

// A network must write down sentences of words that it has never heard. The
// simple method knows nothing about CTC and spreads the letters evenly.
func TestTranscribesNewWords(t *testing.T) {
	f, err := NewFeatures(Config{Rate: synth.WordRate, Step: 25 * time.Millisecond, Window: 40 * time.Millisecond, Bands: 24})
	if err != nil {
		t.Fatal(err)
	}
	x, texts := spoken(t, f, synth.KnownWords, 800, 1)
	fresh, want := spoken(t, f, synth.NewWords, 60, 2)
	v, err := data.NewVocabulary(data.Characters, texts, 40)
	if err != nil {
		t.Fatal(err)
	}
	tokens := make([][]int, len(texts))
	steps := x.Dim(1)
	even := make([]int, 0, len(texts)*steps)
	for i, s := range texts {
		tokens[i] = v.Encode(s)
		for k := range steps {
			even = append(even, tokens[i][k*len(tokens[i])/steps])
		}
	}
	set, err := data.Unlabeled(x)
	if err != nil {
		t.Fatal(err)
	}
	if set, err = data.WithTokens(set, tokens); err != nil {
		t.Fatal(err)
	}
	spread, err := data.Classification(x, even)
	if err != nil {
		t.Fatal(err)
	}
	mean, deviation, err := data.Moments(set)
	if err != nil {
		t.Fatal(err)
	}
	g, err := models.NewNGram(tokens, 3, v.Len())
	if err != nil {
		t.Fatal(err)
	}
	read := func(layers []nn.Layer, set data.Dataset, loss nn.Loss, cfg models.TranscribeConfig) (letters, words, beams float64) {
		rng := synth.Rand(1)
		n, err := nn.New(nn.Config{Input: x.Shape()[1:], Layers: append([]nn.Layer{nn.Normalize(mean, deviation)}, layers...), Rand: rng})
		if err != nil {
			t.Fatal(err)
		}
		const epochs = 5
		start := time.Now()
		if _, err := nn.Fit(context.Background(), n, set, nil, nn.FitConfig{Epochs: epochs, BatchSize: 8, LearningRate: 0.003, ClipNorm: 1, Schedule: nn.CosineDecay(epochs), Loss: loss, Rand: rng}); err != nil {
			t.Fatal(err)
		}
		t.Logf("%v parameters, %v", n.NumParams(), time.Since(start))
		var got, wide []string
		for i := range want {
			row, err := fresh.Row(i)
			if err != nil {
				t.Fatal(err)
			}
			a, err := models.Transcribe(n, row, models.TranscribeConfig{})
			if err != nil {
				t.Fatal(err)
			}
			b, err := models.Transcribe(n, row, cfg)
			if err != nil {
				t.Fatal(err)
			}
			got, wide = append(got, v.Decode(a)), append(wide, v.Decode(b))
		}
		if letters, err = evaluation.CharacterErrors(got, want); err != nil {
			t.Fatal(err)
		}
		if words, err = evaluation.WordErrors(got, want); err != nil {
			t.Fatal(err)
		}
		if beams, err = evaluation.CharacterErrors(wide, want); err != nil {
			t.Fatal(err)
		}
		t.Logf("%q for %q", got[0], want[0])
		return letters, words, beams
	}
	letters, words, beams := read(models.Transcriber(v.Len(), 48), set, nn.CTC, models.TranscribeConfig{Beams: 8})
	t.Logf("wrong letters %.3f, wrong words %.3f, with 8 beams %.3f", letters, words, beams)
	_, _, live := read(models.LiveTranscriber(v.Len(), 48), set, nn.CTC, models.TranscribeConfig{Beams: 8, Next: g.Score, Weight: 0.2})
	t.Logf("live, with a model of the language: %.3f", live)
	simple, _, _ := read(models.Transcriber(v.Len(), 48), spread, nn.CrossEntropy, models.TranscribeConfig{})
	t.Logf("letters spread evenly: %.3f", simple)
	if letters > 0.1 || beams > letters+0.005 || live > 0.15 || simple < 3*letters {
		t.Error("too many mistakes")
	}
}
