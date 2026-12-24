package models

import (
	"context"
	"errors"
	"math"
	"path/filepath"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/choice"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

func train(t *testing.T, input []int, layers []nn.Layer, set data.Dataset, cfg nn.FitConfig) (*nn.Network, *nn.History) {
	t.Helper()
	n, err := nn.New(nn.Config{Input: input, Layers: layers, Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	cfg.Rand = synth.Rand(2)
	h, err := nn.Fit(context.Background(), n, set, nil, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return n, h
}

// segments returns images with bright squares and frames of the same outer
// size on a noisy background. The class of a pixel is 1 inside a square and 2
// on a frame, so brightness alone is not enough.
func segments(t *testing.T, n int, seed uint64) data.Dataset {
	t.Helper()
	const size = 16
	rng := synth.Rand(seed)
	x, err := tensor.New(n, 1, size, size)
	if err != nil {
		t.Fatal(err)
	}
	classes := make([]int, n*size*size)
	for i := range n {
		img, class := x.Data()[i*size*size:(i+1)*size*size], classes[i*size*size:(i+1)*size*size]
		for k := range img {
			img[k] = float32(rng.NormFloat64() * 0.1)
		}
		kind, s, top, left := 1+rng.IntN(2), 5+rng.IntN(4), rng.IntN(8), rng.IntN(8)
		for a := range s {
			for b := range s {
				if kind == 1 || a == 0 || b == 0 || a == s-1 || b == s-1 {
					img[(top+a)*size+left+b]++
					class[(top+a)*size+left+b] = kind
				}
			}
		}
	}
	set, err := data.Classification(x, classes)
	if err != nil {
		t.Fatal(err)
	}
	return set
}

func TestUNet(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a real network")
	}
	t.Parallel()
	n, _ := train(t, []int{1, 16, 16}, UNet(3, 8, 2), segments(t, 400, 1), nn.FitConfig{Epochs: 6, BatchSize: 16, LearningRate: 0.005})
	e, err := nn.Evaluate(context.Background(), n, segments(t, 100, 2))
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("%v: %.4f of the pixels are right", n, e.Accuracy)
	if !slices.Equal(n.Output(), []int{16, 16, 3}) || e.Accuracy < 0.98 {
		t.Errorf("output %v, accuracy %.4f", n.Output(), e.Accuracy)
	}
}

func TestAutoencoder(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a real network")
	}
	t.Parallel()
	digits, err := synth.Digits(1500, 1)
	if err != nil {
		t.Fatal(err)
	}
	input := []int{1, synth.DigitSize, synth.DigitSize}
	n, h := train(t, input, Autoencoder(input, 24), data.Reconstruction(digits), nn.FitConfig{Epochs: 8, LearningRate: 0.003})
	b, err := digits.Batch([]int{0, 1, 2, 3, 4, 5, 6, 7})
	if err != nil {
		t.Fatal(err)
	}
	var mean, spread float64
	for _, v := range b.X.Data() {
		mean += float64(v) / float64(b.X.Len())
	}
	for _, v := range b.X.Data() {
		spread += math.Pow(float64(v)-mean, 2) / float64(b.X.Len())
	}
	last := h.Epochs[len(h.Epochs)-1].TrainLoss
	t.Logf("%v: error %.4f, variance of the pixels %.4f", n, last, spread)
	if !slices.Equal(n.Output(), input) || last > spread/3 {
		t.Errorf("output %v, error %.4f of %.4f", n.Output(), last, spread)
	}
	if _, err := nn.New(nn.Config{Input: []int{8}, Layers: Autoencoder([]int{8}, 2)}); err == nil {
		t.Error("an autoencoder for a row: no error")
	}
}

// The network learns to write a sequence backwards, which needs attention to
// every place of the source.
func TestTranslator(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a real network")
	}
	t.Parallel()
	const entries, start, end = 12, 10, 11
	pairs := func(n int, seed uint64) (source, target [][]int) {
		rng := synth.Rand(seed)
		for range n {
			s := make([]int, 3+rng.IntN(4))
			for i := range s {
				s[i] = 2 + rng.IntN(8)
			}
			back := slices.Clone(s)
			slices.Reverse(back)
			source, target = append(source, s), append(target, back)
		}
		return source, target
	}
	source, target := pairs(3000, 1)
	set, err := data.Pairs(source, target, 6, 7, start, end)
	if err != nil {
		t.Fatal(err)
	}
	const epochs = 12
	n, _ := train(t, []int{13}, Translator(entries, 6, 7, TransformerConfig{Width: 32, Heads: 4, Blocks: 1, Dropout: -1}), set,
		nn.FitConfig{Epochs: epochs, LearningRate: 0.005, WarmupSteps: 100, ClipNorm: 1, Schedule: nn.CosineDecay(epochs)})
	source, target = pairs(200, 2)
	right, beams := 0, 0
	for i := range source {
		got, err := Translate(context.Background(), n, source[i], TranslateConfig{Start: start, End: end})
		if err != nil {
			t.Fatal(err)
		}
		wide, err := Translate(context.Background(), n, source[i], TranslateConfig{Start: start, End: end, Beams: 4})
		if err != nil {
			t.Fatal(err)
		}
		if slices.Equal(wide, target[i]) {
			beams++
		}
		if slices.Equal(got, target[i]) {
			right++
		}
	}
	t.Logf("%v: %d of 200 are right, %d with 4 beams", n, right, beams)
	if beams < right-2 {
		t.Errorf("a wider search is worse: %d and %d", beams, right)
	}
	if right < 180 {
		t.Errorf("only %d of 200 are right", right)
	}
}

func TestTranslateErrors(t *testing.T) {
	if _, err := Translate(context.Background(), nil, nil, TranslateConfig{Start: 1, End: 2}); err == nil {
		t.Error("no network: no error")
	}
	n, err := nn.New(nn.Config{Input: []int{4}, Layers: LanguageModel(5, TransformerConfig{Width: 8})})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Translate(context.Background(), n, []int{2}, TranslateConfig{Start: 3, End: 4}); err == nil {
		t.Error("a language model was accepted as translator")
	}
	n, err = nn.New(nn.Config{Input: []int{6}, Layers: Translator(5, 3, 3, TransformerConfig{Width: 8, Rotary: true})})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Translate(context.Background(), n, []int{9}, TranslateConfig{Start: 3, End: 4}); err == nil {
		t.Error("an unknown token was accepted")
	}
	greedy, err := Translate(context.Background(), n, []int{2, 2, 2, 2}, TranslateConfig{Start: 3, End: 99})
	if err != nil || len(greedy) != 3 {
		t.Errorf("%v %v", greedy, err)
	}
	if got, err := Translate(context.Background(), n, []int{2, 2, 2, 2}, TranslateConfig{Start: 3, End: 99, Beams: 1}); err != nil || !slices.Equal(got, greedy) {
		t.Errorf("one beam finds %v instead of %v, %v", got, greedy, err)
	}
	if _, err := Translate(context.Background(), n, []int{9}, TranslateConfig{Start: 3, End: 4, Beams: 2}); err == nil {
		t.Error("an unknown token was accepted")
	}
	if _, err := Translate(context.Background(), n, nil, TranslateConfig{Start: 3, End: 4, Beams: -1}); err == nil {
		t.Error("negative beams: no error")
	}
	// An ended context stops both searches.
	ended, cancel := context.WithCancel(context.Background())
	cancel()
	for _, beams := range []int{0, 2} {
		if _, err := Translate(ended, n, []int{2}, TranslateConfig{Start: 3, End: 4, Beams: beams}); !errors.Is(err, context.Canceled) {
			t.Errorf("%d beams after the end: %v", beams, err)
		}
	}
	if _, err := Translate(context.Background(), nil, nil, TranslateConfig{Start: 3, End: 4, Beams: 1}); err == nil {
		t.Error("no network: no error")
	}
}

// Learning the language from texts without labels must help a classifier with
// few labels.
func TestMaskedLanguageModel(t *testing.T) {
	if testing.Short() {
		t.Skip("trains real networks")
	}
	t.Parallel()
	const steps, epochs = 24, 15
	texts, _ := synth.Reviews(3000, 1)
	v, err := data.NewVocabulary(data.Words, texts, 0)
	if err != nil {
		t.Fatal(err)
	}
	words := v.Len()
	if v, err = v.WithSpecial("<mask>"); err != nil {
		t.Fatal(err)
	}
	mask, _ := v.Token("<mask>")
	var tokens []int
	for _, text := range texts {
		tokens = append(tokens, v.Encode(text)...)
	}
	set, err := data.MaskedTokens(tokens, steps, mask, words, 0.15, synth.Rand(3))
	if err != nil {
		t.Fatal(err)
	}
	cfg := TransformerConfig{Width: 32, Heads: 4, Blocks: 1}
	n, h := train(t, []int{steps}, MaskedLanguageModel(v.Len(), cfg), set, nn.FitConfig{Epochs: epochs, BatchSize: 16, LearningRate: 0.003, WarmupSteps: 100, ClipNorm: 1})
	path := filepath.Join(t.TempDir(), "language.safetensors")
	if err := persist.SaveNetwork(path, n); err != nil {
		t.Fatal(err)
	}
	m, err := nn.New(nn.Config{Input: []int{steps}, Layers: TextTransformer(v.Len(), 2, cfg), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	missing, err := persist.LoadPretrained(path, m, nil)
	if err != nil || len(missing) != 2 {
		t.Errorf("not loaded: %v %v", missing, err)
	}
	first, last := h.Epochs[0].TrainLoss, h.Epochs[epochs-1].TrainLoss
	t.Logf("%v: loss %.3f, then %.3f; guessing has %.3f", n, first, last, math.Log(float64(words)))
	if last > first*0.75 {
		t.Errorf("loss %.3f, then %.3f", first, last)
	}
}

// With and without memory, the network must write the same text.
func TestGenerateWithMemory(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{8}, Layers: LanguageModel(9, TransformerConfig{Width: 16, Heads: 2, Blocks: 2, Rotary: true}), Rand: synth.Rand(4)})
	if err != nil {
		t.Fatal(err)
	}
	cfg := GenerateConfig{Tokens: 6, Rand: synth.Rand(5)}
	got, err := Generate(context.Background(), n, []int{2, 3}, cfg)
	if err != nil {
		t.Fatal(err)
	}
	x, _ := tensor.New(8)
	c := choice.Chooser{Temperature: 0.8, Never: []int{0, 1}, Rand: synth.Rand(5)}
	text := []int{2, 3}
	for range 6 {
		for i, token := range text {
			x.Data()[i] = float32(token)
		}
		y, err := n.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		token, err := c.Choose(y[(len(text)-1)*9 : len(text)*9])
		if err != nil {
			t.Fatal(err)
		}
		text = append(text, token)
	}
	if !slices.Equal(got, text[2:]) {
		t.Errorf("%v, without memory %v", got, text[2:])
	}
	// The stop token ends the text and is not part of it.
	if short, err := Generate(context.Background(), n, []int{2, 3}, GenerateConfig{Tokens: 6, Rand: synth.Rand(5), Stop: []int{got[3]}}); err != nil || !slices.Equal(short, got[:slices.Index(got, got[3])]) {
		t.Errorf("stopped: %v %v", short, err)
	}
	if long, err := Generate(context.Background(), n, slices.Repeat([]int{2}, 30), GenerateConfig{Tokens: 50, Rand: synth.Rand(5)}); err != nil || len(long) != 50 {
		t.Errorf("long prompt: %d tokens, %v", len(long), err)
	}
	ended, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := Generate(ended, n, []int{2}, GenerateConfig{}); !errors.Is(err, context.Canceled) {
		t.Errorf("after the end: %v", err)
	}
	if _, err := Generate(context.Background(), n, []int{2}, GenerateConfig{TopP: 2}); err == nil {
		t.Error("TopP 2: no error")
	}
	// A network that needs all steps at once still works.
	m, err := nn.New(nn.Config{Input: []int{4}, Layers: []nn.Layer{nn.Embedding(5, 4), nn.Part(0, 0, nn.Dense(4)), nn.Dense(5)}, Rand: synth.Rand(4)})
	if err != nil {
		t.Fatal(err)
	}
	if got, err := Generate(context.Background(), m, []int{2}, GenerateConfig{Tokens: 9}); err != nil || len(got) != 9 {
		t.Errorf("without a stepper: %v %v", got, err)
	}
}
