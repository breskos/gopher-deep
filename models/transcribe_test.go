package models

import (
	"math"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func TestSearch(t *testing.T) {
	logs := func(p ...float64) []float32 {
		out := make([]float32, len(p))
		for i, v := range p {
			out[i] = float32(math.Log(v))
		}
		return out
	}
	// Nothing is the most likely single path with 0.36, but the letter 1 has
	// 0.64 on three paths.
	unsure := logs(0.6, 0.4, 0.6, 0.4)
	if got := search(unsure, 2, TranscribeConfig{Beams: 4}); !slices.Equal(got, []int{1}) {
		t.Errorf("found %v, want [1]", got)
	}
	// A pause between equal letters makes two of them.
	if got := search(logs(0.1, 0.9, 0.9, 0.1, 0.1, 0.9), 2, TranscribeConfig{Beams: 4}); !slices.Equal(got, []int{1, 1}) {
		t.Errorf("found %v, want [1 1]", got)
	}
	// The language decides between letters that sound alike.
	g, err := NewNGram([][]int{{1, 2}, {1, 2}, {1, 2}, {2, 1}}, 2, 4)
	if err != nil {
		t.Fatal(err)
	}
	alike := logs(0.02, 0.9, 0.04, 0.04, 0.02, 0.02, 0.46, 0.5)
	if got := search(alike, 4, TranscribeConfig{Beams: 4}); !slices.Equal(got, []int{1, 3}) {
		t.Errorf("found %v, want [1 3]", got)
	}
	if got := search(alike, 4, TranscribeConfig{Beams: 4, Next: g.Score, Weight: 1}); !slices.Equal(got, []int{1, 2}) {
		t.Errorf("found %v, want [1 2]", got)
	}
	var sum float64
	for c := range 4 {
		sum += math.Exp(g.Score([]int{3, 1}, c))
	}
	if math.Abs(sum-1) > 1e-9 || g.Score([]int{1}, 2) < math.Log(0.6) {
		t.Errorf("probabilities add up to %v", sum)
	}
	if _, err := NewNGram(nil, 0, 4); err == nil {
		t.Error("order 0")
	}
}

func TestTranscribeErrors(t *testing.T) {
	n, err := nn.New(nn.Config{Input: []int{12, 3}, Layers: Transcriber(5, 8), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	x, err := tensor.New(12, 3)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Transcribe(n, x, TranscribeConfig{}); err != nil {
		t.Error(err)
	}
	next := func([]int, int) float64 { return 0 }
	for _, cfg := range []TranscribeConfig{{Beams: -1}, {Next: next}} {
		if _, err := Transcribe(n, x, cfg); err == nil {
			t.Errorf("no error for %+v", cfg)
		}
	}
	if _, err := Transcribe(nil, x, TranscribeConfig{}); err == nil {
		t.Error("no network")
	}
	short, _ := tensor.New(2, 3)
	if _, err := Transcribe(n, short, TranscribeConfig{}); err == nil {
		t.Error("wrong shape")
	}
	other, err := nn.New(nn.Config{Input: []int{3}, Layers: []nn.Layer{nn.Dense(2)}})
	if err != nil {
		t.Fatal(err)
	}
	if _, err := Transcribe(other, x, TranscribeConfig{}); err == nil {
		t.Error("another kind of network")
	}
	var l Listener
	if _, ok := l.Step(nil); ok {
		t.Error("a token from nothing")
	}

	// Step by step, the live network says the same.
	live, err := nn.New(nn.Config{Input: []int{12, 3}, Layers: append(LiveTranscriber(5, 8), nn.Normalize([]float32{3, 0, 0, 0, 0}, []float32{1, 1, 1, 1, 1})), Rand: synth.Rand(1)})
	if err != nil {
		t.Fatal(err)
	}
	rng := synth.Rand(2)
	for i := range x.Data() {
		x.Data()[i] = float32(2 * rng.NormFloat64())
	}
	want, err := Transcribe(live, x, TranscribeConfig{})
	if err != nil {
		t.Fatal(err)
	}
	s, err := live.NewStepper()
	if err != nil {
		t.Fatal(err)
	}
	var got []int
	for i := range 12 {
		scores, err := s.Step(x.Data()[3*i : 3*i+3]...)
		if err != nil {
			t.Fatal(err)
		}
		if token, ok := l.Step(scores); ok {
			got = append(got, token)
		}
	}
	if len(want) == 0 || !slices.Equal(got, want) {
		t.Errorf("step by step %v, at once %v", got, want)
	}
}
