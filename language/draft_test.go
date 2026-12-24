package language

import (
	"context"
	"errors"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/gguf"
)

func TestDraft(t *testing.T) {
	ctx := context.Background()
	n := newTiny("llama")
	m := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{})
	d := newTiny("qwen2")
	other := open(t, d.writeGGUF(t, gguf.F32, d.settings()), Config{})
	prompts := []string{"the cat", "a dog runs", "hello", "one two"}
	for _, draft := range []*Model{m, other} {
		for _, guesses := range []int{1, 3, 6} {
			for _, p := range prompts {
				o := Options{Greedy: true, Tokens: 20}
				want, err := m.NewSession().Generate(ctx, p, o)
				if err != nil {
					t.Fatal(err)
				}
				o.Draft, o.Guesses = draft, guesses
				s := m.NewSession()
				got, err := s.Generate(ctx, p, o)
				if err != nil || got.Text != want.Text || got.Tokens != want.Tokens {
					t.Errorf("%s, %d guesses, %q: %q %v, without %q", draft.info.Architecture, guesses, p, got.Text, err, want.Text)
				}
				// The session continues as if it had written alone.
				if next, err := s.Generate(ctx, p, Options{Greedy: true, Tokens: 20}); err != nil || next.Text != want.Text {
					t.Errorf("afterwards: %q %v", next.Text, err)
				}
			}
		}
	}
	// With chance, and a conversation that reaches the end of the context.
	s := m.NewSession()
	a, err := s.Generate(ctx, "the cat", Options{Draft: other, Tokens: 1000, Rand: rand.New(rand.NewPCG(1, 2)), Temperature: 1, Repeat: 1.2})
	if err != nil || a.Tokens == 0 {
		t.Errorf("with chance: %+v %v", a, err)
	}
	if a.Tokens+a.Read > m.info.Context+1 || s.Len() > m.info.Context {
		t.Errorf("%d tokens read and %d written in a context of %d", a.Read, a.Tokens, m.info.Context)
	}
	// Other tokens.
	small := *other
	words, err := data.NewVocabulary(data.Characters, []string{"abc"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	small.words = words
	if _, err := m.NewSession().Generate(ctx, "hi", Options{Draft: &small}); !errors.Is(err, ErrModel) {
		t.Errorf("fewer tokens: %v", err)
	}
	// As many tokens, but one is another.
	changed, err := data.NewVocabulary(data.Characters, []string{"xyz"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	like := *other
	like.words = changed
	if sameTokens(&small, &like) || !sameTokens(&small, &small) {
		t.Error("same number of tokens")
	}
	if _, err := m.NewSession().Generate(ctx, "hi", Options{Guesses: -1}); err == nil {
		t.Error("negative guesses")
	}
}

// What a draft model can gain: the model reads several tokens in about the time of one.
func BenchmarkGuesses(b *testing.B) {
	n := &tiny{arch: "llama", entries: len(tinyTokens()), width: 1536, heads: 12, keyHeads: 4, size: 128, hidden: 4096, blocks: 4, theta: 1e5, x: map[string][]float32{}, shapes: map[string][]int{}}
	n.fill()
	v := n.settings()
	v["llama.context_length"] = int64(4096)
	m, err := Open(n.writeGGUF(b, gguf.Q4_0, v), Config{})
	if err != nil {
		b.Fatal(err)
	}
	for _, k := range []int{1, 5} {
		b.Run(map[int]string{1: "1 token", 5: "5 tokens"}[k], func(b *testing.B) {
			s := m.NewSession()
			tokens := make([]int, k)
			for i := range b.N {
				if i%64 == 0 {
					s.cut(0)
				}
				if _, err := s.read(context.Background(), tokens, func(int, []float32) {}); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
