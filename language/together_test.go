package language

import (
	"context"
	"fmt"
	"sync"
	"testing"

	"github.com/breskos/gopher-deep/internal/gguf"
)

// Sessions that write at the same time give the same answers as one after the other.
func TestTogether(t *testing.T) {
	for _, arch := range []string{"llama", "gemma3", "qwen3moe"} {
		n := newTiny(arch)
		m := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{})
		prompts := []string{"the cat", "a dog runs", "hello", "the cat sat on", "one two", "seven"}
		o := Options{Greedy: true, Tokens: 12}
		want := make([]string, len(prompts))
		for i, p := range prompts {
			a, err := m.NewSession().Generate(context.Background(), p, o)
			if err != nil {
				t.Fatal(err)
			}
			want[i] = a.Text
		}
		var wg sync.WaitGroup
		got := make([]string, len(prompts))
		errs := make([]error, len(prompts))
		for i, p := range prompts {
			wg.Add(1)
			go func() {
				defer wg.Done()
				a, err := m.NewSession().Generate(context.Background(), p, o)
				got[i], errs[i] = a.Text, err
			}()
		}
		wg.Wait()
		for i := range prompts {
			if errs[i] != nil || got[i] != want[i] {
				t.Errorf("%s, %q: %q %v, alone %q", arch, prompts[i], got[i], errs[i], want[i])
			}
		}
	}
}

func TestTogetherErrors(t *testing.T) {
	n := newTiny("llama")
	m := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{})
	s := m.NewSession()
	if _, err := s.read(context.Background(), []int{5, 6}, nil); err != nil {
		t.Fatal(err)
	}
	s.writing = true
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := s.read(ctx, []int{7}, nil); err == nil {
		t.Error("ended context")
	}
	// A token outside the vocabulary fails the pass, and the session forgets nothing else.
	if _, err := s.read(context.Background(), []int{1 << 20}, nil); err == nil || s.Len() != 2 {
		t.Errorf("wrong token: %v, %d tokens", err, s.Len())
	}
	if _, err := s.read(context.Background(), []int{7}, nil); err != nil || s.Len() != 3 {
		t.Errorf("after the error: %v, %d tokens", err, s.Len())
	}
}

// Tokens per second of all sessions together, with a model of 110 million weights that is
// larger than the caches of the processor, as real models are.
func BenchmarkTogether(b *testing.B) {
	n := &tiny{arch: "llama", entries: len(tinyTokens()), width: 1536, heads: 12, keyHeads: 4, size: 128, hidden: 4096, blocks: 4, theta: 1e5, x: map[string][]float32{}, shapes: map[string][]int{}}
	n.fill()
	v := n.settings()
	v["llama.context_length"] = int64(4096)
	m, err := Open(n.writeGGUF(b, gguf.Q4_0, v), Config{})
	if err != nil {
		b.Fatal(err)
	}
	for _, sessions := range []int{1, 4, 8} {
		b.Run(fmt.Sprintf("%d sessions", sessions), func(b *testing.B) {
			var wg sync.WaitGroup
			steps := max(b.N/sessions, 1)
			for k := range sessions {
				wg.Add(1)
				go func() {
					defer wg.Done()
					s := m.NewSession()
					s.writing = true
					m.together.join()
					defer m.together.leave()
					for i := range steps {
						if i%512 == 0 {
							s.cut(0)
						}
						if _, err := s.read(context.Background(), []int{(i + k) % 256}, nil); err != nil {
							b.Error(err)
							return
						}
					}
				}()
			}
			wg.Wait()
			b.ReportMetric(float64(m.together.tokens)/float64(max(m.together.passes, 1)), "tokens/pass")
			m.together.tokens, m.together.passes = 0, 0
			b.ReportMetric(float64(steps*sessions)/b.Elapsed().Seconds(), "tokens/s")
		})
	}
}
