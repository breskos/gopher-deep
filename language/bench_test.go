package language

import (
	"context"
	"math/rand/v2"
	"testing"

	"github.com/breskos/gopher-deep/internal/gguf"
)

// The size of SmolLM2 with 135 million weights, but only 6 of its 30 blocks and few tokens.
func benchmarkModel(b *testing.B, typ gguf.Type) *Model {
	b.Helper()
	n := &tiny{arch: "llama", entries: len(tinyTokens()), width: 576, heads: 9, keyHeads: 3, size: 64, hidden: 1536, blocks: 6, theta: 1e5, x: map[string][]float32{}, shapes: map[string][]int{}}
	n.fill()
	v := n.settings()
	v["llama.context_length"] = int64(4096)
	m, err := Open(n.writeGGUF(b, typ, v), Config{})
	if err != nil {
		b.Fatal(err)
	}
	return m
}

func BenchmarkWrite(b *testing.B) {
	for name, typ := range map[string]gguf.Type{"4 bits": gguf.Q4_0, "8 bits": gguf.Q8_0} {
		b.Run(name, func(b *testing.B) {
			s := benchmarkModel(b, typ).NewSession()
			b.ReportAllocs()
			for i := range b.N {
				if i%512 == 0 {
					s.cut(0)
				}
				if _, err := s.read(context.Background(), []int{i % 256}, nil); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}

func BenchmarkRead(b *testing.B) {
	s := benchmarkModel(b, gguf.Q8_0).NewSession()
	tokens := make([]int, 512)
	for i := range tokens {
		tokens[i] = rand.IntN(256)
	}
	b.ResetTimer()
	for range b.N {
		s.cut(0)
		if _, err := s.read(context.Background(), tokens, nil); err != nil {
			b.Fatal(err)
		}
	}
	b.ReportMetric(float64(b.N*len(tokens))/b.Elapsed().Seconds(), "tokens/s")
}
