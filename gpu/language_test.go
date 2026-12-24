package gpu

import (
	"context"
	"fmt"
	"math/rand/v2"
	"os"
	"path/filepath"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/internal/gguf"
	"github.com/breskos/gopher-deep/internal/kernels"
	"github.com/breskos/gopher-deep/language"
)

// writeModel writes a Llama with random weights of 4 bits and returns its path.
func writeModel(t testing.TB, width, hidden, heads, keyHeads, blocks int) string {
	t.Helper()
	rng := rand.New(rand.NewPCG(3, 3))
	size := width / heads
	var tokens []string
	for b := range 256 {
		tokens = append(tokens, fmt.Sprintf("<0x%02X>", b))
	}
	tokens = append(tokens, "<s>", "</s>")
	kinds := make([]int64, len(tokens))
	for i := range kinds {
		kinds[i] = 6
	}
	kinds[256], kinds[257] = 3, 3
	values := map[string]any{
		"general.architecture": "llama", "general.name": "random", "llama.context_length": int64(2048), "llama.embedding_length": int64(width),
		"llama.block_count": int64(blocks), "llama.attention.head_count": int64(heads), "llama.attention.head_count_kv": int64(keyHeads),
		"llama.attention.layer_norm_rms_epsilon": 1e-5, "llama.rope.freq_base": 1e4, "llama.feed_forward_length": int64(hidden),
		"tokenizer.ggml.model": "llama", "tokenizer.ggml.tokens": tokens, "tokenizer.ggml.token_type": kinds,
		"tokenizer.ggml.scores": make([]float64, len(tokens)), "tokenizer.ggml.bos_token_id": int64(256), "tokenizer.ggml.eos_token_id": int64(257),
	}
	var entries []gguf.Entry
	add := func(name string, deviation float64, shape ...int) {
		n, kind := 1, gguf.Q4_0
		for _, d := range shape {
			n *= d
		}
		x := make([]float32, n)
		for i := range x {
			x[i] = float32(deviation * rng.NormFloat64())
		}
		if len(shape) == 1 {
			kind = gguf.F32
			for i := range x {
				x[i] += 1
			}
		}
		b, err := gguf.Encode(kind, x)
		if err != nil {
			t.Fatal(err)
		}
		entries = append(entries, gguf.Entry{Name: name, Type: kind, Shape: shape, Data: b})
	}
	add("token_embd.weight", 1, len(tokens), width)
	add("output_norm.weight", 0.1, width)
	add("output.weight", 0.05, len(tokens), width)
	for i := range blocks {
		b := fmt.Sprintf("blk.%d.", i)
		add(b+"attn_norm.weight", 0.1, width)
		add(b+"ffn_norm.weight", 0.1, width)
		add(b+"attn_q.weight", 0.02, heads*size, width)
		add(b+"attn_k.weight", 0.02, keyHeads*size, width)
		add(b+"attn_v.weight", 0.02, keyHeads*size, width)
		add(b+"attn_output.weight", 0.02, width, heads*size)
		add(b+"ffn_gate.weight", 0.02, hidden, width)
		add(b+"ffn_up.weight", 0.02, hidden, width)
		add(b+"ffn_down.weight", 0.02, width, hidden)
	}
	path := filepath.Join(t.TempDir(), "random.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := gguf.Write(f, values, entries); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return path
}

// A model on the card writes what it writes on the processor.
func TestLanguage(t *testing.T) {
	path := writeModel(t, 256, 704, 8, 2, 3)
	cpu, err := language.Load(path, language.Config{})
	if err != nil {
		t.Fatal(err)
	}
	gpu, err := language.Load(path, language.Config{Device: card(t)})
	if err != nil {
		t.Fatal(err)
	}
	o := language.Options{Tokens: 24, Greedy: true}
	want, err := cpu.NewSession().Generate(context.Background(), "ab", o)
	if err != nil {
		t.Fatal(err)
	}
	got, err := gpu.NewSession().Generate(context.Background(), "ab", o)
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("processor %q, card %q", want.Text, got.Text)
	if got.Tokens != want.Tokens {
		t.Errorf("%d tokens, want %d", got.Tokens, want.Tokens)
	}
	// With a memory of 8 bits, the keys stay on the processor and the weights on the card.
	small, err := language.Load(path, language.Config{Device: card(t), MemoryBits: 8})
	if err != nil {
		t.Fatal(err)
	}
	s := small.NewSession()
	if a, err := s.Generate(context.Background(), "ab", o); err != nil || a.Tokens != want.Tokens || s.Bytes() == 0 {
		t.Errorf("8 bits: %+v, %v, %d bytes", a, err, s.Bytes())
	}
}

// BenchmarkLanguage writes with a model of about 700 million weights of 4 bits, on the
// processor and on the card.
func BenchmarkLanguage(b *testing.B) {
	path := writeModel(b, 2048, 5632, 32, 4, 12)
	for _, where := range []string{"processor", "card"} {
		b.Run(where, func(b *testing.B) {
			cfg, prompt := language.Config{}, "a"
			if where == "card" {
				cfg.Device = card(b)
			}
			m, err := language.Load(path, cfg)
			if err != nil {
				b.Fatal(err)
			}
			o := language.Options{Tokens: 64, Greedy: true}
			if os.Getenv("READ") != "" {
				o.Tokens, prompt = 1, strings.Repeat("ab", 128)
			}
			// The first answer copies the weights to the card.
			if _, err := m.NewSession().Generate(context.Background(), "a", language.Options{Tokens: 1}); err != nil {
				b.Fatal(err)
			}
			b.ResetTimer()
			var tokens int
			start := time.Now()
			for range b.N {
				a, err := m.NewSession().Generate(context.Background(), prompt, o)
				if err != nil {
					b.Fatal(err)
				}
				tokens += a.Tokens + a.Read
			}
			b.ReportMetric(float64(tokens)/time.Since(start).Seconds(), "tokens/s")
		})
	}
}

// BenchmarkPacked runs products with packed weights of 4 bits for one row, in the shapes of a
// model with 2048 values per token, many in one batch.
func BenchmarkPacked(b *testing.B) {
	c := card(b)
	for _, shape := range [][2]int{{2048, 5632}, {5632, 2048}, {2048, 2048}, {2048, 256}} {
		in, out := shape[0], shape[1]
		w := kernels.NewBlocks(out, in, 4, 4)
		row := make([]float32, in)
		for o := range out {
			for i := range row {
				row[i] = float32(rand.NormFloat64())
			}
			w.SetRow(o, row)
		}
		words := w.Words()
		m := make([]device.Memory, 4)
		for i, n := range []int{out, in, len(words)} {
			m[i], _ = c.Alloc(n)
		}
		if err := c.Write(m[2], words); err != nil {
			b.Fatal(err)
		}
		y := make([]float32, out)
		b.Run(fmt.Sprintf("%dx%d", in, out), func(b *testing.B) {
			for range b.N {
				for range 64 {
					if err := c.Run(device.Call{Kernel: device.LinearBlocks, Memory: m, Ints: []int{1, in, out, 4}, Floats: []float32{w.Unit()}}); err != nil {
						b.Fatal(err)
					}
				}
				if err := c.Read([][]float32{y}, m[:1]); err != nil {
					b.Fatal(err)
				}
			}
			b.ReportMetric(64*float64(len(words)*4)*float64(b.N)/b.Elapsed().Seconds()/1e9, "GB/s")
		})
	}
}

// Kernels for language models refuse more workgroups than a card has.
func TestLanguageLimits(t *testing.T) {
	c := card(t)
	m := make([]device.Memory, 5)
	for i := range m {
		m[i], _ = c.Alloc(16)
	}
	for _, call := range []device.Call{
		{Kernel: device.LinearBlocks, Memory: m[:4], Ints: []int{4*maxGroups + 1, 32, 16, 4}, Floats: []float32{1}},
		{Kernel: device.RMSNorm, Memory: m[:3], Ints: []int{maxGroups + 1, 16}, Floats: []float32{1}},
		{Kernel: device.Attend, Memory: m, Ints: []int{maxGroups + 1, 1, 1, 16, 0, 1, 0}, Floats: []float32{1}},
	} {
		if err := c.Run(call); err == nil {
			t.Errorf("kernel %d ran", call.Kernel)
		}
	}
}

// Several sessions write on the card at the same time, computed together, and give what they
// give alone.
func TestLanguageTogether(t *testing.T) {
	path := writeModel(t, 256, 704, 8, 2, 3)
	m, err := language.Load(path, language.Config{Device: card(t)})
	if err != nil {
		t.Fatal(err)
	}
	o := language.Options{Tokens: 16, Greedy: true}
	prompts := []string{"ab", "xyz", "hello", "q"}
	want := make([]string, len(prompts))
	for i, p := range prompts {
		a, err := m.NewSession().Generate(context.Background(), p, o)
		if err != nil {
			t.Fatal(err)
		}
		want[i] = a.Text
	}
	got := make([]string, len(prompts))
	var wg sync.WaitGroup
	for i, p := range prompts {
		wg.Add(1)
		go func() {
			defer wg.Done()
			a, err := m.NewSession().Generate(context.Background(), p, o)
			if err != nil {
				t.Error(err)
			}
			got[i] = a.Text
		}()
	}
	wg.Wait()
	for i := range want {
		if got[i] != want[i] {
			t.Errorf("%q: %q together, %q alone", prompts[i], got[i], want[i])
		}
	}
}
