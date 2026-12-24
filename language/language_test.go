package language

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/internal/gguf"
)

// distance is the error of the scores, compared with their own spread.
func distance(got, want []float32) float64 {
	var wrong, all float64
	for i, v := range want {
		wrong += math.Pow(float64(v-got[i]), 2)
		all += float64(v) * float64(v)
	}
	return math.Sqrt(wrong / all)
}

// Every architecture and kind of file must agree with the slow network, however the text is
// divided into portions. In models with experts, a tiny difference can change the choice of
// an expert where two are almost as good; a few tokens may differ more there.
func TestScores(t *testing.T) {
	ctx := context.Background()
	tokens := make([]int, 150)
	rng := rand.New(rand.NewPCG(3, 3))
	for i := range tokens {
		tokens[i] = rng.IntN(256)
	}
	for _, arch := range []string{"llama", "qwen2", "qwen3", "phi3", "gemma3", "mixtral", "qwen2moe", "qwen3moe", "granite", "smollm3", "olmo2"} {
		n := newTiny(arch)
		want := n.scores(tokens)
		for _, c := range []struct {
			name  string
			path  string
			cfg   Config
			limit float64
		}{
			{"exact", n.writeGGUF(t, gguf.F32, n.settings()), Config{}, 0.045},
			{"Q8", n.writeGGUF(t, gguf.Q8_0, n.settings()), Config{Workers: 1}, 0.045},
			{"Q4", n.writeGGUF(t, gguf.Q4_0, n.settings()), Config{}, 0.5},
			{"exact to 4 bits", n.writeGGUF(t, gguf.F16, n.settings()), Config{Bits: 4}, 0.5},
			{"folder", n.writeFolder(t, false, nil), Config{}, 0.045},
			{"two files", n.writeFolder(t, true, nil), Config{Workers: 3}, 0.045},
		} {
			m := open(t, c.path, c.cfg)
			s, errs := m.NewSession(), make([]float64, len(tokens))
			for from, size := 0, 131; from < len(tokens); from, size = from+size, 1+rng.IntN(5) {
				part := tokens[from:min(from+size, len(tokens))]
				last, err := s.read(ctx, part, func(i int, scores []float32) { errs[from+i] = max(errs[from+i], distance(scores, want[from+i])) })
				if err != nil {
					t.Fatal(err)
				}
				at := from + len(part) - 1
				errs[at] = max(errs[at], distance(last, want[at]))
			}
			worst, over, allowed := slices.Max(errs), 0, 0
			for _, e := range errs {
				if e > c.limit {
					over++
				}
			}
			if n.experts > 0 {
				allowed = len(tokens) / 10
			}
			t.Logf("%s, %s: error %.4f, %d tokens above %.3f, %v", arch, c.name, worst, over, c.limit, m)
			if over > allowed {
				t.Errorf("%s, %s: error %.4f, %d tokens above %.3f", arch, c.name, worst, over, c.limit)
			}
			// Only the last scores, after going back.
			s.cut(7)
			last, err := s.read(ctx, tokens[7:], nil)
			if err != nil || distance(last, want[149]) > c.limit && n.experts == 0 {
				t.Errorf("%s, %s: after going back: %v", arch, c.name, err)
			}
			if s.Len() != 150 || s.Bytes() < 150*2*2*2*m.size*4 {
				t.Errorf("%d tokens in %d bytes", s.Len(), s.Bytes())
			}
		}
	}
}

func TestPerplexity(t *testing.T) {
	n := newTiny("llama")
	m := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{Context: 40})
	text := strings.Repeat("a line, then the next one! ", 6)
	tokens := m.Vocabulary().EncodeSpecial(text)
	// The same with the slow network: windows of 40 tokens that overlap by half.
	var sum, count float64
	for from := 0; ; from += 20 {
		part := tokens[from:min(from+40, len(tokens))]
		scores := n.scores(part)
		for i := range len(part) - 1 {
			if from == 0 || i+1 >= 20 {
				sum, count = sum-logProbability(scores[i], part[i+1]), count+1
			}
		}
		if from+40 >= len(tokens) {
			break
		}
	}
	got, err := m.Perplexity(context.Background(), text)
	if want := math.Exp(sum / count); err != nil || math.Abs(got-want) > 0.03*want || int(count) != len(tokens)-1 {
		t.Errorf("%v, want %v; %v tokens of %d; %v", got, want, count, len(tokens), err)
	}
	if _, err := m.Perplexity(context.Background(), "a"); err == nil {
		t.Error("a single token: no error")
	}
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	if _, err := m.Perplexity(ctx, text); !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
}

func TestOpenMistakes(t *testing.T) {
	n := newTiny("llama")
	for name, c := range map[string]struct {
		change func(v map[string]any)
		cfg    Config
		want   string
	}{
		"architecture": {func(v map[string]any) { v["general.architecture"] = "mamba" }, Config{}, `architecture "mamba"`},
		"heads":        {func(v map[string]any) { v["llama.attention.head_count_kv"] = int64(3) }, Config{}, "3 of keys"},
		"experts":      {func(v map[string]any) { v["llama.expert_count"] = int64(3) }, Config{}, "experts"},
		"turning":      {func(v map[string]any) { v["llama.rope.dimension_count"] = int64(4) }, Config{}, "4 of 16"},
		"scaling":      {func(v map[string]any) { v["llama.rope.scaling.type"] = "yarn" }, Config{}, "yarn"},
		"width":        {func(v map[string]any) { v["llama.embedding_length"] = int64(32) }, Config{}, "shape"},
		"norm":         {func(v map[string]any) { v["llama.attention.key_length"] = int64(8) }, Config{}, "attn_q"},
		"splitting":    {func(v map[string]any) { v["tokenizer.ggml.pre"] = "other" }, Config{}, `"other"`},
		"tokenizer":    {func(v map[string]any) { v["tokenizer.ggml.model"] = "bert" }, Config{}, `"bert"`},
		"scores":       {func(v map[string]any) { v["tokenizer.ggml.model"] = "llama" }, Config{}, "scores"},
		"long":         {func(v map[string]any) {}, Config{Context: 300}, "at most 200"},
		"bits":         {func(v map[string]any) {}, Config{Bits: 5}, "5 bits"},
		"more tokens":  {func(v map[string]any) { v["tokenizer.ggml.tokens"] = append(tinyTokens(), "more") }, Config{}, "embedding"},
		"many blocks":  {func(v map[string]any) { v["llama.block_count"] = int64(3) }, Config{}, "blk.2.ffn_up"},
	} {
		v := n.settings()
		c.change(v)
		if _, err := Load(n.writeGGUF(t, gguf.F32, v), c.cfg); err == nil || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", name, err)
		}
	}
	for name, change := range map[string]func(n *tiny){
		"nan":           func(n *tiny) { n.x["blk.1.attn_v.weight"][5] = float32(math.NaN()) },
		"infinite":      func(n *tiny) { n.x["output.weight"][5] = float32(math.Inf(1)) },
		"no norm":       func(n *tiny) { delete(n.x, "output_norm.weight") },
		"no first norm": func(n *tiny) { delete(n.x, "blk.0.attn_norm.weight") },
		"speeds":        func(n *tiny) { n.x["rope_freqs.weight"], n.shapes["rope_freqs.weight"] = make([]float32, 3), []int{3} },
	} {
		n := newTiny("llama")
		change(n)
		if _, err := Load(n.writeGGUF(t, gguf.F32, n.settings()), Config{}); !errors.Is(err, ErrModel) {
			t.Errorf("%s: %v", name, err)
		}
	}
	for name, c := range map[string]struct {
		change func(n *tiny, v map[string]any)
		want   string
	}{
		"too many used": {func(_ *tiny, v map[string]any) { v["qwen3moe.expert_used_count"] = int64(6) }, "6 of 5 experts"},
		"none used":     {func(_ *tiny, v map[string]any) { v["qwen3moe.expert_used_count"] = int64(0) }, "0 of 5 experts"},
		"one less":      {func(_ *tiny, v map[string]any) { v["qwen3moe.expert_count"] = int64(6) }, "blk.0.ffn_gate_inp.weight has shape [5 64], not [6 64]"},
		"no router":     {func(n *tiny, _ map[string]any) { delete(n.x, "blk.1.ffn_gate_inp.weight") }, "blk.1.ffn_gate_inp"},
		"no experts": {func(n *tiny, _ map[string]any) {
			for e := range 5 {
				delete(n.x, expertName(1, "ffn_up", e))
			}
		}, "no blk.1.ffn_up.e0"},
	} {
		n := newTiny("qwen3moe")
		v := n.settings()
		c.change(n, v)
		if _, err := Load(n.writeGGUF(t, gguf.F32, v), Config{}); !errors.Is(err, ErrModel) || !strings.Contains(err.Error(), c.want) {
			t.Errorf("%s: %v", name, err)
		}
	}
	for name, change := range map[string]func(c map[string]any){
		"some blocks": func(c map[string]any) { c["mlp_only_layers"] = []int{1} },
		"every other": func(c map[string]any) { c["decoder_sparse_step"] = 2 },
	} {
		if _, err := Load(newTiny("qwen3moe").writeFolder(t, false, change), Config{}); !errors.Is(err, ErrModel) || !strings.Contains(err.Error(), "some blocks") {
			t.Errorf("%s: %v", name, err)
		}
	}
	n = newTiny("qwen3")
	delete(n.x, "blk.1.attn_k_norm.weight")
	if _, err := Load(n.writeGGUF(t, gguf.F32, n.settings()), Config{}); !errors.Is(err, ErrModel) {
		t.Error(err)
	}
	for _, path := range []string{"missing.gguf", "missing"} {
		if _, err := Load(path, Config{}); err == nil {
			t.Errorf("%s: no error", path)
		}
	}
}

func TestSpeeds(t *testing.T) {
	n := newTiny("llama")
	usual := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{}).speeds
	half := func(speeds []float64) bool {
		for i, s := range speeds {
			if math.Abs(s*2-usual[i]) > 1e-9 {
				return false
			}
		}
		return len(speeds) == len(usual)
	}
	v := n.settings()
	v["llama.rope.scaling.type"], v["llama.rope.scaling.factor"] = "linear", 2.0
	if m := open(t, n.writeGGUF(t, gguf.F32, v), Config{}); !half(m.speeds) {
		t.Errorf("linear: %v", m.speeds)
	}
	n.x["rope_freqs.weight"], n.shapes["rope_freqs.weight"] = slices.Repeat([]float32{2}, 8), []int{8}
	if m := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{}); !half(m.speeds) {
		t.Errorf("factors: %v", m.speeds)
	}
	delete(n.x, "rope_freqs.weight")
	for name, key := range map[string]string{"rope_scaling": "type", "rope_parameters": "rope_type"} {
		m := open(t, n.writeFolder(t, false, func(c map[string]any) {
			delete(c, "rope_theta")
			c[name] = map[string]any{key: "linear", "factor": 2, "rope_theta": n.theta}
			if name == "rope_scaling" {
				c["rope_theta"] = n.theta
			}
		}), Config{})
		if !half(m.speeds) {
			t.Errorf("%s: %v", name, m.speeds)
		}
	}
	// Llama 3 changes only slow turns: with a head of 8 values and the numbers of Llama 3.1,
	// the first two stay.
	r := rope{Type: "llama3", Factor: 8, Low: 1, High: 4, Original: 8192}
	speeds := []float64{1, 0.01, 0.002, 0.0001}
	if err := r.scale(speeds); err != nil {
		t.Fatal(err)
	}
	// 0.002·8192/2π = 2.6076 turns, so (2.6076-1)/3 = 0.5359 of the speed is kept.
	want := []float64{1, 0.01, 0.002 * ((1-0.53587)/8 + 0.53587), 0.0001 / 8}
	for i, s := range speeds {
		if math.Abs(s-want[i]) > 1e-7 {
			t.Errorf("speed %d is %v, want %v", i, s, want[i])
		}
	}
	if err := (&rope{Type: "yarn"}).scale(nil); !errors.Is(err, ErrModel) {
		t.Error(err)
	}
}

func TestPhi3(t *testing.T) {
	n := newTiny("phi3")
	v := n.settings()
	v["phi3.attention.sliding_window"] = int64(50)
	if m := open(t, n.writeGGUF(t, gguf.F32, v), Config{}); m.Info().Context != 50 {
		t.Errorf("context %d, want the window of 50", m.Info().Context)
	}
	if m := open(t, n.writeFolder(t, false, func(c map[string]any) { c["sliding_window"] = 60 }), Config{}); m.Info().Context != 60 {
		t.Errorf("context %d, want the window of 60", m.Info().Context)
	}
	long := newTiny("phi3")
	long.x["rope_factors_long.weight"], long.shapes["rope_factors_long.weight"] = slices.Repeat([]float32{1}, 8), []int{8}
	if _, err := Load(long.writeGGUF(t, gguf.F32, long.settings()), Config{}); !errors.Is(err, ErrModel) || !strings.Contains(err.Error(), "longrope") {
		t.Error(err)
	}
	// An ffn_up with an odd number of rows cannot be split.
	odd := newTiny("phi3")
	odd.x["blk.1.ffn_gate.weight"] = odd.x["blk.1.ffn_gate.weight"][:95*64]
	odd.shapes["blk.1.ffn_gate.weight"] = []int{95, 64}
	if _, err := Load(odd.writeGGUF(t, gguf.F32, odd.settings()), Config{}); !errors.Is(err, ErrModel) {
		t.Error(err)
	}
	f := fused{newTiny("phi3").source(t)}
	if _, err := f.rows("blk.0.attn_k.weight", 30, 4, nil); !errors.Is(err, ErrModel) {
		t.Errorf("rows beyond the keys: %v", err)
	}
	if shape, _, ok := f.shape("blk.0.attn_k.weight"); !ok || !slices.Equal(shape, []int{32, 64}) {
		t.Errorf("keys %v", shape)
	}
}

// source opens the network in a GGUF file without loading it.
func (n *tiny) source(t *testing.T) source {
	t.Helper()
	s, err := openGGUF(n.writeGGUF(t, gguf.F32, n.settings()), Config{Workers: 1})
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = s.close() })
	return s
}

func TestGemma(t *testing.T) {
	ctx := context.Background()
	n := newTiny("gemma3")
	tokens := []int{5, 80, 120, 7, 9, 33, 200, 41, 12, 90}
	want := n.scores(tokens)
	// The pattern instead of the list of layers.
	m := open(t, n.writeFolder(t, false, func(c map[string]any) {
		delete(c, "layer_types")
		c["sliding_window_pattern"] = 2
	}), Config{})
	last, err := m.NewSession().read(ctx, tokens, nil)
	if err != nil || distance(last, want[len(tokens)-1]) > 0.045 {
		t.Errorf("pattern: %v", err)
	}
	if m.blocks[0].window != 5 || m.blocks[1].window != 0 {
		t.Errorf("windows %d and %d", m.blocks[0].window, m.blocks[1].window)
	}
	m = open(t, n.writeFolder(t, false, func(c map[string]any) { c["query_pre_attn_scalar"] = 64 }), Config{})
	if m.scale != 0.125 {
		t.Errorf("scale %v", m.scale)
	}
	for _, key := range []string{"attn_logit_softcapping", "final_logit_softcapping"} {
		_, err := Load(n.writeFolder(t, false, func(c map[string]any) { c[key] = 30.0 }), Config{})
		if !errors.Is(err, ErrModel) || !strings.Contains(err.Error(), "Gemma 2") {
			t.Errorf("%s: %v", key, err)
		}
	}
	// Without a window size, the blocks see everything.
	v := n.settings()
	delete(v, "gemma3.attention.sliding_window_pattern")
	v["gemma3.embedding_length"] = int64(64)
	if m := open(t, n.writeGGUF(t, gguf.F32, v), Config{}); m.blocks[1].window != 5 || m.grow != 8 {
		t.Errorf("the usual pattern of 6: window %d, growth %v", m.blocks[1].window, m.grow)
	}
}
