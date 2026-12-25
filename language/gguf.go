package language

import (
	"fmt"
	"math"
	"path/filepath"
	"slices"
	"strings"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/gguf"
)

type ggufSource struct {
	*gguf.File
	set settings
}

func openGGUF(path string, cfg Config) (source, error) {
	f, err := gguf.Open(path)
	if err != nil {
		return nil, err
	}
	s := &ggufSource{File: f}
	if err := s.read(cfg); err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	if s.set.name == "" {
		s.set.name = strings.TrimSuffix(filepath.Base(path), filepath.Ext(path))
	}
	return s, nil
}

func (s *ggufSource) describe() settings { return s.set }
func (s *ggufSource) close() error       { return s.Close() }

func (s *ggufSource) read(cfg Config) error {
	arch := s.Text("general.architecture")
	key := func(name string) string { return arch + "." + name }
	heads := s.Int(key("attention.head_count"), 0)
	s.set = settings{
		name: s.Text("general.name"), architecture: arch, width: s.Int(key("embedding_length"), 0), blocks: s.Int(key("block_count"), 0),
		heads: heads, keyHeads: s.Int(key("attention.head_count_kv"), heads), context: s.Int(key("context_length"), 0),
		epsilon: s.Float(key("attention.layer_norm_rms_epsilon"), 0), apart: !permuted[arch], template: s.Text("tokenizer.chat_template"),
	}
	set := &s.set
	switch arch {
	case "granite":
		set.grow, set.residual, set.scale, set.divide = s.Float(key("embedding_scale"), 0), s.Float(key("residual_scale"), 0), s.Float(key("attention.scale"), 0), s.Float(key("logit_scale"), 0)
	case "smollm3":
		set.still = stillEvery(set.blocks, 4)
	case "olmo2":
		set.after = true
	}
	// As llama.cpp numbers them.
	set.pooling = map[int]string{1: "mean", 2: "first", 3: "last"}[s.Int(key("pooling_type"), 0)]
	set.count, set.used = s.Int(key("expert_count"), 0), s.Int(key("expert_used_count"), 0)
	set.normTop = s.Bool(key("expert_weights_norm"), arch != "qwen2moe")
	if heads > 0 {
		set.size = s.Int(key("attention.key_length"), set.width/heads)
	}
	if _, ok := s.Tensor("rope_factors_long.weight"); ok {
		return fmt.Errorf("%w: the positions of long texts (longrope)", ErrModel)
	}
	set.limit(s.Int(key("attention.sliding_window"), 0))
	if arch == "gemma3" {
		// Every sixth block sees everything, the others a window, as llama.cpp computes it.
		set.gemma, set.slide, set.localBase = true, s.Int(key("attention.sliding_window"), 0), 10000
		pattern := s.Int(key("attention.sliding_window_pattern"), 6)
		for i := range set.blocks {
			set.windowed = append(set.windowed, pattern > 0 && (i+1)%pattern != 0)
		}
		if set.width == 5376 && heads > 0 { // the scale of Gemma 3 27B
			set.scale = 1 / math.Sqrt(float64(set.width/heads))
		}
	}
	if err := set.check(); err != nil {
		return err
	}
	if n := s.Int(key("rope.dimension_count"), set.size); n != set.size {
		return fmt.Errorf("%w: only %d of %d values of a head turn", ErrModel, n, set.size)
	}
	set.speeds = grad.RotarySpeeds(set.size, s.Float(key("rope.freq_base"), 10000))
	switch kind := s.Text(key("rope.scaling.type")); kind {
	case "", "none":
	case "linear":
		for i := range set.speeds {
			set.speeds[i] /= s.Float(key("rope.scaling.factor"), 1)
		}
	default:
		return fmt.Errorf("%w: scaling %q of the positions", ErrModel, kind)
	}
	if t, ok := s.Tensor("rope_freqs.weight"); ok {
		factors := make([]float32, set.size/2)
		if _, n := t.Rows(); n != len(factors) {
			return fmt.Errorf("%w: %d factors for the positions", ErrModel, n)
		}
		if err := one(s, t.Name, factors); err != nil {
			return err
		}
		for i, f := range factors {
			set.speeds[i] /= float64(f)
		}
	}
	if id := s.Int("tokenizer.ggml.bos_token_id", -1); id >= 0 {
		set.bos = []int{id}
	}
	for _, name := range []string{"eos", "eot", "eom"} {
		if id := s.Int("tokenizer.ggml."+name+"_token_id", -1); id >= 0 {
			set.ends = append(set.ends, id)
		}
	}
	var err error
	if set.words = cfg.Tokenizer; set.words == nil {
		set.words, err = s.tokenizer()
	}
	return err
}

// ways are the names that GGUF has for the ways of dividing texts into words.
var ways = map[string]data.Splitting{
	"gpt-2": data.SplitGPT2, "phi-2": data.SplitGPT2, "smollm": data.SplitSmolLM, "qwen2": data.SplitQwen, "deepseek-r1-qwen": data.SplitQwen,
	"llama3": data.SplitLlama3, "llama-v3": data.SplitLlama3, "llama-bpe": data.SplitLlama3, "falcon3": data.SplitLlama3,
	// OLMo 2 and SmolLM3: divided like Llama 3, but without a token at the start.
	"dbrx": data.SplitLlama3, "smaug-bpe": data.SplitLlama3,
	// Granite: every digit alone, then like GPT-2.
	"refact": data.SplitSmolLM,
}

// startWays put a token before every text unless the file says otherwise.
var startWays = map[string]bool{"llama3": true, "llama-v3": true, "llama-bpe": true, "falcon3": true}

// The kinds of tokens.
const (
	controlToken = 3
	userToken    = 4
)

func (s *ggufSource) tokenizer() (*data.Vocabulary, error) {
	key := func(name string) string { return "tokenizer.ggml." + name }
	cfg := data.TokenizerConfig{Tokens: s.Texts(key("tokens")), Merges: s.Texts(key("merges")), Padding: s.Int(key("padding_token_id"), 0)}
	start := false
	switch kind, way := s.Text(key("model")), s.Text(key("pre")); kind {
	case "llama":
		cfg.Splitting, start = data.SplitSpaces, true
		cfg.NoSpace = !s.Bool(key("add_space_prefix"), true)
		for _, v := range s.Floats(key("scores")) {
			cfg.Scores = append(cfg.Scores, float32(v))
		}
	case "gpt2":
		var ok bool
		if cfg.Splitting, ok = ways[way]; !ok {
			return nil, fmt.Errorf("%w: the tokenizer divides words in the way of %q; set Config.Tokenizer to the tokenizer.json of the model", ErrModel, way)
		}
		start = startWays[way]
	default:
		return nil, fmt.Errorf("%w: tokenizer %q", ErrModel, kind)
	}
	for i, kind := range s.Ints(key("token_type")) {
		switch kind {
		case controlToken:
			cfg.Special = append(cfg.Special, i)
		case userToken:
			cfg.Whole = append(cfg.Whole, i)
		}
	}
	if s.Bool(key("add_bos_token"), start) {
		if id := s.Int(key("bos_token_id"), -1); id >= 0 {
			cfg.Before = []int{id}
			if !slices.Contains(cfg.Special, id) {
				cfg.Special = append(cfg.Special, id)
			}
		}
	}
	return data.NewTokenizer(cfg)
}

// tensor finds a tensor. The weights of an expert are part of the tensor of all experts
// [experts, out, in]; first is the row where they begin.
func (s *ggufSource) tensor(name string) (t gguf.Tensor, first int, shape []int, ok bool) {
	block, kind, e, expert := part(name)
	if !expert {
		t, ok = s.Tensor(name)
		return t, 0, t.Shape, ok
	}
	t, ok = s.Tensor("blk." + block + "." + kind + "_exps.weight")
	if !ok || len(t.Shape) != 3 || e >= t.Shape[0] {
		return t, 0, nil, false
	}
	return t, e * t.Shape[1], t.Shape[1:], true
}

func (s *ggufSource) shape(name string) ([]int, int, bool) {
	t, _, shape, ok := s.tensor(name)
	if !ok {
		return nil, 0, false
	}
	return shape, t.Type.Bits(), true
}

func (s *ggufSource) suggest(name string) int {
	if t, _, _, _ := s.tensor(name); t.Type == gguf.Q2_K || t.Type == gguf.Q3_K {
		return 4
	}
	return 8
}

func (s *ggufSource) rows(name string, first, n int, buffer []byte) ([]byte, error) {
	t, start, _, _ := s.tensor(name)
	return s.Bytes(t, start+first, n, buffer)
}

func (s *ggufSource) decode(name string, b []byte, x []float32) error {
	t, _, _, _ := s.tensor(name)
	t.Type.Decode(x, b)
	return nil
}

func (s *ggufSource) groups(name string, b []byte, f func(int, *gguf.Group)) {
	t, _, _, _ := s.tensor(name)
	t.Type.Groups(b, f)
}
