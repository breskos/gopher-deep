package language

import (
	"fmt"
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
		epsilon: s.Float(key("attention.layer_norm_rms_epsilon"), 0), apart: arch != "llama", template: s.Text("tokenizer.chat_template"),
	}
	set := &s.set
	if s.Int(key("expert_count"), 0) > 0 {
		return fmt.Errorf("%w: a model with experts", ErrModel)
	}
	if heads > 0 {
		set.size = s.Int(key("attention.key_length"), set.width/heads)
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
}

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
		start = cfg.Splitting == data.SplitLlama3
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

func (s *ggufSource) shape(name string) ([]int, int, bool) {
	t, ok := s.Tensor(name)
	if !ok {
		return nil, 0, false
	}
	return t.Shape, t.Type.Bits(), true
}

func (s *ggufSource) suggest(name string) int {
	if t, _ := s.Tensor(name); t.Type == gguf.Q2_K || t.Type == gguf.Q3_K {
		return 4
	}
	return 8
}

func (s *ggufSource) rows(name string, first, n int, buffer []byte) ([]byte, error) {
	t, _ := s.Tensor(name)
	return s.Bytes(t, first, n, buffer)
}

func (s *ggufSource) decode(name string, b []byte, x []float32) error {
	t, _ := s.Tensor(name)
	t.Type.Decode(x, b)
	return nil
}

func (s *ggufSource) groups(name string, b []byte, f func(int, *gguf.Group)) {
	t, _ := s.Tensor(name)
	t.Type.Groups(b, f)
}
