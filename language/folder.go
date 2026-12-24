package language

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"maps"
	"math"
	"os"
	"path/filepath"
	"regexp"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/gguf"
	"github.com/breskos/gopher-deep/internal/safetensors"
)

// folder is a model as Hugging Face stores it.
type folder struct {
	set   settings
	files []*safetensors.File
	in    map[string]*safetensors.File // by the name in the file
}

// rope tells how fast the values of a head turn from step to step.
type rope struct {
	Type     string   `json:"rope_type"`
	OldType  string   `json:"type"`
	Theta    *float64 `json:"rope_theta"`
	Factor   float64  `json:"factor"`
	Low      float64  `json:"low_freq_factor"`
	High     float64  `json:"high_freq_factor"`
	Original float64  `json:"original_max_position_embeddings"`
}

func (r *rope) scale(speeds []float64) error {
	kind := r.Type
	if kind == "" {
		kind = r.OldType
	}
	switch {
	case kind == "" || kind == "default":
	case kind == "linear" && r.Factor > 0:
		for i := range speeds {
			speeds[i] /= r.Factor
		}
	case kind == "llama3" && r.Factor > 0 && r.Low > 0 && r.High > r.Low && r.Original > 0:
		for i, s := range speeds {
			// The number of turns within the original context decides: few turns become
			// slower, many stay.
			turns := s * r.Original / (2 * math.Pi)
			keep := min(max((turns-r.Low)/(r.High-r.Low), 0), 1)
			speeds[i] = s * ((1-keep)/r.Factor + keep)
		}
	default:
		return fmt.Errorf("%w: scaling %q of the positions", ErrModel, kind)
	}
	return nil
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%w: %s: %v", ErrModel, path, err)
	}
	return nil
}

// numbers is a number or a list of them.
type numbers []int

func (n *numbers) UnmarshalJSON(b []byte) error {
	var one *int
	if err := json.Unmarshal(b, &one); err == nil {
		if one != nil {
			*n = numbers{*one}
		}
		return nil
	}
	return json.Unmarshal(b, (*[]int)(n))
}

func openFolder(path string, cfg Config) (source, error) {
	f := &folder{in: map[string]*safetensors.File{}}
	if err := f.open(path, cfg); err != nil {
		_ = f.close()
		return nil, err
	}
	return f, nil
}

func (f *folder) open(path string, cfg Config) error {
	var c struct {
		Type       string  `json:"model_type"`
		Width      int     `json:"hidden_size"`
		Blocks     int     `json:"num_hidden_layers"`
		Heads      int     `json:"num_attention_heads"`
		KeyHeads   int     `json:"num_key_value_heads"`
		Size       int     `json:"head_dim"`
		Context    int     `json:"max_position_embeddings"`
		Epsilon    float64 `json:"rms_norm_eps"`
		Theta      float64 `json:"rope_theta"`
		Scaling    *rope   `json:"rope_scaling"`
		Parameters *rope   `json:"rope_parameters"`
		Ends       numbers `json:"eos_token_id"`
	}
	if err := readJSON(filepath.Join(path, "config.json"), &c); err != nil {
		return err
	}
	f.set = settings{
		name: filepath.Base(path), architecture: c.Type, width: c.Width, blocks: c.Blocks, heads: c.Heads, keyHeads: c.KeyHeads, size: c.Size,
		context: c.Context, epsilon: c.Epsilon, apart: true, ends: c.Ends,
	}
	set := &f.set
	if set.keyHeads == 0 {
		set.keyHeads = set.heads
	}
	if set.size == 0 && set.heads > 0 {
		set.size = set.width / set.heads
	}
	if err := set.check(); err != nil {
		return err
	}
	if c.Theta == 0 {
		c.Theta = 10000
	}
	if c.Parameters != nil && c.Parameters.Theta != nil {
		c.Theta = *c.Parameters.Theta
	}
	set.speeds = grad.RotarySpeeds(set.size, c.Theta)
	for _, r := range []*rope{c.Scaling, c.Parameters} {
		if r != nil {
			if err := r.scale(set.speeds); err != nil {
				return err
			}
			break
		}
	}
	var texts struct {
		Template json.RawMessage `json:"chat_template"`
	}
	if err := readJSON(filepath.Join(path, "tokenizer_config.json"), &texts); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	set.template = string(texts.Template)
	if b, err := os.ReadFile(filepath.Join(path, "chat_template.jinja")); err == nil {
		set.template = string(b)
	}
	if set.words = cfg.Tokenizer; set.words == nil {
		var err error
		if set.words, err = data.ReadTokenizer(filepath.Join(path, "tokenizer.json")); err != nil {
			return err
		}
	}
	return f.weights(path)
}

func (f *folder) weights(path string) error {
	var index struct {
		Files map[string]string `json:"weight_map"`
	}
	names := []string{"model.safetensors"}
	switch err := readJSON(filepath.Join(path, "model.safetensors.index.json"), &index); {
	case err == nil:
		names = slices.Compact(slices.Sorted(maps.Values(index.Files)))
	case !errors.Is(err, fs.ErrNotExist):
		return err
	}
	for _, name := range names {
		if !filepath.IsLocal(name) {
			return fmt.Errorf("%w: file %q outside the folder", ErrModel, name)
		}
		s, err := safetensors.Open(filepath.Join(path, name))
		if err != nil {
			return err
		}
		f.files = append(f.files, s)
		for _, t := range s.Tensors() {
			f.in[t.Name] = s
		}
	}
	return nil
}

func (f *folder) describe() settings { return f.set }
func (f *folder) suggest(string) int { return 8 }

func (f *folder) close() error {
	var err error
	for _, s := range f.files {
		err = errors.Join(err, s.Close())
	}
	return err
}

var blockName = regexp.MustCompile(`^blk\.(\d+)\.(\w+)\.(weight|bias)$`)

var folderNames = map[string]string{
	"token_embd.weight": "model.embed_tokens.weight", "output_norm.weight": "model.norm.weight", "output.weight": "lm_head.weight",
	"attn_norm": "input_layernorm", "ffn_norm": "post_attention_layernorm", "attn_q": "self_attn.q_proj", "attn_k": "self_attn.k_proj",
	"attn_v": "self_attn.v_proj", "attn_output": "self_attn.o_proj", "attn_q_norm": "self_attn.q_norm", "attn_k_norm": "self_attn.k_norm",
	"ffn_gate": "mlp.gate_proj", "ffn_up": "mlp.up_proj", "ffn_down": "mlp.down_proj",
}

// find translates a name of GGUF.
func (f *folder) find(name string) (*safetensors.File, safetensors.Tensor, bool) {
	if m := blockName.FindStringSubmatch(name); m != nil {
		name = "model.layers." + m[1] + "." + folderNames[m[2]] + "." + m[3]
	} else {
		name = folderNames[name]
	}
	s, ok := f.in[name]
	if !ok {
		return nil, safetensors.Tensor{}, false
	}
	t, _ := s.Tensor(name)
	return s, t, true
}

func (f *folder) shape(name string) ([]int, int, bool) {
	_, t, ok := f.find(name)
	return t.Shape, 0, ok
}

func (f *folder) rows(name string, first, n int, buffer []byte) ([]byte, error) {
	s, t, _ := f.find(name)
	length := t.Shape[len(t.Shape)-1]
	return s.Bytes(t, first*length, n*length, buffer)
}

func (f *folder) decode(name string, b []byte, x []float32) error {
	_, t, _ := f.find(name)
	return t.Decode(x, b)
}

func (f *folder) groups(string, []byte, func(int, *gguf.Group)) {}
