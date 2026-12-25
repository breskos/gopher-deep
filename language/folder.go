package language

import (
	"cmp"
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
	"strings"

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
		return fmt.Errorf("%w: %s: %w", ErrModel, path, err)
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
		Type       string   `json:"model_type"`
		Width      int      `json:"hidden_size"`
		Blocks     int      `json:"num_hidden_layers"`
		Heads      int      `json:"num_attention_heads"`
		KeyHeads   int      `json:"num_key_value_heads"`
		Size       int      `json:"head_dim"`
		Context    int      `json:"max_position_embeddings"`
		Epsilon    float64  `json:"rms_norm_eps"`
		Theta      float64  `json:"rope_theta"`
		Scaling    *rope    `json:"rope_scaling"`
		Parameters *rope    `json:"rope_parameters"`
		Ends       numbers  `json:"eos_token_id"`
		Experts    int      `json:"num_experts"`
		Local      int      `json:"num_local_experts"`
		Used       int      `json:"num_experts_per_tok"`
		NormTop    *bool    `json:"norm_topk_prob"`
		Sparse     int      `json:"decoder_sparse_step"`
		Dense      []int    `json:"mlp_only_layers"`
		Window     int      `json:"sliding_window"`
		Pattern    int      `json:"sliding_window_pattern"`
		Layers     []string `json:"layer_types"`
		LocalBase  float64  `json:"rope_local_base_freq"`
		Scalar     float64  `json:"query_pre_attn_scalar"`
		AttnCap    *float64 `json:"attn_logit_softcapping"`
		Grow       float64  `json:"embedding_multiplier"`
		Residual   float64  `json:"residual_multiplier"`
		Attention  float64  `json:"attention_multiplier"`
		Divide     float64  `json:"logits_scaling"`
		Turning    []int    `json:"no_rope_layers"`
		Interval   int      `json:"no_rope_layer_interval"`
		FinalCap   *float64 `json:"final_logit_softcapping"`
	}
	if err := readJSON(filepath.Join(path, "config.json"), &c); err != nil {
		return err
	}
	f.set = settings{
		name: filepath.Base(path), architecture: c.Type, width: c.Width, blocks: c.Blocks, heads: c.Heads, keyHeads: c.KeyHeads, size: c.Size,
		context: c.Context, epsilon: c.Epsilon, apart: true, ends: c.Ends,
	}
	set := &f.set
	// Sentence Transformers describe how the tokens are joined in a folder of their own.
	var pool struct {
		CLS  bool `json:"pooling_mode_cls_token"`
		Mean bool `json:"pooling_mode_mean_tokens"`
		Last bool `json:"pooling_mode_lasttoken"`
	}
	if readJSON(filepath.Join(path, "1_Pooling", "config.json"), &pool) == nil {
		set.pooling = map[bool]string{pool.CLS: "first", pool.Mean: "mean", pool.Last: "last"}[true]
	}
	set.architecture = strings.ReplaceAll(set.architecture, "_moe", "moe")
	set.limit(c.Window)
	if set.architecture == "gemma3_text" {
		if err := gemma(set, c.Window, c.Pattern, c.Layers, c.LocalBase, c.Scalar, c.AttnCap, c.FinalCap); err != nil {
			return err
		}
	}
	switch set.architecture {
	case "granite":
		set.grow, set.residual, set.scale, set.divide = c.Grow, c.Residual, c.Attention, c.Divide
	case "smollm3":
		set.still = stillEvery(set.blocks, cmp.Or(c.Interval, 4))
		if len(c.Turning) == set.blocks {
			for i, turn := range c.Turning {
				set.still[i] = turn == 0
			}
		}
	case "olmo2":
		set.after = true
	}
	set.count, set.used = max(c.Experts, c.Local), c.Used
	set.normTop = set.architecture != "qwen2moe"
	if c.NormTop != nil {
		set.normTop = *c.NormTop
	}
	if set.count > 0 && (c.Sparse > 1 || len(c.Dense) > 0) {
		return fmt.Errorf("%w: experts in only some blocks", ErrModel)
	}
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
		Start    json.RawMessage `json:"bos_token"`
	}
	if err := readJSON(filepath.Join(path, "tokenizer_config.json"), &texts); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return err
	}
	set.template, set.bosName = string(texts.Template), tokenName(texts.Start)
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

// gemma sets what Gemma 3 needs.
func gemma(set *settings, window, pattern int, layers []string, local, scalar float64, caps ...*float64) error {
	for _, c := range caps {
		if c != nil && *c != 0 {
			return fmt.Errorf("%w: scores that are capped (Gemma 2)", ErrModel)
		}
	}
	set.architecture, set.gemma, set.slide, set.localBase, set.shift = "gemma3", true, window, local, 1
	if set.localBase == 0 {
		set.localBase = 10000
	}
	if pattern == 0 {
		pattern = 6
	}
	for i := range set.blocks {
		if layers != nil {
			set.windowed = append(set.windowed, i < len(layers) && layers[i] == "sliding_attention")
		} else {
			set.windowed = append(set.windowed, (i+1)%pattern != 0)
		}
	}
	if scalar > 0 {
		set.scale = 1 / math.Sqrt(scalar)
	}
	return nil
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
	"ffn_gate_inp": "mlp.gate", "ffn_gate_shexp": "mlp.shared_expert.gate_proj", "ffn_up_shexp": "mlp.shared_expert.up_proj",
	"ffn_down_shexp": "mlp.shared_expert.down_proj", "ffn_gate_inp_shexp": "mlp.shared_expert_gate",
	"attn_qkv": "self_attn.qkv_proj",
}

// gemmaNames are the names of the norms of Gemma, where post_attention_layernorm follows
// attention instead of coming before the dense part.
var gemmaNames = map[string]string{"ffn_norm": "pre_feedforward_layernorm", "post_attention_norm": "post_attention_layernorm", "post_ffw_norm": "post_feedforward_layernorm"}

// olmoNames are the names of the norms of OLMo 2, which follow attention and the dense part.
// The norms before the parts do not exist there.
var olmoNames = map[string]string{"post_attention_norm": "post_attention_layernorm", "post_ffw_norm": "post_feedforward_layernorm", "attn_norm": "none", "ffn_norm": "none"}

// expertNames are the names of the layers of experts in Qwen and in Mixtral.
var expertNames = map[string][2]string{"ffn_gate": {"gate_proj", "w1"}, "ffn_up": {"up_proj", "w3"}, "ffn_down": {"down_proj", "w2"}}

// find translates a name of GGUF.
func (f *folder) find(name string) (*safetensors.File, safetensors.Tensor, bool) {
	var names []string
	if block, kind, e, ok := part(name); ok {
		at := "model.layers." + block
		names = []string{fmt.Sprintf("%s.mlp.experts.%d.%s.weight", at, e, expertNames[kind][0]),
			fmt.Sprintf("%s.block_sparse_moe.experts.%d.%s.weight", at, e, expertNames[kind][1])}
	} else if m := blockName.FindStringSubmatch(name); m != nil {
		kind := folderNames[m[2]]
		if f.set.gemma && gemmaNames[m[2]] != "" {
			kind = gemmaNames[m[2]]
		}
		if f.set.after && olmoNames[m[2]] != "" {
			kind = olmoNames[m[2]]
		}
		names = []string{"model.layers." + m[1] + "." + kind + "." + m[3]}
		switch m[2] {
		case "ffn_gate_inp":
			names = append(names, "model.layers."+m[1]+".block_sparse_moe.gate."+m[3])
		case "ffn_up": // Phi 3
			names = append(names, "model.layers."+m[1]+".mlp.gate_up_proj."+m[3])
		}
	} else {
		names = []string{folderNames[name]}
	}
	for _, name := range names {
		if s, ok := f.in[name]; ok {
			t, _ := s.Tensor(name)
			return s, t, true
		}
	}
	return nil, safetensors.Tensor{}, false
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

// tokenName reads the name of a token in tokenizer_config.json: a text, or an object with
// the text in content.
func tokenName(raw json.RawMessage) string {
	var name string
	if json.Unmarshal(raw, &name) == nil {
		return name
	}
	var object struct {
		Content string `json:"content"`
	}
	_ = json.Unmarshal(raw, &object)
	return object.Content
}
