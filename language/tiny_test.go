package language

import (
	"encoding/json"
	"fmt"
	"maps"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/internal/gguf"
	"github.com/breskos/gopher-deep/internal/safetensors"
)

// tiny is a small network with random weights, and a slow way to compute it that follows the
// description of Llama and Qwen step by step. Its weights are in the order of Hugging Face,
// where the values of a head that turn together are half a head apart.
type tiny struct {
	arch                                  string
	entries, width, heads, keyHeads, size int
	hidden, blocks                        int
	theta                                 float64
	x                                     map[string][]float32 // with the names of GGUF
	shapes                                map[string][]int
}

const epsilon = 1e-5

func newTiny(arch string) *tiny {
	n := &tiny{arch: arch, entries: len(tinyTokens()), width: 64, heads: 4, keyHeads: 2, size: 16, hidden: 96, blocks: 2, theta: 5000, x: map[string][]float32{}, shapes: map[string][]int{}}
	if arch == "qwen3" {
		n.size = 8
	}
	n.fill()
	return n
}

// fill creates the weights.
func (n *tiny) fill() {
	arch := n.arch
	rng := rand.New(rand.NewPCG(1, 7))
	add := func(name string, mean, deviation float64, shape ...int) {
		size := 1
		for _, d := range shape {
			size *= d
		}
		x := make([]float32, size)
		for i := range x {
			x[i] = float32(mean + deviation*rng.NormFloat64())
		}
		// Files with 8 bits hold these weights exactly: multiples of a power of two, with the
		// largest possible one in every group of 32.
		if step := math.Ldexp(1, int(math.Floor(math.Log2(deviation/40)))); len(shape) == 2 {
			for i, v := range x {
				x[i] = float32(step * min(max(math.Round(float64(v)/step), -127), 127))
				if i%32 == 5 {
					x[i] = float32(127 * step)
				}
			}
		}
		n.x[name], n.shapes[name] = x, shape
	}
	add("token_embd.weight", 0, 0.5, n.entries, n.width)
	add("output_norm.weight", 1, 0.2, n.width)
	if arch == "llama" {
		add("output.weight", 0, 0.1, n.entries, n.width)
	}
	for i := range n.blocks {
		b := fmt.Sprintf("blk.%d.", i)
		add(b+"attn_norm.weight", 1, 0.2, n.width)
		add(b+"ffn_norm.weight", 1, 0.2, n.width)
		add(b+"attn_q.weight", 0, 0.12, n.heads*n.size, n.width)
		add(b+"attn_k.weight", 0, 0.12, n.keyHeads*n.size, n.width)
		add(b+"attn_v.weight", 0, 0.12, n.keyHeads*n.size, n.width)
		add(b+"attn_output.weight", 0, 0.12, n.width, n.heads*n.size)
		add(b+"ffn_gate.weight", 0, 0.12, n.hidden, n.width)
		add(b+"ffn_up.weight", 0, 0.12, n.hidden, n.width)
		add(b+"ffn_down.weight", 0, 0.12, n.width, n.hidden)
		switch arch {
		case "qwen2":
			add(b+"attn_q.bias", 0, 0.2, n.heads*n.size)
			add(b+"attn_k.bias", 0, 0.2, n.keyHeads*n.size)
			add(b+"attn_v.bias", 0, 0.2, n.keyHeads*n.size)
		case "qwen3":
			add(b+"attn_q_norm.weight", 1, 0.2, n.size)
			add(b+"attn_k_norm.weight", 1, 0.2, n.size)
		}
	}
}

// tinyTokens is a byte-level vocabulary: all bytes, some pairs, and the special tokens.
func tinyTokens() []string {
	var out []string
	for b := range 256 {
		switch {
		case b >= '!' && b <= '~' || b >= 0xa1 && b <= 0xac || b >= 0xae:
			out = append(out, string(rune(b)))
		default:
			out = append(out, string(rune(256+len(slices.DeleteFunc(slices.Clone(out), func(s string) bool { return []rune(s)[0] < 256 })))))
		}
	}
	return append(out, "th", "he", "Ġt", "Ġth", "<|im_start|>", "<|im_end|>", "<pad>")
}

var tinyMerges = []string{"t h", "h e", "Ġ t", "Ġt h"}

func dot(a, b []float32) (sum float64) {
	for i, v := range a {
		sum += float64(v) * float64(b[i])
	}
	return sum
}

func (n *tiny) linear(name string, x []float32) []float32 {
	w := n.x[name+".weight"]
	y := make([]float32, len(w)/len(x))
	for i := range y {
		y[i] = float32(dot(w[i*len(x):(i+1)*len(x)], x))
		if b, ok := n.x[name+".bias"]; ok {
			y[i] += b[i]
		}
	}
	return y
}

func (n *tiny) norm(name string, x []float32) []float32 {
	gain, ok := n.x[name+".weight"]
	if !ok {
		return x
	}
	y, size := make([]float32, len(x)), math.Sqrt(dot(x, x)/float64(len(x))+epsilon)
	for i, v := range x {
		y[i] = float32(float64(v) / size * float64(gain[i]))
	}
	return y
}

func (n *tiny) turn(x []float32, step int) []float32 {
	y, half := make([]float32, len(x)), len(x)/2
	for i := range half {
		sin, cos := math.Sincos(float64(step) * math.Pow(n.theta, -float64(i)/float64(half)))
		a, b := float64(x[i]), float64(x[i+half])
		y[i], y[i+half] = float32(a*cos-b*sin), float32(a*sin+b*cos)
	}
	return y
}

// scores returns the scores after every token.
func (n *tiny) scores(tokens []int) [][]float32 {
	x := make([][]float32, len(tokens))
	for i, token := range tokens {
		x[i] = slices.Clone(n.x["token_embd.weight"][token*n.width : (token+1)*n.width])
	}
	add := func(a, b []float32) {
		for i, v := range b {
			a[i] += v
		}
	}
	for block := range n.blocks {
		b := fmt.Sprintf("blk.%d.", block)
		q, k, v := make([][]float32, len(x)), make([][]float32, len(x)), make([][]float32, len(x))
		for i := range x {
			h := n.norm(b+"attn_norm", x[i])
			q[i], k[i], v[i] = n.linear(b+"attn_q", h), n.linear(b+"attn_k", h), n.linear(b+"attn_v", h)
		}
		for i := range x {
			var all []float32
			for h := range n.heads {
				from := h / (n.heads / n.keyHeads) * n.size
				qh := n.turn(n.norm(b+"attn_q_norm", q[i][h*n.size:(h+1)*n.size]), i)
				weights, sum := make([]float64, i+1), 0.0
				for j := range weights {
					kh := n.turn(n.norm(b+"attn_k_norm", k[j][from:from+n.size]), j)
					weights[j] = math.Exp(dot(qh, kh) / math.Sqrt(float64(n.size)))
					sum += weights[j]
				}
				y := make([]float32, n.size)
				for j, w := range weights {
					for d := range y {
						y[d] += float32(w/sum) * v[j][from+d]
					}
				}
				all = append(all, y...)
			}
			add(x[i], n.linear(b+"attn_output", all))
		}
		for i := range x {
			h := n.norm(b+"ffn_norm", x[i])
			g, u := n.linear(b+"ffn_gate", h), n.linear(b+"ffn_up", h)
			for d, v := range g {
				u[d] *= float32(float64(v) / (1 + math.Exp(-float64(v))))
			}
			add(x[i], n.linear(b+"ffn_down", u))
		}
	}
	out := "output"
	if n.x["output.weight"] == nil {
		out = "token_embd"
	}
	for i := range x {
		x[i] = n.linear(out, n.norm("output_norm", x[i]))
	}
	return x
}

// neighbors changes the order of rows [heads·size, …] so that values that turn together
// become neighbors, as GGUF files of Llama have them.
func (n *tiny) neighbors(x []float32) []float32 {
	rows := n.heads * n.size
	for len(x)%rows != 0 || len(x)/rows != n.width && len(x) != rows {
		rows = n.keyHeads * n.size
		break
	}
	y, length := make([]float32, len(x)), len(x)/rows
	for i := range rows {
		k := i % n.size
		to := i - k + k%(n.size/2)*2 + k/(n.size/2)
		copy(y[to*length:(to+1)*length], x[i*length:(i+1)*length])
	}
	return y
}

func (n *tiny) settings() map[string]any {
	key := func(s string) string { return n.arch + "." + s }
	kinds := make([]int64, n.entries)
	for i := range kinds {
		kinds[i] = 1
		if i >= n.entries-3 {
			kinds[i] = 3
		}
	}
	return map[string]any{
		"general.architecture": n.arch, "general.name": "tiny", key("context_length"): int64(200), key("embedding_length"): int64(n.width),
		key("block_count"): int64(n.blocks), key("attention.head_count"): int64(n.heads), key("attention.head_count_kv"): int64(n.keyHeads),
		key("attention.key_length"): int64(n.size), key("attention.layer_norm_rms_epsilon"): epsilon, key("rope.freq_base"): n.theta,
		"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "smollm", "tokenizer.ggml.tokens": tinyTokens(), "tokenizer.ggml.merges": tinyMerges,
		"tokenizer.ggml.token_type": kinds, "tokenizer.ggml.eos_token_id": int64(n.entries - 2), "tokenizer.ggml.padding_token_id": int64(n.entries - 1),
		"tokenizer.chat_template": "{{'<|im_start|>' + message['role']}}",
	}
}

// writeGGUF writes the network in a type and returns the path.
func (n *tiny) writeGGUF(t testing.TB, typ gguf.Type, values map[string]any) string {
	t.Helper()
	var entries []gguf.Entry
	for _, name := range slices.Sorted(maps.Keys(n.x)) {
		x, kind := n.x[name], typ
		if n.arch == "llama" && (strings.Contains(name, "attn_q") || strings.Contains(name, "attn_k")) {
			x = n.neighbors(x)
		}
		if len(n.shapes[name]) == 1 {
			kind = gguf.F32
		}
		b, err := gguf.Encode(kind, x)
		if err != nil {
			t.Fatal(err)
		}
		entries = append(entries, gguf.Entry{Name: name, Type: kind, Shape: n.shapes[name], Data: b})
	}
	path := filepath.Join(t.TempDir(), "tiny.gguf")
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

// writeFolder writes the network like Hugging Face, in two files if split is set.
func (n *tiny) writeFolder(t *testing.T, split bool, change func(config map[string]any)) string {
	t.Helper()
	dir := t.TempDir()
	config := map[string]any{
		"model_type": n.arch, "hidden_size": n.width, "num_hidden_layers": n.blocks, "num_attention_heads": n.heads, "num_key_value_heads": n.keyHeads,
		"head_dim": n.size, "max_position_embeddings": 200, "rms_norm_eps": epsilon, "rope_theta": n.theta, "eos_token_id": []int{n.entries - 2},
	}
	if change != nil {
		change(config)
	}
	vocab, added := map[string]int{}, []any{}
	for i, token := range tinyTokens() {
		vocab[token] = i
		if i >= n.entries-3 {
			added = append(added, map[string]any{"id": i, "content": token, "special": true})
		}
	}
	files := map[string]any{
		"config.json": config, "tokenizer_config.json": map[string]any{"chat_template": "<|im_start|>"},
		"tokenizer.json": map[string]any{
			"model": map[string]any{"type": "BPE", "vocab": vocab, "merges": tinyMerges}, "added_tokens": added,
			"pre_tokenizer": map[string]any{"type": "Sequence", "pretokenizers": []any{map[string]any{"type": "Digits", "individual_digits": true}, map[string]any{"type": "ByteLevel", "add_prefix_space": false}}},
		},
	}
	names := []string{"model.safetensors"}
	if split {
		names = []string{"a.safetensors", "b.safetensors"}
	}
	parts, where := make([][]safetensors.Entry, len(names)), map[string]string{}
	for i, name := range slices.Sorted(maps.Keys(n.x)) {
		to := folderNames[name]
		if m := blockName.FindStringSubmatch(name); m != nil {
			to = "model.layers." + m[1] + "." + folderNames[m[2]] + "." + m[3]
		}
		k := i % len(names)
		parts[k], where[to] = append(parts[k], safetensors.Entry{Name: to, Shape: n.shapes[name], Data: n.x[name]}), names[k]
	}
	if split {
		files["model.safetensors.index.json"] = map[string]any{"weight_map": where}
	}
	for name, v := range files {
		writeJSON(t, filepath.Join(dir, name), v)
	}
	for i, name := range names {
		f, err := os.Create(filepath.Join(dir, name))
		if err != nil {
			t.Fatal(err)
		}
		if err := safetensors.Write(f, nil, parts[i]); err != nil {
			t.Fatal(err)
		}
		if err := f.Close(); err != nil {
			t.Fatal(err)
		}
	}
	return dir
}

func writeJSON(t *testing.T, path string, v any) {
	t.Helper()
	b, err := json.Marshal(v)
	if err != nil {
		t.Fatal(err)
	}
	if err := os.WriteFile(path, b, 0o600); err != nil {
		t.Fatal(err)
	}
}

func open(t *testing.T, path string, cfg Config) *Model {
	t.Helper()
	m, err := Open(path, cfg)
	if err != nil {
		t.Fatal(err)
	}
	return m
}

// tinyModel is a loaded model with random weights.
func tinyModel(t *testing.T) *Model {
	t.Helper()
	n := newTiny("llama")
	return open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{})
}
