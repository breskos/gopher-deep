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
	experts, used                         int // zero without experts
	window                                int // Gemma 3: the window of the first block
	theta                                 float64
	x                                     map[string][]float32 // with the names of GGUF
	shapes                                map[string][]int
}

const epsilon = 1e-5

func newTiny(arch string) *tiny {
	n := &tiny{arch: arch, entries: len(tinyTokens()), width: 64, heads: 4, keyHeads: 2, size: 16, hidden: 96, blocks: 2, theta: 5000, x: map[string][]float32{}, shapes: map[string][]int{}}
	if arch == "qwen3" || arch == "qwen3moe" {
		n.size = 8
	}
	if arch == "gemma3" {
		n.window = 5
	}
	if arch == "smollm3" {
		n.blocks = 4 // the fourth does not turn
	}
	if strings.HasSuffix(arch, "moe") || arch == "mixtral" {
		n.experts, n.used, n.hidden = 5, 2, 32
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
	if n.gguf() == "llama" {
		add("output.weight", 0, 0.1, n.entries, n.width)
	}
	for i := range n.blocks {
		b := fmt.Sprintf("blk.%d.", i)
		if arch != "olmo2" {
			add(b+"attn_norm.weight", 1, 0.2, n.width)
			add(b+"ffn_norm.weight", 1, 0.2, n.width)
		}
		add(b+"attn_q.weight", 0, 0.12, n.heads*n.size, n.width)
		add(b+"attn_k.weight", 0, 0.12, n.keyHeads*n.size, n.width)
		add(b+"attn_v.weight", 0, 0.12, n.keyHeads*n.size, n.width)
		add(b+"attn_output.weight", 0, 0.12, n.width, n.heads*n.size)
		if n.experts == 0 {
			add(b+"ffn_gate.weight", 0, 0.12, n.hidden, n.width)
			add(b+"ffn_up.weight", 0, 0.12, n.hidden, n.width)
			add(b+"ffn_down.weight", 0, 0.12, n.width, n.hidden)
		} else {
			add(b+"ffn_gate_inp.weight", 0, 1, n.experts, n.width)
			for e := range n.experts {
				add(expertName(i, "ffn_gate", e), 0, 0.12, n.hidden, n.width)
				add(expertName(i, "ffn_up", e), 0, 0.12, n.hidden, n.width)
				add(expertName(i, "ffn_down", e), 0, 0.12, n.width, n.hidden)
			}
		}
		if arch == "qwen2moe" {
			add(b+"ffn_gate_shexp.weight", 0, 0.12, n.hidden, n.width)
			add(b+"ffn_up_shexp.weight", 0, 0.12, n.hidden, n.width)
			add(b+"ffn_down_shexp.weight", 0, 0.12, n.width, n.hidden)
			add(b+"ffn_gate_inp_shexp.weight", 0, 0.3, n.width)
		}
		switch arch {
		case "qwen2", "qwen2moe":
			add(b+"attn_q.bias", 0, 0.2, n.heads*n.size)
			add(b+"attn_k.bias", 0, 0.2, n.keyHeads*n.size)
			add(b+"attn_v.bias", 0, 0.2, n.keyHeads*n.size)
		case "olmo2":
			add(b+"post_attention_norm.weight", 1, 0.2, n.width)
			add(b+"post_ffw_norm.weight", 1, 0.2, n.width)
			add(b+"attn_q_norm.weight", 1, 0.2, n.heads*n.size)
			add(b+"attn_k_norm.weight", 1, 0.2, n.keyHeads*n.size)
		case "gemma3":
			add(b+"post_attention_norm.weight", 1, 0.2, n.width)
			add(b+"post_ffw_norm.weight", 1, 0.2, n.width)
			fallthrough
		case "qwen3", "qwen3moe":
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

func (n *tiny) turn(x []float32, step int, theta float64) []float32 {
	y, half := make([]float32, len(x)), len(x)/2
	for i := range half {
		sin, cos := math.Sincos(float64(step) * math.Pow(theta, -float64(i)/float64(half)))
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
		grow := map[string]float64{"gemma3": math.Sqrt(float64(n.width)), "granite": granite.grow}[n.arch]
		if grow != 0 {
			for d := range x[i] {
				x[i][d] *= float32(grow)
			}
		}
	}
	residual, scale := 1.0, 1/math.Sqrt(float64(n.size))
	if n.arch == "granite" {
		residual, scale = granite.residual, granite.scale
	}
	add := func(a, b []float32) {
		for i, v := range b {
			a[i] += float32(residual) * v
		}
	}
	for block := range n.blocks {
		b := fmt.Sprintf("blk.%d.", block)
		q, k, v := make([][]float32, len(x)), make([][]float32, len(x)), make([][]float32, len(x))
		for i := range x {
			h := n.norm(b+"attn_norm", x[i])
			q[i], k[i], v[i] = n.linear(b+"attn_q", h), n.linear(b+"attn_k", h), n.linear(b+"attn_v", h)
			if n.arch == "olmo2" { // over all heads at once
				q[i], k[i] = n.norm(b+"attn_q_norm", q[i]), n.norm(b+"attn_k_norm", k[i])
			}
		}
		qkNorm := func(name string, x []float32) []float32 {
			if n.arch == "olmo2" {
				return x
			}
			return n.norm(name, x)
		}
		turn := func(x []float32, step int, theta float64) []float32 {
			if n.arch == "smollm3" && (block+1)%4 == 0 {
				return x
			}
			return n.turn(x, step, theta)
		}
		// In Gemma 3, the first block sees a window and turns at another speed.
		first, theta := func(int) int { return 0 }, n.theta
		if n.window > 0 && block == 0 {
			first, theta = func(i int) int { return max(0, i-n.window+1) }, 10000
		}
		for i := range x {
			var all []float32
			for h := range n.heads {
				from := h / (n.heads / n.keyHeads) * n.size
				qh := turn(qkNorm(b+"attn_q_norm", q[i][h*n.size:(h+1)*n.size]), i, theta)
				weights, sum := make([]float64, i+1), 0.0
				for j := first(i); j <= i; j++ {
					kh := turn(qkNorm(b+"attn_k_norm", k[j][from:from+n.size]), j, theta)
					weights[j] = math.Exp(dot(qh, kh) * scale)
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
			add(x[i], n.norm(b+"post_attention_norm", n.linear(b+"attn_output", all)))
		}
		for i := range x {
			h := n.norm(b+"ffn_norm", x[i])
			if n.experts > 0 {
				add(x[i], n.mixture(block, h))
				continue
			}
			add(x[i], n.norm(b+"post_ffw_norm", n.dense(b+"ffn_gate", b+"ffn_up", b+"ffn_down", h)))
		}
	}
	out := "output"
	if n.x["output.weight"] == nil {
		out = "token_embd"
	}
	for i := range x {
		x[i] = n.linear(out, n.norm("output_norm", x[i]))
		if n.arch == "granite" {
			for d := range x[i] {
				x[i][d] /= float32(granite.divide)
			}
		}
	}
	return x
}

// granite are the factors of the tiny Granite.
var granite = struct{ grow, residual, scale, divide float64 }{3, 0.4, 0.2, 2.5}

// dense computes a dense part with a gate.
func (n *tiny) dense(gate, up, down string, h []float32) []float32 {
	g, u := n.linear(gate, h), n.linear(up, h)
	for d, v := range g {
		x := float64(v)
		if n.arch == "gemma3" {
			u[d] *= float32(x / 2 * (1 + math.Tanh(math.Sqrt(2/math.Pi)*(x+0.044715*x*x*x))))
			continue
		}
		u[d] *= float32(x / (1 + math.Exp(-x)))
	}
	return n.linear(down, u)
}

// mixture computes the experts of a block: the router chooses n.used of them, as Mixtral
// and Qwen describe it.
func (n *tiny) mixture(block int, h []float32) []float32 {
	b := fmt.Sprintf("blk.%d.", block)
	logits := n.linear(b+"ffn_gate_inp", h)
	top := slices.Max(logits)
	probs, sum := make([]float64, len(logits)), 0.0
	for e, v := range logits {
		probs[e] = math.Exp(float64(v - top))
		sum += probs[e]
	}
	order := make([]int, len(probs))
	for e := range order {
		order[e] = e
		probs[e] /= sum
	}
	slices.SortStableFunc(order, func(a, b int) int {
		switch {
		case probs[a] > probs[b]:
			return -1
		case probs[a] < probs[b]:
			return 1
		}
		return 0
	})
	chosen, total := order[:n.used], 0.0
	for _, e := range chosen {
		total += probs[e]
	}
	if n.arch == "qwen2moe" {
		total = 1 // without normalizing
	}
	y := make([]float32, n.width)
	for _, e := range chosen {
		name := func(kind string) string { return strings.TrimSuffix(expertName(block, kind, e), ".weight") }
		part := n.dense(name("ffn_gate"), name("ffn_up"), name("ffn_down"), h)
		for d, v := range part {
			y[d] += float32(probs[e]/total) * v
		}
	}
	if gain, ok := n.x[b+"ffn_gate_inp_shexp.weight"]; ok {
		gate := 1 / (1 + math.Exp(-dot(gain, h)))
		for d, v := range n.dense(b+"ffn_gate_shexp", b+"ffn_up_shexp", b+"ffn_down_shexp", h) {
			y[d] += float32(gate) * v
		}
	}
	return y
}

// files returns the tensors as files have them. Phi 3 keeps the queries, keys and values in
// one tensor, and the gate and the up layer in another.
func (n *tiny) files() (map[string][]float32, map[string][]int) {
	all, shapes := maps.Clone(n.x), maps.Clone(n.shapes)
	if n.arch != "phi3" {
		return all, shapes
	}
	join := func(to string, from ...string) {
		var x []float32
		rows, length := 0, shapes[from[0]][1]
		for _, name := range from {
			x, rows = append(x, all[name]...), rows+shapes[name][0]
			delete(all, name)
			delete(shapes, name)
		}
		all[to], shapes[to] = x, []int{rows, length}
	}
	for i := range n.blocks {
		b := fmt.Sprintf("blk.%d.", i)
		join(b+"attn_qkv.weight", b+"attn_q.weight", b+"attn_k.weight", b+"attn_v.weight")
		join(b+"ffn_up.weight", b+"ffn_gate.weight", b+"ffn_up.weight")
	}
	return all, shapes
}

// gguf returns the architecture in GGUF files, where Mixtral is Llama with experts.
func (n *tiny) gguf() string {
	if n.arch == "mixtral" {
		return "llama"
	}
	return n.arch
}

// folderType returns the architecture in config.json of Hugging Face.
func (n *tiny) folderType() string {
	if n.arch == "gemma3" {
		return "gemma3_text"
	}
	return strings.ReplaceAll(n.arch, "moe", "_moe")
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
	key := func(s string) string { return n.gguf() + "." + s }
	kinds := make([]int64, n.entries)
	for i := range kinds {
		kinds[i] = 1
		if i >= n.entries-3 {
			kinds[i] = 3
		}
	}
	values := map[string]any{
		"general.architecture": n.gguf(), "general.name": "tiny", key("context_length"): int64(200), key("embedding_length"): int64(n.width),
		key("block_count"): int64(n.blocks), key("attention.head_count"): int64(n.heads), key("attention.head_count_kv"): int64(n.keyHeads),
		key("attention.key_length"): int64(n.size), key("attention.layer_norm_rms_epsilon"): epsilon, key("rope.freq_base"): n.theta,
		"tokenizer.ggml.model": "gpt2", "tokenizer.ggml.pre": "smollm", "tokenizer.ggml.tokens": tinyTokens(), "tokenizer.ggml.merges": tinyMerges,
		"tokenizer.ggml.token_type": kinds, "tokenizer.ggml.eos_token_id": int64(n.entries - 2), "tokenizer.ggml.padding_token_id": int64(n.entries - 1),
		"tokenizer.chat_template": "{{'<|im_start|>' + message['role']}}",
	}
	if n.experts > 0 {
		values[key("expert_count")], values[key("expert_used_count")] = int64(n.experts), int64(n.used)
	}
	if n.arch == "granite" {
		values[key("embedding_scale")], values[key("residual_scale")] = granite.grow, granite.residual
		values[key("attention.scale")], values[key("logit_scale")] = granite.scale, granite.divide
	}
	if n.window > 0 {
		values[key("attention.sliding_window")], values[key("attention.sliding_window_pattern")] = int64(n.window), int64(2)
	}
	return values
}

// writeGGUF writes the network in a type and returns the path.
func (n *tiny) writeGGUF(t testing.TB, typ gguf.Type, values map[string]any) string {
	t.Helper()
	var entries []gguf.Entry
	all, shapes := n.files()
	for _, name := range slices.Sorted(maps.Keys(all)) {
		// The experts of a block are one tensor [experts, out, in].
		if block, kind, e, ok := part(name); ok {
			to := "blk." + block + "." + kind + "_exps.weight"
			all[to] = append(all[to], all[name]...)
			shapes[to] = append([]int{e + 1}, shapes[name]...)
			delete(all, name)
		}
	}
	for _, name := range slices.Sorted(maps.Keys(all)) {
		x, kind := all[name], typ
		if permuted[n.gguf()] && (strings.Contains(name, "attn_q") || strings.Contains(name, "attn_k")) && !strings.Contains(name, "_norm") {
			x = n.neighbors(x)
		}
		if len(shapes[name]) == 1 || strings.Contains(name, "ffn_gate_inp") { // the router keeps its precision
			kind = gguf.F32
		}
		b, err := gguf.Encode(kind, x)
		if err != nil {
			t.Fatal(err)
		}
		entries = append(entries, gguf.Entry{Name: name, Type: kind, Shape: shapes[name], Data: b})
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
		"model_type": n.folderType(), "hidden_size": n.width, "num_hidden_layers": n.blocks, "num_attention_heads": n.heads, "num_key_value_heads": n.keyHeads,
		"head_dim": n.size, "max_position_embeddings": 200, "rms_norm_eps": epsilon, "rope_theta": n.theta, "eos_token_id": []int{n.entries - 2},
	}
	if n.window > 0 {
		config["sliding_window"], config["layer_types"] = n.window, []string{"sliding_attention", "full_attention"}
	}
	if n.experts > 0 {
		config["num_experts_per_tok"] = n.used
		if n.arch == "mixtral" {
			config["num_local_experts"] = n.experts
		} else {
			config["num_experts"] = n.experts
		}
	}
	if n.arch == "granite" {
		config["embedding_multiplier"], config["residual_multiplier"] = granite.grow, granite.residual
		config["attention_multiplier"], config["logits_scaling"] = granite.scale, granite.divide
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
	all, shapes := n.files()
	for i, name := range slices.Sorted(maps.Keys(all)) {
		to, shape := folderNames[name], shapes[name]
		if m := blockName.FindStringSubmatch(name); m != nil {
			to = "model.layers." + m[1] + "." + folderNames[m[2]] + "." + m[3]
			if m[2] == "ffn_gate_inp" && n.arch == "mixtral" {
				to = "model.layers." + m[1] + ".block_sparse_moe.gate.weight"
			}
			if m[2] == "ffn_gate_inp_shexp" {
				shape = []int{1, n.width}
			}
			if m[2] == "ffn_up" && n.arch == "phi3" {
				to = "model.layers." + m[1] + ".mlp.gate_up_proj.weight"
			}
			if n.arch == "gemma3" && gemmaNames[m[2]] != "" {
				to = "model.layers." + m[1] + "." + gemmaNames[m[2]] + ".weight"
			}
			if n.arch == "olmo2" && olmoNames[m[2]] != "" && olmoNames[m[2]] != "none" {
				to = "model.layers." + m[1] + "." + olmoNames[m[2]] + ".weight"
			}
		}
		if block, kind, e, ok := part(name); ok {
			to = fmt.Sprintf("model.layers.%s.mlp.experts.%d.%s.weight", block, e, expertNames[kind][0])
			if n.arch == "mixtral" {
				to = fmt.Sprintf("model.layers.%s.block_sparse_moe.experts.%d.%s.weight", block, e, expertNames[kind][1])
			}
		}
		k, x := i%len(names), all[name]
		if n.arch == "gemma3" && strings.HasSuffix(name, "norm.weight") { // Gemma stores the gains without the 1
			x = slices.Clone(x)
			for d := range x {
				x[d]--
			}
		}
		parts[k], where[to] = append(parts[k], safetensors.Entry{Name: to, Shape: shape, Data: x}), names[k]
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

func open(t testing.TB, path string, cfg Config) *Model {
	t.Helper()
	m, err := Load(path, cfg)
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
