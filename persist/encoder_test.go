package persist

import (
	"bufio"
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"io"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

var (
	encoderDir = flag.String("encoder", "", "folder of the model multilingual-e5-small")
	reference  = flag.String("reference", "", "testdata/reference of gopher-embed")
)

// TestRealEncoder compares a real model with the vectors that its original
// software computes.
func TestRealEncoder(t *testing.T) {
	if *encoderDir == "" || *reference == "" {
		t.Skip("needs -encoder and -reference")
	}
	n, err := LoadTextEncoder(*encoderDir, TextEncoderConfig{Steps: 64})
	if err != nil {
		t.Fatal(err)
	}
	unpack := func(path string) []byte {
		f, err := os.Open(filepath.Join(*reference, path))
		if err != nil {
			t.Fatal(err)
		}
		defer func() { _ = f.Close() }()
		z, err := gzip.NewReader(f)
		if err != nil {
			t.Fatal(err)
		}
		b, err := io.ReadAll(z)
		if err != nil {
			t.Fatal(err)
		}
		return b
	}
	var meta struct {
		IDs []string `json:"ids"`
		Dim int      `json:"dim"`
	}
	b, err := os.ReadFile(filepath.Join(*reference, "embed/multilingual-e5-small/meta.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &meta); err != nil {
		t.Fatal(err)
	}
	vectors := unpack("embed/multilingual-e5-small/vectors.f32.gz")
	tokens := map[string][]int{}
	lines := bufio.NewScanner(bytes.NewReader(unpack("tokenize/multilingual-e5-small.jsonl.gz")))
	lines.Buffer(nil, 1<<20)
	for lines.Scan() {
		var line struct {
			ID  string `json:"id"`
			IDs []int  `json:"ids"`
		}
		if err := json.Unmarshal(lines.Bytes(), &line); err != nil {
			t.Fatal(err)
		}
		tokens[line.ID] = line.IDs
	}
	// The same numbers must come out of the texts.
	words, err := data.ReadTokenizer(filepath.Join(*encoderDir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	corpus, err := os.Open(filepath.Join(*reference, "../de/corpus.jsonl"))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = corpus.Close() }()
	encoded := 0
	for lines := bufio.NewScanner(corpus); lines.Scan(); {
		var line struct {
			ID, Text, Hex string // Hex holds texts that are not valid UTF-8
			Repeat        int
		}
		if err := json.Unmarshal(lines.Bytes(), &line); err != nil {
			t.Fatal(err)
		}
		want, ok := tokens[line.ID]
		if !ok {
			continue
		}
		raw, err := hex.DecodeString(line.Hex)
		if err != nil {
			t.Fatal(err)
		}
		if got := words.Encode(strings.Repeat(line.Text+string(raw), max(line.Repeat, 1))); !slices.Equal(got, want) {
			t.Errorf("%s: %d tokens, want %d: %.80s", line.ID, len(got), len(want), fmt.Sprint(got))
		}
		encoded++
	}
	t.Logf("%d texts give the same tokens", encoded)
	if encoded < 30 {
		t.Errorf("only %d texts have tokens", encoded)
	}
	compared := 0
	var worst float64
	for i, id := range meta.IDs {
		ids := tokens[id]
		if len(ids) == 0 || len(ids) > 64 {
			continue
		}
		// The vectors belong to the texts without spaces at the end, the tokens to
		// the complete ones. 6 is the token of a single space.
		if n := len(ids); strings.HasPrefix(id, "ws-") && ids[n-2] == 6 {
			ids = append(ids[:n-2:n-2], ids[n-1])
		}
		x, err := tensor.New(64)
		if err != nil {
			t.Fatal(err)
		}
		for k := range x.Data() {
			x.Data()[k] = 1 // padding
			if k < len(ids) {
				x.Data()[k] = float32(ids[k])
			}
		}
		y, err := n.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		var length float64
		for _, v := range y {
			length += float64(v) * float64(v)
		}
		length = math.Sqrt(length)
		var differs float64
		for k, v := range y {
			want := math.Float32frombits(binary.LittleEndian.Uint32(vectors[4*(i*meta.Dim+k):]))
			differs = max(differs, math.Abs(float64(v)/length-float64(want)))
		}
		if differs > 1e-5 {
			t.Errorf("%s: difference %.1e", id, differs)
		}
		worst = max(worst, differs)
		compared++
	}
	t.Logf("%d texts, largest difference %.1e", compared, worst)
	if compared < 30 {
		t.Errorf("only %d texts compared", compared)
	}
}

// writeEncoder creates a tiny model as the Hugging Face hub stores it.
func writeEncoder(t *testing.T, kind, prefix string, kinds bool, change map[string]any) (dir string, table map[string][]float32) {
	t.Helper()
	const entries, width, hidden, positions = 11, 4, 6, 9
	dir, table = t.TempDir(), map[string][]float32{}
	rng := rand.New(rand.NewPCG(1, 9))
	var all []safetensors.Entry
	add := func(name string, shape ...int) {
		n := 1
		for _, d := range shape {
			n *= d
		}
		v := make([]float32, n)
		for i := range v {
			v[i] = float32(rng.NormFloat64())
		}
		table[name] = v
		all = append(all, safetensors.Entry{Name: prefix + name, Shape: shape, Data: v})
	}
	add("embeddings.word_embeddings.weight", entries, width)
	add("embeddings.position_embeddings.weight", positions, width)
	if kinds {
		add("embeddings.token_type_embeddings.weight", 2, width)
	}
	norm := func(name string) { add(name+".weight", width); add(name+".bias", width) }
	dense := func(name string, out, in int) { add(name+".weight", out, in); add(name+".bias", out) }
	norm("embeddings.LayerNorm")
	for i := range 2 {
		p := fmt.Sprintf("encoder.layer.%d.", i)
		for _, part := range []string{"self.query", "self.key", "self.value", "output.dense"} {
			dense(p+"attention."+part, width, width)
		}
		norm(p + "attention.output.LayerNorm")
		dense(p+"intermediate.dense", hidden, width)
		dense(p+"output.dense", width, hidden)
		norm(p + "output.LayerNorm")
	}
	var b bytes.Buffer
	if err := safetensors.Write(&b, nil, all); err != nil {
		t.Fatal(err)
	}
	config := map[string]any{"model_type": kind, "vocab_size": entries, "hidden_size": width, "intermediate_size": hidden, "num_hidden_layers": 2,
		"num_attention_heads": 2, "max_position_embeddings": positions, "layer_norm_eps": 1e-12, "hidden_act": "gelu", "pad_token_id": 1}
	for k, v := range change {
		config[k] = v
	}
	js, err := json.Marshal(config)
	if err != nil {
		t.Fatal(err)
	}
	for name, content := range map[string][]byte{"config.json": js, "model.safetensors": b.Bytes()} {
		if err := os.WriteFile(filepath.Join(dir, name), content, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	return dir, table
}

// slowEncoder computes the vector of a text as BERT is described, with loops.
func slowEncoder(w map[string][]float32, tokens []int, first int, kinds bool, onlyFirst bool) []float64 {
	const width, heads = 4, 2
	n := len(tokens)
	x := make([][]float64, n)
	norm := func(x []float64, name string) []float64 {
		var mean, variance float64
		for _, v := range x {
			mean += v / width
		}
		for _, v := range x {
			variance += (v - mean) * (v - mean) / width
		}
		out := make([]float64, width)
		for i, v := range x {
			out[i] = (v-mean)/math.Sqrt(variance+1e-12)*float64(w[name+".weight"][i]) + float64(w[name+".bias"][i])
		}
		return out
	}
	dense := func(x []float64, name string) []float64 {
		out := make([]float64, len(w[name+".bias"]))
		for i := range out {
			out[i] = float64(w[name+".bias"][i])
			for k, v := range x {
				out[i] += v * float64(w[name+".weight"][i*len(x)+k])
			}
		}
		return out
	}
	for i, token := range tokens {
		x[i] = make([]float64, width)
		for k := range width {
			x[i][k] = float64(w["embeddings.word_embeddings.weight"][token*width+k]) + float64(w["embeddings.position_embeddings.weight"][(first+i)*width+k])
			if kinds {
				x[i][k] += float64(w["embeddings.token_type_embeddings.weight"][k])
			}
		}
		x[i] = norm(x[i], "embeddings.LayerNorm")
	}
	for block := range 2 {
		p := fmt.Sprintf("encoder.layer.%d.", block)
		var q, k, v [][]float64
		for _, row := range x {
			q, k, v = append(q, dense(row, p+"attention.self.query")), append(k, dense(row, p+"attention.self.key")), append(v, dense(row, p+"attention.self.value"))
		}
		for i, row := range x {
			look := make([]float64, width)
			for h := 0; h < width; h += width / heads {
				scores, sum := make([]float64, n), 0.0
				for j := range n {
					var s float64
					for c := h; c < h+width/heads; c++ {
						s += q[i][c] * k[j][c]
					}
					scores[j] = math.Exp(s / math.Sqrt(width/heads))
					sum += scores[j]
				}
				for j := range n {
					for c := h; c < h+width/heads; c++ {
						look[c] += scores[j] / sum * v[j][c]
					}
				}
			}
			look = dense(look, p+"attention.output.dense")
			for c := range look {
				look[c] += row[c]
			}
			look = norm(look, p+"attention.output.LayerNorm")
			inner := dense(look, p+"intermediate.dense")
			for c, v := range inner {
				inner[c] = v * 0.5 * (1 + math.Erf(v/math.Sqrt2))
			}
			inner = dense(inner, p+"output.dense")
			for c := range inner {
				inner[c] += look[c]
			}
			x[i] = norm(inner, p+"output.LayerNorm")
		}
	}
	if onlyFirst {
		return x[0]
	}
	out := make([]float64, width)
	for _, row := range x {
		for c, v := range row {
			out[c] += v / float64(n)
		}
	}
	return out
}

func TestTextEncoder(t *testing.T) {
	for _, c := range []struct {
		kind, prefix string
		kinds, first bool
		skip         int
	}{{"bert", "", true, false, 0}, {"bert", "bert.", true, true, 0}, {"roberta", "roberta.", false, false, 2}, {"xlm-roberta", "", true, true, 2}} {
		dir, table := writeEncoder(t, c.kind, c.prefix, c.kinds, nil)
		if c.first {
			if err := os.Mkdir(filepath.Join(dir, "1_Pooling"), 0o700); err != nil {
				t.Fatal(err)
			}
			if err := os.WriteFile(filepath.Join(dir, "1_Pooling", "config.json"), []byte(`{"pooling_mode_cls_token":true,"pooling_mode_mean_tokens":false}`), 0o600); err != nil {
				t.Fatal(err)
			}
		}
		n, err := LoadTextEncoder(dir, TextEncoderConfig{Steps: 6})
		if err != nil {
			t.Fatal(c.kind, err)
		}
		x, err := tensor.FromSlice([]float32{3, 9, 4, 2, 1, 1}, 6)
		if err != nil {
			t.Fatal(err)
		}
		y, err := n.Predict(x)
		if err != nil {
			t.Fatal(err)
		}
		want := slowEncoder(table, []int{3, 9, 4, 2}, c.skip, c.kinds, c.first)
		for i, v := range y {
			if math.Abs(float64(v)-want[i]) > 1e-4 {
				t.Errorf("%s: %v, want %v", c.kind, y, want)
				break
			}
		}
	}

	// A head for a task, and the padding of the tokenizer instead of config.json.
	dir, _ := writeEncoder(t, "bert", "", true, map[string]any{"pad_token_id": 0, "hidden_act": "relu"})
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), []byte(`{"added_tokens":[{"id":0,"content":"<s>"},{"id":1,"content":"<pad>"}]}`), 0o600); err != nil {
		t.Fatal(err)
	}
	n, err := LoadTextEncoder(dir, TextEncoderConfig{Dropout: -1, Head: []nn.Layer{nn.Dense(2)}, Labels: []string{"a", "b"}, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	if n.Input()[0] != 9 || n.Output()[0] != 2 {
		t.Errorf("%v", n)
	}
	short, long := make([]float32, 9), make([]float32, 9)
	for i := range short {
		short[i], long[i] = 1, 1
	}
	copy(short, []float32{0, 5, 7})
	copy(long, []float32{0, 5, 7, 8})
	results := map[string][]float32{}
	for name, v := range map[string][]float32{"short": short, "long": long} {
		x, err := tensor.FromSlice(v, 9)
		if err != nil {
			t.Fatal(err)
		}
		if results[name], err = n.Predict(x); err != nil {
			t.Fatal(err)
		}
	}
	if results["short"][0] == results["long"][0] {
		t.Error("the last token makes no difference")
	}
}

func TestTextEncoderErrors(t *testing.T) {
	load := func(dir string, cfg TextEncoderConfig) error {
		_, err := LoadTextEncoder(dir, cfg)
		return err
	}
	file := func(name, content string) error {
		dir, _ := writeEncoder(t, "bert", "", true, nil)
		if err := os.MkdirAll(filepath.Dir(filepath.Join(dir, name)), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		return load(dir, TextEncoderConfig{})
	}
	changed := func(key string, v any) error {
		dir, _ := writeEncoder(t, "bert", "", true, map[string]any{key: v})
		return load(dir, TextEncoderConfig{})
	}
	good, _ := writeEncoder(t, "bert", "", true, nil)
	without := func(name string) error {
		dir, _ := writeEncoder(t, "bert", "", true, nil)
		if err := os.Remove(filepath.Join(dir, name)); err != nil {
			t.Fatal(err)
		}
		return load(dir, TextEncoderConfig{})
	}
	for want, err := range map[string]error{
		`"gpt2" is not supported`: changed("model_type", "gpt2"), `activation "swish"`: changed("hidden_act", "swish"), `positions "relative"`: changed("position_embedding_type", "relative"),
		"no valid sizes": changed("vocab_size", 0), "1 to 9 tokens": load(good, TextEncoderConfig{Steps: 10}), "config.json: ": file("config.json", "{"),
		"tokenizer.json: ": file("tokenizer.json", "{"), "only the mean": file("1_Pooling/config.json", `{"pooling_mode_max_tokens":true}`), "layer": load(good, TextEncoderConfig{Head: []nn.Layer{nn.Dense(0)}}),
		"word_embeddings": changed("vocab_size", 12), "position_embeddings": changed("max_position_embeddings", 90), "header": file("model.safetensors", "x"),
		"encoder.layer.2": changed("num_hidden_layers", 3), "sizes": changed("num_hidden_layers", 5000), "1_Pooling": nil,
	} {
		if want == "1_Pooling" {
			err = file("1_Pooling/config.json", "{")
			want = "config.json"
		}
		if err == nil || !strings.Contains(err.Error(), want) {
			t.Errorf("got %v, want %q", err, want)
		}
	}
	for _, name := range []string{"config.json", "model.safetensors"} {
		if err := without(name); !errors.Is(err, os.ErrNotExist) {
			t.Errorf("without %s: %v", name, err)
		}
	}
}
