package vision

import (
	"context"
	"encoding/json"
	"errors"
	"image"
	"image/color"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/safetensors"
)

// tiny is a small CLIP with random weights and a slow reference implementation.
type tiny struct {
	weights map[string][]float32
	shapes  map[string][]int
	act     string
	text    towerConfig
	vision  towerConfig
	project int
}

const clipSplit = `<\|startoftext\|>|<\|endoftext\|>|'s|'t|'re|'ve|'m|'ll|'d|[\p{L}]+|[\p{N}]|[^\s\p{L}\p{N}]+`

// vocabulary returns the tokens of the tiny tokenizer: every byte alone and at the end of a
// word, and a few merges.
func vocabulary() (map[string]int, [][2]string) {
	vocab := map[string]int{}
	add := func(s string) {
		if _, ok := vocab[s]; !ok {
			vocab[s] = len(vocab)
		}
	}
	for b := range 256 {
		r := rune(b)
		if (b < '!' || b > '~') && (b < 0xA1 || b > 0xAC) && b < 0xAE {
			continue
		}
		add(string(r))
	}
	for b := range 256 {
		r := rune(b)
		if (b < '!' || b > '~') && (b < 0xA1 || b > 0xAC) && b < 0xAE {
			continue
		}
		add(string(r) + "</w>")
	}
	merges := [][2]string{{"d", "o"}, {"do", "g</w>"}, {"c", "a"}, {"ca", "t</w>"}, {"p", "h"}, {"ph", "o"}}
	for _, m := range merges {
		add(m[0] + m[1])
	}
	return vocab, merges
}

func newTiny(act string) *tiny {
	vocab, _ := vocabulary()
	n := &tiny{
		weights: map[string][]float32{}, shapes: map[string][]int{}, act: act, project: 8,
		text:   towerConfig{Width: 16, Dense: 32, Heads: 2, Blocks: 2, Positions: 12, Entries: len(vocab) + 2, Act: act, Epsilon: 1e-5},
		vision: towerConfig{Width: 24, Dense: 40, Heads: 3, Blocks: 2, ImageSize: 16, Patch: 8, Act: act, Epsilon: 1e-5},
	}
	rng := rand.New(rand.NewPCG(1, 2))
	add := func(name string, mean, spread float64, shape ...int) {
		size := 1
		for _, d := range shape {
			size *= d
		}
		v := make([]float32, size)
		for i := range v {
			v[i] = float32(mean + spread*rng.NormFloat64())
		}
		n.weights[name], n.shapes[name] = v, shape
	}
	tower := func(prefix string, c towerConfig, steps int, final string) {
		add(prefix+"embeddings.position_embedding.weight", 0, 0.3, steps, c.Width)
		for i := range c.Blocks {
			b := prefix + "encoder.layers." + string(rune('0'+i)) + "."
			for _, p := range []string{"layer_norm1", "layer_norm2"} {
				add(b+p+".weight", 1, 0.1, c.Width)
				add(b+p+".bias", 0, 0.1, c.Width)
			}
			for _, p := range []string{"q_proj", "k_proj", "v_proj", "out_proj"} {
				add(b+"self_attn."+p+".weight", 0, 0.3, c.Width, c.Width)
				add(b+"self_attn."+p+".bias", 0, 0.1, c.Width)
			}
			add(b+"mlp.fc1.weight", 0, 0.3, c.Dense, c.Width)
			add(b+"mlp.fc1.bias", 0, 0.1, c.Dense)
			add(b+"mlp.fc2.weight", 0, 0.2, c.Width, c.Dense)
			add(b+"mlp.fc2.bias", 0, 0.1, c.Width)
		}
		add(prefix+final+".weight", 1, 0.1, c.Width)
		add(prefix+final+".bias", 0, 0.1, c.Width)
	}
	t, v := n.text, n.vision
	steps := (v.ImageSize/v.Patch)*(v.ImageSize/v.Patch) + 1
	tower("text_model.", t, t.Positions, "final_layer_norm")
	tower("vision_model.", v, steps, "post_layernorm")
	add("text_model.embeddings.token_embedding.weight", 0, 0.5, t.Entries, t.Width)
	add("vision_model.pre_layrnorm.weight", 1, 0.1, v.Width)
	add("vision_model.pre_layrnorm.bias", 0, 0.1, v.Width)
	add("vision_model.embeddings.patch_embedding.weight", 0, 0.1, v.Width, 3, v.Patch, v.Patch)
	add("vision_model.embeddings.class_embedding", 0, 0.5, v.Width)
	add("text_projection.weight", 0, 0.3, n.project, t.Width)
	add("visual_projection.weight", 0, 0.3, n.project, v.Width)
	n.weights["logit_scale"], n.shapes["logit_scale"] = []float32{2}, []int{}
	return n
}

// write writes the model as a Hugging Face model folder.
func (n *tiny) write(t testing.TB, change func(config map[string]any)) string {
	t.Helper()
	dir := t.TempDir()
	vocab, merges := vocabulary()
	start, end := len(vocab), len(vocab)+1
	tokenizer := map[string]any{
		"added_tokens": []any{
			map[string]any{"id": start, "content": "<|startoftext|>", "special": true},
			map[string]any{"id": end, "content": "<|endoftext|>", "special": true},
		},
		"normalizer": map[string]any{"type": "Sequence", "normalizers": []any{
			map[string]any{"type": "NFC"},
			map[string]any{"type": "Replace", "pattern": map[string]any{"Regex": `\s+`}, "content": " "},
			map[string]any{"type": "Lowercase"},
		}},
		"pre_tokenizer": map[string]any{"type": "Sequence", "pretokenizers": []any{
			map[string]any{"type": "Split", "pattern": map[string]any{"Regex": clipSplit}, "behavior": "Removed", "invert": true},
			map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true},
		}},
		"post_processor": map[string]any{"type": "RobertaProcessing", "sep": []any{"<|endoftext|>", end}, "cls": []any{"<|startoftext|>", start}},
		"model": map[string]any{"type": "BPE", "unk_token": "<|endoftext|>", "continuing_subword_prefix": "", "end_of_word_suffix": "</w>",
			"vocab": vocab, "merges": merges},
	}
	vocab["<|startoftext|>"], vocab["<|endoftext|>"] = start, end
	config := map[string]any{
		"model_type": "clip", "projection_dim": n.project,
		"text_config":   map[string]any{"hidden_size": n.text.Width, "intermediate_size": n.text.Dense, "num_attention_heads": n.text.Heads, "num_hidden_layers": n.text.Blocks, "max_position_embeddings": n.text.Positions, "vocab_size": n.text.Entries, "hidden_act": n.act},
		"vision_config": map[string]any{"hidden_size": n.vision.Width, "intermediate_size": n.vision.Dense, "num_attention_heads": n.vision.Heads, "num_hidden_layers": n.vision.Blocks, "image_size": n.vision.ImageSize, "patch_size": n.vision.Patch, "hidden_act": n.act},
	}
	if change != nil {
		change(config)
	}
	for name, v := range map[string]any{"config.json": config, "tokenizer.json": tokenizer} {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	var entries []safetensors.Entry
	for _, name := range slices.Sorted(func(yield func(string) bool) {
		for k := range n.weights {
			if !yield(k) {
				return
			}
		}
	}) {
		entries = append(entries, safetensors.Entry{Name: name, Shape: n.shapes[name], Data: n.weights[name]})
	}
	f, err := os.Create(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		t.Fatal(err)
	}
	if err := safetensors.Write(f, nil, entries); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	return dir
}

// The reference: plain loops in float64.

func (n *tiny) layerNorm(name string, x []float64) []float64 {
	mean, variance := 0.0, 0.0
	for _, v := range x {
		mean += v
	}
	mean /= float64(len(x))
	for _, v := range x {
		variance += (v - mean) * (v - mean)
	}
	variance /= float64(len(x))
	g, b := n.weights[name+".weight"], n.weights[name+".bias"]
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = (v-mean)/math.Sqrt(variance+1e-5)*float64(g[i]) + float64(b[i])
	}
	return out
}

func (n *tiny) linear(name string, x []float64, bias bool) []float64 {
	w := n.weights[name+".weight"]
	out := make([]float64, len(w)/len(x))
	for o := range out {
		for i, v := range x {
			out[o] += float64(w[o*len(x)+i]) * v
		}
		if bias {
			out[o] += float64(n.weights[name+".bias"][o])
		}
	}
	return out
}

func (n *tiny) blocks(prefix string, c towerConfig, h [][]float64, causal bool) [][]float64 {
	size := c.Width / c.Heads
	for i := range c.Blocks {
		b := prefix + "encoder.layers." + string(rune('0'+i)) + "."
		q, k, v := make([][]float64, len(h)), make([][]float64, len(h)), make([][]float64, len(h))
		for s := range h {
			x := n.layerNorm(b+"layer_norm1", h[s])
			q[s], k[s], v[s] = n.linear(b+"self_attn.q_proj", x, true), n.linear(b+"self_attn.k_proj", x, true), n.linear(b+"self_attn.v_proj", x, true)
		}
		for s := range h {
			a := make([]float64, c.Width)
			for head := range c.Heads {
				lo, hi := head*size, (head+1)*size
				keys := len(h)
				if causal {
					keys = s + 1
				}
				weights, sum := make([]float64, keys), 0.0
				for j := range keys {
					dot := 0.0
					for d := lo; d < hi; d++ {
						dot += q[s][d] * k[j][d]
					}
					weights[j] = math.Exp(dot / math.Sqrt(float64(size)))
					sum += weights[j]
				}
				for j := range keys {
					for d := lo; d < hi; d++ {
						a[d] += weights[j] / sum * v[j][d]
					}
				}
			}
			for d, x := range n.linear(b+"self_attn.out_proj", a, true) {
				h[s][d] += x
			}
		}
		for s := range h {
			x := n.linear(b+"mlp.fc1", n.layerNorm(b+"layer_norm2", h[s]), true)
			for d, v := range x {
				if c.Act == "quick_gelu" {
					x[d] = v / (1 + math.Exp(-1.702*v))
				} else {
					x[d] = v / 2 * (1 + math.Erf(v/math.Sqrt2))
				}
			}
			for d, v := range n.linear(b+"mlp.fc2", x, true) {
				h[s][d] += v
			}
		}
	}
	return h
}

func unit64(v []float64) []float32 {
	sum := 0.0
	for _, x := range v {
		sum += x * x
	}
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(x / math.Sqrt(sum))
	}
	return out
}

func (n *tiny) textVector(tokens []int) []float32 {
	width := n.text.Width
	table, positions := n.weights["text_model.embeddings.token_embedding.weight"], n.weights["text_model.embeddings.position_embedding.weight"]
	h := make([][]float64, len(tokens))
	for s, token := range tokens {
		h[s] = make([]float64, width)
		for d := range h[s] {
			h[s][d] = float64(table[token*width+d]) + float64(positions[s*width+d])
		}
	}
	h = n.blocks("text_model.", n.text, h, true)
	last := n.layerNorm("text_model.final_layer_norm", h[len(h)-1])
	return unit64(n.linear("text_projection", last, false))
}

func (n *tiny) imageVector(pixels []float32) []float32 {
	c := n.vision
	side, p := c.ImageSize, c.Patch
	per := side / p
	filters := n.weights["vision_model.embeddings.patch_embedding.weight"]
	positions := n.weights["vision_model.embeddings.position_embedding.weight"]
	h := make([][]float64, per*per+1)
	h[0] = make([]float64, c.Width)
	for d := range h[0] {
		h[0][d] = float64(n.weights["vision_model.embeddings.class_embedding"][d])
	}
	for py := range per {
		for px := range per {
			row := make([]float64, c.Width)
			for f := range c.Width {
				for ch := range 3 {
					for y := range p {
						for x := range p {
							row[f] += float64(filters[((f*3+ch)*p+y)*p+x]) * float64(pixels[(ch*side+py*p+y)*side+px*p+x])
						}
					}
				}
			}
			h[1+py*per+px] = row
		}
	}
	for s := range h {
		for d := range h[s] {
			h[s][d] += float64(positions[s*c.Width+d])
		}
		h[s] = n.layerNorm("vision_model.pre_layrnorm", h[s])
	}
	h = n.blocks("vision_model.", c, h, false)
	return unit64(n.linear("visual_projection", n.layerNorm("vision_model.post_layernorm", h[0]), false))
}

func photo(seed uint64, w, h int) image.Image {
	rng := rand.New(rand.NewPCG(seed, 3))
	img := image.NewRGBA(image.Rect(0, 0, w, h))
	for y := range h {
		for x := range w {
			img.Set(x, y, color.RGBA{uint8(rng.IntN(256)), uint8(rng.IntN(256)), uint8(rng.IntN(256)), 255})
		}
	}
	return img
}

func near(t *testing.T, what string, got, want []float32) {
	t.Helper()
	if len(got) != len(want) {
		t.Fatalf("%s: %d values, want %d", what, len(got), len(want))
	}
	for i := range got {
		if math.Abs(float64(got[i]-want[i])) > 2e-4 {
			t.Fatalf("%s: value %d is %v, want %v\n got %v\nwant %v", what, i, got[i], want[i], got, want)
		}
	}
}

func TestModel(t *testing.T) {
	ctx := context.Background()
	for _, act := range []string{"quick_gelu", "gelu"} {
		n := newTiny(act)
		dir := n.write(t, nil)
		m, err := Load(dir, Config{})
		if err != nil {
			t.Fatal(err)
		}
		if m.Info().Width != 8 || m.Info().ImageSize != 16 || m.Info().Tokens != 12 || !strings.Contains(m.String(), "clip") {
			t.Fatalf("%+v %s", m.Info(), m)
		}
		words, err := data.ReadTokenizer(filepath.Join(dir, "tokenizer.json"))
		if err != nil {
			t.Fatal(err)
		}
		for _, text := range []string{"A  Dog", "cat's photo!", "a very long text with far more tokens than fit"} {
			got, err := m.Text(ctx, text)
			if err != nil {
				t.Fatal(err)
			}
			tokens := words.EncodeText(text)
			tokens = append(append([]int{m.start}, tokens[:min(len(tokens), 10)]...), m.end)
			near(t, act+" "+text, got, n.textVector(tokens))
		}
		img := photo(1, 40, 24)
		got, err := m.Image(ctx, img)
		if err != nil {
			t.Fatal(err)
		}
		values := pixels(img, 16)
		for c := range 3 {
			part := values[c*256 : (c+1)*256]
			for i, v := range part {
				part[i] = (v - m.mean[c]) / m.dev[c]
			}
		}
		near(t, act+" image", got, n.imageVector(values))
	}
}

func TestTokens(t *testing.T) {
	dir := newTiny("gelu").write(t, nil)
	words, err := data.ReadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		t.Fatal(err)
	}
	vocab, _ := vocabulary()
	name := map[int]string{}
	for k, v := range vocab {
		name[v] = k
	}
	var got []string
	for _, id := range words.EncodeText("A  DOG,\tcat's 42") {
		got = append(got, name[id])
	}
	want := []string{"a</w>", "dog</w>", ",</w>", "cat</w>", "'", "s</w>", "4</w>", "2</w>"}
	if !slices.Equal(got, want) {
		t.Fatalf("tokens %q, want %q", got, want)
	}
	if text := words.Decode(words.EncodeText("a dog")); text != "a dog " {
		t.Fatalf("decoded %q", text)
	}
	if len(words.EncodeText("   ")) != 0 {
		t.Fatal("white space gave tokens")
	}
}

func TestClassify(t *testing.T) {
	ctx := context.Background()
	m, err := Load(newTiny("quick_gelu").write(t, nil), Config{Workers: 2})
	if err != nil {
		t.Fatal(err)
	}
	img := photo(2, 16, 16)
	shares, err := m.Classify(ctx, img, []string{"a dog", "a cat", "a photo"})
	if err != nil {
		t.Fatal(err)
	}
	sum := 0.0
	for _, s := range shares {
		sum += s
	}
	if len(shares) != 3 || math.Abs(sum-1) > 1e-9 {
		t.Fatalf("shares %v", shares)
	}
	photoVector, _ := m.Image(ctx, img)
	dog, _ := m.Text(ctx, "a dog")
	cat, _ := m.Text(ctx, "a cat")
	want := 1 / (1 + math.Exp(math.Exp(2)*(Similarity(photoVector, cat)-Similarity(photoVector, dog))))
	if two, _ := m.Classify(ctx, img, []string{"a dog", "a cat"}); math.Abs(two[0]-want) > 1e-6 {
		t.Fatalf("share %v, want %v", two[0], want)
	}
	if _, err := m.Classify(ctx, img, nil); err == nil {
		t.Fatal("no labels")
	}
	if Similarity([]float32{1}, []float32{1, 2}) != 0 || Similarity(dog, dog) < 0.999 {
		t.Fatal("similarity")
	}
	done, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := m.Classify(done, img, []string{"a"}); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := m.Text(done, "a"); !errors.Is(err, context.Canceled) {
		t.Fatal(err)
	}
	if _, err := m.Image(ctx, image.NewRGBA(image.Rect(0, 0, 0, 0))); err == nil {
		t.Fatal("empty image")
	}
}

func TestPreprocessor(t *testing.T) {
	n := newTiny("gelu")
	dir := n.write(t, nil)
	write := func(s string) {
		if err := os.WriteFile(filepath.Join(dir, "preprocessor_config.json"), []byte(s), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	write(`{"image_mean":[0.5,0.5,0.5],"image_std":[0.25,0.25,0.25]}`)
	m, err := Load(dir, Config{})
	if err != nil {
		t.Fatal(err)
	}
	if m.mean != [3]float32{0.5, 0.5, 0.5} || m.dev != [3]float32{0.25, 0.25, 0.25} {
		t.Fatal(m.mean, m.dev)
	}
	write(`{"image_mean":[0.5,0.5,0.5],"image_std":[0,1,1]}`)
	if _, err := Load(dir, Config{}); !errors.Is(err, ErrModel) {
		t.Fatal(err)
	}
	write(`{`)
	if _, err := Load(dir, Config{}); err == nil {
		t.Fatal("broken preprocessor_config.json")
	}
}

func TestLoadErrors(t *testing.T) {
	if _, err := Load(t.TempDir(), Config{Workers: -1}); err == nil {
		t.Error("negative workers")
	}
	n := newTiny("gelu")
	for name, change := range map[string]func(map[string]any){
		"type":         func(c map[string]any) { c["model_type"] = "siglip" },
		"activation":   func(c map[string]any) { c["text_config"].(map[string]any)["hidden_act"] = "relu" },
		"heads":        func(c map[string]any) { c["vision_config"].(map[string]any)["num_attention_heads"] = 5 },
		"patch":        func(c map[string]any) { c["vision_config"].(map[string]any)["patch_size"] = 5 },
		"shape":        func(c map[string]any) { c["projection_dim"] = 9 },
		"vocabulary":   func(c map[string]any) { c["text_config"].(map[string]any)["vocab_size"] = 3 },
		"positions":    func(c map[string]any) { c["text_config"].(map[string]any)["max_position_embeddings"] = 2 },
		"intermediate": func(c map[string]any) { c["text_config"].(map[string]any)["intermediate_size"] = -1 },
	} {
		if _, err := Load(n.write(t, change), Config{}); !errors.Is(err, ErrModel) {
			t.Errorf("%s: %v", name, err)
		}
	}
	dir := n.write(t, nil)
	for _, file := range []string{"model.safetensors", "tokenizer.json", "config.json"} {
		if err := os.Remove(filepath.Join(dir, file)); err != nil {
			t.Fatal(err)
		}
		if _, err := Load(dir, Config{}); err == nil {
			t.Errorf("without %s", file)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "config.json"), []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(dir, Config{}); err == nil {
		t.Error("broken config.json")
	}
	// A tokenizer without the special tokens of CLIP.
	dir = n.write(t, nil)
	b, _ := os.ReadFile(filepath.Join(dir, "tokenizer.json"))
	b = []byte(strings.ReplaceAll(string(b), `\u003c|startoftext|\u003e`, "<s>"))
	if err := os.WriteFile(filepath.Join(dir, "tokenizer.json"), b, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(dir, Config{}); !errors.Is(err, ErrModel) {
		t.Error(err)
	}
	// A missing tensor.
	delete(n.weights, "visual_projection.weight")
	if _, err := Load(n.write(t, nil), Config{}); !errors.Is(err, ErrModel) {
		t.Error(err)
	}
}

func TestPixels(t *testing.T) {
	// An image of the right size stays as it is.
	img := photo(3, 4, 4)
	got := pixels(img, 4)
	r, _, _, _ := img.At(1, 2).RGBA()
	if got[2*4+1] != float32(r>>8)/255 {
		t.Fatal(got[:16])
	}
	// A plain color stays plain, in any direction of scaling.
	plain := image.NewRGBA(image.Rect(0, 0, 30, 70))
	for y := range 70 {
		for x := range 30 {
			plain.Set(x, y, color.RGBA{200, 100, 50, 255})
		}
	}
	for _, size := range []int{8, 30, 50} {
		got := pixels(plain, size)
		if len(got) != 3*size*size {
			t.Fatal(len(got))
		}
		for i, want := range []float32{200, 100, 50} {
			for _, v := range got[i*size*size : (i+1)*size*size] {
				if v != want/255 {
					t.Fatalf("size %d: %v, want %v", size, v, want/255)
				}
			}
		}
	}
	// What Pillow 11 gives for these lines, with Image.resize and Image.BICUBIC.
	line := func(values ...uint8) []uint8 {
		var out []uint8
		for _, v := range values {
			out = append(out, v, v, v)
		}
		return out
	}
	if got := resample(line(0, 0, 255, 255), 4, 1, 2, true); !slices.Equal(got, line(21, 234)) {
		t.Fatal(got)
	}
	if got := resample(line(0, 255), 1, 2, 4, false); !slices.Equal(got, line(0, 53, 202, 255)) {
		t.Fatal(got)
	}
	if cubic(2.5) != 0 || cubic(0) != 1 {
		t.Fatal("cubic")
	}
}

// TestBytesOf compares the fast paths for common images with the general one.
func TestBytesOf(t *testing.T) {
	r := image.Rect(1, 2, 6, 5)
	rgba, nrgba := image.NewRGBA(r), image.NewNRGBA(r)
	ycc := image.NewYCbCr(r, image.YCbCrSubsampleRatio420)
	gray := image.NewGray(r)
	for i := range rgba.Pix {
		rgba.Pix[i] = uint8(i * 37)
		nrgba.Pix[i] = uint8(i * 53)
	}
	for i := 0; i < len(rgba.Pix); i += 4 { // premultiplied: no color above its alpha
		a := rgba.Pix[i+3]
		if i%8 == 0 {
			a = 255
		} else if i%12 == 0 {
			a = 0
		}
		rgba.Pix[i+3] = a
		for c := range 3 {
			rgba.Pix[i+c] = min(rgba.Pix[i+c], a)
		}
	}
	for i := range ycc.Y {
		ycc.Y[i] = uint8(i * 29)
	}
	for i := range ycc.Cb {
		ycc.Cb[i], ycc.Cr[i] = uint8(i*71), uint8(200-i*13)
	}
	for i := range gray.Pix {
		gray.Pix[i] = uint8(i * 17)
	}
	for _, img := range []image.Image{rgba, nrgba, ycc, gray, rgba.SubImage(image.Rect(2, 3, 5, 5))} {
		got := bytesOf(img)
		b := img.Bounds()
		for y := range b.Dy() {
			for x := range b.Dx() {
				c := color.NRGBAModel.Convert(img.At(b.Min.X+x, b.Min.Y+y)).(color.NRGBA)
				i := 3 * (y*b.Dx() + x)
				if got[i] != c.R || got[i+1] != c.G || got[i+2] != c.B {
					t.Fatalf("%T at %d,%d: %v, want %v", img, x, y, got[i:i+3], c)
				}
			}
		}
	}
}
