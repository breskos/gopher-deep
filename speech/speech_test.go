package speech

import (
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/sound"
)

// tiny is a small Whisper with random weights and a slow reference implementation.
type tiny struct {
	weights                      map[string][]float32
	shapes                       map[string][]int
	width, heads, hidden, bands  int
	encoderBlocks, decoderBlocks int
	entries, targets             int
	english                      bool // only English: no languages
	special                      map[string]int
}

// byteRunes is the table of GPT-2 that shows bytes as characters.
func byteRunes() []string {
	var out []string
	next := rune(256)
	for b := range 256 {
		r := rune(b)
		if (b < '!' || b > '~') && (b < 0xA1 || b > 0xAC) && b < 0xAE {
			r = next
			next++
		}
		out = append(out, string(r))
	}
	return out
}

func newTiny(english bool) *tiny {
	n := &tiny{
		weights: map[string][]float32{}, shapes: map[string][]int{},
		width: 16, heads: 2, hidden: 24, bands: 8, encoderBlocks: 2, decoderBlocks: 2, targets: 40, english: english,
		special: map[string]int{},
	}
	names := []string{"<|endoftext|>", "<|startoftranscript|>", "<|en|>", "<|de|>", "<|fr|>", "<|translate|>", "<|transcribe|>", "<|startoflm|>", "<|startofprev|>", "<|nospeech|>", "<|notimestamps|>"}
	if english {
		names = slices.Delete(names, 2, 5)
	}
	vocab := len(byteRunes()) + 2 // and two merges
	for i, name := range names {
		n.special[name] = vocab + i
	}
	n.entries = vocab + len(names) + 3 // a few unused rows, as in the published models
	rng := rand.New(rand.NewPCG(5, 6))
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
	w := n.width
	addNorm := func(name string) {
		add(name+".weight", 1, 0.1, w)
		add(name+".bias", 0, 0.1, w)
	}
	addAttention := func(name string) {
		for _, p := range []string{"q_proj", "k_proj", "v_proj", "out_proj"} {
			add(name+"."+p+".weight", 0, 0.4, w, w)
			if p != "k_proj" {
				add(name+"."+p+".bias", 0, 0.1, w)
			}
		}
	}
	addBlock := func(prefix string, cross bool) {
		addNorm(prefix + "self_attn_layer_norm")
		addAttention(prefix + "self_attn")
		if cross {
			addNorm(prefix + "encoder_attn_layer_norm")
			addAttention(prefix + "encoder_attn")
		}
		addNorm(prefix + "final_layer_norm")
		add(prefix+"fc1.weight", 0, 0.3, n.hidden, w)
		add(prefix+"fc1.bias", 0, 0.1, n.hidden)
		add(prefix+"fc2.weight", 0, 0.3, w, n.hidden)
		add(prefix+"fc2.bias", 0, 0.1, w)
	}
	add("model.encoder.conv1.weight", 0, 0.3, w, n.bands, 3)
	add("model.encoder.conv1.bias", 0, 0.1, w)
	add("model.encoder.conv2.weight", 0, 0.2, w, w, 3)
	add("model.encoder.conv2.bias", 0, 0.1, w)
	add("model.encoder.embed_positions.weight", 0, 0.3, frames/2, w)
	for i := range n.encoderBlocks {
		addBlock(fmt.Sprintf("model.encoder.layers.%d.", i), false)
	}
	addNorm("model.encoder.layer_norm")
	add("model.decoder.embed_tokens.weight", 0, 0.5, n.entries, w)
	add("model.decoder.embed_positions.weight", 0, 0.3, n.targets, w)
	for i := range n.decoderBlocks {
		addBlock(fmt.Sprintf("model.decoder.layers.%d.", i), true)
	}
	addNorm("model.decoder.layer_norm")
	return n
}

// write writes the model as a Hugging Face model folder.
func (n *tiny) write(t testing.TB, change func(config, generation map[string]any)) string {
	t.Helper()
	dir := t.TempDir()
	vocab := map[string]int{}
	for i, r := range byteRunes() {
		vocab[r] = i
	}
	vocab["Ġa"], vocab["Ġt"] = len(vocab), len(vocab)+1
	var added []any
	for name, id := range n.special {
		added = append(added, map[string]any{"id": id, "content": name, "special": true})
		vocab[name] = id
	}
	tokenizer := map[string]any{
		"added_tokens":  added,
		"pre_tokenizer": map[string]any{"type": "ByteLevel", "add_prefix_space": false, "trim_offsets": true, "use_regex": true},
		"model":         map[string]any{"type": "BPE", "vocab": vocab, "merges": []string{"Ġ a", "Ġ t"}},
	}
	config := map[string]any{
		"model_type": "whisper", "d_model": n.width, "encoder_layers": n.encoderBlocks, "decoder_layers": n.decoderBlocks,
		"encoder_attention_heads": n.heads, "decoder_attention_heads": n.heads, "encoder_ffn_dim": n.hidden, "decoder_ffn_dim": n.hidden,
		"num_mel_bins": n.bands, "max_source_positions": frames / 2, "max_target_positions": n.targets, "vocab_size": n.entries,
		"activation_function": "gelu", "suppress_tokens": []int{1, 2},
	}
	generation := map[string]any{"begin_suppress_tokens": []int{220 % len(byteRunes()), n.special["<|endoftext|>"]}}
	if change != nil {
		change(config, generation)
	}
	for name, v := range map[string]any{"config.json": config, "tokenizer.json": tokenizer, "generation_config.json": generation} {
		b, err := json.Marshal(v)
		if err != nil {
			t.Fatal(err)
		}
		if err := os.WriteFile(filepath.Join(dir, name), b, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	var entries []safetensors.Entry
	keys := make([]string, 0, len(n.weights))
	for k := range n.weights {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	for _, name := range keys {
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

// The reference: plain loops in float64, written for clarity.

// referenceMel computes the input of the encoder like Whisper: a mirrored border, a Hann
// window, the Fourier transform, mel filters of Slaney, log10, clamped to 8 below the top.
func referenceMel(samples []float32, bands int) [][]float64 {
	x := make([]float64, piece)
	for i := range min(len(samples), piece) {
		x[i] = float64(samples[i])
	}
	at := func(i int) float64 { // the sound mirrored at both ends
		if i < 0 {
			i = -i
		}
		if i >= piece {
			i = 2*(piece-1) - i
		}
		return x[i]
	}
	hzToMel := func(hz float64) float64 {
		if hz >= 1000 {
			return 15 + math.Log(hz/1000)/(math.Log(6.4)/27)
		}
		return 3 * hz / 200
	}
	melToHz := func(mel float64) float64 {
		if mel >= 15 {
			return 1000 * math.Exp(math.Log(6.4)/27*(mel-15))
		}
		return 200 * mel / 3
	}
	mels := make([]float64, bands+2)
	for i := range mels {
		mels[i] = melToHz(hzToMel(8000) * float64(i) / float64(bands+1))
	}
	weight := func(b, k int) float64 {
		hz := 8000 * float64(k) / 200
		up := (hz - mels[b]) / (mels[b+1] - mels[b])
		down := (mels[b+2] - hz) / (mels[b+2] - mels[b+1])
		return math.Max(0, math.Min(up, down)) * 2 / (mels[b+2] - mels[b])
	}
	out := make([][]float64, bands)
	for b := range out {
		out[b] = make([]float64, frames)
	}
	top := math.Inf(-1)
	for f := range frames {
		power := make([]float64, 201)
		for k := range power {
			var sum complex128
			for j := range 400 {
				hann := 0.5 * (1 - math.Cos(2*math.Pi*float64(j)/400))
				sum += complex(at(f*160+j-200)*hann, 0) * cmplx.Exp(complex(0, -2*math.Pi*float64(k*j)/400))
			}
			power[k] = real(sum)*real(sum) + imag(sum)*imag(sum)
		}
		for b := range bands {
			mel := 0.0
			for k := range power {
				mel += weight(b, k) * power[k]
			}
			out[b][f] = math.Log10(math.Max(mel, 1e-10))
			top = math.Max(top, out[b][f])
		}
	}
	for b := range out {
		for f := range out[b] {
			out[b][f] = (math.Max(out[b][f], top-8) + 4) / 4
		}
	}
	return out
}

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
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = (v-mean)/math.Sqrt(variance+1e-5)*float64(n.weights[name+".weight"][i]) + float64(n.weights[name+".bias"][i])
	}
	return out
}

func (n *tiny) linear(name string, x []float64) []float64 {
	w := n.weights[name+".weight"]
	out := make([]float64, len(w)/len(x))
	for o := range out {
		for i, v := range x {
			out[o] += float64(w[o*len(x)+i]) * v
		}
		if b, ok := n.weights[name+".bias"]; ok {
			out[o] += float64(b[o])
		}
	}
	return out
}

func gelu(x []float64) []float64 {
	out := make([]float64, len(x))
	for i, v := range x {
		out[i] = v / 2 * (1 + math.Erf(v/math.Sqrt2))
	}
	return out
}

// attend computes attention of every query with the keys up to see(query).
func (n *tiny) attend(q, k, v [][]float64, see func(int) int) [][]float64 {
	size := n.width / n.heads
	out := make([][]float64, len(q))
	for s := range q {
		out[s] = make([]float64, n.width)
		for h := range n.heads {
			lo, hi := h*size, (h+1)*size
			keys := see(s)
			weights, sum, top := make([]float64, keys), 0.0, math.Inf(-1)
			for j := range keys {
				for d := lo; d < hi; d++ {
					weights[j] += q[s][d] * k[j][d]
				}
				weights[j] /= math.Sqrt(float64(size))
				top = math.Max(top, weights[j])
			}
			for j := range keys {
				weights[j] = math.Exp(weights[j] - top)
				sum += weights[j]
			}
			for j := range keys {
				for d := lo; d < hi; d++ {
					out[s][d] += weights[j] / sum * v[j][d]
				}
			}
		}
	}
	return out
}

func (n *tiny) project(name string, x [][]float64) [][]float64 {
	out := make([][]float64, len(x))
	for i := range x {
		out[i] = n.linear(name, x[i])
	}
	return out
}

// encoder returns the output of the encoder for a mel spectrogram [bands][frames].
func (n *tiny) encoder(mel [][]float64) [][]float64 {
	conv := func(name string, in func(c, s int) float64, channels, steps, stride int) [][]float64 {
		w, b := n.weights[name+".weight"], n.weights[name+".bias"]
		out := make([][]float64, steps/stride)
		for o := range out {
			out[o] = make([]float64, n.width)
			for f := range n.width {
				sum := float64(b[f])
				for c := range channels {
					for k := range 3 {
						if s := o*stride + k - 1; s >= 0 && s < steps {
							sum += float64(w[(f*channels+c)*3+k]) * in(c, s)
						}
					}
				}
				out[o][f] = sum
			}
			out[o] = gelu(out[o])
		}
		return out
	}
	h1 := conv("model.encoder.conv1", func(c, s int) float64 { return mel[c][s] }, n.bands, frames, 1)
	h := conv("model.encoder.conv2", func(c, s int) float64 { return h1[s][c] }, n.width, frames, 2)
	positions := n.weights["model.encoder.embed_positions.weight"]
	for s := range h {
		for d := range h[s] {
			h[s][d] += float64(positions[s*n.width+d])
		}
	}
	for i := range n.encoderBlocks {
		h = n.block(fmt.Sprintf("model.encoder.layers.%d.", i), h, nil, func(int) int { return len(h) })
	}
	for s := range h {
		h[s] = n.layerNorm("model.encoder.layer_norm", h[s])
	}
	return h
}

// block runs a block of the encoder, or of the decoder if sound is not nil.
func (n *tiny) block(b string, h, sound [][]float64, see func(int) int) [][]float64 {
	x := make([][]float64, len(h))
	for s := range h {
		x[s] = n.layerNorm(b+"self_attn_layer_norm", h[s])
	}
	a := n.project(b+"self_attn.out_proj", n.attend(n.project(b+"self_attn.q_proj", x), n.project(b+"self_attn.k_proj", x), n.project(b+"self_attn.v_proj", x), see))
	for s := range h {
		for d := range h[s] {
			h[s][d] += a[s][d]
		}
	}
	if sound != nil {
		for s := range h {
			x[s] = n.layerNorm(b+"encoder_attn_layer_norm", h[s])
		}
		a := n.project(b+"encoder_attn.out_proj", n.attend(n.project(b+"encoder_attn.q_proj", x), n.project(b+"encoder_attn.k_proj", sound), n.project(b+"encoder_attn.v_proj", sound), func(int) int { return len(sound) }))
		for s := range h {
			for d := range h[s] {
				h[s][d] += a[s][d]
			}
		}
	}
	for s := range h {
		y := n.linear(b+"fc2", gelu(n.linear(b+"fc1", n.layerNorm(b+"final_layer_norm", h[s]))))
		for d := range h[s] {
			h[s][d] += y[d]
		}
	}
	return h
}

// scores returns the scores of the token after the given ones.
func (n *tiny) scores(sound [][]float64, tokens []int) []float64 {
	table, positions := n.weights["model.decoder.embed_tokens.weight"], n.weights["model.decoder.embed_positions.weight"]
	h := make([][]float64, len(tokens))
	for s, token := range tokens {
		h[s] = make([]float64, n.width)
		for d := range h[s] {
			h[s][d] = float64(table[token*n.width+d]) + float64(positions[s*n.width+d])
		}
	}
	for i := range n.decoderBlocks {
		h = n.block(fmt.Sprintf("model.decoder.layers.%d.", i), h, sound, func(s int) int { return s + 1 })
	}
	last := n.layerNorm("model.decoder.layer_norm", h[len(h)-1])
	out := make([]float64, n.entries)
	for t := range out {
		for d, v := range last {
			out[t] += float64(table[t*n.width+d]) * v
		}
	}
	return out
}

func noise(seconds float64) *sound.Clip {
	rng := rand.New(rand.NewPCG(9, 9))
	c := &sound.Clip{Rate: rate, Samples: make([]float32, int(seconds*rate))}
	for i := range c.Samples {
		c.Samples[i] = float32(0.3*math.Sin(float64(i)*0.05) + 0.1*rng.NormFloat64())
	}
	return c
}

func TestMel(t *testing.T) {
	clip := noise(1.5)
	want := referenceMel(clip.Samples, 8)
	cut := windows(clip.Samples)
	spectrum := make([]float32, frames*2*columns)
	b := basis()
	for f := range frames {
		for k := range 2 * columns {
			sum := 0.0
			for j := range window {
				sum += float64(cut[f*window+j]) * float64(b[k*window+j])
			}
			spectrum[f*2*columns+k] = float32(sum)
		}
	}
	got := logMel(spectrum, filters(8))
	for band := range 8 {
		for f := range frames {
			if d := math.Abs(float64(got[band*frames+f]) - want[band][f]); d > 1e-4 {
				t.Fatalf("band %d, frame %d: %v, want %v", band, f, got[band*frames+f], want[band][f])
			}
		}
	}
}

func near(t *testing.T, what string, got []float32, want []float64, tolerance float64) {
	t.Helper()
	for i := range want {
		if math.Abs(float64(got[i])-want[i]) > tolerance*(1+math.Abs(want[i])) {
			t.Fatalf("%s: value %d is %v, want %v", what, i, got[i], want[i])
		}
	}
}

func TestModel(t *testing.T) {
	n := newTiny(false)
	m, err := Load(n.write(t, nil), Config{})
	if err != nil {
		t.Fatal(err)
	}
	if !strings.Contains(m.String(), "3 languages") || !slices.Contains(m.Info().Languages, "de") || m.Info().Bands != 8 {
		t.Fatal(m, m.Info())
	}
	clip := noise(2)
	sound, err := m.encode(clip.Samples)
	if err != nil {
		t.Fatal(err)
	}
	reference := n.encoder(referenceMel(clip.Samples, 8))
	tokens := []int{n.special["<|startoftranscript|>"], n.special["<|de|>"], n.special["<|transcribe|>"], n.special["<|notimestamps|>"], 70, 3}
	caches := newCaches(len(m.decoder))
	for _, part := range [][2]int{{0, 4}, {4, 5}, {5, 6}} {
		got, err := m.step(sound, caches, tokens[part[0]:part[1]], part[0])
		if err != nil {
			t.Fatal(err)
		}
		near(t, fmt.Sprint("tokens up to ", part[1]), got, n.scores(reference, tokens[:part[1]]), 2e-3)
	}
	if _, err := m.step(sound, caches, []int{1}, n.targets); err == nil {
		t.Fatal("a position after the last")
	}

	// Transcribe writes the most likely tokens that are allowed, as the reference does.
	ctx := context.Background()
	tr, err := m.Transcribe(ctx, clip, Options{Language: "de", Tokens: 5})
	if err != nil {
		t.Fatal(err)
	}
	written := slices.Clone(tokens[:4])
	for len(written) < 9 {
		scores := n.scores(reference, written)
		best, top := -1, math.Inf(-1)
		for id, s := range scores[:n.special["<|endoftext|>"]+1] {
			banned := id == 1 || id == 2 || len(written) == 4 && (id == 220 || id == n.special["<|endoftext|>"])
			if !banned && s > top {
				best, top = id, s
			}
		}
		if best == n.special["<|endoftext|>"] {
			break
		}
		written = append(written, best)
	}
	if want := strings.TrimSpace(m.words.Decode(written[4:])); tr.Text != want || tr.Language != "de" || len(tr.Segments) != 1 || tr.Segments[0].End != 2*time.Second {
		t.Fatalf("%+v, want %q", tr, want)
	}
}

func TestLanguage(t *testing.T) {
	n := newTiny(false)
	m, err := Load(n.write(t, nil), Config{})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	clip := noise(1)
	shares, err := m.Language(ctx, clip)
	if err != nil {
		t.Fatal(err)
	}
	reference := n.scores(n.encoder(referenceMel(clip.Samples, 8)), []int{n.special["<|startoftranscript|>"]})
	best, sum := "", 0.0
	for code, share := range shares {
		sum += share
		if best == "" || share > shares[best] {
			best = code
		}
	}
	codes := map[string]int{"en": n.special["<|en|>"], "de": n.special["<|de|>"], "fr": n.special["<|fr|>"]}
	for code, id := range codes {
		if reference[id] > reference[codes[best]] {
			t.Fatalf("recognized %s, but %s is more likely: %v", best, code, shares)
		}
	}
	if len(shares) != 3 || math.Abs(sum-1) > 1e-9 {
		t.Fatal(shares)
	}
	tr, err := m.Transcribe(ctx, clip, Options{Tokens: 2, Translate: true})
	if err != nil {
		t.Fatal(err)
	}
	if tr.Language != best {
		t.Fatalf("language %s, want %s", tr.Language, best)
	}
	// Long recordings are heard 30 seconds at a time, at any rate.
	long := &sound.Clip{Rate: 8000, Samples: make([]float32, 8000*35)}
	copy(long.Samples, noise(1).Samples)
	tr, err = m.Transcribe(ctx, long, Options{Language: "en", Tokens: 1})
	if err != nil {
		t.Fatal(err)
	}
	if len(tr.Segments) != 2 || tr.Segments[1].Start != 30*time.Second || tr.Segments[1].End != 35*time.Second {
		t.Fatalf("%+v", tr.Segments)
	}
}

func TestEnglish(t *testing.T) {
	m, err := Load(newTiny(true).write(t, nil), Config{Workers: 2})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	if !slices.Equal(m.Info().Languages, []string{"en"}) {
		t.Fatal(m.Info().Languages)
	}
	shares, err := m.Language(ctx, noise(1))
	if err != nil || shares["en"] != 1 {
		t.Fatal(shares, err)
	}
	for _, o := range []Options{{}, {Language: "en"}} {
		if tr, err := m.Transcribe(ctx, noise(1), o); err != nil || tr.Language != "en" {
			t.Fatal(tr, err)
		}
	}
	if _, err := m.Transcribe(ctx, noise(1), Options{Translate: true}); err == nil {
		t.Fatal("translated with English only")
	}
	if _, err := m.Transcribe(ctx, noise(1), Options{Language: "de"}); err == nil {
		t.Fatal("German with English only")
	}
}

func TestTranscribeErrors(t *testing.T) {
	m, err := Load(newTiny(false).write(t, nil), Config{Workers: 2})
	if err != nil {
		t.Fatal(err)
	}
	ctx := context.Background()
	for name, o := range map[string]Options{"language": {Language: "xx"}, "tokens": {Tokens: 1000}, "negative": {Tokens: -1}} {
		if _, err := m.Transcribe(ctx, noise(1), o); err == nil {
			t.Error(name)
		}
	}
	for _, c := range []*sound.Clip{nil, {Rate: rate}} {
		if _, err := m.Transcribe(ctx, c, Options{}); err == nil {
			t.Error("no recording")
		}
		if _, err := m.Language(ctx, c); err == nil {
			t.Error("no recording")
		}
	}
	bad := &sound.Clip{Rate: -1, Samples: []float32{1}}
	if _, err := m.Transcribe(ctx, bad, Options{}); err == nil {
		t.Error("bad rate")
	}
	if _, err := m.Language(ctx, bad); err == nil {
		t.Error("bad rate")
	}
	done, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := m.Transcribe(done, noise(1), Options{}); !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
	if _, err := m.Language(done, noise(1)); !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
	// Canceled while writing.
	sound, err := m.encode(noise(1).Samples)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := m.decode(done, sound, []int{m.start}, 5); !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
}

func TestLoadErrors(t *testing.T) {
	if _, err := Load(t.TempDir(), Config{Workers: -1}); err == nil {
		t.Error("negative workers")
	}
	n := newTiny(false)
	for name, change := range map[string]func(config, generation map[string]any){
		"type":       func(c, _ map[string]any) { c["model_type"] = "bart" },
		"activation": func(c, _ map[string]any) { c["activation_function"] = "relu" },
		"heads":      func(c, _ map[string]any) { c["decoder_attention_heads"] = 4 },
		"sources":    func(c, _ map[string]any) { c["max_source_positions"] = 100 },
		"shape":      func(c, _ map[string]any) { c["decoder_ffn_dim"] = 30 },
		"vocabulary": func(c, _ map[string]any) { c["vocab_size"] = 10 },
		"scaled":     func(c, _ map[string]any) { c["scale_embedding"] = true },
	} {
		if _, err := Load(n.write(t, change), Config{}); !errors.Is(err, ErrModel) {
			t.Errorf("%s: %v", name, err)
		}
	}
	dir := n.write(t, nil)
	if err := os.WriteFile(filepath.Join(dir, "generation_config.json"), []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(dir, Config{}); err == nil {
		t.Error("broken generation_config.json")
	}
	for _, file := range []string{"generation_config.json", "model.safetensors", "tokenizer.json", "config.json"} {
		if err := os.Remove(filepath.Join(dir, file)); err != nil {
			t.Fatal(err)
		}
		_, err := Load(dir, Config{})
		if file == "generation_config.json" {
			if err != nil {
				t.Error(err) // it is optional
			}
			continue
		}
		if err == nil {
			t.Errorf("without %s", file)
		}
	}
	// A tokenizer without the special tokens of Whisper, or with a strange one between the
	// languages.
	for _, rename := range [][2]string{{"<|notimestamps|>", "<|x"}, {"<|de|>", "<|de"}} {
		m := newTiny(false)
		id := m.special[rename[0]]
		delete(m.special, rename[0])
		m.special[rename[1]] = id
		if _, err := Load(m.write(t, nil), Config{}); !errors.Is(err, ErrModel) {
			t.Error(rename, err)
		}
	}
	// A missing tensor.
	delete(n.weights, "model.decoder.layer_norm.bias")
	if _, err := Load(n.write(t, nil), Config{}); !errors.Is(err, ErrModel) {
		t.Error(err)
	}
}
