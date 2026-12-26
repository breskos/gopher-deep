// Package speech writes down what is said in a recording, with pretrained Whisper models:
// in about 100 languages, and translated into English if you like.
//
//	m, err := speech.Load("whisper-base", speech.Config{})
//	clip, err := sound.Load("talk.wav")
//	t, err := m.Transcribe(ctx, clip, speech.Options{})
//	fmt.Println(t.Language, t.Text)
//
// Load reads a Hugging Face model folder with config.json, tokenizer.json and model.safetensors or pytorch_model.bin.
// To train a small model of your own for a few words or one language, see docs/speech.md.
package speech

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/weights"
	"github.com/breskos/gopher-deep/sound"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrModel is returned when a folder does not hold a model that this package can compute.
var ErrModel = errors.New("speech: unsupported model")

// Info describes a model.
type Info struct {
	// Architecture is "whisper".
	Architecture string
	// Languages are the codes of the languages that the model knows, such as "en" and "de";
	// only "en" for models that know only English.
	Languages []string
	// Bands is the number of mel bands that the model hears.
	Bands int
	// Width is the number of values per step.
	Width int
	// Weights is the number of weights.
	Weights int
}

// Options change what Transcribe does. The zero value of every field selects its default.
type Options struct {
	// Language is the code of the language that is spoken, such as "en" or "de". The default
	// is to recognize it from the first 30 seconds.
	Language string
	// Translate writes the English translation instead of what is said.
	Translate bool
	// Tokens is the largest number of tokens for every 30 seconds. The default is 224.
	Tokens int
}

// Transcript is what Transcribe heard.
type Transcript struct {
	// Text is all that was said.
	Text string
	// Language is the code of the spoken language: given, or recognized.
	Language string
	// Segments are the parts of Text, one for every 30 seconds.
	Segments []Segment
}

// Segment is what was said in one part of a recording.
type Segment struct {
	Start, End time.Duration
	Text       string
}

// Config changes what Load builds. The zero value of every field selects its default.
type Config struct {
	// Workers is the number of goroutines that compute at the same time. Zero uses all
	// cores; 1 suits a server that answers many requests at once.
	Workers int
}

// Model is a pretrained Whisper model. It is safe for concurrent use.
type Model struct {
	workers int
	info    Info
	words   *data.Vocabulary
	filters [][]float64
	basis   *tensor.Tensor
	// The special tokens.
	start, end, transcribe, translate, noTimes int
	languages                                  map[string]int // code to token
	first, last                                int            // the tokens of the languages, if any
	suppress                                   []int          // never written
	beginSuppress                              []int          // not written first

	conv1, conv2       dense // as dense layers over three steps: [width, channels·3]
	encoderPositions   *tensor.Tensor
	encoder            []layer
	encoderNorm        norm
	embedding          *tensor.Tensor // [vocabulary, width], also the output
	decoderPositions   *tensor.Tensor
	decoder            []layer
	decoderNorm        norm
	heads, width, most int // most is the number of tokens the decoder reads
}

type norm struct{ gain, shift *tensor.Tensor }

type dense struct{ w, b *tensor.Tensor }

type layer struct {
	selfNorm, crossNorm, denseNorm norm
	query, key, value, out         dense // key has no shift
	crossQuery, crossKey           dense
	crossValue, crossOut           dense
	up, down                       dense
}

// config is config.json of a Whisper model.
type config struct {
	Type           string `json:"model_type"`
	Width          int    `json:"d_model"`
	EncoderBlocks  int    `json:"encoder_layers"`
	DecoderBlocks  int    `json:"decoder_layers"`
	EncoderHeads   int    `json:"encoder_attention_heads"`
	DecoderHeads   int    `json:"decoder_attention_heads"`
	EncoderDense   int    `json:"encoder_ffn_dim"`
	DecoderDense   int    `json:"decoder_ffn_dim"`
	Bands          int    `json:"num_mel_bins"`
	Sources        int    `json:"max_source_positions"`
	Targets        int    `json:"max_target_positions"`
	Entries        int    `json:"vocab_size"`
	Act            string `json:"activation_function"`
	ScaleEmbedding bool   `json:"scale_embedding"`
	Suppress       []int  `json:"suppress_tokens"`
	BeginSuppress  []int  `json:"begin_suppress_tokens"`
}

// Load reads a Whisper model from a Hugging Face model folder with config.json, tokenizer.json
// and model.safetensors or pytorch_model.bin, and generation_config.json if there is one. Weights in 16 bits are
// widened to 32.
func Load(path string, cfg Config) (*Model, error) {
	if cfg.Workers < 0 {
		return nil, fmt.Errorf("speech: %d workers", cfg.Workers)
	}
	if cfg.Workers == 0 {
		cfg.Workers = runtime.GOMAXPROCS(0)
	}
	m, err := load(path)
	if err != nil {
		return nil, fmt.Errorf("speech: %s: %w", path, err)
	}
	m.workers = cfg.Workers
	return m, nil
}

func load(path string) (_ *Model, err error) {
	var c config
	if err := readJSON(filepath.Join(path, "config.json"), &c); err != nil {
		return nil, err
	}
	var generation struct {
		Suppress      []int `json:"suppress_tokens"`
		BeginSuppress []int `json:"begin_suppress_tokens"`
	}
	if err := readJSON(filepath.Join(path, "generation_config.json"), &generation); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	c.Suppress = append(c.Suppress, generation.Suppress...)
	c.BeginSuppress = append(c.BeginSuppress, generation.BeginSuppress...)
	if c.Type != "whisper" {
		return nil, fmt.Errorf("%w: model_type %q; known is whisper", ErrModel, c.Type)
	}
	c.Act, c.Bands, c.Sources, c.Targets = cmp.Or(c.Act, "gelu"), cmp.Or(c.Bands, 80), cmp.Or(c.Sources, 1500), cmp.Or(c.Targets, 448)
	if c.Act != "gelu" || c.ScaleEmbedding {
		return nil, fmt.Errorf("%w: activation %q or scaled embedding", ErrModel, c.Act)
	}
	if c.Width < 1 || c.Width > 1<<14 || c.EncoderHeads < 1 || c.Width%c.EncoderHeads != 0 || c.DecoderHeads < 1 || c.Width%c.DecoderHeads != 0 ||
		c.EncoderHeads != c.DecoderHeads || c.EncoderBlocks < 1 || c.EncoderBlocks > 200 || c.DecoderBlocks < 1 || c.DecoderBlocks > 200 ||
		c.EncoderDense < 1 || c.EncoderDense > 1<<16 || c.DecoderDense < 1 || c.DecoderDense > 1<<16 {
		return nil, fmt.Errorf("%w: %d and %d blocks of width %d with %d and %d heads", ErrModel, c.EncoderBlocks, c.DecoderBlocks, c.Width, c.EncoderHeads, c.DecoderHeads)
	}
	if c.Bands < 1 || c.Bands > columns || c.Sources != frames/2 || c.Targets < 8 || c.Targets > 1<<14 || c.Entries < 1 || c.Entries > 1<<20 {
		return nil, fmt.Errorf("%w: %d bands, %d steps of sound and %d tokens", ErrModel, c.Bands, c.Sources, c.Targets)
	}
	words, err := data.ReadTokenizer(filepath.Join(path, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	if words.Len() > c.Entries {
		return nil, fmt.Errorf("%w: %d tokens in tokenizer.json, %d in the model", ErrModel, words.Len(), c.Entries)
	}
	m := &Model{
		words: words, filters: filters(c.Bands), heads: c.EncoderHeads, width: c.Width, most: c.Targets,
		languages: map[string]int{},
	}
	if err := m.special(c); err != nil {
		return nil, err
	}
	m.basis, _ = tensor.FromSlice(basis(), 2*columns, window) // the sizes fit
	f, err := weights.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	r := reader{f: f}
	if f.Has("model.encoder.conv1.weight") {
		r.prefix = "model."
	}
	m.conv1 = dense{r.read("encoder.conv1.weight", c.Width, c.Bands, 3), r.read("encoder.conv1.bias", c.Width)}
	m.conv2 = dense{r.read("encoder.conv2.weight", c.Width, c.Width, 3), r.read("encoder.conv2.bias", c.Width)}
	for _, d := range []*dense{&m.conv1, &m.conv2} {
		if d.w != nil {
			d.w, _ = d.w.Reshape(c.Width, d.w.Len()/c.Width)
		}
	}
	m.encoderPositions = r.read("encoder.embed_positions.weight", c.Sources, c.Width)
	m.encoder = make([]layer, c.EncoderBlocks)
	for i := range m.encoder {
		m.encoder[i] = r.layer(fmt.Sprintf("encoder.layers.%d.", i), c.Width, c.EncoderDense, false)
	}
	m.encoderNorm = r.norm("encoder.layer_norm", c.Width)
	m.embedding = r.read("decoder.embed_tokens.weight", c.Entries, c.Width)
	m.decoderPositions = r.read("decoder.embed_positions.weight", c.Targets, c.Width)
	m.decoder = make([]layer, c.DecoderBlocks)
	for i := range m.decoder {
		m.decoder[i] = r.layer(fmt.Sprintf("decoder.layers.%d.", i), c.Width, c.DecoderDense, true)
	}
	m.decoderNorm = r.norm("decoder.layer_norm", c.Width)
	if r.err != nil {
		return nil, r.err
	}
	m.info.Architecture, m.info.Bands, m.info.Width, m.info.Weights = "whisper", c.Bands, c.Width, r.weights
	return m, nil
}

// special finds the special tokens of Whisper.
func (m *Model) special(c config) error {
	special := m.words.Special()
	var missing []string
	find := func(name string) int {
		id, ok := special[name]
		if !ok {
			missing = append(missing, name)
		}
		return id
	}
	m.start, m.end = find("<|startoftranscript|>"), find("<|endoftext|>")
	m.transcribe, m.translate, m.noTimes = find("<|transcribe|>"), find("<|translate|>"), find("<|notimestamps|>")
	if len(missing) > 0 {
		return fmt.Errorf("%w: tokenizer.json has no %s", ErrModel, strings.Join(missing, ", "))
	}
	// The languages lie between the start and translate.
	m.first, m.last = m.start+1, m.translate
	names := map[int]string{}
	for text, id := range special {
		names[id] = text
	}
	for id := m.first; id < m.last; id++ {
		name := names[id]
		code := strings.TrimSuffix(strings.TrimPrefix(name, "<|"), "|>")
		if len(code) != len(name)-4 || code == "" {
			return fmt.Errorf("%w: token %d is no language", ErrModel, id)
		}
		m.languages[code] = id
		m.info.Languages = append(m.info.Languages, code)
	}
	if len(m.languages) == 0 {
		m.info.Languages = []string{"en"}
	}
	m.suppress = append(m.suppress, c.Suppress...)
	m.beginSuppress = append(m.beginSuppress, c.BeginSuppress...)
	return nil
}

// reader reads tensors and keeps the first error.
type reader struct {
	f       weights.File
	prefix  string
	err     error
	weights int
}

func (r *reader) read(name string, shape ...int) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	name = r.prefix + name
	values, got, err := r.f.Float32(name)
	if err != nil {
		r.err = fmt.Errorf("%w: %s: %w", ErrModel, name, err)
		return nil
	}
	same := len(got) == len(shape)
	for i := 0; same && i < len(got); i++ {
		same = got[i] == shape[i]
	}
	if !same {
		r.err = fmt.Errorf("%w: %s has the shape %v, not %v", ErrModel, name, got, shape)
		return nil
	}
	r.weights += len(values)
	t, _ := tensor.FromSlice(values, shape...) // the shape fits
	return t
}

func (r *reader) norm(name string, width int) norm {
	return norm{r.read(name+".weight", width), r.read(name+".bias", width)}
}

func (r *reader) dense(name string, out, in int, shift bool) dense {
	d := dense{w: r.read(name+".weight", out, in)}
	if shift {
		d.b = r.read(name+".bias", out)
	}
	return d
}

func (r *reader) layer(prefix string, width, hidden int, cross bool) layer {
	l := layer{
		selfNorm: r.norm(prefix+"self_attn_layer_norm", width), denseNorm: r.norm(prefix+"final_layer_norm", width),
		query: r.dense(prefix+"self_attn.q_proj", width, width, true), key: r.dense(prefix+"self_attn.k_proj", width, width, false),
		value: r.dense(prefix+"self_attn.v_proj", width, width, true), out: r.dense(prefix+"self_attn.out_proj", width, width, true),
		up: r.dense(prefix+"fc1", hidden, width, true), down: r.dense(prefix+"fc2", width, hidden, true),
	}
	if cross {
		l.crossNorm = r.norm(prefix+"encoder_attn_layer_norm", width)
		l.crossQuery, l.crossKey = r.dense(prefix+"encoder_attn.q_proj", width, width, true), r.dense(prefix+"encoder_attn.k_proj", width, width, false)
		l.crossValue, l.crossOut = r.dense(prefix+"encoder_attn.v_proj", width, width, true), r.dense(prefix+"encoder_attn.out_proj", width, width, true)
	}
	return l
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	return nil
}

// Info describes the model.
func (m *Model) Info() Info { return m.info }

// String describes the model in one line.
func (m *Model) String() string {
	return fmt.Sprintf("%s: %d languages, %d mel bands, %d+%d blocks of width %d, %.1f million weights",
		m.info.Architecture, len(m.info.Languages), m.info.Bands, len(m.encoder), len(m.decoder), m.width, float64(m.info.Weights)/1e6)
}

// Transcribe writes down what is said in a recording of any length and rate. It hears 30
// seconds at a time; a word that is cut there may be lost or written twice.
func (m *Model) Transcribe(ctx context.Context, clip *sound.Clip, o Options) (Transcript, error) {
	if clip == nil || len(clip.Samples) == 0 {
		return Transcript{}, errors.New("speech: Transcribe needs a recording")
	}
	if o.Tokens < 0 || o.Tokens > m.most-4 {
		return Transcript{}, fmt.Errorf("speech: %d tokens; at most %d fit", o.Tokens, m.most-4)
	}
	o.Tokens = cmp.Or(o.Tokens, min(224, m.most-4))
	clip, err := clip.Resample(rate)
	if err != nil {
		return Transcript{}, fmt.Errorf("speech: %w", err)
	}
	language := -1
	if id, ok := m.languages[o.Language]; ok {
		language = id
	} else if o.Language != "" && (len(m.languages) > 0 || o.Language != "en") {
		return Transcript{}, fmt.Errorf("speech: the model does not know the language %q", o.Language)
	}
	if o.Translate && len(m.languages) == 0 {
		return Transcript{}, errors.New("speech: a model that knows only English cannot translate")
	}
	var out Transcript
	var texts []string
	for from := 0; from < len(clip.Samples); from += piece {
		if err := ctx.Err(); err != nil {
			return Transcript{}, err
		}
		sound, err := m.encode(clip.Samples[from:min(from+piece, len(clip.Samples))])
		if err != nil {
			return Transcript{}, err
		}
		if len(m.languages) > 0 && language < 0 {
			if language, err = m.detect(sound); err != nil {
				return Transcript{}, err
			}
		}
		prompt := []int{m.start}
		if len(m.languages) > 0 {
			task := m.transcribe
			if o.Translate {
				task = m.translate
			}
			prompt = append(prompt, language, task)
		}
		tokens, err := m.decode(ctx, sound, append(prompt, m.noTimes), o.Tokens)
		if err != nil {
			return Transcript{}, err
		}
		text := strings.TrimSpace(m.words.Decode(tokens))
		seconds := func(n int) time.Duration { return time.Duration(n) * time.Second / rate }
		out.Segments = append(out.Segments, Segment{seconds(from), seconds(min(from+piece, len(clip.Samples))), text})
		if text != "" {
			texts = append(texts, text)
		}
	}
	out.Text = strings.Join(texts, " ")
	out.Language = "en"
	for code, id := range m.languages {
		if id == language {
			out.Language = code
		}
	}
	return out, nil
}

// Language recognizes the language that is spoken in the first 30 seconds of a recording and
// returns the code of every language the model knows with its probability.
func (m *Model) Language(ctx context.Context, clip *sound.Clip) (map[string]float64, error) {
	if clip == nil || len(clip.Samples) == 0 {
		return nil, errors.New("speech: Language needs a recording")
	}
	if len(m.languages) == 0 {
		return map[string]float64{"en": 1}, nil
	}
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	clip, err := clip.Resample(rate)
	if err != nil {
		return nil, fmt.Errorf("speech: %w", err)
	}
	sound, err := m.encode(clip.Samples[:min(piece, len(clip.Samples))])
	if err != nil {
		return nil, err
	}
	scores, err := m.step(sound, newCaches(len(m.decoder)), []int{m.start}, 0)
	if err != nil {
		return nil, err
	}
	top := math.Inf(-1)
	for id := m.first; id < m.last; id++ {
		top = max(top, float64(scores[id]))
	}
	out, sum := map[string]float64{}, 0.0
	for code, id := range m.languages {
		out[code] = math.Exp(float64(scores[id]) - top)
		sum += out[code]
	}
	for code := range out {
		out[code] /= sum
	}
	return out, nil
}

// detect returns the most likely token of a language.
func (m *Model) detect(sound *encoded) (int, error) {
	scores, err := m.step(sound, newCaches(len(m.decoder)), []int{m.start}, 0)
	if err != nil {
		return 0, err
	}
	best := m.first
	for id := m.first; id < m.last; id++ {
		if scores[id] > scores[best] {
			best = id
		}
	}
	return best, nil
}

// decode writes greedily: always the most likely token, until the end.
func (m *Model) decode(ctx context.Context, sound *encoded, prompt []int, most int) ([]int, error) {
	caches := newCaches(len(m.decoder))
	scores, err := m.step(sound, caches, prompt, 0)
	position := len(prompt)
	var out []int
	for err == nil && len(out) < most {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		next := m.choose(scores, len(out) == 0)
		if next == m.end {
			break
		}
		out = append(out, next)
		scores, err = m.step(sound, caches, []int{next}, position)
		position++
	}
	return out, err
}

// choose returns the most likely token that may be written: ordinary tokens and the end.
func (m *Model) choose(scores []float32, first bool) int {
	banned := map[int]bool{}
	for _, id := range m.suppress {
		banned[id] = true
	}
	if first {
		for _, id := range m.beginSuppress {
			banned[id] = true
		}
	}
	best, top := m.end, float32(math.Inf(-1))
	for id, s := range scores[:m.end+1] {
		if !banned[id] && s > top {
			best, top = id, s
		}
	}
	return best
}

// encoded is what the encoder heard, as keys and values of the cross attention of every block:
// [1, steps, width] each.
type encoded struct{ keys, values []*tensor.Tensor }

// encode computes the log-mel spectrogram of up to 30 seconds and runs the encoder.
func (m *Model) encode(samples []float32) (*encoded, error) {
	t := grad.NewTape(grad.NoGrad(), grad.Workers(m.workers))
	cut, _ := tensor.FromSlice(windows(samples), frames, window) // the sizes fit
	spectrum := t.Linear(t.Const(cut), t.Const(m.basis), nil)
	bands := len(m.filters)
	mel, _ := tensor.FromSlice(logMel(spectrum.Data(), m.filters), bands, frames)
	// The first convolution: [frames, bands·3], the second with stride 2.
	h := t.GELU(t.Linear(t.Const(columnsOf(mel.Data(), bands, frames, 1, false)), t.Const(m.conv1.w), t.Const(m.conv1.b)))
	h = t.GELU(t.Linear(t.Const(columnsOf(h.Data(), m.width, frames, 2, true)), t.Const(m.conv2.w), t.Const(m.conv2.b)))
	h = t.Add(t.Reshape(h, 1, frames/2, m.width), t.Const(m.encoderPositions))
	for _, b := range m.encoder {
		x := m.layerNorm(t, h, b.selfNorm)
		q, k, v := m.linear(t, x, b.query), m.linear(t, x, b.key), m.linear(t, x, b.value)
		h = t.Add(h, m.linear(t, t.AttentionWith(q, k, v, grad.AttentionConfig{Heads: m.heads}), b.out))
		h = t.Add(h, m.dense(t, h, b))
	}
	h = m.layerNorm(t, h, m.encoderNorm)
	e := &encoded{}
	keep := func(x *grad.Var) *tensor.Tensor {
		out, _ := tensor.FromSlice(slices.Clone(x.Data()), 1, frames/2, m.width) // nil if the tape failed
		return out
	}
	for _, b := range m.decoder {
		e.keys, e.values = append(e.keys, keep(m.linear(t, h, b.crossKey))), append(e.values, keep(m.linear(t, h, b.crossValue)))
	}
	if err := t.Err(); err != nil {
		return nil, fmt.Errorf("speech: %w", err)
	}
	return e, nil
}

// columnsOf returns the inputs of a convolution over three steps with a border of one zero
// as rows of a dense layer: [steps/stride, channels·3]. x is [channels, steps], or [steps,
// channels] if rows is true.
func columnsOf(x []float32, channels, steps, stride int, rows bool) *tensor.Tensor {
	n := steps / stride
	out, _ := tensor.New(n, channels*3) // the sizes fit
	d := out.Data()
	for o := range n {
		for k := range 3 {
			s := o*stride + k - 1
			if s < 0 || s >= steps {
				continue
			}
			for c := range channels {
				if rows {
					d[o*channels*3+c*3+k] = x[s*channels+c]
				} else {
					d[o*channels*3+c*3+k] = x[c*steps+s]
				}
			}
		}
	}
	return out
}

func newCaches(n int) []*grad.KeyCache {
	out := make([]*grad.KeyCache, n)
	for i := range out {
		out[i] = &grad.KeyCache{}
	}
	return out
}

// step reads new tokens at the given position and returns the scores of the next one.
func (m *Model) step(sound *encoded, caches []*grad.KeyCache, tokens []int, position int) ([]float32, error) {
	if position+len(tokens) > m.most {
		return nil, fmt.Errorf("speech: the model reads at most %d tokens", m.most)
	}
	t := grad.NewTape(grad.NoGrad(), grad.Workers(m.workers))
	x, _ := tensor.New(1, len(tokens)) // tokens are not empty
	for i, token := range tokens {
		x.Data()[i] = float32(token)
	}
	positions, _ := tensor.FromSlice(m.decoderPositions.Data()[position*m.width:(position+len(tokens))*m.width], 1, len(tokens), m.width)
	h := t.Add(t.Embedding(t.Const(m.embedding), t.Const(x)), t.Const(positions))
	for i, b := range m.decoder {
		x := m.layerNorm(t, h, b.selfNorm)
		q, k, v := m.linear(t, x, b.query), m.linear(t, x, b.key), m.linear(t, x, b.value)
		h = t.Add(h, m.linear(t, t.AttentionCached(q, k, v, caches[i], grad.AttentionConfig{Heads: m.heads, Causal: true}), b.out))
		x = m.layerNorm(t, h, b.crossNorm)
		a := t.AttentionWith(m.linear(t, x, b.crossQuery), t.Const(sound.keys[i]), t.Const(sound.values[i]), grad.AttentionConfig{Heads: m.heads})
		h = t.Add(h, m.linear(t, a, b.crossOut))
		h = t.Add(h, m.dense(t, h, b))
	}
	h = m.layerNorm(t, t.Select(h, 1, len(tokens)-1), m.decoderNorm)
	scores := t.Linear(h, t.Const(m.embedding), nil)
	if err := t.Err(); err != nil {
		return nil, fmt.Errorf("speech: %w", err)
	}
	return scores.Data(), nil
}

func (m *Model) layerNorm(t *grad.Tape, x *grad.Var, n norm) *grad.Var {
	return t.LayerNormWith(x, t.Const(n.gain), t.Const(n.shift), 1e-5)
}

func (m *Model) linear(t *grad.Tape, x *grad.Var, d dense) *grad.Var {
	var b *grad.Var
	if d.b != nil {
		b = t.Const(d.b)
	}
	return t.Linear(x, t.Const(d.w), b)
}

// dense is the dense part of a block, without the residual.
func (m *Model) dense(t *grad.Tape, h *grad.Var, b layer) *grad.Var {
	x := m.layerNorm(t, h, b.denseNorm)
	return m.linear(t, t.GELU(m.linear(t, x, b.up)), b.down)
}
