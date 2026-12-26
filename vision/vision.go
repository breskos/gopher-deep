// Package vision runs pretrained models that understand images and texts together, such as
// CLIP: they turn both into vectors of the same space, so that a photo and a sentence that
// describes it lie close together. That searches photos with words, sorts them into classes
// that are only named, never trained, and finds similar photos.
//
//	m, err := vision.Load("clip-vit-base-patch32", vision.Config{})
//	photo, err := m.Image(ctx, img)
//	words, err := m.Text(ctx, "a dog on the beach")
//	similarity := vision.Similarity(photo, words)
//
//	shares, err := m.Classify(ctx, img, []string{"a photo of a cat", "a photo of a dog"})
//
// Load reads a Hugging Face model folder with config.json, tokenizer.json and model.safetensors or pytorch_model.bin.
package vision

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"image"
	"math"
	"os"
	"path/filepath"
	"runtime"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/weights"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrModel is returned when a folder does not hold a model that this package can compute.
var ErrModel = errors.New("vision: unsupported model")

// Info describes a model.
type Info struct {
	// Architecture is "clip".
	Architecture string
	// Width is the number of values of a vector.
	Width int
	// ImageSize is the width and height in pixels that images are scaled to.
	ImageSize int
	// Tokens is the largest number of tokens of a text, the two special ones included.
	// Longer texts lose their end.
	Tokens int
	// Weights is the number of weights.
	Weights int
}

// Config changes what Load builds. The zero value of every field selects its default.
type Config struct {
	// Workers is the number of goroutines that compute at the same time. Zero uses all
	// cores; 1 suits a server that answers many requests at once.
	Workers int
}

// Model is a pretrained model of images and texts. It is safe for concurrent use.
type Model struct {
	workers int
	info    Info
	words   *data.Vocabulary
	start   int // the token before a text
	end     int // the token after it, whose values describe the text
	text    tower
	images  tower
	// patch embeds the squares of an image: [width, 3, patch, patch].
	patch, class *tensor.Tensor
	patchSize    int
	mean, dev    [3]float32
	textProject  *tensor.Tensor // [Width, width of the text]
	imageProject *tensor.Tensor // [Width, width of the images]
	scale        float64        // multiplies the similarities in Classify
}

// tower is a transformer: one of texts, one of images.
type tower struct {
	embedding         *tensor.Tensor // tokens: [vocabulary, width]; nil for images
	positions         *tensor.Tensor // [steps, width]
	before            *norm          // after the embedding (images), or nil
	blocks            []layer
	after             norm // the final norm
	heads             int
	epsilon           float64
	quick             bool // GELU as x·sigmoid(1.702·x)
	causal            bool
	width, dense, max int
}

type norm struct{ gain, shift *tensor.Tensor }

type layer struct {
	norm1, norm2           norm
	query, key, value, out dense
	up, down               dense
}

type dense struct{ w, b *tensor.Tensor }

// config is config.json of a CLIP model.
type config struct {
	Type       string      `json:"model_type"`
	Projection int         `json:"projection_dim"`
	Scale      float64     `json:"logit_scale_init_value"`
	Text       towerConfig `json:"text_config"`
	Vision     towerConfig `json:"vision_config"`
}

type towerConfig struct {
	Width     int     `json:"hidden_size"`
	Dense     int     `json:"intermediate_size"`
	Heads     int     `json:"num_attention_heads"`
	Blocks    int     `json:"num_hidden_layers"`
	Positions int     `json:"max_position_embeddings"`
	Entries   int     `json:"vocab_size"`
	Act       string  `json:"hidden_act"`
	Epsilon   float64 `json:"layer_norm_eps"`
	ImageSize int     `json:"image_size"`
	Patch     int     `json:"patch_size"`
}

// preprocess is preprocessor_config.json.
type preprocess struct {
	Mean []float64 `json:"image_mean"`
	Std  []float64 `json:"image_std"`
}

// Load reads a CLIP model from a Hugging Face model folder with config.json, tokenizer.json and
// model.safetensors or pytorch_model.bin, and preprocessor_config.json if there is one. Weights in 16 bits are
// widened to 32.
func Load(path string, cfg Config) (*Model, error) {
	if cfg.Workers < 0 {
		return nil, fmt.Errorf("vision: %d workers", cfg.Workers)
	}
	if cfg.Workers == 0 {
		cfg.Workers = runtime.GOMAXPROCS(0)
	}
	m, err := load(path)
	if err != nil {
		return nil, fmt.Errorf("vision: %s: %w", path, err)
	}
	m.workers = cfg.Workers
	return m, nil
}

func load(path string) (_ *Model, err error) {
	var c config
	if err := readJSON(filepath.Join(path, "config.json"), &c); err != nil {
		return nil, err
	}
	if c.Type != "clip" {
		return nil, fmt.Errorf("%w: model_type %q; known is clip", ErrModel, c.Type)
	}
	t, v := c.Text, c.Vision
	t.Width, t.Dense, t.Heads, t.Blocks = cmp.Or(t.Width, 512), cmp.Or(t.Dense, 2048), cmp.Or(t.Heads, 8), cmp.Or(t.Blocks, 12)
	t.Positions, t.Entries = cmp.Or(t.Positions, 77), cmp.Or(t.Entries, 49408)
	v.Width, v.Dense, v.Heads, v.Blocks = cmp.Or(v.Width, 768), cmp.Or(v.Dense, 3072), cmp.Or(v.Heads, 12), cmp.Or(v.Blocks, 12)
	v.ImageSize, v.Patch = cmp.Or(v.ImageSize, 224), cmp.Or(v.Patch, 32)
	for _, s := range []*towerConfig{&t, &v} {
		s.Act, s.Epsilon = cmp.Or(s.Act, "quick_gelu"), cmp.Or(s.Epsilon, 1e-5)
		if s.Act != "quick_gelu" && s.Act != "gelu" {
			return nil, fmt.Errorf("%w: activation %q", ErrModel, s.Act)
		}
		if s.Width < 1 || s.Width > 1<<14 || s.Heads < 1 || s.Width%s.Heads != 0 || s.Blocks < 1 || s.Blocks > 200 || s.Dense < 1 || s.Dense > 1<<16 || !(s.Epsilon > 0) {
			return nil, fmt.Errorf("%w: %d blocks of width %d with %d heads", ErrModel, s.Blocks, s.Width, s.Heads)
		}
	}
	if v.Patch < 1 || v.ImageSize < v.Patch || v.ImageSize%v.Patch != 0 || v.ImageSize > 4096 || t.Positions < 3 || t.Positions > 1<<14 {
		return nil, fmt.Errorf("%w: images of %d pixels in squares of %d, %d tokens", ErrModel, v.ImageSize, v.Patch, t.Positions)
	}
	words, err := data.ReadTokenizer(filepath.Join(path, "tokenizer.json"))
	if err != nil {
		return nil, err
	}
	special := words.Special()
	start, ok1 := special["<|startoftext|>"]
	end, ok2 := special["<|endoftext|>"]
	if !ok1 || !ok2 {
		return nil, fmt.Errorf("%w: tokenizer.json has no <|startoftext|> and <|endoftext|>", ErrModel)
	}
	f, err := weights.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	r := reader{f: f}
	steps := (v.ImageSize / v.Patch) * (v.ImageSize / v.Patch)
	m := &Model{
		words: words, start: start, end: end, patchSize: v.Patch,
		mean: [3]float32{0.48145466, 0.4578275, 0.40821073}, dev: [3]float32{0.26862954, 0.26130258, 0.27577711},
	}
	var pre preprocess
	if err := readJSON(filepath.Join(path, "preprocessor_config.json"), &pre); err != nil && !errors.Is(err, os.ErrNotExist) {
		return nil, err
	}
	if len(pre.Mean) == 3 && len(pre.Std) == 3 {
		for i := range 3 {
			if !(pre.Std[i] > 0) {
				return nil, fmt.Errorf("%w: deviation %v of the colors", ErrModel, pre.Std)
			}
			m.mean[i], m.dev[i] = float32(pre.Mean[i]), float32(pre.Std[i])
		}
	}
	m.text = r.tower("text_model.", t, t.Positions, true)
	m.text.embedding = r.read("text_model.embeddings.token_embedding.weight", t.Entries, t.Width)
	m.images = r.tower("vision_model.", v, steps+1, false)
	m.images.before = &norm{r.read("vision_model.pre_layrnorm.weight", v.Width), r.read("vision_model.pre_layrnorm.bias", v.Width)}
	m.patch = r.read("vision_model.embeddings.patch_embedding.weight", v.Width, 3, v.Patch, v.Patch)
	m.class = r.read("vision_model.embeddings.class_embedding", v.Width)
	project := cmp.Or(c.Projection, 512)
	m.textProject = r.read("text_projection.weight", project, t.Width)
	m.imageProject = r.read("visual_projection.weight", project, v.Width)
	m.scale = math.Exp(cmp.Or(c.Scale, 2.6592))
	if f.Has("logit_scale") {
		if s := r.read("logit_scale"); s != nil {
			m.scale = math.Exp(float64(s.Data()[0]))
		}
	}
	if r.err != nil {
		return nil, r.err
	}
	if t.Entries < words.Len() {
		return nil, fmt.Errorf("%w: %d tokens in tokenizer.json, %d in the model", ErrModel, words.Len(), t.Entries)
	}
	m.info = Info{Architecture: "clip", Width: project, ImageSize: v.ImageSize, Tokens: t.Positions, Weights: r.weights}
	return m, nil
}

// reader reads tensors and keeps the first error.
type reader struct {
	f       weights.File
	err     error
	weights int
}

// read returns the tensor called name, which must have the given shape. A shape [1] also
// matches a single value without dimensions.
func (r *reader) read(name string, shape ...int) *tensor.Tensor {
	if r.err != nil {
		return nil
	}
	values, got, err := r.f.Float32(name)
	if err != nil {
		r.err = fmt.Errorf("%w: %s: %w", ErrModel, name, err)
		return nil
	}
	if len(shape) == 0 && len(values) == 1 {
		shape = []int{1}
		got = shape
	}
	if !sameShape(got, shape) {
		r.err = fmt.Errorf("%w: %s has the shape %v, not %v", ErrModel, name, got, shape)
		return nil
	}
	t, _ := tensor.FromSlice(values, shape...) // the shape is that of the values, with positive sizes
	r.weights += len(values)
	return t
}

func sameShape(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}

func (r *reader) dense(name string, out, in int) dense {
	return dense{r.read(name+".weight", out, in), r.read(name+".bias", out)}
}

func (r *reader) norm(name string, width int) norm {
	return norm{r.read(name+".weight", width), r.read(name+".bias", width)}
}

// tower reads a transformer with the given prefix.
func (r *reader) tower(prefix string, c towerConfig, steps int, causal bool) tower {
	t := tower{
		heads: c.Heads, epsilon: c.Epsilon, quick: c.Act == "quick_gelu", causal: causal,
		width: c.Width, dense: c.Dense, max: steps, blocks: make([]layer, c.Blocks),
	}
	t.positions = r.read(prefix+"embeddings.position_embedding.weight", steps, c.Width)
	for i := range t.blocks {
		b := fmt.Sprintf("%sencoder.layers.%d.", prefix, i)
		t.blocks[i] = layer{
			norm1: r.norm(b+"layer_norm1", c.Width), norm2: r.norm(b+"layer_norm2", c.Width),
			query: r.dense(b+"self_attn.q_proj", c.Width, c.Width), key: r.dense(b+"self_attn.k_proj", c.Width, c.Width),
			value: r.dense(b+"self_attn.v_proj", c.Width, c.Width), out: r.dense(b+"self_attn.out_proj", c.Width, c.Width),
			up: r.dense(b+"mlp.fc1", c.Dense, c.Width), down: r.dense(b+"mlp.fc2", c.Width, c.Dense),
		}
	}
	name := "final_layer_norm"
	if !causal {
		name = "post_layernorm"
	}
	t.after = r.norm(prefix+name, c.Width)
	return t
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
	return fmt.Sprintf("%s: vectors of %d values, images of %d pixels, %d tokens, %.1f million weights",
		m.info.Architecture, m.info.Width, m.info.ImageSize, m.info.Tokens, float64(m.info.Weights)/1e6)
}

// Text returns the vector of a text, with length 1. Texts with more than Info().Tokens-2
// tokens lose their end. CLIP compares best with sentences like those under photos, such as
// "a photo of a dog".
func (m *Model) Text(ctx context.Context, text string) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	tokens := m.words.EncodeText(text)
	tokens = append([]int{m.start}, tokens[:min(len(tokens), m.info.Tokens-2)]...)
	tokens = append(tokens, m.end)
	x, _ := tensor.New(1, len(tokens)) // tokens are not empty
	for i, token := range tokens {
		x.Data()[i] = float32(token)
	}
	t := grad.NewTape(grad.NoGrad(), grad.Workers(m.workers))
	h := t.Embedding(t.Const(m.text.embedding), t.Const(x))
	h = t.Add(h, t.Const(rows(m.text.positions, len(tokens))))
	h = m.text.forward(t, h)
	h = t.Select(h, 1, len(tokens)-1) // the values of the end token
	return m.vector(t, h, m.textProject)
}

// Image returns the vector of an image, with length 1. The image is scaled so that its
// shorter side has Info().ImageSize pixels and cut to a square in the middle, exactly as the
// model saw its photos in training.
func (m *Model) Image(ctx context.Context, img image.Image) ([]float32, error) {
	if err := ctx.Err(); err != nil {
		return nil, err
	}
	size := m.info.ImageSize
	if img == nil || img.Bounds().Empty() {
		return nil, errors.New("vision: Image needs an image that is not empty")
	}
	pixels, _ := tensor.FromSlice(pixels(img, size), 3, size, size) // the sizes fit
	plane := size * size
	for c := range 3 {
		part := pixels.Data()[c*plane : (c+1)*plane]
		for i, v := range part {
			part[i] = (v - m.mean[c]) / m.dev[c]
		}
	}
	x, _ := pixels.Reshape(1, 3, size, size)
	t := grad.NewTape(grad.NoGrad(), grad.Workers(m.workers))
	h := t.Conv2D(t.Const(x), t.Const(m.patch), nil, m.patchSize, 0) // [1, width, n, n]
	width := m.images.width
	h = t.Transpose(t.Reshape(h, 1, width, -1), 1, 2) // [1, steps, width]
	class, _ := m.class.Reshape(1, 1, width)
	h = t.Concat(1, t.Const(class), h)
	h = t.Add(h, t.Const(m.images.positions))
	h = t.LayerNormWith(h, t.Const(m.images.before.gain), t.Const(m.images.before.shift), m.images.epsilon)
	h = m.images.forward(t, h)
	h = t.Select(h, 1, 0) // the class token
	return m.vector(t, h, m.imageProject)
}

// vector normalizes the selected values, projects them and scales them to length 1.
func (m *Model) vector(t *grad.Tape, h *grad.Var, project *tensor.Tensor) ([]float32, error) {
	y := t.Linear(h, t.Const(project), nil)
	if err := t.Err(); err != nil {
		return nil, fmt.Errorf("vision: %w", err)
	}
	return unit(y.Data()), nil
}

// forward runs the blocks and the final norm. The image tower applies its final norm only to
// the class token; normalizing all rows gives the same values for it.
func (w *tower) forward(t *grad.Tape, h *grad.Var) *grad.Var {
	c := func(x *tensor.Tensor) *grad.Var { return t.Const(x) }
	for _, b := range w.blocks {
		x := t.LayerNormWith(h, c(b.norm1.gain), c(b.norm1.shift), w.epsilon)
		q := t.Linear(x, c(b.query.w), c(b.query.b))
		k := t.Linear(x, c(b.key.w), c(b.key.b))
		v := t.Linear(x, c(b.value.w), c(b.value.b))
		a := t.AttentionWith(q, k, v, grad.AttentionConfig{Heads: w.heads, Causal: w.causal})
		h = t.Add(h, t.Linear(a, c(b.out.w), c(b.out.b)))
		x = t.LayerNormWith(h, c(b.norm2.gain), c(b.norm2.shift), w.epsilon)
		x = t.Linear(x, c(b.up.w), c(b.up.b))
		if w.quick {
			x = t.Mul(x, t.Sigmoid(t.Scale(x, 1.702)))
		} else {
			x = t.GELU(x)
		}
		h = t.Add(h, t.Linear(x, c(b.down.w), c(b.down.b)))
	}
	return t.LayerNormWith(h, c(w.after.gain), c(w.after.shift), w.epsilon)
}

// rows returns the first n rows of a table [steps, width] as [1, n, width].
func rows(table *tensor.Tensor, n int) *tensor.Tensor {
	width := table.Shape()[1]
	out, _ := tensor.FromSlice(table.Data()[:n*width], 1, n, width)
	return out
}

// unit returns v scaled to length 1.
func unit(v []float32) []float32 {
	sum := 0.0
	for _, x := range v {
		sum += float64(x) * float64(x)
	}
	norm := math.Sqrt(sum)
	if norm == 0 {
		norm = 1
	}
	out := make([]float32, len(v))
	for i, x := range v {
		out[i] = float32(float64(x) / norm)
	}
	return out
}

// Similarity returns the cosine similarity of two vectors of the same model, from -1 to 1;
// for vectors of length 1, as Image and Text return them, it is their dot product.
func Similarity(a, b []float32) float64 {
	if len(a) != len(b) {
		return 0
	}
	sum := 0.0
	for i := range a {
		sum += float64(a[i]) * float64(b[i])
	}
	return sum
}

// Classify returns for every label the share, from 0 to 1, with which it describes the image
// best; the shares add up to 1. Labels like "a photo of a dog" work better than "dog".
func (m *Model) Classify(ctx context.Context, img image.Image, labels []string) ([]float64, error) {
	if len(labels) == 0 {
		return nil, errors.New("vision: Classify needs labels")
	}
	photo, err := m.Image(ctx, img)
	if err != nil {
		return nil, err
	}
	scores := make([]float64, len(labels))
	top := math.Inf(-1)
	for i, label := range labels {
		words, err := m.Text(ctx, label)
		if err != nil {
			return nil, err
		}
		scores[i] = m.scale * Similarity(photo, words)
		top = max(top, scores[i])
	}
	sum := 0.0
	for i := range scores {
		scores[i] = math.Exp(scores[i] - top)
		sum += scores[i]
	}
	for i := range scores {
		scores[i] /= sum
	}
	return scores, nil
}
