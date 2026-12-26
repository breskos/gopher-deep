// Package language runs language models such as Llama, Qwen, Mistral and SmolLM: it answers
// questions, continues and classifies texts, and adapts a model to texts of your own.
//
//	m, err := language.Load("SmolLM2-135M-Instruct-Q8_0.gguf", language.Config{})
//	answer, err := m.Chat(ctx, []language.Message{{Role: "user", Text: "Why is the sky blue?"}}, language.Options{})
//	fmt.Println(answer.Text)
//
// The weights keep 4 or 8 bits in memory, so a model with a billion weights needs about
// 0.6 or 1.2 GB. Config.Device runs the model on a graphics card. Options.Schema and Options.Tools
// give answers in JSON and calls of functions, and Model.Embed turns a text into a vector.
//
// A Model does not change and can be used by many goroutines. A Session remembers a
// conversation, Model.Adapt trains small corrections of the weights, and NewHandler answers
// over HTTP.
package language

import (
	"context"
	"errors"
	"fmt"
	"math"
	"path/filepath"
	"runtime"
	"slices"
	"strings"
	"sync"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

var (
	// ErrModel reports files that do not hold a model this package can run.
	ErrModel = errors.New("language: unsupported model")
	// ErrTooLong reports a text that does not fit in the context of the model.
	ErrTooLong = errors.New("language: text too long")
	// ErrTemplate reports a model whose way of writing conversations is unknown.
	ErrTemplate = errors.New("language: no known template for conversations; set Config.Template, or use Generate if the model only continues texts")
)

// Config configures Load. The zero value suits most models.
type Config struct {
	// Bits is the number of bits per weight, 4 or 8. Fewer bits are smaller and faster but
	// less exact. Zero follows the file: 4 for files with up to 4 bits, otherwise 8.
	Bits int
	// Context is the largest number of tokens that the model sees at once, question and
	// answer together. Memory grows only with the tokens that are really used. Zero is
	// the limit of the model.
	Context int
	// Template writes conversations in the way the model has learned. Nil recognizes the
	// usual ones.
	Template Template
	// Tokenizer replaces the one in the file.
	Tokenizer *data.Vocabulary
	// Workers is the number of goroutines that compute at the same time. Zero uses
	// GOMAXPROCS.
	Workers int
	// Device writes on a graphics card, such as one of the module gpu: the weights move there
	// once, and the keys and values of every conversation stay there. Adapting and learning
	// from preferences stay on the processor. Nil writes on the processor.
	Device grad.Device
	// MemoryBits is 8 to keep what a conversation remembers, the keys and values of attention,
	// in 8 bits: a quarter of the memory, so that four times as many tokens or conversations
	// fit, with answers that change only a little. It keeps them on the processor even with a
	// Device. Zero or 32 keeps them in float32.
	MemoryBits int
}

// Model is a language model.
type Model struct {
	info     Info
	cfg      Config
	words    *data.Vocabulary
	template Template
	// render runs the template of the model file if no Template knows it, or is nil.
	render  func([]Message, bool) ([]Part, error)
	ends    []int // tokens that end an answer
	bos     []int // tokens before every text
	special map[string]int
	texts   *tokenTexts // for Options.Schema

	heads, keyHeads, size int // size is that of a head
	epsilon               float64
	speeds                []float64
	// local are the speeds of the blocks with a window if they differ (Gemma 3), or nil.
	local []float64
	// scale multiplies the scores of attention instead of 1/sqrt(size) if it is not zero, and
	// grow the embedding if it is not zero.
	scale, grow float64
	// tanh computes GELU with tanh instead of SiLU in the dense parts.
	tanh bool
	// residual multiplies what the parts of a block add, divide divides the scores of the
	// tokens, if not zero (Granite). after normalizes queries and keys over all heads (OLMo 2).
	residual, divide  float64
	after             bool
	embedding, output *grad.PackedWeights
	norm              *tensor.Tensor
	blocks            []block
	adapter           *adapter // nil without
	together          *together
	// spare holds sessions for the methods of Model that answer one call, so that their
	// memory is reused instead of collected after every call.
	spare *sync.Pool
}

// Info describes a model.
type Info struct {
	Name         string
	Architecture string // such as "llama"
	Blocks       int
	Width        int
	Context      int // the largest number of tokens at once, see Config
	Weights      int // their number
	Bytes        int // memory for the weights
	// Pooling tells how Embed joins the tokens of a text: "mean", "first" or "last". Models
	// made for embeddings say it in their files.
	Pooling string
}

// block is one block of the network: attention, then a dense part with a gate.
type block struct {
	attentionNorm, denseNorm *tensor.Tensor
	queryNorm, keyNorm       *tensor.Tensor // nil if the model has none
	// postAttention and postDense normalize the results of attention and of the dense part
	// before they are added (Gemma), or are nil.
	postAttention, postDense *tensor.Tensor
	still                    bool            // the block does not turn the positions
	window                   int             // the keys that a token sees, or zero for all
	linears                  [linears]linear // without gate, up and down if there are experts
	moe                      *experts        // nil without
}

// The dense layers of a block.
const (
	query = iota
	key
	value
	output
	gate
	up
	down
	linears
)

var linearNames = [linears]string{"query", "key", "value", "output", "gate", "up", "down"}

type linear struct {
	w *grad.PackedWeights
	b *tensor.Tensor // or nil
}

// Info returns the size and the name of the model.
func (m *Model) Info() Info { return m.info }

// Vocabulary returns the tokenizer of the model.
func (m *Model) Vocabulary() *data.Vocabulary { return m.words }

// String describes the model in one line.
func (m *Model) String() string {
	i := m.info
	return fmt.Sprintf("%s: %s, %d blocks of width %d, %.4g million weights in %.0f MB, up to %d tokens",
		i.Name, i.Architecture, i.Blocks, i.Width, float64(i.Weights)/1e6, float64(i.Bytes)/(1<<20), i.Context)
}

// Load reads a model from a GGUF file, or from a Hugging Face model folder with config.json,
// tokenizer.json and one or several files *.safetensors. It knows the architectures of Llama
// (also SmolLM, TinyLlama and Mistral), Qwen 2, Qwen 2.5 and Qwen 3, Gemma 3, Granite, SmolLM3,
// OLMo 2, those with experts: Mixtral, Qwen 2 and Qwen 3 with experts, and Phi 3 with up to
// 4096 tokens.
func Load(path string, cfg Config) (*Model, error) {
	if cfg.Bits != 0 && cfg.Bits != 4 && cfg.Bits != 8 || cfg.Context < 0 || cfg.Workers < 0 || cfg.MemoryBits != 0 && cfg.MemoryBits != 8 && cfg.MemoryBits != 32 {
		return nil, fmt.Errorf("language: %d bits, context %d, %d workers or memory of %d bits are not possible", cfg.Bits, cfg.Context, cfg.Workers, cfg.MemoryBits)
	}
	if cfg.Workers == 0 {
		cfg.Workers = runtime.GOMAXPROCS(0)
	}
	var s source
	var err error
	if strings.EqualFold(filepath.Ext(path), ".gguf") {
		s, err = openGGUF(path, cfg)
	} else {
		s, err = openFolder(path, cfg)
	}
	if err != nil {
		return nil, err
	}
	if s.describe().architecture == "phi3" {
		s = fused{s}
	}
	m, err := load(s, cfg)
	if e := s.close(); err == nil {
		err = e
	}
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return m, nil
}

// row is what a sequence of tokens needs: the turns of its positions, and the caches of
// what it has seen, one per block, or nil.
type row struct {
	turns  *turns
	caches []grad.KeyCache
}

// forward computes the last hidden values [n, steps, width] for tokens x [n, steps]. With
// one row, it applies to all n; otherwise there is one row for every sequence, and they
// share the dense layers, which read the weights once for all. ad may be nil.
func (m *Model) forward(t *grad.Tape, x *grad.Var, rows []row, ad *adapter) *grad.Var {
	x = t.EmbeddingPacked(m.embedding, x)
	if m.grow != 0 {
		x = t.Scale(x, m.grow)
	}
	for i := range m.blocks {
		step := func(t *grad.Tape, x *grad.Var) *grad.Var { return m.block(t, x, i, rows, ad) }
		if ad != nil && ad.recompute && t.Records() {
			x = t.Recompute(x, step)
		} else {
			x = step(t, x)
		}
	}
	if t.Err() != nil {
		return x
	}
	return t.RMSNorm(x, t.Const(m.norm), m.epsilon)
}

func (m *Model) block(t *grad.Tape, x *grad.Var, i int, rows []row, ad *adapter) *grad.Var {
	b := &m.blocks[i]
	layer := func(kind int, x *grad.Var) *grad.Var {
		l := b.linears[kind]
		var bias *grad.Var
		if l.b != nil {
			bias = t.Const(l.b)
		}
		y := t.LinearPacked(x, l.w, bias)
		if ad != nil {
			y = ad.add(t, i, kind, x, y)
		}
		return y
	}
	h := m.before(t, x, b.attentionNorm)
	q, k, v := layer(query, h), layer(key, h), layer(value, h)
	switch {
	case b.queryNorm != nil && m.after:
		q, k = t.RMSNorm(q, t.Const(b.queryNorm), m.epsilon), t.RMSNorm(k, t.Const(b.keyNorm), m.epsilon)
	case b.queryNorm != nil:
		q, k = m.normHeads(t, q, b.queryNorm), m.normHeads(t, k, b.keyNorm)
	}
	cfg := grad.AttentionConfig{Heads: m.heads, KeyHeads: m.keyHeads, Causal: true, Window: b.window, Scale: m.scale}
	attend := func(r row, q, k, v *grad.Var) *grad.Var {
		if !b.still {
			angles := r.turns.of(b.window > 0)
			q, k = t.RotaryWith(q, angles), t.RotaryWith(k, angles)
		}
		if r.caches != nil {
			return t.AttentionCached(q, k, v, &r.caches[i], cfg)
		}
		return t.AttentionWith(q, k, v, cfg)
	}
	if len(rows) == 1 {
		h = attend(rows[0], q, k, v)
	} else {
		parts := make([]*grad.Var, len(rows))
		for n, r := range rows {
			parts[n] = attend(r, t.Slice(q, 0, n, n+1), t.Slice(k, 0, n, n+1), t.Slice(v, 0, n, n+1))
		}
		h = t.Concat(0, parts...)
	}
	x = t.Add(x, m.added(t, layer(output, h), b.postAttention))
	h = m.before(t, x, b.denseNorm)
	if b.moe != nil {
		return t.Add(x, m.added(t, m.mixture(t, b.moe, h), nil))
	}
	g := layer(gate, h)
	if m.tanh {
		g = geluTanh(t, g)
	} else {
		g = t.SiLU(g)
	}
	return t.Add(x, m.added(t, layer(down, t.Mul(g, layer(up, h))), b.postDense))
}

// before normalizes the input of a part, if gain is not nil.
func (m *Model) before(t *grad.Tape, x *grad.Var, gain *tensor.Tensor) *grad.Var {
	if gain == nil {
		return x
	}
	return t.RMSNorm(x, t.Const(gain), m.epsilon)
}

// added prepares a result before it is added: normalized if gain is not nil, and multiplied
// by the residual factor of Granite.
func (m *Model) added(t *grad.Tape, y *grad.Var, gain *tensor.Tensor) *grad.Var {
	if gain != nil {
		y = t.RMSNorm(y, t.Const(gain), m.epsilon)
	}
	if m.residual != 0 && m.residual != 1 {
		y = t.Scale(y, m.residual)
	}
	return y
}

// geluTanh is GELU as Gemma computes it: x/2·(1 + tanh(sqrt(2/π)·(x + 0.044715·x³))).
func geluTanh(t *grad.Tape, x *grad.Var) *grad.Var {
	inner := t.Scale(t.Add(x, t.Scale(t.Mul(t.Mul(x, x), x), 0.044715)), math.Sqrt(2/math.Pi))
	return t.Mul(t.Scale(x, 0.5), t.AddScalar(t.Tanh(inner), 1))
}

// turns holds the turns of the positions for the blocks, and for those with a window if they
// turn at other speeds.
type turns struct{ all, local *grad.Angles }

func (m *Model) newTurns(first, steps int) *turns {
	r := &turns{all: grad.NewAngles(first, steps, m.speeds)}
	if m.local != nil {
		r.local = grad.NewAngles(first, steps, m.local)
	}
	return r
}

func (r *turns) move(first, steps int) {
	r.all.Move(first, steps)
	if r.local != nil {
		r.local.Move(first, steps)
	}
}

// of returns the turns for a block.
func (r *turns) of(window bool) *grad.Angles {
	if window && r.local != nil {
		return r.local
	}
	return r.all
}

// normHeads normalizes every head on its own.
func (m *Model) normHeads(t *grad.Tape, x *grad.Var, gain *tensor.Tensor) *grad.Var {
	if t.Err() != nil {
		return x
	}
	shape := slices.Clone(x.Shape())
	return t.Reshape(t.RMSNorm(t.Reshape(x, -1, m.size), t.Const(gain), m.epsilon), shape...)
}

// scores computes the scores of all tokens from hidden values.
func (m *Model) scores(t *grad.Tape, x *grad.Var) *grad.Var {
	y := t.LinearPacked(x, m.output, nil)
	if m.divide != 0 && m.divide != 1 {
		y = t.Scale(y, 1/m.divide)
	}
	return y
}

// Generate continues a text. For questions to a model that has learned to answer, use Chat.
func (m *Model) Generate(ctx context.Context, prompt string, o Options) (Answer, error) {
	s := m.borrow()
	defer m.giveBack(s)
	return s.Generate(ctx, prompt, o)
}

// Chat answers the last message of a conversation. The roles are "system" for instructions
// at the start, "user" and "assistant" for earlier answers.
func (m *Model) Chat(ctx context.Context, messages []Message, o Options) (Answer, error) {
	s := m.borrow()
	defer m.giveBack(s)
	return s.Chat(ctx, messages, o)
}

// Choose returns how likely each of the options is as the answer to a conversation, compared
// with the others; together they reach 1. So a model classifies texts without training: ask
// for the class and pass the names of the classes. A model without a template sees the
// messages as one text that the options continue.
func (m *Model) Choose(ctx context.Context, messages []Message, options []string) ([]float64, error) {
	s := m.borrow()
	defer m.giveBack(s)
	return s.Choose(ctx, messages, options)
}

// borrow returns an empty session for one call. A session that read a long text holds the
// memory of the model for it, which for large models is far more than the text itself.
func (m *Model) borrow() *Session {
	if s, ok := m.spare.Get().(*Session); ok && s.m == m {
		return s
	}
	return m.NewSession()
}

// giveBack empties a session of borrow, so that the next call starts as with a new one.
func (m *Model) giveBack(s *Session) {
	s.cut(0)
	s.Messages = nil
	if s.draft != nil {
		s.draft.cut(0)
	}
	m.spare.Put(s)
}

// Perplexity tells how surprising a text is for the model: with 10, it wavers between 10
// tokens on average before every token. Lower is better. Compare models and adapted
// versions with it on texts that they have not seen in training; the models must share
// their tokenizer.
func (m *Model) Perplexity(ctx context.Context, text string) (float64, error) {
	tokens := m.words.Encode(text)
	if len(tokens) < 2 {
		return 0, fmt.Errorf("language: Perplexity needs a text of at least two tokens")
	}
	s, sum, n := m.borrow(), 0.0, 0
	defer m.giveBack(s)
	// Every part of the text sees at least half of the context before it.
	size := min(m.info.Context, 2048)
	for from := 0; ; from += size / 2 {
		part := tokens[from:min(from+size, len(tokens))]
		s.cut(0)
		seen := 1
		if from > 0 {
			seen = size - size/2
		}
		_, err := s.read(ctx, part, func(i int, scores []float32) {
			if i+1 >= seen && i+1 < len(part) {
				sum -= logProbability(scores, part[i+1])
				n++
			}
		})
		if err != nil {
			return 0, err
		}
		if from+size >= len(tokens) {
			return math.Exp(sum / float64(n)), nil
		}
	}
}

func logProbability(scores []float32, token int) float64 {
	top := slices.Max(scores)
	var sum float64
	for _, s := range scores {
		sum += math.Exp(float64(s - top))
	}
	return float64(scores[token]-top) - math.Log(sum)
}
