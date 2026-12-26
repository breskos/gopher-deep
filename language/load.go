package language

import (
	"cmp"
	"fmt"
	"math"
	"strings"
	"sync"
	"sync/atomic"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/gguf"
	"github.com/breskos/gopher-deep/tensor"
)

// source is a file or folder with a model. Tensors have the names of GGUF.
type source interface {
	describe() settings
	// shape returns the shape of a tensor, and 4 or 8 if groups can read it.
	shape(name string) (shape []int, bits int, ok bool)
	// suggest returns the number of bits for a tensor without groups.
	suggest(name string) int
	// rows reads rows as they are in the file. decode and groups read one of them.
	rows(name string, first, n int, buffer []byte) ([]byte, error)
	decode(name string, b []byte, x []float32) error
	groups(name string, b []byte, f func(i int, g *gguf.Group))
	close() error
}

// settings describes the network and its texts.
type settings struct {
	name, architecture                            string
	width, blocks, heads, keyHeads, size, context int
	epsilon                                       float64
	speeds                                        []float64
	// apart tells that the values of a head that turn together are half a head apart instead
	// of neighbors.
	apart    bool
	words    *data.Vocabulary
	template string
	ends     []int
	// bos is the token before every text, if the file names one, and bosName its name; the
	// conversations of some templates begin with it.
	bos     []int
	bosName string
	// count is the number of experts, zero without; used of them compute every token.
	// normTop makes the weights of those add up to 1.
	count, used int
	normTop     bool
	// gemma marks Gemma 3: norms after attention and the dense part, GELU with tanh and a
	// grown embedding. Blocks for which windowed is true see only the last slide tokens and
	// turn their positions with the base localBase. scale replaces 1/sqrt(size) if not zero.
	gemma            bool
	slide            int
	windowed         []bool
	localBase, scale float64
	// shift is added to the gains of the norms, which Gemma stores without the 1.
	shift float32
	// pooling tells how Embed joins the tokens, as Info.Pooling; empty is "mean".
	pooling string
	// grow multiplies the embedding, residual what the parts of a block add, and the scores of
	// the tokens are divided by divide, if they are not zero (Granite).
	grow, residual, divide float64
	// still lists the blocks that do not turn the positions (SmolLM3).
	still []bool
	// after marks OLMo 2: norms only after attention and the dense part, and the norms of
	// queries and keys over all heads at once.
	after bool
}

// architectures tells which networks forward can compute.
var architectures = map[string]bool{"llama": true, "mistral": true, "mixtral": true, "qwen2": true, "qwen3": true, "qwen2moe": true, "qwen3moe": true, "phi3": true, "gemma3": true,
	"granite": true, "smollm3": true, "olmo2": true}

// permuted are the architectures whose GGUF files have the values of a head that turn together
// as neighbors.
var permuted = map[string]bool{"llama": true, "granite": true, "smollm3": true}

// still returns the blocks of SmolLM3 that do not turn the positions: every fourth.
func stillEvery(blocks, n int) []bool {
	out := make([]bool, blocks)
	for i := range out {
		out[i] = (i+1)%n == 0
	}
	return out
}

// limit limits the context to the window that Mistral and Phi 3 let every token see: they
// learned with it, and this package computes without.
func (s *settings) limit(n int) {
	if (s.architecture == "phi3" || s.architecture == "mistral") && n > 0 && n < s.context {
		s.context = n
	}
}

func (s *settings) check() error {
	if !architectures[s.architecture] {
		return fmt.Errorf("%w: architecture %q; known are gemma3, granite, llama, mistral, mixtral, olmo2, phi3, qwen2, qwen3, qwen2moe, qwen3moe and smollm3", ErrModel, s.architecture)
	}
	if s.count < 0 || s.count > 1024 || s.count > 0 && (s.used < 1 || s.used > s.count) {
		return fmt.Errorf("%w: %d of %d experts for every token", ErrModel, s.used, s.count)
	}
	if s.heads < 1 || s.keyHeads < 1 || s.heads%s.keyHeads != 0 || s.blocks < 1 || s.blocks > 10000 || s.width < 1 || s.context < 1 ||
		s.size < 2 || s.size%2 != 0 || s.size > 1<<16 || !(s.epsilon > 0) {
		return fmt.Errorf("%w: %d blocks of width %d with %d heads of size %d and %d of keys, epsilon %v", ErrModel, s.blocks, s.width, s.heads, s.size, s.keyHeads, s.epsilon)
	}
	return nil
}

// loader reads the tensors and keeps the first error.
type loader struct {
	source
	settings
	cfg     Config
	weights int
	bytes   int
	err     error
}

func load(s source, cfg Config) (*Model, error) {
	l := &loader{source: s, settings: s.describe(), cfg: cfg}
	if err := l.check(); err != nil {
		return nil, err
	}
	if cfg.Context > l.context {
		return nil, fmt.Errorf("%w: the model reads at most %d tokens, not %d", ErrTooLong, l.context, cfg.Context)
	}
	if cfg.Context > 0 {
		l.context = cfg.Context
	}
	m := &Model{
		cfg: cfg, words: l.words, heads: l.heads, keyHeads: l.keyHeads, size: l.size, epsilon: l.epsilon, speeds: l.speeds,
		blocks: make([]block, l.blocks), scale: l.scale, tanh: l.gemma, together: newTogether(writing(cfg)), spare: new(sync.Pool),
		grow: l.grow, residual: l.residual, divide: l.divide, after: l.after,
	}
	if l.gemma {
		m.grow = math.Sqrt(float64(l.width))
	}
	if l.localBase > 0 {
		m.local = grad.RotarySpeeds(l.size, l.localBase)
	}
	shape, _, ok := s.shape("token_embd.weight")
	if !ok || len(shape) != 2 || shape[0] < l.words.Len() {
		return nil, fmt.Errorf("%w: no embedding for %d tokens", ErrModel, l.words.Len())
	}
	m.embedding = l.packed("token_embd.weight", shape[0], l.width, 0)
	m.output = m.embedding
	if _, _, ok := s.shape("output.weight"); ok {
		m.output = l.packed("output.weight", shape[0], l.width, 0)
	}
	m.norm = l.vector("output_norm.weight", l.width, 0, true)
	queries, keys := l.heads*l.size, l.keyHeads*l.size
	for i := range m.blocks {
		name := func(s string) string { return fmt.Sprintf("blk.%d.%s.weight", i, s) }
		b := &m.blocks[i]
		b.attentionNorm, b.denseNorm = l.vector(name("attn_norm"), l.width, 0, !l.after), l.vector(name("ffn_norm"), l.width, 0, !l.after)
		b.still = i < len(l.still) && l.still[i]
		if l.gemma || l.after {
			b.postAttention, b.postDense = l.vector(name("post_attention_norm"), l.width, 0, true), l.vector(name("post_ffw_norm"), l.width, 0, true)
		}
		if i < len(l.windowed) && l.windowed[i] {
			b.window = l.slide
		}
		hidden := []int{0}
		if l.count > 0 {
			b.moe = l.experts(i)
		} else if shape, _, ok := s.shape(name("ffn_up")); ok && len(shape) == 2 {
			hidden = shape
		} else {
			return nil, fmt.Errorf("%w: no %s", ErrModel, name("ffn_up"))
		}
		turned := 0
		if l.apart {
			turned = l.size
			q, k := l.size, l.size
			if l.after {
				q, k = queries, keys
			}
			b.queryNorm, b.keyNorm = l.vector(name("attn_q_norm"), q, turned, false), l.vector(name("attn_k_norm"), k, turned, false)
		}
		for kind, c := range [linears]struct {
			name            string
			out, in, turned int
		}{
			query: {"attn_q", queries, l.width, turned}, key: {"attn_k", keys, l.width, turned}, value: {"attn_v", keys, l.width, 0},
			output: {"attn_output", l.width, queries, 0}, gate: {"ffn_gate", hidden[0], l.width, 0},
			up: {"ffn_up", hidden[0], l.width, 0}, down: {"ffn_down", l.width, hidden[0], 0},
		} {
			if c.out == 0 || c.in == 0 { // the experts replace them
				continue
			}
			b.linears[kind] = linear{l.packed(name(c.name), c.out, c.in, c.turned), l.vector(fmt.Sprintf("blk.%d.%s.bias", i, c.name), c.out, c.turned, false)}
		}
		if l.err == nil && (b.queryNorm == nil) != (b.keyNorm == nil) {
			return nil, fmt.Errorf("%w: block %d normalizes only the queries or the keys", ErrModel, i)
		}
		if l.err != nil {
			return nil, l.err
		}
	}
	// check makes sure there is a block, and every block returns l.err.
	m.info = Info{Name: l.name, Architecture: l.architecture, Blocks: l.blocks, Width: l.width, Context: l.context, Weights: l.weights, Bytes: l.bytes, Pooling: cmp.Or(l.pooling, "mean")}
	m.prepareTexts(l.template, l.ends, l.bos, l.bosName)
	return m, nil
}

// from returns the row of the file for row i. If the values that turn together are half a
// head apart in the file, they become neighbors.
func from(i, head int) int {
	if head == 0 {
		return i
	}
	k := i % head
	return i - k + k/2 + k%2*head/2
}

// one reads a tensor with a single row.
func one(s source, name string, x []float32) error {
	b, err := s.rows(name, 0, 1, nil)
	if err != nil {
		return err
	}
	return s.decode(name, b, x)
}

// vector reads a list of n values. It returns nil if there is none and it is not needed.
func (l *loader) vector(name string, n, head int, needed bool) *tensor.Tensor {
	if l.err != nil {
		return nil
	}
	shape, _, ok := l.shape(name)
	if !ok && !needed {
		return nil
	}
	if len(shape) == 2 && shape[0] == 1 {
		shape = shape[1:]
	}
	if !ok || len(shape) != 1 || shape[0] != n {
		l.err = fmt.Errorf("%w: %s has shape %v, not [%d]", ErrModel, name, shape, n)
		return nil
	}
	x := make([]float32, n)
	if l.err = one(l.source, name, x); l.err != nil {
		return nil
	}
	y, _ := tensor.New(n) // n ≥ 1, as every caller asks for
	for i := range x {
		y.Data()[i] = x[from(i, head)]
		if l.shift != 0 && strings.HasSuffix(name, "norm.weight") {
			y.Data()[i] += l.shift
		}
	}
	l.weights, l.bytes = l.weights+n, l.bytes+4*n
	return y
}

// packed reads the weights [out, in] of a layer.
func (l *loader) packed(name string, out, in, head int) *grad.PackedWeights {
	if l.err != nil {
		return nil
	}
	shape, bits, ok := l.shape(name)
	if !ok || len(shape) != 2 || shape[0] != out || shape[1] != in {
		l.err = fmt.Errorf("%w: %s has shape %v, not [%d %d]", ErrModel, name, shape, out, in)
		return nil
	}
	direct := bits > 0 && (l.cfg.Bits == 0 || l.cfg.Bits == bits) && in%grad.PackSize == 0
	switch {
	case l.cfg.Bits != 0:
		bits = l.cfg.Bits
	case bits == 0:
		bits = l.suggest(name)
	}
	// First, the largest value, then the weights.
	var top atomic.Uint32
	raise := func(v float32) {
		for {
			old := top.Load()
			if v <= math.Float32frombits(old) || top.CompareAndSwap(old, math.Float32bits(v)) {
				return
			}
		}
	}
	l.each(name, out, head, func(row func(int) []byte, first, to int) error {
		x, high := make([]float32, in), float32(0)
		for o := first; o < to; o++ {
			if direct {
				l.groups(name, row(o), func(_ int, g *gguf.Group) {
					high = max(high, g.Scale, -g.Scale, g.Least, -g.Least)
				})
				continue
			}
			if err := l.decode(name, row(o), x); err != nil {
				return err
			}
			for _, v := range x {
				high = max(high, v, -v)
			}
		}
		if !(high < math.MaxFloat32) {
			return fmt.Errorf("%w: %s has values that are not finite", ErrModel, name)
		}
		raise(high)
		return nil
	})
	if l.err != nil {
		return nil
	}
	w, err := grad.NewPackedWeights(out, in, bits, math.Float32frombits(top.Load()))
	if err != nil {
		l.err = err
		return nil
	}
	l.each(name, out, head, func(row func(int) []byte, first, to int) error {
		x := make([]float32, in)
		for o := first; o < to; o++ {
			b := row(from(o, head))
			if direct {
				l.groups(name, b, func(i int, g *gguf.Group) { w.Set(o, i, g.Scale, g.Least, &g.Q) })
				continue
			}
			if err := l.decode(name, b, x); err != nil {
				return err
			}
			w.SetRow(o, x)
		}
		return nil
	})
	l.weights, l.bytes = l.weights+out*in, l.bytes+w.Bytes()
	return w
}

// each divides the rows of a tensor among goroutines. Every part has a multiple of 16 rows, as
// PackedWeights needs it, and only whole heads. row returns a row of the part.
func (l *loader) each(name string, rows, head int, f func(row func(int) []byte, first, to int) error) {
	size := 16
	for head > 0 && size%head != 0 {
		size += 16
	}
	size *= (63 + size) / size
	var next atomic.Int64
	var wg sync.WaitGroup
	var once sync.Once
	work := func() error {
		var buffer []byte
		for {
			first := int(next.Add(int64(size))) - size
			if first >= rows {
				return nil
			}
			n := min(size, rows-first)
			var err error
			if buffer, err = l.rows(name, first, n, buffer); err != nil {
				return err
			}
			length := len(buffer) / n
			if err := f(func(i int) []byte { return buffer[(i-first)*length : (i-first+1)*length] }, first, first+n); err != nil {
				return err
			}
		}
	}
	for range l.cfg.Workers {
		wg.Add(1)
		go func() {
			defer wg.Done()
			if err := work(); err != nil {
				once.Do(func() { l.err = err })
				next.Store(int64(rows))
			}
		}()
	}
	wg.Wait()
}
