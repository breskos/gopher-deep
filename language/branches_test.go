package language

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"strings"
	"sync/atomic"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/choice"
	"github.com/breskos/gopher-deep/internal/gguf"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

var errBroken = errors.New("broken on purpose")

// faulty is a source that changes what another one tells, or fails where it should.
type faulty struct {
	source
	set         *settings        // instead of the settings of source, if not nil
	shapes      map[string][]int // instead of the shapes of source
	bits        int              // suggested, if not 0
	rowsFail    string           // rows of this tensor fail
	decodeFail  string           // decoding this tensor fails after decodeAfter rows
	decodeAfter int64
	decodes     atomic.Int64
}

func (f *faulty) describe() settings {
	if f.set != nil {
		return *f.set
	}
	return f.source.describe()
}

func (f *faulty) shape(name string) ([]int, int, bool) {
	if s, ok := f.shapes[name]; ok {
		return s, 0, true
	}
	return f.source.shape(name)
}

func (f *faulty) suggest(name string) int {
	if f.bits != 0 {
		return f.bits
	}
	return f.source.suggest(name)
}

func (f *faulty) rows(name string, first, n int, buffer []byte) ([]byte, error) {
	if name == f.rowsFail {
		return nil, errBroken
	}
	return f.source.rows(name, first, n, buffer)
}

func (f *faulty) decode(name string, b []byte, x []float32) error {
	if name == f.decodeFail && f.decodes.Add(1) > f.decodeAfter {
		return errBroken
	}
	return f.source.decode(name, b, x)
}

// refill gives a tiny network other sizes.
func (n *tiny) refill(change func(n *tiny)) *tiny {
	change(n)
	n.x, n.shapes = map[string][]float32{}, map[string][]int{}
	n.fill()
	return n
}

func TestLoadFailures(t *testing.T) {
	cfg := Config{Workers: 1}
	llama, moe := newTiny("llama").source(t), newTiny("qwen3moe").source(t)
	wrong := llama.describe()
	wrong.heads = 0
	for name, c := range map[string]struct {
		s    source
		want error
	}{
		"settings":        {&faulty{source: llama, set: &wrong}, ErrModel},
		"rows of a norm":  {&faulty{source: llama, rowsFail: "output_norm.weight"}, errBroken},
		"rows of weights": {&faulty{source: llama, rowsFail: "token_embd.weight"}, errBroken},
		"largest value":   {&faulty{source: llama, decodeFail: "blk.0.attn_q.weight"}, errBroken},
		// All 64 rows decode once to find the largest value, then fail.
		"second reading": {&faulty{source: llama, decodeFail: "blk.0.attn_q.weight", decodeAfter: 64}, errBroken},
		"bits":           {&faulty{source: llama, bits: 5}, grad.ErrValue},
		"router":         {&faulty{source: moe, rowsFail: "blk.0.ffn_gate_inp.weight"}, errBroken},
		"before router":  {&faulty{source: moe, rowsFail: "blk.0.attn_norm.weight"}, errBroken},
	} {
		if _, err := load(c.s, cfg); !errors.Is(err, c.want) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// A norm of shape [1, width] is one of width.
	m, err := load(&faulty{source: llama, shapes: map[string][]int{"output_norm.weight": {1, 64}}}, cfg)
	if err != nil || m.norm.Len() != 64 {
		t.Errorf("%v", err)
	}
}

// Heads of 24 values do not divide parts of 16 rows; the parts grow to whole heads.
func TestOddHeads(t *testing.T) {
	n := newTiny("qwen2").refill(func(n *tiny) { n.size = 24 })
	m := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{Workers: 2})
	tokens := []int{5, 70, 3, 99, 12, 40}
	want := n.scores(tokens)
	last, err := m.NewSession().read(context.Background(), tokens, nil)
	if err != nil || distance(last, want[len(tokens)-1]) > 0.045 {
		t.Errorf("%v", err)
	}
}

func TestFolderSettings(t *testing.T) {
	// One end as a number, or none.
	for _, end := range []any{newTiny("llama").entries - 2, nil} {
		m, err := Load(newTiny("llama").writeFolder(t, false, func(c map[string]any) { c["eos_token_id"] = end }), Config{})
		if err != nil {
			t.Fatal(err)
		}
		if end != nil && len(m.ends) == 0 {
			t.Error("no end")
		}
	}
	// SmolLM3 lists the blocks that do not turn.
	n := newTiny("smollm3")
	m, err := Load(n.writeFolder(t, false, func(c map[string]any) { c["no_rope_layers"] = []int{1, 0, 1, 1} }), Config{})
	if err != nil || len(m.blocks) != 4 || !m.blocks[1].still || m.blocks[3].still {
		t.Errorf("%v", err)
	}
	// Experts whose weights are not normalized.
	n = newTiny("qwen3moe")
	if m, err := Load(n.writeFolder(t, false, func(c map[string]any) { c["norm_topk_prob"] = false }), Config{}); err != nil || m.blocks[0].moe.norm {
		t.Errorf("%v", err)
	}
	// As many heads of keys as of queries, and heads of width / heads values, if not told.
	n = newTiny("llama").refill(func(n *tiny) { n.keyHeads = n.heads })
	dir := n.writeFolder(t, false, func(c map[string]any) {
		delete(c, "num_key_value_heads")
		delete(c, "head_dim")
	})
	if m, err := Load(dir, Config{}); err != nil || m.keyHeads != 4 || m.size != 16 {
		t.Errorf("%v", err)
	}
	// The template of chat_template.jinja replaces that of tokenizer_config.json, and the
	// token at the start comes from its name.
	n = newTiny("llama")
	dir = n.writeFolder(t, false, nil)
	writeJSON(t, filepath.Join(dir, "tokenizer_config.json"), map[string]any{"chat_template": "<|im_start|>", "bos_token": "<pad>"})
	if err := os.WriteFile(filepath.Join(dir, "chat_template.jinja"), []byte("{{ bos_token }}{% for m in messages %}{{ m.content }}{% endfor %}"), 0o600); err != nil {
		t.Fatal(err)
	}
	m = open(t, dir, Config{})
	tokens, err := m.Tokens([]Message{{Role: "user", Text: "the"}}, false)
	if pad, _ := m.words.Token("<pad>"); err != nil || len(tokens) == 0 || tokens[0] != pad || m.render == nil {
		t.Errorf("%v %v", tokens, err)
	}
}

func TestFolderMistakes(t *testing.T) {
	n := newTiny("llama")
	write := func(name, text string) func(dir string) {
		return func(dir string) {
			if err := os.WriteFile(filepath.Join(dir, name), []byte(text), 0o600); err != nil {
				t.Fatal(err)
			}
		}
	}
	for name, c := range map[string]struct {
		split  bool
		config func(c map[string]any)
		files  func(dir string)
	}{
		"config":           {config: func(c map[string]any) { c["hidden_size"] = "wide" }},
		"no heads":         {config: func(c map[string]any) { c["num_attention_heads"] = 0 }},
		"scaling":          {config: func(c map[string]any) { c["rope_scaling"] = map[string]any{"rope_type": "yarn", "factor": 4} }},
		"tokenizer config": {files: write("tokenizer_config.json", "{")},
		"no tokenizer":     {files: func(dir string) { _ = os.Remove(filepath.Join(dir, "tokenizer.json")) }},
		"index":            {split: true, files: write("model.safetensors.index.json", "[")},
		"outside":          {split: true, files: write("model.safetensors.index.json", `{"weight_map":{"a":"../a.safetensors"}}`)},
		"missing file":     {split: true, files: write("model.safetensors.index.json", `{"weight_map":{"a":"c.safetensors"}}`)},
	} {
		dir := n.writeFolder(t, c.split, c.config)
		if c.files != nil {
			c.files(dir)
		}
		if _, err := Load(dir, Config{}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestGGUFSettings(t *testing.T) {
	// Without a name, the file names the model.
	n := newTiny("llama")
	v := n.settings()
	delete(v, "general.name")
	if m := open(t, n.writeGGUF(t, gguf.F32, v), Config{}); m.Info().Name != "tiny" {
		t.Errorf("%q", m.Info().Name)
	}
	// Gemma 3 27B has a scale of its own.
	n = newTiny("gemma3")
	v = n.settings()
	v["gemma3.embedding_length"] = int64(5376)
	s, err := openGGUF(n.writeGGUF(t, gguf.F32, v), Config{})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = s.close() }()
	if got := s.describe().scale; math.Abs(got-1/math.Sqrt(5376/4)) > 1e-12 {
		t.Errorf("scale %v", got)
	}
	// Weights of 3 bits become 4 bits.
	path := filepath.Join(t.TempDir(), "q3.gguf")
	f, err := os.Create(path)
	if err != nil {
		t.Fatal(err)
	}
	if err := gguf.Write(f, newTiny("llama").settings(), []gguf.Entry{{Name: "q", Type: gguf.Q3_K, Shape: []int{2, 256}, Data: make([]byte, 2*110)}}); err != nil {
		t.Fatal(err)
	}
	if err := f.Close(); err != nil {
		t.Fatal(err)
	}
	file, err := gguf.Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = file.Close() }()
	if bits := (&ggufSource{File: file}).suggest("q"); bits != 4 {
		t.Errorf("%d bits", bits)
	}
}

// Phi 3 keeps the queries, keys and values in one tensor; another shape is not Phi 3.
func TestFusedShape(t *testing.T) {
	s := newTiny("llama").source(t)
	f := fused{&faulty{source: s, shapes: map[string][]int{"blk.0.attn_qkv.weight": {64}}}}
	if _, _, ok := f.shape("blk.0.attn_q.weight"); ok {
		t.Error("a list of values is a matrix")
	}
}

// The steps stop at once on a tape that has failed.
func TestFailedTape(t *testing.T) {
	x, _ := tensor.New(2, 3, 8)
	tape := grad.NewTape()
	h := tape.Const(x)
	tape.Fail(errBroken)
	m := &Model{size: 8}
	if m.mixture(tape, &experts{}, h) != h || m.normHeads(tape, h, nil) != h || preferLoss(0.1)(tape, h, data.Batch{}) != h {
		t.Error("a failed tape computes")
	}
	// More experts than there are.
	tape = grad.NewTape()
	router, _ := tensor.New(8, 2)
	h = tape.Const(x)
	if m.mixture(tape, &experts{router: router, used: 3, gate: make([]*grad.PackedWeights, 2)}, h) != h || tape.Err() == nil {
		t.Error("3 of 2 experts")
	}
}

// Corrections leave out the dense parts that experts replace.
func TestAdaptExperts(t *testing.T) {
	n := newTiny("qwen3moe")
	m := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{})
	a, err := m.Adapt(AdaptConfig{Steps: 16})
	if err != nil {
		t.Fatal(err)
	}
	if c := a.adapter.blocks[0][gate]; c.down != nil {
		t.Error("a correction of the gate")
	}
	if c := a.adapter.blocks[0][query]; c.down == nil {
		t.Error("no correction of the queries")
	}
}

// Fit has defaults of its own.
func TestFitDefaults(t *testing.T) {
	m := tinyModel(t)
	set, err := m.Conversations([][]Message{{{Role: "user", Text: "red"}, {Role: "assistant", Text: "stop"}}}, 48)
	if err != nil {
		t.Fatal(err)
	}
	a, err := m.Adapt(AdaptConfig{Steps: 48, Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	h, err := a.Fit(context.Background(), set, nil, nn.FitConfig{BatchSize: 1, Rand: rand.New(rand.NewPCG(2, 2))})
	if err != nil || len(h.Epochs) != 3 {
		t.Errorf("%v", err)
	}
}

// A template that fails for a part of a conversation fails the examples.
func TestAnsweredTemplate(t *testing.T) {
	const body = `{% for m in messages %}{{ m.role + ': ' + m.content + '\n' }}{% endfor %}`
	examples := []Message{{Role: "user", Text: "a"}, {Role: "assistant", Text: "b"}, {Role: "user", Text: "c"}}
	for name, start := range map[string]string{
		"before": `{% if add_generation_prompt %}{{ raise_exception('no') }}{% endif %}`,
		"after":  `{% if messages|length == 2 and not add_generation_prompt %}{{ raise_exception('no') }}{% endif %}`,
	} {
		n := newTiny("llama")
		v := n.settings()
		v["tokenizer.chat_template"] = start + body
		m := open(t, n.writeGGUF(t, gguf.F32, v), Config{})
		if m.render == nil {
			t.Fatalf("%s: the template is not run", name)
		}
		if _, err := m.Tokens(examples, false); err != nil {
			t.Fatalf("%s: %v", name, err)
		}
		if _, err := m.Conversations([][]Message{examples}, 64); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestPreferencesEmptyBatch(t *testing.T) {
	if _, err := (&preferences{steps: 4}).Batch(nil); err == nil {
		t.Error("an empty batch")
	}
}

// A model whose hidden values are all zero has a vector of zeros.
func TestEmbedZero(t *testing.T) {
	n := newTiny("llama")
	clear(n.x["token_embd.weight"])
	m := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{})
	v, err := m.Embed(context.Background(), "the")
	if err != nil {
		t.Fatal(err)
	}
	for _, x := range v {
		if x != 0 {
			t.Fatalf("%v", v)
		}
	}
}

// countdown is a context that ends after a number of questions.
type countdown struct {
	context.Context
	left int
}

func (c *countdown) Err() error {
	if c.left--; c.left < 0 {
		return context.Canceled
	}
	return nil
}

func TestGuessFailures(t *testing.T) {
	ctx, m := context.Background(), tinyModel(t)
	session := func() (*Session, []float32) {
		s := m.NewSession()
		s.draft = m.NewSession()
		scores, err := s.read(ctx, []int{5, 70, 3}, nil)
		if err != nil {
			t.Fatal(err)
		}
		return s, scores
	}
	chooser := func() *choice.Chooser { return &choice.Chooser{Temperature: 1, Rand: rand.New(rand.NewPCG(1, 2))} }
	nan := make([]float32, m.words.Len())
	for i := range nan {
		nan[i] = float32(math.NaN())
	}
	// Nothing read yet.
	if _, err := m.NewSession().guess(ctx, chooser(), Options{}, nil, nil, 2); err == nil {
		t.Error("nothing read")
	}
	// No token can be chosen.
	s, scores := session()
	never := chooser()
	for i := range m.words.Len() {
		never.Never = append(never.Never, i)
	}
	if _, err := s.guess(ctx, never, Options{}, scores, nil, 2); err == nil {
		t.Error("all tokens excluded")
	}
	// The scores of the model are not finite: for the first guess, or for the token after none.
	for _, k := range []int{1, 0} {
		s, _ = session()
		if _, err := s.guess(ctx, chooser(), Options{}, nan, nil, k); err == nil {
			t.Errorf("%d guesses: no error", k)
		}
	}
	// The context ends while the draft model guesses, or while the model checks.
	for _, k := range []int{2, 1} {
		s, scores = session()
		if _, err := s.guess(&countdown{ctx, 1}, chooser(), Options{}, scores, nil, k); !errors.Is(err, context.Canceled) {
			t.Errorf("%d guesses: %v", k, err)
		}
	}
	// Rounding leaves the last token.
	if d := draw(chooser(), []choice.Probability{{Token: 3, P: 0}, {Token: 7, P: 0}}); d != 7 {
		t.Errorf("%d", d)
	}
}

func TestSchemaExponent(t *testing.T) {
	s, err := NewSchema([]byte(`{"type":"number"}`))
	if err != nil {
		t.Fatal(err)
	}
	for text, want := range map[string]bool{"1e5": true, "2.5E12": true, "1e": false, "1ex": false} {
		if got := s.valid([]byte(text)); got != want {
			t.Errorf("%s: %v", text, got)
		}
	}
}

// brokenWriter loses everything that is written.
type brokenWriter struct{ header http.Header }

func (b *brokenWriter) Header() http.Header        { return b.header }
func (b *brokenWriter) Write([]byte) (int, error)  { return 0, errBroken }
func (b *brokenWriter) WriteHeader(statusCode int) {}

func TestServerFailures(t *testing.T) {
	h, err := NewHandler(tinyModel(t), ServerConfig{})
	if err != nil {
		t.Fatal(err)
	}
	// A stream to a client that has gone ends at the first piece.
	w := &brokenWriter{header: http.Header{}}
	h.ServeHTTP(w, httptest.NewRequest("POST", "/v1/chat/completions", strings.NewReader(`{"messages": [{"role": "user", "content": "the"}], "max_tokens": 3, "stream": true}`)))
	if w.header.Get("Content-Type") != "text/event-stream" {
		t.Errorf("%v", w.header)
	}
	// Too many requests for vectors.
	h.waiting.Store(1 << 40)
	r := httptest.NewRecorder()
	h.ServeHTTP(r, httptest.NewRequest("POST", "/v1/embeddings", strings.NewReader(`{"input": "a"}`)))
	if r.Code != http.StatusServiceUnavailable {
		t.Errorf("%d", r.Code)
	}
}
