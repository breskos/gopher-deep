package language

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"unicode"
	"unicode/utf8"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/choice"
	"github.com/breskos/gopher-deep/tensor"
)

// Options controls how a model writes. The zero value of every field selects its default.
type Options struct {
	// Tokens is the largest number of new tokens, about 3/4 of a word each. Default 512.
	Tokens int
	// Temperature controls the variety: 1 follows the probabilities of the model, smaller
	// values prefer likely tokens. Default 0.7.
	Temperature float64
	// Greedy always takes the most likely token, so the same question gets the same answer.
	Greedy bool
	// TopK considers only the most likely tokens, for example 40. Zero considers all.
	TopK int
	// TopP considers only the most likely tokens that together reach this probability, for
	// example 0.9. Zero considers all.
	TopP float64
	// Repeat makes tokens less likely that occur among the last 64. 1.1 helps small models
	// that repeat themselves. Zero or 1 changes nothing.
	Repeat float64
	// Stop ends the answer before one of these texts.
	Stop []string
	// Rand is the source of the choices. Nil uses a randomly seeded source.
	Rand *rand.Rand
	// OnText is called with every new piece of the answer. Returning false stops.
	OnText func(text string) bool
	// OnThought is called with every new piece of the thoughts of models that think before
	// they answer, see Answer.Thought. Returning false stops.
	OnThought func(text string) bool
	// Draft is a small model with the same tokens, for example of the same family, that
	// guesses the next tokens. The model checks all guesses in one pass and keeps those it
	// would have chosen itself, so the answers are the same in kind, only faster if the
	// guesses are often right. Nil writes without.
	Draft *Model
	// Guesses is the number of tokens that Draft guesses at a time. Default 4.
	Guesses int
	// Schema makes the answer a JSON value that fits it: the model can only write tokens
	// that keep the answer valid. It writes without Draft then.
	Schema *Schema
	// Tools are functions that the model may call in Chat and Ask: Answer.Calls holds the
	// calls, whose arguments always fit the parameters of the tools.
	Tools []Tool
	// ToolChoice is ToolsAuto (the default), ToolsNone, ToolsRequired or the name of the tool
	// that must be called.
	ToolChoice string
}

// Answer is what a model has written. If a context.Context ends the work early, it holds the
// text so far.
type Answer struct {
	Text string
	// Tokens is the number of tokens that the model has written, Read that of the tokens it
	// had to read before. A session does not read again what it still remembers.
	Tokens, Read int
	// Complete tells that the model or a text of Options.Stop has ended the answer, not a
	// limit or OnText.
	Complete bool
	// Calls are the calls of Options.Tools that the model has written; Text is then what it
	// wrote besides them.
	Calls []Call
	// Thought is what models such as SmolLM3, Qwen3 and DeepSeek-R1 think before they answer,
	// between <think> and </think>. It is not part of Text, and Ask does not keep it in
	// Messages.
	Thought string
}

func (o *Options) prepare() error {
	if o.Schema != nil && len(o.Tools) > 0 && o.ToolChoice != ToolsNone {
		return errors.New("language: Schema and Tools do not go together")
	}
	if o.Tokens < 0 || !(o.Temperature >= 0) || o.TopK < 0 || !(o.TopP >= 0 && o.TopP <= 1) || !(o.Repeat >= 0) || slices.Contains(o.Stop, "") || o.Guesses < 0 {
		return fmt.Errorf("language: these options are not possible: Tokens %d, Temperature %v, TopK %d, TopP %v, Repeat %v, Stop %q, Guesses %d", o.Tokens, o.Temperature, o.TopK, o.TopP, o.Repeat, o.Stop, o.Guesses)
	}
	if o.Guesses == 0 {
		o.Guesses = 4
	}
	if o.Tokens == 0 {
		o.Tokens = 512
	}
	if o.Temperature == 0 {
		o.Temperature = 0.7
	}
	if o.Greedy {
		o.TopK = 1
	}
	if o.Rand == nil {
		o.Rand = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	return nil
}

// Session remembers what the model has read, so that a longer conversation does not start
// from the beginning with every question. It must not be used by several goroutines at the
// same time.
type Session struct {
	// Messages is the conversation of Ask. Set a message with the role "system" at the start
	// to give instructions.
	Messages []Message

	m      *Model
	tokens []int // that the caches know
	caches []grad.KeyCache
	tape   *grad.Tape
	turns  *turns
	// writing tells that write runs, whose single tokens are computed with those of other
	// sessions; request and scores are for that.
	writing bool
	request *waiter
	scores  []float32
	draft   *Session // of Options.Draft
}

// NewSession starts a conversation, with instructions for the model if you like.
func (m *Model) NewSession(system ...string) *Session {
	s := &Session{
		m: m, caches: make([]grad.KeyCache, len(m.blocks)), tape: grad.NewTape(m.writing()...),
		turns: m.newTurns(0, 0),
	}
	if m.cfg.MemoryBits == 8 {
		for i := range s.caches {
			s.caches[i].Use8Bits()
		}
	}
	for _, text := range system {
		s.Messages = append(s.Messages, Message{Role: "system", Text: text})
	}
	return s
}

// Copy returns a new session that remembers the same, without reading it again, and has a
// copy of Messages: for example to ask several questions about a long document that the model
// has read once. The memory is copied, so that both sessions can go on independently. A
// session whose memory a Device keeps is not copied; then the new one reads again what it
// needs.
func (s *Session) Copy() *Session {
	out := s.copyOf(len(s.tokens))
	out.Messages = slices.Clone(s.Messages)
	return out
}

// copyOf returns a new session that remembers the first n tokens.
func (s *Session) copyOf(n int) *Session {
	out := s.m.NewSession()
	n = min(n, len(s.tokens))
	caches := make([]grad.KeyCache, len(s.caches))
	for i := range s.caches {
		c, ok := s.caches[i].Clone(n)
		if !ok {
			return out
		}
		caches[i] = c
	}
	out.caches, out.tokens = caches, slices.Clone(s.tokens[:n])
	return out
}

// Len returns the number of tokens that the session remembers.
func (s *Session) Len() int { return len(s.tokens) }

// Bytes returns the size of the memory for them.
func (s *Session) Bytes() (n int) {
	for i := range s.caches {
		n += s.caches[i].Bytes()
	}
	return n
}

func (s *Session) cut(n int) {
	s.tokens = s.tokens[:n]
	for i := range s.caches {
		s.caches[i].Cut(n)
	}
}

// portion is the number of tokens that are read at once.
const portion = 128

// read reads more tokens and returns the scores for the next one, which are valid until the
// next call. If all is not nil, it gets the scores after every token.
func (s *Session) read(ctx context.Context, tokens []int, all func(i int, scores []float32)) ([]float32, error) {
	if len(s.tokens)+len(tokens) > s.m.info.Context {
		return nil, fmt.Errorf("%w: %d tokens do not fit in %d", ErrTooLong, len(s.tokens)+len(tokens), s.m.info.Context)
	}
	if len(tokens) == 1 && all == nil && s.writing {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		scores, err := s.m.together.step(s, tokens[0])
		if err != nil {
			return nil, fmt.Errorf("language: %w", err)
		}
		return scores, nil
	}
	var last []float32
	for from := 0; from < len(tokens); from += portion {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		part := tokens[from:min(from+portion, len(tokens))]
		x, err := tensor.New(1, len(part))
		if err != nil {
			return nil, err
		}
		for i, token := range part {
			x.Data()[i] = float32(token)
		}
		t := s.tape
		t.Reset()
		s.turns.move(len(s.tokens), len(part))
		h := s.m.forward(t, t.Const(x), []row{{s.turns, s.caches}}, s.m.adapter)
		if t.Err() == nil && all == nil {
			h = t.Slice(h, 1, len(part)-1, len(part))
		}
		if all != nil || from+len(part) == len(tokens) {
			h = s.m.scores(t, h)
		}
		if err := t.Err(); err != nil {
			s.cut(len(s.tokens)) // some blocks may have read more than others
			return nil, fmt.Errorf("language: %w", err)
		}
		s.tokens = append(s.tokens, part...)
		last = h.Data()
		if all != nil {
			n := len(last) / len(part)
			for i := range part {
				all(from+i, last[i*n:(i+1)*n])
			}
			last = last[len(last)-n:]
		}
	}
	return last, nil
}

// follow reads a text of which the session may know the start.
func (s *Session) follow(ctx context.Context, tokens []int) (scores []float32, read int, err error) {
	if len(tokens) == 0 {
		return nil, 0, errors.New("language: nothing to read")
	}
	if len(tokens) > s.m.info.Context {
		return nil, 0, fmt.Errorf("%w: %d tokens do not fit in %d", ErrTooLong, len(tokens), s.m.info.Context)
	}
	known := shared(s.tokens, tokens[:len(tokens)-1])
	s.cut(known)
	scores, err = s.read(ctx, tokens[known:], nil)
	return scores, len(tokens) - known, err
}

// shared returns how many tokens are the same at the start.
func shared(a, b []int) int {
	n := 0
	for n < min(len(a), len(b)) && a[n] == b[n] {
		n++
	}
	return n
}

// Ask answers a question and adds both to Messages. If the conversation no longer fits in
// the context of the model, Ask forgets the oldest messages after those of the system.
func (s *Session) Ask(ctx context.Context, question string, o Options) (Answer, error) {
	messages := append(slices.Clone(s.Messages), Message{Role: "user", Text: question})
	for {
		tokens, err := s.m.tokens(messages, o.Tools, true)
		if err != nil {
			return Answer{}, err
		}
		// Leave space for an answer.
		if len(tokens)+min(max(o.Tokens, 256), s.m.info.Context/4) <= s.m.info.Context {
			break
		}
		first := slices.IndexFunc(messages, func(m Message) bool { return m.Role != "system" })
		next := first + 1
		for next < len(messages) && messages[next].Role != "user" {
			next++
		}
		if next >= len(messages) {
			break // Only the question is left. Chat tells if it is too long.
		}
		messages = slices.Delete(messages, first, next)
	}
	a, err := s.Chat(ctx, messages, o)
	if err == nil {
		s.Messages = append(messages, Message{Role: "assistant", Text: a.Text, Calls: a.Calls})
	}
	return a, err
}

// Chat answers the last message of a conversation. Unlike Ask, it neither uses nor changes
// Messages, but it is just as fast if the conversation continues the one before.
func (s *Session) Chat(ctx context.Context, messages []Message, o Options) (Answer, error) {
	if len(messages) == 0 {
		return Answer{}, errors.New("language: no messages")
	}
	tokens, err := s.m.tokens(messages, o.Tools, true)
	if err != nil {
		return Answer{}, err
	}
	return s.write(ctx, tokens, o, true)
}

// Generate continues a text.
func (s *Session) Generate(ctx context.Context, prompt string, o Options) (Answer, error) {
	return s.write(ctx, s.m.words.EncodeSpecial(prompt), o, false)
}

// write continues tokens. trim leaves out white space at the start.
func (s *Session) write(ctx context.Context, tokens []int, o Options, trim bool) (Answer, error) {
	if err := o.prepare(); err != nil {
		return Answer{}, err
	}
	call, err := checkTools(o.Tools, o.ToolChoice, s.m.toolStyle())
	if err != nil {
		return Answer{}, err
	}
	g := s.m.toolGuide(call, o.ToolChoice)
	if o.Schema != nil {
		g = newGuide(s.m, o.Schema, "", "")
	}
	if g != nil {
		o.Draft = nil
	}
	scores, read, err := s.follow(ctx, tokens)
	if err != nil {
		return Answer{}, err
	}
	a := Answer{Read: read}
	s.writing = true
	s.m.together.join()
	defer func() {
		s.writing = false
		s.m.together.leave()
	}()
	c := choice.Chooser{Temperature: o.Temperature, TopK: o.TopK, TopP: o.TopP, Rand: o.Rand}
	open := s.m.opensThought(tokens)
	thoughts := newThinking(open)
	w := writer{stop: o.Stop, trim: trim, on: func(piece string) bool {
		thought, text := thoughts.add(piece)
		return (thought == "" || o.OnThought == nil || o.OnThought(thought)) && (text == "" || o.OnText == nil || o.OnText(text))
	}}
	if call != nil && o.ToolChoice != ToolsNone {
		// Calls are not shown piece by piece.
		w.quiet = callStart
		if s.m.toolStyle() == llamaStyle {
			w.quiet, w.quietFirst = "{", true
		}
	}
	recent := slices.Clone(tokens[max(0, len(tokens)-64):])
	if o.Draft != nil && (s.draft == nil || s.draft.m != o.Draft) {
		if !sameTokens(s.m, o.Draft) {
			return Answer{}, fmt.Errorf("%w: the draft model has other tokens", ErrModel)
		}
		s.draft = o.Draft.NewSession()
	}
	ended := false
	for a.Tokens < o.Tokens && !ended {
		var next []int
		room := min(o.Tokens-a.Tokens, s.m.info.Context-len(s.tokens)+1)
		if o.Draft != nil && room > 1 {
			next, err = s.guess(ctx, &c, o, scores, recent, min(o.Guesses, room-1))
		} else {
			var token int
			p := s.prepare(scores, recent, o)
			if g != nil {
				err = g.allow(p)
			}
			if err == nil {
				token, err = c.Choose(p)
			}
			next = []int{token}
		}
		if err != nil {
			err = fmt.Errorf("language: %w", err)
			break
		}
		for _, token := range next {
			if slices.Contains(s.m.ends, token) {
				a.Complete, ended = true, true
				break
			}
			a.Tokens++
			recent = append(recent, token)
			if g != nil {
				g.take(s.m.words.Bytes(token))
			}
			if !w.add(s.m.words.Bytes(token)) {
				a.Complete, ended = w.stopped, true
				break
			}
		}
		if ended || a.Tokens == o.Tokens || len(s.tokens) == s.m.info.Context {
			break
		}
		if scores, err = s.read(ctx, next[len(next)-1:], nil); err != nil {
			break
		}
	}
	w.finish()
	if thought, text := thoughts.finish(); o.OnThought != nil && thought != "" {
		o.OnThought(thought)
	} else if o.OnText != nil && text != "" {
		o.OnText(text)
	}
	a.Thought, a.Text = divideThought(w.text.String(), open)
	if call != nil && o.ToolChoice != ToolsNone {
		a.Text, a.Calls = s.m.calls(a.Text, o.Rand)
	}
	return a, err
}

// prepare returns the scores of the tokens of the vocabulary, with those of recent tokens
// lowered as Options.Repeat says. It changes scores.
func (s *Session) prepare(scores []float32, recent []int, o Options) []float32 {
	scores = scores[:min(len(scores), s.m.words.Len())]
	if o.Repeat > 0 && o.Repeat != 1 {
		lower(scores, recent[max(0, len(recent)-64):], float32(o.Repeat))
	}
	return scores
}

// lower makes tokens less likely.
func lower(scores []float32, tokens []int, by float32) {
	for i, token := range tokens {
		if token >= len(scores) || slices.Contains(tokens[:i], token) {
			continue
		}
		if scores[token] > 0 {
			scores[token] /= by
		} else {
			scores[token] *= by
		}
	}
}

// writer collects an answer. It holds back what may be the start of a text that ends the
// answer, and characters that are not complete.
type writer struct {
	stop    []string
	trim    bool
	on      func(string) bool
	text    strings.Builder
	waiting []byte
	stopped bool // one of stop was there
	// From quiet on, the text is no longer given to on; with quietFirst, only if the text
	// starts with it.
	quiet      string
	quietFirst bool
	silent     bool
}

// add returns false at the end of the answer.
func (w *writer) add(b []byte) bool {
	w.waiting = append(w.waiting, b...)
	if w.trim && w.text.Len() == 0 {
		w.waiting = bytes.TrimLeftFunc(w.waiting, unicode.IsSpace)
	}
	end := len(w.waiting)
	for _, s := range w.stop {
		if i := bytes.Index(w.waiting, []byte(s)); i >= 0 && i <= end {
			end, w.stopped = i, true
		}
	}
	if w.stopped {
		w.waiting = w.waiting[:end]
		return false
	}
	hold := w.stop
	if w.quiet != "" && !w.silent {
		hold = append(slices.Clip(hold), w.quiet)
	}
	for _, s := range hold {
		for n := min(len(s)-1, len(w.waiting)); n > 0; n-- {
			if bytes.HasSuffix(w.waiting, []byte(s[:n])) {
				end = min(end, len(w.waiting)-n)
				break
			}
		}
	}
	for i := end - 1; i >= max(0, end-utf8.UTFMax+1); i-- {
		if utf8.RuneStart(w.waiting[i]) {
			if !utf8.FullRune(w.waiting[i:end]) {
				end = i
			}
			break
		}
	}
	return w.emit(end)
}

// emit gives the first n bytes to the caller.
func (w *writer) emit(n int) bool {
	if n == 0 {
		return true
	}
	s := strings.ToValidUTF8(string(w.waiting[:n]), "\uFFFD")
	w.waiting = w.waiting[n:]
	before := w.text.Len()
	w.text.WriteString(s)
	if w.silent {
		s = ""
	} else if w.quiet != "" {
		from := max(0, before-len(w.quiet))
		if i := strings.Index(w.text.String()[from:], w.quiet); i >= 0 && (!w.quietFirst || from+i == 0) {
			w.silent, s = true, w.text.String()[before:max(before, from+i)]
		}
	}
	return w.on == nil || s == "" || w.on(s)
}

func (w *writer) finish() { w.emit(len(w.waiting)) }

// Choose is Model.Choose for a conversation of which the session may know the start.
func (s *Session) Choose(ctx context.Context, messages []Message, options []string) ([]float64, error) {
	if len(messages) == 0 || len(options) < 2 {
		return nil, errors.New("language: Choose needs messages and at least two options")
	}
	m := s.m
	if m.template == nil {
		plain := *m
		plain.template = Plain
		m = &plain
	}
	texts := make([][]int, len(options))
	for i, o := range options {
		var err error
		if texts[i], err = m.Tokens(append(slices.Clone(messages), Message{Role: "assistant", Text: o}), false); err != nil {
			return nil, err
		}
		if slices.ContainsFunc(texts[:i], func(t []int) bool { return slices.Equal(t, texts[i]) }) {
			return nil, fmt.Errorf("language: option %q exists twice", o)
		}
	}
	// All options have the same start, so the model reads it once.
	start := len(texts[0])
	for _, t := range texts {
		start = min(start, shared(texts[0], t), len(t)-1)
	}
	if start < 1 {
		return nil, errors.New("language: the options need a text before them")
	}
	scores, _, err := s.follow(ctx, texts[0][:start])
	if err != nil {
		return nil, err
	}
	first := slices.Clone(scores)
	out := make([]float64, len(options))
	for i, t := range texts {
		out[i] = logProbability(first, t[start])
		rest := t[start:]
		if _, err := s.read(ctx, rest[:len(rest)-1], func(k int, scores []float32) { out[i] += logProbability(scores, rest[k+1]) }); err != nil {
			return nil, err
		}
		s.cut(start)
	}
	top, sum := slices.Max(out), 0.0
	for i, v := range out {
		out[i] = math.Exp(v - top)
		sum += out[i]
	}
	for i := range out {
		out[i] /= sum
	}
	return out, nil
}

// writing returns the options of the tapes that write: on the device of the model, if it has
// one.
func (m *Model) writing() []grad.Option { return writing(m.cfg) }

func writing(cfg Config) []grad.Option {
	opts := []grad.Option{grad.NoGrad(), grad.Workers(cfg.Workers)}
	if cfg.Device != nil {
		opts = append(opts, grad.On(cfg.Device), grad.KeepParams(), grad.AllOnDevice())
	}
	return opts
}
