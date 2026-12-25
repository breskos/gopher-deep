package language

import (
	"cmp"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"net/http"
	"slices"
	"strings"
	"sync"
	"sync/atomic"
	"time"
)

// ServerConfig configures NewHandler. The zero value of every field selects its default.
type ServerConfig struct {
	// Models are offered under their names, next to the one of NewHandler, for example
	// variants from Model.WithCorrections.
	Models map[string]*Model
	// Sessions is the number of answers that are written at the same time. Their tokens are
	// computed together, which reads the weights once for all, so four answers take not
	// much longer than one. Default 1.
	Sessions int
	// Queue is the number of requests that may wait for a session. The others get status
	// 503. Default 16.
	Queue int
	// MaxBody is the largest request in bytes. Default 16 MiB.
	MaxBody int64
	// Tokens is the largest number of new tokens per answer. Default 1024.
	Tokens int
	// Options are used for everything that a request leaves open.
	Options Options
	// Embedders answer /v1/embeddings under their names, next to the language models, whose
	// Model.Embed works best for models made for it. A *Model is an Embedder.
	Embedders map[string]Embedder
}

// Embedder turns a text into a vector, for /v1/embeddings.
type Embedder interface {
	Embed(ctx context.Context, text string) ([]float32, error)
}

// Handler answers over HTTP in the format of the API of OpenAI, which many programs can use:
//
//	POST /v1/chat/completions   {"messages": [{"role": "user", "content": "Hello!"}], "stream": true}
//	POST /v1/embeddings         {"input": ["a text", "another"]}
//	GET  /v1/models             the names of the models
//	GET  /health                200 while the program works
//
// For answers, it knows model, messages (also with tool_calls and the role tool), stream,
// max_tokens, max_completion_tokens, temperature, top_p, stop, seed, tools, tool_choice and
// response_format with json_object or json_schema, and ignores other fields. For embeddings,
// it knows model, input as a text or a list of texts, encoding_format and dimensions. A
// conversation that grows from request to request is not read again from the beginning, and a
// new one copies the beginning that it shares with another, such as the instructions.
//
// It has no login and no encryption. Put it behind a server that has, before you open it to
// the internet.
type Handler struct {
	cfg      ServerConfig
	mux      *http.ServeMux
	names    []string
	models   map[string]*Model
	slots    chan struct{}
	waiting  atomic.Int64
	id       atomic.Int64
	draining atomic.Bool

	mu   sync.Mutex
	idle []*Session // the one used last at the end
}

// NewHandler returns a handler for a model.
func NewHandler(m *Model, cfg ServerConfig) (*Handler, error) {
	if m == nil || cfg.Sessions < 0 || cfg.Queue < 0 || cfg.Tokens < 0 || cfg.MaxBody < 0 {
		return nil, errors.New("language: NewHandler needs a model and no negative numbers")
	}
	o := cfg.Options
	if err := o.prepare(); err != nil {
		return nil, err
	}
	for _, v := range []struct {
		n       *int
		usually int
	}{{&cfg.Sessions, 1}, {&cfg.Queue, 16}, {&cfg.Tokens, 1024}} {
		if *v.n == 0 {
			*v.n = v.usually
		}
	}
	cfg.MaxBody = cmp.Or(cfg.MaxBody, 16<<20)
	h := &Handler{cfg: cfg, mux: http.NewServeMux(), models: map[string]*Model{m.info.Name: m}, slots: make(chan struct{}, cfg.Sessions)}
	for name, m := range cfg.Models {
		if m == nil {
			return nil, fmt.Errorf("language: model %q is nil", name)
		}
		h.models[name] = m
	}
	for name, m := range h.models {
		if m.template == nil {
			return nil, fmt.Errorf("%w (model %q)", ErrTemplate, name)
		}
		h.names = append(h.names, name)
	}
	for name, e := range cfg.Embedders {
		if e == nil || h.models[name] != nil {
			return nil, fmt.Errorf("language: embedder %q is nil or has the name of a model", name)
		}
		h.names = append(h.names, name)
	}
	slices.Sort(h.names)
	h.models[""] = m
	h.mux.HandleFunc("POST /v1/chat/completions", h.chat)
	h.mux.HandleFunc("POST /v1/embeddings", h.embeddings)
	h.mux.HandleFunc("GET /v1/models", h.list)
	h.mux.HandleFunc("GET /health", func(w http.ResponseWriter, _ *http.Request) {
		if h.draining.Load() {
			answer(w, http.StatusServiceUnavailable, map[string]string{"status": "draining"})
			return
		}
		answer(w, http.StatusOK, map[string]string{"status": "ok"})
	})
	return h, nil
}

// ServeHTTP implements http.Handler.
func (h *Handler) ServeHTTP(w http.ResponseWriter, r *http.Request) { h.mux.ServeHTTP(w, r) }

// Drain refuses new answers with status 503 and reports /health as draining, so that a load
// balancer sends requests elsewhere; answers that are being written finish.
// serve.ListenAndServe calls it when it stops.
func (h *Handler) Drain() { h.draining.Store(true) }

func answer(w http.ResponseWriter, status int, v any) {
	w.Header().Set("Content-Type", "application/json")
	w.WriteHeader(status)
	_ = json.NewEncoder(w).Encode(v)
}

func refuse(w http.ResponseWriter, status int, err error) {
	kind := "invalid_request_error"
	if status >= 500 {
		kind = "server_error"
	}
	answer(w, status, map[string]any{"error": map[string]any{"message": err.Error(), "type": kind}})
}

func (h *Handler) list(w http.ResponseWriter, _ *http.Request) {
	list := []any{}
	for _, name := range h.names {
		list = append(list, map[string]any{"id": name, "object": "model", "owned_by": "gopher-deep"})
	}
	answer(w, http.StatusOK, map[string]any{"object": "list", "data": list})
}

// content is a text, or a list of parts with texts.
type content string

func (c *content) UnmarshalJSON(b []byte) error {
	var parts []struct {
		Type string `json:"type"`
		Text string `json:"text"`
	}
	if err := json.Unmarshal(b, (*string)(c)); err == nil {
		return nil
	}
	if err := json.Unmarshal(b, &parts); err != nil {
		return errors.New("content must be a text or a list of parts")
	}
	for _, p := range parts {
		if p.Type != "text" {
			return fmt.Errorf("content of type %q is not possible, only text", p.Type)
		}
		*c += content(p.Text)
	}
	return nil
}

// texts is a text or a list of texts.
type texts []string

func (t *texts) UnmarshalJSON(b []byte) error {
	var one *string
	if err := json.Unmarshal(b, &one); err == nil {
		if one != nil {
			*t = texts{*one}
		}
		return nil
	}
	return json.Unmarshal(b, (*[]string)(t))
}

// toolCall is a call of a tool in the format of OpenAI.
type toolCall struct {
	Index    *int   `json:"index,omitempty"`
	ID       string `json:"id"`
	Type     string `json:"type"`
	Function struct {
		Name      string `json:"name"`
		Arguments string `json:"arguments"`
	} `json:"function"`
}

type request struct {
	Model    string `json:"model"`
	Messages []struct {
		Role      string     `json:"role"`
		Content   content    `json:"content"`
		ToolCalls []toolCall `json:"tool_calls"`
		CallID    string     `json:"tool_call_id"`
	} `json:"messages"`
	Tools []struct {
		Type     string `json:"type"`
		Function Tool   `json:"function"`
	} `json:"tools"`
	ToolChoice json.RawMessage `json:"tool_choice"`
	Format     *struct {
		Type   string `json:"type"`
		Schema *struct {
			Schema json.RawMessage `json:"schema"`
		} `json:"json_schema"`
	} `json:"response_format"`
	Stream      bool     `json:"stream"`
	MaxTokens   int      `json:"max_tokens"`
	MaxNew      int      `json:"max_completion_tokens"`
	Temperature *float64 `json:"temperature"`
	TopP        *float64 `json:"top_p"`
	Stop        texts    `json:"stop"`
	Seed        *uint64  `json:"seed"`
}

// options joins the wishes of a request with the settings of the server.
func (h *Handler) options(r *request) Options {
	o := h.cfg.Options
	for _, n := range []int{r.MaxTokens, r.MaxNew} {
		if n != 0 {
			o.Tokens = n
		}
	}
	if o.Tokens == 0 || o.Tokens > h.cfg.Tokens {
		o.Tokens = h.cfg.Tokens
	}
	if r.Temperature != nil {
		o.Temperature, o.Greedy = *r.Temperature, *r.Temperature == 0
	}
	if r.TopP != nil {
		o.TopP = *r.TopP
	}
	if r.Stop != nil {
		o.Stop = r.Stop
	}
	o.Rand = nil
	if r.Seed != nil {
		o.Rand = rand.New(rand.NewPCG(*r.Seed, 0))
	}
	return o
}

// shape reads tools, tool_choice and response_format.
func (r *request) shape(o *Options) error {
	for _, t := range r.Tools {
		if t.Type != "function" {
			return fmt.Errorf("tools of type %q are not possible, only function", t.Type)
		}
		o.Tools = append(o.Tools, t.Function)
	}
	if len(r.ToolChoice) > 0 && string(r.ToolChoice) != "null" {
		var choice struct {
			Function struct {
				Name string `json:"name"`
			} `json:"function"`
		}
		if json.Unmarshal(r.ToolChoice, &o.ToolChoice) != nil {
			if err := json.Unmarshal(r.ToolChoice, &choice); err != nil || choice.Function.Name == "" {
				return errors.New("tool_choice must be auto, none, required or a function")
			}
			o.ToolChoice = choice.Function.Name
		}
	}
	if r.Format == nil {
		return nil
	}
	switch r.Format.Type {
	case "text":
	case "json_object":
		o.Schema = mustSchema(map[string]any{"type": "object"})
	case "json_schema":
		if r.Format.Schema == nil || len(r.Format.Schema.Schema) == 0 {
			return errors.New("response_format json_schema needs a schema")
		}
		s, err := NewSchema(r.Format.Schema.Schema)
		if err != nil {
			return err
		}
		o.Schema = s
	default:
		return fmt.Errorf("response_format %q is not possible", r.Format.Type)
	}
	return nil
}

func (h *Handler) chat(w http.ResponseWriter, r *http.Request) {
	var q request
	if h.draining.Load() {
		refuse(w, http.StatusServiceUnavailable, errors.New("the server stops"))
		return
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, h.cfg.MaxBody)).Decode(&q); err != nil {
		refuse(w, http.StatusBadRequest, fmt.Errorf("the request is not possible: %v", err))
		return
	}
	m, ok := h.models[q.Model]
	if !ok {
		var answering []string
		for _, name := range h.names {
			if h.models[name] != nil {
				answering = append(answering, name)
			}
		}
		why := fmt.Errorf("there is no model %q that answers; those are %s", q.Model, strings.Join(answering, ", "))
		if h.cfg.Embedders[q.Model] != nil {
			why = fmt.Errorf("%q only makes vectors at /v1/embeddings; models that answer are %s", q.Model, strings.Join(answering, ", "))
		}
		refuse(w, http.StatusNotFound, why)
		return
	}
	messages := make([]Message, len(q.Messages))
	for i, msg := range q.Messages {
		messages[i] = Message{Role: msg.Role, Text: string(msg.Content), CallID: msg.CallID}
		if msg.Role == "developer" {
			messages[i].Role = "system"
		}
		for _, c := range msg.ToolCalls {
			messages[i].Calls = append(messages[i].Calls, Call{ID: c.ID, Name: c.Function.Name, Arguments: json.RawMessage(c.Function.Arguments)})
		}
	}
	// Mistakes must be known before the answer begins.
	o := h.options(&q)
	err := q.shape(&o)
	if err == nil {
		check := o
		err = check.prepare()
	}
	if err == nil {
		_, err = checkTools(o.Tools, o.ToolChoice, m.toolStyle())
	}
	var tokens []int
	if err == nil && len(messages) == 0 {
		err = errors.New("messages is empty")
	}
	if err == nil {
		tokens, err = m.tokens(messages, o.Tools, true)
	}
	if err == nil && len(tokens) > m.info.Context {
		err = fmt.Errorf("%w: %d tokens do not fit in %d", ErrTooLong, len(tokens), m.info.Context)
	}
	if err != nil {
		refuse(w, http.StatusBadRequest, err)
		return
	}

	leave, ok := h.enter(w, r)
	if !ok {
		return
	}
	defer leave()
	s := h.take(m, tokens)
	defer h.give(s)

	name := q.Model
	if name == "" {
		name = m.info.Name
	}
	reply := reply{ID: fmt.Sprintf("chatcmpl-%d", h.id.Add(1)), Created: time.Now().Unix(), Model: name, w: w}
	if q.Stream {
		reply.stream(r.Context(), s, tokens, o)
		return
	}
	a, err := s.write(r.Context(), tokens, o, true)
	if err != nil {
		if r.Context().Err() == nil {
			refuse(w, http.StatusInternalServerError, err)
		}
		return
	}
	reply.Object = "chat.completion"
	message := &said{Role: "assistant", Text: &a.Text, Thought: a.Thought, Calls: calls(a.Calls, false)}
	if a.Text == "" && len(a.Calls) > 0 {
		message.Text = nil
	}
	reply.Choices = []choiceOf{{Message: message, Reason: reason(a)}}
	reply.Usage = &usage{len(tokens), a.Tokens, len(tokens) + a.Tokens}
	answer(w, http.StatusOK, reply)
}

// enter waits for a free session. It returns false if the request is refused or given up.
func (h *Handler) enter(w http.ResponseWriter, r *http.Request) (leave func(), ok bool) {
	if h.waiting.Add(1) > int64(h.cfg.Sessions+h.cfg.Queue) {
		h.waiting.Add(-1)
		w.Header().Set("Retry-After", "5")
		refuse(w, http.StatusServiceUnavailable, errors.New("too many requests at the same time"))
		return nil, false
	}
	select {
	case h.slots <- struct{}{}:
	case <-r.Context().Done():
		h.waiting.Add(-1)
		return nil, false
	}
	return func() {
		<-h.slots
		h.waiting.Add(-1)
	}, true
}

// calls turns calls into the format of OpenAI; a stream numbers them.
func calls(list []Call, numbered bool) []toolCall {
	var out []toolCall
	for i, c := range list {
		t := toolCall{ID: c.ID, Type: "function"}
		t.Function.Name, t.Function.Arguments = c.Name, string(c.Arguments)
		if numbered {
			t.Index = &i
		}
		out = append(out, t)
	}
	return out
}

// take returns the idle session that knows most of a text, or a new one.
func (h *Handler) take(m *Model, tokens []int) *Session {
	h.mu.Lock()
	defer h.mu.Unlock()
	best, known := -1, 0
	for i, s := range h.idle {
		if n := shared(s.tokens, tokens); s.m == m && n > known {
			best, known = i, n
		}
	}
	// A session that shares only a beginning, such as the instructions, stays for its own
	// conversation as long as there is space for others; the new one gets a copy of what
	// they share, so that it does not read it again.
	if best >= 0 && (known >= len(h.idle[best].tokens)*3/4 || len(h.idle) >= h.cfg.Sessions) {
		s := h.idle[best]
		h.idle = slices.Delete(h.idle, best, best+1)
		return s
	}
	if best >= 0 && known >= shareFrom {
		return h.idle[best].copyOf(known)
	}
	return m.NewSession()
}

// shareFrom is the smallest number of tokens at the start that a new session copies from
// another instead of reading them.
const shareFrom = 16

// give keeps a session for the next request and forgets the oldest if there are too many.
func (h *Handler) give(s *Session) {
	h.mu.Lock()
	defer h.mu.Unlock()
	h.idle = append(h.idle, s)
	if len(h.idle) > h.cfg.Sessions {
		h.idle = slices.Delete(h.idle, 0, 1)
	}
}

type usage struct {
	Read  int `json:"prompt_tokens"`
	Wrote int `json:"completion_tokens"`
	All   int `json:"total_tokens"`
}

type choiceOf struct {
	Index   int     `json:"index"`
	Message *said   `json:"message,omitempty"`
	Delta   *delta  `json:"delta,omitempty"`
	Reason  *string `json:"finish_reason"`
}

// said is an answer in the format of OpenAI.
type said struct {
	Role    string     `json:"role"`
	Text    *string    `json:"content"`
	Thought string     `json:"reasoning_content,omitempty"`
	Calls   []toolCall `json:"tool_calls,omitempty"`
}

type delta struct {
	Role    string     `json:"role,omitempty"`
	Text    string     `json:"content,omitempty"`
	Thought string     `json:"reasoning_content,omitempty"`
	Calls   []toolCall `json:"tool_calls,omitempty"`
}

type reply struct {
	ID      string     `json:"id"`
	Object  string     `json:"object"`
	Created int64      `json:"created"`
	Model   string     `json:"model"`
	Choices []choiceOf `json:"choices"`
	Usage   *usage     `json:"usage,omitempty"`
	w       http.ResponseWriter
}

func reason(a Answer) *string {
	s := "length"
	switch {
	case len(a.Calls) > 0:
		s = "tool_calls"
	case a.Complete:
		s = "stop"
	}
	return &s
}

// stream sends an answer piece by piece as server-sent events.
func (r reply) stream(ctx context.Context, s *Session, tokens []int, o Options) {
	r.Object = "chat.completion.chunk"
	r.w.Header().Set("Content-Type", "text/event-stream")
	r.w.Header().Set("Cache-Control", "no-cache")
	control := http.NewResponseController(r.w)
	send := func(v any) bool {
		b, err := json.Marshal(v)
		if err == nil {
			_, err = fmt.Fprintf(r.w, "data: %s\n\n", b)
		}
		if err == nil {
			err = control.Flush()
		}
		return err == nil || errors.Is(err, http.ErrNotSupported)
	}
	piece := func(d delta, reason *string) bool {
		r.Choices = []choiceOf{{Delta: &d, Reason: reason}}
		return send(r)
	}
	if !piece(delta{Role: "assistant"}, nil) {
		return
	}
	own := o.OnText
	o.OnText = func(text string) bool { return piece(delta{Text: text}, nil) && (own == nil || own(text)) }
	ownThought := o.OnThought
	o.OnThought = func(text string) bool {
		return piece(delta{Thought: text}, nil) && (ownThought == nil || ownThought(text))
	}
	a, err := s.write(ctx, tokens, o, true)
	if err != nil {
		send(map[string]any{"error": map[string]any{"message": err.Error(), "type": "server_error"}})
		return
	}
	if len(a.Calls) > 0 && !piece(delta{Calls: calls(a.Calls, true)}, nil) {
		return
	}
	r.Usage = &usage{len(tokens), a.Tokens, len(tokens) + a.Tokens}
	piece(delta{}, reason(a))
	_, _ = fmt.Fprint(r.w, "data: [DONE]\n\n")
	_ = control.Flush()
}
