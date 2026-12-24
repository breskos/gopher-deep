package language

import (
	"context"
	"encoding/json"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/internal/gguf"
	"github.com/breskos/gopher-deep/internal/kernels"
)

// longModel is the tiny model with room for 4096 tokens, and settings changed by change.
func longModel(t testing.TB, cfg Config, change func(v map[string]any)) *Model {
	t.Helper()
	n := newTiny("llama")
	v := n.settings()
	v["llama.context_length"] = int64(4096)
	if change != nil {
		change(v)
	}
	return open(t, n.writeGGUF(t, gguf.F32, v), cfg)
}

const weather = `{"type":"object","properties":{"city":{"enum":["Bonn","Rome"]},"days":{"type":"integer"}},"required":["city"]}`

func TestSchemaAnswer(t *testing.T) {
	m := longModel(t, Config{}, nil)
	schema := `{"type":"object","properties":{"name":{"type":"string","maxLength":12},"ok":{"type":"boolean"},
		"tags":{"type":"array","items":{"enum":["a","bc"]},"maxItems":3},"score":{"type":["number","null"]}},"required":["name","ok"]}`
	s, err := NewSchema([]byte(schema))
	if err != nil {
		t.Fatal(err)
	}
	complete := 0
	for seed := range 6 {
		a, err := m.Chat(context.Background(), []Message{{Role: "user", Text: "Describe a thing"}},
			Options{Schema: s, Temperature: 1, Tokens: 1500, Rand: rand.New(rand.NewPCG(uint64(seed), 1)), Draft: m})
		if err != nil {
			t.Fatal(err)
		}
		if !a.Complete {
			continue
		}
		complete++
		var v map[string]any
		if !s.valid([]byte(a.Text)) || json.Unmarshal([]byte(a.Text), &v) != nil {
			t.Errorf("the answer %q does not fit", a.Text)
		}
		if _, ok := v["name"].(string); !ok {
			t.Errorf("the answer %q has no name", a.Text)
		}
	}
	if complete == 0 {
		t.Error("no answer is complete")
	}
	// Without space, the guide ends with a text that is not complete.
	a, err := m.Chat(context.Background(), []Message{{Role: "user", Text: "x"}}, Options{Schema: s, Tokens: 3, Greedy: true})
	if err != nil || a.Complete || !strings.HasPrefix(strings.TrimSpace(a.Text), "{") {
		t.Errorf("%+v, %v", a, err)
	}
	if _, err := m.Chat(context.Background(), []Message{{Role: "user", Text: "x"}}, Options{Schema: s, Tools: []Tool{{Name: "f"}}}); err == nil {
		t.Error("Schema and Tools work together")
	}
}

func TestToolsRequired(t *testing.T) {
	tools := []Tool{{Name: "weather", Description: "The weather", Parameters: json.RawMessage(weather)}, {Name: "time", Parameters: json.RawMessage(`{"properties":{}}`)}}
	ctx := context.Background()
	for _, template := range []Template{ChatML, Llama3} {
		m := longModel(t, Config{Template: template}, nil)
		for _, choice := range []string{"weather", ToolsRequired} {
			done := false
			for seed := range 6 {
				a, err := m.Chat(ctx, []Message{{Role: "user", Text: "Weather in Bonn?"}},
					Options{Tools: tools, ToolChoice: choice, Temperature: 1, Tokens: 1000, Rand: rand.New(rand.NewPCG(uint64(seed), 2))})
				if err != nil {
					t.Fatal(err)
				}
				if !a.Complete {
					continue
				}
				done = true
				if len(a.Calls) != 1 || choice == "weather" && a.Calls[0].Name != "weather" || !strings.HasPrefix(a.Calls[0].ID, "call_") {
					t.Fatalf("%q: %+v", choice, a)
				}
				c := a.Calls[0]
				schema := `{"properties":{}}`
				if c.Name == "weather" {
					schema = weather
				}
				if s, _ := NewSchema([]byte(schema)); !s.valid(c.Arguments) {
					t.Errorf("the arguments %s do not fit", c.Arguments)
				}
				break
			}
			if !done {
				t.Errorf("%q: no call is complete", choice)
			}
		}
	}
	// A session keeps the call in its messages.
	m := longModel(t, Config{}, nil)
	s := m.NewSession()
	a, err := s.Ask(ctx, "Weather?", Options{Tools: tools, ToolChoice: "time", Greedy: true, Tokens: 1000})
	if err != nil || !a.Complete || len(s.Messages) != 2 || len(s.Messages[1].Calls) != 1 {
		t.Fatalf("%+v, %v, %+v", a, err, s.Messages)
	}
	s.Messages = append(s.Messages, Message{Role: "tool", Text: "12:00", CallID: a.Calls[0].ID})
	if _, err := s.Ask(ctx, "And now?", Options{Tools: tools, ToolChoice: ToolsNone, Tokens: 3}); err != nil {
		t.Fatal(err)
	}
}

func TestToolsWrong(t *testing.T) {
	m := longModel(t, Config{}, nil)
	ctx := context.Background()
	msgs := []Message{{Role: "user", Text: "x"}}
	for name, o := range map[string]Options{
		"no name":   {Tools: []Tool{{}}},
		"twice":     {Tools: []Tool{{Name: "a"}, {Name: "a"}}},
		"schema":    {Tools: []Tool{{Name: "a", Parameters: json.RawMessage(`{"type":"thing"}`)}}},
		"choice":    {Tools: []Tool{{Name: "a"}}, ToolChoice: "b"},
		"no tools":  {ToolChoice: ToolsRequired},
		"no person": {Tools: []Tool{{Name: "a"}}},
	} {
		in := msgs
		if name == "no person" {
			in = []Message{{Role: "system", Text: "x"}}
			m := longModel(t, Config{Template: Llama3}, nil)
			if _, err := m.Chat(ctx, in, o); err == nil {
				t.Errorf("%s: no error", name)
			}
			continue
		}
		if _, err := m.Chat(ctx, in, o); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := m.Chat(ctx, []Message{{Role: "tool", Text: "1"}, {Role: "user", Text: "x"}}, Options{Tokens: 2, ToolChoice: ToolsNone}); err != nil {
		t.Error(err)
	}
}

func TestWithTools(t *testing.T) {
	tools := []Tool{{Name: "weather", Parameters: json.RawMessage(weather)}, {Name: "time"}}
	calls := []Call{{ID: "1", Name: "weather", Arguments: json.RawMessage(`{"city":"Bonn"}`)}, {ID: "2", Name: "time"}}
	conversation := []Message{
		{Role: "system", Text: "Be brief."}, {Role: "user", Text: "Weather and time?"},
		{Role: "assistant", Text: "Let me look.", Calls: calls},
		{Role: "tool", Text: "sunny", CallID: "1"}, {Role: "tool", Text: "noon", CallID: "2"},
	}
	m := longModel(t, Config{}, nil)
	out, err := m.withTools(conversation, tools)
	if err != nil {
		t.Fatal(err)
	}
	want := []string{"system", "user", "assistant", "user"}
	if len(out) != 4 || !slices.Equal([]string{out[0].Role, out[1].Role, out[2].Role, out[3].Role}, want) {
		t.Fatalf("%+v", out)
	}
	for _, s := range []string{"Be brief.\n\n# Tools", `"name":"weather"`, "</tools>"} {
		if !strings.Contains(out[0].Text, s) {
			t.Errorf("the instructions lack %q: %s", s, out[0].Text)
		}
	}
	if out[2].Text != "Let me look.\n<tool_call>\n{\"name\":\"weather\",\"arguments\":{\"city\":\"Bonn\"}}\n</tool_call>\n<tool_call>\n{\"name\":\"time\",\"arguments\":{}}\n</tool_call>" {
		t.Errorf("%q", out[2].Text)
	}
	if out[3].Text != "<tool_response>\nsunny\n</tool_response>\n<tool_response>\nnoon\n</tool_response>" {
		t.Errorf("%q", out[3].Text)
	}
	if out, _ := m.withTools(conversation[1:2], tools); out[0].Role != "system" || len(out) != 2 {
		t.Errorf("no instructions: %+v", out)
	}

	l := longModel(t, Config{Template: Llama3}, nil)
	out, err = l.withTools(conversation, tools)
	if err != nil {
		t.Fatal(err)
	}
	if len(out) != 5 || out[3].Role != "ipython" || !strings.HasPrefix(out[1].Text, "Given the following functions") ||
		!strings.Contains(out[1].Text, `{"type":"function","name":"weather"`) || !strings.HasSuffix(out[1].Text, "Weather and time?") ||
		out[2].Text != "Let me look.\n{\"name\":\"weather\",\"parameters\":{\"city\":\"Bonn\"}}\n{\"name\":\"time\",\"parameters\":{}}" {
		t.Errorf("%+v", out)
	}
	if _, err := l.withTools([]Message{{Role: "system", Text: "x"}}, tools); err == nil {
		t.Error("tools without a question")
	}
	if _, err := m.withTools(conversation, []Tool{{Name: "x", Parameters: json.RawMessage(`{`)}}); err == nil {
		t.Error("broken parameters")
	}
}

func TestCalls(t *testing.T) {
	m := longModel(t, Config{}, nil)
	rng := rand.New(rand.NewPCG(1, 1))
	text, calls := m.calls("I look.\n<tool_call>\n{\"name\": \"a\", \"arguments\": {\"x\": 1}}\n</tool_call>\n<tool_call>{\"name\":\"b\",\"arguments\":\"{\\\"y\\\": 2}\"}</tool_call><tool_call>broken</tool_call> end <tool_call>{\"name\":\"c\"}", rng)
	if text != "I look.\n\n<tool_call>broken</tool_call> end" || len(calls) != 3 {
		t.Fatalf("%q %+v", text, calls)
	}
	if string(calls[0].Arguments) != `{"x":1}` || string(calls[1].Arguments) != `{"y":2}` || string(calls[2].Arguments) != `{}` || calls[0].ID == calls[1].ID {
		t.Errorf("%+v", calls)
	}
	if text, calls := m.calls("no calls", rng); text != "no calls" || calls != nil {
		t.Errorf("%q %v", text, calls)
	}

	l := longModel(t, Config{Template: Llama3}, nil)
	text, calls = l.calls(` {"name": "a", "parameters": {"x": 1}} {"name": "b", "parameters": {}}`, rng)
	if text != "" || len(calls) != 2 || string(calls[0].Arguments) != `{"x":1}` {
		t.Errorf("%q %+v", text, calls)
	}
	for _, s := range []string{"plain text", `{"other": 1}`} {
		if text, calls := l.calls(s, rng); text != s || calls != nil {
			t.Errorf("%q: %q %v", s, text, calls)
		}
	}
}

func TestLazyGuide(t *testing.T) {
	m := longModel(t, Config{}, nil)
	call, err := checkTools([]Tool{{Name: "weather", Parameters: json.RawMessage(weather)}}, "", hermes)
	if err != nil {
		t.Fatal(err)
	}
	allowed := func(g *guide, text string) bool {
		scores := make([]float32, m.words.Len())
		if err := g.allow(scores); err != nil {
			t.Fatal(err)
		}
		token, ok := m.words.Token(text)
		return ok && !math.IsInf(float64(scores[token]), -1)
	}
	g := m.toolGuide(call, "")
	g.take([]byte("Hi <tool_"))
	if g.active || !allowed(g, "x") {
		t.Fatal("the guide starts too early")
	}
	g.take([]byte("call>\n{\"na"))
	if !g.active || !allowed(g, "m") || allowed(g, "x") || allowed(g, "<|im_end|>") {
		t.Fatal("the guide does not follow the call")
	}
	g.take([]byte(`me": "weather", "arguments": {"city": "Rome"}`))
	if !allowed(g, "}") || allowed(g, ",") {
		t.Error("the call cannot end")
	}
	g.take([]byte("}\n</tool_call>\n<tool_call>"))
	if !g.active {
		t.Error("the second call does not start the guide")
	}
	g.take([]byte(`{"name":"weather","arguments":{"city":"Bonn"}}`))
	if g.active {
		t.Error("the guide goes on after the call")
	}
	// A token that ends the call and goes on is allowed.
	g = m.toolGuide(call, "")
	g.take([]byte(`<tool_call>{"name":"weather","arguments":{"city":"Bonn"}`))
	if !allowed(g, "}") {
		t.Error("} is not allowed")
	}

	l := longModel(t, Config{Template: Llama3}, nil)
	for text, active := range map[string]bool{"  {": true, " Sure": false, "": false} {
		g := l.toolGuide(call, "")
		g.take([]byte(text))
		if g.active != active {
			t.Errorf("%q: %v", text, g.active)
		}
	}
	g = l.toolGuide(call, "")
	g.take([]byte(`{"name":"weather","parameters":{"city":"Bonn"}} {`))
	if g.active || !g.never {
		t.Error("a second object starts the guide")
	}
	if g := l.toolGuide(call, ToolsNone); g != nil {
		t.Error("ToolsNone guides")
	}
	// A text that does not fit ends the guide.
	g = m.toolGuide(call, "")
	g.take([]byte("<tool_call>xyz"))
	if g.active {
		t.Error("the guide goes on after a mistake")
	}
}

func TestQuietWriter(t *testing.T) {
	for _, c := range []struct {
		quiet  string
		first  bool
		pieces []string
		want   string
	}{
		{callStart, false, []string{"Hi <tool", "_call>{\"a\"", "}</tool_call>"}, "Hi "},
		{callStart, false, []string{"Hi <to", "day"}, "Hi <today"},
		{"{", true, []string{"{\"a\":", "1}"}, ""},
		{"{", true, []string{"Use {x}"}, "Use {x}"},
	} {
		var got strings.Builder
		w := writer{quiet: c.quiet, quietFirst: c.first, on: func(s string) bool { got.WriteString(s); return true }}
		for _, p := range c.pieces {
			w.add([]byte(p))
		}
		w.finish()
		if got.String() != c.want || w.text.String() != strings.Join(c.pieces, "") {
			t.Errorf("%q: %q", c.pieces, got.String())
		}
	}
}

func TestEmbed(t *testing.T) {
	ctx := context.Background()
	m := longModel(t, Config{}, nil)
	if m.Info().Pooling != "mean" {
		t.Errorf("pooling %q", m.Info().Pooling)
	}
	a, err := m.Embed(ctx, "the cat")
	if err != nil {
		t.Fatal(err)
	}
	b, _ := m.Embed(ctx, "the cat")
	c, _ := m.Embed(ctx, strings.Repeat("a dog ", 60))
	if len(a) != m.Info().Width || math.Abs(dot(a, a)-1) > 1e-5 || !slices.Equal(a, b) || slices.Equal(a, c) {
		t.Errorf("%v %v", a, c)
	}
	for kind, pooling := range map[int64]string{2: "first", 3: "last"} {
		p := longModel(t, Config{}, func(v map[string]any) { v["llama.pooling_type"] = kind })
		v, err := p.Embed(ctx, "the cat")
		if err != nil || p.Info().Pooling != pooling || slices.Equal(v, a) {
			t.Errorf("%s: %v, %v", pooling, p.Info().Pooling, err)
		}
	}
	if _, err := m.Embed(ctx, ""); err == nil {
		t.Error("an empty text")
	}
	short := tinyModel(t)
	if _, err := short.Embed(ctx, strings.Repeat("a b ", 200)); !errors.Is(err, ErrTooLong) {
		t.Error(err)
	}
	done, cancel := context.WithCancel(ctx)
	cancel()
	if _, err := m.Embed(done, "x"); !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
}

func TestFolderPooling(t *testing.T) {
	n := newTiny("llama")
	dir := n.writeFolder(t, false, nil)
	if err := os.MkdirAll(filepath.Join(dir, "1_Pooling"), 0o755); err != nil {
		t.Fatal(err)
	}
	writeJSON(t, filepath.Join(dir, "1_Pooling", "config.json"), map[string]any{"pooling_mode_lasttoken": true})
	if m := open(t, dir, Config{}); m.Info().Pooling != "last" {
		t.Errorf("pooling %q", m.Info().Pooling)
	}
}

func TestMemory8(t *testing.T) {
	ctx := context.Background()
	full, small := longModel(t, Config{}, nil), longModel(t, Config{MemoryBits: 8}, nil)
	text := strings.Repeat("the theory then ", 40)
	a, b := full.NewSession(), small.NewSession()
	want, _, err := a.follow(ctx, full.words.Encode(text))
	if err != nil {
		t.Fatal(err)
	}
	want = slices.Clone(want)
	got, _, err := b.follow(ctx, small.words.Encode(text))
	if err != nil {
		t.Fatal(err)
	}
	worst := 0.0
	for i := range want {
		worst = max(worst, math.Abs(float64(want[i]-got[i])))
	}
	if worst > 0.05 || b.Bytes()*2 > a.Bytes() {
		t.Errorf("scores differ by %v; %d bytes instead of %d", worst, b.Bytes(), a.Bytes())
	}
	if _, err := Load("x", Config{MemoryBits: 16}); err == nil || !strings.Contains(err.Error(), "16 bits") {
		t.Error(err)
	}
}

func TestSessionCopy(t *testing.T) {
	ctx := context.Background()
	for _, bits := range []int{0, 8} {
		m := longModel(t, Config{MemoryBits: bits}, nil)
		s := m.NewSession("You read documents.")
		doc := []Message{{Role: "user", Text: strings.Repeat("the theory ", 30)}}
		if _, err := s.Chat(ctx, doc, Options{Tokens: 1}); err != nil {
			t.Fatal(err)
		}
		c := s.Copy()
		if c.Len() != s.Len() || len(c.Messages) != 1 || c.Bytes() == 0 {
			t.Fatalf("%d of %d tokens", c.Len(), s.Len())
		}
		more := append(slices.Clone(doc), Message{Role: "assistant", Text: "ok"}, Message{Role: "user", Text: "Summary?"})
		want, err := m.Chat(ctx, more, Options{Greedy: true, Tokens: 8})
		if err != nil {
			t.Fatal(err)
		}
		got, err := c.Chat(ctx, more, Options{Greedy: true, Tokens: 8})
		if err != nil || got.Text != want.Text || got.Read >= want.Read {
			t.Errorf("%d bits: %q read %d, want %q read %d, %v", bits, got.Text, got.Read, want.Text, want.Read, err)
		}
	}
}

// TestShareBeginnings checks that a new conversation of the server copies the instructions
// that it shares with another one.
func TestShareBeginnings(t *testing.T) {
	ctx := context.Background()
	m := longModel(t, Config{}, nil)
	h, err := NewHandler(m, ServerConfig{Sessions: 4})
	if err != nil {
		t.Fatal(err)
	}
	system := Message{Role: "system", Text: strings.Repeat("Answer briefly and kindly. ", 10)}
	first, _ := m.Tokens([]Message{system, {Role: "user", Text: strings.Repeat("Hello there. ", 20)}}, true)
	second, _ := m.Tokens([]Message{system, {Role: "user", Text: "Something else entirely, please"}}, true)
	s := h.take(m, first)
	if _, err := s.write(ctx, first, Options{Tokens: 2}, true); err != nil {
		t.Fatal(err)
	}
	h.give(s)
	c := h.take(m, second)
	known := shared(first, second)
	if c == s || c.Len() != known || known < shareFrom || len(h.idle) != 1 {
		t.Errorf("the new session knows %d tokens, they share %d", c.Len(), known)
	}
	if other := h.take(m, []int{1, 2, 3}); other.Len() != 0 {
		t.Error("a session without a shared beginning knows tokens")
	}
}

// useTexts gives the model other texts of tokens, for the guide.
func useTexts(m *Model, texts [][]byte) {
	t := m.texts
	t.once.Do(func() {})
	t.texts = texts
	all := make([]int, len(texts))
	for i := range all {
		all[i] = i
	}
	slices.SortFunc(all, func(a, c int) int { return strings.Compare(string(texts[a]), string(texts[c])) })
	var others []int
	t.plain = nil
	for _, i := range all {
		if strings.ContainsAny(string(texts[i]), "\"\\\n") {
			others = append(others, i)
		} else {
			t.plain = append(t.plain, i)
		}
	}
	t.all, t.others = t.sort(all), t.sort(others)
}

func TestGuideMask(t *testing.T) {
	m := longModel(t, Config{}, nil)
	words := []string{"}", "}\n", "}\n<", "x", "\"", "a", "ab", "\\n", "\n", "{", "{\"", "zz"}
	texts := make([][]byte, len(words))
	for i, w := range words {
		texts[i] = []byte(w)
	}
	useTexts(m, texts)
	fits := func(g *guide, n int) []string {
		scores := make([]float32, n)
		if err := g.allow(scores); err != nil {
			return []string{err.Error()}
		}
		var out []string
		for i, s := range scores {
			if !math.IsInf(float64(s), -1) {
				out = append(out, words[i])
			}
		}
		return out
	}
	open := mustSchema(map[string]any{"type": "object"})
	g := newGuide(m, open, "", "")
	g.take([]byte(`{"x":"ab`))
	if got := fits(g, len(words)); !slices.Equal(got, []string{"}", "x", "\"", "a", "ab", "\\n", "{", "{\"", "zz"}) {
		t.Errorf("in a string: %q", got)
	}
	g = newGuide(m, open, "", "")
	g.take([]byte(`{"x":`))
	if got := fits(g, 3); got[0] != errNoToken.Error() {
		t.Errorf("no token: %q", got)
	}
	call, _ := checkTools([]Tool{{Name: "f", Parameters: json.RawMessage(`{"properties":{}}`)}}, "", hermes)
	g = m.toolGuide(call, "")
	g.take([]byte(`<tool_call>{"name":"f","arguments":{}`))
	if got := fits(g, len(words)); !slices.Equal(got, []string{"}", "}\n", "}\n<", "\n"}) {
		t.Errorf("after the call: %q", got)
	}
}

func TestCopyOnDevice(t *testing.T) {
	m := longModel(t, Config{}, nil)
	s := m.NewSession()
	if _, err := s.Generate(context.Background(), "the theory", Options{Tokens: 1}); err != nil {
		t.Fatal(err)
	}
	*kernels.CardOf(&s.caches[0]) = 1
	if c := s.Copy(); c.Len() != 0 {
		t.Errorf("a copy of a memory on a device knows %d tokens", c.Len())
	}
}

// BenchmarkGuide measures the guide with a vocabulary of the size of Qwen's, in an object and
// inside a string.
func BenchmarkGuide(b *testing.B) {
	m := longModel(b, Config{}, nil)
	rng := rand.New(rand.NewPCG(1, 1))
	const n = 150_000
	pieces := []string{"\"", "\":", ",\"", "{\"", "}", "]", "[", " ", "\n", "  ", "0", "12", ".", "-", "true", "null", "\\n", "é", "日本"}
	letters := "abcdefghijklmnopqrstuvwxyz"
	texts := make([][]byte, n)
	for i := range n {
		var w []byte
		if rng.IntN(4) == 0 {
			w = []byte(pieces[rng.IntN(len(pieces))] + pieces[rng.IntN(len(pieces))])
		} else {
			if rng.IntN(2) == 0 {
				w = append(w, ' ')
			}
			for range 2 + rng.IntN(7) {
				w = append(w, letters[rng.IntN(len(letters))])
			}
		}
		texts[i] = w
	}
	useTexts(m, texts)
	s, _ := NewSchema([]byte(weather))
	scores := make([]float32, n)
	for name, text := range map[string]string{"object": `{"city": "Bonn", `, "string": `{"city": "Bonn", "x`} {
		if name == "string" {
			s = mustSchema(map[string]any{"type": "object"})
		}
		b.Run(name, func(b *testing.B) {
			g := newGuide(m, s, "", "")
			g.take([]byte(text))
			for b.Loop() {
				if err := g.allow(scores); err != nil {
					b.Fatal(err)
				}
			}
		})
	}
}
