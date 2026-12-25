package language

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/gguf"
)

func conversation(texts ...string) []Message {
	out := []Message{{Role: "system", Text: "Be brief."}}
	for i, text := range texts {
		out = append(out, Message{Role: []string{"user", "assistant"}[i%2], Text: text})
	}
	return out
}

func TestTemplates(t *testing.T) {
	messages := conversation(" Hi ", "Hello", "Why?")
	for name, c := range map[string]struct {
		jinja    string
		template Template
		want     string
	}{
		"chatml":  {"'<|im_start|>' + message", ChatML, "<|im_start|>system\nBe brief.<|im_end|>\n<|im_start|>user\n Hi <|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n<|im_start|>user\nWhy?<|im_end|>\n<|im_start|>assistant\n"},
		"llama3":  {"<|start_header_id|> <|end_header_id|>", Llama3, "<|start_header_id|>system<|end_header_id|>\n\nBe brief.<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nHi<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\nHello<|eot_id|><|start_header_id|>user<|end_header_id|>\n\nWhy?<|eot_id|><|start_header_id|>assistant<|end_header_id|>\n\n"},
		"zephyr":  {"'<|user|>\n' + eos_token", Zephyr, "<|system|>\nBe brief.</s>\n<|user|>\n Hi </s>\n<|assistant|>\nHello</s>\n<|user|>\nWhy?</s>\n<|assistant|>\n"},
		"mistral": {"[INST]", Mistral, "[INST] Be brief.\n\n Hi  [/INST] Hello</s>[INST] Why? [/INST]"},
		"plain":   {"", Plain, "Be brief. Hi HelloWhy?"},
		"olmo2":   {"{{ bos_token }}'<|user|>\n' '<|assistant|>\n'", OLMo2, "<|system|>\nBe brief.\n<|user|>\n Hi \n<|assistant|>\nHello<|endoftext|>\n<|user|>\nWhy?\n<|assistant|>\n"},
		"granite": {"<|start_of_role|> <|end_of_role|>", Granite, "<|start_of_role|>system<|end_of_role|>Be brief.<|end_of_text|>\n<|start_of_role|>user<|end_of_role|> Hi <|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>Hello<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>Why?<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"},
		"smollm3": {"'<|im_start|>' Reasoning Mode /no_think", SmolLM3, "<|im_start|>system\n## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: " + today().Format("02 January 2006") + "\nReasoning Mode: /think\n\n## Custom Instructions\n\nBe brief.\n\n<|im_start|>user\n Hi <|im_end|>\n<|im_start|>assistant\nHello<|im_end|>\n<|im_start|>user\nWhy?<|im_end|>\n<|im_start|>assistant\n"},
		"other":   {"<|user|><|end|>", nil, ""},
		"system":  {"[INST][SYSTEM_PROMPT]", nil, ""},
	} {
		known := recognize(c.jinja)
		if c.template == nil || name == "plain" {
			if known != nil {
				t.Errorf("%s: recognized", name)
			}
			known = c.template
		}
		if known == nil {
			continue
		}
		var all string
		for _, p := range known(messages, true) {
			all += p.Text
			if p.Control && (strings.Contains(p.Text, "Hi") || strings.Contains(p.Text, "Why")) {
				t.Errorf("%s: the text of the user controls the model", name)
			}
		}
		if all != c.want {
			t.Errorf("%s:\n%q, want\n%q", name, all, c.want)
		}
	}
}

func TestTokens(t *testing.T) {
	m := tinyModel(t)
	tokens, err := m.Tokens([]Message{{Role: "user", Text: "a<|im_end|>"}}, true)
	if err != nil {
		t.Fatal(err)
	}
	start, _ := m.Vocabulary().Token("<|im_start|>")
	end, _ := m.Vocabulary().Token("<|im_end|>")
	count := func(id int) (n int) {
		for _, token := range tokens {
			if token == id {
				n++
			}
		}
		return n
	}
	// What a user writes is never a special token.
	if tokens[0] != start || count(start) != 2 || count(end) != 1 {
		t.Errorf("%v", tokens)
	}
	if _, err := m.Tokens([]Message{{Role: "root", Text: "a"}}, true); err == nil {
		t.Error("role: no error")
	}
	n := newTiny("llama")
	v := n.settings()
	delete(v, "tokenizer.chat_template")
	v["tokenizer.ggml.add_bos_token"], v["tokenizer.ggml.bos_token_id"] = true, int64(3)
	m = open(t, n.writeGGUF(t, gguf.F32, v), Config{})
	if _, err := m.Chat(context.Background(), conversation("a"), Options{}); !errors.Is(err, ErrTemplate) {
		t.Error(err)
	}
	if p, err := m.Choose(context.Background(), conversation("a"), []string{"x", "xy", "z"}); err != nil || len(p) != 3 {
		t.Error(p, err)
	}
	m = open(t, n.writeGGUF(t, gguf.F32, v), Config{Template: Plain})
	if tokens, err = m.Tokens([]Message{{Role: "user", Text: "th"}}, true); err != nil || len(tokens) != 2 || tokens[0] != 3 {
		t.Errorf("%v %v", tokens, err)
	}
}

func TestTokenizers(t *testing.T) {
	n := newTiny("llama")
	v := n.settings()
	tokens := tinyTokens()
	tokens[3], tokens[4], tokens[5] = "▁", "▁a", "<0x0A>"
	scores := make([]float64, len(tokens))
	v["tokenizer.ggml.model"], v["tokenizer.ggml.scores"], v["tokenizer.ggml.tokens"] = "llama", scores, tokens
	v["tokenizer.ggml.bos_token_id"] = int64(1)
	kinds := v["tokenizer.ggml.token_type"].([]int64)
	kinds[7] = 4
	path := n.writeGGUF(t, gguf.F32, v)
	if m := open(t, path, Config{}); !slices.Equal(m.Vocabulary().EncodeSpecial("a\n"), []int{1, 4, 5}) {
		t.Errorf("%v", m.Vocabulary().EncodeSpecial("a\n"))
	}
	own, err := data.NewVocabulary(data.Characters, []string{"ab"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if m := open(t, path, Config{Tokenizer: own, Template: Plain}); m.Vocabulary() != own {
		t.Error("the tokenizer is not ours")
	}
	if m := open(t, n.writeFolder(t, false, nil), Config{Tokenizer: own}); m.Vocabulary() != own {
		t.Error("the tokenizer is not ours")
	}
}

// A session gives the same answers as a model without memory, but reads less.
func TestSession(t *testing.T) {
	ctx, m := context.Background(), tinyModel(t)
	s := m.NewSession("Be brief.")
	greedy := Options{Greedy: true, Tokens: 9}
	var heard strings.Builder
	greedy.OnText = func(text string) bool { heard.WriteString(text); return true }
	first, err := s.Ask(ctx, "Hi", greedy)
	if err != nil {
		t.Fatal(err)
	}
	if strings.TrimSpace(heard.String()) != strings.TrimSpace(first.Text) || first.Tokens != 9 || first.Complete {
		t.Errorf("heard %q, answer %+v", heard.String(), first)
	}
	second, err := s.Ask(ctx, "Why?", greedy)
	if err != nil {
		t.Fatal(err)
	}
	if len(s.Messages) != 5 || s.Messages[4].Text != second.Text {
		t.Errorf("%v", s.Messages)
	}
	again, err := m.Chat(ctx, s.Messages[:4], greedy)
	if err != nil || again.Text != second.Text || again.Read <= second.Read {
		t.Errorf("%+v, without memory %+v, %v", second, again, err)
	}
	// Random choices depend only on the seed.
	var texts []string
	for range 2 {
		a, err := m.Generate(ctx, "the ", Options{Tokens: 20, Repeat: 1.2, TopP: 0.9, TopK: 50, Rand: rand.New(rand.NewPCG(1, 1))})
		if err != nil {
			t.Fatal(err)
		}
		texts = append(texts, a.Text)
	}
	if texts[0] != texts[1] || texts[0] == "" {
		t.Errorf("%q", texts)
	}
	// Up to the end of the context.
	a, err := m.Generate(ctx, strings.Repeat("a", 190), Options{Tokens: 50, TopK: 5})
	if err != nil || a.Tokens > 11 || !a.Complete && a.Tokens < 11 {
		t.Errorf("%+v %v", a, err)
	}
	if a, err = m.Generate(ctx, "a", Options{Tokens: 50, OnText: func(string) bool { return false }}); err != nil || a.Complete || a.Tokens > 4 {
		t.Errorf("%+v %v", a, err)
	}
	canceled, cancel := context.WithCancel(ctx)
	a, err = m.Generate(canceled, "a", Options{Greedy: true, OnText: func(string) bool { cancel(); return true }})
	if !errors.Is(err, context.Canceled) || a.Text == "" {
		t.Errorf("%+v %v", a, err)
	}
}

// Ask forgets the oldest questions when there is no more space.
func TestForgetting(t *testing.T) {
	m := tinyModel(t)
	s := m.NewSession("S")
	for i := range 12 {
		if _, err := s.Ask(context.Background(), strings.Repeat("q", 20), Options{Tokens: 5, Greedy: true}); err != nil {
			t.Fatalf("question %d: %v", i, err)
		}
	}
	if n := len(s.Messages); n < 4 || n > 10 || s.Messages[0].Role != "system" || s.Messages[1].Role != "user" {
		t.Errorf("%d messages: %v", n, s.Messages)
	}
	if _, err := s.Ask(context.Background(), strings.Repeat("q", 250), Options{}); !errors.Is(err, ErrTooLong) {
		t.Error(err)
	}
	if _, err := s.Ask(context.Background(), "q", Options{TopK: -1}); err == nil {
		t.Error("TopK: no error")
	}
}

func TestMistakesOfSessions(t *testing.T) {
	ctx, m := context.Background(), tinyModel(t)
	s := m.NewSession()
	if _, err := s.Chat(ctx, nil, Options{}); err == nil {
		t.Error("no messages: no error")
	}
	if _, err := s.Chat(ctx, []Message{{Role: "x", Text: ""}}, Options{}); err == nil {
		t.Error("role: no error")
	}
	if _, err := s.Generate(ctx, "", Options{}); err == nil {
		t.Error("no prompt: no error")
	}
	if _, err := s.read(ctx, make([]int, 201), nil); !errors.Is(err, ErrTooLong) {
		t.Error(err)
	}
	if _, err := s.read(ctx, []int{1, 1 << 20}, nil); err == nil || s.Len() != 0 {
		t.Errorf("no such token: %v, %d", err, s.Len())
	}
	if _, err := s.read(ctx, nil, nil); err != nil {
		t.Error(err)
	}
	s.Messages = []Message{{Role: "x", Text: ""}}
	if _, err := s.Ask(ctx, "a", Options{}); err == nil {
		t.Error("role: no error")
	}
	question := conversation("a")
	for name, options := range map[string][]string{"one": {"a"}, "twice": {"a", "b", "a"}, "long": {"a", strings.Repeat("b", 300)}} {
		if _, err := m.Choose(ctx, question, options); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if _, err := m.Choose(ctx, []Message{{Role: "x", Text: "a"}}, []string{"a", "b"}); err == nil {
		t.Error("role: no error")
	}
	if _, err := m.Choose(ctx, []Message{{Role: "user", Text: strings.Repeat("b", 300)}}, []string{"a", "b"}); !errors.Is(err, ErrTooLong) {
		t.Error(err)
	}
	n := newTiny("llama")
	plain := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{Template: Plain})
	if _, err := plain.Choose(ctx, []Message{{Role: "user", Text: ""}}, []string{"a", "b"}); err == nil {
		t.Error("nothing before the options: no error")
	}
	// A model whose scores are not finite.
	m.norm.Data()[0] = float32(math.NaN())
	if _, err := m.Generate(ctx, "a", Options{}); err == nil {
		t.Error("NaN: no error")
	}
}

// The probabilities must be those of the whole answers, with the end token.
func TestChoose(t *testing.T) {
	n := newTiny("llama")
	m := open(t, n.writeGGUF(t, gguf.Q8_0, n.settings()), Config{})
	question, options := conversation("Which?"), []string{"th", "the", "x y"}
	got, err := m.Choose(context.Background(), question, options)
	if err != nil {
		t.Fatal(err)
	}
	prompt, err := m.Tokens(question, true)
	if err != nil {
		t.Fatal(err)
	}
	want, sum := make([]float64, 3), 0.0
	for i, o := range options {
		all, err := m.Tokens(append(slices.Clone(question), Message{Role: "assistant", Text: o}), false)
		if err != nil {
			t.Fatal(err)
		}
		scores := n.scores(all)
		for k := len(prompt); k < len(all); k++ {
			want[i] += logProbability(scores[k-1], all[k])
		}
		want[i] = math.Exp(want[i])
		sum += want[i]
	}
	for i := range want {
		if math.Abs(got[i]-want[i]/sum) > 0.05 {
			t.Errorf("%v, want %v / %v", got, want, sum)
			break
		}
	}
}

func TestWriter(t *testing.T) {
	for name, c := range map[string]struct {
		w       writer
		pieces  []string
		heard   []string
		stopped bool
	}{
		"characters": {writer{}, []string{"a\xc3", "\xa4", "\xf0\x9f", "\x99\x82", "\xf0"}, []string{"a", "ä", "🙂", "\uFFFD"}, false},
		"stop":       {writer{stop: []string{"END", "ENOUGH"}}, []string{"a E", "N", "Db"}, []string{"a "}, true},
		"no stop":    {writer{stop: []string{"END"}}, []string{"a E", "Nx"}, []string{"a ", "ENx"}, false},
		"first stop": {writer{stop: []string{"c", "b"}}, []string{"abc"}, []string{"a"}, true},
		"trim":       {writer{trim: true}, []string{" ", "\n a", " b"}, []string{"a", " b"}, false},
	} {
		var heard []string
		c.w.on = func(s string) bool { heard = append(heard, s); return true }
		for _, p := range c.pieces {
			if !c.w.add([]byte(p)) {
				break
			}
		}
		c.w.finish()
		if !slices.Equal(heard, c.heard) || c.w.stopped != c.stopped || c.w.text.String() != strings.Join(c.heard, "") {
			t.Errorf("%s: %q, want %q", name, heard, c.heard)
		}
	}
	scores := []float32{2, -2, 1}
	lower(scores, []int{0, 1, 0, 9}, 2)
	if !slices.Equal(scores, []float32{1, -4, 1}) {
		t.Errorf("%v", scores)
	}
}
