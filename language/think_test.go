package language

import (
	"context"
	"encoding/json"
	"io"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
	"time"
)

func TestThinking(t *testing.T) {
	for _, c := range []struct {
		pieces        []string
		open          bool
		thought, text string
	}{
		{[]string{"Just an answer."}, false, "", "Just an answer."},
		{[]string{"  <thi", "nk>Let me ", "see.</th", "ink>\n\n  The ", "answer."}, false, "Let me see.", "The answer."},
		{[]string{"<think>\n\n</think>\n", "Red."}, false, "\n\n", "Red."},
		{[]string{"I think so.", "</think>Yes."}, true, "I think so.", "Yes."},
		{[]string{"<thinking is good"}, false, "", "<thinking is good"},
		{[]string{"<thi"}, false, "", "<thi"},
		{[]string{"<think>cut off by a lim", "it </thi"}, false, "cut off by a limit </thi", ""},
		{[]string{"<think>a</think>", "  ", ""}, false, "a", ""},
		{[]string{"<think>a</think>", " ", " b"}, false, "a", "b"},
	} {
		th := newThinking(c.open)
		var thought, text string
		for _, p := range c.pieces {
			a, b := th.add(p)
			thought, text = thought+a, text+b
		}
		a, b := th.finish()
		thought, text = thought+a, text+b
		if thought != c.thought || text != c.text {
			t.Errorf("%q: %q and %q, want %q and %q", c.pieces, thought, text, c.thought, c.text)
		}
		if a, b := divideThought(strings.Join(c.pieces, ""), c.open); a != c.thought || b != c.text {
			t.Errorf("%q whole: %q and %q", c.pieces, a, b)
		}
	}
}

// thinker is a tiny model whose template opens the thoughts, so that it only thinks.
func thinker(t *testing.T) *Model {
	t.Helper()
	opened := func(messages []Message, answer bool) []Part {
		return append(ChatML(messages, answer), Part{"<think>\n", true})
	}
	return longModel(t, Config{Template: opened}, func(v map[string]any) {
		tokens := v["tokenizer.ggml.tokens"].([]string)
		kinds := v["tokenizer.ggml.token_type"].([]int64)
		i := len(tokens) - 4 // Ġth
		tokens[i], kinds[i] = thinkOpen, controlToken
		v["tokenizer.ggml.merges"] = tinyMerges[:3]
	})
}

func TestThoughtOfAnswer(t *testing.T) {
	m := thinker(t)
	var streamed, shown string
	a, err := m.Chat(context.Background(), []Message{{Role: "user", Text: "the"}}, Options{Tokens: 20,
		OnThought: func(s string) bool { streamed += s; return true },
		OnText:    func(s string) bool { shown += s; return true }})
	if err != nil {
		t.Fatal(err)
	}
	if a.Thought == "" || a.Text != "" || shown != "" || streamed != a.Thought {
		t.Errorf("thought %q, text %q, streamed %q, shown %q", a.Thought, a.Text, streamed, shown)
	}
	// Without the mark in the prompt, everything is the answer.
	plain := longModel(t, Config{}, nil)
	if a, err := plain.Chat(context.Background(), []Message{{Role: "user", Text: "the"}}, Options{Tokens: 10}); err != nil || a.Thought != "" || a.Text == "" {
		t.Errorf("%+v %v", a, err)
	}
	if plain.opensThought([]int{1, 2}) {
		t.Error("a model without the mark opens thoughts")
	}
	id, _ := m.words.Token(thinkOpen)
	space := m.words.EncodeText(" ")
	for tokens, want := range map[*[]int]bool{{1, id}: true, {id, space[0]}: true, {id, 70}: false, {space[0], space[0]}: false} {
		if got := m.opensThought(*tokens); got != want {
			t.Errorf("%v: %v", *tokens, got)
		}
	}
	// Stopping in the thoughts.
	if _, err := m.Chat(context.Background(), []Message{{Role: "user", Text: "the"}}, Options{Tokens: 20, OnThought: func(string) bool { return false }}); err != nil {
		t.Error(err)
	}
}

func TestThoughtOfServer(t *testing.T) {
	h, err := NewHandler(thinker(t), ServerConfig{})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(h)
	defer server.Close()
	body := `{"messages": [{"role": "user", "content": "the"}], "max_tokens": 12`
	status, out := post(t, server.URL, body+"}")
	message := out["choices"].([]any)[0].(map[string]any)["message"].(map[string]any)
	if status != 200 || message["reasoning_content"] == "" || message["content"] != "" {
		t.Errorf("%d %v", status, out)
	}
	r, err := http.Post(server.URL+"/v1/chat/completions", "", strings.NewReader(body+`, "stream": true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = r.Body.Close() }()
	b, _ := io.ReadAll(r.Body)
	if !strings.Contains(string(b), `"reasoning_content":`) || strings.Contains(string(b), `"content":`) {
		t.Errorf("%s", b)
	}
}

func TestNewTemplates(t *testing.T) {
	today = func() time.Time { return time.Date(2026, 12, 4, 0, 0, 0, 0, time.UTC) }
	defer func() { today = time.Now }()
	text := func(parts []Part) (all string) {
		for _, p := range parts {
			all += p.Text
		}
		return all
	}
	user := []Message{{Role: "user", Text: "Hi"}}
	for name, c := range map[string]struct {
		got, want string
	}{
		"granite default": {text(Granite(user, true)), "<|start_of_role|>system<|end_of_role|> Knowledge Cutoff Date: April 2024.\n Today's Date: December 04, 2026. You are Granite, developed by IBM. You are a helpful AI assistant.<|end_of_text|>\n<|start_of_role|>user<|end_of_role|>Hi<|end_of_text|>\n<|start_of_role|>assistant<|end_of_role|>"},
		"granite empty":   {text(Granite(nil, true)), "<|start_of_role|>system<|end_of_role|> Knowledge Cutoff Date: April 2024.\n Today's Date: December 04, 2026. You are Granite, developed by IBM. You are a helpful AI assistant.<|end_of_text|>\n"},
		"smollm3 think":   {text(SmolLM3(user, true)), "<|im_start|>system\n## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: 04 December 2026\nReasoning Mode: /think\n\n## Custom Instructions\n\n" + smolThink + "<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"},
		"smollm3 no think": {text(SmolLM3([]Message{{Role: "system", Text: "/no_think"}, {Role: "user", Text: "Hi"}, {Role: "assistant", Text: "\nHello"}, {Role: "tool", Text: "42"}}, true)),
			"<|im_start|>system\n## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: 04 December 2026\nReasoning Mode: /no_think\n\n## Custom Instructions\n\nYou are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\nHello<|im_end|>\n<|im_start|>user\n42<|im_end|>\n<|im_start|>assistant\n<think>\n\n</think>\n"},
		"smollm3 override": {text(SmolLM3([]Message{{Role: "system", Text: "Only this. /system_override /think"}, {Role: "user", Text: "Hi"}}, false)), "<|im_start|>system\nOnly this.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n"},
	} {
		if c.got != c.want {
			t.Errorf("%s:\n%q, want\n%q", name, c.got, c.want)
		}
	}
	for jinja, want := range map[string]bool{"{{ bos_token }}{% for %}": true, "{#- note -#}\n {{- bos_token -}}x": true, `"{{bos_token}}<|user|>"`: true,
		"{# open": false, "x{{ bos_token }}": false, "": false} {
		if startsWithBos(jinja) != want {
			t.Errorf("startsWithBos(%q) is not %v", jinja, want)
		}
	}
	for raw, want := range map[string]string{`"<s>"`: "<s>", `{"content": "<|begin_of_text|>"}`: "<|begin_of_text|>", `null`: "", ``: ""} {
		if got := tokenName(json.RawMessage(raw)); got != want {
			t.Errorf("tokenName(%s) = %q", raw, got)
		}
	}
}

func TestStartToken(t *testing.T) {
	for _, c := range []struct {
		pre, template string
		add           any
		start         bool
	}{
		{"dbrx", "{{ bos_token }}{% for message in messages %}'<|user|>\n' '<|assistant|>\n'{% endfor %}", nil, true},
		{"smaug-bpe", "{{'<|im_start|>' + message['role']}}", nil, false},
		{"refact", "{{ bos_token }}{{'<|im_start|>' + message['role']}}", true, true},
		{"llama-bpe", "{{'<|im_start|>' + message['role']}}", nil, true},
	} {
		m := longModel(t, Config{}, func(v map[string]any) {
			v["tokenizer.ggml.pre"], v["tokenizer.chat_template"] = c.pre, c.template
			v["tokenizer.ggml.bos_token_id"] = int64(3)
			if c.add != nil {
				v["tokenizer.ggml.add_bos_token"] = c.add
			}
		})
		tokens, err := m.Tokens([]Message{{Role: "user", Text: "the"}}, true)
		if err != nil {
			t.Fatal(err)
		}
		if got := tokens[0] == 3; got != c.start {
			t.Errorf("%s: %v begins with the start token: %v", c.pre, tokens, got)
		}
	}
}

func TestDefaultSystem(t *testing.T) {
	jinja := `{%- else %}{{- '<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n' }}{%- endif %}`
	template := recognize(jinja)
	text := func(parts []Part) (all string) {
		for _, p := range parts {
			all += p.Text
		}
		return all
	}
	got := text(template([]Message{{Role: "user", Text: "Hi"}}, true))
	if want := "<|im_start|>system\nYou are Qwen, created by Alibaba Cloud. You are a helpful assistant.<|im_end|>\n<|im_start|>user\nHi<|im_end|>\n<|im_start|>assistant\n"; got != want {
		t.Errorf("%q", got)
	}
	if got := text(template([]Message{{Role: "system", Text: "Be brief."}}, false)); got != "<|im_start|>system\nBe brief.<|im_end|>\n" {
		t.Errorf("%q", got)
	}
}
