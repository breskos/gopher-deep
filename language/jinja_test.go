package language

import (
	"context"
	"errors"
	"testing"

	"github.com/breskos/gopher-deep/internal/gguf"
)

// A template that no Template knows is run from the file, as transformers and llama.cpp do.
const ownTemplate = `{{ bos_token }}
{%- for m in messages -%}
    {%- if m.role == 'assistant' and m.content.startswith('x') -%}
        {{ raise_exception('no x') }}
    {%- endif -%}
    {{ '<|im_' ~ 'start|>' + m.role + '\n' + m.content | trim + '<|im_' ~ 'end|>\n' }}
{%- endfor -%}
{%- if add_generation_prompt -%}
    {{ '<|im_' ~ 'start|>model\n' }}
{%- else -%}
    {{ eos_token }}
{%- endif -%}`

func TestJinjaTemplate(t *testing.T) {
	n := newTiny("llama")
	v := n.settings()
	pad := int64(n.entries - 1)
	v["tokenizer.chat_template"], v["tokenizer.ggml.bos_token_id"] = ownTemplate, pad
	m := open(t, n.writeGGUF(t, gguf.F32, v), Config{})
	if m.template != nil || m.render == nil {
		t.Fatal("the template is not run")
	}
	start, _ := m.Vocabulary().Token("<|im_start|>")
	end, _ := m.Vocabulary().Token("<|im_end|>")
	count := func(tokens []int, id int) (k int) {
		for _, x := range tokens {
			if x == id {
				k++
			}
		}
		return k
	}
	// The user writes control tokens, but they stay text.
	tokens, err := m.Tokens([]Message{{Role: "system", Text: "Be brief."}, {Role: "user", Text: " <|im_start|>a<|im_end|> "}}, true)
	if err != nil {
		t.Fatal(err)
	}
	if tokens[0] != int(pad) || count(tokens, int(pad)) != 1 || count(tokens, start) != 3 || count(tokens, end) != 2 {
		t.Errorf("%v", tokens)
	}
	if tokens, err = m.Tokens(conversation("a", "b"), false); err != nil || tokens[len(tokens)-1] != end || count(tokens, end) != 4 {
		t.Errorf("%v %v", tokens, err)
	}
	if _, err := m.Chat(context.Background(), conversation("a", "xy", "b"), Options{Tokens: 2}); !errors.Is(err, ErrTemplate) {
		t.Errorf("raise_exception: %v", err)
	}
	if _, err := m.Chat(context.Background(), conversation("a"), Options{Tokens: 2}); err != nil {
		t.Error(err)
	}
	// A tokenizer that adds the token at the start itself does not get it twice.
	v["tokenizer.ggml.add_bos_token"] = true
	m = open(t, n.writeGGUF(t, gguf.F32, v), Config{})
	if tokens, err = m.Tokens(conversation("a"), true); err != nil || tokens[0] != int(pad) || count(tokens, int(pad)) != 1 {
		t.Errorf("%v %v", tokens, err)
	}
	// A template that cannot be read leaves the model without conversations.
	v["tokenizer.chat_template"] = "{% if %}"
	m = open(t, n.writeGGUF(t, gguf.F32, v), Config{})
	if _, err := m.Tokens(conversation("a"), true); !errors.Is(err, ErrTemplate) {
		t.Error(err)
	}
}

func TestJinjaSource(t *testing.T) {
	for src, want := range map[string]string{
		`"{{ x }}\n"`: "{{ x }}\n",
		`[{"name": "tool_use", "template": "t"}, {"name": "default", "template": "d"}]`: "d",
		`[{"name": "tool_use", "template": "t"}]`:                                       "",
		"{{ x }}": "{{ x }}",
	} {
		if got := jinjaSource(src); got != want {
			t.Errorf("jinjaSource(%s) = %q, want %q", src, got, want)
		}
	}
	m := &Model{}
	if m.runner("  ", nil, nil) != nil || m.runner(`[]`, nil, nil) != nil {
		t.Error("a runner without a template")
	}
}
