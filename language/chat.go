package language

import (
	"fmt"
	"slices"
	"strings"
)

// Message is a part of a conversation.
type Message struct {
	// Role is "system" for instructions, "user", "assistant", or "tool" for the result of a
	// call.
	Role string `json:"role"`
	Text string `json:"content"`
	// Calls are the calls of tools in a message of the assistant.
	Calls []Call `json:"tool_calls,omitempty"`
	// CallID tells to which call the result in a message of a tool belongs.
	CallID string `json:"tool_call_id,omitempty"`
}

// Part is a piece of a conversation as a model reads it. In parts with Control, names such as
// <|im_start|> become the special tokens that structure a conversation. The texts of people
// belong in parts without: there, the same characters are ordinary text, so nobody can
// pretend to be the system or the assistant.
type Part struct {
	Text    string
	Control bool
}

// Template writes a conversation in the way a model has learned. With answer, the text ends
// where the assistant starts to speak.
type Template func(messages []Message, answer bool) []Part

// ChatML is the template of Qwen, SmolLM and many others: <|im_start|>user … <|im_end|>.
func ChatML(messages []Message, answer bool) []Part {
	return simple(messages, answer, "<|im_start|>%s\n", "<|im_end|>\n", false)
}

// Llama3 is the template of Llama 3 and its successors.
func Llama3(messages []Message, answer bool) []Part {
	return simple(messages, answer, "<|start_header_id|>%s<|end_header_id|>\n\n", "<|eot_id|>", true)
}

// Zephyr is the template of Zephyr and TinyLlama.
func Zephyr(messages []Message, answer bool) []Part {
	return simple(messages, answer, "<|%s|>\n", "</s>\n", false)
}

// simple has the same start and end for every message.
func simple(messages []Message, answer bool, start, end string, trim bool) []Part {
	var out []Part
	for _, m := range messages {
		if trim {
			m.Text = strings.TrimSpace(m.Text)
		}
		out = append(out, Part{fmt.Sprintf(start, m.Role), true}, Part{m.Text, false}, Part{end, true})
	}
	if answer {
		out = append(out, Part{fmt.Sprintf(start, "assistant"), true})
	}
	return out
}

// Mistral is the template of the first Mistral models and of Llama 2, without its marks for
// the instructions of the system: they stand before the first question.
func Mistral(messages []Message, answer bool) []Part {
	var out []Part
	system := ""
	for _, m := range messages {
		switch m.Role {
		case "system":
			system += m.Text + "\n\n"
		case "assistant":
			out = append(out, Part{" " + strings.TrimSpace(m.Text), false}, Part{"</s>", true})
		default:
			out = append(out, Part{"[INST] ", true}, Part{system + m.Text, false}, Part{" [/INST]", true})
			system = ""
		}
	}
	return out
}

// Plain writes only the texts, one after the other. It suits models that have not learned to
// have conversations.
func Plain(messages []Message, answer bool) []Part {
	var out []Part
	for _, m := range messages {
		out = append(out, Part{m.Text, false})
	}
	return out
}

// recognize finds the template that belongs to one in the language Jinja, or nil.
func recognize(jinja string) Template {
	has := func(all ...string) bool {
		return !slices.ContainsFunc(all, func(s string) bool { return !strings.Contains(jinja, s) })
	}
	switch {
	case has("<|im_start|>") && !has("<|im_sep|>") && !has("<end_of_utterance>"):
		return ChatML
	case has("<|start_header_id|>", "<|end_header_id|>"):
		return Llama3
	case has("[INST]") && !has("[SYSTEM_PROMPT]"):
		return Mistral
	case has("<|user|>") && (has("</s>") || has("eos_token")) && !has("<|end|>") && !has("[gMASK]"):
		return Zephyr
	}
	return nil
}

// endNames are tokens that end an answer.
var endNames = []string{"<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|endoftext|>", "<|end|>", "</s>"}

func (m *Model) prepareTexts(jinja string, ends []int) {
	m.special = m.words.Special()
	m.texts = &tokenTexts{}
	m.bos = m.words.EncodeSpecial("")
	if m.template = m.cfg.Template; m.template == nil {
		m.template = recognize(jinja)
	}
	m.ends = slices.Clone(ends)
	for _, name := range endNames {
		if id, ok := m.words.Token(name); ok {
			m.ends = append(m.ends, id)
		}
	}
}

// Tokens returns the numbers of the tokens with which the model reads a conversation. With
// answer, they end where the assistant starts to speak.
func (m *Model) Tokens(messages []Message, answer bool) ([]int, error) {
	return m.tokens(messages, nil, answer)
}

// tokens is Tokens with tools that the model may call.
func (m *Model) tokens(messages []Message, tools []Tool, answer bool) ([]int, error) {
	if m.template == nil {
		return nil, ErrTemplate
	}
	for i, msg := range messages {
		if !slices.Contains([]string{"system", "user", "assistant", "tool"}, msg.Role) {
			return nil, fmt.Errorf("language: message %d has the role %q; it must be system, user, assistant or tool", i, msg.Role)
		}
	}
	messages, err := m.withTools(messages, tools)
	if err != nil {
		return nil, err
	}
	out := slices.Clone(m.bos)
	var text strings.Builder // up to the next special token
	flush := func() {
		if text.Len() > 0 {
			out = append(out, m.words.EncodeText(text.String())...)
			text.Reset()
		}
	}
	for _, p := range m.template(messages, answer) {
		for s := p.Text; s != ""; {
			at, name := len(s), ""
			if p.Control {
				at, name = m.nextSpecial(s)
			}
			text.WriteString(s[:at])
			if name != "" {
				flush()
				out = append(out, m.special[name])
			}
			s = s[at+len(name):]
		}
	}
	flush()
	return out, nil
}

// nextSpecial finds the first special token in s, the longest if there are several.
func (m *Model) nextSpecial(s string) (at int, name string) {
	at = len(s)
	for n := range m.special {
		if n == "" {
			continue
		}
		if i := strings.Index(s, n); i >= 0 && (i < at || i == at && len(n) > len(name)) {
			at, name = i, n
		}
	}
	return at, name
}
