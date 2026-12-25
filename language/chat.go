package language

import (
	"encoding/json"
	"fmt"
	"regexp"
	"slices"
	"strings"
	"time"

	"github.com/breskos/gopher-deep/internal/jinja"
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

// defaultSystem finds the instructions that a ChatML template of Qwen 2.5 or SmolLM2 writes if
// a conversation has none.
var defaultSystem = regexp.MustCompile(`'<\|im_start\|>system\\n([^'"<]+)<\|im_end\|>\\n'`)

// chatMLWith is ChatML with instructions for conversations that have none of their own.
func chatMLWith(system string) Template {
	return func(messages []Message, answer bool) []Part {
		if len(messages) == 0 || messages[0].Role != "system" {
			return append([]Part{{"<|im_start|>system\n" + system + "<|im_end|>\n", true}}, ChatML(messages, answer)...)
		}
		return ChatML(messages, answer)
	}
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

// OLMo2 is the template of OLMo 2 and Tülu 3: <|user|> and <|assistant|> on lines of their
// own, and the end token after every answer. The token at the start comes from the model.
func OLMo2(messages []Message, answer bool) []Part {
	var out []Part
	for i, m := range messages {
		switch m.Role {
		case "system", "user":
			out = append(out, Part{"<|" + m.Role + "|>\n", true}, Part{m.Text, false}, Part{"\n", true})
		case "assistant":
			out = append(out, Part{"<|assistant|>\n", true}, Part{m.Text, false}, Part{"<|endoftext|>", true})
			if i < len(messages)-1 {
				out = append(out, Part{"\n", true})
			}
		}
	}
	if answer {
		out = append(out, Part{"<|assistant|>\n", true})
	}
	return out
}

// today returns the date that some templates write into the instructions.
var today = time.Now

// Granite is the template of Granite 3 of IBM. Without instructions of its own, the model
// gets those that IBM wrote, with the date of today.
func Granite(messages []Message, answer bool) []Part {
	system := []Part{{" Knowledge Cutoff Date: April 2024.\n Today's Date: " + today().Format("January 02, 2006") + ". You are Granite, developed by IBM. You are a helpful AI assistant.", true}}
	if len(messages) > 0 && messages[0].Role == "system" {
		system, messages = []Part{{messages[0].Text, false}}, messages[1:]
	}
	out := append(append([]Part{{"<|start_of_role|>system<|end_of_role|>", true}}, system...), Part{"<|end_of_text|>\n", true})
	for _, m := range messages {
		out = append(out, Part{"<|start_of_role|>" + m.Role + "<|end_of_role|>", true}, Part{m.Text, false}, Part{"<|end_of_text|>\n", true})
	}
	if answer && len(messages) > 0 {
		out = append(out, Part{"<|start_of_role|>assistant<|end_of_role|>", true})
	}
	return out
}

// SmolLM3 is the template of SmolLM3: ChatML with a head of instructions that tells the date
// and whether the model thinks before it answers. It does by default; "/no_think" in the
// instructions turns that off, "/system_override" replaces the whole head by them.
func SmolLM3(messages []Message, answer bool) []Part {
	mode, system := "/think", ""
	if len(messages) > 0 && messages[0].Role == "system" {
		system = messages[0].Text
		if strings.Contains(system, "/no_think") {
			mode = "/no_think"
		}
	}
	custom := strings.TrimRight(strings.ReplaceAll(strings.ReplaceAll(system, "/no_think", ""), "/think", ""), " \t\n\r")
	out := []Part{{"<|im_start|>system\n", true}}
	switch {
	case strings.Contains(system, "/system_override"):
		out = append(out, Part{strings.TrimRight(strings.ReplaceAll(custom, "/system_override", ""), " \t\n\r"), false}, Part{"<|im_end|>\n", true})
	default:
		out = append(out, Part{"## Metadata\n\nKnowledge Cutoff Date: June 2025\nToday Date: " + today().Format("02 January 2006") + "\nReasoning Mode: " + mode + "\n\n## Custom Instructions\n\n", true})
		switch {
		case custom != "":
			out = append(out, Part{custom + "\n\n", false})
		case mode == "/think":
			out = append(out, Part{smolThink, true})
		default:
			out = append(out, Part{"You are a helpful AI assistant named SmolLM, trained by Hugging Face.\n\n", true})
		}
	}
	empty := ""
	if mode == "/no_think" {
		empty = "<think>\n\n</think>\n"
	}
	for _, m := range messages {
		switch m.Role {
		case "user", "tool":
			out = append(out, Part{"<|im_start|>user\n", true}, Part{m.Text, false}, Part{"<|im_end|>\n", true})
		case "assistant":
			out = append(out, Part{"<|im_start|>assistant\n" + empty, true}, Part{strings.TrimLeft(m.Text, "\n"), false}, Part{"<|im_end|>\n", true})
		}
	}
	if answer {
		out = append(out, Part{"<|im_start|>assistant\n" + empty, true})
	}
	return out
}

// smolThink are the instructions of SmolLM3 when it thinks and has none of its own.
const smolThink = "You are a helpful AI assistant named SmolLM, trained by Hugging Face. Your role as an assistant involves thoroughly exploring questions through a systematic thinking process before providing the final precise and accurate solutions. This requires engaging in a comprehensive cycle of analysis, summarizing, exploration, reassessment, reflection, backtracking, and iteration to develop well-considered thinking process. Please structure your response into two main sections: Thought and Solution using the specified format: <think> Thought section </think> Solution section. In the Thought section, detail your reasoning process in steps. Each step should include detailed considerations such as analysing questions, summarizing relevant findings, brainstorming new ideas, verifying the accuracy of the current steps, refining any errors, and revisiting previous steps. In the Solution section, based on various attempts, explorations, and reflections from the Thought section, systematically present the final solution that you deem correct. The Solution section should be logical, accurate, and concise and detail necessary steps needed to reach the conclusion.\n\n"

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
	case has("<|im_start|>", "Reasoning Mode", "/no_think"):
		return SmolLM3
	case has("<|start_of_role|>", "<|end_of_role|>"):
		return Granite
	case has("<|user|>", "<|assistant|>", "bos_token") && !has("<|end|>") && !has("[gMASK]"):
		return OLMo2
	case has("<|im_start|>") && !has("<|im_sep|>") && !has("<end_of_utterance>"):
		if m := defaultSystem.FindStringSubmatch(jinja); m != nil {
			return chatMLWith(strings.ReplaceAll(m[1], `\n`, "\n"))
		}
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
var endNames = []string{"<|im_end|>", "<|eot_id|>", "<|eom_id|>", "<|end_of_text|>", "<|endoftext|>", "<|end|>", "</s>",
	"<end_of_turn>", "<｜end▁of▁sentence｜>"}

func (m *Model) prepareTexts(jinja string, ends, bos []int, bosName string) {
	m.special = m.words.Special()
	m.texts = &tokenTexts{}
	m.bos = m.words.EncodeSpecial("")
	if id, ok := m.words.Token(bosName); ok && bos == nil {
		bos = []int{id}
	}
	if len(m.bos) == 0 && m.cfg.Template == nil && startsWithBos(jinja) {
		m.bos = bos // the tokenizer does not add it, but the conversations begin with it
	}
	if m.template = m.cfg.Template; m.template == nil {
		m.template = recognize(jinja)
	}
	if m.template == nil {
		m.render = m.runner(jinja, bos, ends)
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
	if !m.chats() {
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
	parts, err := m.parts(messages, answer)
	if err != nil {
		return nil, err
	}
	for _, p := range parts {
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

// chats reports whether the model knows how to write conversations.
func (m *Model) chats() bool { return m.template != nil || m.render != nil }

// parts writes a conversation with the template of the model.
func (m *Model) parts(messages []Message, answer bool) ([]Part, error) {
	if m.template != nil {
		return m.template(messages, answer), nil
	}
	return m.render(messages, answer)
}

// runner returns a function that runs the template of the model file, written in Jinja, as
// transformers and llama.cpp do, or nil if there is none or it cannot be read. What the
// template writes itself may contain special tokens; the texts of the messages never do.
func (m *Model) runner(src string, bos, ends []int) func([]Message, bool) ([]Part, error) {
	src = jinjaSource(src)
	if strings.TrimSpace(src) == "" {
		return nil
	}
	t, err := jinja.Parse(src)
	if err != nil {
		return nil
	}
	name := func(ids []int) jinja.Trusted {
		if len(ids) == 0 {
			return ""
		}
		for n, id := range m.special {
			if id == ids[0] && n != "" {
				return jinja.Trusted(n)
			}
		}
		return jinja.Trusted(m.words.Bytes(ids[0]))
	}
	start, end := name(bos), name(ends)
	return func(messages []Message, answer bool) ([]Part, error) {
		list := make([]any, len(messages))
		for i, msg := range messages {
			list[i] = jinja.Object{{Key: "role", Value: msg.Role}, {Key: "content", Value: msg.Text}}
		}
		pieces, err := t.Render(map[string]any{"messages": list, "add_generation_prompt": answer,
			"bos_token": start, "eos_token": end}, jinja.Options{})
		if err != nil {
			return nil, fmt.Errorf("%w: %w", ErrTemplate, err)
		}
		parts := make([]Part, 0, len(pieces))
		for _, p := range pieces {
			parts = append(parts, Part{p.Text, p.Template})
		}
		// The tokenizer adds the token at the start itself; it must not come twice.
		if len(m.bos) > 0 && start != "" && len(parts) > 0 && parts[0].Control && strings.HasPrefix(parts[0].Text, string(start)) {
			parts[0].Text = parts[0].Text[len(start):]
		}
		return parts, nil
	}
}

// jinjaSource returns the template as Jinja: tokenizer_config.json writes it as a JSON
// string, or as a list of named templates of which "default" is the one for conversations.
func jinjaSource(src string) string {
	var text string
	if json.Unmarshal([]byte(src), &text) == nil {
		return text
	}
	var named []struct{ Name, Template string }
	if json.Unmarshal([]byte(src), &named) == nil {
		for _, n := range named {
			if n.Name == "default" {
				return n.Template
			}
		}
		return ""
	}
	return src
}

// startsWithBos reports whether a template in Jinja writes the token bos_token first. It may
// be written as JSON, as in tokenizer_config.json.
func startsWithBos(jinja string) bool {
	var text string
	if json.Unmarshal([]byte(jinja), &text) == nil {
		jinja = text
	}
	for {
		jinja = strings.TrimSpace(jinja)
		if !strings.HasPrefix(jinja, "{#") {
			break
		}
		end := strings.Index(jinja, "#}")
		if end < 0 {
			return false
		}
		jinja = jinja[end+2:]
	}
	return startBos.MatchString(jinja)
}

var startBos = regexp.MustCompile(`^\{\{-?\s*bos_token\s*-?\}\}`)
