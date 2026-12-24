package language

import (
	"bytes"
	"encoding/json"
	"fmt"
	"math/rand/v2"
	"reflect"
	"slices"
	"strings"
)

// Tool is a function that a model may call: it answers with a Call instead of a text, the
// program runs the function and gives the result back in a message with the role "tool".
type Tool struct {
	Name        string `json:"name"`
	Description string `json:"description,omitempty"`
	// Parameters describe the arguments as a JSON Schema of an object; nil allows any
	// object.
	Parameters json.RawMessage `json:"parameters,omitempty"`
}

// Call is the call of a tool that a model has written.
type Call struct {
	ID   string `json:"id"`
	Name string `json:"name"`
	// Arguments is a JSON object that fits the parameters of the tool.
	Arguments json.RawMessage `json:"arguments"`
}

// The values of Options.ToolChoice.
const (
	ToolsAuto     = "auto"     // the model chooses between a text and calls, the default
	ToolsNone     = "none"     // the model answers with a text
	ToolsRequired = "required" // the model calls a tool
)

// toolStyle is the way in which a family of models has learned to call tools.
type toolStyle int

const (
	// hermes describes the tools in the instructions and writes calls between <tool_call> and
	// </tool_call>: Qwen, Hermes and most others.
	hermes toolStyle = iota
	// llamaStyle describes them in the first question and writes a call as a JSON object:
	// Llama 3.1 and later.
	llamaStyle
)

func (m *Model) toolStyle() toolStyle {
	if m.template != nil && reflect.ValueOf(m.template).Pointer() == reflect.ValueOf(Template(Llama3)).Pointer() {
		return llamaStyle
	}
	return hermes
}

// checkTools checks the tools and the choice among them and returns the schema of a call.
func checkTools(tools []Tool, choice string, style toolStyle) (*Schema, error) {
	if len(tools) == 0 {
		if choice != "" && choice != ToolsAuto && choice != ToolsNone {
			return nil, fmt.Errorf("language: ToolChoice %q needs tools", choice)
		}
		return nil, nil
	}
	arguments := "arguments"
	if style == llamaStyle {
		arguments = "parameters"
	}
	var alts []any
	for i, t := range tools {
		if t.Name == "" || slices.ContainsFunc(tools[:i], func(o Tool) bool { return o.Name == t.Name }) {
			return nil, fmt.Errorf("language: tool %d needs a name of its own", i)
		}
		params := json.RawMessage(`{"type":"object"}`)
		if len(t.Parameters) > 0 && string(t.Parameters) != "null" {
			params = t.Parameters
		}
		if _, err := NewSchema(params); err != nil {
			return nil, fmt.Errorf("language: the parameters of tool %q: %w", t.Name, err)
		}
		if choice != "" && choice != ToolsAuto && choice != ToolsNone && choice != ToolsRequired && choice != t.Name {
			continue
		}
		alts = append(alts, map[string]any{
			"type": "object", "required": []string{"name", arguments},
			"properties": map[string]any{"name": map[string]any{"const": t.Name}, arguments: params},
		})
	}
	if len(alts) == 0 {
		return nil, fmt.Errorf("language: ToolChoice %q is no tool", choice)
	}
	return mustSchema(map[string]any{"anyOf": alts}), nil
}

// The texts with which models of the style hermes call tools.
const (
	callStart = "<tool_call>"
	callEnd   = "</tool_call>"
)

// toolGuide returns the guide that lets a model call the tools as the choice says, or nil.
func (m *Model) toolGuide(call *Schema, choice string) *guide {
	if call == nil || choice == ToolsNone {
		return nil
	}
	required := choice != "" && choice != ToolsAuto
	switch {
	case m.toolStyle() == llamaStyle && required:
		return newGuide(m, call, "", "")
	case m.toolStyle() == llamaStyle:
		return lazyGuide(m, call, "{", true, true)
	case required:
		return newGuide(m, call, callStart+"\n", "\n"+callEnd)
	}
	return lazyGuide(m, call, callStart, false, false)
}

// withTools writes the tools, the calls and their results into a conversation in the way the
// model has learned.
func (m *Model) withTools(messages []Message, tools []Tool) ([]Message, error) {
	if len(tools) == 0 && !slices.ContainsFunc(messages, func(msg Message) bool { return msg.Role == "tool" || len(msg.Calls) > 0 }) {
		return messages, nil
	}
	style := m.toolStyle()
	var out []Message
	for _, msg := range messages {
		switch {
		case msg.Role == "tool" && style == llamaStyle:
			out = append(out, Message{Role: "ipython", Text: msg.Text})
		case msg.Role == "tool":
			text := "<tool_response>\n" + msg.Text + "\n</tool_response>"
			if n := len(out); n > 0 && out[n-1].Role == "user" && strings.HasSuffix(out[n-1].Text, "</tool_response>") {
				out[n-1].Text += "\n" + text
			} else {
				out = append(out, Message{Role: "user", Text: text})
			}
		case len(msg.Calls) > 0:
			text := msg.Text
			for _, c := range msg.Calls {
				args := c.Arguments
				if len(args) == 0 {
					args = json.RawMessage("{}")
				}
				var call []byte
				if style == llamaStyle {
					call, _ = json.Marshal(struct {
						Name string          `json:"name"`
						Args json.RawMessage `json:"parameters"`
					}{c.Name, args})
				} else {
					b, _ := json.Marshal(struct {
						Name string          `json:"name"`
						Args json.RawMessage `json:"arguments"`
					}{c.Name, args})
					call = []byte(callStart + "\n" + string(b) + "\n" + callEnd)
				}
				if text != "" {
					text += "\n"
				}
				text += string(call)
			}
			out = append(out, Message{Role: msg.Role, Text: text})
		default:
			out = append(out, Message{Role: msg.Role, Text: msg.Text})
		}
	}
	if len(tools) == 0 {
		return out, nil
	}
	var list strings.Builder
	for _, t := range tools {
		params := t.Parameters
		if len(params) == 0 {
			params = json.RawMessage(`{"type":"object"}`)
		}
		var b []byte
		var err error
		if style == llamaStyle {
			b, err = json.Marshal(struct {
				Type string `json:"type"`
				Tool
			}{"function", Tool{t.Name, t.Description, params}})
		} else {
			b, err = json.Marshal(map[string]any{"type": "function", "function": Tool{t.Name, t.Description, params}})
		}
		if err != nil {
			return nil, fmt.Errorf("language: tool %q: %w", t.Name, err)
		}
		list.WriteString(string(b) + "\n")
	}
	if style == llamaStyle {
		first := slices.IndexFunc(out, func(msg Message) bool { return msg.Role == "user" })
		if first < 0 {
			return nil, fmt.Errorf("language: tools need a question")
		}
		out[first].Text = "Given the following functions, please respond with a JSON for a function call with its proper arguments that best answers the given prompt.\n\n" +
			`Respond in the format {"name": function name, "parameters": dictionary of argument name and its value}. Do not use variables.` + "\n\n" + list.String() + "\n" + out[first].Text
		return out, nil
	}
	prompt := "# Tools\n\nYou may call one or more functions to assist with the user query.\n\n" +
		"You are provided with function signatures within <tools></tools> XML tags:\n<tools>\n" + list.String() + "</tools>\n\n" +
		"For each function call, return a json object with function name and arguments within " + callStart + callEnd + " XML tags:\n" +
		callStart + "\n" + `{"name": <function-name>, "arguments": <args-json-object>}` + "\n" + callEnd
	if len(out) > 0 && out[0].Role == "system" {
		out[0].Text += "\n\n" + prompt
	} else {
		out = append([]Message{{Role: "system", Text: prompt}}, out...)
	}
	return out, nil
}

// calls finds the calls of tools in an answer and returns the text without them.
func (m *Model) calls(text string, rng *rand.Rand) (string, []Call) {
	var calls []Call
	add := func(raw []byte) bool {
		var c struct {
			Name   string          `json:"name"`
			Args   json.RawMessage `json:"arguments"`
			Params json.RawMessage `json:"parameters"`
		}
		if json.Unmarshal(raw, &c) != nil || c.Name == "" {
			return false
		}
		args := c.Args
		if len(args) == 0 {
			args = c.Params
		}
		// Some models write the arguments as a text that holds JSON.
		var inner string
		if json.Unmarshal(args, &inner) == nil && json.Valid([]byte(inner)) {
			args = json.RawMessage(inner)
		}
		if len(args) == 0 || string(args) == "null" {
			args = json.RawMessage("{}")
		}
		var compact bytes.Buffer
		if json.Compact(&compact, args) == nil {
			args = compact.Bytes()
		}
		calls = append(calls, Call{ID: callID(rng), Name: c.Name, Arguments: args})
		return true
	}
	if m.toolStyle() == llamaStyle {
		rest := strings.TrimSpace(text)
		if !strings.HasPrefix(rest, "{") {
			return text, nil
		}
		d := json.NewDecoder(strings.NewReader(rest))
		for {
			var raw json.RawMessage
			if d.Decode(&raw) != nil || !add(raw) {
				break
			}
		}
		if len(calls) == 0 {
			return text, nil
		}
		return "", calls
	}
	var plain strings.Builder
	for {
		i := strings.Index(text, callStart)
		if i < 0 {
			plain.WriteString(text)
			break
		}
		plain.WriteString(text[:i])
		body := text[i+len(callStart):]
		end := strings.Index(body, callEnd)
		next := len(body)
		if end >= 0 {
			next = end + len(callEnd)
		} else {
			end = len(body)
		}
		if !add([]byte(strings.TrimSpace(body[:end]))) {
			plain.WriteString(text[i : i+len(callStart)+next])
		}
		text = body[next:]
	}
	return strings.TrimSpace(plain.String()), calls
}

// callID returns a name for a call, by which its result refers to it.
func callID(rng *rand.Rand) string {
	const letters = "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789"
	b := []byte("call_")
	for range 24 {
		b = append(b, letters[rng.IntN(len(letters))])
	}
	return string(b)
}
