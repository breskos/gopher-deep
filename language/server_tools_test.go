package language

import (
	"bufio"
	"context"
	"encoding/base64"
	"encoding/json"
	"errors"
	"net/http"
	"net/http/httptest"
	"strings"
	"testing"
)

func postTo(t *testing.T, url, path, body string) (int, map[string]any) {
	t.Helper()
	r, err := http.Post(url+path, "application/json", strings.NewReader(body))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = r.Body.Close() }()
	var out map[string]any
	if err := json.NewDecoder(r.Body).Decode(&out); err != nil {
		t.Fatal(err)
	}
	return r.StatusCode, out
}

func TestHandlerTools(t *testing.T) {
	m := longModel(t, Config{}, nil)
	h, err := NewHandler(m, ServerConfig{Tokens: 1000})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(h)
	defer server.Close()
	tools := `"tools": [{"type": "function", "function": {"name": "weather", "parameters": ` + weather + `}}]`
	body := `{"seed": 3, ` + tools + `, "tool_choice": {"type": "function", "function": {"name": "weather"}}, "messages": [
		{"role": "user", "content": "Weather?"},
		{"role": "assistant", "content": null, "tool_calls": [{"id": "call_1", "type": "function", "function": {"name": "weather", "arguments": "{\"city\":\"Rome\"}"}}]},
		{"role": "tool", "tool_call_id": "call_1", "content": "sunny"},
		{"role": "user", "content": "And in Bonn?"}]`
	status, out := post(t, server.URL, body+"}")
	choice := out["choices"].([]any)[0].(map[string]any)
	message := choice["message"].(map[string]any)
	calls, _ := message["tool_calls"].([]any)
	if status != 200 || choice["finish_reason"] != "tool_calls" || message["content"] != nil || len(calls) != 1 {
		t.Fatalf("%d: %v", status, out)
	}
	function := calls[0].(map[string]any)["function"].(map[string]any)
	s, _ := NewSchema([]byte(weather))
	if function["name"] != "weather" || !s.valid([]byte(function["arguments"].(string))) {
		t.Errorf("%v", function)
	}

	// As a stream, the call comes as a whole at the end.
	r, err := http.Post(server.URL+"/v1/chat/completions", "", strings.NewReader(body+`, "stream": true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = r.Body.Close() }()
	var streamed []toolCall
	var text, end string
	for lines := bufio.NewScanner(r.Body); lines.Scan(); {
		line, ok := strings.CutPrefix(lines.Text(), "data: ")
		if !ok || line == "[DONE]" {
			continue
		}
		var piece reply
		if err := json.Unmarshal([]byte(line), &piece); err != nil {
			t.Fatal(err)
		}
		streamed = append(streamed, piece.Choices[0].Delta.Calls...)
		text += piece.Choices[0].Delta.Text
		if piece.Choices[0].Reason != nil {
			end = *piece.Choices[0].Reason
		}
	}
	if len(streamed) != 1 || *streamed[0].Index != 0 || streamed[0].Function.Name != "weather" || text != "" || end != "tool_calls" {
		t.Errorf("%+v %q %q", streamed, text, end)
	}

	// Answers in JSON.
	schema := `{"type":"object","properties":{"ok":{"type":"boolean"}},"required":["ok"]}`
	for format, want := range map[string]string{
		`{"type": "json_schema", "json_schema": {"name": "x", "strict": true, "schema": ` + schema + `}}`: schema,
		`{"type": "json_object"}`: `{"type":"object"}`,
	} {
		done := false
		for seed := range 5 {
			_, out := post(t, server.URL, `{"seed": `+string(rune('0'+seed))+`, "response_format": `+format+`, "messages": [{"role": "user", "content": "x"}]}`)
			choice := out["choices"].([]any)[0].(map[string]any)
			if choice["finish_reason"] != "stop" {
				continue
			}
			done = true
			s, _ := NewSchema([]byte(want))
			if text := choice["message"].(map[string]any)["content"].(string); !s.valid([]byte(text)) {
				t.Errorf("%s: %q", format, text)
			}
			break
		}
		if !done {
			t.Errorf("%s: no answer is complete", format)
		}
	}
	if _, out := post(t, server.URL, `{"response_format": {"type": "text"}, "max_tokens": 2, "messages": [{"role": "user", "content": "x"}]}`); out["choices"] == nil {
		t.Error(out)
	}

	user := `"messages": [{"role": "user", "content": "x"}]`
	for _, body := range []string{
		`{"tools": [{"type": "code"}], ` + user + `}`,
		`{` + tools + `, "tool_choice": 3, ` + user + `}`,
		`{` + tools + `, "tool_choice": "other", ` + user + `}`,
		`{` + tools + `, "response_format": {"type": "json_object"}, ` + user + `}`,
		`{"response_format": {"type": "json_schema"}, ` + user + `}`,
		`{"response_format": {"type": "json_schema", "json_schema": {"schema": {"type": "thing"}}}, ` + user + `}`,
		`{"response_format": {"type": "xml"}, ` + user + `}`,
	} {
		if status, out := post(t, server.URL, body); status != 400 || out["error"] == nil {
			t.Errorf("%.80s: %d %v", body, status, out)
		}
	}
}

type fixed []float32

func (f fixed) Embed(ctx context.Context, text string) ([]float32, error) {
	if text == "fail" {
		return nil, errors.New("no")
	}
	return f, nil
}

func TestHandlerEmbeddings(t *testing.T) {
	m := longModel(t, Config{}, nil)
	h, err := NewHandler(m, ServerConfig{Embedders: map[string]Embedder{"vectors": fixed{3, 4}}})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(h)
	defer server.Close()
	status, out := postTo(t, server.URL, "/v1/embeddings", `{"input": ["a", "b"]}`)
	data, _ := out["data"].([]any)
	if status != 200 || out["model"] != "vectors" || len(data) != 2 || data[1].(map[string]any)["index"] != 1.0 {
		t.Fatalf("%d %v", status, out)
	}
	if v := data[0].(map[string]any)["embedding"].([]any); v[0] != 3.0 {
		t.Errorf("%v", v)
	}
	_, out = postTo(t, server.URL, "/v1/embeddings", `{"model": "vectors", "input": "a", "dimensions": 1, "encoding_format": "base64"}`)
	raw, _ := base64.StdEncoding.DecodeString(out["data"].([]any)[0].(map[string]any)["embedding"].(string))
	if len(raw) != 4 || raw[3] != 0x3f || raw[2] != 0x80 { // 1.0
		t.Errorf("%v %x", out, raw)
	}
	want, _ := m.Embed(context.Background(), "the cat")
	_, out = postTo(t, server.URL, "/v1/embeddings", `{"model": "tiny", "input": "the cat"}`)
	got := out["data"].([]any)[0].(map[string]any)["embedding"].([]any)
	if len(got) != len(want) || float32(got[0].(float64)) != want[0] || out["usage"].(map[string]any)["prompt_tokens"] == 0.0 {
		t.Errorf("%v", out)
	}
	for body, want := range map[string]int{
		`{`: 400, `{"input": []}`: 400, `{"input": "a", "encoding_format": "hex"}`: 400, `{"input": "a", "dimensions": -1}`: 400,
		`{"model": "x", "input": "a"}`: 404, `{"input": "fail"}`: 400, `{"input": [1, 2]}`: 400,
	} {
		if status, out := postTo(t, server.URL, "/v1/embeddings", body); status != want || out["error"] == nil {
			t.Errorf("%s: %d %v", body, status, out)
		}
	}
	for body, want := range map[string]string{`{"model": "vectors", "messages": []}`: "only makes vectors", `{"model": "x", "messages": []}`: "that answers; those are tiny"} {
		status, out := postTo(t, server.URL, "/v1/chat/completions", body)
		if message, _ := out["error"].(map[string]any)["message"].(string); status != 404 || !strings.Contains(message, want) {
			t.Errorf("%s: %d %v", body, status, out)
		}
	}
	h.Drain()
	if status, _ := postTo(t, server.URL, "/v1/embeddings", `{"input": "a"}`); status != 503 {
		t.Errorf("draining: %d", status)
	}
	for _, e := range []map[string]Embedder{{"x": nil}, {"tiny": fixed{1}}} {
		if _, err := NewHandler(m, ServerConfig{Embedders: e}); err == nil {
			t.Errorf("%v works", e)
		}
	}
	if v := shorten([]float32{0, 0, 1}, 2); v[0] != 0 || len(v) != 2 {
		t.Errorf("%v", v)
	}
}
