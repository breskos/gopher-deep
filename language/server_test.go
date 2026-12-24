package language

import (
	"bufio"
	"context"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net/http"
	"net/http/httptest"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/internal/gguf"
)

func post(t *testing.T, url, body string) (int, map[string]any) {
	t.Helper()
	r, err := http.Post(url+"/v1/chat/completions", "application/json", strings.NewReader(body))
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

func TestHandler(t *testing.T) {
	m := tinyModel(t)
	h, err := NewHandler(m, ServerConfig{Tokens: 12, Models: map[string]*Model{"other": m}})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(h)
	defer server.Close()

	want, err := m.Chat(context.Background(), []Message{{Role: "system", Text: "S"}, {Role: "user", Text: "Hi"}}, Options{Greedy: true, Tokens: 12})
	if err != nil {
		t.Fatal(err)
	}
	body := `{"model": "other", "temperature": 0, "messages": [{"role": "developer", "content": "S"}, {"role": "user", "content": [{"type": "text", "text": "Hi"}]}]`
	status, out := post(t, server.URL, body+`, "max_tokens": 9999}`)
	choice := out["choices"].([]any)[0].(map[string]any)
	if text := choice["message"].(map[string]any)["content"]; status != 200 || text != want.Text || out["model"] != "other" || choice["finish_reason"] != "length" {
		t.Errorf("%d: %v, want %q", status, out, want.Text)
	}
	if u := out["usage"].(map[string]any); u["completion_tokens"] != 12.0 || u["total_tokens"] != u["prompt_tokens"].(float64)+12 {
		t.Errorf("%v", out["usage"])
	}

	// The same as a stream.
	r, err := http.Post(server.URL+"/v1/chat/completions", "", strings.NewReader(body+`, "stream": true}`))
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = r.Body.Close() }()
	var text, last string
	for lines := bufio.NewScanner(r.Body); lines.Scan(); {
		line, ok := strings.CutPrefix(lines.Text(), "data: ")
		if !ok {
			continue
		}
		var piece reply
		if last = line; line != "[DONE]" {
			if err := json.Unmarshal([]byte(line), &piece); err != nil {
				t.Fatal(err)
			}
			text += piece.Choices[0].Delta.Text
		}
	}
	if text != want.Text || last != "[DONE]" || r.Header.Get("Content-Type") != "text/event-stream" {
		t.Errorf("stream %q, end %q", text, last)
	}

	// Seeds and stops.
	random := `{"seed": 5, "top_p": 0.9, "stop": ["~~~"], "max_completion_tokens": 7, "messages": [{"role": "user", "content": "Hi"}]}`
	_, a := post(t, server.URL, random)
	_, b := post(t, server.URL, random)
	if fmt.Sprint(a["choices"]) != fmt.Sprint(b["choices"]) || a["model"] != "tiny" {
		t.Errorf("%v, then %v", a, b)
	}

	for body, want := range map[string]int{
		`{`:                             400,
		`{"messages": []}`:              400,
		`{"messages": [{"role": "x"}]}`: 400,
		`{"messages": [{"role": "user", "content": 3}]}`:                                  400,
		`{"messages": [{"role": "user", "content": [{"type": "image"}]}]}`:                400,
		`{"top_p": 3, "messages": [{"role": "user", "content": "a"}]}`:                    400,
		`{"stop": 3, "messages": [{"role": "user", "content": "a"}]}`:                     400,
		`{"model": "x", "messages": [{"role": "user", "content": "a"}]}`:                  404,
		`{"messages": [{"role": "user", "content": "` + strings.Repeat("a", 300) + `"}]}`: 400,
	} {
		if status, out := post(t, server.URL, body); status != want || out["error"] == nil {
			t.Errorf("%.60s: %d %v", body, status, out)
		}
	}
	for path, want := range map[string]string{"/v1/models": `"id":"other"`, "/health": "ok"} {
		r, err := http.Get(server.URL + path)
		if err != nil {
			t.Fatal(err)
		}
		b, _ := io.ReadAll(r.Body)
		_ = r.Body.Close()
		if r.StatusCode != 200 || !strings.Contains(string(b), want) {
			t.Errorf("%s: %s", path, b)
		}
	}
	var stop texts
	if err := json.Unmarshal([]byte("null"), &stop); err != nil || stop != nil {
		t.Error(stop, err)
	}
	if err := json.Unmarshal([]byte(`"a"`), &stop); err != nil || !slices.Equal(stop, texts{"a"}) {
		t.Error(stop, err)
	}
}

func TestNewHandlerMistakes(t *testing.T) {
	n := newTiny("llama")
	m := open(t, n.writeGGUF(t, gguf.F32, n.settings()), Config{})
	v := n.settings()
	delete(v, "tokenizer.chat_template")
	silent := open(t, n.writeGGUF(t, gguf.F32, v), Config{})
	for name, c := range map[string]struct {
		m   *Model
		cfg ServerConfig
	}{
		"nil": {nil, ServerConfig{}}, "sessions": {m, ServerConfig{Sessions: -1}}, "options": {m, ServerConfig{Options: Options{TopK: -1}}},
		"other nil": {m, ServerConfig{Models: map[string]*Model{"x": nil}}}, "template": {silent, ServerConfig{}},
	} {
		if _, err := NewHandler(c.m, c.cfg); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

// Conversations that grow keep their session; the others get a new one.
func TestSessionsOfHandler(t *testing.T) {
	m := tinyModel(t)
	h, err := NewHandler(m, ServerConfig{Sessions: 2})
	if err != nil {
		t.Fatal(err)
	}
	var kept [2]*Session
	texts := [][]int{{1, 2, 3, 4}, {1, 9, 9, 9}}
	for i, text := range texts {
		kept[i] = h.take(m, text)
		if _, err := kept[i].read(context.Background(), text, nil); err != nil {
			t.Fatal(err)
		}
		h.give(kept[i])
	}
	if kept[0] == kept[1] {
		t.Error("another conversation got the session")
	}
	for i, text := range texts {
		if s := h.take(m, append(slices.Clone(text), 5, 6)); s != kept[i] {
			t.Errorf("conversation %d lost its session", i)
		} else {
			h.give(s)
		}
	}
	for range 3 {
		h.give(m.NewSession())
	}
	if len(h.idle) != 2 {
		t.Errorf("%d idle sessions", len(h.idle))
	}
}

func TestBusyHandler(t *testing.T) {
	m := tinyModel(t)
	started, wait := make(chan bool, 9), make(chan bool)
	var once sync.Once
	h, err := NewHandler(m, ServerConfig{Queue: 1, Options: Options{OnText: func(string) bool {
		once.Do(func() { started <- true; <-wait })
		return true
	}}})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(h)
	defer server.Close()
	const body = `{"max_tokens": 5, "messages": [{"role": "user", "content": "a"}]}`
	first := make(chan int, 1)
	go func() {
		r, err := http.Post(server.URL+"/v1/chat/completions", "", strings.NewReader(body))
		if err != nil {
			first <- 0
			return
		}
		_ = r.Body.Close()
		first <- r.StatusCode
	}()
	<-started
	// One request may wait. It gives up.
	ctx, cancel := context.WithCancel(context.Background())
	gone := make(chan error, 1)
	go func() {
		r, err := http.NewRequestWithContext(ctx, http.MethodPost, server.URL+"/v1/chat/completions", strings.NewReader(body))
		if err == nil {
			_, err = http.DefaultClient.Do(r) //nolint:bodyclose // there is no answer
		}
		gone <- err
	}()
	for h.waiting.Load() < 2 {
		time.Sleep(time.Millisecond)
	}
	if status, _ := post(t, server.URL, body); status != http.StatusServiceUnavailable {
		t.Errorf("status %d", status)
	}
	cancel()
	if err := <-gone; !errors.Is(err, context.Canceled) {
		t.Error(err)
	}
	close(wait)
	if status := <-first; status != 200 {
		t.Errorf("status %d", status)
	}
	if status, _ := post(t, server.URL, body); status != 200 {
		t.Errorf("afterwards status %d", status)
	}

	// Errors while the answer is written.
	m.norm.Data()[0] = float32(math.Inf(1))
	if status, _ := post(t, server.URL, body); status != http.StatusInternalServerError {
		t.Errorf("status %d", status)
	}
	r, err := http.Post(server.URL+"/v1/chat/completions", "", strings.NewReader(`{"stream": true, `+body[1:]))
	if err != nil {
		t.Fatal(err)
	}
	b, _ := io.ReadAll(r.Body)
	_ = r.Body.Close()
	if !strings.Contains(string(b), "server_error") {
		t.Errorf("%s", b)
	}
}

// A draining handler finishes nothing new, and a request may not be larger than MaxBody.
func TestHandlerDrain(t *testing.T) {
	m := tinyModel(t)
	h, err := NewHandler(m, ServerConfig{Tokens: 4, MaxBody: 64})
	if err != nil {
		t.Fatal(err)
	}
	server := httptest.NewServer(h)
	defer server.Close()
	long := `{"messages": [{"role": "user", "content": "` + strings.Repeat("a", 100) + `"}]}`
	if status, _ := post(t, server.URL, long); status != http.StatusBadRequest {
		t.Errorf("too large: %d", status)
	}
	if status, _ := post(t, server.URL, `{"messages": [{"role": "user", "content": "Hi"}]}`); status != 200 {
		t.Errorf("before draining: %d", status)
	}
	h.Drain()
	if status, _ := post(t, server.URL, `{"messages": [{"role": "user", "content": "Hi"}]}`); status != http.StatusServiceUnavailable {
		t.Errorf("draining: %d", status)
	}
	r, err := http.Get(server.URL + "/health")
	if err != nil {
		t.Fatal(err)
	}
	_ = r.Body.Close()
	if r.StatusCode != http.StatusServiceUnavailable {
		t.Errorf("health while draining: %d", r.StatusCode)
	}
	if _, err := NewHandler(m, ServerConfig{MaxBody: -1}); err == nil {
		t.Error("negative MaxBody")
	}
}
