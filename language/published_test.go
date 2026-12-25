package language

import (
	"context"
	"encoding/json"
	"errors"
	"flag"
	"io/fs"
	"math"
	"os"
	"path/filepath"
	"slices"
	"testing"
)

var (
	published = flag.String("published", "", "a published model in GGUF, for TestPublished")
	compared  = flag.String("dir", "", "the folder of TestPublished and language/testdata/reference.py")
)

// publishedChats are the conversations of TestPublished.
var publishedChats = map[string][]Message{
	"capital": {{Role: "user", Text: "What is the capital of France? Answer in one sentence."}},
	"math":    {{Role: "user", Text: "What is 17 times 3? Show the steps briefly."}},
	"german":  {{Role: "user", Text: "Übersetze ins Englische: Der Hund schläft unter dem Tisch."}},
	"code":    {{Role: "user", Text: "Write a Go function that reverses a string."}},
	"system":  {{Role: "system", Text: "You are a pirate. Answer in one sentence."}, {Role: "user", Text: "How are you today?"}},
	"turns":   {{Role: "user", Text: "My name is Ann."}, {Role: "assistant", Text: "Nice to meet you, Ann!"}, {Role: "user", Text: "What is my name?"}},
	"nothink": {{Role: "system", Text: "Answer briefly. /no_think"}, {Role: "user", Text: "Name three colors."}},
}

// publishedTexts are the texts whose tokens TestPublished compares.
var publishedTexts = []string{"Hello world!", "The year 2024 had 365 days, and 1234567 is a number.", "  leading spaces and trailing  ",
	"line one\n\nline two\n\n\n3 lines", "Übersetze: Der Hund schläft unter dem Tisch. Größe, Maß, Straße.", "func main() {\n\tfmt.Println(\"hi\")\n}\n",
	"I'm, you're, he's, we'll, they'd, it's — don't!", "日本語のテキストと中文。", "emoji 😀🚀 and symbols ∑∫√ ©®", "x=3.14159; y = -2e10; z = 0x1F",
	"CamelCaseWords and snake_case_words", "URL: https://example.com/path?q=1&r=2#frag", "    indented\n        more\n", "a\r\nb\rc", "!!!???...,,,;;;",
	"Ein Satz auf Deutsch mit Zahlen 42 und 1000000.", "Le café coûte 3,50 €."}

type publishedCase struct {
	IDs      []int     `json:"ids"`
	Stop     []int     `json:"stop"`
	Prompt   string    `json:"prompt"`
	Messages []Message `json:"messages"`
	Last     []float32 `json:"last"`
	Top      []int     `json:"top"`
	Greedy   []int     `json:"greedy"`
	Text     string    `json:"text"`
}

type publishedRun struct {
	Cases  map[string]*publishedCase `json:"cases"`
	Texts  []string                  `json:"texts"`
	Tokens [][]int                   `json:"tokens"`
}

// TestPublished compares a published model with the transformers package of Python: the
// prompts of the template, the tokens of texts, the scores of the tokens and greedy answers.
// The first run writes go.json into dir; language/testdata/reference.py writes ref.json
// next to it; the second run compares them.
//
//	go run ./internal/cmd/dequant model.gguf weights
//	go test ./language -run Published -args -published model.gguf -dir out
//	python3 language/testdata/reference.py weights out
//	go test ./language -run Published -v -args -published model.gguf -dir out
func TestPublished(t *testing.T) {
	if *published == "" || *compared == "" {
		t.Skip("needs -published and -dir")
	}
	m, err := Load(*published, Config{})
	if err != nil {
		t.Fatal(err)
	}
	b, err := os.ReadFile(filepath.Join(*compared, "ref.json"))
	if errors.Is(err, fs.ErrNotExist) {
		writePublished(t, m)
		return
	}
	if err != nil {
		t.Fatal(err)
	}
	var want publishedRun
	if err := json.Unmarshal(b, &want); err != nil {
		t.Fatal(err)
	}
	b, err = os.ReadFile(filepath.Join(*compared, "go.json"))
	if err != nil {
		t.Fatal(err)
	}
	var got publishedRun
	if err := json.Unmarshal(b, &got); err != nil {
		t.Fatal(err)
	}
	comparePublished(t, m, &got, &want)
}

func writePublished(t *testing.T, m *Model) {
	ctx := context.Background()
	run := publishedRun{Cases: map[string]*publishedCase{}, Texts: publishedTexts}
	for name, msgs := range publishedChats {
		ids, err := m.tokens(msgs, nil, true)
		if err != nil {
			t.Fatal(err)
		}
		c := &publishedCase{IDs: ids, Stop: m.ends, Prompt: spelled(m, ids), Messages: msgs}
		if _, err := m.NewSession().read(ctx, ids, func(_ int, scores []float32) {
			c.Top = append(c.Top, best(scores))
			c.Last = append(c.Last[:0], scores...)
		}); err != nil {
			t.Fatal(err)
		}
		s := m.NewSession()
		scores, err := s.read(ctx, ids, nil)
		for err == nil && len(c.Greedy) < 40 {
			token := best(scores)
			c.Greedy = append(c.Greedy, token)
			if slices.Contains(m.ends, token) {
				break
			}
			scores, err = s.read(ctx, []int{token}, nil)
		}
		if err != nil {
			t.Fatal(err)
		}
		c.Text = m.words.Decode(c.Greedy)
		run.Cases[name] = c
	}
	for _, text := range publishedTexts {
		run.Tokens = append(run.Tokens, m.words.EncodeText(text))
	}
	b, err := json.Marshal(run)
	if err == nil {
		err = os.WriteFile(filepath.Join(*compared, "go.json"), b, 0o644)
	}
	if err != nil {
		t.Fatal(err)
	}
	t.Logf("wrote go.json; now run language/testdata/reference.py")
}

func comparePublished(t *testing.T, m *Model, got, want *publishedRun) {
	for i, text := range got.Texts {
		if !equalInts(got.Tokens[i], want.Tokens[i]) {
			t.Errorf("the tokens of %q are %v, want %v", text, got.Tokens[i], want.Tokens[i])
		}
	}
	agree, all := 0, 0
	for name, g := range got.Cases {
		w := want.Cases[name]
		if w == nil {
			t.Fatalf("ref.json has no case %q", name)
		}
		if g.Prompt != w.Prompt {
			t.Errorf("%s: the prompt is\n%q, the template of the file writes\n%q", name, g.Prompt, w.Prompt)
		}
		var dot, gg, ww, worst, top float64
		for i, v := range g.Last {
			x, y := float64(v), float64(w.Last[i])
			dot, gg, ww = dot+x*y, gg+x*x, ww+y*y
			worst, top = math.Max(worst, math.Abs(x-y)), math.Max(top, math.Abs(y))
		}
		cos := dot / math.Sqrt(gg*ww)
		same := 0
		for i := range g.Top {
			if g.Top[i] == w.Top[i] {
				same++
			}
		}
		agree, all = agree+same, all+len(g.Top)
		n := 0
		for n < min(len(g.Greedy), len(w.Greedy)) && g.Greedy[n] == w.Greedy[n] {
			n++
		}
		t.Logf("%-8s cosine %.5f, largest difference %.3f of %.1f, best token %d of %d, greedy answer the same for %d of %d tokens: %q",
			name, cos, worst, top, same, len(g.Top), n, len(w.Greedy), g.Text)
		if cos < 0.995 {
			t.Errorf("%s: the scores differ too much", name)
		}
	}
	t.Logf("%s: best token the same at %d of %d positions", m.info.Name, agree, all)
	if agree < all*9/10 {
		t.Errorf("the best tokens differ too often")
	}
}

// spelled writes tokens as text, special ones with their names.
func spelled(m *Model, ids []int) string {
	names := map[int]string{}
	for name, id := range m.special {
		names[id] = name
	}
	var out string
	var run []int
	for _, id := range ids {
		if name, ok := names[id]; ok {
			out += m.words.Decode(run) + name
			run = run[:0]
			continue
		}
		run = append(run, id)
	}
	return out + m.words.Decode(run)
}

func best(x []float32) int {
	b := 0
	for i, v := range x {
		if v > x[b] {
			b = i
		}
	}
	return b
}

func equalInts(a, b []int) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
