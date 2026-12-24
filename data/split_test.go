package data

import (
	"math/rand/v2"
	"regexp"
	"slices"
	"strings"
	"testing"
	"unicode"
)

// slowPieces applies the original pattern with package regexp, one alternative after
// another. Only the look ahead is written by hand.
func slowPieces(pattern, text string) []string {
	var parts []*regexp.Regexp
	pattern = strings.ReplaceAll(strings.ReplaceAll(pattern, `\s`, `\p{White_Space}`), `[^\p{White_Space}`, `[^\s`)
	white := "\\t-\\r \u0085\u00a0\u1680\u2000-\u200a\u2028\u2029\u202f\u205f\u3000"
	for _, p := range strings.Split(strings.ReplaceAll(pattern, "(?i:'s|'t|'re|'ve|'m|'ll|'d)", "CONTRACTION"), "|") {
		p = strings.ReplaceAll(p, "CONTRACTION", "(?i:'s|'t|'re|'ve|'m|'ll|'d)")
		if strings.Contains(p, "(?!") {
			parts = append(parts, nil)
			continue
		}
		p = strings.ReplaceAll(strings.ReplaceAll(p, `\p{White_Space}`, "["+white+"]"), `[^\s`, "[^"+white)
		parts = append(parts, regexp.MustCompile("^(?:"+p+")"))
	}
	var out []string
	for text != "" {
		n := 0
		for _, p := range parts {
			if p == nil {
				n = len(text) - len(strings.TrimLeftFunc(text, unicode.IsSpace))
				if n > 0 && n < len(text) { // the last one must stay
					rs := []rune(text[:n])
					n = len(string(rs[:len(rs)-1]))
				}
			} else if at := p.FindStringIndex(text); at != nil {
				n = at[1]
			}
			if n > 0 {
				break
			}
		}
		out = append(out, text[:n])
		text = text[n:]
	}
	return out
}

func TestSplittings(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	signs := []string{" ", " ", "\n", "\r\n", "\t", "a", "Z", "é", "中", "1", "2", "٣", "½", "'", "'s", "'LL", "'Ve", "!", "?", "...", "_", "🙂", "\u00a0", "\u3000", "\u0301"}
	gpt2 := `'s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+`
	for range 20000 {
		var b strings.Builder
		for range 1 + rng.IntN(12) {
			b.WriteString(signs[rng.IntN(len(signs))])
		}
		text := b.String()
		for pattern, f := range map[string]func(string) []string{llamaPattern: splits[llamaPattern], qwenPattern: splits[qwenPattern], gpt2: pieces} {
			if got, want := f(text), slowPieces(pattern, text); !slices.Equal(got, want) {
				t.Fatalf("%q with %s:\n%q, want\n%q", text, pattern, got, want)
			}
		}
	}
	if got := singleDigits("a 12b"); !slices.Equal(got, []string{"a", " ", "1", "2", "b"}) {
		t.Errorf("%q", got)
	}
}

func TestLongPieces(t *testing.T) {
	rng := rand.New(rand.NewPCG(2, 2))
	var list [][2]string
	tokens := []string{"a", "b", "c"}
	for len(list) < 60 {
		p := [2]string{tokens[rng.IntN(len(tokens))], tokens[rng.IntN(len(tokens))]}
		if len(p[0]+p[1]) < 7 && !slices.Contains(list, p) {
			list = append(list, p)
			tokens = append(tokens, p[0]+p[1])
		}
	}
	m := newMerges(list)
	for range 300 {
		parts := make([]string, 1+rng.IntN(40))
		for i := range parts {
			parts[i] = tokens[rng.IntN(3)]
		}
		if a, b := m.apply(parts), m.applyLong(parts); !slices.Equal(a, b) {
			t.Fatalf("%q becomes %q, want %q", parts, b, a)
		}
	}
	if got := m.apply(strings.Split(strings.Repeat("abc", 20000), "")); strings.Join(got, "") != strings.Repeat("abc", 20000) {
		t.Error("a long text has changed")
	}
}

func TestNewTokenizer(t *testing.T) {
	check := func(v *Vocabulary, text string, want []int, back string) {
		t.Helper()
		got := v.EncodeSpecial(text)
		if !slices.Equal(got, want) {
			t.Errorf("%q became %v, want %v", text, got, want)
		}
		if s := v.Decode(got); s != back {
			t.Errorf("%q came back as %q, want %q", text, s, back)
		}
	}
	tokens := []string{"<|end|>", "a", "b", "Ġ", "1", "2", "ab", "12", "Ġab", "<tool>", "Ã", "¤", "<", "|", "e", "n", "d", ">"}
	cfg := TokenizerConfig{Tokens: tokens, Merges: []string{"a b", "1 2", "Ġ ab"}, Special: []int{0}, Whole: []int{9}, Padding: 3}
	for splitting, want := range map[Splitting][]int{
		SplitGPT2: {6, 8, 7, 0, 9, 10, 11}, SplitLlama3: {6, 8, 7, 0, 9, 10, 11}, SplitQwen: {6, 8, 4, 5, 0, 9, 10, 11}, SplitSmolLM: {6, 8, 4, 5, 0, 9, 10, 11},
	} {
		cfg.Splitting = splitting
		v, err := NewTokenizer(cfg)
		if err != nil {
			t.Fatalf("%s: %v", splitting, err)
		}
		check(v, "ab ab12<|end|><tool>ä", want, "ab ab12<tool>ä")
		if got := v.EncodeText("a<|end|>"); !slices.Equal(got, []int{1, 12, 13, 14, 15, 16, 13, 17}) {
			t.Errorf("%s: a special token in the text of a user became %v", splitting, got)
		}
		if v.Padding() != 3 || string(v.Bytes(8)) != " ab" || len(v.Bytes(0)) != 0 || string(v.Bytes(10)) != "\xc3" {
			t.Errorf("%s: padding %d, bytes %q", splitting, v.Padding(), v.Bytes(8))
		}
	}

	// SentencePiece: the best scores win, and unknown characters become bytes.
	cfg = TokenizerConfig{
		Tokens: []string{"<unk>", "<s>", "</s>", "<0x0A>", "<0xC3>", "<0xA4>", "▁", "a", "b", "▁a", "ab", "▁ab"},
		Scores: []float32{0, 0, 0, 0, 0, 0, -9, -8, -7, -3, -2, -1}, Splitting: SplitSpaces, Special: []int{0, 1, 2}, Before: []int{1}, After: []int{2},
	}
	v, err := NewTokenizer(cfg)
	if err != nil {
		t.Fatal(err)
	}
	check(v, "ab a\nä", []int{1, 11, 9, 3, 4, 5, 2}, "ab a\nä")
	if got := v.EncodeText("b"); !slices.Equal(got, []int{6, 8}) {
		t.Errorf("%v", got)
	}
	cfg.NoSpace = true
	if v, err = NewTokenizer(cfg); err != nil {
		t.Fatal(err)
	}
	check(v, "ab", []int{1, 10, 2}, "ab")
	b, err := v.MarshalJSON()
	if err != nil {
		t.Fatal(err)
	}
	var again Vocabulary
	if err := again.UnmarshalJSON(b); err != nil {
		t.Fatal(err)
	}
	check(&again, "ab", []int{1, 10, 2}, "ab")

	for name, change := range map[string]func(c *TokenizerConfig){
		"splitting": func(c *TokenizerConfig) { c.Splitting = "x" },
		"twice":     func(c *TokenizerConfig) { c.Tokens = []string{"a", "a"} },
		"scores":    func(c *TokenizerConfig) { c.Scores = nil },
		"special":   func(c *TokenizerConfig) { c.Special = []int{99} },
		"merges":    func(c *TokenizerConfig) { c.Splitting, c.Merges = SplitGPT2, []string{"a x"} },
	} {
		c := cfg
		change(&c)
		if _, err := NewTokenizer(c); err == nil {
			t.Errorf("%s: no error", name)
		}
	}

	own, err := NewVocabulary(Characters, []string{"ab"}, 0)
	if err != nil {
		t.Fatal(err)
	}
	if own, err = own.WithSpecial("<x>"); err != nil {
		t.Fatal(err)
	}
	if string(own.Bytes(2)) == "" || own.Bytes(0) != nil || own.Bytes(4) != nil || len(own.EncodeText("ab")) != 2 {
		t.Error("bytes of a vocabulary of our own")
	}
}

func TestSpacedFiles(t *testing.T) {
	model := `"model":{"type":"BPE","byte_fallback":true,"unk_token":"?","vocab":{"?":0,"▁":1,"a":2,"▁a":3,"!":4},"merges":["▁ a"]},"added_tokens":[{"id":4,"content":"!"}]`
	for scheme, want := range map[string][]int{"always": {3, 4, 3, 0}, "first": {3, 4, 2, 0}, "never": {2, 4, 2, 0}} {
		p, err := newPretrained([]byte(`{` + model + `,"pre_tokenizer":{"type":"Metaspace","replacement":"▁","split":false,"prepend_scheme":"` + scheme + `"}}`))
		if err != nil {
			t.Fatal(err)
		}
		if got := p.encode("a!ax", 0); !slices.Equal(got, want) {
			t.Errorf("%s: %v, want %v", scheme, got, want)
		}
	}
	for name, rest := range map[string]string{
		"normalizer": `"normalizer":{"type":"Lowercase"}`,
		"splitting":  `"pre_tokenizer":{"type":"Metaspace","replacement":"▁"}`,
	} {
		if _, err := newPretrained([]byte(`{` + model + `,` + rest + `}`)); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	bpe := `"model":{"type":"BPE","vocab":{"a":0},"merges":[]}`
	for name, rest := range map[string]string{
		"normalizer":    `"normalizer":{"type":"Lowercase"},"pre_tokenizer":{"type":"ByteLevel"}`,
		"pattern":       `"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Split","pattern":{"Regex":"x"}},{"type":"ByteLevel","use_regex":false}]}`,
		"no byte level": `"pre_tokenizer":{"type":"Sequence","pretokenizers":[{"type":"Digits","individual_digits":true},{"type":"Metaspace"}]}`,
		"no regex":      `"pre_tokenizer":{"type":"ByteLevel","use_regex":false}`,
	} {
		if _, err := newPretrained([]byte(`{` + bpe + `,` + rest + `}`)); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}
