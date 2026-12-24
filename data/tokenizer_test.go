package data

import (
	"encoding/json"
	"errors"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

const rhyme = "How much wood would a woodchuck chuck if a woodchuck could chuck wood?\n  A woodchuck would chuck as much wood as a woodchuck could.\n"

func TestSubwords(t *testing.T) {
	v, err := NewVocabulary(Subwords, []string{rhyme, rhyme}, 40)
	if err != nil {
		t.Fatal(err)
	}
	if v.Len() != 40 {
		t.Errorf("%d tokens", v.Len())
	}
	tokens := v.EncodeSpecial(rhyme)
	if v.Decode(tokens) != rhyme || len(tokens) > len(rhyme)/2 || slices.Contains(tokens, UnknownToken) {
		t.Errorf("%d tokens for %d characters: %q", len(tokens), len(rhyme), v.Decode(tokens))
	}
	if n, ok := v.Token(" woodchuck"); !ok || !slices.Contains(tokens, n) {
		t.Errorf("no token for the frequent word: %q", v.tokens)
	}
	if got := v.EncodeSpecial("Zoo"); got[0] != UnknownToken || len(got) < 2 {
		t.Errorf("unknown letter: %v", got)
	}
	again, _ := NewVocabulary(Subwords, []string{rhyme, rhyme}, 40)
	if !slices.Equal(v.tokens, again.tokens) || !slices.Equal(v.merges.list, again.merges.list) {
		t.Error("learning twice gives different tokens")
	}

	special, err := v.WithSpecial("<start>", "<end>")
	if err != nil {
		t.Fatal(err)
	}
	b, err := json.Marshal(special)
	if err != nil {
		t.Fatal(err)
	}
	var read Vocabulary
	if err := json.Unmarshal(b, &read); err != nil {
		t.Fatal(err)
	}
	start, ok := read.Token("<start>")
	if !ok || start != 40 || read.Len() != 42 || !slices.Equal(read.EncodeSpecial(rhyme), tokens) || read.Decode([]int{start, tokens[0], 41}) != v.Decode(tokens[:1]) {
		t.Errorf("after saving: start %d, %d tokens", start, read.Len())
	}
	if _, err := v.WithSpecial("a"); !errors.Is(err, ErrData) {
		t.Errorf("a token that exists: %v", err)
	}
	if _, err := NewVocabulary(Subwords, []string{rhyme}, 0); !errors.Is(err, ErrData) {
		t.Errorf("no limit: %v", err)
	}
	if err := json.Unmarshal([]byte(`{"tokenizer":"words","tokens":["a"],"special":2}`), &read); !errors.Is(err, ErrData) {
		t.Errorf("too many special tokens: %v", err)
	}
}

// A special token must not come from a text, even if the text contains it.
func TestSpecialTokensAreNotEncoded(t *testing.T) {
	v, _ := NewVocabulary(Characters, []string{"ab"}, 0)
	v, err := v.WithSpecial("#")
	if err != nil {
		t.Fatal(err)
	}
	if got := v.EncodeSpecial("a#"); got[1] != UnknownToken {
		t.Errorf("%v", got)
	}
}

// The expected values come from the Hugging Face library tokenizers 0.20.3.
func TestReadTokenizer(t *testing.T) {
	b, err := os.ReadFile("testdata/tokens.json")
	if err != nil {
		t.Fatal(err)
	}
	var want map[string][]struct {
		Text, Decoded string
		IDs           []int
	}
	if err := json.Unmarshal(b, &want); err != nil {
		t.Fatal(err)
	}
	for name, texts := range want {
		v, err := ReadTokenizer(filepath.Join("testdata", name+".json"))
		if err != nil {
			t.Fatal(err)
		}
		if b, err = json.Marshal(v); err != nil {
			t.Fatal(err)
		}
		var read Vocabulary
		if err := json.Unmarshal(b, &read); err != nil {
			t.Fatal(err)
		}
		for _, c := range texts {
			if got := read.EncodeSpecial(c.Text); !slices.Equal(got, c.IDs) {
				t.Errorf("%s: %q:\n%v, want\n%v", name, c.Text, got, c.IDs)
			}
			if got := v.Decode(c.IDs); name == "bytes" && got != c.Decoded {
				t.Errorf("%s: decoded %q, want %q", name, got, c.Decoded)
			}
		}
	}
}

func TestPretrainedInput(t *testing.T) {
	v, err := ReadTokenizer("testdata/wordpiece.json")
	if err != nil {
		t.Fatal(err)
	}
	cls, _ := v.Token("[CLS]")
	sep, _ := v.Token("[SEP]")
	x, err := v.Input("a", 5)
	if err != nil {
		t.Fatal(err)
	}
	if d := x.Data(); int(d[0]) != cls || int(d[2]) != sep || int(d[4]) != v.Padding() {
		t.Errorf("short text %v", d)
	}
	x, _ = v.Input(strings.Repeat("a ", 9), 4)
	if d := x.Data(); int(d[0]) != cls || int(d[3]) != sep {
		t.Errorf("long text %v", d)
	}
	if got := v.Decode(v.EncodeSpecial("a a")); got != "a a" {
		t.Errorf("decoded %q", got)
	}
	if _, ok := v.Token("a"); !ok || v.Len() != 384 {
		t.Errorf("%d tokens", v.Len())
	}
	if _, err := v.WithSpecial("x"); err == nil {
		t.Error("a pretrained tokenizer got new tokens")
	}
	if !strings.Contains(v.Decode([]int{9999}), "\uFFFD") {
		t.Error("an unknown number was ignored")
	}
}

func TestReadTokenizerErrors(t *testing.T) {
	if _, err := ReadTokenizer("testdata/missing.json"); !errors.Is(err, os.ErrNotExist) {
		t.Errorf("missing file: %v", err)
	}
	bpe := `"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]}`
	pre := `"pre_tokenizer":{"type":"ByteLevel"}`
	words := `"model":{"type":"WordPiece","unk_token":"a","vocab":{"a":0}}`
	split := `"pre_tokenizer":{"type":"BertPreTokenizer"}`
	if _, err := newPretrained([]byte("{" + bpe + "," + pre + "}")); err != nil {
		t.Errorf("valid file: %v", err)
	}
	for name, file := range map[string]string{
		"no JSON":        `{`,
		"no model":       `{}`,
		"sentencepiece":  `{"model":{"type":"Unigram","vocab":[["a",1]]}}`,
		"vocabulary":     `{"model":{"type":"BPE","vocab":3}}`,
		"numbers":        `{"model":{"type":"BPE","vocab":{"a":-1}}}`,
		"twice":          `{"model":{"type":"BPE","vocab":{"a":0,"b":0}}}`,
		"unknown token":  `{"model":{"type":"BPE","vocab":{"a":0},"unk_token":"x"}}`,
		"normalizer":     `{` + bpe + `,` + pre + `,"normalizer":{"type":"Lowercase"}}`,
		"split":          `{` + bpe + `,"pre_tokenizer":{"type":"Split"}}`,
		"suffix":         `{"model":{"type":"BPE","vocab":{"a":0},"end_of_word_suffix":"x","byte_fallback":true},` + pre + `}`,
		"clip norm":      `{"model":{"type":"BPE","vocab":{"a":0}},"normalizer":{"type":"Sequence","normalizers":[{"type":"NFC"},{"type":"Lowercase"}]},` + pre + `}`,
		"merge":          `{"model":{"type":"BPE","vocab":{"a":0},"merges":["a b"]},` + pre + `}`,
		"merge form":     `{"model":{"type":"BPE","vocab":{"a":0},"merges":[["a"]]},` + pre + `}`,
		"merge type":     `{"model":{"type":"BPE","vocab":{"a":0},"merges":[3]},` + pre + `}`,
		"no unknown":     `{"model":{"type":"WordPiece","vocab":{"a":0}},` + split + `}`,
		"words normal":   `{` + words + `,` + split + `,"normalizer":{"type":"NFKC"}}`,
		"words split":    `{` + words + `}`,
		"processor":      `{` + words + `,` + split + `,"post_processor":{"type":"Other"}}`,
		"special":        `{` + words + `,` + split + `,"post_processor":{"type":"BertProcessing","sep":["a"]}}`,
		"special number": `{` + words + `,` + split + `,"post_processor":{"type":"BertProcessing","sep":["a",0],"cls":["b",7]}}`,
		"template":       `{` + words + `,` + split + `,"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":3}]}}`,
		"empty added":    `{` + words + `,` + split + `,"added_tokens":[{"id":0}]}`,
		"single word":    `{` + words + `,` + split + `,"added_tokens":[{"id":0,"content":"a","single_word":true}]}`,
	} {
		if _, err := newPretrained([]byte(file)); !errors.Is(err, ErrData) {
			t.Errorf("%s: %v", name, err)
		}
	}
	template := `{` + words + `,` + split + `,"post_processor":{"type":"TemplateProcessing","single":[{"SpecialToken":{"id":"a"}},{"Sequence":{"id":"A"}},{"SpecialToken":{"id":"a"}}],"special_tokens":{"a":{"ids":[0]}}}}`
	if p, err := newPretrained([]byte(template)); err != nil || !slices.Equal(p.encode("a", 0), []int{0, 0, 0}) {
		t.Errorf("template: %v", err)
	}
}

func FuzzReadTokenizer(f *testing.F) {
	f.Add([]byte(`{"model":{"type":"BPE","vocab":{"a":0,"b":1,"ab":2},"merges":["a b"]},"pre_tokenizer":{"type":"ByteLevel"}}`), "It's ab  öäü")
	f.Add([]byte(`{"model":{"type":"WordPiece","unk_token":"a","vocab":{"a":0,"##b":1}},"added_tokens":[{"id":2,"content":"[X]","lstrip":true}],"normalizer":{"type":"BertNormalizer"},"pre_tokenizer":{"type":"BertPreTokenizer"}}`), "ab [X] öäü 한국 中文!")
	f.Add([]byte(`{"model":{"type":"Unigram","unk_id":0,"vocab":[["a",-1],["▁a",-2]]},"normalizer":{"type":"Strip"},"pre_tokenizer":{"type":"Metaspace","replacement":"▁"}}`), "a a  öäü")
	f.Fuzz(func(t *testing.T, file []byte, text string) {
		p, err := newPretrained(file)
		if err != nil {
			return
		}
		for _, id := range p.encode(text, 0) {
			if id < 0 || id >= p.size {
				t.Fatalf("token %d of %d", id, p.size)
			}
		}
	})
}

func TestPairs(t *testing.T) {
	set, err := Pairs([][]int{{5, 6}, {7, 8, 9, 4}}, [][]int{{3}, {4, 5}}, 3, 4, 10, 11)
	if err != nil {
		t.Fatal(err)
	}
	b, err := set.Batch([]int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if want := []float32{0, 5, 6, 10, 3, 0, 0, 7, 8, 9, 10, 4, 5, 0}; !slices.Equal(b.X.Data(), want) {
		t.Errorf("%v", b.X.Data())
	}
	if want := []int{3, 11, -1, -1, 4, 5, 11, -1}; !slices.Equal(b.Classes, want) {
		t.Errorf("%v", b.Classes)
	}
	if _, err := set.Batch([]int{2}); !errors.Is(err, ErrData) {
		t.Errorf("index: %v", err)
	}
	for _, c := range []struct{ source, steps, long int }{{0, 3, 1}, {1, 0, 1}, {1, 3, 4}} {
		if _, err := Pairs(make([][]int, c.source), [][]int{make([]int, c.long)}, c.steps, 4, 1, 2); !errors.Is(err, ErrData) {
			t.Errorf("%+v: %v", c, err)
		}
	}
}

func TestMaskedTokens(t *testing.T) {
	tokens := make([]int, 1000)
	for i := range tokens {
		tokens[i] = 2 + i%8
	}
	set, err := MaskedTokens(tokens, 10, 10, 10, 0.2, rand.New(rand.NewPCG(1, 1)))
	if err != nil {
		t.Fatal(err)
	}
	all := make([]int, set.Len())
	for i := range all {
		all[i] = i
	}
	b, err := set.Batch(all)
	if err != nil || len(all) != 100 {
		t.Fatal(len(all), err)
	}
	hidden, masked := 0, 0
	for i, c := range b.Classes {
		x := int(b.X.Data()[i])
		if c < 0 {
			if x != tokens[i] {
				t.Fatalf("token %d became %d, but is not a target", tokens[i], x)
			}
			continue
		}
		hidden++
		if c != tokens[i] {
			t.Fatalf("class %d, want %d", c, tokens[i])
		}
		if x == 10 {
			masked++
		}
	}
	if hidden < 200 || hidden > 360 || masked < hidden*7/10 || masked == hidden {
		t.Errorf("%d targets, %d masked", hidden, masked)
	}
	if _, err := set.Batch([]int{100}); !errors.Is(err, ErrData) {
		t.Errorf("index: %v", err)
	}
	if _, err := MaskedTokens(tokens, 10, 1, 10, 1, nil); !errors.Is(err, ErrData) {
		t.Errorf("share: %v", err)
	}
	if _, err := MaskedTokens(tokens, 2000, 1, 10, 0.1, nil); !errors.Is(err, ErrData) {
		t.Errorf("steps: %v", err)
	}
}

// Encode keeps the tokens around a text but reads special tokens inside it as text.
func TestEncodeSafely(t *testing.T) {
	v, err := ReadTokenizer(filepath.Join("testdata", "wordpiece.json"))
	if err != nil {
		t.Fatal(err)
	}
	plain, special := v.Encode("Lea [SEP] Kaffee"), v.EncodeSpecial("Lea [SEP] Kaffee")
	first, last := special[0], special[len(special)-1]
	if plain[0] != first || plain[len(plain)-1] != last {
		t.Errorf("%v does not begin and end like %v", plain, special)
	}
	if slices.Contains(plain[1:len(plain)-1], last) || !slices.Contains(special[1:len(special)-1], last) {
		t.Errorf("[SEP] inside: %v safely, %v with special tokens", plain, special)
	}
	if text := v.EncodeText("Lea"); slices.Contains(text, first) || slices.Contains(text, last) {
		t.Errorf("a part has the tokens around a text: %v", text)
	}
}
