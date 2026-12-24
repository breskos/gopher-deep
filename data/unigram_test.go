package data

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"flag"
	"fmt"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var writeUnigram = flag.String("unigram", "", "write the tokenizer of TestUnigram to this file, to compare it with other libraries")

// charactersTable stores replacements in the format of SentencePiece.
func charactersTable(replace map[string]string) string {
	type unit struct {
		label  uint32
		leaf   bool
		offset uint32
		value  uint32
	}
	units, pool := map[uint32]unit{0: {}}, []byte(nil)
	next := uint32(256)
	var add func(at uint32, keys []string, depth int)
	add = func(at uint32, keys []string, depth int) {
		base := next // blocks of 256 never collide
		next += 256
		u := units[at]
		u.offset = at ^ base
		groups := map[byte][]string{}
		for _, k := range keys {
			if len(k) == depth {
				u.leaf = true
				units[base] = unit{value: uint32(len(pool)) | 1<<31}
				pool = append(append(pool, replace[k]...), 0)
				continue
			}
			groups[k[depth]] = append(groups[k[depth]], k)
		}
		units[at] = u
		for c := range 256 {
			if g := groups[byte(c)]; g != nil {
				units[base^uint32(c)] = unit{label: uint32(c)}
				add(base^uint32(c), g, depth+1)
			}
		}
	}
	keys := make([]string, 0, len(replace))
	for k := range replace {
		keys = append(keys, k)
	}
	slices.Sort(keys)
	add(0, keys, 0)
	trie := make([]byte, 4*next)
	for at, u := range units {
		v := u.value
		if v == 0 {
			v = u.label | u.offset<<10
			if u.leaf {
				v |= 1 << 8
			}
		}
		binary.LittleEndian.PutUint32(trie[4*at:], v)
	}
	return base64.StdEncoding.EncodeToString(append(binary.LittleEndian.AppendUint32(nil, uint32(len(trie))), append(trie, pool...)...))
}

func unigramFile(t *testing.T, normalizer, splitter any) []byte {
	t.Helper()
	vocab := [][]any{{"<s>", 0}, {"<pad>", 0}, {"</s>", 0}, {"<unk>", 0}, {"▁", -2.0}}
	for i, w := range []string{"▁the", "▁fin", "d", "ing", "▁find", "s", "▁o", "f", "a", "ä", "n", "▁Maschine", "läuft", "l", "u", "t", "fi", "▁Maschinen", "i", "e", "."} {
		vocab = append(vocab, []any{w, -3 - 0.25*float64(i)})
	}
	b, err := json.Marshal(map[string]any{
		"added_tokens": []any{
			map[string]any{"id": 0, "content": "<s>", "special": true}, map[string]any{"id": 1, "content": "<pad>", "special": true},
			map[string]any{"id": 2, "content": "</s>", "special": true}, map[string]any{"id": 3, "content": "<unk>", "special": true}, map[string]any{"id": 26, "content": "<mask>", "special": true, "lstrip": true},
		},
		"normalizer": normalizer, "pre_tokenizer": splitter,
		"post_processor": map[string]any{"type": "RobertaProcessing", "sep": []any{"</s>", 2}, "cls": []any{"<s>", 0}},
		"model":          map[string]any{"type": "Unigram", "unk_id": 3, "vocab": vocab},
	})
	if err != nil {
		t.Fatal(err)
	}
	return b
}

// The numbers were compared with those of another implementation, see the flag.
func TestUnigram(t *testing.T) {
	table := charactersTable(map[string]string{"ﬁ": "fi", "a\u0308": "ä", "\t": " ", "\n": " ", "\r": "", "\u00a0": " ", "…": "...", "\u00ad": ""})
	file := unigramFile(t, map[string]any{"type": "Sequence", "normalizers": []any{
		map[string]any{"type": "Precompiled", "precompiled_charsmap": table},
		map[string]any{"type": "Replace", "pattern": map[string]any{"Regex": " {2,}"}, "content": " "},
	}}, map[string]any{"type": "Metaspace", "replacement": "▁", "add_prefix_space": true})
	if *writeUnigram != "" {
		if err := os.WriteFile(*writeUnigram, file, 0o600); err != nil {
			t.Fatal(err)
		}
	}
	path := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(path, file, 0o600); err != nil {
		t.Fatal(err)
	}
	v, err := ReadTokenizer(path)
	if err != nil {
		t.Fatal(err)
	}
	if b, err := json.Marshal(v); err != nil {
		t.Fatal(err)
	} else if err := json.Unmarshal(b, v); err != nil {
		t.Fatal(err)
	}
	for _, c := range []struct {
		text    string
		ids     []int
		decoded string
	}{
		{"finding", []int{0, 9, 8, 2}, "finding"},
		{"the ﬁnd", []int{0, 5, 9, 2}, "the find"},
		{"Maschinen la\u0308uft", []int{0, 22, 4, 17, 2}, "Maschinen läuft"},
		{"  the \t\n of", []int{0, 5, 11, 12, 2}, "the of"},
		{"xyz the xy", []int{0, 4, 3, 5, 4, 3, 2}, "the "},
		{"the <mask> the", []int{0, 5, 26, 5, 2}, "the the"},
		{"find…", []int{0, 9, 25, 25, 25, 2}, "find..."},
		{"", []int{0, 2}, ""},
		{"\u00ad", []int{0, 2}, ""},
	} {
		if got := v.EncodeSpecial(c.text); !slices.Equal(got, c.ids) {
			t.Errorf("%q: %v, want %v", c.text, got, c.ids)
		}
		if got := v.Decode(c.ids); got != c.decoded {
			t.Errorf("%q: decoded %q, want %q", c.text, got, c.decoded)
		}
	}
	if v.Padding() != 1 || v.Len() != 27 {
		t.Errorf("padding %d, %d tokens", v.Padding(), v.Len())
	}
	if n, ok := v.Token("▁find"); !ok || n != 9 {
		t.Errorf("token %d", n)
	}
	x, err := v.Input("the the the the", 4)
	if err != nil || !slices.Equal(x.Data(), []float32{0, 5, 5, 2}) {
		t.Errorf("%v %v", x, err)
	}
}

// The other ways to divide and to clean a text.
func TestUnigramSettings(t *testing.T) {
	object := func(kind string, more ...any) map[string]any {
		m := map[string]any{"type": kind}
		for i := 0; i < len(more); i += 2 {
			m[more[i].(string)] = more[i+1]
		}
		return m
	}
	space := func(more ...any) map[string]any {
		return object("Metaspace", append([]any{"replacement", "▁"}, more...)...)
	}
	for name, c := range map[string]struct {
		normalizer, splitter any
		text                 string
		ids                  []int
	}{
		"always":     {nil, space("prepend_scheme", "always"), "the<mask>the", []int{5, 26, 5}},
		"first":      {nil, space("prepend_scheme", "first"), "the<mask>t", []int{5, 26, 20}},
		"never":      {nil, space("prepend_scheme", "never"), "t the", []int{20, 5}},
		"old never":  {nil, space("add_prefix_space", false), "t the", []int{20, 5}},
		"words":      {nil, object("Sequence", "pretokenizers", []any{object("WhitespaceSplit"), space()}), " the \n the  ", []int{5, 5}},
		"words 1st":  {nil, object("Sequence", "pretokenizers", []any{object("WhitespaceSplit"), space("prepend_scheme", "first")}), "the t", []int{5, 20}},
		"no split":   {nil, space("split", false), "the the", []int{5, 5}},
		"spaces":     {nil, space(), "the  the", []int{5, 4, 5}},
		"strip":      {object("Strip"), space(), "  the  ", []int{5}},
		"strip left": {object("Strip", "strip_right", false), space(), "  the ", []int{5, 4}},
		"lowercase":  {object("Lowercase"), space(), "THE", []int{5}},
		"replace":    {object("Replace", "pattern", map[string]any{"String": "x"}, "content", "the"), space(), "x x", []int{5, 5}},
	} {
		p, err := newPretrained(unigramFile(t, c.normalizer, c.splitter))
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if got := p.encode(c.text, 0); !slices.Equal(got[1:len(got)-1], c.ids) {
			t.Errorf("%s: %q: %v, want %v", name, c.text, got, c.ids)
		}
	}
	for name, c := range map[string][2]any{
		"normalizer":   {object("NFKC"), space()},
		"inside":       {object("Sequence", "normalizers", []any{object("NFKC")}), space()},
		"pattern":      {object("Replace", "pattern", map[string]any{"Regex": "a+"}), space()},
		"no table":     {object("Precompiled"), space()},
		"table":        {object("Precompiled", "precompiled_charsmap", "AAECAwQFBgcICQ=="), space()},
		"no splitting": {nil, nil},
		"splitting":    {nil, object("Digits")},
		"marker":       {nil, object("Metaspace", "replacement", "ab")},
		"scheme":       {nil, space("prepend_scheme", "sometimes")},
	} {
		if _, err := newPretrained(unigramFile(t, c[0], c[1])); !errors.Is(err, ErrData) {
			t.Errorf("%s: %v", name, err)
		}
	}
	for _, model := range []string{`"vocab":3`, `"vocab":[]`, `"vocab":[["a",0]]`, `"unk_id":1,"vocab":[["a",0]]`, `"unk_id":0,"vocab":[[3,0]]`, `"unk_id":0,"vocab":[["a","b"]]`, `"unk_id":0,"byte_fallback":true,"vocab":[["a",0]]`} {
		if _, err := newPretrained(fmt.Appendf(nil, `{"model":{"type":"Unigram",%s}}`, model)); !errors.Is(err, ErrData) {
			t.Errorf("%s: %v", model, err)
		}
	}
}

func TestLetters(t *testing.T) {
	for s, want := range map[string]string{
		"ab": "a", "a\u0308b": "a\u0308", "\r\na": "\r\n", "\r\u0308": "\r", "\n\n": "\n", "ก\u0e33ข": "ก\u0e33", "\u0600\u0628\u0628": "\u0600\u0628",
		"\u0600\u0600\u0628\u0308a": "\u0600\u0600\u0628\u0308", "\u0600\n": "\u0600", "a": "a", "\u0600": "\u0600", "a\U0001f3fb": "a\U0001f3fb",
	} {
		if got := s[:letter(s)]; got != want {
			t.Errorf("%q: %q, want %q", s, got, want)
		}
	}
}

// A damaged table must not crash and not run forever.
func TestDamagedCharacters(t *testing.T) {
	b, err := base64.StdEncoding.DecodeString(charactersTable(map[string]string{"ab": "x", "ä": "y"}))
	if err != nil {
		t.Fatal(err)
	}
	for i := 0; i < len(b); i += 3 {
		for _, bad := range [][]byte{b[:i], append(append(slices.Clone(b[:i]), b[i]^0xff), b[i+1:]...)} {
			if m, err := newCharacters(base64.StdEncoding.EncodeToString(bad)); err == nil {
				_ = m.replace("ab ä a b\x00" + strings.Repeat("ab", 3))
			}
		}
	}
}
