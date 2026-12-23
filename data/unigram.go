package data

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"math"
	"strings"
	"unicode"
	"unicode/utf8"
)

// unigram is the model of SentencePiece that XLM-RoBERTa, T5 and other models
// for many languages use. Every token has a score, the logarithm of its
// probability, and a text is divided so that the sum is as large as possible.
type unigram struct {
	scores  []float64
	unknown float64 // score of a character that is not in the vocabulary
	longest int     // runes in the longest token

	normalizers []func(string) string
	words       bool   // divide at white space first
	marker      string // stands for a space
	always      bool   // every part starts with the marker
	first       bool   // only the start of the text does
	split       bool   // no token reaches over a marker
}

func newUnigram(model json.RawMessage) (*unigram, []string, int, error) {
	var m struct {
		Unknown      *int                 `json:"unk_id"`
		Vocab        [][2]json.RawMessage `json:"vocab"`
		ByteFallback bool                 `json:"byte_fallback"`
	}
	if err := json.Unmarshal(model, &m); err != nil {
		return nil, nil, 0, fmt.Errorf("%w: tokenizer: %v", ErrData, err)
	}
	if m.Unknown == nil || m.ByteFallback {
		return nil, nil, 0, unsupported("option of the model", "Unigram")
	}
	if *m.Unknown < 0 || *m.Unknown >= len(m.Vocab) {
		return nil, nil, 0, fmt.Errorf("%w: tokenizer: no unknown token %d", ErrData, *m.Unknown)
	}
	u := &unigram{scores: make([]float64, len(m.Vocab))}
	tokens := make([]string, len(m.Vocab))
	lowest := math.Inf(1)
	for i, pair := range m.Vocab {
		if json.Unmarshal(pair[0], &tokens[i]) != nil || json.Unmarshal(pair[1], &u.scores[i]) != nil {
			return nil, nil, 0, fmt.Errorf("%w: tokenizer: entry %d of the vocabulary", ErrData, i)
		}
		lowest = min(lowest, u.scores[i])
		u.longest = max(u.longest, utf8.RuneCountInString(tokens[i]))
	}
	u.unknown = lowest - 10 // as in SentencePiece
	return u, tokens, *m.Unknown, nil
}

func (u *unigram) normalizer(c *component) error {
	if c == nil {
		return nil
	}
	var f func(string) string
	switch c.Type {
	case "Sequence":
		for i := range c.Normalizers {
			if err := u.normalizer(&c.Normalizers[i]); err != nil {
				return err
			}
		}
		return nil
	case "Precompiled":
		m, err := newCharacters(c.Characters)
		if err != nil {
			return err
		}
		f = m.replace
	case "Lowercase":
		f = strings.ToLower
	case "Strip":
		left, right := isTrue(c.StripLeft, true), isTrue(c.StripRight, true)
		f = func(s string) string {
			if left {
				s = strings.TrimLeftFunc(s, unicode.IsSpace)
			}
			if right {
				s = strings.TrimRightFunc(s, unicode.IsSpace)
			}
			return s
		}
	case "Replace":
		content := c.Content
		switch {
		case c.Pattern.Regex == " {2,}":
			f = func(s string) string { return replaceSpaces(s, content) }
		case c.Pattern.String != "":
			f = strings.NewReplacer(c.Pattern.String, content).Replace
		default:
			return unsupported("pattern", c.Pattern.Regex)
		}
	default:
		return unsupported("normalizer for Unigram", c.Type)
	}
	u.normalizers = append(u.normalizers, f)
	return nil
}

// replaceSpaces replaces two and more spaces in a row.
func replaceSpaces(s, by string) string {
	var b strings.Builder
	for {
		i := strings.Index(s, "  ")
		if i < 0 {
			break
		}
		b.WriteString(s[:i])
		b.WriteString(by)
		s = strings.TrimLeft(s[i:], " ")
	}
	b.WriteString(s)
	return b.String()
}

func (u *unigram) preTokenizer(c *component) error {
	switch {
	case c == nil:
		return unsupported("Unigram without", "Metaspace")
	case c.Type == "Sequence" && len(c.PreTokenizers) == 2 && c.PreTokenizers[0].Type == "WhitespaceSplit":
		u.words = true
		c = &c.PreTokenizers[1]
	}
	if c.Type != "Metaspace" || utf8.RuneCountInString(c.Replacement) != 1 {
		return unsupported("splitting for Unigram", c.Type)
	}
	u.marker, u.split = c.Replacement, isTrue(c.Split, true)
	switch scheme := c.PrependScheme; {
	case scheme == "" && isTrue(c.AddPrefixSpace, true), scheme == "always":
		u.always = true
	case scheme == "first":
		u.first = true
	case scheme != "" && scheme != "never":
		return unsupported("prepend scheme", scheme)
	}
	return nil
}

// encodeUnigram adds the tokens of a text; start tells that nothing is before
// it.
func (p *pretrained) encodeUnigram(ids []int, text string, start bool) []int {
	u := p.unigram
	for _, f := range u.normalizers {
		text = f(text)
	}
	if text == "" {
		return ids
	}
	parts := []string{text}
	if u.words {
		parts = strings.Fields(text)
		start = start && !unicode.IsSpace([]rune(text)[0])
	}
	for i, s := range parts {
		s = strings.ReplaceAll(s, " ", u.marker)
		if (u.always || u.first && start && i == 0) && !strings.HasPrefix(s, u.marker) {
			s = u.marker + s
		}
		for u.split {
			skip := 0
			if strings.HasPrefix(s, u.marker) {
				skip = len(u.marker)
			}
			next := strings.Index(s[skip:], u.marker)
			if next < 0 {
				break
			}
			ids, s = p.best(ids, s[:skip+next]), s[skip+next:]
		}
		ids = p.best(ids, s)
	}
	return ids
}

// best adds the division of a text with the largest sum of scores, found with
// the Viterbi algorithm. Characters without a token in a row become one unknown
// token.
func (p *pretrained) best(ids []int, text string) []int {
	type step struct {
		id, from int
		score    float64
	}
	u := p.unigram
	at := make([]int, 0, len(text)+1) // where every rune starts
	for i := range text {
		at = append(at, i)
	}
	n := len(at)
	at = append(at, len(text))
	steps := make([]step, n+1)
	for i := range steps {
		steps[i].from = -1
	}
	reach := func(to int, s step) {
		if steps[to].from < 0 || s.score > steps[to].score {
			steps[to] = s
		}
	}
	for from := range n {
		score, alone := steps[from].score, false
		for to := from + 1; to <= min(n, from+u.longest); to++ {
			if id, ok := p.index[text[at[from]:at[to]]]; ok && id < len(u.scores) {
				reach(to, step{id, from, score + u.scores[id]})
				alone = alone || to == from+1
			}
		}
		if !alone {
			reach(from+1, step{p.unknown, from, score + u.unknown})
		}
	}
	var back []int
	for to := n; to > 0; to = steps[to].from {
		back = append(back, steps[to].id)
	}
	before := -1
	for i := len(back) - 1; i >= 0; i-- {
		if back[i] != p.unknown || before != p.unknown {
			ids = append(ids, back[i])
		}
		before = back[i]
	}
	return ids
}

// characters replaces characters by simpler ones, for example the ligature ﬁ
// by two letters. SentencePiece stores the table as a trie over bytes, in the
// format of the library Darts-clone, followed by the replacements.
type characters struct {
	trie []uint32
	pool []byte
}

func newCharacters(table string) (*characters, error) {
	b, err := base64.StdEncoding.DecodeString(table)
	if err != nil || len(b) < 8 {
		return nil, fmt.Errorf("%w: tokenizer: table of characters", ErrData)
	}
	size := int64(binary.LittleEndian.Uint32(b))
	if b = b[4:]; size == 0 || size%4 != 0 || size > int64(len(b)) {
		return nil, fmt.Errorf("%w: tokenizer: table of characters", ErrData)
	}
	m := &characters{trie: make([]uint32, size/4), pool: b[size:]}
	for i := range m.trie {
		m.trie[i] = binary.LittleEndian.Uint32(b[4*i:])
	}
	return m, nil
}

// find returns the replacement for the shortest start of s that has one.
func (m *characters) find(s string) (string, bool) {
	offset := func(unit uint32) uint32 { return unit >> 10 << (unit & (1 << 9) >> 6) }
	at := offset(m.trie[0])
	for i := range len(s) {
		c := uint32(s[i])
		at ^= c
		if c == 0 || int64(at) >= int64(len(m.trie)) || m.trie[at]&(1<<31|0xff) != c {
			return "", false
		}
		unit := m.trie[at]
		at ^= offset(unit)
		if unit>>8&1 == 0 { // no replacement ends here
			continue
		}
		if int64(at) >= int64(len(m.trie)) {
			return "", false
		}
		from := int64(m.trie[at] &^ (1 << 31))
		if from >= int64(len(m.pool)) {
			return "", false
		}
		text, _, _ := strings.Cut(string(m.pool[from:min(from+256, int64(len(m.pool)))]), "\x00")
		return text, utf8.ValidString(text)
	}
	return "", false
}

// replace looks up letters together with their accents if they are short, and
// otherwise every character on its own.
func (m *characters) replace(s string) string {
	var b strings.Builder
	for len(s) > 0 {
		n := letter(s)
		if n < 6 {
			if text, ok := m.find(s[:n]); ok {
				b.WriteString(text)
				s = s[n:]
				continue
			}
		}
		for _, r := range s[:n] {
			if text, ok := m.find(string(r)); ok {
				b.WriteString(text)
			} else {
				b.WriteRune(r)
			}
		}
		s = s[n:]
	}
	return b.String()
}

// letter returns the length of the first letter of s with everything that
// belongs to it, such as accents. This is a grapheme cluster of Unicode, exact
// for those of less than 6 bytes; no others matter here.
func letter(s string) int {
	r, n := utf8.DecodeRuneInString(s)
	if strings.HasPrefix(s, "\r\n") {
		return 2
	}
	for before := unicode.Is(unicode.Prepended_Concatenation_Mark, r); n < len(s); {
		if !before && separate(r) {
			break
		}
		next, size := utf8.DecodeRuneInString(s[n:])
		mark := unicode.Is(unicode.M, next) || next >= 0x1f3fb && next <= 0x1f3ff // colors of skin
		switch next {
		case '\u200c', '\u200d', '\u0e33', '\u0eb3', '\uff9e', '\uff9f': // joiners, vowels of Thai and Lao, Japanese voice marks
			mark = true
		}
		if !mark && (!before || separate(next)) {
			break
		}
		if before = before && unicode.Is(unicode.Prepended_Concatenation_Mark, next); !mark {
			r = next
		}
		n += size
	}
	return n
}

// separate reports whether nothing joins a character, as with line breaks.
func separate(r rune) bool {
	return r != '\u200c' && r != '\u200d' && !unicode.Is(unicode.Prepended_Concatenation_Mark, r) && unicode.In(r, unicode.Cc, unicode.Cf, unicode.Zl, unicode.Zp)
}
