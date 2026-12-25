package data

import (
	"bytes"
	_ "embed"
	"encoding/json"
	"fmt"
	"os"
	"strings"
	"sync"
	"unicode"
	"unicode/utf8"
)

// ReadTokenizer reads the tokenizer.json of a model from the Hugging Face hub,
// so that texts get the numbers the model was trained with. It supports
// WordPiece, used by BERT and its relatives, byte-level BPE as in GPT-2, RoBERTa,
// Llama 3, Qwen and SmolLM, and SentencePiece as in XLM-RoBERTa, Llama 2 and Mistral.
// Files with other parts are an error. Letters with accents should be single characters
// (normal form C), as in nearly all texts.
//
// Unlike with vocabularies of your own, Encode adds the special tokens of the
// model, such as [CLS] and [SEP], and short texts are filled up at the end, as
// the model expects it.
func ReadTokenizer(path string) (*Vocabulary, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	p, err := newPretrained(b)
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return &Vocabulary{tokenizer: pretrainedTokenizer, pretrained: p}, nil
}

// pretrainedTokenizer marks a Vocabulary made of a tokenizer.json.
const pretrainedTokenizer Tokenizer = "pretrained"

type addedToken struct {
	ID         int    `json:"id"`
	Content    string `json:"content"`
	SingleWord bool   `json:"single_word"`
	LStrip     bool   `json:"lstrip"`
	RStrip     bool   `json:"rstrip"`
	Special    bool   `json:"special"`
}

type pretrained struct {
	file          json.RawMessage
	index         map[string]int
	tokens        map[int]string
	size          int
	added         []addedToken
	special       map[int]bool
	before, after []int // special tokens around a text
	pad, unknown  int

	unigram *unigram // nil for all others

	merges      *merges               // nil for WordPiece
	prefixSpace bool                  // byte level: start every text with a space
	pieces      func(string) []string // byte level: divides a text into words
	spaced      *spaced               // nil for byte level
	words       bool                  // byte level: a word that is a token is not divided
	suffix      string                // byte level: marks the end of a word (CLIP)
	fold        bool                  // byte level: lower case and single spaces (CLIP)

	prefix                           string // WordPiece: marks the inner parts of a word
	longest                          int
	clean, chinese, strip, lowercase bool
	punctuation                      bool // split at punctuation
}

type component struct {
	Type string `json:"type"`

	// Normalizers.
	Normalizers  []component `json:"normalizers"`
	CleanText    *bool       `json:"clean_text"`
	ChineseChars *bool       `json:"handle_chinese_chars"`
	StripAccents *bool       `json:"strip_accents"`
	Lowercase    *bool       `json:"lowercase"`

	Characters string `json:"precompiled_charsmap"`
	StripLeft  *bool  `json:"strip_left"`
	StripRight *bool  `json:"strip_right"`
	Content    string `json:"content"`
	Pattern    struct {
		String string `json:"String"`
		Regex  string `json:"Regex"`
	} `json:"pattern"`

	// Metaspace.
	PreTokenizers []component `json:"pretokenizers"`
	Replacement   string      `json:"replacement"`
	PrependScheme string      `json:"prepend_scheme"`
	Split         *bool       `json:"split"`

	// Byte level.
	AddPrefixSpace *bool `json:"add_prefix_space"`
	UseRegex       *bool `json:"use_regex"`

	// Special tokens.
	Sep           []any                        `json:"sep"`
	Cls           []any                        `json:"cls"`
	Single        []map[string]json.RawMessage `json:"single"`
	SpecialTokens map[string]struct {
		IDs []int `json:"ids"`
	} `json:"special_tokens"`

	// Models.
	Unknown      *string           `json:"unk_token"`
	Prefix       *string           `json:"continuing_subword_prefix"`
	Suffix       *string           `json:"end_of_word_suffix"`
	Longest      *int              `json:"max_input_chars_per_word"`
	Dropout      *float64          `json:"dropout"`
	ByteFallback bool              `json:"byte_fallback"`
	IgnoreMerges bool              `json:"ignore_merges"`
	Digits       bool              `json:"individual_digits"`
	Prepend      string            `json:"prepend"`
	Vocab        map[string]int    `json:"vocab"`
	Merges       []json.RawMessage `json:"merges"`
}

func unsupported(what, name string) error {
	return fmt.Errorf("%w: %s %q is not supported", ErrData, what, name)
}

func isTrue(b *bool, standard bool) bool {
	if b == nil {
		return standard
	}
	return *b
}

func newPretrained(b []byte) (*pretrained, error) {
	var f struct {
		Added         []addedToken    `json:"added_tokens"`
		Normalizer    *component      `json:"normalizer"`
		PreTokenizer  *component      `json:"pre_tokenizer"`
		PostProcessor *component      `json:"post_processor"`
		Model         json.RawMessage `json:"model"`
		Padding       *struct {
			ID int `json:"pad_id"`
		} `json:"padding"`
	}
	if err := json.Unmarshal(b, &f); err != nil {
		return nil, fmt.Errorf("%w: tokenizer: %w", ErrData, err)
	}
	// SentencePiece stores its vocabulary in another form, so look at the type
	// first.
	var kind struct {
		Type   string            `json:"type"`
		Merges []json.RawMessage `json:"merges"`
	}
	if err := json.Unmarshal(f.Model, &kind); err != nil {
		return nil, fmt.Errorf("%w: tokenizer: %w", ErrData, err)
	}
	if kind.Type == "" && kind.Merges != nil {
		kind.Type = "BPE" // older files
	}
	var m component
	p := &pretrained{file: b, added: f.Added, special: map[int]bool{}, unknown: -1}
	switch kind.Type {
	case "BPE", "WordPiece":
		if err := json.Unmarshal(f.Model, &m); err != nil {
			return nil, fmt.Errorf("%w: tokenizer: %w", ErrData, err)
		}
		p.index, p.tokens = m.Vocab, make(map[int]string, len(m.Vocab))
		for t, id := range m.Vocab {
			if err := p.token(id, t); err != nil {
				return nil, err
			}
		}
	case "Unigram":
		u, tokens, unknown, err := newUnigram(f.Model)
		if err != nil {
			return nil, err
		}
		p.unigram, p.unknown = u, unknown
		p.index, p.tokens = make(map[string]int, len(tokens)), make(map[int]string, len(tokens))
		for id, t := range tokens {
			if err := p.token(id, t); err != nil {
				return nil, err
			}
			if _, ok := p.index[t]; !ok {
				p.index[t] = id
			}
		}
	default:
		return nil, unsupported("tokenizer model", kind.Type)
	}
	for _, a := range f.Added {
		if a.Content == "" {
			return nil, fmt.Errorf("%w: tokenizer: empty added token", ErrData)
		}
		if a.SingleWord {
			return nil, unsupported("added token for single words", a.Content)
		}
		if err := p.token(a.ID, a.Content); err != nil {
			return nil, err
		}
		if a.Special {
			p.special[a.ID] = true
		}
		if s := strings.ToLower(a.Content); s == "[pad]" || s == "<pad>" || s == "<|pad|>" {
			p.pad = a.ID
		}
	}
	if f.Padding != nil {
		if _, ok := p.tokens[f.Padding.ID]; ok {
			p.pad = f.Padding.ID
		}
	}
	if m.Unknown != nil {
		id, ok := p.index[*m.Unknown]
		if !ok {
			return nil, fmt.Errorf("%w: tokenizer: unknown token %q is not in the vocabulary", ErrData, *m.Unknown)
		}
		p.unknown = id
	}
	var err error
	switch kind.Type {
	case "BPE":
		err = p.bytePairs(m, f.Normalizer, f.PreTokenizer)
	case "Unigram":
		if err = p.unigram.normalizer(f.Normalizer); err == nil {
			err = p.unigram.preTokenizer(f.PreTokenizer)
		}
	default:
		err = p.wordPiece(m, f.Normalizer, f.PreTokenizer)
	}
	if err != nil {
		return nil, err
	}
	return p, p.surround(f.PostProcessor)
}

func (p *pretrained) token(id int, text string) error {
	if old, ok := p.tokens[id]; id < 0 || id > 1<<24 || ok && old != text {
		return fmt.Errorf("%w: tokenizer: token %q has the invalid number %d", ErrData, text, id)
	}
	p.tokens[id], p.size = text, max(p.size, id+1)
	return nil
}

func (p *pretrained) bytePairs(m component, normalizer, pre *component) error {
	if m.Prefix != nil && *m.Prefix != "" || m.Suffix != nil && *m.Suffix != "" && m.ByteFallback || m.IgnoreMerges && m.ByteFallback || m.Dropout != nil && *m.Dropout != 0 {
		return unsupported("option of the model", "BPE")
	}
	if m.Suffix != nil {
		p.suffix = *m.Suffix
	}
	var err error
	p.words = m.IgnoreMerges
	if m.ByteFallback {
		p.spaced, err = newSpaced(normalizer, pre)
	} else {
		err = p.byteLevel(normalizer, pre)
	}
	if err != nil {
		return err
	}
	list := make([][2]string, len(m.Merges))
	for i, raw := range m.Merges {
		var pair []string
		if json.Unmarshal(raw, &pair) != nil { // older files hold "a b"
			var s string
			if err := json.Unmarshal(raw, &s); err != nil {
				return fmt.Errorf("%w: tokenizer: merge %s", ErrData, raw)
			}
			pair = strings.Split(s, " ")
		}
		if len(pair) != 2 {
			return fmt.Errorf("%w: tokenizer: merge %s", ErrData, raw)
		}
		if _, ok := p.index[pair[0]+pair[1]]; !ok {
			return fmt.Errorf("%w: tokenizer: the result of merge %s is not in the vocabulary", ErrData, raw)
		}
		list[i] = [2]string{pair[0], pair[1]}
	}
	p.merges = newMerges(list)
	return nil
}

// byteLevel reads how a text is divided into words.
func (p *pretrained) byteLevel(normalizer, pre *component) error {
	if normalizer != nil && normalizer.Type != "NFC" && (normalizer.Type != "Sequence" || len(normalizer.Normalizers) > 0) {
		if !clipNormalizer(normalizer) {
			return unsupported("normalizer for BPE", normalizer.Type)
		}
		p.fold = true
	}
	p.pieces = pieces
	if pre != nil && pre.Type == "Sequence" && len(pre.PreTokenizers) == 2 {
		first := pre.PreTokenizers[0]
		pre = &pre.PreTokenizers[1]
		switch f, ok := splits[first.Pattern.Regex]; {
		case first.Type == "Digits" && first.Digits && isTrue(pre.UseRegex, true):
			p.pieces = singleDigits
		case first.Type == "Split" && ok && !isTrue(pre.UseRegex, true):
			p.pieces = f
		case first.Type == "Split" && first.Pattern.Regex == clipPattern:
			// The pieces of CLIP are letters, single digits or other characters without
			// spaces; the division of GPT-2 leaves them as they are.
			p.pieces = f
		default:
			return unsupported("splitting for BPE", first.Type+" "+first.Pattern.Regex)
		}
	} else if pre != nil && !isTrue(pre.UseRegex, true) {
		return unsupported("BPE without the splitting of", "GPT-2")
	}
	if pre == nil || pre.Type != "ByteLevel" {
		return unsupported("BPE without", "ByteLevel")
	}
	p.prefixSpace = isTrue(pre.AddPrefixSpace, true)
	return nil
}

func (p *pretrained) wordPiece(m component, normalizer, pre *component) error {
	if p.unknown < 0 {
		return fmt.Errorf("%w: tokenizer: no unknown token", ErrData)
	}
	p.prefix, p.longest = "##", 100
	if m.Prefix != nil {
		p.prefix = *m.Prefix
	}
	if m.Longest != nil {
		p.longest = *m.Longest
	}
	if normalizer != nil {
		if normalizer.Type != "BertNormalizer" {
			return unsupported("normalizer for WordPiece", normalizer.Type)
		}
		p.clean, p.chinese, p.lowercase = isTrue(normalizer.CleanText, true), isTrue(normalizer.ChineseChars, true), isTrue(normalizer.Lowercase, true)
		p.strip = isTrue(normalizer.StripAccents, p.lowercase)
	}
	if pre == nil || pre.Type != "BertPreTokenizer" && pre.Type != "WhitespaceSplit" {
		return unsupported("WordPiece without the splitting of", "BERT")
	}
	p.punctuation = pre.Type == "BertPreTokenizer"
	return nil
}

// surround reads which special tokens stand around a text.
func (p *pretrained) surround(c *component) error {
	if c == nil {
		return nil
	}
	switch c.Type {
	case "ByteLevel": // changes only positions
		return nil
	case "BertProcessing", "RobertaProcessing":
		cls, ok1 := tokenNumber(c.Cls)
		sep, ok2 := tokenNumber(c.Sep)
		if !ok1 || !ok2 {
			return fmt.Errorf("%w: tokenizer: special tokens of %s", ErrData, c.Type)
		}
		p.before, p.after = []int{cls}, []int{sep}
	case "TemplateProcessing":
		text := false
		for _, item := range c.Single {
			if _, ok := item["Sequence"]; ok {
				text = true
				continue
			}
			var s struct {
				ID string `json:"id"`
			}
			if err := json.Unmarshal(item["SpecialToken"], &s); err != nil {
				return fmt.Errorf("%w: tokenizer: template: %w", ErrData, err)
			}
			if text {
				p.after = append(p.after, c.SpecialTokens[s.ID].IDs...)
			} else {
				p.before = append(p.before, c.SpecialTokens[s.ID].IDs...)
			}
		}
	default:
		return unsupported("post-processor", c.Type)
	}
	for _, id := range append(p.before, p.after...) {
		if _, ok := p.tokens[id]; !ok {
			return fmt.Errorf("%w: tokenizer: no special token %d", ErrData, id)
		}
	}
	return nil
}

// tokenNumber reads a pair such as ["[SEP]", 102].
func tokenNumber(v []any) (int, bool) {
	if len(v) != 2 {
		return 0, false
	}
	n, ok := v[1].(float64)
	return int(n), ok
}

// encode returns the numbers of a text with at most limit tokens including the
// special ones around it. Zero as limit means no limit.
func (p *pretrained) encode(text string, limit int) []int {
	ids := p.encodeWith(text, p.added)
	if limit > 0 {
		ids = ids[:min(len(ids), max(limit-len(p.before)-len(p.after), 0))]
	}
	out := append(append(append([]int(nil), p.before...), ids...), p.after...)
	if limit > 0 {
		out = out[:min(len(out), limit)]
	}
	return out
}

// encodeWith looks for the tokens in added and divides everything else.
func (p *pretrained) encodeWith(text string, added []addedToken) []int {
	text = strings.ToValidUTF8(text, "\uFFFD")
	var ids []int
	for start := true; text != ""; start = false {
		// Added tokens are found first, the longest one at every place.
		at, end, found := len(text), len(text), -1
		for i, a := range added {
			k := strings.Index(text, a.Content)
			if k >= 0 && (k < at || k == at && found >= 0 && len(a.Content) > len(added[found].Content)) {
				at, end, found = k, k+len(a.Content), i
			}
		}
		before := text[:at]
		text = text[end:]
		if found >= 0 && added[found].LStrip {
			before = strings.TrimRightFunc(before, unicode.IsSpace)
		}
		if found >= 0 && added[found].RStrip {
			text = strings.TrimLeftFunc(text, unicode.IsSpace)
		}
		if before != "" {
			switch {
			case p.unigram != nil:
				ids = p.encodeUnigram(ids, before, start)
			case p.spaced != nil:
				ids = p.encodeSpaced(ids, before, start)
			case p.merges != nil:
				ids = p.encodeBytes(ids, before)
			default:
				ids = p.encodeWords(ids, before)
			}
		}
		if found >= 0 {
			ids = append(ids, added[found].ID)
		}
	}
	return ids
}

// byteRunes shows every byte as a visible character: printable ones stand for
// themselves, the others start at U+0100. runeBytes is the reverse.
var byteRunes, runeBytes = func() (to [256]string, back map[rune]byte) {
	back = map[rune]byte{}
	next := rune(256)
	for b := range 256 {
		r := rune(b)
		if (b < '!' || b > '~') && (b < 0xA1 || b > 0xAC) && b < 0xAE {
			r = next
			next++
		}
		to[b], back[r] = string(r), byte(b)
	}
	return to, back
}()

func (p *pretrained) encodeBytes(ids []int, text string) []int {
	if p.fold {
		text = strings.ToLower(strings.Join(strings.Fields(text), " "))
		if text == "" {
			return ids
		}
	}
	if p.prefixSpace && text[0] != ' ' {
		text = " " + text
	}
	for _, piece := range p.pieces(text) {
		parts := make([]string, 0, len(piece))
		for _, b := range []byte(piece) {
			if _, ok := p.index[byteRunes[b]]; ok {
				parts = append(parts, byteRunes[b])
			} else if p.unknown >= 0 {
				parts = append(parts, p.tokens[p.unknown])
			}
		}
		if len(parts) > 0 && p.suffix != "" {
			parts[len(parts)-1] += p.suffix
		}
		if p.words {
			if id, ok := p.index[strings.Join(parts, "")]; ok {
				ids = append(ids, id)
				continue
			}
		}
		for _, t := range p.merges.apply(parts) {
			ids = append(ids, p.index[t])
		}
	}
	return ids
}

//go:embed accents.txt
var accentFile string

// accents maps characters to what is left of them without accents.
var accents = sync.OnceValue(func() map[rune]string {
	m := map[rune]string{}
	for _, line := range strings.Fields(accentFile) {
		r, n := utf8.DecodeRuneInString(line)
		m[r] = line[n:]
	}
	return m
})

func (p *pretrained) encodeWords(ids []int, text string) []int {
	var b strings.Builder
	for _, r := range text {
		if p.clean {
			switch {
			case r == '\t' || r == '\n' || r == '\r' || unicode.Is(unicode.Zs, r):
				r = ' '
			case r == 0 || r == utf8.RuneError || unicode.Is(unicode.C, r):
				continue
			}
		}
		if p.chinese && isChinese(r) {
			b.WriteRune(' ')
			p.normalize(&b, r)
			b.WriteRune(' ')
			continue
		}
		p.normalize(&b, r)
	}
	for _, word := range strings.Fields(b.String()) {
		if !p.punctuation {
			ids = p.encodeWord(ids, []rune(word))
			continue
		}
		rs, start := []rune(word), 0
		for i, r := range rs {
			if r < 128 && unicode.IsGraphic(r) && isOther(r) || unicode.IsPunct(r) {
				ids = p.encodeWord(p.encodeWord(ids, rs[start:i]), rs[i:i+1])
				start = i + 1
			}
		}
		ids = p.encodeWord(ids, rs[start:])
	}
	return ids
}

// normalize writes a character without accents and in lower case, as set.
func (p *pretrained) normalize(b *strings.Builder, r rune) {
	s := string(r)
	if p.strip {
		if unicode.Is(unicode.Mn, r) {
			return
		}
		if to, ok := accents()[r]; ok {
			s = to
		} else if r >= 0xAC00 && r <= 0xD7A3 { // Korean syllables consist of letters
			r -= 0xAC00
			s = string([]rune{0x1100 + r/588, 0x1161 + r%588/28})
			if r%28 != 0 {
				s += string(0x11A7 + r%28)
			}
		}
	}
	if p.lowercase {
		if s == "İ" { // the only letter that becomes two
			s = "i̇"
		}
		s = strings.Map(unicode.ToLower, s)
	}
	b.WriteString(s)
}

func isChinese(r rune) bool {
	return r >= 0x4E00 && r <= 0x9FFF || r >= 0x3400 && r <= 0x4DBF || r >= 0x20000 && r <= 0x2A6DF ||
		r >= 0x2A700 && r <= 0x2CEAF || r >= 0xF900 && r <= 0xFAFF || r >= 0x2F800 && r <= 0x2FA1F
}

// encodeWord divides a word into the longest known parts, from the left.
func (p *pretrained) encodeWord(ids []int, word []rune) []int {
	if len(word) == 0 {
		return ids
	}
	if len(word) > p.longest {
		return append(ids, p.unknown)
	}
	n := len(ids)
	for start := 0; start < len(word); {
		end, prefix := len(word), ""
		if start > 0 {
			prefix = p.prefix
		}
		for ; end > start; end-- {
			if id, ok := p.index[prefix+string(word[start:end])]; ok {
				ids = append(ids, id)
				break
			}
		}
		if end == start {
			return append(ids[:n], p.unknown)
		}
		start = end
	}
	return ids
}

// decode leaves out the special tokens.
func (p *pretrained) decode(ids []int) string {
	var b strings.Builder
	var raw []byte
	flush := func() {
		b.WriteString(strings.ToValidUTF8(string(raw), "\uFFFD"))
		raw = raw[:0]
	}
	for _, id := range ids {
		t, ok := p.tokens[id]
		switch {
		case !ok:
			flush()
			b.WriteString("\uFFFD")
		case p.special[id]:
		case p.unigram != nil:
			t = strings.ReplaceAll(t, p.unigram.marker, " ")
			if b.Len() == 0 {
				t = strings.TrimPrefix(t, " ")
			}
			b.WriteString(t)
		case p.spaced != nil:
			c := p.bytes(id)
			if b.Len() == 0 && len(raw) == 0 && p.spaced.starts() {
				c = bytes.TrimPrefix(c, []byte(" "))
			}
			raw = append(raw, c...)
		case p.merges != nil:
			raw = append(raw, p.bytes(id)...)
		case strings.HasPrefix(t, p.prefix):
			b.WriteString(t[len(p.prefix):])
		default:
			if b.Len() > 0 {
				b.WriteString(" ")
			}
			b.WriteString(t)
		}
	}
	flush()
	return b.String()
}

// bytes returns what a token stands for. Not every token is valid text on its own.
func (p *pretrained) bytes(id int) (raw []byte) {
	t := p.tokens[id]
	if p.special[id] {
		return nil
	}
	switch {
	case p.unigram != nil:
		return []byte(strings.ReplaceAll(t, p.unigram.marker, " "))
	case p.spaced != nil:
		if b, ok := byteToken(t); ok {
			return []byte{b}
		}
		return []byte(strings.ReplaceAll(t, spaceMark, " "))
	case p.merges != nil:
		end := p.suffix != "" && strings.HasSuffix(t, p.suffix)
		if end {
			t = strings.TrimSuffix(t, p.suffix)
		}
		defer func() {
			if end {
				raw = append(raw, ' ')
			}
		}()
		for _, r := range t {
			if c, ok := runeBytes[r]; ok {
				raw = append(raw, c)
			} else {
				raw = utf8.AppendRune(raw, r)
			}
		}
		return raw
	}
	return []byte(t)
}
