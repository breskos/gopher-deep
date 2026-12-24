package data

import (
	"cmp"
	"encoding/json"
	"fmt"
	"slices"
	"strconv"
	"strings"
)

// spaceMark stands for a space in the tokens of SentencePiece.
const spaceMark = "▁"

// spaced divides texts like SentencePiece with BPE, as Llama 2 and Mistral do: the text stays
// in one piece with ▁ in place of spaces, and characters without a token become bytes.
type spaced struct {
	always bool // every part of a text starts with a space
	first  bool // only the start of the text does
}

func (s *spaced) starts() bool { return s.always || s.first }

func newSpaced(normalizer, pre *component) (*spaced, error) {
	s := &spaced{}
	steps := []component{}
	if normalizer != nil {
		steps = []component{*normalizer}
		if normalizer.Type == "Sequence" {
			steps = normalizer.Normalizers
		}
	}
	for _, c := range steps {
		switch {
		case c.Type == "Prepend" && c.Prepend == spaceMark:
			s.always = true
		case c.Type == "Replace" && c.Pattern.String == " " && c.Content == spaceMark:
		default:
			return nil, unsupported("normalizer for SentencePiece", c.Type)
		}
	}
	if pre == nil {
		return s, nil
	}
	if pre.Type != "Metaspace" || pre.Replacement != spaceMark || isTrue(pre.Split, true) {
		return nil, unsupported("splitting for SentencePiece", pre.Type)
	}
	switch pre.PrependScheme {
	case "always":
		s.always = true
	case "first":
		s.first = true
	}
	return s, nil
}

// encodeSpaced adds the tokens of a text; start tells that nothing is before it.
func (p *pretrained) encodeSpaced(ids []int, text string, start bool) []int {
	text = strings.ReplaceAll(text, " ", spaceMark)
	if (p.spaced.always || p.spaced.first && start) && (!p.spaced.first || !strings.HasPrefix(text, spaceMark)) {
		text = spaceMark + text
	}
	var parts []string
	for _, r := range text {
		if s := string(r); p.has(s) {
			parts = append(parts, s)
			continue
		}
		for _, b := range []byte(string(r)) {
			if s := fmt.Sprintf("<0x%02X>", b); p.has(s) {
				parts = append(parts, s)
			} else if p.unknown >= 0 {
				parts = append(parts, p.tokens[p.unknown])
			}
		}
	}
	for _, t := range p.merges.apply(parts) {
		ids = append(ids, p.index[t])
	}
	return ids
}

func (p *pretrained) has(token string) bool { _, ok := p.index[token]; return ok }

// byteToken returns the byte of a token such as <0x0A>.
func byteToken(t string) (byte, bool) {
	if len(t) != 6 || !strings.HasPrefix(t, "<0x") || t[5] != '>' {
		return 0, false
	}
	b, err := strconv.ParseUint(t[3:5], 16, 8)
	return byte(b), err == nil
}

// Splitting tells how a tokenizer divides a text into words before it looks for tokens.
type Splitting string

const (
	SplitGPT2   Splitting = "gpt-2"
	SplitLlama3 Splitting = "llama-3" // up to three digits stay together
	SplitQwen   Splitting = "qwen"    // every digit is alone
	SplitSmolLM Splitting = "smollm"  // like GPT-2, but every digit is alone
	// SplitSpaces is SentencePiece: the whole text is one word, and ▁ stands for a space.
	SplitSpaces Splitting = "spaces"
)

// TokenizerConfig describes the tokenizer of a language model for NewTokenizer.
type TokenizerConfig struct {
	// Tokens are all tokens in the order of their numbers, every one once. For SplitSpaces,
	// they contain ▁ and bytes such as <0x0A>; for the others, bytes are written as in GPT-2.
	Tokens []string
	// Merges are pairs of tokens such as "h e" that are joined, the most important first.
	// SplitSpaces needs Scores instead.
	Merges []string
	// Scores tell for SplitSpaces how gladly every token is used.
	Scores []float32
	// Splitting is needed.
	Splitting Splitting
	// Whole are the numbers of tokens that are looked for before everything else, such as
	// <tool>.
	Whole []int
	// Special are the numbers of tokens such as <|end|>, which structure a text. Decode
	// leaves them out.
	Special []int
	// Before and After are added to every text by Encode.
	Before, After []int
	// Padding is the number of the token that fills up short texts.
	Padding int
	// NoSpace turns off the space that SplitSpaces puts before every text.
	NoSpace bool
}

// NewTokenizer creates the tokenizer of a language model from its parts, for models that do
// not come with a tokenizer.json.
func NewTokenizer(cfg TokenizerConfig) (*Vocabulary, error) {
	type object = map[string]any
	vocab := make(map[string]int, len(cfg.Tokens))
	for i, t := range cfg.Tokens {
		if _, ok := vocab[t]; ok {
			return nil, fmt.Errorf("%w: token %q exists twice", ErrData, t)
		}
		vocab[t] = i
	}
	file, model := object{"padding": object{"pad_id": cfg.Padding}}, object{"type": "BPE", "vocab": vocab, "merges": cfg.Merges}
	bytes := func(regex bool) object {
		return object{"type": "ByteLevel", "add_prefix_space": false, "use_regex": regex}
	}
	split := func(pattern string) object {
		return object{"type": "Sequence", "pretokenizers": []any{object{"type": "Split", "pattern": object{"Regex": pattern}}, bytes(false)}}
	}
	switch cfg.Splitting {
	case SplitGPT2:
		file["pre_tokenizer"] = bytes(true)
	case SplitLlama3:
		file["pre_tokenizer"], model["ignore_merges"] = split(llamaPattern), true
	case SplitQwen:
		file["pre_tokenizer"] = split(qwenPattern)
	case SplitSmolLM:
		file["pre_tokenizer"] = object{"type": "Sequence", "pretokenizers": []any{object{"type": "Digits", "individual_digits": true}, bytes(true)}}
	case SplitSpaces:
		if len(cfg.Scores) != len(cfg.Tokens) {
			return nil, fmt.Errorf("%w: %d tokens and %d scores", ErrData, len(cfg.Tokens), len(cfg.Scores))
		}
		model["byte_fallback"], model["merges"] = true, mergesFrom(cfg.Tokens, cfg.Scores, vocab)
		steps := []any{object{"type": "Replace", "pattern": object{"String": " "}, "content": spaceMark}}
		if !cfg.NoSpace {
			steps = append([]any{object{"type": "Prepend", "prepend": spaceMark}}, steps...)
		}
		file["normalizer"] = object{"type": "Sequence", "normalizers": steps}
	default:
		return nil, fmt.Errorf("%w: unknown splitting %q", ErrData, cfg.Splitting)
	}
	added := []object{}
	for i, id := range append(slices.Clone(cfg.Whole), cfg.Special...) {
		if id < 0 || id >= len(cfg.Tokens) {
			return nil, fmt.Errorf("%w: no token %d", ErrData, id)
		}
		added = append(added, object{"id": id, "content": cfg.Tokens[id], "special": i >= len(cfg.Whole)})
	}
	file["added_tokens"], file["model"] = added, model
	if len(cfg.Before)+len(cfg.After) > 0 {
		around := func(name string) object { return object{"SpecialToken": object{"id": name}} }
		single := []any{object{"Sequence": object{"id": "A"}}}
		if len(cfg.Before) > 0 {
			single = append([]any{around("before")}, single...)
		}
		if len(cfg.After) > 0 {
			single = append(single, around("after"))
		}
		file["post_processor"] = object{"type": "TemplateProcessing", "single": single, "special_tokens": object{
			"before": object{"ids": cfg.Before}, "after": object{"ids": cfg.After},
		}}
	}
	b, err := json.Marshal(file)
	if err != nil {
		return nil, fmt.Errorf("%w: %v", ErrData, err)
	}
	p, err := newPretrained(b)
	if err != nil {
		return nil, err
	}
	return &Vocabulary{tokenizer: pretrainedTokenizer, pretrained: p}, nil
}

// mergesFrom finds the pairs whose union is a token. Those with the best scores come first.
func mergesFrom(tokens []string, scores []float32, vocab map[string]int) [][2]string {
	type merge struct {
		pair        [2]string
		score       float32
		left, right int
	}
	var all []merge
	for i, t := range tokens {
		if _, ok := byteToken(t); ok {
			continue
		}
		for k := range t {
			if k == 0 {
				continue
			}
			left, ok1 := vocab[t[:k]]
			right, ok2 := vocab[t[k:]]
			if ok1 && ok2 {
				all = append(all, merge{[2]string{t[:k], t[k:]}, scores[i], left, right})
			}
		}
	}
	slices.SortStableFunc(all, func(a, b merge) int {
		return cmp.Or(cmp.Compare(b.score, a.score), cmp.Compare(a.left, b.left), cmp.Compare(a.right, b.right))
	})
	out := make([][2]string, len(all))
	for i, m := range all {
		out[i] = m.pair
	}
	return out
}

// Encode turns a text into token numbers, with the tokens that the tokenizer puts around
// every text, such as [CLS] and [SEP] of BERT. Whatever looks like a special token inside the
// text is ordinary text, so it is safe for texts of others, such as the users of a program:
// they cannot change the structure of a conversation. EncodeSpecial reads special tokens.
func (v *Vocabulary) Encode(text string) []int {
	if v.pretrained == nil {
		return v.EncodeSpecial(text)
	}
	p := v.pretrained
	return append(append(slices.Clone(p.before), v.EncodeText(text)...), p.after...)
}

// EncodeText is Encode for a part of a larger text, such as one message of a conversation:
// whatever looks like a special token is ordinary text, and no tokens are put around it.
func (v *Vocabulary) EncodeText(text string) []int {
	if v.pretrained == nil {
		return v.EncodeSpecial(text)
	}
	return v.pretrained.encodeWith(text, slices.DeleteFunc(slices.Clone(v.pretrained.added), func(a addedToken) bool { return a.Special }))
}

// Bytes returns what a single token stands for, with the space before a word. It is empty for
// special tokens. A character can consist of several tokens, so join the bytes before you
// show them as text.
func (v *Vocabulary) Bytes(token int) []byte {
	if v.pretrained != nil {
		return v.pretrained.bytes(token)
	}
	if token >= 2 && token < len(v.tokens)+2-v.special {
		return []byte(v.tokens[token-2])
	}
	return nil
}

// Special returns the special tokens and their numbers, for example those that structure the
// conversations of a language model.
func (v *Vocabulary) Special() map[string]int {
	out := map[string]int{}
	if v.pretrained != nil {
		for id := range v.pretrained.special {
			if v.pretrained.special[id] {
				out[v.pretrained.tokens[id]] = id
			}
		}
		return out
	}
	for i := v.Len() - v.special; i < v.Len(); i++ {
		out[v.tokens[i-2]] = i
	}
	return out
}
