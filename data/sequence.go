package data

import (
	"encoding/json"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"
	"strings"
	"unicode"

	"github.com/breskos/gopher-deep/tensor"
)

type windows struct {
	series       *tensor.Tensor
	steps, ahead int
	columns      []int
}

// Windows turns a time series [time, values] into samples for forecasting. A
// sample consists of steps consecutive rows; its targets are the given columns
// ahead rows after the last one. Without columns, all of them are targets.
//
// Samples overlap, so use Cut instead of Split to separate validation data.
func Windows(series *tensor.Tensor, steps, ahead int, columns ...int) (Dataset, error) {
	if series == nil || series.Dims() != 2 {
		return nil, fmt.Errorf("%w: a time series needs the shape [time, values]", ErrData)
	}
	if steps < 1 || ahead < 1 || steps > series.Dim(0)-ahead {
		return nil, fmt.Errorf("%w: windows of %d steps, %d ahead, do not fit into %d rows", ErrData, steps, ahead, series.Dim(0))
	}
	if len(columns) == 0 {
		for c := range series.Dim(1) {
			columns = append(columns, c)
		}
	}
	for _, c := range columns {
		if c < 0 || c >= series.Dim(1) {
			return nil, fmt.Errorf("%w: no column %d of %d", ErrData, c, series.Dim(1))
		}
	}
	return &windows{series: series, steps: steps, ahead: ahead, columns: slices.Clone(columns)}, nil
}

func (w *windows) Len() int { return w.series.Dim(0) - w.steps - w.ahead + 1 }

func (w *windows) Batch(indices []int) (Batch, error) {
	values := w.series.Dim(1)
	x, err := tensor.New(len(indices), w.steps, values)
	if err != nil {
		return Batch{}, fmt.Errorf("data: batch: %w", err)
	}
	y, err := tensor.New(len(indices), len(w.columns))
	if err != nil {
		return Batch{}, fmt.Errorf("data: batch: %w", err)
	}
	size := w.steps * values
	for k, i := range indices {
		if i < 0 || i >= w.Len() {
			return Batch{}, fmt.Errorf("%w: no sample %d of %d", ErrData, i, w.Len())
		}
		copy(x.Data()[k*size:(k+1)*size], w.series.Data()[i*values:])
		target := w.series.Data()[(i+w.steps+w.ahead-1)*values:]
		for j, c := range w.columns {
			y.Data()[k*len(w.columns)+j] = target[c]
		}
	}
	return Batch{X: x, Y: y}, nil
}

// Cut divides a data set without changing the order: the last samples form the
// second part. Use it for time series, where the validation data must be later
// than the training data. ratio is the share of the second part; both parts
// get at least one sample.
func Cut(set Dataset, ratio float64) (first, second Dataset, err error) {
	if set == nil {
		return nil, nil, errNoSet
	}
	n := set.Len()
	if n < 2 || !(ratio > 0 && ratio < 1) {
		return nil, nil, fmt.Errorf("%w: cannot cut %d samples with ratio %v", ErrData, n, ratio)
	}
	order := make([]int, n)
	for i := range order {
		order[i] = i
	}
	k := n - min(max(int(ratio*float64(n)+0.5), 1), n-1)
	return &subset{set: set, indices: order[:k]}, &subset{set: set, indices: order[k:]}, nil
}

// Numbers of the tokens that every vocabulary contains.
const (
	PadToken     = 0 // fills up short texts
	UnknownToken = 1 // stands for everything that is not in the vocabulary
)

// Tokenizer divides a text into tokens.
type Tokenizer string

const (
	// Characters makes every character a token.
	Characters Tokenizer = "characters"
	// Words makes every word, in lower case, and every punctuation mark a token.
	Words Tokenizer = "words"
	// Subwords learns the most frequent groups of characters from the texts, known
	// as byte pair encoding. Frequent words become one token, rare ones several,
	// so few tokens are unknown and Decode gives back the exact text. Language
	// models work best with it.
	Subwords Tokenizer = "subwords"
)

func (t Tokenizer) split(text string) ([]string, error) {
	switch t {
	case Subwords:
		return pieces(text), nil
	case Characters:
		return strings.Split(text, ""), nil
	case Words:
		var out []string
		word := -1 // start of the current word
		text = strings.ToLower(text)
		for i, r := range text {
			if unicode.IsLetter(r) || unicode.IsDigit(r) || unicode.IsMark(r) {
				if word < 0 {
					word = i
				}
				continue
			}
			if word >= 0 {
				out = append(out, text[word:i])
				word = -1
			}
			if !unicode.IsSpace(r) {
				out = append(out, string(r))
			}
		}
		if word >= 0 {
			out = append(out, text[word:])
		}
		return out, nil
	}
	return nil, fmt.Errorf("%w: unknown tokenizer %q", ErrData, string(t))
}

// Vocabulary assigns numbers to tokens. Store it next to the model as JSON,
// because predictions need the same numbers as training.
type Vocabulary struct {
	tokenizer  Tokenizer
	tokens     []string // the first one has the number 2
	index      map[string]int
	special    int         // how many tokens at the end are special
	merges     *merges     // for Subwords
	pretrained *pretrained // replaces all others
}

// NewVocabulary collects the tokens of the texts, the most frequent first. max
// limits their number, including PadToken and UnknownToken; zero keeps all.
// Subwords needs a limit, for example 2,000 for a small and 30,000 for a large
// collection of texts.
func NewVocabulary(tokenizer Tokenizer, texts []string, max int) (*Vocabulary, error) {
	if max < 0 || max == 1 || max == 2 {
		return nil, fmt.Errorf("%w: a vocabulary needs room for more than %d tokens", ErrData, max)
	}
	if tokenizer == Subwords {
		return newSubwords(texts, max)
	}
	count := map[string]int{}
	for _, text := range texts {
		tokens, err := tokenizer.split(text)
		if err != nil {
			return nil, err
		}
		for _, t := range tokens {
			count[t]++
		}
	}
	tokens := byFrequency(count)
	if max > 0 && len(tokens) > max-2 {
		tokens = tokens[:max-2]
	}
	return vocabulary(tokenizer, tokens)
}

func vocabulary(tokenizer Tokenizer, tokens []string) (*Vocabulary, error) {
	if _, err := tokenizer.split(""); err != nil {
		return nil, err
	}
	v := &Vocabulary{tokenizer: tokenizer, tokens: tokens, index: make(map[string]int, len(tokens))}
	for i, t := range tokens {
		if _, ok := v.index[t]; ok {
			return nil, fmt.Errorf("%w: token %q exists twice", ErrData, t)
		}
		v.index[t] = i + 2
	}
	return v, nil
}

// Len returns the number of tokens, including PadToken and UnknownToken. It is
// the number of entries for nn.Embedding.
func (v *Vocabulary) Len() int {
	if v.pretrained != nil {
		return v.pretrained.size
	}
	return len(v.tokens) + 2
}

// Padding returns the number of the token that fills up short texts: PadToken,
// or that of the model for ReadTokenizer.
func (v *Vocabulary) Padding() int {
	if v.pretrained != nil {
		return v.pretrained.pad
	}
	return PadToken
}

// WithSpecial returns a copy of the vocabulary with additional tokens at the
// end that never come from a text, such as "<start>" and "<end>" for Pairs or
// "<mask>" for MaskedTokens. Token returns their numbers; Decode leaves them out.
func (v *Vocabulary) WithSpecial(names ...string) (*Vocabulary, error) {
	if v.pretrained != nil {
		return nil, fmt.Errorf("%w: a pretrained tokenizer has a fixed set of tokens", ErrData)
	}
	c, err := vocabulary(v.tokenizer, append(slices.Clone(v.tokens), names...))
	if err != nil {
		return nil, err
	}
	c.merges, c.special = v.merges, v.special+len(names)
	return c, nil
}

// Token returns the number of a token.
func (v *Vocabulary) Token(token string) (number int, ok bool) {
	if v.pretrained != nil {
		for _, a := range v.pretrained.added {
			if a.Content == token {
				return a.ID, true
			}
		}
		number, ok = v.pretrained.index[token]
		return number, ok
	}
	number, ok = v.index[token]
	return number, ok
}

// EncodeSpecial turns a text into token numbers and reads special tokens in it, such as
// those that mark the turns of a conversation. Use it only for texts of your own; Encode is
// for texts of others.
func (v *Vocabulary) EncodeSpecial(text string) []int {
	if v.pretrained != nil {
		return v.pretrained.encode(text, 0)
	}
	tokens, _ := v.tokenizer.split(text) // checked when v was created
	out := make([]int, 0, len(tokens))
	add := func(t string) {
		n, ok := v.index[t]
		if !ok || n >= v.Len()-v.special {
			n = UnknownToken
		}
		out = append(out, n)
	}
	for _, t := range tokens {
		if v.merges == nil {
			add(t)
			continue
		}
		for _, part := range v.merges.apply(strings.Split(t, "")) {
			add(part)
		}
	}
	return out
}

// Decode turns token numbers back into a text. Words are separated by spaces;
// PadToken and special tokens are left out and unknown tokens become "�".
func (v *Vocabulary) Decode(tokens []int) string {
	if v.pretrained != nil {
		return v.pretrained.decode(tokens)
	}
	var parts []string
	for _, n := range tokens {
		switch {
		case n == PadToken || n >= v.Len()-v.special && n < v.Len():
		case n >= 2 && n < v.Len():
			parts = append(parts, v.tokens[n-2])
		default:
			parts = append(parts, "\uFFFD")
		}
	}
	if v.tokenizer == Words {
		return strings.Join(parts, " ")
	}
	return strings.Join(parts, "")
}

// Input encodes a text as the input of a network that reads steps tokens.
// Longer texts lose their end. Shorter ones get PadToken in front, so that the
// last step of the network always sees the end of the text.
func (v *Vocabulary) Input(text string, steps int) (*tensor.Tensor, error) {
	x, err := tensor.New(steps)
	if err != nil {
		return nil, err
	}
	v.fill(x.Data(), text)
	return x, nil
}

func (v *Vocabulary) fill(row []float32, text string) {
	if v.pretrained != nil {
		tokens := v.pretrained.encode(text, len(row))
		for i := range row {
			row[i] = float32(v.pretrained.pad)
			if i < len(tokens) {
				row[i] = float32(tokens[i])
			}
		}
		return
	}
	fill(row, v.Encode(text))
}

func fill(row []float32, tokens []int) {
	tokens = tokens[:min(len(tokens), len(row))]
	for i, n := range tokens {
		row[len(row)-len(tokens)+i] = float32(n)
	}
}

// Texts returns a data set for text classification. Every text becomes steps
// tokens, see Input; classes holds one class index per text.
func (v *Vocabulary) Texts(texts []string, classes []int, steps int) (Dataset, error) {
	if len(texts) != len(classes) {
		return nil, fmt.Errorf("%w: %d texts and %d classes", ErrData, len(texts), len(classes))
	}
	x, err := tensor.New(len(texts), steps)
	if err != nil {
		return nil, fmt.Errorf("data: texts: %w", err)
	}
	for i, text := range texts {
		v.fill(x.Data()[i*steps:(i+1)*steps], text)
	}
	return Classification(x, classes)
}

type nextTokens struct {
	tokens        []int
	steps, stride int
}

// NextTokens returns a data set for language models. A sample consists of
// steps consecutive tokens, and the class of every step is the token that
// follows it. Samples start stride tokens apart: with steps, every token is
// read once per epoch, smaller values give more samples that overlap.
func NextTokens(tokens []int, steps, stride int) (Dataset, error) {
	if steps < 1 || stride < 1 || len(tokens) <= steps {
		return nil, fmt.Errorf("%w: samples of %d tokens with stride %d from %d tokens", ErrData, steps, stride, len(tokens))
	}
	return &nextTokens{tokens: tokens, steps: steps, stride: stride}, nil
}

func (n *nextTokens) Len() int { return (len(n.tokens)-n.steps-1)/n.stride + 1 }

func (n *nextTokens) Batch(indices []int) (Batch, error) {
	x, err := tensor.New(len(indices), n.steps)
	if err != nil {
		return Batch{}, fmt.Errorf("data: batch: %w", err)
	}
	b := Batch{X: x, Classes: make([]int, 0, len(indices)*n.steps)}
	for k, i := range indices {
		if i < 0 || i >= n.Len() {
			return Batch{}, fmt.Errorf("%w: no sample %d of %d", ErrData, i, n.Len())
		}
		text := n.tokens[i*n.stride:][:n.steps+1]
		for j, token := range text[:n.steps] {
			x.Data()[k*n.steps+j] = float32(token)
		}
		b.Classes = append(b.Classes, text[1:]...)
	}
	return b, nil
}

type pairs struct {
	source, target           [][]int
	sourceSteps, targetSteps int
	start, end               int
}

type spelled struct {
	Dataset
	classes []int
	per     int
}

// WithTokens returns a data set whose targets are texts of any length, as tokens
// from 1 on, for example of Vocabulary.Encode. It is made for nn.CTC: recordings
// of speech or images of lines with what they say. Shorter texts are filled up
// with -1.
func WithTokens(set Dataset, tokens [][]int) (Dataset, error) {
	if set == nil {
		return nil, errNoSet
	}
	if set.Len() != len(tokens) {
		return nil, fmt.Errorf("%w: %d samples and %d texts", ErrData, set.Len(), len(tokens))
	}
	s := &spelled{Dataset: set, per: 1}
	for _, text := range tokens {
		s.per = max(s.per, len(text))
	}
	s.classes = make([]int, len(tokens)*s.per)
	for i := range s.classes {
		s.classes[i] = -1
	}
	for i, text := range tokens {
		for k, c := range text {
			if c < 1 {
				return nil, fmt.Errorf("%w: text %d has the token %d; 0 stands for nothing", ErrData, i, c)
			}
			s.classes[i*s.per+k] = c
		}
	}
	return s, nil
}

func (s *spelled) Batch(indices []int) (Batch, error) {
	b, err := s.Dataset.Batch(indices)
	if err != nil {
		return Batch{}, err
	}
	b.Classes, b.Y = make([]int, 0, len(indices)*s.per), nil
	for _, i := range indices {
		b.Classes = append(b.Classes, s.classes[i*s.per:(i+1)*s.per]...)
	}
	return b, nil
}

// Pairs returns a data set for networks that turn one sequence of tokens into
// another, such as models.Translator. Every sample holds sourceSteps tokens of
// a source, filled up in front with PadToken, and targetSteps tokens: start and
// then the target, filled up at the end. The classes are the target followed by
// end; the network learns to predict every token from those before it.
//
// start and end are token numbers that do not appear in the texts, see
// Vocabulary.WithSpecial. Sources lose what does not fit; a target that is
// longer than targetSteps-1 tokens is an error.
func Pairs(source, target [][]int, sourceSteps, targetSteps, start, end int) (Dataset, error) {
	if len(source) == 0 || len(source) != len(target) {
		return nil, fmt.Errorf("%w: %d sources and %d targets", ErrData, len(source), len(target))
	}
	if sourceSteps < 1 || targetSteps < 2 {
		return nil, fmt.Errorf("%w: pairs of %d and %d steps", ErrData, sourceSteps, targetSteps)
	}
	for i, t := range target {
		if len(t) > targetSteps-1 {
			return nil, fmt.Errorf("%w: target %d has %d tokens, which do not fit into %d steps with the start", ErrData, i, len(t), targetSteps)
		}
	}
	return &pairs{source: source, target: target, sourceSteps: sourceSteps, targetSteps: targetSteps, start: start, end: end}, nil
}

func (p *pairs) Len() int { return len(p.source) }

func (p *pairs) Batch(indices []int) (Batch, error) {
	steps := p.sourceSteps + p.targetSteps
	x, err := tensor.New(len(indices), steps)
	if err != nil {
		return Batch{}, fmt.Errorf("data: batch: %w", err)
	}
	b := Batch{X: x, Classes: make([]int, 0, len(indices)*p.targetSteps)}
	for k, i := range indices {
		if i < 0 || i >= p.Len() {
			return Batch{}, fmt.Errorf("%w: no sample %d of %d", ErrData, i, p.Len())
		}
		row := x.Data()[k*steps : (k+1)*steps]
		fill(row[:p.sourceSteps], p.source[i])
		row[p.sourceSteps] = float32(p.start)
		for j, t := range p.target[i] {
			row[p.sourceSteps+1+j] = float32(t)
		}
		b.Classes = append(append(b.Classes, p.target[i]...), p.end)
		for len(b.Classes) < (k+1)*p.targetSteps {
			b.Classes = append(b.Classes, -1)
		}
	}
	return b, nil
}

type maskedTokens struct {
	nextTokens
	mask, entries int
	share         float64
	rng           *rand.Rand
}

// MaskedTokens returns a data set for training a network to fill gaps, as BERT
// was trained: it learns the language from texts without labels and can then be
// fine-tuned for a task with few examples. A sample consists of steps
// consecutive tokens. Every time it is read, a random share of them, usually
// 0.15, is hidden behind the token mask, see Vocabulary.WithSpecial; some
// become a random token below entries or stay. The classes are the hidden
// tokens, and only they count for the loss.
//
// A nil rng uses a randomly seeded source.
func MaskedTokens(tokens []int, steps, mask, entries int, share float64, rng *rand.Rand) (Dataset, error) {
	if !(share > 0 && share < 1) || entries < 3 || mask < 0 {
		return nil, fmt.Errorf("%w: a share of %v, mask %d and %d entries", ErrData, share, mask, entries)
	}
	if steps < 1 || len(tokens) < steps {
		return nil, fmt.Errorf("%w: samples of %d tokens from %d tokens", ErrData, steps, len(tokens))
	}
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	return &maskedTokens{nextTokens{tokens, steps, steps}, mask, entries, share, rng}, nil
}

func (m *maskedTokens) Len() int { return len(m.tokens) / m.steps }

func (m *maskedTokens) Batch(indices []int) (Batch, error) {
	x, err := tensor.New(len(indices), m.steps)
	if err != nil {
		return Batch{}, fmt.Errorf("data: batch: %w", err)
	}
	b := Batch{X: x, Classes: make([]int, len(x.Data()))}
	for k, i := range indices {
		if i < 0 || i >= m.Len() {
			return Batch{}, fmt.Errorf("%w: no sample %d of %d", ErrData, i, m.Len())
		}
		sure := m.rng.IntN(m.steps) // at least one token per sample
		for j, token := range m.tokens[i*m.steps : (i+1)*m.steps] {
			at := k*m.steps + j
			b.Classes[at] = -1
			if j == sure || m.rng.Float64() < m.share {
				b.Classes[at] = token
				switch r := m.rng.Float64(); {
				case r < 0.8:
					token = m.mask
				case r < 0.9:
					token = 2 + m.rng.IntN(m.entries-2)
				}
			}
			x.Data()[at] = float32(token)
		}
	}
	return b, nil
}

type vocabularyFile struct {
	Tokenizer Tokenizer       `json:"tokenizer"`
	Tokens    []string        `json:"tokens,omitempty"`
	Special   int             `json:"special,omitempty"`
	Merges    [][2]string     `json:"merges,omitempty"`
	File      json.RawMessage `json:"file,omitempty"`
}

// MarshalJSON writes the tokenizer and all tokens.
func (v *Vocabulary) MarshalJSON() ([]byte, error) {
	if v.pretrained != nil {
		return json.Marshal(vocabularyFile{Tokenizer: v.tokenizer, File: v.pretrained.file})
	}
	if v.index == nil {
		return nil, errors.New("data: empty vocabulary; create it with NewVocabulary")
	}
	f := vocabularyFile{Tokenizer: v.tokenizer, Tokens: v.tokens, Special: v.special}
	if v.merges != nil {
		f.Merges = v.merges.list
	}
	return json.Marshal(f)
}

// UnmarshalJSON reads what MarshalJSON has written.
func (v *Vocabulary) UnmarshalJSON(b []byte) error {
	var f vocabularyFile
	if err := json.Unmarshal(b, &f); err != nil {
		return err
	}
	if f.Tokenizer == pretrainedTokenizer {
		p, err := newPretrained(f.File)
		if err != nil {
			return err
		}
		*v = Vocabulary{tokenizer: f.Tokenizer, pretrained: p}
		return nil
	}
	if f.Special < 0 || f.Special > len(f.Tokens) {
		return fmt.Errorf("%w: %d special tokens of %d", ErrData, f.Special, len(f.Tokens))
	}
	read, err := vocabulary(f.Tokenizer, f.Tokens)
	if err != nil {
		return err
	}
	read.special = f.Special
	if f.Tokenizer == Subwords {
		read.merges = newMerges(f.Merges)
	}
	*v = *read
	return nil
}
