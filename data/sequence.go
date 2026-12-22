package data

import (
	"encoding/json"
	"errors"
	"fmt"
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
)

func (t Tokenizer) split(text string) ([]string, error) {
	switch t {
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
	tokenizer Tokenizer
	tokens    []string
	index     map[string]int
}

// NewVocabulary collects the tokens of the texts, the most frequent first. max
// limits their number, including PadToken and UnknownToken; zero keeps all.
func NewVocabulary(tokenizer Tokenizer, texts []string, max int) (*Vocabulary, error) {
	if max < 0 || max == 1 || max == 2 {
		return nil, fmt.Errorf("%w: a vocabulary needs room for more than %d tokens", ErrData, max)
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
	tokens := make([]string, 0, len(count))
	for t := range count {
		tokens = append(tokens, t)
	}
	slices.SortFunc(tokens, func(a, b string) int {
		if d := count[b] - count[a]; d != 0 {
			return d
		}
		return strings.Compare(a, b)
	})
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
func (v *Vocabulary) Len() int { return len(v.tokens) + 2 }

// Encode turns a text into token numbers.
func (v *Vocabulary) Encode(text string) []int {
	tokens, _ := v.tokenizer.split(text) // checked when v was created
	out := make([]int, len(tokens))
	for i, t := range tokens {
		n, ok := v.index[t]
		if !ok {
			n = UnknownToken
		}
		out[i] = n
	}
	return out
}

// Decode turns token numbers back into a text. Words are separated by spaces;
// PadToken is left out and unknown tokens become "�".
func (v *Vocabulary) Decode(tokens []int) string {
	var parts []string
	for _, n := range tokens {
		switch {
		case n == PadToken:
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
	fill(x.Data(), v.Encode(text))
	return x, nil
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
		fill(x.Data()[i*steps:(i+1)*steps], v.Encode(text))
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

type vocabularyFile struct {
	Tokenizer Tokenizer `json:"tokenizer"`
	Tokens    []string  `json:"tokens"`
}

// MarshalJSON writes the tokenizer and all tokens.
func (v *Vocabulary) MarshalJSON() ([]byte, error) {
	if v.index == nil {
		return nil, errors.New("data: empty vocabulary; create it with NewVocabulary")
	}
	return json.Marshal(vocabularyFile{v.tokenizer, v.tokens})
}

// UnmarshalJSON reads what MarshalJSON has written.
func (v *Vocabulary) UnmarshalJSON(b []byte) error {
	var f vocabularyFile
	if err := json.Unmarshal(b, &f); err != nil {
		return err
	}
	read, err := vocabulary(f.Tokenizer, f.Tokens)
	if err != nil {
		return err
	}
	*v = *read
	return nil
}
