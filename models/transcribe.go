package models

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// TranscribeConfig controls Transcribe. The zero value takes the most likely
// token of every step.
type TranscribeConfig struct {
	// Beams is the number of beginnings of the text that are followed at the
	// same time. 0 and 1 follow only the most likely token of every step; 8 to
	// 32 find better texts and take longer.
	Beams int
	// Next, if set, tells how likely a token is after the text so far, as a
	// natural logarithm, for example NGram.Score. It helps to decide between
	// spellings that sound the same, and needs Beams.
	Next func(text []int, token int) float64
	// Weight is the influence of Next. Default 0.5.
	Weight float64
}

// Transcribe returns the tokens that a network trained with nn.CTC reads in one
// sample. Turn them into a text with Vocabulary.Decode.
func Transcribe(net *nn.Network, x *tensor.Tensor, cfg TranscribeConfig) ([]int, error) {
	if net == nil {
		return nil, errors.New("models: Transcribe needs a network, not nil")
	}
	out := net.Output()
	if len(out) != 2 || out[1] < 2 {
		return nil, fmt.Errorf("models: Transcribe needs an output [steps, tokens], got %v", out)
	}
	if cfg.Beams < 0 || cfg.Next != nil && cfg.Beams < 2 {
		return nil, fmt.Errorf("models: Next needs at least 2 Beams, got %d", cfg.Beams)
	}
	cfg.Weight = cmp.Or(cfg.Weight, 0.5)
	scores, err := net.Predict(x)
	if err != nil {
		return nil, err
	}
	if cfg.Beams < 2 {
		var l Listener
		var text []int
		for o := 0; o < len(scores); o += out[1] {
			if token, ok := l.Step(scores[o : o+out[1]]); ok {
				text = append(text, token)
			}
		}
		return text, nil
	}
	return search(scores, out[1], cfg), nil
}

// Listener reads the text from the scores of a network, step by step, as they
// come from an nn.Stepper. The zero value is ready.
type Listener struct{ last int }

// Step returns the token that begins with this step, if there is one.
func (l *Listener) Step(scores []float32) (token int, ok bool) {
	if len(scores) == 0 {
		return 0, false
	}
	token = nn.ArgMax(scores)
	ok = token != 0 && token != l.last
	l.last = token
	return token, ok
}

// spelling is a beginning of a text. The same text can end with a pause or with
// its last token; both are likely to a different degree.
type spelling struct {
	text         []int
	pause, token float64 // logarithms
	language     float64 // the sum of Next
}

func (s *spelling) score() float64 { return sumLogs(s.pause, s.token) + s.language }

func sumLogs(a, b float64) float64 {
	if a < b {
		a, b = b, a
	}
	if math.IsInf(b, -1) {
		return a
	}
	return a + math.Log1p(math.Exp(b-a))
}

func search(scores []float32, n int, cfg TranscribeConfig) []int {
	none := math.Inf(-1)
	open := []*spelling{{token: none}}
	logs, order := make([]float64, n), make([]int, n)
	for o := 0; o < len(scores); o += n {
		row := scores[o : o+n]
		top, sum := float64(slices.Max(row)), 0.0
		for _, v := range row {
			sum += math.Exp(float64(v) - top)
		}
		for i, v := range row {
			logs[i], order[i] = float64(v)-top-math.Log(sum), i
		}
		// Unlikely tokens cannot win any more.
		slices.SortStableFunc(order, func(a, b int) int { return cmp.Compare(logs[b], logs[a]) })
		likely := order[:min(n, cfg.Beams)]

		next, known := []*spelling{}, map[string]*spelling{}
		get := func(text []int, language float64) *spelling {
			key := fmt.Sprint(text)
			s, ok := known[key]
			if !ok {
				s = &spelling{text: text, pause: none, token: none, language: language}
				known[key] = s
				next = append(next, s)
			}
			return s
		}
		for _, s := range open {
			same := get(s.text, s.language)
			same.pause = sumLogs(same.pause, sumLogs(s.pause, s.token)+logs[0])
			last := 0
			if len(s.text) > 0 {
				last = s.text[len(s.text)-1]
				same.token = sumLogs(same.token, s.token+logs[last])
			}
			for _, c := range likely {
				if c == 0 {
					continue
				}
				from := sumLogs(s.pause, s.token)
				if c == last {
					from = s.pause // without a pause it is still the same token
				}
				if math.IsInf(from, -1) || logs[c] < -14 {
					continue
				}
				language := s.language
				if cfg.Next != nil {
					// Compared with guessing, so that longer texts are not worse.
					language += cfg.Weight * (cfg.Next(s.text, c) + math.Log(float64(n)))
				}
				longer := get(append(slices.Clone(s.text), c), language)
				longer.token = sumLogs(longer.token, from+logs[c])
			}
		}
		slices.SortStableFunc(next, func(a, b *spelling) int { return cmp.Compare(b.score(), a.score()) })
		open = next[:min(len(next), cfg.Beams)]
	}
	return open[0].text
}

// NGram knows which tokens often follow each other. It is a small model of a
// language that learns in a moment, for TranscribeConfig.Next.
type NGram struct {
	order, entries int
	counts         map[string]map[int]int
	totals         map[string]int
}

// NewNGram counts what follows every group of up to order-1 tokens in the texts.
// entries is the size of the vocabulary. For letters, an order of 4 to 6 is good.
func NewNGram(texts [][]int, order, entries int) (*NGram, error) {
	if order < 1 || order > 20 || entries < 1 {
		return nil, fmt.Errorf("models: NewNGram needs an order from 1 to 20 and at least one entry, got %d and %d", order, entries)
	}
	g := &NGram{order: order, entries: entries, counts: map[string]map[int]int{}, totals: map[string]int{}}
	for _, text := range texts {
		for i, token := range text {
			for from := max(i-order+1, 0); from <= i; from++ {
				key := fmt.Sprint(text[from:i])
				if g.counts[key] == nil {
					g.counts[key] = map[int]int{}
				}
				g.counts[key][token]++
				g.totals[key]++
			}
		}
	}
	return g, nil
}

// Score returns the natural logarithm of the probability of token after text.
// Groups that were never seen fall back to shorter ones.
func (g *NGram) Score(text []int, token int) float64 {
	p := 1 / float64(g.entries)
	for n := 0; n < g.order && n <= len(text); n++ {
		key := fmt.Sprint(text[len(text)-n:])
		total := g.totals[key]
		if total == 0 {
			break
		}
		// The more different tokens follow, the more likely is a new one.
		kinds := float64(len(g.counts[key]))
		p = (float64(g.counts[key][token]) + kinds*p) / (float64(total) + kinds)
	}
	return math.Log(p)
}
