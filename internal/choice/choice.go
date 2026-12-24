// Package choice draws the next token of a text from the scores of a network.
package choice

import (
	"cmp"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
)

// Chooser holds the settings. Temperature must be positive.
type Chooser struct {
	Temperature float64
	TopK        int     // 0 for all
	TopP        float64 // 0 for all
	Never       []int
	Rand        *rand.Rand
	options     []option
	likely      []option
	dense       []float64 // see Accept
}

type option struct {
	token  int
	weight float64
}

// Choose draws a token.
func (c *Chooser) Choose(scores []float32) (int, error) {
	options, sum, err := c.weigh(scores)
	if err != nil {
		return 0, err
	}
	return c.draw(options, sum), nil
}

// Probability is the chance of a token.
type Probability struct {
	Token int
	P     float64
}

// Distribution returns the tokens that Choose may draw and their probabilities. The list is
// valid until the next call.
func (c *Chooser) Distribution(scores []float32) ([]Probability, error) {
	options, sum, err := c.weigh(scores)
	if err != nil {
		return nil, err
	}
	out := make([]Probability, len(options))
	for i, o := range options {
		out[i] = Probability{o.token, o.weight / sum}
	}
	return out, nil
}

// Accept decides about a token d that a helper has drawn with the probabilities q, where the
// model itself has the probabilities p. It accepts d as often as p allows; otherwise it
// draws a replacement from what p has more than q. Together, the tokens follow p exactly, as
// if the model had drawn them itself.
func (c *Chooser) Accept(d int, p, q []Probability) (token int, accepted bool) {
	pd, qd := find(p, d), find(q, d)
	if qd > 0 && c.Rand.Float64()*qd < pd {
		return d, true
	}
	// q by token, for large vocabularies
	for _, o := range q {
		if o.Token >= len(c.dense) {
			c.dense = append(c.dense, make([]float64, o.Token+1-len(c.dense))...)
		}
		c.dense[o.Token] = o.P
	}
	rest := make([]option, 0, len(p))
	sum := 0.0
	for _, o := range p {
		qo := 0.0
		if o.Token < len(c.dense) {
			qo = c.dense[o.Token]
		}
		if r := o.P - qo; r > 0 {
			rest, sum = append(rest, option{o.Token, r}), sum+r
		}
	}
	for _, o := range q {
		c.dense[o.Token] = 0
	}
	if sum == 0 { // p and q are the same
		for _, o := range p {
			rest, sum = append(rest, option{o.Token, o.P}), sum+o.P
		}
	}
	return c.draw(rest, sum), false
}

// find returns the probability of a token.
func find(p []Probability, token int) float64 {
	for _, o := range p {
		if o.Token == token {
			return o.P
		}
	}
	return 0
}

// draw draws one of the options in proportion to their weights.
func (c *Chooser) draw(options []option, sum float64) int {
	r := c.Rand.Float64() * sum
	best := options[0]
	for _, o := range options {
		if r -= o.weight; r < 0 {
			return o.token
		}
		if o.weight > best.weight {
			best = o
		}
	}
	return best.token // only after rounding errors
}

// weigh returns the options that may be drawn and the sum of their weights.
func (c *Chooser) weigh(scores []float32) ([]option, float64, error) {
	c.options = c.options[:0]
	top := math.Inf(-1)
	for i, s := range scores {
		if len(c.Never) == 0 || !slices.Contains(c.Never, i) {
			c.options = append(c.options, option{i, float64(s)})
			top = max(top, float64(s))
		}
	}
	if len(c.options) == 0 || math.IsNaN(top) || math.IsInf(top, 0) {
		return nil, 0, errors.New("no token can be chosen; the scores of the network are not finite or Never excludes all")
	}
	var sum float64
	for i, o := range c.options {
		w := math.Exp((o.weight - top) / c.Temperature)
		c.options[i].weight, sum = w, sum+w
	}
	options := c.options
	if c.TopK > 0 || c.TopP > 0 {
		options, sum = c.limit(sum)
	}
	return options, sum, nil
}

// limit returns the likely options, the best first, and the sum of their weights.
func (c *Chooser) limit(sum float64) ([]option, float64) {
	limit := c.TopP * sum
	// Sorting a large vocabulary takes long. The options with more than a thousandth of the
	// largest weight are nearly always enough.
	options, some := c.likely[:0], 0.0
	for _, o := range c.options {
		if o.weight > 1e-3 {
			options, some = append(options, o), some+o.weight
		}
	}
	c.likely = options
	if !(c.TopK > 0 && len(options) >= c.TopK || limit > 0 && some > limit*(1+1e-9)) {
		options = c.options
	}
	slices.SortStableFunc(options, func(a, b option) int { return cmp.Compare(b.weight, a.weight) })
	if c.TopK > 0 {
		options = options[:min(c.TopK, len(options))]
	}
	reached := 0.0
	for i, o := range options {
		if reached += o.weight; limit > 0 && reached >= limit {
			options = options[:i+1]
			break
		}
	}
	return options, reached
}
