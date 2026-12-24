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
}

type option struct {
	token  int
	weight float64
}

// Choose draws a token.
func (c *Chooser) Choose(scores []float32) (int, error) {
	c.options = c.options[:0]
	top := math.Inf(-1)
	for i, s := range scores {
		if len(c.Never) == 0 || !slices.Contains(c.Never, i) {
			c.options = append(c.options, option{i, float64(s)})
			top = max(top, float64(s))
		}
	}
	if len(c.options) == 0 || math.IsNaN(top) || math.IsInf(top, 0) {
		return 0, errors.New("no token can be chosen; the scores of the network are not finite or Never excludes all")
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
	r := c.Rand.Float64() * sum
	best := options[0]
	for _, o := range options {
		if r -= o.weight; r < 0 {
			return o.token, nil
		}
		if o.weight > best.weight {
			best = o
		}
	}
	return best.token, nil // only after rounding errors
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
