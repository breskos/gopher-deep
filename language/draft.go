package language

import (
	"bytes"
	"context"
	"slices"

	"github.com/breskos/gopher-deep/internal/choice"
)

// guess lets the draft model guess k tokens, which the model checks in one pass. It returns
// the tokens that the model keeps and one more of its own, and has read all but the last.
// scores are those for the next token.
func (s *Session) guess(ctx context.Context, c *choice.Chooser, o Options, scores []float32, recent []int, k int) ([]int, error) {
	known := len(s.tokens)
	before := slices.Clone(scores)
	qs, _, err := s.draft.follow(ctx, s.tokens)
	if err != nil {
		return nil, err
	}
	guesses, chances := make([]int, 0, k), make([][]choice.Probability, k)
	seen := slices.Clone(recent)
	for j := range k {
		q, err := c.Distribution(s.draft.prepare(qs, seen, o))
		if err != nil {
			return nil, err
		}
		chances[j] = slices.Clone(q)
		d := draw(c, chances[j])
		guesses, seen = append(guesses, d), append(seen, d)
		if j < k-1 {
			if qs, err = s.draft.read(ctx, []int{d}, nil); err != nil {
				return nil, err
			}
		}
	}
	after := make([][]float32, 0, k+1)
	after = append(after, before)
	if _, err := s.read(ctx, guesses, func(_ int, scores []float32) { after = append(after, slices.Clone(scores)) }); err != nil {
		return nil, err
	}
	out := make([]int, 0, k+1)
	seen = slices.Clone(recent)
	all := true
	for j, d := range guesses {
		p, err := c.Distribution(s.prepare(after[j], seen, o))
		if err != nil {
			return nil, err
		}
		token, ok := c.Accept(d, p, chances[j])
		out, seen = append(out, token), append(seen, token)
		if !ok {
			all = false
			break
		}
	}
	if all {
		token, err := c.Choose(s.prepare(after[k], seen, o))
		if err != nil {
			return nil, err
		}
		out = append(out, token)
	}
	s.cut(known + len(out) - 1)
	return out, nil
}

// draw draws a token with the given chances.
func draw(c *choice.Chooser, p []choice.Probability) int {
	r := c.Rand.Float64()
	for _, o := range p {
		if r -= o.P; r < 0 {
			return o.Token
		}
	}
	return p[len(p)-1].Token
}

// sameTokens tells whether two models read and write the same tokens.
func sameTokens(a, b *Model) bool {
	if a.words.Len() != b.words.Len() {
		return false
	}
	for i := range a.words.Len() {
		if !bytes.Equal(a.words.Bytes(i), b.words.Bytes(i)) {
			return false
		}
	}
	return true
}
