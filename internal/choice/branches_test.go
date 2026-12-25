package choice

import (
	"math"
	"math/rand/v2"
	"testing"
)

// highest is a source whose numbers are always the largest.
type highest struct{}

func (highest) Uint64() uint64 { return math.MaxUint64 }

// A token that the helper could not have drawn, with p and q the same.
func TestAcceptOfAnImpossibleToken(t *testing.T) {
	c := &Chooser{Rand: rand.New(rand.NewPCG(1, 1))}
	p := []Probability{{1, 0.25}, {2, 0.75}}
	token, ok := c.Accept(5, p, p)
	if ok || token != 1 && token != 2 {
		t.Errorf("token %d, accepted %v", token, ok)
	}
}

// Weights that sum to less than they should still give the likeliest token.
func TestDrawAfterRounding(t *testing.T) {
	c := &Chooser{Rand: rand.New(highest{})}
	if got := c.draw([]option{{1, 0.2}, {2, 0.5}, {3, 0.1}}, 1); got != 2 {
		t.Errorf("drew %d", got)
	}
}
