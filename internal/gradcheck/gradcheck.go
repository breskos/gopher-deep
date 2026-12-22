// Package gradcheck compares gradients with numerical derivatives. It is used
// by tests only.
package gradcheck

import "math"

// Step is the distance of the central difference. It suits float64.
const Step = 1e-5

// Check changes every value of x a little, calls f and compares the change
// with the gradient. It returns the largest error, relative for derivatives
// above 1 and absolute below. x is restored.
func Check(f func() float64, x, grad []float64) float64 {
	worst := 0.0
	for i, v := range x {
		x[i] = v + Step
		up := f()
		x[i] = v - Step
		down := f()
		x[i] = v
		num := (up - down) / (2 * Step)
		err := math.Abs(num-grad[i]) / max(1, math.Abs(num))
		if math.IsNaN(err) {
			return math.Inf(1)
		}
		worst = max(worst, err)
	}
	return worst
}
