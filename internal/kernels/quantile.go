package kernels

// Pinball returns the mean loss of quantiles. Every row of x holds one value per
// level, and want the target of the row. A level of 0.9 makes targets above the
// value nine times as expensive as targets below it.
func Pinball[T Float](x, want []T, levels []float64) float64 {
	var s float64
	n := len(levels)
	for r, w := range want {
		for i, q := range levels {
			d := float64(w) - float64(x[r*n+i])
			s += max(q*d, (q-1)*d)
		}
	}
	return s / float64(len(x))
}

// PinballGrad adds g times the gradient of Pinball to gx.
func PinballGrad[T Float](gx []T, g T, x, want []T, levels []float64) {
	n := len(levels)
	scale := float64(g) / float64(len(x))
	for r, w := range want {
		for i, q := range levels {
			switch v := x[r*n+i]; {
			case w > v:
				gx[r*n+i] -= T(scale * q)
			case w < v:
				gx[r*n+i] += T(scale * (1 - q))
			}
		}
	}
}
