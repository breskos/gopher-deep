package kernels

import "math"

// The normal distribution is slow to compute, and GELU needs it for every
// value. A table with cubic interpolation is exact enough for float32: its
// error is below 3e-9.
const (
	normalLimit = 8  // beyond, the distribution is 0 or 1
	normalSteps = 32 // entries per unit
)

// normalTable holds the distribution and its density at every entry.
var normalTable = func() (t [2*normalLimit*normalSteps + 2][2]float64) {
	for i := range t {
		x := float64(i)/normalSteps - normalLimit
		t[i] = [2]float64{normal(x), density(x)}
	}
	return t
}()

// density returns the density of the normal distribution.
func density(x float64) float64 { return math.Exp(-x*x/2) / math.Sqrt(2*math.Pi) }

// hermite interpolates between a and b with the slopes da and db per entry.
func hermite(a, b, da, db, s float64) float64 {
	d := b - a
	return a + s*(da+s*(3*d-2*da-db+s*(da+db-2*d)))
}

func gelu32(y, x []float32) {
	y = y[:len(x)]
	for i, v := range x {
		p := (float64(v) + normalLimit) * normalSteps
		if !(p >= 0 && p < 2*normalLimit*normalSteps) { // also NaN
			y[i] = float32(float64(v) * normal(float64(v)))
			continue
		}
		k := int(p)
		a, b := &normalTable[k], &normalTable[k+1]
		y[i] = float32(float64(v) * hermite(a[0], b[0], a[1]/normalSteps, b[1]/normalSteps, p-float64(k)))
	}
}

func gelu32Grad(gx, gy, x []float32) {
	gx, x = gx[:len(gy)], x[:len(gy)]
	for i, g := range gy {
		v := float64(x[i])
		p := (v + normalLimit) * normalSteps
		if !(p >= 0 && p < 2*normalLimit*normalSteps) {
			if v != v || v > 0 {
				gx[i] += g * float32(normal(v))
			}
			continue
		}
		k := int(p)
		s := p - float64(k)
		a, b := &normalTable[k], &normalTable[k+1]
		// The slope of the density at x is -x times the density.
		at := float64(k)/normalSteps - normalLimit
		d := hermite(a[1], b[1], -at*a[1]/normalSteps, -(at+1.0/normalSteps)*b[1]/normalSteps, s)
		gx[i] += g * float32(hermite(a[0], b[0], a[1]/normalSteps, b[1]/normalSteps, s)+v*d)
	}
}

// erf32 computes the error function with the same table.
func erf32(y, x []float32) {
	y = y[:len(x)]
	for i, v := range x {
		x := float64(v)
		p := (x*math.Sqrt2 + normalLimit) * normalSteps
		switch {
		case x > -0.1 && x < 0.1: // the difference below would lose digits
			z := x * x
			y[i] = float32(2 / math.SqrtPi * x * (1 - z*(1.0/3-z*(1.0/10-z/42))))
		case p >= 0 && p < 2*normalLimit*normalSteps:
			k := int(p)
			a, b := &normalTable[k], &normalTable[k+1]
			y[i] = float32(2*hermite(a[0], b[0], a[1]/normalSteps, b[1]/normalSteps, p-float64(k)) - 1)
		default: // also NaN
			y[i] = float32(math.Erf(x))
		}
	}
}
