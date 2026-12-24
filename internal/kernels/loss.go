package kernels

import "math"

// logSumExp returns the maximum of a row and log(sum(exp(row - max))), which
// cannot overflow.
func logSumExp[T Float](row []T) (top, rest float64) {
	top = float64(row[0])
	for _, v := range row[1:] {
		top = max(top, float64(v))
	}
	if row, ok := any(row).([]float32); ok {
		return top, math.Log(sumExp32(row, float32(top)))
	}
	var s float64
	for _, v := range row {
		s += math.Exp(float64(v) - top)
	}
	return top, math.Log(s)
}

// Softmax turns every row of n values into probabilities.
func Softmax[T Float](y, x []T, n int) {
	for o := 0; o < len(x); o += n {
		in, out := x[o:o+n], y[o:o+n]
		if in, ok := any(in).([]float32); ok {
			softmax32(any(out).([]float32), in)
			continue
		}
		top := in[0]
		for _, v := range in[1:] {
			top = max(top, v)
		}
		var s float64
		for i, v := range in {
			e := math.Exp(float64(v) - float64(top))
			s += e
			out[i] = T(e)
		}
		inv := T(1 / s)
		for i := range out {
			out[i] *= inv
		}
	}
}

// SoftmaxGrad adds the gradient of Softmax to gx; y is its result.
func SoftmaxGrad[T Float](gx, gy, y []T, n int) {
	for o := 0; o < len(gy); o += n {
		var s float64
		for i, g := range gy[o : o+n] {
			s += float64(g) * float64(y[o+i])
		}
		for i, g := range gy[o : o+n] {
			gx[o+i] += y[o+i] * (g - T(s))
		}
	}
}

// LogSoftmax computes the logarithm of Softmax without losing small
// probabilities.
func LogSoftmax[T Float](y, x []T, n int) {
	for o := 0; o < len(x); o += n {
		top, rest := logSumExp(x[o : o+n])
		for i, v := range x[o : o+n] {
			y[o+i] = T(float64(v) - top - rest)
		}
	}
}

// LogSoftmaxGrad adds the gradient of LogSoftmax to gx; y is its result.
func LogSoftmaxGrad[T Float](gx, gy, y []T, n int) {
	for o := 0; o < len(gy); o += n {
		Axpy(1, gy[o:o+n], gx[o:o+n])
		addExp(gx[o:o+n], -float64(Sum(gy[o:o+n])), y[o:o+n], 0)
	}
}

// CrossEntropy returns the mean negative log-likelihood of the classes, given
// rows of n raw values (logits). Rows with a negative class are ignored. It
// returns 0 if all rows are ignored.
func CrossEntropy[T Float](x []T, classes []int, n int) float64 {
	var total float64
	count := 0
	for r, c := range classes {
		if c < 0 {
			continue
		}
		row := x[r*n : (r+1)*n]
		top, rest := logSumExp(row)
		total -= float64(row[c]) - top - rest
		count++
	}
	return total / float64(max(count, 1))
}

// CrossEntropyGrad adds g times the gradient of CrossEntropy to gx.
func CrossEntropyGrad[T Float](gx []T, g T, x []T, classes []int, n int) {
	count := 0
	for _, c := range classes {
		if c >= 0 {
			count++
		}
	}
	scale := float64(g) / float64(max(count, 1))
	for r, c := range classes {
		if c < 0 {
			continue
		}
		row := x[r*n : (r+1)*n]
		top, rest := logSumExp(row)
		addExp(gx[r*n:(r+1)*n], scale, row, top+rest)
		gx[r*n+c] -= T(scale)
	}
}

// MSE returns the mean squared difference of x and want.
func MSE[T Float](x, want []T) float64 {
	var s float64
	for i, v := range x {
		d := float64(v) - float64(want[i])
		s += d * d
	}
	return s / float64(len(x))
}

// MSEGrad adds g times the gradient of MSE to gx and its negative to gw. Both
// may be nil.
func MSEGrad[T Float](gx, gw []T, g T, x, want []T) {
	scale := 2 * g / T(len(x))
	for i, v := range x {
		d := scale * (v - want[i])
		if gx != nil {
			gx[i] += d
		}
		if gw != nil {
			gw[i] -= d
		}
	}
}

// SoftCrossEntropy returns the mean over all rows of -sum(want · log(softmax(x)))
// for rows of n raw values. A row of want holds the wanted probabilities; it can
// be scaled to give a row more or less weight.
func SoftCrossEntropy[T Float](x, want []T, n int) float64 {
	var total float64
	for o := 0; o < len(x); o += n {
		top, rest := logSumExp(x[o : o+n])
		for i, w := range want[o : o+n] {
			if w != 0 {
				total -= float64(w) * (float64(x[o+i]) - top - rest)
			}
		}
	}
	return total / float64(len(x)/n)
}

// SoftCrossEntropyGrad adds g times the gradient of SoftCrossEntropy to gx.
func SoftCrossEntropyGrad[T Float](gx []T, g T, x, want []T, n int) {
	scale := float64(g) / float64(len(x)/n)
	for o := 0; o < len(x); o += n {
		sum := Sum(want[o : o+n])
		if sum == 0 {
			continue
		}
		top, rest := logSumExp(x[o : o+n])
		addExp(gx[o:o+n], scale*float64(sum), x[o:o+n], top+rest)
		Axpy(T(-scale), want[o:o+n], gx[o:o+n])
	}
}

// BinaryCrossEntropy returns the mean loss of independent yes-or-no answers,
// given raw values x and wanted probabilities.
func BinaryCrossEntropy[T Float](x, want []T) float64 {
	var s float64
	for i, v := range x {
		x, w := float64(v), float64(want[i])
		s += max(x, 0) - x*w + math.Log1p(math.Exp(-math.Abs(x)))
	}
	return s / float64(len(x))
}

// BinaryCrossEntropyGrad adds g times the gradient of BinaryCrossEntropy to gx.
func BinaryCrossEntropyGrad[T Float](gx []T, g T, x, want []T) {
	scale := float64(g) / float64(len(x))
	for i, v := range x {
		gx[i] += T(scale * (1/(1+math.Exp(-float64(v))) - float64(want[i])))
	}
}

// Huber returns the mean of a loss that is half the squared difference up to
// delta and grows linearly beyond.
func Huber[T Float](x, want []T, delta float64) float64 {
	var s float64
	for i, v := range x {
		d := math.Abs(float64(v) - float64(want[i]))
		if d <= delta {
			s += d * d / 2
		} else {
			s += delta * (d - delta/2)
		}
	}
	return s / float64(len(x))
}

// HuberGrad adds g times the gradient of Huber to gx.
func HuberGrad[T Float](gx []T, g T, x, want []T, delta float64) {
	scale := float64(g) / float64(len(x))
	for i, v := range x {
		d := float64(v) - float64(want[i])
		gx[i] += T(scale * min(max(d, -delta), delta))
	}
}
