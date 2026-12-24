package kernels

import "math"

// CTC returns how unlikely it is that rows of n raw values spell the labels,
// as a negative logarithm. Row by row, a network says which label it sees or, with
// class 0, that nothing new begins. Repeated classes count once unless a 0 stands
// between them. All ways to spread the labels over the rows are added up.
//
// If grad is not nil, it receives the gradient of x. The result is infinite if
// there are not enough rows.
func CTC[T Float](grad, x []T, labels []int, n int) float64 {
	steps, places := len(x)/n, 2*len(labels)+1
	label := func(s int) int {
		if s%2 == 0 {
			return 0
		}
		return labels[s/2]
	}
	logs := make([]float64, len(x))
	for t := range steps {
		row := x[t*n : (t+1)*n]
		top, rest := logSumExp(row)
		for i, v := range row {
			logs[t*n+i] = float64(v) - top - rest
		}
	}
	// skips reports whether the 0 before place s can be left out.
	skips := func(s int) bool { return s >= 2 && s%2 == 1 && labels[s/2] != labels[s/2-1] }

	// ahead[t, s] is the probability of all ways to be at place s in row t.
	none := math.Inf(-1)
	ahead := make([]float64, steps*places)
	for t := range steps {
		// Places that can no longer reach the end are left out.
		low, high := max(places-2*(steps-t), 0), min(2*t+2, places)
		row := ahead[t*places : (t+1)*places]
		for s := range row {
			row[s] = none
		}
		for s := low; s < high; s++ {
			var sum float64
			if t == 0 {
				sum = 0
			} else {
				before := ahead[(t-1)*places : t*places]
				sum = before[s]
				if s > 0 {
					sum = addLogs(sum, before[s-1])
				}
				if skips(s) {
					sum = addLogs(sum, before[s-2])
				}
			}
			row[s] = sum + logs[t*n+label(s)]
		}
	}
	if steps == 0 {
		return math.Inf(1)
	}
	total := ahead[steps*places-1]
	if places > 1 {
		total = addLogs(total, ahead[steps*places-2])
	}
	if grad == nil || math.IsInf(total, -1) || math.IsNaN(total) {
		return -total
	}

	// The same from the end. The product tells how often each class is used.
	behind, next := make([]float64, places), make([]float64, places)
	used := make([]float64, n)
	for t := steps - 1; t >= 0; t-- {
		clear(used)
		for s := range next {
			sum := none
			if t == steps-1 {
				if s >= places-2 {
					sum = 0
				}
			} else {
				sum = behind[s] + logs[(t+1)*n+label(s)]
				if s+1 < places {
					sum = addLogs(sum, behind[s+1]+logs[(t+1)*n+label(s+1)])
				}
				if s+2 < places && skips(s+2) {
					sum = addLogs(sum, behind[s+2]+logs[(t+1)*n+label(s+2)])
				}
			}
			next[s] = sum
			if v := ahead[t*places+s] + sum - total; v > -50 {
				used[label(s)] += math.Exp(v)
			}
		}
		behind, next = next, behind
		for i, u := range used {
			grad[t*n+i] = T(math.Exp(logs[t*n+i]) - u)
		}
	}
	return -total
}

// addLogs returns the logarithm of exp(a)+exp(b).
func addLogs(a, b float64) float64 {
	if a < b {
		a, b = b, a
	}
	d := b - a
	if !(d > -40) { // also if both are minus infinity
		return a
	}
	return a + math.Log1p(math.Exp(d))
}
