package device

import (
	"errors"
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Reference is a device that computes in plain Go. It is slow and meant for
// tests.
type Reference struct {
	// Least is the result of Worth.
	Least int64
	// Limit is the largest number of values of one Memory; zero means no limit.
	Limit int
	// Calls counts the runs of every kernel.
	Calls [Kernels]int
}

type values []float32

func (v values) Len() int { return len(v) }

// Name returns "reference".
func (r *Reference) Name() string { return "reference" }

// Worth returns Least.
func (r *Reference) Worth() int64 { return r.Least }

// Alloc returns memory full of NaN, so that tests notice if it is used before
// something was written.
func (r *Reference) Alloc(n int) (Memory, error) {
	if r.Limit > 0 && n > r.Limit {
		return nil, fmt.Errorf("%w: %d values", ErrMemory, n)
	}
	m := make(values, n)
	for i := range m {
		m[i] = float32(math.NaN())
	}
	return m, nil
}

// Write copies values to the device.
func (r *Reference) Write(m Memory, x []float32) error { copy(m.(values), x); return nil }

// Read copies values from the device.
func (r *Reference) Read(x [][]float32, m []Memory) error {
	for i := range x {
		copy(x[i], m[i].(values))
	}
	return nil
}

// put writes v or adds it.
func put(y []float32, i, add int, v float64) {
	if add != 0 {
		v += float64(y[i])
	}
	y[i] = float32(v)
}

// Run computes a kernel.
func (r *Reference) Run(c Call) error {
	if c.Kernel < 0 || c.Kernel >= Kernels {
		return errors.New("device: unknown kernel")
	}
	r.Calls[c.Kernel]++
	m := make([]values, 6)
	for i, v := range c.Memory {
		if v != nil {
			m[i] = v.(values)
		}
	}
	y, a, b, d, n, f := m[0], m[1], m[2], m[3], c.Ints, c.Floats
	switch c.Kernel {
	case MatMul:
		matMul(y, a, b, n)
	case Conv, ConvBack, ConvWeights:
		conv(c.Kernel, y, a, b, d, n)
	case Unary:
		for i, v := range a {
			put(y, i, n[1], function(n[0], float64(v), f))
		}
	case UnaryBack:
		for i, g := range a {
			put(y, i, n[1], float64(g)*slope(n[0], float64(b[i]), float64(d[i]), f))
		}
	case Binary:
		for i, v := range a {
			put(y, i, n[1], combine(n[0], float64(v), float64(b[i/n[2]%len(b)]))*float64(f[0]))
		}
	case SumOuter:
		for i := range y {
			var s float64
			for k := i; k < len(a); k += len(y) {
				s += float64(a[k])
			}
			put(y, i, n[0], s*float64(f[0]))
		}
	case SumInner:
		size := len(a) / len(y)
		for i := range y {
			put(y, i, n[0], kernels.Sum(a[i*size:(i+1)*size])*float64(f[0]))
		}
	case Spread:
		size := len(y) / len(a)
		for i := range y {
			put(y, i, n[0], float64(a[i/size])*float64(f[0]))
		}
	case Copy:
		copyValues(y, a, n)
	case Softmax:
		softmax(y, a, b, n)
	case SoftmaxBack:
		s := make([]float32, len(y))
		if n[1] != 0 {
			kernels.LogSoftmaxGrad(s, a, b, n[0])
		} else {
			kernels.SoftmaxGrad(s, a, b, n[0])
		}
		for i, v := range s {
			put(y, i, n[2], float64(v))
		}
	case CrossEntropy:
		for i := range y {
			y[i] = float32(kernels.CrossEntropy(a[i*n[0]:(i+1)*n[0]], []int{int(b[i])}, n[0]))
		}
	case CrossEntropyBack:
		s := make([]float32, len(y))
		for i, class := range b {
			o := i * n[0]
			kernels.CrossEntropyGrad(s[o:o+n[0]], f[0], a[o:o+n[0]], []int{int(class)}, n[0])
		}
		for i, v := range s {
			put(y, i, n[1], float64(v))
		}
	case Moments:
		for i := range len(y) / 2 {
			kernels.Moments(y[2*i:2*i+1], y[2*i+1:2*i+2], a[i*n[0]:(i+1)*n[0]], 1, 1, n[0])
		}
	case JoinMoments:
		joinMoments(y, a)
	case Norm:
		for i, v := range a {
			at := i / n[0] % (len(b) / 2)
			z := (float64(v) - float64(b[2*at])) / math.Sqrt(float64(b[2*at+1])+float64(f[0]))
			if d != nil {
				k := i / n[1] % len(d)
				z = z*float64(d[k]) + float64(m[4][k])
			}
			y[i] = float32(z)
		}
	case NormSums:
		moments, gain := d, m[4]
		for i := range len(y) / 2 {
			var sum, dot float64
			for k := i * n[0]; k < (i+1)*n[0]; k++ {
				g := float64(a[k])
				if gain != nil {
					g *= float64(gain[k/n[2]%len(gain)])
				}
				sum += g
				dot += g * normalized(b, moments, k, n[1], f[0])
			}
			y[2*i], y[2*i+1] = float32(sum), float32(dot)
		}
	case NormBack:
		moments, gain, sums := d, m[4], m[5]
		for i, g := range a {
			at, by := i/n[0]%(len(moments)/2), float64(gain[i/n[1]%len(gain)])
			v := float64(sums[2*at]) + float64(sums[2*at+1])*normalized(b, moments, i, n[0], f[0])
			if n[2] != 0 {
				v *= by
			}
			put(y, i, n[3], (float64(g)*by-v*float64(f[1]))/math.Sqrt(float64(moments[2*at+1])+float64(f[0])))
		}
	case MaxPool, MaxPoolBack, AvgPool, AvgPoolBack:
		pool(c.Kernel, y, a, b, n)
	case Rotate:
		rotate(y, a, b, n)
	case LinearBlocks:
		kernels.LinearWords(y, a, b, d, n[0], n[1], n[2], n[3], f[0])
	case RMSNorm:
		rows, size := n[0], n[1]
		for r := range rows {
			x := a[r*size : (r+1)*size]
			var s float64
			for _, v := range x {
				s += float64(v) * float64(v)
			}
			scale := 1 / math.Sqrt(s/float64(size)+float64(f[0]))
			for i, v := range x {
				y[r*size+i] = float32(float64(v) * scale * float64(b[i]))
			}
		}
	case Attend:
		kernels.AttendWords(y, a, b, d, n[0], n[1], n[2], n[3], n[4], n[5] == 1, n[6], f[0])
	}
	return nil
}

// normalized returns value i of x with mean 0 and deviation 1.
func normalized(x, moments values, i, per int, e float32) float64 {
	at := i / per % (len(moments) / 2)
	return (float64(x[i]) - float64(moments[2*at])) / math.Sqrt(float64(moments[2*at+1])+float64(e))
}

func matMul(y, a, b values, n []int) {
	batch, m, k, w := n[0], n[1], n[2], n[3]
	for s := range batch {
		a, b := a[s*m*k:], b[len(b)/(k*w)/batch*s*k*w:]
		for i := range m {
			for j := range w {
				var sum float64
				for l := range k {
					ai, bi := i*k+l, l*w+j
					if n[4] != 0 {
						ai = l*m + i
					}
					if n[5] != 0 {
						bi = j*k + l
					}
					sum += float64(a[ai]) * float64(b[bi])
				}
				put(y, (s*m+i)*w+j, n[6], sum)
			}
		}
	}
}

func conv(kernel Kernel, y, a, b, bias values, n []int) {
	groups := n[8]
	c := kernels.Conv{InC: n[1] / groups, H: n[2], W: n[3], OutC: n[4] / groups, Size: n[5], Stride: n[6], Pad: n[7]}
	forward, back := c.Scratch()
	scratch, sum := make([]float32, forward+back), make([]float32, len(y))
	in, out, size := c.InC*c.H*c.W, c.OutC*c.OutH()*c.OutW(), c.OutC*c.InC*c.Size*c.Size
	for i := range n[0] * groups {
		g := i % groups
		switch kernel {
		case Conv:
			var shift []float32
			if bias != nil {
				shift = bias[g*c.OutC : (g+1)*c.OutC]
			}
			kernels.Conv2D(c, sum[i*out:(i+1)*out], a[i*in:(i+1)*in], b[g*size:(g+1)*size], shift, scratch)
		case ConvBack:
			kernels.Conv2DGrad(c, sum[i*in:(i+1)*in], nil, nil, a[i*out:(i+1)*out], nil, b[g*size:(g+1)*size], scratch)
		default:
			kernels.Conv2DGrad(c, nil, sum[g*size:(g+1)*size], nil, a[i*out:(i+1)*out], b[i*in:(i+1)*in], nil, scratch)
		}
	}
	for i, v := range sum {
		put(y, i, n[9], float64(v))
	}
}

func function(f int, x float64, set []float32) float64 {
	switch f {
	case ReLU:
		return max(x, 0)
	case Sigmoid:
		return 1 / (1 + math.Exp(-x))
	case Tanh:
		return math.Tanh(x)
	case Exp:
		return math.Exp(x)
	case Log:
		return math.Log(x)
	case Sqrt:
		return math.Sqrt(x)
	case Abs:
		return math.Abs(x)
	case SiLU:
		return x / (1 + math.Exp(-x))
	case GELU:
		return x * math.Erfc(-x/math.Sqrt2) / 2
	case Leaky:
		if x < 0 {
			return x * float64(set[0])
		}
		return x
	case Linear:
		return x*float64(set[0]) + float64(set[1])
	case Softplus:
		return max(x, 0) + math.Log1p(math.Exp(-math.Abs(x)))
	case Mish:
		return x * math.Tanh(max(x, 0)+math.Log1p(math.Exp(-math.Abs(x))))
	case HardSwish:
		return x * (min(max(x, -3), 3) + 3) / 6
	}
	return min(max(x, float64(set[0])), float64(set[1])) // Clamp
}

func slope(f int, x, y float64, set []float32) float64 {
	switch f {
	case ReLU:
		return step(x > 0)
	case Sigmoid:
		return y * (1 - y)
	case Tanh:
		return 1 - y*y
	case Exp:
		return y
	case Log:
		return 1 / x
	case Sqrt:
		return 1 / (2 * y)
	case Abs:
		return step(x > 0) - step(x < 0)
	case SiLU:
		p := 1 / (1 + math.Exp(-x))
		return p + x*p*(1-p)
	case GELU:
		return math.Erfc(-x/math.Sqrt2)/2 + x*math.Exp(-x*x/2)/math.Sqrt(2*math.Pi)
	case Leaky:
		if x > 0 {
			return 1
		}
		return float64(set[0])
	case Linear:
		return float64(set[0])
	case Softplus:
		return 1 / (1 + math.Exp(-x))
	case Mish:
		t := math.Tanh(max(x, 0) + math.Log1p(math.Exp(-math.Abs(x))))
		return t + x*(1-t*t)/(1+math.Exp(-x))
	case HardSwish:
		return (2*x+3)/6*step(x > -3 && x < 3) + step(x >= 3)
	}
	return step(x >= float64(set[0]) && x <= float64(set[1])) // Clamp
}

func step(yes bool) float64 {
	if yes {
		return 1
	}
	return 0
}

func combine(f int, a, b float64) float64 {
	switch f {
	case Add:
		return a + b
	case Sub:
		return a - b
	case Mul:
		return a * b
	case Div:
		return a / b
	}
	return -a / b // DivBack
}

func copyValues(y, x values, n []int) {
	var each func(dims []int, to, from int)
	each = func(dims []int, to, from int) {
		if len(dims) == 0 {
			put(y, to, n[0], float64(x[from]))
			return
		}
		for i := range dims[0] {
			each(dims[3:], to+i*dims[1], from+i*dims[2])
		}
	}
	each(n[3:], n[1], n[2])
}

func softmax(y, x, hide values, n []int) {
	size, steps, past := n[0], n[2], n[3]
	rows := len(x) / size
	for r := range rows {
		row, seen := make([]float32, size), size
		copy(row, x[r*size:])
		if steps > 0 {
			seen = min(past+r%steps+1, size)
		}
		left := hide == nil
		if hide != nil {
			h := r / (rows / (len(hide) / size)) * size
			for i := range seen {
				if hide[h+i] != 0 {
					row[i] = float32(math.Inf(-1))
				} else {
					left = true
				}
			}
		}
		out := y[r*size : (r+1)*size]
		clear(out)
		switch {
		case !left:
		case n[1] != 0:
			kernels.LogSoftmax(out[:seen], row[:seen], seen)
		default:
			kernels.Softmax(out[:seen], row[:seen], seen)
		}
	}
}

func joinMoments(y, x values) {
	channels, samples := len(y)/2, len(x)/len(y)
	for c := range channels {
		var m, v float64
		for s := range samples {
			m += float64(x[s*len(y)+2*c]) / float64(samples)
		}
		for s := range samples {
			d := float64(x[s*len(y)+2*c]) - m
			v += (float64(x[s*len(y)+2*c+1]) + d*d) / float64(samples)
		}
		y[2*c], y[2*c+1] = float32(m), float32(v)
	}
}

func pool(kernel Kernel, y, a, b values, n []int) {
	p := kernels.Pool{N: n[0], H: n[1], W: n[2], Size: n[3], Stride: n[4], Pad: n[5]}
	switch kernel {
	case MaxPool:
		from := make([]int32, len(y))
		kernels.MaxPool(p, y, a, from)
		for i := range b {
			b[i] = math.Float32frombits(uint32(from[i]))
		}
	case AvgPool:
		kernels.AvgPool(p, y, a)
	default:
		sum := make([]float32, len(y))
		if kernel == AvgPoolBack {
			kernels.AvgPoolGrad(p, sum, a)
		} else {
			for i, g := range a {
				sum[math.Float32bits(b[i])] += g
			}
		}
		for i, v := range sum {
			put(y, i, n[6], float64(v))
		}
	}
}

func rotate(y, x, angles values, n []int) {
	for i := 0; i < len(x); i += 2 {
		k := i % len(angles)
		c, s := float64(angles[k]), float64(angles[k+1])
		if n[0] != 0 {
			s = -s
		}
		a, b := float64(x[i]), float64(x[i+1])
		put(y, i, n[1], a*c-b*s)
		put(y, i+1, n[1], a*s+b*c)
	}
}
