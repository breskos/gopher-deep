// Package device describes processors besides the CPU that can run the
// operations of a tape, such as graphics cards.
//
// A device has a memory of its own and a small set of kernels, from which package
// grad builds its operations and their gradients. Reference runs them in plain
// Go. It defines what every kernel computes, and tests compare other devices
// with it.
package device

import "errors"

// ErrMemory is returned when a value does not fit into the memory of a device.
var ErrMemory = errors.New("not enough memory on the device")

// Memory holds values on a device. A device frees memory that is no longer
// referenced.
type Memory interface {
	// Len returns the number of values.
	Len() int
}

// Device runs kernels. The calls of one tape come one after another, but several
// tapes may use a device at the same time.
type Device interface {
	// Name returns the name of the device, for example of the graphics card.
	Name() string
	// Alloc returns memory for n values, which are undefined.
	Alloc(n int) (Memory, error)
	// Write copies values to the device.
	Write(m Memory, x []float32) error
	// Read waits for all calls that change the memories and copies their values,
	// each to the slice with the same index.
	Read(x [][]float32, m []Memory) error
	// Run starts a kernel and may return before it has ended. The first memory
	// receives the result and is none of the others.
	Run(c Call) error
	// Worth is the number of multiply-adds from which on it pays to bring the
	// values of an operation to the device.
	Worth() int64
}

// Kernel identifies a computation.
type Kernel int

// The kernels. Memory is listed in the order of Call.Memory, sizes in that of
// Call.Ints. With add, a kernel adds to the result instead of replacing it. A nil
// memory is allowed only where it is mentioned.
const (
	// MatMul computes y[batch, m, n] = a·b. Ints: batch, m, k, n, turnA, turnB, add.
	// With turnA, a is stored as [k, m], with turnB, b as [n, k]. b has either
	// batch matrices or one for all.
	MatMul Kernel = iota
	// Conv slides filters w [out, in, size, size] over images x [batch, in, h, w]
	// and writes y [batch, out, oh, ow]. b [out] may be nil.
	// Ints: batch, in, h, w, out, size, stride, pad, groups, add. Groups is one,
	// or in and out for filters that see a single channel.
	Conv
	// ConvBack computes the gradient of the images from that of y: gx, gy, w.
	// It has the Ints of Conv.
	ConvBack
	// ConvWeights computes the gradient of the filters: gw, gy, x. It has the Ints
	// of Conv.
	ConvWeights
	// Unary applies a function to every value: y, x. Ints: function, add.
	// Floats: two settings.
	Unary
	// UnaryBack multiplies the slope of a function with a gradient: gx, gy, x, y.
	// It has the arguments of Unary.
	UnaryBack
	// Binary combines two values: y, a, b. Every value of b counts for a number of
	// neighbors, and b is repeated if it is still shorter than a. Ints: function,
	// add, number of neighbors. Floats: a factor for the result.
	Binary
	// SumOuter adds up all blocks of x with the length of y: y, x. Ints: add.
	// Floats: a factor.
	SumOuter
	// SumInner adds up each of the neighboring blocks of x, one per value of y:
	// y, x. Ints: add. Floats: a factor.
	SumInner
	// Spread repeats every value of x to fill y: y, x. Ints: add. Floats: a factor.
	Spread
	// Copy copies values between two orders: y, x. Ints: add, the first index in
	// y and x, then the size, the distance in y and that in x for each of up to
	// six dimensions.
	Copy
	// Softmax normalizes every row: y, x. Ints: values per row, 1 for the
	// logarithm, steps of a mask, past. If steps is above zero, row i sees only
	// its first past+i%steps+1 values. A third memory is optional and hides values
	// where it is not zero; it has one row for every few rows of x.
	Softmax
	// SoftmaxBack computes its gradient: gx, gy, y. Ints: values per row,
	// 1 for the logarithm, add.
	SoftmaxBack
	// CrossEntropy computes the loss of every row: y, x, classes. Rows with a
	// negative class get zero. Ints: values per row.
	CrossEntropy
	// CrossEntropyBack computes its gradient: gx, x, classes. Ints: values per
	// row, add. Floats: a factor.
	CrossEntropyBack
	// Moments computes the mean and the variance of neighboring blocks of x:
	// y [blocks, 2], x. Ints: values per block.
	Moments
	// JoinMoments joins those of several samples: y [channels, 2], x [samples,
	// channels, 2].
	JoinMoments
	// Norm computes y = (x-mean)/sqrt(variance+e)·gain + shift:
	// y, x, moments, gain, shift. The last two may be nil. Ints: values per entry
	// of the moments, values per entry of gain. Both repeat. Floats: e.
	Norm
	// NormSums prepares the gradient of Norm: y [blocks, 2], gy, x, moments, gain.
	// For neighboring blocks, it holds the sum of gy·gain and that of
	// gy·gain·z, where z are the normalized values. gain may be nil. Ints: values
	// per block, values per entry of the moments, values per entry of gain.
	// Floats: e.
	NormSums
	// NormBack computes gx = (gy·gain - (a + z·b)·f) / sqrt(variance+e): gx, gy, x,
	// moments, gain, sums. The sums hold a and b for each of the moments. Ints:
	// values per entry of the moments, values per entry of gain, 1 if a and b
	// still have to be multiplied by gain, add. Floats: e, f. f is zero if mean and
	// variance are constant.
	NormBack
	// MaxPool takes the largest value of every window: y, x, from. from receives
	// its index and may be nil. Ints: images, h, w, size, stride, pad.
	MaxPool
	// MaxPoolBack computes its gradient: gx, gy, from. It has the Ints of MaxPool,
	// then add.
	MaxPoolBack
	// AvgPool takes the mean of every window, with zeros around the image: y, x.
	// It has the Ints of MaxPool.
	AvgPool
	// AvgPoolBack computes its gradient: gx, gy. It has the Ints of MaxPool, then
	// add.
	AvgPoolBack
	// Rotate turns pairs of neighboring values by angles: y, x, angles, which holds
	// the cosine and the sine for every pair and repeats. Ints: 1 to turn back, add.
	Rotate
	// LinearBlocks computes y = x·wᵀ + b with packed weights: y [m, out], x [m, in], w the
	// words of kernels.Blocks, b or nil. Ints: m, in, out, bits. Floats: the unit of the
	// scales.
	LinearBlocks
	// Attend computes attention over kept keys and values: y [steps, heads·d], q [steps,
	// heads·d], keys and values [≥ past+steps, keyHeads·d], scores with heads·steps·
	// (past+steps) values for the work. Ints: steps, heads, keyHeads, d, past, 1 for causal,
	// window. Floats: the scale of the scores.
	Attend
	// RMSNorm computes y = x / sqrt(mean(x²) + e) · gain for rows of x: y [rows, n], x,
	// gain [n]. Ints: rows, n. Floats: e.
	RMSNorm
	// Kernels is the number of kernels.
	Kernels
)

// The functions of Unary, with the settings a and b.
const (
	ReLU = iota
	Sigmoid
	Tanh
	Exp
	Log
	Sqrt
	Abs
	SiLU
	GELU
	Leaky  // a·x for negative values
	Linear // a·x + b
	Clamp  // from a to b
	Softplus
	Mish
	HardSwish
	Unaries
)

// The functions of Binary.
const (
	Add = iota
	Sub
	Mul
	Div
	DivBack // -a/b, for the gradient of a divisor
	Binaries
)

// Call is one run of a kernel.
type Call struct {
	Kernel Kernel
	Memory []Memory
	Ints   []int
	Floats []float32
}
