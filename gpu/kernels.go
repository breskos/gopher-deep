package gpu

import (
	"errors"
	"fmt"
	"strings"

	"github.com/breskos/gopher-deep/internal/device"
)

// run holds the arguments of one kernel.
type run struct {
	c      *Card
	name   string
	p      program
	add    bool
	change []string // replacements in the code
	m      []*memory
	ints   []int
	floats []float32
}

// dispatch starts the shader with the given number of workgroups.
func (r run) dispatch(x, y, z int) error {
	name := r.name
	if r.add {
		name += "+"
	}
	s, err := r.c.shader(name, r.p.access(), func() string { return r.p.source(r.add, r.change...) })
	if err != nil {
		return err
	}
	return r.c.start(s, r.m, r.ints, r.floats, x, y, z)
}

// maxGroups is the largest number of workgroups in one dimension.
const maxGroups = 65535

// each starts the shader for n values, size of them in a workgroup.
func (r run) each(n, size int) error {
	x, y := (n+size-1)/size, 1
	if x > maxGroups {
		x, y = maxGroups, (x+maxGroups-1)/maxGroups
	}
	all := make([]int, maxInts)
	copy(all, r.ints)
	all[wide] = x * size
	r.ints = all
	return r.dispatch(x, y, 1)
}

func up(n, step int) int { return (n + step - 1) / step }

// Run starts a kernel. Package grad calls it.
func (c *Card) Run(call device.Call) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return ErrClosed
	}
	if call.Kernel < 0 || call.Kernel >= device.Kernels {
		return errors.New("gpu: unknown kernel")
	}
	m := make([]*memory, 6)
	for i, v := range call.Memory {
		if v != nil {
			m[i] = v.(*memory)
		}
	}
	n, f := call.Ints, call.Floats
	// one runs a simple shader.
	one := func(name string, p program, add int, count int, ints []int, m ...*memory) error {
		return run{c: c, name: name, p: p, add: add != 0, m: m, ints: ints, floats: f}.each(count, 64)
	}
	switch call.Kernel {
	case device.MatMul:
		return c.matMul(m, n)
	case device.LinearBlocks:
		return c.packed(m, n, f)
	case device.RMSNorm:
		return c.norm(m, n, f)
	case device.Attend:
		return c.attention(m, n, f)
	case device.Conv, device.ConvBack, device.ConvWeights:
		return c.conv(call.Kernel, m, n)
	case device.Unary:
		return run{c: c, name: fmt.Sprint("unary", n[0]), p: unary, add: n[1] != 0, change: []string{"FUNCTION", functions[n[0]][0]}, m: m[:2], ints: []int{m[0].n}, floats: f}.each(m[0].n, 64)
	case device.UnaryBack:
		return run{c: c, name: fmt.Sprint("unaryBack", n[0]), p: unaryBack, add: n[1] != 0, change: []string{"FUNCTION", functions[n[0]][1]}, m: m[:4], ints: []int{m[0].n}, floats: f}.each(m[0].n, 64)
	case device.Binary:
		return run{c: c, name: fmt.Sprint("binary", n[0]), p: binary, add: n[1] != 0, change: []string{"FUNCTION", combinations[n[0]]}, m: m[:3], ints: []int{m[0].n, n[2], m[2].n}, floats: f}.each(m[0].n, 64)
	case device.SumOuter:
		return c.sumOuter(m[0], m[1], n[0] != 0, f)
	case device.SumInner:
		return one("sumInner", sumInner, n[0], m[0].n, []int{m[0].n, m[1].n / m[0].n}, m[:2]...)
	case device.Spread:
		return one("spread", spread, n[0], m[0].n, []int{m[0].n, m[0].n / m[1].n}, m[:2]...)
	case device.Copy:
		return c.copy(m, n)
	case device.Softmax:
		return c.softmax(m, n)
	case device.SoftmaxBack:
		share, result := "gy[o + i] * y[o + i]", "y[o + i] * (gy[o + i] - sum)"
		if n[1] != 0 {
			share, result = "gy[o + i]", "gy[o + i] - sum * exp(y[o + i])"
		}
		rows := m[0].n / n[0]
		return run{c: c, name: fmt.Sprint("softmaxBack", n[1]), p: softmaxBack, add: n[2] != 0, change: []string{"SHARE", share, "RESULT", result}, m: m[:3], ints: []int{n[0], 0, 0, rows}}.each(rows, 16)
	case device.CrossEntropy:
		return run{c: c, name: "crossEntropy", p: crossEntropy, m: m[:3], ints: []int{n[0], 0, 0, m[0].n}}.each(m[0].n, 16)
	case device.CrossEntropyBack:
		return run{c: c, name: "crossEntropyBack", p: crossEntropyBack, add: n[1] != 0, m: m[:3], ints: []int{n[0], 0, 0, m[2].n}, floats: f}.each(m[2].n, 16)
	case device.Moments:
		return one("moments", moments, 0, m[0].n/2, []int{m[0].n / 2, n[0]}, m[:2]...)
	case device.JoinMoments:
		return one("joinMoments", joinMoments, 0, m[0].n/2, []int{m[0].n / 2, m[1].n / m[0].n}, m[:2]...)
	case device.Norm:
		if m[3] == nil {
			return one("normOnly", normOnly, 0, m[0].n, []int{m[0].n, n[0], m[2].n / 2}, m[:3]...)
		}
		return one("norm", norm, 0, m[0].n, []int{m[0].n, n[0], m[2].n / 2, n[1], m[3].n}, m[:5]...)
	case device.NormSums:
		p, name, gain, count := normSums, "normSums", "", 1
		if m[4] == nil {
			p.memories = strings.TrimSuffix(p.memories, " gain:r")
		} else {
			name, gain, count = "normSumsGain", " * gain[j / $4 % $5]", m[4].n
		}
		return run{c: c, name: name, p: p, change: []string{"GAIN", gain}, m: compact(m[:5]), ints: []int{m[0].n / 2, n[0], n[1], m[3].n / 2, n[2], count}, floats: f}.each(m[0].n/2, 64)
	case device.NormBack:
		name, share := "normBack", ""
		if n[2] != 0 {
			name, share = "normBackShare", " * by"
		}
		return run{c: c, name: name, p: normBack, add: n[3] != 0, change: []string{"SHARE", share}, m: m[:6], ints: []int{m[0].n, n[0], m[3].n / 2, n[1], m[4].n}, floats: f}.each(m[0].n, 64)
	case device.MaxPool, device.MaxPoolBack, device.AvgPool, device.AvgPoolBack:
		return c.pool(call.Kernel, m, n)
	}
	// device.Rotate
	sign, name := "", "rotate"
	if n[0] != 0 {
		sign, name = "-", "rotateBack"
	}
	return run{c: c, name: name, p: rotate, add: n[1] != 0, change: []string{"SIGN", sign}, m: m[:3], ints: []int{m[0].n, m[2].n}}.each(m[0].n/2, 64)
}

// pack copies matrices to vectors of four values, see the shader.
func (c *Card) pack(x *memory, batch, rows, columns int, turn bool) (*memory, error) {
	r, s := up(rows, 4)*4, up(columns, 4)
	y, err := c.alloc(batch * r * s * 4)
	if err != nil {
		return nil, err
	}
	name, at := "pack", "r * $2 + c + k"
	if turn {
		name, at = "packTurned", "(c + k) * $1 + r"
	}
	return y, run{c: c, name: name, p: pack, change: []string{"TURN", at}, m: []*memory{y, x}, ints: []int{batch, rows, columns, r, s}}.each(batch*r*s, 64)
}

// give returns memory that is not needed after the kernels started so far.
func (c *Card) give(ms ...*memory) {
	for _, m := range ms {
		if m != nil {
			c.spare[m.n] = append(c.spare[m.n], m)
		}
	}
}

func (c *Card) matMul(m []*memory, n []int) (err error) {
	y, a, b := m[0], m[1], m[2]
	batch, rows, k, columns, turnA, turnB := n[0], n[1], n[2], n[3], n[4] != 0, n[5] != 0
	matrices := b.n / (k * columns)
	name, p, size := "matMul", matMul, 4
	switch {
	case !turnA && turnB && k%4 == 0:
		name, p = "matMulTurnB", matMulTurnB
	case turnA && !turnB && rows%4 == 0 && columns%4 == 0:
		name, p, size = "matMulTurnA", matMulTurnA, 8
	default:
		if turnA || k%4 != 0 {
			if a, err = c.pack(a, batch, rows, k, turnA); err != nil {
				return err
			}
			defer c.give(a)
		}
		if turnB || k%4 != 0 || columns%4 != 0 {
			if b, err = c.pack(b, matrices, k, columns, turnB); err != nil {
				return err
			}
			defer c.give(b)
		}
	}
	// The packed a has more rows than y.
	between, first := 0, rows
	if matrices > 1 {
		between = b.n / matrices / 4
	}
	if a != m[1] {
		first = up(rows, 4) * 4
	}
	return run{c: c, name: name, p: p, add: n[6] != 0, m: []*memory{y, a, b}, ints: []int{batch, rows, k, columns, between, first}}.dispatch(up(columns, 8*size), up(rows, 8*size), batch)
}

func (c *Card) conv(kernel device.Kernel, m []*memory, n []int) error {
	images, in, h, w, out, size, stride, pad := n[0], n[1], n[2], n[3], n[4], n[5], n[6], n[7]
	oh, ow := (h+2*pad-size)/stride+1, (w+2*pad-size)/stride+1
	in4, out4 := up(in, 4), up(out, 4)
	ints := append(append([]int(nil), n[:10]...), oh, ow, in4, out4, 1)
	add := n[9] != 0
	if n[8] > 1 {
		switch kernel {
		case device.Conv:
			return run{c: c, name: shiftName("convSingle", m[3]), p: withShift(convSingle, m[3]), change: []string{"SHIFT", shift(m[3], "c")}, add: add, m: compact(m[:4]), ints: ints}.each(m[0].n, 64)
		case device.ConvBack:
			return run{c: c, name: "convSingleBack", p: convSingleBack, add: add, m: m[:3], ints: ints}.each(m[0].n, 64)
		}
		return c.inParts(run{c: c, name: "convSingleWeights", p: convSingleWeights, add: add, m: m[:3], ints: ints}, m[0].n, images*oh)
	}
	image := func(x *memory, channels, h, w int) (*memory, error) {
		y, err := c.alloc(images * h * w * up(channels, 4) * 4)
		if err != nil {
			return nil, err
		}
		return y, run{c: c, name: "packImages", p: packImages, m: []*memory{y, x}, ints: []int{images, channels, h, w}}.each(y.n/4, 64)
	}
	filters := func(back bool) (*memory, error) {
		y, err := c.alloc(in4 * out4 * 16 * size * size)
		if err != nil {
			return nil, err
		}
		name, change := "packFilters", []string{"FROM4", "$12", "FROM", "$1", "TO", "$4", "ORDER", "(to + k) * $1 + from"}
		if back {
			name, change = "packFiltersBack", []string{"FROM4", "$13", "FROM", "$4", "TO", "$1", "ORDER", "from * $1 + to + k"}
		}
		return y, run{c: c, name: name, p: packFilters, change: change, m: []*memory{y, m[2]}, ints: ints}.each(y.n/4, 64)
	}
	switch kernel {
	case device.Conv:
		x, err := image(m[1], in, h, w)
		if err != nil {
			return err
		}
		f, err := filters(false)
		if err != nil {
			return err
		}
		defer c.give(x, f)
		return run{c: c, name: shiftName("conv", m[3]), p: withShift(conv, m[3]), change: []string{"FROM4", "$12", "SHIFT", shift(m[3], "ch")}, add: add,
			m: compact([]*memory{m[0], x, f, m[3]}), ints: ints}.dispatch(up(ow, 16), up(oh, 4), up(images*out4, 4))
	case device.ConvBack:
		x, err := image(m[1], out, oh, ow)
		if err != nil {
			return err
		}
		f, err := filters(true)
		if err != nil {
			return err
		}
		defer c.give(x, f)
		return run{c: c, name: "convBack", p: convBack, change: []string{"FROM4", "$13"}, add: add,
			m: []*memory{m[0], x, f}, ints: ints}.dispatch(up(up(w, 4*stride)*stride, 4), up(h, 4), up(images*in4, 4))
	}
	g, err := image(m[1], out, oh, ow)
	if err != nil {
		return err
	}
	x, err := image(m[2], in, h, w)
	if err != nil {
		return err
	}
	defer c.give(g, x)
	r := run{c: c, name: "convWeights", p: convWeights, add: add, m: []*memory{m[0], g, x}, ints: ints}
	return c.inParts(r, up(out, 8)*up(in, 8)*size*size, images*oh)
}

// busy is the number of invocations that a card needs to have enough to do.
const busy = 1 << 13

// inParts runs a shader for the gradient of filters. It needs few invocations with
// much work each, so they are divided into parts by the rows of the images.
func (c *Card) inParts(r run, invocations, rows int) error {
	y := r.m[0]
	parts := max(1, min(up(busy, invocations), rows, (16<<20)/y.n))
	r.ints[14] = parts
	if parts == 1 {
		return r.each(invocations, 64)
	}
	all, err := c.alloc(parts * y.n)
	if err != nil {
		return err
	}
	defer c.give(all)
	add := r.add
	r.add, r.m = false, append([]*memory{all}, r.m[1:]...)
	if err := r.each(parts*invocations, 64); err != nil {
		return err
	}
	return c.sumOuter(y, all, add, []float32{1})
}

// sumOuter adds up the rows of x.
func (c *Card) sumOuter(y, x *memory, add bool, f []float32) error {
	if rows := x.n / y.n; rows > 64 && y.n < busy {
		parts := min(up(busy, y.n), rows/16)
		all, err := c.alloc(parts * y.n)
		if err != nil {
			return err
		}
		defer c.give(all)
		if err := (run{c: c, name: "sumRows", p: sumRows, m: []*memory{all, x}, ints: []int{y.n, rows, parts}}).each(all.n, 64); err != nil {
			return err
		}
		x = all
	}
	return run{c: c, name: "sumOuter", p: sumOuter, add: add, m: []*memory{y, x}, ints: []int{y.n, x.n}, floats: f}.each(y.n, 64)
}

// The shaders with a bias need one memory more.

func shift(b *memory, channel string) string {
	if b == nil {
		return "0.0"
	}
	return "b[" + channel + "]"
}

func shiftName(name string, b *memory) string {
	if b == nil {
		return name
	}
	return name + "Shift"
}

func withShift(p program, b *memory) program {
	if b == nil {
		p.memories = strings.TrimSuffix(p.memories, " b:r")
	}
	return p
}

// compact leaves out a missing memory at the end.
func compact(m []*memory) []*memory {
	if m[len(m)-1] == nil {
		return m[:len(m)-1]
	}
	return m
}

func (c *Card) copy(m []*memory, n []int) error {
	dims, count := n[3:], 1
	var code strings.Builder
	for i := len(dims) - 3; i >= 0; i -= 3 {
		count *= dims[i]
		fmt.Fprintf(&code, "	to += rest %% $%d * $%d; from += rest %% $%d * $%d; rest = rest / $%d;\n", i+3, i+4, i+3, i+5, i+3)
	}
	return run{c: c, name: fmt.Sprint("copy", len(dims)/3), p: copyValues, add: n[0] != 0, change: []string{"DIMENSIONS", code.String()}, m: m[:2], ints: append([]int{count, n[1], n[2]}, dims...)}.each(count, 64)
}

func (c *Card) softmax(m []*memory, n []int) error {
	rows := m[0].n / n[0]
	name, result, hidden, p := "softmax", "exp(x[o + i] - top) / sum", "false", softmax
	if n[1] != 0 {
		name, result = "logSoftmax", "x[o + i] - top - rest"
	}
	ints := []int{n[0], n[2], n[3], rows, 1}
	if m[2] != nil {
		name, hidden, ints[4] = name+"Hide", "hide[r / $4 * $0 + i] != 0.0", rows/(m[2].n/n[0])
	} else {
		p.memories = "y:w x:r"
	}
	return run{c: c, name: name, p: p, change: []string{"HIDDEN", hidden, "RESULT", result}, m: compact(m[:3]), ints: ints}.each(rows, 16)
}

func (c *Card) pool(kernel device.Kernel, m []*memory, n []int) error {
	oh, ow := (n[1]+2*n[5]-n[3])/n[4]+1, (n[2]+2*n[5]-n[3])/n[4]+1
	r := run{c: c, m: m[:2], ints: append(append([]int(nil), n[:6]...), oh, ow)}
	switch kernel {
	case device.MaxPool:
		r.name, r.p, r.m = "maxPool", maxPool, compact(m[:3])
		if m[2] == nil {
			r.p.memories, r.change = "y:w x:r", []string{"KEEP", ""}
		} else {
			r.name, r.change = "maxPoolFrom", []string{"KEEP", "from[i] = best;"}
		}
	case device.AvgPool:
		r.name, r.p = "avgPool", avgPool
	case device.MaxPoolBack:
		r.name, r.p, r.m, r.add = "maxPoolBack", maxPoolBack, m[:3], n[6] != 0
	default:
		r.name, r.p, r.add = "avgPoolBack", avgPoolBack, n[6] != 0
	}
	return r.each(m[0].n, 64)
}
