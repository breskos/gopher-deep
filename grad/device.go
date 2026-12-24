package grad

import (
	"slices"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/internal/kernels"
)

// Device is a processor besides the CPU, for example a graphics card. The module
// github.com/breskos/gopher-deep/gpu opens them.
type Device = device.Device

// On runs the operations of the tape on a device where that is possible and
// worth it. All others run on the CPU as usual, and values move between the two
// by themselves, so every network works. The results differ from those of the
// CPU in the last digits. A nil device changes nothing.
//
// Workers applies to the operations on the CPU. Split and Recompute just call
// their function.
func On(d Device) Option {
	return func(t *Tape) {
		if d == nil {
			t.on = nil
			return
		}
		t.on = &onDevice{dev: d, free: map[int][]device.Memory{}, params: map[*Param]*copied{}}
	}
}

// KeepParams tells a tape with a device that the parameters do not change
// anymore, so that they are copied to the device only once. It is meant for
// predictions.
func KeepParams() Option { return func(t *Tape) { t.keep = true } }

// AllOnDevice tells a tape with a device to run there every operation that the device has,
// however small. Values then rarely move, which pays off for networks with many small steps,
// such as language models that write one token at a time.
func AllOnDevice() Option { return func(t *Tape) { t.allOn = true } }

// onDevice is the part of a tape that uses a device.
type onDevice struct {
	dev     device.Device
	places  []*place
	free    map[int][]device.Memory
	params  map[*Param]*copied
	touched []*Var   // used by operations on the CPU since the last record
	later   []func() // work with values that are read in one go, see defer
	reads   []device.Memory
	into    [][]float32
	all     bool // see stay
}

// copied is a parameter on the device.
type copied struct {
	memory device.Memory
	pass   int
}

// place tells where the values of a Var and its gradient are. Vars with the same
// data share it.
type place struct {
	n           int
	value, grad half
	needs       bool // there is a gradient
	// leaf marks values whose gradient on the CPU outlives the pass. That on the
	// device is added to it at the end.
	leaf  bool
	param *Param
}

// half is a slice that is on the CPU, on the device, on both or, if a gradient is
// still zero, on none.
type half struct {
	host           []float32
	memory         device.Memory
	onHost, onCard bool
	owned          bool // host comes from the tape
}

func (p *place) track(grad []float32) { p.needs, p.leaf, p.grad.host = true, true, grad }

// at returns the place of v.
func (o *onDevice) at(v *Var) *place {
	if v.place == nil {
		v.place = &place{
			n: len(v.data), value: half{host: v.data, onHost: true}, grad: half{host: v.grad},
			needs: v.grad != nil, leaf: v.leaf, param: v.param,
		}
		o.places = append(o.places, v.place)
	}
	return v.place
}

// needs reports whether v has a gradient.
func needs(v *Var) bool { return v != nil && (v.grad != nil || v.place != nil && v.place.needs) }

// alloc returns memory for n values.
func (o *onDevice) alloc(t *Tape, n int) device.Memory {
	if l := o.free[n]; len(l) > 0 {
		o.free[n] = l[:len(l)-1]
		return l[len(l)-1]
	}
	m, err := o.dev.Alloc(n)
	if err != nil {
		t.Fail(err)
		return nil
	}
	return m
}

func (o *onDevice) release(ms ...device.Memory) {
	for _, m := range ms {
		if m != nil {
			o.free[m.Len()] = append(o.free[m.Len()], m)
		}
	}
}

// send copies x to new memory.
func (o *onDevice) send(t *Tape, x []float32) device.Memory {
	m := o.alloc(t, len(x))
	if m != nil {
		if err := o.dev.Write(m, x); err != nil {
			t.Fail(err)
		}
	}
	return m
}

// value returns the values of v on the device.
func (o *onDevice) value(t *Tape, v *Var) device.Memory {
	p := o.at(v)
	if p.value.onCard {
		return p.value.memory
	}
	if p.param == nil {
		p.value.memory = o.send(t, p.value.host)
	} else {
		c := o.params[p.param]
		if c == nil || c.memory.Len() != p.n {
			m := o.alloc(t, p.n)
			if m == nil {
				return nil
			}
			c = &copied{memory: m, pass: t.pass - 1}
			o.params[p.param] = c
			if err := o.dev.Write(m, p.value.host); err != nil {
				t.Fail(err)
			}
		} else if c.pass != t.pass && !t.keep {
			if err := o.dev.Write(c.memory, p.value.host); err != nil {
				t.Fail(err)
			}
		}
		c.pass, p.value.memory = t.pass, c.memory
	}
	p.value.onCard = true
	return p.value.memory
}

// slope returns the gradient of v on the device, or nil if it is zero.
func (o *onDevice) slope(t *Tape, v *Var) device.Memory {
	p := o.at(v)
	if !p.grad.onCard {
		if !p.grad.onHost {
			return nil
		}
		p.grad.memory, p.grad.onCard = o.send(t, p.grad.host), true
	}
	return p.grad.memory
}

// sum returns the memory that receives more gradient of v, and one if there is
// already some, to which a kernel must add.
func (o *onDevice) sum(t *Tape, v *Var) (m device.Memory, add int) {
	p := o.at(v)
	if p.grad.onCard || p.grad.onHost && !p.leaf {
		m = o.slope(t, v)
		p.grad.onHost = false
		return m, 1
	}
	p.grad.memory, p.grad.onCard = o.alloc(t, p.n), true
	return p.grad.memory, 0
}

// result returns a Var for the output of an operation on the device.
func (o *onDevice) result(t *Tape, shape []int, inputs ...*Var) *Var {
	y := t.newVar(shape)
	p := &place{n: y.size()}
	p.value.memory, p.value.onCard = o.alloc(t, p.n), true
	p.needs = !t.noGrad && slices.ContainsFunc(inputs, needs)
	o.places = append(o.places, p)
	y.place = p
	return y
}

// record adds the gradient step of an operation on the device. back gets the
// gradient of y and is left out if that is zero.
func (o *onDevice) record(t *Tape, y *Var, back func(gy device.Memory)) *Var {
	o.touched = o.touched[:0]
	if t.err != nil {
		return t.failed()
	}
	if needs(y) {
		t.back = append(t.back, func() {
			if t.err != nil {
				return
			}
			if gy := o.slope(t, y); gy != nil {
				back(gy)
			}
		})
	}
	return y
}

// run starts a kernel.
func (o *onDevice) run(t *Tape, k device.Kernel, memory []device.Memory, ints []int, floats ...float32) {
	if t.err != nil {
		return
	}
	if err := o.dev.Run(device.Call{Kernel: k, Memory: memory, Ints: ints, Floats: floats}); err != nil {
		t.Fail(err)
	}
}

// takes reports whether an operation should run on the device: the inputs are
// valid, and it is large enough or some of them are there already.
func (o *onDevice) takes(t *Tape, work int64, inputs ...*Var) bool {
	if t.err != nil {
		return false
	}
	there := false
	for _, v := range inputs {
		if v == nil || v.tape != t || v.pass != t.pass || v.data == nil && v.place == nil {
			return false
		}
		there = there || v.place != nil && v.place.value.onCard && v.param == nil
	}
	return there || o.all || t.allOn || work >= o.dev.Worth()
}

// host wraps the gradient step of an operation on the CPU, which reads and
// changes the gradients of the Vars it has touched.
func (o *onDevice) host(t *Tape, back func()) func() {
	vars := slices.Clone(o.touched)
	o.touched = o.touched[:0]
	return func() {
		for _, v := range vars {
			if v.place != nil {
				t.fetchGrad(v.place)
			}
		}
		if t.err != nil {
			return
		}
		back()
		for _, v := range vars {
			if p := v.place; p != nil && p.needs && !p.leaf {
				p.grad.onHost, p.grad.onCard = true, false
				o.release(p.grad.memory)
				p.grad.memory = nil
			}
		}
	}
}

// fetch makes the values of v and memory for its gradient available on the CPU.
func (t *Tape) fetch(v *Var) {
	p := v.place
	if p == nil || v.pass != t.pass || t.err != nil {
		return
	}
	if !p.value.onHost {
		p.value.host, p.value.owned, p.value.onHost = t.buffer(p.n), true, true
		t.on.read(t, p.value.host, p.value.memory)
		t.on.flush(t)
	}
	if p.needs && p.grad.host == nil {
		p.grad.host, p.grad.owned = t.buffer(p.n), true
	}
	v.data, v.grad = p.value.host, p.grad.host
}

// fetchGrad brings a gradient to the CPU.
func (t *Tape) fetchGrad(p *place) {
	if !p.needs || p.leaf || t.err != nil {
		return
	}
	if p.grad.host == nil {
		p.grad.host, p.grad.owned = t.buffer(p.n), true
	}
	if p.grad.onCard && !p.grad.onHost {
		t.on.read(t, p.grad.host, p.grad.memory)
		t.on.flush(t)
		p.grad.onHost = true
	}
}

// read copies values from the device at the next flush, together with others.
func (o *onDevice) read(t *Tape, x []float32, m device.Memory) {
	if t.err == nil && m != nil {
		o.into, o.reads = append(o.into, x), append(o.reads, m)
	}
}

// flush runs all reads and then the functions that wait for them.
func (o *onDevice) flush(t *Tape) {
	if len(o.reads) > 0 && t.err == nil {
		if err := o.dev.Read(o.into, o.reads); err != nil {
			t.Fail(err)
		}
	}
	clear(o.into)
	clear(o.reads)
	o.into, o.reads = o.into[:0], o.reads[:0]
	if t.err == nil {
		for _, f := range o.later {
			f()
		}
	}
	clear(o.later)
	o.later = o.later[:0]
}

// collect adds the gradients of parameters on the device to those on the CPU.
func (o *onDevice) collect(t *Tape) {
	for _, p := range o.places {
		if !p.leaf || !p.needs || !p.grad.onCard {
			continue
		}
		x := t.buffer(p.n)
		o.read(t, x, p.grad.memory)
		o.later = append(o.later, func() {
			t.run.Do(p.n, 1, func(lo, hi int) { kernels.Axpy(1, x[lo:hi], p.grad.host[lo:hi]) })
			t.release(x)
		})
		o.release(p.grad.memory)
		p.grad.memory, p.grad.onCard = nil, false
	}
	o.flush(t)
}

// reset gives back all memory.
func (o *onDevice) reset(t *Tape) {
	o.flush(t)
	for _, p := range o.places {
		for _, h := range []*half{&p.value, &p.grad} {
			if h.owned {
				t.release(h.host)
			}
			if h.memory != nil && (h == &p.grad || p.param == nil) {
				o.release(h.memory)
			}
		}
	}
	clear(o.places)
	clear(o.touched)
	o.places, o.touched = o.places[:0], o.touched[:0]
}
