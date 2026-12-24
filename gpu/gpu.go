// Package gpu runs networks on graphics cards, without cgo: on Metal, Vulkan and
// DirectX 12.
//
//	card, err := gpu.Open()
//	if err != nil {
//		return err // ErrNoCard without a card
//	}
//	defer card.Close()
//	history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Device: card})
//
// A card is fast with much work at a time, so it helps with large networks and
// batches. Small ones are faster on the CPU. Operations that the card does not
// know, such as recurrent layers, run on the CPU by themselves.
//
// It is a module of its own, because it needs other packages, which gopher-deep
// does not.
package gpu

import (
	"context"
	"errors"
	"fmt"
	"runtime"
	"sync"
	"unsafe"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/gogpu/gputypes"
	"github.com/gogpu/wgpu"
)

var (
	// ErrNoCard is returned by Open if the computer has no usable graphics card.
	ErrNoCard = errors.New("gpu: no graphics card found")
	// ErrClosed is returned by all operations after Close.
	ErrClosed = errors.New("gpu: the card is closed")
	// ErrMemory is returned when a value does not fit into the memory of the card.
	// Smaller batches help.
	ErrMemory = device.ErrMemory
)

const (
	// slots is the largest number of kernels that are sent to the card together.
	slots = 256
	// early is the number of kernels sent first after a read.
	early = 32
	// slotSize is the space for the settings of a kernel. Cards want offsets that
	// are a multiple of 256.
	slotSize = 256
	// worth is the number of multiply-adds from which on an operation pays the way
	// to the card and back, about a quarter of a millisecond.
	worth = 8 << 20
)

// Card is a graphics card. It implements grad.Device, and several networks may
// use it at the same time.
type Card struct {
	mu       sync.Mutex
	instance *wgpu.Instance
	adapter  *wgpu.Adapter
	dev      *wgpu.Device
	queue    *wgpu.Queue
	name     string
	largest  uint64 // bytes of one buffer
	closed   bool
	least    int64 // the result of Worth
	// ahead is the number of kernels after which they are sent. It starts small after every
	// read, so that the card begins early while more kernels follow, and doubles up to slots.
	ahead int

	shaders map[string]*shader
	layouts map[string]layout
	free    map[int][]*wgpu.Buffer
	spare   map[int][]*memory // of kernels that need more for a moment

	// The kernels that wait to be sent. batch counts how often that happened.
	batch    int
	encoder  *wgpu.CommandEncoder
	pass     *wgpu.ComputePassEncoder
	groups   []*wgpu.BindGroup
	settings []byte
	uniform  *wgpu.Buffer
	staging  *wgpu.Buffer

	dropped *dropped
}

type layout struct {
	group *wgpu.BindGroupLayout
	line  *wgpu.PipelineLayout
}

type shader struct {
	module *wgpu.ShaderModule
	line   *wgpu.ComputePipeline
	layout layout
}

// memory is device.Memory on a card.
type memory struct {
	buffer *wgpu.Buffer
	n      int
	batch  int // the last batch of kernels that uses it
}

// refused explains why the card gives no memory.
func refused(err error) error {
	if errors.Is(err, wgpu.ErrOutOfMemory) {
		return fmt.Errorf("gpu: %w: %v", ErrMemory, err)
	}
	return fmt.Errorf("gpu: %w", err)
}

func (m *memory) Len() int { return m.n }

// dropped collects the buffers of memories that nobody references anymore. It is
// filled by the garbage collector and must not keep the card alive.
type dropped struct {
	mu   sync.Mutex
	list []sized
}

type sized struct {
	n      int
	buffer *wgpu.Buffer
}

// Open returns the fastest graphics card of the computer. Close it after use.
func Open() (*Card, error) {
	return open(&wgpu.RequestAdapterOptions{PowerPreference: gputypes.PowerPreferenceHighPerformance})
}

func open(options *wgpu.RequestAdapterOptions) (*Card, error) {
	c := &Card{shaders: map[string]*shader{}, layouts: map[string]layout{}, free: map[int][]*wgpu.Buffer{}, spare: map[int][]*memory{}, dropped: &dropped{}, batch: 1, least: worth, ahead: early}
	var err error
	if c.instance, err = wgpu.CreateInstance(nil); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrNoCard, err)
	}
	if c.adapter, err = c.instance.RequestAdapter(options); err != nil {
		c.release()
		return nil, fmt.Errorf("%w: %v", ErrNoCard, err)
	}
	info, limits := c.adapter.Info(), c.adapter.Limits()
	if info.DeviceType == gputypes.DeviceTypeCPU && !options.ForceFallbackAdapter {
		c.release()
		return nil, fmt.Errorf("%w: only %s", ErrNoCard, info.Name)
	}
	if c.dev, err = c.adapter.RequestDevice(&wgpu.DeviceDescriptor{Label: "gopher-deep", RequiredLimits: limits}); err != nil {
		c.release()
		return nil, fmt.Errorf("gpu: %s: %w", info.Name, err)
	}
	c.queue, c.name = c.dev.Queue(), info.Name
	c.largest = min(limits.MaxStorageBufferBindingSize, limits.MaxBufferSize)
	c.settings = make([]byte, 0, slots*slotSize)
	c.uniform, err = c.dev.CreateBuffer(&wgpu.BufferDescriptor{Label: "settings", Size: slots * slotSize, Usage: wgpu.BufferUsageUniform | wgpu.BufferUsageCopyDst})
	if err != nil {
		c.release()
		return nil, fmt.Errorf("gpu: %s: %w", info.Name, err)
	}
	return c, nil
}

// Close frees the memory of the card. Networks that use it fail from then on.
func (c *Card) Close() {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return
	}
	c.closed = true
	if c.pass != nil {
		_ = c.pass.End() // the results are not needed anymore
	}
	_ = c.dev.WaitIdle()
	c.release()
}

func (c *Card) release() {
	for _, l := range c.free {
		for _, b := range l {
			b.Release()
		}
	}
	for _, s := range c.shaders {
		s.line.Release()
		s.module.Release()
	}
	for _, l := range c.layouts {
		l.line.Release()
		l.group.Release()
	}
	for _, b := range []*wgpu.Buffer{c.uniform, c.staging} {
		if b != nil {
			b.Release()
		}
	}
	if c.dev != nil {
		c.dev.Release()
	}
	if c.adapter != nil {
		c.adapter.Release()
	}
	c.instance.Release()
}

// Name returns the name of the graphics card.
func (c *Card) Name() string { return c.name }

// Worth tells package grad which operations are large enough for the card.
func (c *Card) Worth() int64 { return c.least }

// Alloc reserves memory for n values. Package grad calls it.
func (c *Card) Alloc(n int) (device.Memory, error) {
	c.mu.Lock()
	defer c.mu.Unlock()
	m, err := c.alloc(n)
	if err != nil {
		return nil, err
	}
	return m, nil
}

func (c *Card) alloc(n int) (*memory, error) {
	if c.closed {
		return nil, ErrClosed
	}
	c.dropped.mu.Lock()
	for _, d := range c.dropped.list {
		c.free[d.n] = append(c.free[d.n], d.buffer)
	}
	c.dropped.list = c.dropped.list[:0]
	c.dropped.mu.Unlock()
	n = max(n, 1)
	room := (n + 3) / 4 * 4 // kernels use four values at a time
	if uint64(room) > c.largest/4 {
		return nil, fmt.Errorf("gpu: %w: %d MB at once, %s allows %d", ErrMemory, room>>18, c.name, c.largest>>20)
	}
	if l := c.spare[n]; len(l) > 0 {
		c.spare[n] = l[:len(l)-1]
		return l[len(l)-1], nil
	}
	m := &memory{n: n}
	if l := c.free[room]; len(l) > 0 {
		m.buffer, c.free[room] = l[len(l)-1], l[:len(l)-1]
		m.batch = c.batch // it may still be in use
	} else {
		b, err := c.dev.CreateBuffer(&wgpu.BufferDescriptor{Size: uint64(4 * room), Usage: wgpu.BufferUsageStorage | wgpu.BufferUsageCopyDst | wgpu.BufferUsageCopySrc})
		if err != nil {
			return nil, refused(err)
		}
		m.buffer = b
	}
	runtime.AddCleanup(m, func(s sized) {
		d := c.dropped
		d.mu.Lock()
		d.list = append(d.list, s)
		d.mu.Unlock()
	}, sized{room, m.buffer})
	return m, nil
}

func bytes(x []float32) []byte {
	if len(x) == 0 {
		return nil
	}
	return unsafe.Slice((*byte)(unsafe.Pointer(&x[0])), 4*len(x))
}

// Write copies values to the card. Package grad calls it.
func (c *Card) Write(to device.Memory, x []float32) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return ErrClosed
	}
	m := to.(*memory)
	if m.batch == c.batch { // kernels that wait need the old values
		if err := c.send(); err != nil {
			return err
		}
	}
	if len(x) == 0 {
		return nil
	}
	return c.queue.WriteBuffer(m.buffer, 0, bytes(x))
}

// Read waits for all kernels and copies the results. Package grad calls it.
func (c *Card) Read(x [][]float32, from []device.Memory) error {
	c.mu.Lock()
	defer c.mu.Unlock()
	if c.closed {
		return ErrClosed
	}
	for len(x) > 0 {
		// As many as fit into one buffer.
		count, size := 0, uint64(0)
		for count < len(x) && (count == 0 || size+uint64(4*len(x[count])) <= c.largest) {
			size += uint64(4 * len(x[count]))
			count++
		}
		if err := c.read(x[:count], from[:count], size); err != nil {
			return err
		}
		x, from = x[count:], from[count:]
	}
	return nil
}

func (c *Card) read(x [][]float32, from []device.Memory, size uint64) error {
	if size == 0 {
		return nil
	}
	if c.staging == nil || c.staging.Size() < size {
		if c.staging != nil {
			c.staging.Release()
			c.staging = nil
		}
		b, err := c.dev.CreateBuffer(&wgpu.BufferDescriptor{Label: "results", Size: size, Usage: wgpu.BufferUsageMapRead | wgpu.BufferUsageCopyDst})
		if err != nil {
			return refused(err)
		}
		c.staging = b
	}
	if err := c.begin(); err != nil {
		return err
	}
	if err := c.endPass(); err != nil {
		return err
	}
	at := uint64(0)
	for i, m := range from {
		if n := uint64(4 * len(x[i])); n > 0 {
			c.encoder.CopyBufferToBuffer(m.(*memory).buffer, 0, c.staging, at, n)
			at += n
		}
	}
	if err := c.send(); err != nil {
		return err
	}
	c.ahead = early
	if err := c.staging.Map(context.Background(), wgpu.MapModeRead, 0, size); err != nil {
		return fmt.Errorf("gpu: reading results: %w", err)
	}
	r, err := c.staging.MappedRange(0, size)
	if err == nil {
		b := r.Bytes()
		for _, x := range x {
			b = b[copy(bytes(x), b):]
		}
	}
	return errors.Join(err, c.staging.Unmap())
}

// begin starts to collect kernels.
func (c *Card) begin() error {
	if c.encoder != nil {
		return nil
	}
	e, err := c.dev.CreateCommandEncoder(nil)
	if err != nil {
		return fmt.Errorf("gpu: %w", err)
	}
	c.encoder = e
	return nil
}

func (c *Card) endPass() error {
	if c.pass == nil {
		return nil
	}
	err := c.pass.End()
	c.pass = nil
	if err != nil {
		return fmt.Errorf("gpu: %w", err)
	}
	return nil
}

// send lets the card run the kernels that were collected.
func (c *Card) send() error {
	if c.encoder == nil {
		return nil
	}
	err := c.endPass()
	e := c.encoder
	c.encoder = nil
	c.batch++
	defer func() {
		for _, g := range c.groups {
			g.Release()
		}
		clear(c.groups)
		c.groups, c.settings = c.groups[:0], c.settings[:0]
	}()
	if err != nil {
		return err
	}
	commands, err := e.Finish()
	if err != nil {
		return fmt.Errorf("gpu: %w", err)
	}
	if len(c.settings) > 0 {
		if err := c.queue.WriteBuffer(c.uniform, 0, c.settings); err != nil {
			return fmt.Errorf("gpu: %w", err)
		}
	}
	if _, err := c.queue.Submit(commands); err != nil {
		return fmt.Errorf("gpu: %w", err)
	}
	return nil
}

// layout returns the description of the memories of a shader: w for one that is
// written, r for one that is read.
func (c *Card) layout(access string) (layout, error) {
	if l, ok := c.layouts[access]; ok {
		return l, nil
	}
	var entries []gputypes.BindGroupLayoutEntry
	for i, a := range access {
		kind := gputypes.BufferBindingTypeReadOnlyStorage
		if a == 'w' {
			kind = gputypes.BufferBindingTypeStorage
		}
		entries = append(entries, gputypes.BindGroupLayoutEntry{Binding: uint32(i), Visibility: wgpu.ShaderStageCompute, Buffer: &gputypes.BufferBindingLayout{Type: kind}})
	}
	entries = append(entries, gputypes.BindGroupLayoutEntry{Binding: uint32(len(access)), Visibility: wgpu.ShaderStageCompute,
		Buffer: &gputypes.BufferBindingLayout{Type: gputypes.BufferBindingTypeUniform, HasDynamicOffset: true, MinBindingSize: slotSize}})
	g, err := c.dev.CreateBindGroupLayout(&wgpu.BindGroupLayoutDescriptor{Label: access, Entries: entries})
	if err != nil {
		return layout{}, fmt.Errorf("gpu: %w", err)
	}
	p, err := c.dev.CreatePipelineLayout(&wgpu.PipelineLayoutDescriptor{Label: access, BindGroupLayouts: []*wgpu.BindGroupLayout{g}})
	if err != nil {
		g.Release()
		return layout{}, fmt.Errorf("gpu: %w", err)
	}
	c.layouts[access] = layout{g, p}
	return c.layouts[access], nil
}

// shader compiles a program on its first use.
func (c *Card) shader(name, access string, code func() string) (*shader, error) {
	if s := c.shaders[name]; s != nil {
		return s, nil
	}
	l, err := c.layout(access)
	if err != nil {
		return nil, err
	}
	m, err := c.dev.CreateShaderModule(&wgpu.ShaderModuleDescriptor{Label: name, WGSL: code()})
	if err != nil {
		return nil, fmt.Errorf("gpu: kernel %s: %w", name, err)
	}
	line, err := c.dev.CreateComputePipeline(&wgpu.ComputePipelineDescriptor{Label: name, Layout: l.line, Module: m, EntryPoint: "main"})
	if err != nil {
		m.Release()
		return nil, fmt.Errorf("gpu: kernel %s: %w", name, err)
	}
	c.shaders[name] = &shader{m, line, l}
	return c.shaders[name], nil
}

// start adds a run of a shader to those that wait.
func (c *Card) start(s *shader, memories []*memory, ints []int, floats []float32, x, y, z int) error {
	if len(c.groups) == c.ahead {
		if err := c.send(); err != nil {
			return err
		}
		c.ahead = min(2*c.ahead, slots)
	}
	if err := c.begin(); err != nil {
		return err
	}
	if c.pass == nil {
		p, err := c.encoder.BeginComputePass(nil)
		if err != nil {
			return fmt.Errorf("gpu: %w", err)
		}
		c.pass = p
	}
	entries := make([]wgpu.BindGroupEntry, 0, len(memories)+1)
	for i, m := range memories {
		m.batch = c.batch
		entries = append(entries, wgpu.BindGroupEntry{Binding: uint32(i), Buffer: m.buffer, Size: uint64((m.n + 3) / 4 * 16)})
	}
	entries = append(entries, wgpu.BindGroupEntry{Binding: uint32(len(memories)), Buffer: c.uniform, Size: slotSize})
	g, err := c.dev.CreateBindGroup(&wgpu.BindGroupDescriptor{Layout: s.layout.group, Entries: entries})
	if err != nil {
		return fmt.Errorf("gpu: %w", err)
	}
	c.groups = append(c.groups, g)
	at := len(c.settings)
	c.settings = c.settings[:at+slotSize]
	slot := c.settings[at:]
	clear(slot)
	whole := unsafe.Slice((*int32)(unsafe.Pointer(&slot[0])), maxInts)
	for i, v := range ints {
		whole[i] = int32(v)
	}
	copy(unsafe.Slice((*float32)(unsafe.Pointer(&slot[4*maxInts])), 4), floats)
	c.pass.SetPipeline(s.line)
	c.pass.SetBindGroup(0, g, []uint32{uint32(at)})
	c.pass.Dispatch(uint32(x), uint32(y), uint32(z))
	return nil
}
