// Package gguf reads and writes GGUF, the usual file format for language models whose
// weights are rounded to a few bits.
//
// Layout, little-endian: "GGUF", the version, the number of tensors and of settings, the
// settings, a list of the tensors, and their data at multiples of an alignment. Shapes
// start with the dimension whose values are neighbors; Tensor.Shape has the usual order.
//
// The weights stay in the file until a row is read. Malformed files produce errors, never
// panics; see FuzzRead.
package gguf

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"slices"
)

// ErrCorrupt reports a malformed file.
var ErrCorrupt = errors.New("gguf: corrupt file")

// ErrUnsupported reports a file with parts that this package does not know.
var ErrUnsupported = errors.New("gguf: unsupported")

const (
	magic     = 0x46554747
	alignment = 32
	maxName   = 1 << 16
)

// Tensor describes one tensor in the file.
type Tensor struct {
	Name  string
	Type  Type
	Shape []int
	begin int64 // position in the file
}

// Rows returns the number of rows, and the length of one, which is the last dimension.
func (t Tensor) Rows() (rows, length int) {
	rows, length = 1, t.Shape[len(t.Shape)-1]
	for _, d := range t.Shape[:len(t.Shape)-1] {
		rows *= d
	}
	return rows, length
}

// File is an open GGUF file. Goroutines may use it at the same time.
type File struct {
	// Values holds the settings as int64, float64, bool, string, []int64, []float64,
	// []bool or []string.
	Values  map[string]any
	tensors map[string]Tensor
	r       io.ReaderAt
	closer  io.Closer
}

// Open opens a file and reads its settings.
func Open(path string) (*File, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	st, err := f.Stat()
	if err != nil {
		_ = f.Close()
		return nil, err
	}
	g, err := Read(f, st.Size())
	if err != nil {
		_ = f.Close()
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	g.closer = f
	return g, nil
}

// Close closes the file if Open opened it.
func (f *File) Close() error {
	if f.closer == nil {
		return nil
	}
	return f.closer.Close()
}

// reader reads numbers and remembers the first error and the position.
type reader struct {
	r    *bufio.Reader
	at   int64
	size int64
	err  error
}

func (r *reader) fail(format string, args ...any) {
	if r.err == nil {
		r.err = fmt.Errorf("%w: %s", ErrCorrupt, fmt.Sprintf(format, args...))
	}
}

// fits checks that n things of at least size bytes can still follow.
func (r *reader) fits(n uint64, size int64) bool {
	if r.err == nil && n > uint64((r.size-r.at)/size) {
		r.fail("%d entries at byte %d are more than the file has", n, r.at)
	}
	return r.err == nil
}

func (r *reader) bytes(b []byte) {
	if r.err != nil {
		return
	}
	n, err := io.ReadFull(r.r, b)
	r.at += int64(n)
	if err != nil {
		r.fail("byte %d: %v", r.at, err)
	}
}

// number reads n bytes.
func (r *reader) number(n int) uint64 {
	var b [8]byte
	r.bytes(b[:n])
	return binary.LittleEndian.Uint64(b[:])
}

func (r *reader) text() string {
	n := r.number(8)
	if !r.fits(n, 1) {
		return ""
	}
	b := make([]byte, n)
	r.bytes(b)
	return string(b)
}

// The types of settings.
const (
	kindUint8 = iota
	kindInt8
	kindUint16
	kindInt16
	kindUint32
	kindInt32
	kindFloat32
	kindBool
	kindString
	kindArray
	kindUint64
	kindInt64
	kindFloat64
)

var kindSize = [...]int{1, 1, 2, 2, 4, 4, 4, 1, 8, 12, 8, 8, 8}

func (r *reader) integer(kind uint64) int64 {
	v := r.number(kindSize[kind])
	switch kind {
	case kindInt8:
		return int64(int8(v))
	case kindInt16:
		return int64(int16(v))
	case kindInt32:
		return int64(int32(v))
	}
	return int64(v)
}

func (r *reader) float(kind uint64) float64 {
	if kind == kindFloat32 {
		return float64(math.Float32frombits(uint32(r.number(4))))
	}
	return math.Float64frombits(r.number(8))
}

func (r *reader) value() any {
	kind := r.number(4)
	if kind == kindArray {
		return r.array()
	}
	switch v := r.list(kind, 1).(type) {
	case []int64:
		return v[0]
	case []float64:
		return v[0]
	case []bool:
		return v[0]
	case []string:
		return v[0]
	}
	return nil
}

func (r *reader) array() any {
	kind, n := r.number(4), r.number(8)
	if kind == kindArray {
		if r.err == nil {
			r.err = fmt.Errorf("%w: lists of lists", ErrUnsupported)
		}
		return nil
	}
	return r.list(kind, n)
}

// list reads n values of a kind.
func (r *reader) list(kind, n uint64) any {
	if kind >= uint64(len(kindSize)) {
		r.fail("setting of type %d", kind)
	}
	if r.err != nil || !r.fits(n, int64(kindSize[kind])) {
		return nil
	}
	switch kind {
	case kindString:
		return fill(r, n, r.text)
	case kindBool:
		return fill(r, n, func() bool { return r.number(1) != 0 })
	case kindFloat32, kindFloat64:
		return fill(r, n, func() float64 { return r.float(kind) })
	}
	return fill(r, n, func() int64 { return r.integer(kind) })
}

func fill[T any](r *reader, n uint64, next func() T) []T {
	out := make([]T, n)
	for i := range out {
		if r.err != nil {
			break
		}
		out[i] = next()
	}
	return out
}

// Read reads the settings of a file of the given size.
func Read(from io.ReaderAt, size int64) (*File, error) {
	r := &reader{r: bufio.NewReaderSize(io.NewSectionReader(from, 0, size), 1<<16), size: size}
	if r.number(4) != magic || r.err != nil {
		return nil, fmt.Errorf("%w: it does not start with GGUF", ErrCorrupt)
	}
	if v := r.number(4); r.err == nil && v != 2 && v != 3 {
		return nil, fmt.Errorf("%w: version %d", ErrUnsupported, v)
	}
	tensors, settings := r.number(8), r.number(8)
	f := &File{Values: map[string]any{}, tensors: map[string]Tensor{}, r: from}
	if r.fits(settings, 13) {
		for range settings {
			key := r.text()
			if f.Values[key] = r.value(); r.err != nil {
				return nil, fmt.Errorf("setting %.100q: %w", key, r.err)
			}
		}
	}
	r.fits(tensors, 32)
	var list []Tensor
	for i := uint64(0); i < tensors && r.err == nil; i++ {
		list = append(list, r.tensor())
	}
	if r.err != nil {
		return nil, r.err
	}
	align := f.Int("general.alignment", alignment)
	if align < 1 || align > 1<<20 {
		return nil, fmt.Errorf("%w: alignment %d", ErrCorrupt, align)
	}
	start := (r.at + int64(align) - 1) / int64(align) * int64(align)
	for _, t := range list {
		if _, ok := f.tensors[t.Name]; ok {
			return nil, fmt.Errorf("%w: tensor %.100q exists twice", ErrCorrupt, t.Name)
		}
		rows, length := t.Rows()
		need := int64(rows) * int64(t.Type.Bytes(length))
		if t.begin > size || start+t.begin > size-need {
			return nil, fmt.Errorf("%w: tensor %.100q lies outside the file", ErrCorrupt, t.Name)
		}
		t.begin += start
		f.tensors[t.Name] = t
	}
	return f, nil
}

func (r *reader) tensor() Tensor {
	t := Tensor{Name: r.text()}
	dims := r.number(4)
	if len(t.Name) > maxName || dims < 1 || dims > 4 {
		r.fail("tensor %.100q with %d dimensions", t.Name, dims)
		return t
	}
	left := uint64(r.size) * 8 // no type has less than one bit per value
	for range dims {
		d := r.number(8)
		if d < 1 || d > left {
			r.fail("tensor %.100q is larger than the file", t.Name)
			return t
		}
		left /= d
		t.Shape = append(t.Shape, int(d))
	}
	t.Type = Type(r.number(4))
	begin := r.number(8)
	if begin > uint64(r.size) {
		r.fail("tensor %.100q lies outside the file", t.Name)
		return t
	}
	t.begin = int64(begin)
	if l, ok := layouts[t.Type]; !ok {
		if r.err == nil {
			r.err = fmt.Errorf("%w: tensor %.100q has type %d", ErrUnsupported, t.Name, t.Type)
		}
	} else if t.Shape[0]%l.values != 0 {
		r.fail("tensor %.100q: rows of %d values do not fit %v", t.Name, t.Shape[0], t.Type)
	}
	slices.Reverse(t.Shape)
	return t
}

// Tensor returns a tensor by name.
func (f *File) Tensor(name string) (Tensor, bool) {
	t, ok := f.tensors[name]
	return t, ok
}

// Names returns the names of all tensors in order of the alphabet.
func (f *File) Names() []string {
	var out []string
	for name := range f.tensors {
		out = append(out, name)
	}
	slices.Sort(out)
	return out
}

// Bytes reads n rows from number row on as they are in the file. It uses the memory of buffer
// if that is enough.
func (f *File) Bytes(t Tensor, row, n int, buffer []byte) ([]byte, error) {
	rows, length := t.Rows()
	if row < 0 || n < 0 || row+n > rows {
		return nil, fmt.Errorf("gguf: tensor %q has no rows %d to %d", t.Name, row, row+n)
	}
	size := t.Type.Bytes(length)
	buffer = slices.Grow(buffer[:0], n*size)[:n*size]
	if k, err := f.r.ReadAt(buffer, t.begin+int64(row)*int64(size)); k < len(buffer) {
		return nil, fmt.Errorf("%w: reading %q: %v", ErrCorrupt, t.Name, err)
	}
	return buffer, nil
}

// Int returns a setting, or other if there is none.
func (f *File) Int(key string, other int) int { return int(get(f, key, int64(other))) }

// Float returns a setting, or other if there is none.
func (f *File) Float(key string, other float64) float64 {
	if v, ok := f.Values[key].(int64); ok {
		return float64(v)
	}
	return get(f, key, other)
}

// Bool returns a setting, or other if there is none.
func (f *File) Bool(key string, other bool) bool { return get(f, key, other) }

// Text returns a setting, or "" if there is none.
func (f *File) Text(key string) string { return get(f, key, "") }

// Texts, Ints and Floats return lists, or nil if there is none.
func (f *File) Texts(key string) []string   { return get[[]string](f, key, nil) }
func (f *File) Ints(key string) []int64     { return get[[]int64](f, key, nil) }
func (f *File) Floats(key string) []float64 { return get[[]float64](f, key, nil) }

func get[T any](f *File, key string, other T) T {
	if v, ok := f.Values[key].(T); ok {
		return v
	}
	return other
}
