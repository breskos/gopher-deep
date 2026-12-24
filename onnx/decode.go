package onnx

import (
	"encoding/binary"
	"errors"
	"fmt"
	"math"
	"slices"

	"github.com/breskos/gopher-deep/internal/safetensors"
)

// ErrFormat is returned for files that are damaged or not in the ONNX format.
var ErrFormat = errors.New("invalid file")

// entry is a field of a protobuf message. number holds values of a fixed size,
// data those with a length.
type entry struct {
	id, wire int
	number   uint64
	data     []byte
}

// entries splits a message into its fields.
func entries(b []byte) ([]entry, error) {
	var out []entry
	for len(b) > 0 {
		tag, n := binary.Uvarint(b)
		if n <= 0 || tag>>3 == 0 || tag>>3 > 1<<29 {
			return nil, ErrFormat
		}
		b = b[n:]
		e := entry{id: int(tag >> 3), wire: int(tag & 7)}
		switch e.wire {
		case 0:
			if e.number, n = binary.Uvarint(b); n <= 0 {
				return nil, ErrFormat
			}
			b = b[n:]
		case 1:
			if len(b) < 8 {
				return nil, ErrFormat
			}
			e.number, b = binary.LittleEndian.Uint64(b), b[8:]
		case 2:
			size, n := binary.Uvarint(b)
			if n <= 0 || size > uint64(len(b)-n) {
				return nil, ErrFormat
			}
			e.data, b = b[n:n+int(size)], b[n+int(size):]
		case 5:
			if len(b) < 4 {
				return nil, ErrFormat
			}
			e.number, b = uint64(binary.LittleEndian.Uint32(b)), b[4:]
		default:
			return nil, ErrFormat
		}
		out = append(out, e)
	}
	return out, nil
}

// whole returns the whole numbers in a field, which can be packed together.
func (e entry) whole() ([]int64, error) {
	if e.wire == 0 {
		return []int64{int64(e.number)}, nil
	}
	var out []int64
	for b := e.data; len(b) > 0; {
		v, n := binary.Uvarint(b)
		if n <= 0 {
			return nil, ErrFormat
		}
		out, b = append(out, int64(v)), b[n:]
	}
	return out, nil
}

// fractions returns the float32 values in a field.
func (e entry) fractions() ([]float32, error) {
	if e.wire == 5 {
		return []float32{math.Float32frombits(uint32(e.number))}, nil
	}
	if len(e.data)%4 != 0 {
		return nil, ErrFormat
	}
	out := make([]float32, len(e.data)/4)
	for i := range out {
		out[i] = math.Float32frombits(binary.LittleEndian.Uint32(e.data[4*i:]))
	}
	return out, nil
}

// operator is a node of the graph in a file.
type operator struct {
	op, name string
	in, out  []string
	settings map[string]setting
}

// setting is an attribute of an operator.
type setting struct {
	f      float32
	i      int64
	s      string
	t      *array
	floats []float32
	ints   []int64
	words  []string
	graph  bool // it contains other operators
}

func (o operator) int(name string, otherwise int) int {
	if a, ok := o.settings[name]; ok {
		return int(clampInt(a.i))
	}
	return otherwise
}

func (o operator) float(name string, otherwise float64) float64 {
	if a, ok := o.settings[name]; ok {
		return float64(a.f)
	}
	return otherwise
}

func (o operator) text(name, otherwise string) string {
	if a, ok := o.settings[name]; ok {
		return a.s
	}
	return otherwise
}

func (o operator) ints(name string) ([]int, bool) {
	a, ok := o.settings[name]
	return toInts(a.ints), ok
}

// clampInt keeps numbers such as "until the end" in the range of int on every
// computer.
func clampInt(v int64) int64 { return max(-math.MaxInt32, min(v, math.MaxInt32)) }

func toInts(v []int64) []int {
	out := make([]int, len(v))
	for i := range v {
		out[i] = int(clampInt(v[i]))
	}
	return out
}

// port is an input or output of a file.
type port struct {
	name  string
	kind  int
	shape []int // 0 for a free dimension; nil if the file does not tell
	known bool
}

// file is the content of an ONNX file.
type file struct {
	version  int // of the operators
	nodes    []operator
	weights  map[string]*array
	inputs   []port
	outputs  []port
	metadata map[string]string
}

// external reads weights stored in another file.
type external func(name string, offset, length int64) ([]byte, error)

func decodeFile(b []byte, load external) (*file, error) {
	f := &file{weights: map[string]*array{}, metadata: map[string]string{}}
	all, err := entries(b)
	if err != nil {
		return nil, err
	}
	found := false
	for _, e := range all {
		switch e.id {
		case 7:
			found = true
			err = f.graph(e.data, load)
		case 8:
			err = f.operators(e.data)
		case 14:
			var pair []entry
			if pair, err = entries(e.data); err == nil {
				f.metadata[text(pair, 1)] = text(pair, 2)
			}
		}
		if err != nil {
			return nil, err
		}
	}
	if !found {
		return nil, fmt.Errorf("%w: no graph", ErrFormat)
	}
	return f, nil
}

func text(all []entry, id int) string {
	for _, e := range all {
		if e.id == id {
			return string(e.data)
		}
	}
	return ""
}

func (f *file) operators(b []byte) error {
	all, err := entries(b)
	if err != nil {
		return err
	}
	if domain := text(all, 1); domain != "" && domain != "ai.onnx" {
		return nil
	}
	for _, e := range all {
		if e.id == 2 {
			f.version = int(clampInt(int64(e.number)))
		}
	}
	return nil
}

func (f *file) graph(b []byte, load external) error {
	all, err := entries(b)
	if err != nil {
		return err
	}
	for _, e := range all {
		switch e.id {
		case 1:
			var o operator
			if o, err = decodeOperator(e.data, load); err == nil {
				f.nodes = append(f.nodes, o)
			}
		case 5:
			var name string
			var a *array
			if name, a, err = decodeArray(e.data, load); err == nil {
				f.weights[name] = a
			}
		case 11, 12:
			var p port
			if p, err = decodePort(e.data); err != nil {
				break
			}
			if e.id == 11 {
				f.inputs = append(f.inputs, p)
			} else {
				f.outputs = append(f.outputs, p)
			}
		case 15:
			err = fmt.Errorf("%w: sparse weights", ErrUnsupported)
		}
		if err != nil {
			return err
		}
	}
	// Old files list the weights among the inputs, too.
	f.inputs = slices.DeleteFunc(f.inputs, func(p port) bool { return f.weights[p.name] != nil })
	return nil
}

func decodeOperator(b []byte, load external) (operator, error) {
	o := operator{settings: map[string]setting{}}
	all, err := entries(b)
	if err != nil {
		return o, err
	}
	for _, e := range all {
		switch e.id {
		case 1:
			o.in = append(o.in, string(e.data))
		case 2:
			o.out = append(o.out, string(e.data))
		case 5:
			name, a, err := decodeSetting(e.data, load)
			if err != nil {
				return o, err
			}
			o.settings[name] = a
		}
	}
	o.name, o.op = text(all, 3), text(all, 4)
	if domain := text(all, 7); domain != "" && domain != "ai.onnx" {
		o.op = domain + "." + o.op
	}
	return o, nil
}

func decodeSetting(b []byte, load external) (name string, a setting, err error) {
	all, err := entries(b)
	if err != nil {
		return "", a, err
	}
	for _, e := range all {
		switch e.id {
		case 2:
			a.f = math.Float32frombits(uint32(e.number))
		case 3:
			a.i = int64(e.number)
		case 4:
			a.s = string(e.data)
		case 5:
			if _, a.t, err = decodeArray(e.data, load); err != nil {
				return "", a, err
			}
		case 9:
			a.words = append(a.words, string(e.data))
		case 6, 10, 11:
			a.graph = true
		case 7:
			v, err := e.fractions()
			if err != nil {
				return "", a, err
			}
			a.floats = append(a.floats, v...)
		case 8:
			v, err := e.whole()
			if err != nil {
				return "", a, err
			}
			a.ints = append(a.ints, v...)
		}
	}
	return text(all, 1), a, nil
}

// types of values in tensors
const (
	kindFloat, kindUint8, kindInt8, kindUint16, kindInt16, kindInt32, kindInt64, kindBool, kindHalf, kindDouble, kindBrain = 1, 2, 3, 4, 5, 6, 7, 9, 10, 11, 16
)

func decodeArray(b []byte, load external) (string, *array, error) {
	all, err := entries(b)
	if err != nil {
		return "", nil, err
	}
	a := &array{}
	name, kind, outside := text(all, 8), 0, false
	var raw []byte
	var ints []int64
	var floats []float32
	where := map[string]string{}
	for _, e := range all {
		switch e.id {
		case 1, 5, 7:
			v, err := e.whole()
			if err != nil {
				return "", nil, err
			}
			if e.id != 1 {
				ints = append(ints, v...)
				continue
			}
			for _, d := range v {
				if d < 0 || d >= batch {
					return "", nil, fmt.Errorf("%w: %s has a dimension of %d", ErrFormat, name, d)
				}
				a.shape = append(a.shape, int(d))
			}
		case 2:
			kind = int(clampInt(int64(e.number)))
		case 4:
			v, err := e.fractions()
			if err != nil {
				return "", nil, err
			}
			floats = append(floats, v...)
		case 9:
			raw = e.data
		case 10:
			for i := 0; i+8 <= len(e.data); i += 8 {
				floats = append(floats, float32(math.Float64frombits(binary.LittleEndian.Uint64(e.data[i:]))))
			}
		case 13:
			pair, err := entries(e.data)
			if err != nil {
				return "", nil, err
			}
			where[text(pair, 1)] = text(pair, 2)
		case 14:
			outside = e.number == 1
		}
	}
	size, err := count(a.shape)
	if err != nil {
		return "", nil, fmt.Errorf("%w: %s", err, name)
	}
	width := map[int]int{kindFloat: 4, kindUint8: 1, kindInt8: 1, kindUint16: 2, kindInt16: 2, kindInt32: 4, kindInt64: 8, kindBool: 1, kindHalf: 2, kindDouble: 8, kindBrain: 2}[kind]
	if width == 0 {
		return "", nil, fmt.Errorf("%w: %s has values of type %d", ErrUnsupported, name, kind)
	}
	if outside {
		if raw, err = loadOutside(where, load, int64(size)*int64(width)); err != nil {
			return "", nil, fmt.Errorf("weights %s: %w", name, err)
		}
	}
	a.kind = kind
	a.whole = kind != kindFloat && kind != kindHalf && kind != kindDouble && kind != kindBrain
	switch {
	case raw != nil:
		if len(raw) != size*width {
			return "", nil, fmt.Errorf("%w: %s has %d bytes, the shape %v needs %d", ErrFormat, name, len(raw), a.shape, size*width)
		}
		a.unpack(raw, kind, size, width)
	case a.whole:
		a.ints = ints
	case kind == kindHalf || kind == kindBrain:
		for _, v := range ints {
			a.floats = append(a.floats, half(uint16(v), kind))
		}
	default:
		a.floats = floats
	}
	if len(a.ints)+len(a.floats) != size {
		return "", nil, fmt.Errorf("%w: %s has %d values, the shape %v needs %d", ErrFormat, name, len(a.ints)+len(a.floats), a.shape, size)
	}
	return name, a, nil
}

func half(v uint16, kind int) float32 {
	if kind == kindBrain {
		return math.Float32frombits(uint32(v) << 16)
	}
	return safetensors.Float16ToFloat32(v)
}

func (a *array) unpack(raw []byte, kind, size, width int) {
	if a.whole {
		a.ints = make([]int64, size)
	} else {
		a.floats = make([]float32, size)
	}
	for i := range size {
		b := raw[i*width:]
		switch kind {
		case kindFloat:
			a.floats[i] = math.Float32frombits(binary.LittleEndian.Uint32(b))
		case kindDouble:
			a.floats[i] = float32(math.Float64frombits(binary.LittleEndian.Uint64(b)))
		case kindHalf, kindBrain:
			a.floats[i] = half(binary.LittleEndian.Uint16(b), kind)
		case kindInt64:
			a.ints[i] = int64(binary.LittleEndian.Uint64(b))
		case kindInt32:
			a.ints[i] = int64(int32(binary.LittleEndian.Uint32(b)))
		case kindInt8:
			a.ints[i] = int64(int8(b[0]))
		case kindUint16:
			a.ints[i] = int64(binary.LittleEndian.Uint16(b))
		case kindInt16:
			a.ints[i] = int64(int16(binary.LittleEndian.Uint16(b)))
		default:
			a.ints[i] = int64(b[0])
		}
	}
}

func decodePort(b []byte) (port, error) {
	var p port
	all, err := entries(b)
	if err != nil {
		return p, err
	}
	p.name = text(all, 1)
	inner := func(b string) []entry { // errors leave the shape unknown
		e, _ := entries([]byte(b))
		return e
	}
	tensor := inner(text(inner(text(all, 2)), 1))
	for _, e := range tensor {
		switch e.id {
		case 1:
			p.kind = int(clampInt(int64(e.number)))
		case 2:
			p.known = true
			for _, d := range inner(string(e.data)) {
				if d.id != 1 {
					continue
				}
				size := 0
				for _, v := range inner(string(d.data)) {
					if v.id == 1 && v.number > 0 && v.number < batch {
						size = int(v.number)
					}
				}
				p.shape = append(p.shape, size)
			}
		}
	}
	return p, nil
}
