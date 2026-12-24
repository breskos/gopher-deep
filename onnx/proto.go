package onnx

import (
	"encoding/binary"
	"math"
)

// message is an encoded protobuf message. The numbers of the fields are those
// of onnx.proto.
type message []byte

func (m *message) tag(field, wire int) { *m = binary.AppendUvarint(*m, uint64(field<<3|wire)) }

func (m *message) int(field int, v int64) {
	m.tag(field, 0)
	*m = binary.AppendUvarint(*m, uint64(v))
}

func (m *message) float(field int, v float32) {
	m.tag(field, 5)
	*m = binary.LittleEndian.AppendUint32(*m, math.Float32bits(v))
}

func (m *message) bytes(field int, v []byte) {
	m.tag(field, 2)
	*m = binary.AppendUvarint(*m, uint64(len(v)))
	*m = append(*m, v...)
}

func (m *message) string(field int, v string) { m.bytes(field, []byte(v)) }

// The types of values in ONNX.
const (
	typeFloat = 1
	typeInt   = 7
)

// values is a parameter or constant.
type values struct {
	shape []int
	data  []float32
}

// attribute is a setting of an operator: an int, float32, string or []int.
type attribute struct {
	name  string
	value any
}

func (a attribute) encode() message {
	var m message
	m.string(1, a.name)
	switch v := a.value.(type) {
	case float32:
		m.float(2, v)
		m.int(20, 1)
	case int:
		m.int(3, int64(v))
		m.int(20, 2)
	case string:
		m.string(4, v)
		m.int(20, 3)
	case []int:
		for _, i := range v {
			m.int(8, int64(i))
		}
		m.int(20, 7)
	}
	return m
}

// node adds an operator with one output.
func (g *graph) node(op string, in []string, out string, attributes ...attribute) {
	var m message
	for _, name := range in {
		m.string(1, name)
	}
	m.string(2, out)
	m.string(3, out)
	m.string(4, op)
	for _, a := range attributes {
		m.bytes(5, a.encode())
	}
	g.nodes = append(g.nodes, m)
}

// floats stores a constant and returns its name.
func (g *graph) floats(name string, v values) string {
	var m message
	for _, d := range v.shape {
		m.int(1, int64(d))
	}
	m.int(2, typeFloat)
	m.string(8, name)
	raw := make([]byte, 0, 4*len(v.data))
	for _, f := range v.data {
		raw = binary.LittleEndian.AppendUint32(raw, math.Float32bits(f))
	}
	m.bytes(9, raw)
	g.constants = append(g.constants, m)
	return name
}

// ints stores a row of whole numbers and returns its name.
func (g *graph) ints(v ...int) string {
	var m message
	m.int(1, int64(len(v)))
	m.int(2, typeInt)
	name := g.name("shape")
	m.string(8, name)
	var raw []byte
	for _, i := range v {
		raw = binary.LittleEndian.AppendUint64(raw, uint64(i))
	}
	m.bytes(9, raw)
	g.constants = append(g.constants, m)
	return name
}

// describe encodes the name, type and shape of an input or output.
func describe(name string, kind int, shape []int) message {
	var dims, d message
	d.string(2, "batch")
	dims.bytes(1, d)
	for _, n := range shape {
		var d message
		d.int(1, int64(n))
		dims.bytes(1, d)
	}
	var tensor, typ, m message
	tensor.int(1, int64(kind))
	tensor.bytes(2, dims)
	typ.bytes(1, tensor)
	m.string(1, name)
	m.bytes(2, typ)
	return m
}

func (g *graph) encode(in result, kind int, out []int) message {
	var m message
	for _, n := range g.nodes {
		m.bytes(1, n)
	}
	m.string(2, "gopher-deep")
	for _, c := range g.constants {
		m.bytes(5, c)
	}
	m.bytes(11, describe(in.name, kind, in.shape))
	m.bytes(12, describe("output", typeFloat, out))
	return m
}

// small stores a whole number with 8 or 16 bits and returns its name.
func (g *graph) small(kind, v int) string {
	var m message
	m.int(2, int64(kind))
	name := g.name("zero")
	m.string(8, name)
	raw := []byte{byte(v)}
	if kind == kindUint16 || kind == kindInt16 {
		raw = binary.LittleEndian.AppendUint16(nil, uint16(v))
	}
	m.bytes(9, raw)
	g.constants = append(g.constants, m)
	return name
}

// twice adds an operator with two results and returns their names.
func (g *graph) twice(op string, in []string, attributes ...attribute) (a, b string) {
	a, b = g.name(op), g.name(op)
	g.node(op, in, a, attributes...)
	g.nodes[len(g.nodes)-1].string(2, b)
	return a, b
}
