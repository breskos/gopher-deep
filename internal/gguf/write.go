package gguf

import (
	"bytes"
	"encoding/binary"
	"fmt"
	"io"
	"maps"
	"slices"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Entry is a tensor for Write. Data has the bytes of the type, see Encode.
type Entry struct {
	Name  string
	Type  Type
	Shape []int
	Data  []byte
}

// Write writes a file. The settings have the types of File.Values.
func Write(w io.Writer, values map[string]any, entries []Entry) error {
	var b bytes.Buffer
	number := func(n int, v uint64) { b.Write(binary.LittleEndian.AppendUint64(nil, v)[:n]) }
	text := func(s string) { number(8, uint64(len(s))); b.WriteString(s) }
	float := func(v float64) { _ = binary.Write(&b, binary.LittleEndian, v) }
	truth := func(v bool) { _ = binary.Write(&b, binary.LittleEndian, v) }
	list := func(kind uint64, n int) { number(4, kindArray); number(4, kind); number(8, uint64(n)) }
	number(4, magic)
	number(4, 3)
	number(8, uint64(len(entries)))
	number(8, uint64(len(values)))
	for _, key := range slices.Sorted(maps.Keys(values)) {
		text(key)
		switch v := values[key].(type) {
		case int64:
			number(4, kindInt64)
			number(8, uint64(v))
		case float64:
			number(4, kindFloat64)
			float(v)
		case bool:
			number(4, kindBool)
			truth(v)
		case string:
			number(4, kindString)
			text(v)
		case []int64:
			list(kindInt64, len(v))
			for _, v := range v {
				number(8, uint64(v))
			}
		case []float64:
			list(kindFloat64, len(v))
			for _, v := range v {
				float(v)
			}
		case []bool:
			list(kindBool, len(v))
			for _, v := range v {
				truth(v)
			}
		case []string:
			list(kindString, len(v))
			for _, v := range v {
				text(v)
			}
		default:
			return fmt.Errorf("%w: setting %q of type %T", ErrUnsupported, key, v)
		}
	}
	at := 0
	for _, e := range entries {
		text(e.Name)
		number(4, uint64(len(e.Shape)))
		for _, d := range slices.Backward(e.Shape) {
			number(8, uint64(d))
		}
		number(4, uint64(e.Type))
		number(8, uint64(at))
		at += (len(e.Data) + alignment - 1) / alignment * alignment
	}
	fill := func() { b.Write(make([]byte, (alignment-b.Len()%alignment)%alignment)) }
	fill()
	for _, e := range entries {
		b.Write(e.Data)
		fill()
	}
	_, err := w.Write(b.Bytes())
	return err
}

// Encode stores values as F32, F16, Q8_0 or Q4_0. For the last two, x must have a multiple
// of 32 values.
func Encode(t Type, x []float32) ([]byte, error) {
	var out []byte
	switch t {
	case F32:
		out, _ = binary.Append(nil, binary.LittleEndian, x)
	case F16:
		for _, v := range x {
			out = binary.LittleEndian.AppendUint16(out, kernels.Half(v))
		}
	case Q8_0, Q4_0:
		if len(x)%32 != 0 {
			return nil, fmt.Errorf("%w: %d values for %v", ErrUnsupported, len(x), t)
		}
		for ; len(x) > 0; x = x[32:] {
			var top float32
			for _, v := range x[:32] {
				top = max(top, v, -v)
			}
			steps := float32(127)
			if t == Q4_0 {
				steps = 7
			}
			scale := top / steps
			if scale == 0 {
				scale = 1
			}
			out = binary.LittleEndian.AppendUint16(out, kernels.Half(scale))
			var q [32]int
			for i, v := range x[:32] {
				q[i] = int(v/scale+steps+0.5) - int(steps)
			}
			if t == Q8_0 {
				for _, v := range q {
					out = append(out, byte(v))
				}
				continue
			}
			for i := range 16 {
				out = append(out, byte(q[i]+8)|byte(q[i+16]+8)<<4)
			}
		}
	default:
		return nil, fmt.Errorf("%w: writing %v", ErrUnsupported, t)
	}
	return out, nil
}
