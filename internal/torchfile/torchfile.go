// Package torchfile reads the tensors of files that PyTorch writes with torch.save, such as
// pytorch_model.bin of the Hugging Face hub: a zip archive with a pickle of the state dict
// and one entry for the values of every storage.
//
// The pickle is read by a small machine that knows only what state dicts need: dictionaries,
// tuples, numbers, strings and the functions that rebuild tensors. Any other Python function
// is refused, so a file cannot run code, unlike with pickle in Python.
package torchfile

import (
	"archive/zip"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"path"
	"strings"

	"github.com/breskos/gopher-deep/internal/safetensors"
)

// ErrFormat is returned for files that are not state dicts of PyTorch, or not supported.
var ErrFormat = errors.New("torchfile: unsupported file")

// File is an open file of PyTorch.
type File struct {
	zip     *zip.ReadCloser
	entries map[string]*zip.File
	tensors map[string]tensor
	names   []string
	prefix  string // of the entries
}

// storage is a block of values in the archive.
type storage struct {
	dtype string // as in safetensors: F32, F16, BF16, F64, I64, ...
	key   string
	size  int // number of values
}

type tensor struct {
	storage *storage
	offset  int
	shape   []int
	stride  []int
}

// Open reads the list of tensors of a file. Their values are read when they are asked for.
func Open(file string) (*File, error) {
	z, err := zip.OpenReader(file)
	if err != nil {
		return nil, fmt.Errorf("%w: %s is no zip archive of PyTorch: %w", ErrFormat, path.Base(file), err)
	}
	f := &File{zip: z, entries: map[string]*zip.File{}, tensors: map[string]tensor{}}
	if err := f.read(); err != nil {
		_ = z.Close()
		return nil, fmt.Errorf("%s: %w", path.Base(file), err)
	}
	return f, nil
}

// Close closes the file.
func (f *File) Close() error { return f.zip.Close() }

// Names returns the names of the tensors in the order of the file.
func (f *File) Names() []string { return f.names }

// Has reports whether the file has a tensor of that name.
func (f *File) Has(name string) bool {
	_, ok := f.tensors[name]
	return ok
}

func (f *File) read() error {
	var pickle *zip.File
	for _, e := range f.zip.File {
		f.entries[e.Name] = e
		if path.Base(e.Name) == "data.pkl" && strings.Count(e.Name, "/") == 1 {
			pickle = e
		}
	}
	if pickle == nil {
		return fmt.Errorf("%w: no data.pkl", ErrFormat)
	}
	prefix := path.Dir(pickle.Name) + "/"
	f.prefix = prefix
	if order, ok := f.entries[prefix+"byteorder"]; ok {
		b, err := readAll(order, 16)
		if err != nil {
			return err
		}
		if string(b) != "little" {
			return fmt.Errorf("%w: byte order %q", ErrFormat, b)
		}
	}
	b, err := readAll(pickle, 1<<28)
	if err != nil {
		return err
	}
	top, err := unpickle(b)
	if err != nil {
		return err
	}
	d, ok := top.(*dict)
	if !ok {
		return fmt.Errorf("%w: the pickle holds no dictionary of tensors", ErrFormat)
	}
	for i, k := range d.keys {
		name, ok := k.(string)
		t, ok2 := d.values[i].(tensor)
		if !ok || !ok2 {
			continue // other entries of a checkpoint
		}
		f.tensors[name] = t
		f.names = append(f.names, name)
	}
	return nil
}

func readAll(e *zip.File, most int64) ([]byte, error) {
	if e.UncompressedSize64 > uint64(most) {
		return nil, fmt.Errorf("%w: %s is too large", ErrFormat, e.Name)
	}
	r, err := e.Open()
	if err != nil {
		return nil, err
	}
	defer func() { _ = r.Close() }()
	return io.ReadAll(io.LimitReader(r, most))
}

// widths are the bytes of a value of every type of storage.
var widths = map[string]int{"F32": 4, "F16": 2, "BF16": 2, "F64": 8, "I64": 8, "I32": 4, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1}

// Float32 returns the values of a tensor as float32, in row-major order, and its shape.
func (f *File) Float32(name string) ([]float32, []int, error) {
	t, ok := f.tensors[name]
	if !ok {
		return nil, nil, fmt.Errorf("%w: no tensor %q", ErrFormat, name)
	}
	n := 1
	for _, d := range t.shape {
		n *= d
	}
	// The largest element that the tensor reaches.
	last := t.offset
	for i, d := range t.shape {
		// last stays at most mostValue, so a stride that would pass it cannot overflow.
		if d > 1 && t.stride[i] > (mostValue-last)/(d-1) {
			last = mostValue
			break
		}
		if d > 0 {
			last += (d - 1) * t.stride[i]
		}
	}
	if n > 0 && last >= t.storage.size {
		return nil, nil, fmt.Errorf("%w: tensor %q reaches past its storage", ErrFormat, name)
	}
	e, ok := f.entries[f.prefix+"data/"+t.storage.key]
	if !ok {
		return nil, nil, fmt.Errorf("%w: no values for tensor %q", ErrFormat, name)
	}
	width := widths[t.storage.dtype]
	raw, err := readAll(e, int64(t.storage.size)*int64(width))
	if err != nil {
		return nil, nil, err
	}
	if len(raw) < t.storage.size*width {
		return nil, nil, fmt.Errorf("%w: the values of tensor %q are cut off", ErrFormat, name)
	}
	all := make([]float32, t.storage.size)
	decode(all, raw, t.storage.dtype)
	out := make([]float32, n)
	index := make([]int, len(t.shape))
	for i := range out {
		at := t.offset
		for d, v := range index {
			at += v * t.stride[d]
		}
		out[i] = all[at]
		for d := len(index) - 1; d >= 0; d-- {
			index[d]++
			if index[d] < t.shape[d] {
				break
			}
			index[d] = 0
		}
	}
	return out, append([]int(nil), t.shape...), nil
}

func decode(out []float32, raw []byte, dtype string) {
	switch dtype {
	case "F32", "F16", "BF16", "F64", "I8":
		// Decode knows all of these types, so it does not fail.
		_ = safetensors.Tensor{Name: "x", DType: dtype}.Decode(out, raw)
	case "I64":
		for i := range out {
			out[i] = float32(int64(binary.LittleEndian.Uint64(raw[8*i:])))
		}
	case "I32":
		for i := range out {
			out[i] = float32(int32(binary.LittleEndian.Uint32(raw[4*i:])))
		}
	case "I16":
		for i := range out {
			out[i] = float32(int16(binary.LittleEndian.Uint16(raw[2*i:])))
		}
	case "U8", "BOOL":
		for i := range out {
			out[i] = float32(raw[i])
		}
	}
}

// The pickle machine.

type dict struct {
	keys, values []any
}

type tuple []any

type global struct{ module, name string }

type mark struct{}

// storages are the classes of storages that a pickle may name.
var storages = map[string]string{
	"FloatStorage": "F32", "HalfStorage": "F16", "BFloat16Storage": "BF16", "DoubleStorage": "F64",
	"LongStorage": "I64", "IntStorage": "I32", "ShortStorage": "I16", "CharStorage": "I8", "ByteStorage": "U8", "BoolStorage": "BOOL",
}

// allowed are the only functions that a pickle may name.
func allowed(g global) bool {
	switch g.module + "." + g.name {
	case "collections.OrderedDict", "torch._utils._rebuild_tensor_v2", "torch._utils._rebuild_parameter":
		return true
	}
	return g.module == "torch" && storages[g.name] != ""
}

const (
	most      = 1 << 20                 // values on the stack and in the memo
	mostValue = min(1<<40, math.MaxInt) // values of a storage
)

// unpickle runs the program of a pickle and returns its result.
func unpickle(b []byte) (any, error) {
	var stack []any
	memo := map[int]any{}
	pos := 0
	fail := func(format string, args ...any) (any, error) {
		return nil, fmt.Errorf("%w: pickle at byte %d: %s", ErrFormat, pos, fmt.Sprintf(format, args...))
	}
	take := func(n int) ([]byte, bool) {
		if n < 0 || pos+n > len(b) {
			return nil, false
		}
		out := b[pos : pos+n]
		pos += n
		return out, true
	}
	pop := func() (any, bool) {
		if len(stack) == 0 {
			return nil, false
		}
		v := stack[len(stack)-1]
		stack = stack[:len(stack)-1]
		return v, true
	}
	// popMark returns the values after the last mark.
	popMark := func() ([]any, bool) {
		for i := len(stack) - 1; i >= 0; i-- {
			if _, ok := stack[i].(mark); ok {
				items := append([]any(nil), stack[i+1:]...)
				stack = stack[:i]
				return items, true
			}
		}
		return nil, false
	}
	for pos < len(b) {
		if len(stack) > most || len(memo) > most {
			return fail("too large")
		}
		op := b[pos]
		pos++
		switch op {
		case 0x80: // PROTO
			if _, ok := take(1); !ok {
				return fail("cut off")
			}
		case 0x95: // FRAME
			if _, ok := take(8); !ok {
				return fail("cut off")
			}
		case '}':
			stack = append(stack, &dict{})
		case ']':
			stack = append(stack, &[]any{})
		case ')':
			stack = append(stack, tuple{})
		case '(':
			stack = append(stack, mark{})
		case 'N':
			stack = append(stack, nil)
		case 0x88, 0x89: // NEWTRUE, NEWFALSE
			stack = append(stack, op == 0x88)
		case 'K', 'M', 'J', 0x8a: // BININT1, BININT2, BININT, LONG1
			var v int64
			switch op {
			case 'K':
				x, ok := take(1)
				if !ok {
					return fail("cut off")
				}
				v = int64(x[0])
			case 'M':
				x, ok := take(2)
				if !ok {
					return fail("cut off")
				}
				v = int64(binary.LittleEndian.Uint16(x))
			case 'J':
				x, ok := take(4)
				if !ok {
					return fail("cut off")
				}
				v = int64(int32(binary.LittleEndian.Uint32(x)))
			default:
				n, ok := take(1)
				if !ok || n[0] > 8 {
					return fail("long number")
				}
				x, ok := take(int(n[0]))
				if !ok {
					return fail("cut off")
				}
				var u uint64
				for i := len(x) - 1; i >= 0; i-- {
					u = u<<8 | uint64(x[i])
				}
				if len(x) > 0 && len(x) < 8 && x[len(x)-1]&0x80 != 0 {
					u -= 1 << (8 * len(x)) // negative
				}
				v = int64(u)
			}
			stack = append(stack, v)
		case 'G': // BINFLOAT
			x, ok := take(8)
			if !ok {
				return fail("cut off")
			}
			stack = append(stack, math.Float64frombits(binary.BigEndian.Uint64(x)))
		case 'X', 0x8c, 'B', 'C': // BINUNICODE, SHORT_BINUNICODE, BINBYTES, SHORT_BINBYTES
			var n int
			if op == 'X' || op == 'B' {
				x, ok := take(4)
				if !ok {
					return fail("cut off")
				}
				n = int(binary.LittleEndian.Uint32(x))
			} else {
				x, ok := take(1)
				if !ok {
					return fail("cut off")
				}
				n = int(x[0])
			}
			x, ok := take(n)
			if !ok {
				return fail("cut off")
			}
			stack = append(stack, string(x))
		case 'q', 'r', 0x94: // BINPUT, LONG_BINPUT, MEMOIZE
			var key int
			switch op {
			case 'q':
				x, ok := take(1)
				if !ok {
					return fail("cut off")
				}
				key = int(x[0])
			case 'r':
				x, ok := take(4)
				if !ok {
					return fail("cut off")
				}
				key = int(binary.LittleEndian.Uint32(x))
			default:
				key = len(memo)
			}
			if len(stack) == 0 {
				return fail("empty stack")
			}
			memo[key] = stack[len(stack)-1]
		case 'h', 'j': // BINGET, LONG_BINGET
			var key int
			if op == 'h' {
				x, ok := take(1)
				if !ok {
					return fail("cut off")
				}
				key = int(x[0])
			} else {
				x, ok := take(4)
				if !ok {
					return fail("cut off")
				}
				key = int(binary.LittleEndian.Uint32(x))
			}
			v, ok := memo[key]
			if !ok {
				return fail("unknown memo %d", key)
			}
			stack = append(stack, v)
		case 'c': // GLOBAL
			end := strings.IndexByte(string(b[pos:]), '\n')
			if end < 0 {
				return fail("cut off")
			}
			module := string(b[pos : pos+end])
			pos += end + 1
			end = strings.IndexByte(string(b[pos:]), '\n')
			if end < 0 {
				return fail("cut off")
			}
			g := global{module, string(b[pos : pos+end])}
			pos += end + 1
			if !allowed(g) {
				return fail("the function %s.%s is not allowed", g.module, g.name)
			}
			stack = append(stack, g)
		case 0x93: // STACK_GLOBAL
			name, ok1 := pop()
			module, ok2 := pop()
			n, ok3 := name.(string)
			m, ok4 := module.(string)
			if !ok1 || !ok2 || !ok3 || !ok4 {
				return fail("global without names")
			}
			if g := (global{m, n}); allowed(g) {
				stack = append(stack, g)
			} else {
				return fail("the function %s.%s is not allowed", m, n)
			}
		case 't', 0x85, 0x86, 0x87: // TUPLE, TUPLE1, TUPLE2, TUPLE3
			var items []any
			if op == 't' {
				var ok bool
				if items, ok = popMark(); !ok {
					return fail("tuple without mark")
				}
			} else {
				n := int(op - 0x84)
				if len(stack) < n {
					return fail("empty stack")
				}
				items = append([]any(nil), stack[len(stack)-n:]...)
				stack = stack[:len(stack)-n]
			}
			stack = append(stack, tuple(items))
		case 'a', 'e': // APPEND, APPENDS
			var items []any
			if op == 'a' {
				v, ok := pop()
				if !ok {
					return fail("empty stack")
				}
				items = []any{v}
			} else {
				var ok bool
				if items, ok = popMark(); !ok {
					return fail("appends without mark")
				}
			}
			if len(stack) == 0 {
				return fail("empty stack")
			}
			list, ok := stack[len(stack)-1].(*[]any)
			if !ok {
				return fail("append to no list")
			}
			*list = append(*list, items...)
		case 's', 'u': // SETITEM, SETITEMS
			var items []any
			if op == 's' {
				if len(stack) < 2 {
					return fail("empty stack")
				}
				items = append([]any(nil), stack[len(stack)-2:]...)
				stack = stack[:len(stack)-2]
			} else {
				var ok bool
				if items, ok = popMark(); !ok || len(items)%2 != 0 {
					return fail("setitems without mark")
				}
			}
			if len(stack) == 0 {
				return fail("empty stack")
			}
			d, ok := stack[len(stack)-1].(*dict)
			if !ok {
				return fail("setitem on no dictionary")
			}
			for i := 0; i < len(items); i += 2 {
				d.keys, d.values = append(d.keys, items[i]), append(d.values, items[i+1])
			}
		case 'b': // BUILD: the state of an object, such as _metadata of a state dict, is left out
			if _, ok := pop(); !ok || len(stack) == 0 {
				return fail("empty stack")
			}
		case 'Q': // BINPERSID
			v, ok := pop()
			id, ok2 := v.(tuple)
			if !ok || !ok2 || len(id) < 5 {
				return fail("persistent id")
			}
			kind, _ := id[0].(string)
			class, _ := id[1].(global)
			key, _ := id[2].(string)
			size, _ := id[4].(int64)
			dtype := storages[class.name]
			if kind != "storage" || dtype == "" || key == "" || size < 0 || size > mostValue {
				return fail("persistent id %v", id)
			}
			stack = append(stack, &storage{dtype: dtype, key: key, size: int(size)})
		case 'R': // REDUCE
			args, ok1 := pop()
			fn, ok2 := pop()
			g, ok3 := fn.(global)
			a, ok4 := args.(tuple)
			if !ok1 || !ok2 || !ok3 || !ok4 {
				return fail("call without a function")
			}
			v, err := call(g, a)
			if err != nil {
				return fail("%v", err)
			}
			stack = append(stack, v)
		case '.': // STOP
			v, ok := pop()
			if !ok {
				return fail("empty stack")
			}
			return v, nil
		default:
			return fail("unknown instruction 0x%02x", op)
		}
	}
	return fail("no end")
}

// call runs one of the allowed functions.
func call(g global, args tuple) (any, error) {
	switch g.name {
	case "OrderedDict":
		return &dict{}, nil
	case "_rebuild_parameter":
		if len(args) < 1 {
			return nil, errors.New("parameter without tensor")
		}
		t, ok := args[0].(tensor)
		if !ok {
			return nil, errors.New("parameter without tensor")
		}
		return t, nil
	case "_rebuild_tensor_v2":
		if len(args) < 4 {
			return nil, errors.New("tensor without shape")
		}
		s, ok1 := args[0].(*storage)
		offset, ok2 := args[1].(int64)
		shape, ok3 := ints(args[2])
		stride, ok4 := ints(args[3])
		if !ok1 || !ok2 || !ok3 || !ok4 || len(shape) != len(stride) || offset < 0 || offset > mostValue {
			return nil, fmt.Errorf("tensor %v", args[:4])
		}
		n := 1
		for _, d := range shape {
			if d > mostValue/max(n, 1) {
				return nil, errors.New("tensor too large")
			}
			n *= d
		}
		return tensor{storage: s, offset: int(offset), shape: shape, stride: stride}, nil
	}
	return nil, fmt.Errorf("the class %s cannot be called", g.name)
}

func ints(v any) ([]int, bool) {
	t, ok := v.(tuple)
	if !ok {
		return nil, false
	}
	out := make([]int, len(t))
	for i, x := range t {
		n, ok := x.(int64)
		if !ok || n < 0 || n > mostValue {
			return nil, false
		}
		out[i] = int(n)
	}
	return out, true
}
