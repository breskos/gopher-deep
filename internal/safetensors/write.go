package safetensors

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"fmt"
	"io"
	"math"
)

// Entry is a tensor to write.
type Entry struct {
	Name  string
	Shape []int
	Data  []float32
	Int8  []int8 // written as I8 if Data is nil
}

// size returns the number of values and the bytes that each of them needs.
func (e Entry) size() (n, bytes int, dtype string) {
	if e.Data == nil && e.Int8 != nil {
		return len(e.Int8), 1, "I8"
	}
	return len(e.Data), 4, "F32"
}

// Write writes the tensors as F32 or I8, in the given order. The output depends only
// on the arguments, so equal models give equal files.
func Write(w io.Writer, metadata map[string]string, entries []Entry) error {
	type info struct {
		DType   string `json:"dtype"`
		Shape   []int  `json:"shape"`
		Offsets [2]int `json:"data_offsets"`
	}
	head := map[string]any{}
	if len(metadata) > 0 {
		head["__metadata__"] = metadata
	}
	offset := 0
	for _, e := range entries {
		if _, ok := head[e.Name]; ok || e.Name == "__metadata__" {
			return fmt.Errorf("safetensors: name %q is used twice", e.Name)
		}
		n := 1
		for _, d := range e.Shape {
			n *= d
		}
		values, bytes, dtype := e.size()
		if n != values {
			return fmt.Errorf("safetensors: tensor %q: shape %v and %d values", e.Name, e.Shape, values)
		}
		shape := e.Shape
		if shape == nil {
			shape = []int{}
		}
		head[e.Name] = info{dtype, shape, [2]int{offset, offset + bytes*n}}
		offset += bytes * n
	}
	// Strings, ints and maps of them cannot fail.
	b, _ := json.Marshal(head)
	for len(b)%8 != 0 { // aligned data can be memory-mapped
		b = append(b, ' ')
	}
	bw := bufio.NewWriterSize(w, 1<<16)
	var buf [8]byte
	binary.LittleEndian.PutUint64(buf[:], uint64(len(b)))
	// bufio.Writer keeps the first error; Flush returns it.
	_, _ = bw.Write(buf[:])
	_, _ = bw.Write(b)
	for _, e := range entries {
		for _, v := range e.Data {
			binary.LittleEndian.PutUint32(buf[:4], math.Float32bits(v))
			_, _ = bw.Write(buf[:4])
		}
		if e.Data == nil {
			for _, v := range e.Int8 {
				_ = bw.WriteByte(byte(v))
			}
		}
	}
	return bw.Flush()
}
