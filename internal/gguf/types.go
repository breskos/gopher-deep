package gguf

import (
	"encoding/binary"
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// Type is the way in which the values of a tensor are stored.
type Type uint32

// The known types. Those with a Q have so many bits per weight; the ones with a K divide 256
// weights into groups with scales that are rounded, too.
const (
	F32  Type = 0
	F16  Type = 1
	Q4_0 Type = 2
	Q4_1 Type = 3
	Q5_0 Type = 6
	Q5_1 Type = 7
	Q8_0 Type = 8
	Q2_K Type = 10
	Q3_K Type = 11
	Q4_K Type = 12
	Q5_K Type = 13
	Q6_K Type = 14
	BF16 Type = 30
)

// layout tells how many values share how many bytes.
type layout struct {
	name          string
	values, bytes int
	decode        func(y []float32, b []byte)
}

var layouts = map[Type]layout{
	F32: {"F32", 1, 4, func(y []float32, b []byte) { y[0] = math.Float32frombits(binary.LittleEndian.Uint32(b)) }},
	F16: {"F16", 1, 2, func(y []float32, b []byte) { y[0] = half(b) }},
	BF16: {"BF16", 1, 2, func(y []float32, b []byte) {
		y[0] = math.Float32frombits(uint32(binary.LittleEndian.Uint16(b)) << 16)
	}},
	Q4_0: {"Q4_0", 32, 18, grouped(Q4_0)}, Q4_1: {"Q4_1", 32, 20, grouped(Q4_1)},
	Q5_0: {"Q5_0", 32, 22, q5}, Q5_1: {"Q5_1", 32, 24, q5},
	Q8_0: {"Q8_0", 32, 34, grouped(Q8_0)}, Q4_K: {"Q4_K", 256, 144, grouped(Q4_K)},
	Q2_K: {"Q2_K", 256, 84, q2k}, Q3_K: {"Q3_K", 256, 110, q3k}, Q5_K: {"Q5_K", 256, 176, q5k}, Q6_K: {"Q6_K", 256, 210, q6k},
}

func (t Type) String() string {
	if l, ok := layouts[t]; ok {
		return l.name
	}
	return fmt.Sprintf("type %d", uint32(t))
}

// Bytes returns the size of n values.
func (t Type) Bytes(n int) int { return n / layouts[t].values * layouts[t].bytes }

// Decode turns the bytes of a row into float32.
func (t Type) Decode(y []float32, b []byte) {
	l := layouts[t]
	for ; len(y) > 0; y, b = y[l.values:], b[l.bytes:] {
		l.decode(y[:l.values], b[:l.bytes])
	}
}

func half(b []byte) float32 { return kernels.FromHalf(binary.LittleEndian.Uint16(b)) }

// Group is 32 weights scale·q + least.
type Group struct {
	Scale, Least float32
	Q            [32]uint8
}

// Bits returns 4 or 8 if Groups can divide a row without rounding, otherwise 0.
func (t Type) Bits() int {
	switch t {
	case Q4_0, Q4_1, Q4_K:
		return 4
	case Q8_0:
		return 8
	}
	return 0
}

// Groups calls f for every 32 weights of a row of a type with Bits.
func (t Type) Groups(b []byte, f func(i int, g *Group)) {
	var g Group
	size, n := map[Type]int{Q8_0: 34, Q4_0: 18, Q4_1: 20, Q4_K: 144}[t], 0
	for ; len(b) > 0; b = b[size:] {
		switch t {
		case Q8_0:
			d := half(b)
			g.Scale, g.Least = d, -128*d
			for i, v := range b[2:34] {
				g.Q[i] = v ^ 128 // int8 + 128
			}
		case Q4_0, Q4_1:
			g.Scale = half(b)
			g.Least = -8 * g.Scale
			if t == Q4_1 {
				g.Least = half(b[2:])
			}
			for i, v := range b[size-16 : size] {
				g.Q[i], g.Q[i+16] = v&15, v>>4
			}
		case Q4_K:
			d, m := half(b), half(b[2:])
			for i := range 8 {
				s, least := scales6(b[4:16], i)
				g.Scale, g.Least = d*s, -m*least
				for k, v := range b[16+i/2*32:][:32] {
					g.Q[k] = v >> (i % 2 * 4) & 15
				}
				f(n, &g)
				n++
			}
			continue
		}
		f(n, &g)
		n++
	}
}

func grouped(t Type) func(y []float32, b []byte) {
	return func(y []float32, b []byte) {
		t.Groups(b, func(i int, g *Group) {
			for k, q := range g.Q {
				y[32*i+k] = g.Scale*float32(q) + g.Least
			}
		})
	}
}

// scales6 returns scale and smallest value i of 8, which have 6 bits each.
func scales6(b []byte, i int) (scale, least float32) {
	if i < 4 {
		return float32(b[i] & 63), float32(b[i+4] & 63)
	}
	return float32(b[i+4]&15 | b[i-4]>>6<<4), float32(b[i+4]>>4 | b[i]>>6<<4)
}

func q5(y []float32, b []byte) {
	d := half(b)
	least := -16 * d
	if len(b) == 24 {
		least, b = half(b[2:]), b[2:]
	}
	top := binary.LittleEndian.Uint32(b[2:])
	for i, v := range b[6:22] {
		y[i] = d*float32(uint32(v&15)|top>>i&1<<4) + least
		y[i+16] = d*float32(uint32(v>>4)|top>>(i+16)&1<<4) + least
	}
}

func q5k(y []float32, b []byte) {
	d, m := half(b), half(b[2:])
	for i := range 8 {
		s, least := scales6(b[4:16], i)
		for k, v := range b[48+i/2*32:][:32] {
			q := v>>(i%2*4)&15 | b[16+k]>>i&1<<4
			y[32*i+k] = d*s*float32(q) - m*least
		}
	}
}

func q2k(y []float32, b []byte) {
	d, m := half(b[80:]), half(b[82:])
	for i := range y {
		s := b[i/16]
		q := b[16+i/128*32+i%32] >> (i % 128 / 32 * 2) & 3
		y[i] = d*float32(s&15)*float32(q) - m*float32(s>>4)
	}
}

func q3k(y []float32, b []byte) {
	d, s := half(b[108:]), b[96:108]
	for i := range y {
		g := i / 16
		scale := s[g%8] >> (g / 8 * 4) & 15
		scale |= s[8+g%4] >> (g / 4 * 2) & 3 << 4
		q := int(b[32+i/128*32+i%32]>>(i%128/32*2)&3) | int(b[i%32]>>(i/32)&1)<<2
		y[i] = d * float32(int(scale)-32) * float32(q-4)
	}
}

func q6k(y []float32, b []byte) {
	d := half(b[208:])
	for i := range y {
		part, k := i%128/32, i%32
		low := b[i/128*64+part%2*32+k] >> (part / 2 * 4) & 15
		high := b[128+i/128*32+k] >> (part * 2) & 3
		y[i] = d * float32(int8(b[192+i/16])) * float32(int(low|high<<4)-32)
	}
}
