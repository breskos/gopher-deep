package gguf

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"reflect"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/internal/kernels"
)

// slowDecode follows the description of the format step by step: it unpacks everything to
// numbers first.
func slowDecode(t Type, b []byte) []float32 {
	half := func(at int) float64 { return float64(kernels.FromHalf(binary.LittleEndian.Uint16(b[at:]))) }
	var out []float64
	switch t {
	case Q5_0, Q5_1:
		at, least := 2, -16*half(0)
		if t == Q5_1 {
			at, least = 4, half(2)
		}
		for j := range 32 {
			q := int(b[at+4+j%16])
			if j < 16 {
				q %= 16
			} else {
				q /= 16
			}
			if b[at+j/8]&(1<<(j%8)) != 0 {
				q += 16
			}
			out = append(out, half(0)*float64(q)+least)
		}
	case Q2_K:
		for half128 := range 2 {
			for shift := range 4 {
				for l := range 32 {
					s := b[len(out)/16]
					q := int(b[16+32*half128+l]) / []int{1, 4, 16, 64}[shift] % 4
					out = append(out, half(80)*float64(s%16)*float64(q)-half(82)*float64(s/16))
				}
			}
		}
	case Q3_K:
		a0, a1, tmp := binary.LittleEndian.Uint32(b[96:]), binary.LittleEndian.Uint32(b[100:]), binary.LittleEndian.Uint32(b[104:])
		const m1, m2 = 0x03030303, 0x0f0f0f0f
		var scales []byte
		for _, w := range []uint32{a0&m2 | tmp&m1<<4, a1&m2 | tmp>>2&m1<<4, a0>>4&m2 | tmp>>4&m1<<4, a1>>4&m2 | tmp>>6&m1<<4} {
			scales = binary.LittleEndian.AppendUint32(scales, w)
		}
		bit := byte(1)
		for part := range 2 {
			for shift := range 4 {
				for l := range 32 {
					q := int(b[32+32*part+l])>>(2*shift)&3 - 4
					if b[l]&bit != 0 {
						q += 4
					}
					out = append(out, half(108)*float64(int(scales[len(out)/16])-32)*float64(q))
				}
				bit <<= 1
			}
		}
	case Q4_K, Q5_K:
		sc, qs := b[4:16], b[len(b)-128:]
		for j := range 8 {
			ls, lm := sc[j%4]&63, sc[j%4+4]&63
			if j >= 4 {
				ls, lm = sc[j+4]&15|sc[j-4]>>6<<4, sc[j+4]>>4|sc[j]>>6<<4
			}
			for l := range 32 {
				q := int(qs[j/2*32+l])
				if j%2 == 0 {
					q %= 16
				} else {
					q /= 16
				}
				if t == Q5_K && b[16+l]&(1<<j) != 0 {
					q += 16
				}
				out = append(out, half(0)*float64(ls)*float64(q)-half(2)*float64(lm))
			}
		}
	case Q6_K:
		out = make([]float64, 256)
		for h := range 2 {
			ql, qh, sc := b[64*h:], b[128+32*h:], b[192+8*h:]
			for l := range 32 {
				for k, q := range []byte{ql[l]&15 | qh[l]&3<<4, ql[l+32]&15 | qh[l]>>2&3<<4, ql[l]>>4 | qh[l]>>4&3<<4, ql[l+32]>>4 | qh[l]>>6&3<<4} {
					out[128*h+32*k+l] = half(208) * float64(int8(sc[l/16+2*k])) * float64(int(q)-32)
				}
			}
		}
	case Q4_0, Q4_1:
		for j := range 32 {
			q := int(b[len(b)-16+j%16]) >> (j / 16 * 4) & 15
			if t == Q4_0 {
				out = append(out, half(0)*float64(q-8))
			} else {
				out = append(out, half(0)*float64(q)+half(2))
			}
		}
	case Q8_0:
		for _, q := range b[2:] {
			out = append(out, half(0)*float64(int8(q)))
		}
	}
	y := make([]float32, len(out))
	for i, v := range out {
		y[i] = float32(v)
	}
	return y
}

func TestDecode(t *testing.T) {
	rng := rand.New(rand.NewPCG(1, 1))
	// The positions of the float16 numbers, which must not be infinite.
	halves := map[Type][]int{Q4_0: {0}, Q4_1: {0, 2}, Q5_0: {0}, Q5_1: {0, 2}, Q8_0: {0}, Q2_K: {80, 82}, Q3_K: {108}, Q4_K: {0, 2}, Q5_K: {0, 2}, Q6_K: {208}}
	for typ, at := range halves {
		l := layouts[typ]
		for range 50 {
			b := make([]byte, l.bytes)
			for i := range b {
				b[i] = byte(rng.Uint32())
			}
			for _, k := range at {
				binary.LittleEndian.PutUint16(b[k:], kernels.Half(rng.Float32()-0.3))
			}
			y, want := make([]float32, l.values), slowDecode(typ, b)
			typ.Decode(y, b)
			for i, v := range y {
				if math.Abs(float64(v-want[i])) > 1e-5*(1+math.Abs(float64(want[i])))+1e-4 {
					t.Fatalf("%v: value %d is %v, want %v", typ, i, v, want[i])
				}
			}
		}
	}
	x := []float32{1, -2, 0.5, 0}
	for _, typ := range []Type{F32, F16, BF16} {
		var b []byte
		if typ == BF16 {
			for _, v := range x {
				b = binary.LittleEndian.AppendUint16(b, uint16(math.Float32bits(v)>>16))
			}
		} else {
			var err error
			if b, err = Encode(typ, x); err != nil {
				t.Fatal(err)
			}
		}
		y := make([]float32, 4)
		if typ.Decode(y, b); !slices.Equal(x, y) || typ.Bits() != 0 {
			t.Errorf("%v: %v", typ, y)
		}
	}
	if Q4_K.Bits() != 4 || Q8_0.Bits() != 8 || Type(99).String() != "type 99" || Q6_K.String() != "Q6_K" {
		t.Error("bits or names")
	}
}

func example(t *testing.T) (map[string]any, []Entry, []float32) {
	rng := rand.New(rand.NewPCG(2, 1))
	x := make([]float32, 5*64)
	for i := range x {
		x[i] = float32(rng.NormFloat64())
	}
	values := map[string]any{
		"general.architecture": "llama", "n": int64(-5), "f": 0.25, "yes": true, "tokens": []string{"a", "", "öä"},
		"scores": []float64{1, -2}, "types": []int64{1, 2, 3}, "flags": []bool{true, false},
	}
	var entries []Entry
	for _, typ := range []Type{F32, F16, Q8_0, Q4_0} {
		b, err := Encode(typ, x)
		if err != nil {
			t.Fatal(err)
		}
		entries = append(entries, Entry{Name: "x." + typ.String(), Type: typ, Shape: []int{5, 64}, Data: b})
	}
	return values, entries, x
}

func TestWriteAndRead(t *testing.T) {
	values, entries, x := example(t)
	entries[2].Data = append([]byte(nil), entries[2].Data...)
	var b bytes.Buffer
	if err := Write(&b, values, entries); err != nil {
		t.Fatal(err)
	}
	path := filepath.Join(t.TempDir(), "x.gguf")
	if err := os.WriteFile(path, b.Bytes(), 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := Open(path)
	if err != nil {
		t.Fatal(err)
	}
	defer func() {
		if err := f.Close(); err != nil {
			t.Error(err)
		}
	}()
	if !reflect.DeepEqual(f.Values, values) {
		t.Errorf("%v, want %v", f.Values, values)
	}
	if f.Int("n", 0) != -5 || f.Int("no", 7) != 7 || f.Float("f", 0) != 0.25 || f.Float("n", 0) != -5 || !f.Bool("yes", false) ||
		f.Text("general.architecture") != "llama" || len(f.Texts("tokens")) != 3 || len(f.Ints("types")) != 3 || len(f.Floats("scores")) != 2 {
		t.Error("settings")
	}
	if len(f.Names()) != 4 {
		t.Error(f.Names())
	}
	exact := map[Type]float64{F32: 0, F16: 1e-3, Q8_0: 0.03, Q4_0: 0.5}
	var buffer []byte
	for _, e := range entries {
		u, ok := f.Tensor(e.Name)
		if !ok || !slices.Equal(u.Shape, e.Shape) {
			t.Fatalf("%s: %v", e.Name, u)
		}
		y := make([]float32, 64)
		for row := range 5 {
			if buffer, err = f.Bytes(u, row, 1, buffer); err != nil {
				t.Fatal(err)
			}
			u.Type.Decode(y, buffer)
			for i, v := range y {
				if math.Abs(float64(v-x[64*row+i])) > exact[e.Type] {
					t.Fatalf("%s: %v, want %v", e.Name, v, x[64*row+i])
				}
			}
		}
		if _, err := f.Bytes(u, 5, 1, nil); err == nil {
			t.Error("row 5 of 5")
		}
	}
}

// number writes a file by hand: every argument is a number or a text.
func file(parts ...any) []byte {
	b := []byte("GGUF")
	for _, p := range parts {
		switch p := p.(type) {
		case string:
			b = binary.LittleEndian.AppendUint64(b, uint64(len(p)))
			b = append(b, p...)
		case int: // the usual size
			b = binary.LittleEndian.AppendUint32(b, uint32(p))
		case uint64:
			b = binary.LittleEndian.AppendUint64(b, p)
		case []byte:
			b = append(b, p...)
		}
	}
	return b
}

func TestSmallNumbers(t *testing.T) {
	n := uint64(9)
	b := file(3, uint64(0), n, "a", 0, []byte{200}, "b", 1, []byte{200}, "c", 2, []byte{0, 200}, "d", 3, []byte{0, 200},
		"e", 4, -1, "f", 5, -1, "g", 6, int(math.Float32bits(1.5)), "h", 10, uint64(3), "i", 9, 5, uint64(2), 1, -2)
	f, err := Read(bytes.NewReader(b), int64(len(b)))
	if err != nil {
		t.Fatal(err)
	}
	want := map[string]any{"a": int64(200), "b": int64(-56), "c": int64(51200), "d": int64(-14336), "e": int64(1<<32 - 1), "f": int64(-1), "g": 1.5, "h": int64(3), "i": []int64{1, -2}}
	if !reflect.DeepEqual(f.Values, want) {
		t.Errorf("%v", f.Values)
	}
	if err := f.Close(); err != nil {
		t.Error(err)
	}
}

func TestMistakes(t *testing.T) {
	tensor := func(parts ...any) []byte {
		return append(file(append([]any{3, uint64(1), uint64(0)}, parts...)...), make([]byte, 100)...)
	}
	for name, c := range map[string]struct {
		file []byte
		want error
	}{
		"empty":          {nil, ErrCorrupt},
		"other file":     {[]byte("PK\x03\x04aaaaaaa"), ErrCorrupt},
		"version":        {file(1), ErrUnsupported},
		"no counts":      {file(3), ErrCorrupt},
		"many settings":  {file(3, uint64(0), uint64(1<<60)), ErrCorrupt},
		"many tensors":   {file(3, uint64(1<<60), uint64(0)), ErrCorrupt},
		"kind":           {file(3, uint64(0), uint64(1), "a", 13, uint64(0)), ErrCorrupt},
		"long text":      {file(3, uint64(0), uint64(1), "a", 8, uint64(1<<40)), ErrCorrupt},
		"long list":      {file(3, uint64(0), uint64(1), "a", 9, 4, uint64(1<<40)), ErrCorrupt},
		"short list":     {file(3, uint64(0), uint64(1), "a", 9, 8, uint64(1), uint64(5)), ErrCorrupt},
		"nested":         {file(3, uint64(0), uint64(1), "a", 9, 9, uint64(1), uint64(5)), ErrUnsupported},
		"alignment":      {file(3, uint64(0), uint64(1), "general.alignment", 4, 0), ErrCorrupt},
		"no dimensions":  {tensor("x", 0, 0, uint64(0)), ErrCorrupt},
		"zero":           {tensor("x", 1, uint64(0), 0, uint64(0)), ErrCorrupt},
		"huge":           {tensor("x", 2, uint64(1<<40), uint64(1<<40), 0, uint64(0)), ErrCorrupt},
		"type":           {tensor("x", 1, uint64(2), 5, uint64(0)), ErrUnsupported},
		"block":          {tensor("x", 1, uint64(33), 8, uint64(0)), ErrCorrupt},
		"outside":        {tensor("x", 1, uint64(2), 0, uint64(1<<40)), ErrCorrupt},
		"behind the end": {tensor("x", 1, uint64(2), 0, uint64(120)), ErrCorrupt},
		"twice":          {append(file(3, uint64(2), uint64(0), "x", 1, uint64(1), 0, uint64(0), "x", 1, uint64(1), 0, uint64(0)), make([]byte, 100)...), ErrCorrupt},
	} {
		if _, err := Read(bytes.NewReader(c.file), int64(len(c.file))); !errors.Is(err, c.want) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := Open("missing"); !errors.Is(err, os.ErrNotExist) {
		t.Error(err)
	}
	path := filepath.Join(t.TempDir(), "x")
	if err := os.WriteFile(path, []byte("x"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Open(path); !errors.Is(err, ErrCorrupt) {
		t.Error(err)
	}
	if err := Write(&bytes.Buffer{}, map[string]any{"a": 3}, nil); !errors.Is(err, ErrUnsupported) {
		t.Error(err)
	}
	for typ, n := range map[Type]int{Q8_0: 5, Q6_K: 256} {
		if _, err := Encode(typ, make([]float32, n)); !errors.Is(err, ErrUnsupported) {
			t.Error(err)
		}
	}
	// A file that became shorter after it was opened.
	b := tensor("x", 1, uint64(2), 0, uint64(0))
	f, err := Read(bytes.NewReader(b), int64(len(b)))
	if err != nil {
		t.Fatal(err)
	}
	f.r = bytes.NewReader(nil)
	x, _ := f.Tensor("x")
	if _, err := f.Bytes(x, 0, 1, nil); !errors.Is(err, ErrCorrupt) {
		t.Error(err)
	}
}

func FuzzRead(f *testing.F) {
	values, entries, _ := example(&testing.T{})
	var b bytes.Buffer
	if err := Write(&b, values, entries); err != nil {
		f.Fatal(err)
	}
	f.Add(b.Bytes())
	f.Add(file(3, uint64(1), uint64(1), "a", 9, 5, uint64(2), 1, -2, "x", 1, uint64(256), 12, uint64(0)))
	f.Fuzz(func(t *testing.T, b []byte) {
		g, err := Read(bytes.NewReader(b), int64(len(b)))
		if err != nil {
			return
		}
		for _, name := range g.Names() {
			u, _ := g.Tensor(name)
			_, n := u.Rows()
			row, err := g.Bytes(u, 0, 1, nil)
			if err != nil {
				t.Fatal(err)
			}
			u.Type.Decode(make([]float32, n), row)
		}
	})
}
