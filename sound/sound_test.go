package sound

import (
	"bytes"
	"encoding/binary"
	"errors"
	"math"
	"math/cmplx"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/tensor"
)

func tone(rate, n int, hz, amplitude float64) *Clip {
	c := &Clip{Rate: rate, Samples: make([]float32, n)}
	for i := range c.Samples {
		c.Samples[i] = float32(amplitude * math.Sin(2*math.Pi*hz*float64(i)/float64(rate)))
	}
	return c
}

// at returns one value of a tensor.
func at(x *tensor.Tensor, index ...int) float32 {
	i := 0
	for d, k := range index {
		i = i*x.Dim(d) + k
	}
	return x.Data()[i]
}

// file builds a WAV file by hand.
func file(code, channels, bits uint16, rate uint32, extra []byte, sound []byte) []byte {
	b := []byte("RIFF\x00\x00\x00\x00WAVE")
	b = append(b, "LIST\x03\x00\x00\x00abc\x00"...) // an odd chunk that nobody knows
	b = append(b, "fmt "...)
	b = binary.LittleEndian.AppendUint32(b, uint32(16+len(extra)))
	b = binary.LittleEndian.AppendUint16(b, code)
	b = binary.LittleEndian.AppendUint16(b, channels)
	b = binary.LittleEndian.AppendUint32(b, rate)
	b = binary.LittleEndian.AppendUint32(b, 0)
	b = binary.LittleEndian.AppendUint16(b, 0)
	b = binary.LittleEndian.AppendUint16(b, bits)
	b = append(b, extra...)
	b = append(b, "data"...)
	b = binary.LittleEndian.AppendUint32(b, uint32(len(sound)))
	return append(b, sound...)
}

func TestRead(t *testing.T) {
	float32s := binary.LittleEndian.AppendUint32(binary.LittleEndian.AppendUint32(nil, math.Float32bits(0.5)), math.Float32bits(-0.25))
	float64s := binary.LittleEndian.AppendUint64(binary.LittleEndian.AppendUint64(nil, math.Float64bits(0.5)), math.Float64bits(-0.25))
	open := file(1, 1, 16, 8000, nil, []byte{0, 0x40, 0, 0xe0})
	copy(open[len(open)-8:], []byte{255, 255, 255, 255}) // the length was not known
	extended := append(make([]byte, 8), 1, 0)
	for name, b := range map[string][]byte{
		"8 bits":     file(1, 1, 8, 8000, nil, []byte{192, 96}),
		"16 bits":    file(1, 1, 16, 8000, nil, []byte{0, 0x40, 0, 0xe0}),
		"24 bits":    file(1, 1, 24, 8000, nil, []byte{0, 0, 0x40, 0, 0, 0xe0}),
		"32 bits":    file(1, 1, 32, 8000, nil, []byte{0, 0, 0, 0x40, 0, 0, 0, 0xe0}),
		"float32":    file(3, 1, 32, 8000, nil, float32s),
		"float64":    file(3, 1, 64, 8000, nil, float64s),
		"stereo":     file(1, 2, 16, 8000, nil, []byte{0, 0x60, 0, 0x20, 0, 0xc0, 0, 0}),
		"extensible": file(0xfffe, 1, 16, 8000, extended, []byte{0, 0x40, 0, 0xe0}),
		"open end":   open,
	} {
		c, err := Read(bytes.NewReader(b))
		if err != nil {
			t.Errorf("%s: %v", name, err)
			continue
		}
		if c.Rate != 8000 || !slices.Equal(c.Samples, []float32{0.5, -0.25}) {
			t.Errorf("%s: %v", name, c)
		}
	}
}

func TestReadErrors(t *testing.T) {
	good := file(1, 1, 16, 8000, nil, []byte{1, 2, 3, 4})
	noFormat := append(slices.Clone(good[:12]), good[len(good)-12:]...)
	for name, b := range map[string][]byte{
		"empty": nil, "text": []byte("hello, this is a text"), "cut off": good[:len(good)-1], "no sound": good[:len(good)-12], "half a chunk": good[:15],
		"half a description": good[:40], "no description": noFormat, "chunk without end": append(slices.Clone(good[:12]), "abcd\x09\x00\x00\x00a"...),
		"missing byte": good[:23], "compressed": file(2, 1, 4, 8000, nil, nil), "12 bits": file(1, 1, 12, 8000, nil, nil), "no channels": file(1, 0, 16, 8000, nil, nil),
		"no rate": file(1, 1, 16, 0, nil, nil), "nan": file(3, 1, 32, 8000, nil, []byte{0, 0, 0xc0, 0x7f}), "short description": append(slices.Clone(good[:12]), "fmt \x02\x00\x00\x00ab"...),
	} {
		if _, err := Read(bytes.NewReader(b)); !errors.Is(err, ErrFormat) {
			t.Errorf("%s: %v", name, err)
		}
	}
	if _, err := Load(filepath.Join(t.TempDir(), "none.wav")); !errors.Is(err, os.ErrNotExist) {
		t.Error(err)
	}
	broken := errors.New("broken")
	for n := range len(good) {
		if _, err := Read(&failing{good[:n], broken}); !errors.Is(err, broken) {
			t.Errorf("after %d bytes: %v", n, err)
		}
	}
}

// failing returns an error after some bytes.
type failing struct {
	b   []byte
	err error
}

func (f *failing) Read(p []byte) (int, error) {
	if len(f.b) == 0 {
		return 0, f.err
	}
	n := copy(p, f.b)
	f.b = f.b[n:]
	return n, nil
}

func TestSave(t *testing.T) {
	path := filepath.Join(t.TempDir(), "a.wav")
	in := &Clip{Rate: 8000, Samples: []float32{0, 0.5, -1, 1, 3, -3}}
	if err := Save(path, in); err != nil {
		t.Fatal(err)
	}
	out, err := Load(path)
	if err != nil {
		t.Fatal(err)
	}
	const top = 32767.0 / 32768
	if out.Rate != 8000 || !slices.Equal(out.Samples, []float32{0, 0.5, -1, top, top, -1}) {
		t.Errorf("%v", out)
	}
	if out.Duration() != 750*time.Microsecond || (&Clip{}).Duration() != 0 {
		t.Error(out.Duration())
	}
	if err := os.WriteFile(path, []byte("no sound at all"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := Load(path); !errors.Is(err, ErrFormat) || !strings.Contains(err.Error(), "a.wav") {
		t.Error(err)
	}
	if Save(filepath.Join(path, "b"), in) == nil || Write(&bytes.Buffer{}, nil) == nil || Write(&bytes.Buffer{}, &Clip{Rate: 1, Samples: []float32{float32(math.NaN())}}) == nil {
		t.Error("wrong clips were written")
	}
}

// A tone must keep its frequency, and one that the new rate cannot hold must
// disappear.
func TestResample(t *testing.T) {
	for _, c := range []struct{ from, to int }{{16000, 8000}, {8000, 16000}, {44100, 16000}, {48000, 16000}, {11025, 9973}} {
		got, err := tone(c.from, c.from/2, 1000, 0.5).Resample(c.to)
		if err != nil {
			t.Fatal(err)
		}
		want := tone(c.to, c.to/2, 1000, 0.5)
		if got.Rate != c.to || max(len(got.Samples)-len(want.Samples), len(want.Samples)-len(got.Samples)) > 1 {
			t.Fatalf("%v: %d samples, want %d", c, len(got.Samples), len(want.Samples))
		}
		for i := 200; i < len(want.Samples)-200; i++ {
			if d := math.Abs(float64(got.Samples[i] - want.Samples[i])); d > 0.002 {
				t.Fatalf("%v: sample %d differs by %v", c, i, d)
			}
		}
	}
	high, err := tone(16000, 8000, 6000, 1).Resample(8000)
	if err != nil {
		t.Fatal(err)
	}
	for i, v := range high.Samples[100 : len(high.Samples)-100] {
		if math.Abs(float64(v)) > 0.002 {
			t.Fatalf("6000 Hz remain at sample %d: %v", i, v)
		}
	}
	same := tone(8000, 10, 100, 1)
	if c, err := same.Resample(8000); c != same || err != nil {
		t.Error("the same rate must return the clip")
	}
	for _, rate := range []int{0, largestRate + 1} {
		if _, err := same.Resample(rate); err == nil {
			t.Errorf("rate %d was accepted", rate)
		}
	}
}

func TestFourier(t *testing.T) {
	f, err := NewFeatures(Config{Rate: 8000, Window: 8 * time.Millisecond, Bands: 10})
	if err != nil {
		t.Fatal(err)
	}
	rng := rand.New(rand.NewPCG(1, 2))
	x := make([]complex128, f.size)
	for i := range x {
		x[i] = complex(rng.NormFloat64(), rng.NormFloat64())
	}
	got := slices.Clone(x)
	fourier(got, f.turns)
	for k := range x {
		var want complex128
		for i, v := range x {
			want += v * cmplx.Rect(1, -2*math.Pi*float64(i*k)/float64(len(x)))
		}
		if cmplx.Abs(got[k]-want) > 1e-10 {
			t.Fatalf("frequency %d: %v, want %v", k, got[k], want)
		}
	}
}

func TestFeatures(t *testing.T) {
	all, err := NewFeatures(Config{Bands: AllFrequencies, Window: 32 * time.Millisecond})
	if err != nil {
		t.Fatal(err)
	}
	if s := all.Shape(time.Second); s[0] != 97 || s[1] != 257 || all.Config().Rate != 16000 {
		t.Errorf("%v, %+v", s, all.Config())
	}
	x, err := all.Compute(tone(16000, 16000, 1000, 1)) // 1000 Hz is number 32
	if err != nil {
		t.Fatal(err)
	}
	if v := at(x, 5, 32); math.Abs(float64(v)) > 0.01 {
		t.Errorf("a full tone has the strength %v, want 0", v)
	}
	if v := at(x, 5, 100); v > -13 {
		t.Errorf("another frequency has the strength %v", v)
	}

	f, err := NewFeatures(Config{})
	if err != nil {
		t.Fatal(err)
	}
	// Higher tones must be in higher bands, at any rate of the recording.
	last := -1
	for _, hz := range []float64{100, 300, 700, 1500, 3000, 6000} {
		x, err := f.Compute(tone(44100, 22050, hz, 0.3))
		if err != nil {
			t.Fatal(err)
		}
		row := x.Data()[10*f.Bands() : 11*f.Bands()]
		best := slices.Index(row, slices.Max(row))
		if best <= last {
			t.Errorf("%v Hz: band %d after %d", hz, best, last)
		}
		last = best
	}
	silent, err := f.Compute(&Clip{Rate: 16000, Samples: make([]float32, 400)})
	if err != nil {
		t.Fatal(err)
	}
	if s := silent.Shape(); s[0] != 1 || s[1] != 40 || math.Abs(float64(at(silent, 0, 0))+13.8) > 0.1 {
		t.Errorf("silence: %v %v", s, at(silent, 0, 0))
	}
	// Many bands are narrower than the distance of the frequencies.
	narrow, err := NewFeatures(Config{Rate: 8000, Bands: 100})
	if err != nil {
		t.Fatal(err)
	}
	for i, b := range narrow.bands {
		if len(b.weights) == 0 {
			t.Errorf("band %d is empty", i)
		}
	}
}

func TestFeatureErrors(t *testing.T) {
	for _, c := range []Config{{Rate: -1}, {Window: -1}, {Step: 2 * time.Minute}, {Lowest: 9000}, {Highest: 9000}, {Bands: -2}, {Bands: 1000}, {Window: time.Microsecond}, {Step: time.Microsecond}} {
		if _, err := NewFeatures(c); err == nil {
			t.Errorf("%+v was accepted", c)
		}
	}
	f, err := NewFeatures(Config{})
	if err != nil {
		t.Fatal(err)
	}
	for name, c := range map[string]*Clip{"nil": nil, "short": {Rate: 16000, Samples: make([]float32, 399)}, "no rate": {Samples: make([]float32, 999)}} {
		if _, err := f.Compute(c); err == nil {
			t.Errorf("Compute: %s was accepted", name)
		}
		if name != "short" {
			if _, err := f.Fit(c, time.Second); err == nil {
				t.Errorf("Fit: %s was accepted", name)
			}
		}
	}
	if _, err := f.Fit(tone(16000, 100, 100, 1), time.Millisecond); err == nil {
		t.Error("a length of less than a window was accepted")
	}
}

// Sound in pieces of any size must give the same rows as all at once, also if
// there are gaps between the windows.
func TestStream(t *testing.T) {
	clips, _ := synth.Words(1, 1)
	c := &Clip{Rate: synth.WordRate, Samples: clips[0]}
	for _, step := range []time.Duration{10 * time.Millisecond, 70 * time.Millisecond} {
		f, err := NewFeatures(Config{Rate: synth.WordRate, Step: step})
		if err != nil {
			t.Fatal(err)
		}
		want, err := f.Compute(c)
		if err != nil {
			t.Fatal(err)
		}
		s := f.NewStream()
		for _, size := range []int{1, 77, 1000, 8000} {
			var got []float32
			for piece := range slices.Chunk(c.Samples, size) {
				if err := s.Write(piece, func(row []float32) error { got = append(got, row...); return nil }); err != nil {
					t.Fatal(err)
				}
			}
			if !slices.Equal(got, want.Data()) {
				t.Errorf("step %v, pieces of %d: %d values, want %d", step, size, len(got), want.Len())
			}
			s.Reset()
		}
		// After an error, nothing is lost.
		stop, count := errors.New("stop"), 0
		err = s.Write(c.Samples, func([]float32) error {
			if count++; count == 3 {
				return stop
			}
			return nil
		})
		if !errors.Is(err, stop) {
			t.Error(err)
		}
		if err := s.Write(nil, func([]float32) error { count++; return nil }); err != nil || count != want.Dim(0) {
			t.Errorf("%d steps, want %d, %v", count, want.Dim(0), err)
		}
	}
}

func TestFolder(t *testing.T) {
	dir := t.TempDir()
	for name, c := range map[string]*Clip{"b/long.wav": tone(8000, 9000, 500, 0.4), "a/short.WAV": tone(8000, 1000, 500, 0.4), "a/note.txt": tone(8000, 1, 1, 1), ".git/x.wav": tone(8000, 1, 1, 1)} {
		path := filepath.Join(dir, name)
		if err := os.MkdirAll(filepath.Dir(path), 0o700); err != nil {
			t.Fatal(err)
		}
		if err := Save(path, c); err != nil {
			t.Fatal(err)
		}
	}
	if err := os.WriteFile(filepath.Join(dir, "readme.txt"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	f, err := NewFeatures(Config{Rate: 8000})
	if err != nil {
		t.Fatal(err)
	}
	set, labels, err := Folder(dir, f, time.Second/2)
	if err != nil {
		t.Fatal(err)
	}
	b, err := set.Batch([]int{0, 1})
	if err != nil {
		t.Fatal(err)
	}
	if !slices.Equal(labels, []string{"a", "b"}) || !slices.Equal(b.Classes, []int{0, 1}) || !slices.Equal(b.X.Shape()[1:], f.Shape(time.Second/2)) {
		t.Errorf("%v %v %v", labels, b.Classes, b.X.Shape())
	}
	// The short recording has silence on both sides.
	steps := b.X.Dim(1)
	loud := func(step int) float32 { return slices.Max(b.X.Data()[step*f.Bands() : (step+1)*f.Bands()]) }
	if loud(0) > -13 || loud(steps-1) > -13 || loud(steps/2) < -5 {
		t.Error("the short recording is not in the middle")
	}
	if err := os.WriteFile(filepath.Join(dir, "a", "bad.wav"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if set, _, err = Folder(dir, f, time.Second); err != nil {
		t.Fatal(err)
	}
	if _, err := set.Batch([]int{0}); !errors.Is(err, ErrFormat) {
		t.Error(err)
	}
	if _, _, err := Folder(t.TempDir(), f, time.Second); err == nil {
		t.Error("an empty folder was accepted")
	}
	if _, _, err := Folder(filepath.Join(dir, "none"), f, time.Second); err == nil {
		t.Error("a missing folder was accepted")
	}
	if _, _, err := Folder(dir, f, 0); err == nil {
		t.Error("no length was accepted")
	}
	if _, _, err := Folder(dir, nil, time.Second); err == nil {
		t.Error("no features were accepted")
	}
}

func TestLoudest(t *testing.T) {
	x := make([]float32, 100)
	x[60], x[63] = 1, -1
	if from := loudest(x, 10); from > 60 || from+10 <= 63 {
		t.Error("the loud part is missing")
	}
	if from := loudest(make([]float32, 100), 10); from != 0 {
		t.Errorf("silence starts at %d", from)
	}
}

func TestTransforms(t *testing.T) {
	const steps, bands = 12, 5
	rng := synth.Rand(4)
	newSample := func() *tensor.Tensor {
		x, err := tensor.New(steps, bands)
		if err != nil {
			t.Fatal(err)
		}
		for i := range x.Data() {
			x.Data()[i] = float32(i / bands)
		}
		return x
	}
	moved, masked := map[float32]bool{}, 0
	for range 200 {
		x := newSample()
		Delay(3)(rng, x)
		by := at(x, 6, 0) - 6
		moved[by] = true
		for i := 3; i < steps-3; i++ {
			if at(x, i, 2)-float32(i) != by {
				t.Fatal("steps moved by different distances")
			}
		}
		x = newSample()
		Mask(4, 2)(rng, x)
		changed := 0
		for i := range steps {
			for k := range bands {
				if at(x, i, k) != float32(i) {
					changed++
				}
			}
		}
		if changed > 4*bands+2*steps {
			t.Fatalf("%d values are hidden", changed)
		}
		masked += changed
	}
	if len(moved) != 7 || masked == 0 {
		t.Errorf("%d distances, %d hidden values", len(moved), masked)
	}
	row, err := tensor.New(4)
	if err != nil {
		t.Fatal(err)
	}
	for _, f := range []data.Transform{Delay(2), Mask(2, 2)} {
		f(rng, row) // not a sequence: nothing happens
	}
}

func FuzzRead(f *testing.F) {
	f.Add(file(1, 2, 16, 8000, nil, []byte{1, 2, 3, 4}))
	f.Add(file(0xfffe, 1, 24, 44100, make([]byte, 24), []byte{1, 2, 3}))
	f.Fuzz(func(t *testing.T, b []byte) {
		c, err := Read(bytes.NewReader(b))
		if err != nil {
			return
		}
		var again bytes.Buffer
		if err := Write(&again, c); err != nil {
			t.Fatal(err)
		}
	})
}

func BenchmarkFeatures(b *testing.B) {
	f, err := NewFeatures(Config{})
	if err != nil {
		b.Fatal(err)
	}
	c := tone(16000, 16000, 440, 0.5)
	b.ReportAllocs()
	for b.Loop() {
		if _, err := f.Compute(c); err != nil {
			b.Fatal(err)
		}
	}
}
