// Package sound prepares recordings for networks: it reads WAV files and turns
// sound into the strength of its frequencies over time, which networks
// understand far better than the raw wave.
//
//	clip, err := sound.Load("yes.wav")
//	f, err := sound.NewFeatures(sound.Config{})
//	x, err := f.Compute(clip) // [steps, bands] for a network
//
// Folder returns a data set of recordings in one folder per class, and
// Features.NewStream follows a microphone.
package sound

import (
	"bufio"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
	"os"
	"time"
)

// ErrFormat is returned for files that are not WAV files or damaged.
var ErrFormat = errors.New("sound: invalid WAV file")

// Clip is a recording with one channel. The samples are usually between -1 and
// 1.
type Clip struct {
	Rate    int // samples per second
	Samples []float32
}

// Duration returns the length of the recording.
func (c *Clip) Duration() time.Duration {
	if c.Rate < 1 {
		return 0
	}
	return time.Duration(float64(len(c.Samples)) / float64(c.Rate) * float64(time.Second))
}

const largestRate = 1 << 20

// Load reads a WAV file with whole numbers of 8, 16, 24 or 32 bits or with
// floating-point numbers. Several channels are averaged. For other formats such
// as MP3, convert the files first, for example with ffmpeg.
func Load(path string) (*Clip, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	c, err := Read(bufio.NewReader(f))
	if err != nil {
		return nil, fmt.Errorf("%s: %w", path, err)
	}
	return c, nil
}

// Read is like Load for a file that is already open.
func Read(r io.Reader) (*Clip, error) {
	var head [12]byte
	if _, err := io.ReadFull(r, head[:]); err != nil {
		return nil, cut(err)
	}
	if string(head[:4]) != "RIFF" || string(head[8:]) != "WAVE" {
		return nil, fmt.Errorf("%w: it does not start with RIFF and WAVE", ErrFormat)
	}
	var format []byte
	for {
		var chunk [8]byte
		if _, err := io.ReadFull(r, chunk[:]); err != nil {
			return nil, cut(err)
		}
		size := int64(binary.LittleEndian.Uint32(chunk[4:]))
		switch string(chunk[:4]) {
		case "fmt ":
			if size < 16 || size > 1<<16 {
				return nil, fmt.Errorf("%w: a description of %d bytes", ErrFormat, size)
			}
			format = make([]byte, size)
			if _, err := io.ReadFull(r, format); err != nil {
				return nil, cut(err)
			}
		case "data":
			if format == nil {
				return nil, fmt.Errorf("%w: sound without a description", ErrFormat)
			}
			// Programs that do not know the length yet write the largest one.
			open := size == math.MaxUint32
			b, err := io.ReadAll(io.LimitReader(r, size))
			if err != nil {
				return nil, err
			}
			if int64(len(b)) < size && !open {
				return nil, fmt.Errorf("%w: it ends after %d of %d bytes", ErrFormat, len(b), size)
			}
			return decode(format, b)
		default:
			if _, err := io.CopyN(io.Discard, r, size); err != nil {
				return nil, cut(err)
			}
		}
		if size%2 == 1 {
			if _, err := io.CopyN(io.Discard, r, 1); err != nil {
				return nil, cut(err)
			}
		}
	}
}

func cut(err error) error {
	if errors.Is(err, io.EOF) || errors.Is(err, io.ErrUnexpectedEOF) {
		return fmt.Errorf("%w: it ends before the sound", ErrFormat)
	}
	return err
}

// Codes of the WAV format.
const (
	whole      = 1
	floating   = 3
	extensible = 0xfffe // the code follows later
)

func decode(format, b []byte) (*Clip, error) {
	code, channels := binary.LittleEndian.Uint16(format), int(binary.LittleEndian.Uint16(format[2:]))
	rate, bits := int64(binary.LittleEndian.Uint32(format[4:])), int(binary.LittleEndian.Uint16(format[14:]))
	if code == extensible && len(format) >= 26 {
		code = binary.LittleEndian.Uint16(format[24:])
	}
	if channels < 1 || rate < 1 || rate > largestRate {
		return nil, fmt.Errorf("%w: %d channels with %d samples per second", ErrFormat, channels, rate)
	}
	var value func(b []byte) float64
	switch {
	case code == whole && bits == 8:
		value = func(b []byte) float64 { return (float64(b[0]) - 128) / 128 }
	case code == whole && bits == 16:
		value = func(b []byte) float64 { return float64(int16(binary.LittleEndian.Uint16(b))) / (1 << 15) }
	case code == whole && bits == 24:
		value = func(b []byte) float64 {
			return float64(int32(uint32(b[0])<<8|uint32(b[1])<<16|uint32(b[2])<<24)) / (1 << 31)
		}
	case code == whole && bits == 32:
		value = func(b []byte) float64 { return float64(int32(binary.LittleEndian.Uint32(b))) / (1 << 31) }
	case code == floating && bits == 32:
		value = func(b []byte) float64 { return float64(math.Float32frombits(binary.LittleEndian.Uint32(b))) }
	case code == floating && bits == 64:
		value = func(b []byte) float64 { return math.Float64frombits(binary.LittleEndian.Uint64(b)) }
	default:
		return nil, fmt.Errorf("%w: samples of type %d with %d bits are not supported", ErrFormat, code, bits)
	}
	size := bits / 8
	c := &Clip{Rate: int(rate), Samples: make([]float32, len(b)/(size*channels))}
	for i := range c.Samples {
		var sum float64
		for k := range channels {
			sum += value(b[(i*channels+k)*size:])
		}
		v := float32(sum / float64(channels))
		if v != v || math.IsInf(float64(v), 0) {
			return nil, fmt.Errorf("%w: sample %d is not a finite number", ErrFormat, i)
		}
		c.Samples[i] = v
	}
	return c, nil
}

// Save writes a WAV file with 16 bits per sample. Values beyond -1 and 1 are cut
// off.
func Save(path string, c *Clip) (err error) {
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	return Write(f, c)
}

// Write is like Save for a file that is already open.
func Write(w io.Writer, c *Clip) error {
	if c == nil || c.Rate < 1 || c.Rate > largestRate || len(c.Samples) > 1<<30 {
		return errors.New("sound: Write needs a clip with a valid rate")
	}
	size := 2 * len(c.Samples)
	b := make([]byte, 0, 44+size)
	b = append(b, "RIFF"...)
	b = binary.LittleEndian.AppendUint32(b, uint32(36+size))
	b = append(b, "WAVEfmt "...)
	b = binary.LittleEndian.AppendUint32(b, 16)
	b = binary.LittleEndian.AppendUint16(b, whole)
	b = binary.LittleEndian.AppendUint16(b, 1)
	b = binary.LittleEndian.AppendUint32(b, uint32(c.Rate))
	b = binary.LittleEndian.AppendUint32(b, uint32(2*c.Rate))
	b = binary.LittleEndian.AppendUint16(b, 2)
	b = binary.LittleEndian.AppendUint16(b, 16)
	b = append(b, "data"...)
	b = binary.LittleEndian.AppendUint32(b, uint32(size))
	for i, v := range c.Samples {
		if v != v {
			return fmt.Errorf("sound: sample %d is not a number", i)
		}
		s := math.Round(min(max(float64(v), -1), 1) * (1 << 15))
		b = binary.LittleEndian.AppendUint16(b, uint16(int16(min(s, 1<<15-1))))
	}
	_, err := w.Write(b)
	return err
}

// Resample returns the recording with another number of samples per second.
// Networks need the same rate for all recordings. Frequencies that the new rate
// cannot hold are removed instead of turning into wrong ones.
func (c *Clip) Resample(rate int) (*Clip, error) {
	if c.Rate < 1 || rate < 1 || max(c.Rate, rate) > largestRate {
		return nil, fmt.Errorf("sound: cannot turn %d into %d samples per second", c.Rate, rate)
	}
	if c.Rate == rate {
		return c, nil
	}
	const crossings = 16 // of the filter on each side
	divisor := gcd(c.Rate, rate)
	from, to := c.Rate/divisor, rate/divisor
	cutoff := min(1, float64(to)/float64(from))
	reach := int(math.Ceil(crossings / cutoff))
	filters := make([][]float32, min(to, 1<<12)) // for every position between two samples
	out := &Clip{Rate: rate, Samples: make([]float32, (len(c.Samples)*to+from-1)/from)}
	for i := range out.Samples {
		at := i * from
		first, phase := at/to-reach+1, at%to
		var filter []float32
		if phase < len(filters) {
			filter = filters[phase]
		}
		if filter == nil {
			filter = lowpass(float64(phase)/float64(to), cutoff, reach, crossings)
			if phase < len(filters) {
				filters[phase] = filter
			}
		}
		var sum float32
		for k := max(0, -first); k < min(len(filter), len(c.Samples)-first); k++ {
			sum += filter[k] * c.Samples[first+k]
		}
		out.Samples[i] = sum
	}
	return out, nil
}

// lowpass returns the weights of the samples around a position between two of
// them: a sine cardinal with a Hann window.
func lowpass(position, cutoff float64, reach int, crossings float64) []float32 {
	f, sum := make([]float64, 2*reach), 0.0
	for k := range f {
		x := (float64(k-reach+1) - position) * cutoff
		if math.Abs(x) < crossings {
			f[k] = 0.5 + 0.5*math.Cos(math.Pi*x/crossings)
			if x != 0 {
				f[k] *= math.Sin(math.Pi*x) / (math.Pi * x)
			}
		}
		sum += f[k]
	}
	out := make([]float32, len(f))
	for k, v := range f {
		out[k] = float32(v / sum)
	}
	return out
}

func gcd(a, b int) int {
	for b != 0 {
		a, b = b, a%b
	}
	return a
}
