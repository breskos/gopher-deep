package sound

import (
	"cmp"
	"errors"
	"fmt"
	"math"
	"math/bits"
	"math/cmplx"
	"sync"
	"time"

	"github.com/breskos/gopher-deep/tensor"
)

// AllFrequencies as Config.Bands keeps every frequency instead of a few bands.
const AllFrequencies = -1

// Config sets how sound is turned into numbers. The zero value of every field
// selects a default that fits speech.
type Config struct {
	// Rate is the number of samples per second. The default is 16000; 8000 is
	// enough for speech on small devices.
	Rate int
	// Window is the length of the sound that one step describes. Default 25 ms.
	Window time.Duration
	// Step is the time from one step to the next. Default 10 ms. Longer steps
	// make networks faster.
	Step time.Duration
	// Bands is the number of groups of frequencies. They are narrow for low and
	// wide for high frequencies, like human hearing (mel scale). Default 40.
	Bands int
	// Lowest and Highest are the limits of the frequencies in Hertz. The defaults
	// are 20 and half of Rate.
	Lowest, Highest float64
}

// Features turns sound into a sequence of steps that hold the strength of every
// band of frequencies, as a natural logarithm. A full, pure tone is about 0 and
// silence -14. Normalize the values with data.Moments and nn.Normalize.
//
// It can be used by several goroutines at the same time.
type Features struct {
	config       Config
	window, step int
	hann         []float64
	size         int          // of the Fourier transform
	turns        []complex128 // its factors
	bands        []band
	scratch      sync.Pool
}

// band is a triangle over neighboring frequencies.
type band struct {
	first   int
	weights []float64
}

const quiet = 1e-6 // added to the strength, so that silence has a logarithm

// NewFeatures checks the settings and prepares the computation.
func NewFeatures(c Config) (*Features, error) {
	c.Rate = cmp.Or(c.Rate, 16000)
	c.Window, c.Step = cmp.Or(c.Window, 25*time.Millisecond), cmp.Or(c.Step, 10*time.Millisecond)
	c.Bands, c.Lowest = cmp.Or(c.Bands, 40), cmp.Or(c.Lowest, 20)
	c.Highest = cmp.Or(c.Highest, float64(c.Rate)/2)
	if c.Rate < 1 || c.Rate > largestRate || c.Window <= 0 || c.Step <= 0 || max(c.Window, c.Step) > time.Minute {
		return nil, fmt.Errorf("sound: invalid windows of %v every %v with %d samples per second", c.Window, c.Step, c.Rate)
	}
	if !(c.Lowest >= 0 && c.Lowest < c.Highest && c.Highest <= float64(c.Rate)/2) {
		return nil, fmt.Errorf("sound: frequencies from %v to %v Hz do not fit to %d samples per second", c.Lowest, c.Highest, c.Rate)
	}
	samples := func(d time.Duration) int { return int(math.Round(d.Seconds() * float64(c.Rate))) }
	f := &Features{config: c, window: samples(c.Window), step: samples(c.Step)}
	if f.window < 2 || f.step < 1 {
		return nil, fmt.Errorf("sound: %v are less than two samples", c.Window)
	}
	f.size = 1 << bits.Len(uint(f.window-1))
	if c.Bands != AllFrequencies && (c.Bands < 1 || c.Bands > f.size/2+1) {
		return nil, fmt.Errorf("sound: %d bands are not possible with %d frequencies", c.Bands, f.size/2+1)
	}
	var sum float64
	f.hann = make([]float64, f.window)
	for i := range f.hann {
		f.hann[i] = 0.5 - 0.5*math.Cos(2*math.Pi*(float64(i)+0.5)/float64(f.window))
		sum += f.hann[i]
	}
	for i := range f.hann {
		f.hann[i] *= 2 / sum // a pure tone of amplitude 1 has the strength 1
	}
	f.turns = make([]complex128, f.size/2)
	for i := range f.turns {
		f.turns[i] = cmplx.Rect(1, -2*math.Pi*float64(i)/float64(f.size))
	}
	if c.Bands != AllFrequencies {
		f.bands = mel(c, f.size)
	}
	f.scratch.New = func() any { s := make([]complex128, f.size); return &s }
	return f, nil
}

// mel returns triangles whose centers have the same distance on the mel scale.
func mel(c Config, size int) []band {
	toMel := func(hz float64) float64 { return 2595 * math.Log10(1+hz/700) }
	toHz := func(mel float64) float64 { return 700 * (math.Pow(10, mel/2595) - 1) }
	low, high := toMel(c.Lowest), toMel(c.Highest)
	// at returns the center of band i as a position between the frequencies.
	at := func(i int) float64 {
		return toHz(low+(high-low)*float64(i+1)/float64(c.Bands+1)) * float64(size) / float64(c.Rate)
	}
	bands := make([]band, c.Bands)
	for i := range bands {
		left, center, right := at(i-1), at(i), at(i+1)
		first := int(math.Ceil(left))
		for k := first; float64(k) < right; k++ {
			w := (float64(k) - left) / (center - left)
			if float64(k) > center {
				w = (right - float64(k)) / (right - center)
			}
			bands[i].weights = append(bands[i].weights, w)
		}
		bands[i].first = first
		var sum float64
		for _, w := range bands[i].weights {
			sum += w
		}
		if sum < 0.5 { // narrower than the distance of two frequencies
			bands[i] = band{first: min(int(math.Round(center)), size/2), weights: []float64{1}}
		}
	}
	return bands
}

// Config returns the settings with all defaults filled in.
func (f *Features) Config() Config { return f.config }

// Bands returns the number of values per step.
func (f *Features) Bands() int {
	if f.bands == nil {
		return f.size/2 + 1
	}
	return len(f.bands)
}

// Steps returns the number of steps for a number of samples.
func (f *Features) Steps(samples int) int {
	if samples < f.window {
		return 0
	}
	return (samples-f.window)/f.step + 1
}

// Shape returns the shape of the features of a recording, for nn.Config.
func (f *Features) Shape(length time.Duration) []int {
	return []int{f.Steps(f.samples(length)), f.Bands()}
}

func (f *Features) samples(d time.Duration) int {
	return int(math.Round(d.Seconds() * float64(f.config.Rate)))
}

// Compute returns the features of a recording, [steps, bands]. A recording with
// another rate is converted first.
func (f *Features) Compute(c *Clip) (*tensor.Tensor, error) {
	if c == nil {
		return nil, errors.New("sound: Compute needs a clip, not nil")
	}
	c, err := c.Resample(f.config.Rate)
	if err != nil {
		return nil, err
	}
	steps := f.Steps(len(c.Samples))
	if steps == 0 {
		return nil, fmt.Errorf("sound: %d samples are less than one window of %d", len(c.Samples), f.window)
	}
	x, err := tensor.New(steps, f.Bands())
	if err != nil {
		return nil, err
	}
	for i := range steps {
		f.row(x.Data()[i*f.Bands():(i+1)*f.Bands()], c.Samples[i*f.step:])
	}
	return x, nil
}

// row computes the features of the first window of the samples.
func (f *Features) row(dst, samples []float32) {
	scratch := f.scratch.Get().(*[]complex128)
	defer f.scratch.Put(scratch)
	s := *scratch
	clear(s)
	for i, h := range f.hann {
		s[i] = complex(float64(samples[i])*h, 0)
	}
	fourier(s, f.turns)
	power := func(k int) float64 { return real(s[k])*real(s[k]) + imag(s[k])*imag(s[k]) }
	if f.bands == nil {
		for k := range dst {
			dst[k] = float32(math.Log(power(k) + quiet))
		}
		return
	}
	for i, b := range f.bands {
		var sum float64
		for k, w := range b.weights {
			if b.first+k <= f.size/2 {
				sum += w * power(b.first+k)
			}
		}
		dst[i] = float32(math.Log(sum + quiet))
	}
}

// fourier computes the fast Fourier transform in place. The length must be a
// power of two, and turns hold the first half of the roots of unity.
func fourier(x, turns []complex128) {
	n := len(x)
	shift := 64 - bits.Len(uint(n-1))
	for i := range x {
		if j := int(bits.Reverse64(uint64(i)) >> shift); j > i {
			x[i], x[j] = x[j], x[i]
		}
	}
	for half := 1; half < n; half *= 2 {
		every := n / (2 * half)
		for o := 0; o < n; o += 2 * half {
			a, b := x[o:o+half], x[o+half:o+2*half]
			for k := range a {
				t := b[k] * turns[k*every]
				a[k], b[k] = a[k]+t, a[k]-t
			}
		}
	}
}

// Stream computes features while the sound arrives, for example from a
// microphone. The rows are the same as those of Compute for the whole sound.
// It must not be used by several goroutines at the same time.
type Stream struct {
	f       *Features
	waiting []float32
	skip    int // samples between windows that nobody needs
	row     []float32
}

// NewStream returns a Stream without any sound.
func (f *Features) NewStream() *Stream { return &Stream{f: f, row: make([]float32, f.Bands())} }

// Reset forgets the sound so far.
func (s *Stream) Reset() { s.waiting, s.skip = s.waiting[:0], 0 }

// Write takes the next samples, any number of them, with the rate of the
// features, and calls step for every step that is complete. The row is
// overwritten afterwards. Together with nn.Stepper, a network listens all the
// time:
//
//	err := stream.Write(samples, func(row []float32) error {
//		scores, err := stepper.Step(row...)
//		// ...
//		return err
//	})
//
// An error of step ends Write and is returned; the remaining samples are kept
// for the next call.
func (s *Stream) Write(samples []float32, step func(row []float32) error) error {
	n := min(s.skip, len(samples))
	s.skip -= n
	s.waiting = append(s.waiting, samples[n:]...)
	at := 0
	defer func() {
		// Move the rest to the front once, not for every step.
		if at > len(s.waiting) {
			s.skip = at - len(s.waiting)
			at = len(s.waiting)
		}
		s.waiting = s.waiting[:copy(s.waiting, s.waiting[at:])]
	}()
	for len(s.waiting)-at >= s.f.window {
		s.f.row(s.row, s.waiting[at:])
		at += s.f.step
		if err := step(s.row); err != nil {
			return err
		}
	}
	return nil
}
