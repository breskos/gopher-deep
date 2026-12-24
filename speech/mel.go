package speech

import (
	"math"
)

// The sound that Whisper reads: 16,000 samples per second in pieces of 30 seconds, windows of
// 400 samples every 160.
const (
	rate    = 16000
	window  = 400
	hop     = 160
	piece   = 30 * rate
	frames  = piece / hop
	columns = window/2 + 1 // frequencies of a window
)

// filters returns the mel filters of Whisper, as librosa computes them with the scale and
// the normalization of Slaney: [bands][columns].
func filters(bands int) [][]float64 {
	const (
		linear  = 200.0 / 3 // Hertz per mel below 1000 Hertz
		knee    = 1000.0
		kneeMel = knee / linear
	)
	logStep := math.Log(6.4) / 27
	toMel := func(hz float64) float64 {
		if hz < knee {
			return hz / linear
		}
		return kneeMel + math.Log(hz/knee)/logStep
	}
	toHz := func(mel float64) float64 {
		if mel < kneeMel {
			return mel * linear
		}
		return knee * math.Exp(logStep*(mel-kneeMel))
	}
	top := toMel(rate / 2)
	points := make([]float64, bands+2)
	for i := range points {
		points[i] = toHz(top * float64(i) / float64(bands+1))
	}
	out := make([][]float64, bands)
	for i := range out {
		out[i] = make([]float64, columns)
		scale := 2 / (points[i+2] - points[i])
		for k := range out[i] {
			hz := float64(k) * rate / window
			lower := (hz - points[i]) / (points[i+1] - points[i])
			upper := (points[i+2] - hz) / (points[i+2] - points[i+1])
			out[i][k] = max(0, min(lower, upper)) * scale
		}
	}
	return out
}

// basis returns the rows of the Fourier transform of a window with the Hann window in it:
// [2·columns, window], the cosines and then the negative sines.
func basis() []float32 {
	out := make([]float32, 2*columns*window)
	for k := range columns {
		for n := range window {
			hann := 0.5 - 0.5*math.Cos(2*math.Pi*float64(n)/window)
			angle := 2 * math.Pi * float64(k*n%window) / window
			out[k*window+n] = float32(hann * math.Cos(angle))
			out[(columns+k)*window+n] = float32(-hann * math.Sin(angle))
		}
	}
	return out
}

// windows cuts 30 seconds of sound, filled up with silence, into the windows of Whisper:
// [frames, window]. Like torch.stft with center, the sound is mirrored at both ends.
func windows(samples []float32) []float32 {
	padded := make([]float32, piece+window)
	copy(padded[window/2:], samples[:min(len(samples), piece)])
	sound := padded[window/2 : window/2+piece]
	for i := range window / 2 {
		padded[window/2-1-i] = sound[i+1]
		padded[window/2+piece+i] = sound[piece-2-i]
	}
	out := make([]float32, frames*window)
	for f := range frames {
		copy(out[f*window:(f+1)*window], padded[f*hop:])
	}
	return out
}

// logMel turns the result of the Fourier transform, [frames, 2·columns], into the input of
// Whisper: [bands, frames], the logarithm of the strength of every band, at most 8 below the
// loudest, and scaled to about -1 to 1.
func logMel(spectrum []float32, filters [][]float64) []float32 {
	bands := len(filters)
	out := make([]float32, bands*frames)
	power := make([]float64, columns)
	top := math.Inf(-1)
	for f := range frames {
		row := spectrum[f*2*columns : (f+1)*2*columns]
		for k := range power {
			re, im := float64(row[k]), float64(row[columns+k])
			power[k] = re*re + im*im
		}
		for b, weights := range filters {
			sum := 0.0
			for k, w := range weights {
				sum += w * power[k]
			}
			v := math.Log10(max(sum, 1e-10))
			out[b*frames+f] = float32(v)
			top = max(top, v)
		}
	}
	for i, v := range out {
		out[i] = float32((max(float64(v), top-8) + 4) / 4)
	}
	return out
}
