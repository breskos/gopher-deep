package synth

import (
	"math"
	"math/rand/v2"
)

// WordRate is the number of samples per second of Words.
const WordRate = 8000

// WordNames are the names of the classes of Words.
var WordNames = []string{"yes", "no", "stop", "up", "noise"}

// phone is a sound of a word: two resonances of the mouth, or noise around a
// frequency.
type phone struct {
	first, second float64 // resonances in Hertz
	hiss          float64 // center of the noise, or 0
	length        float64 // in seconds
}

var wordPhones = [][]phone{
	{{280, 2250, 0, 0.08}, {550, 1850, 0, 0.16}, {0, 0, 3400, 0.16}},
	{{250, 1300, 0, 0.09}, {500, 900, 0, 0.12}, {350, 750, 0, 0.14}},
	{{0, 0, 3400, 0.13}, {0, 0, 0, 0.05}, {650, 1000, 0, 0.17}, {0, 0, 0, 0.05}, {0, 0, 900, 0.03}},
	{{680, 1200, 0, 0.16}, {0, 0, 0, 0.06}, {0, 0, 900, 0.04}},
}

// Words returns n recordings of artificial words in turns, one second each, and
// their classes. Voice, speed, loudness, start and background noise are random.
// They are much easier to recognize than real speech.
func Words(n int, seed uint64) (clips [][]float32, classes []int) {
	rng := Rand(seed)
	for i := range n {
		class := i % len(WordNames)
		x := make([]float64, WordRate)
		if class < len(wordPhones) {
			speak(x, wordPhones[class], rng)
		}
		clip, noise := make([]float32, len(x)), 0.003+0.02*rng.Float64()
		for k, v := range x {
			clip[k] = float32(min(max(v+noise*rng.NormFloat64(), -1), 1)) // the range of a recording
		}
		clips, classes = append(clips, clip), append(classes, class)
	}
	return clips, classes
}

func speak(x []float64, word []phone, rng *rand.Rand) {
	pitch, mouth := 90+140*rng.Float64(), 0.88+0.24*rng.Float64()
	speed, loud := 0.8+0.4*rng.Float64(), 0.1+0.3*rng.Float64()
	var length float64
	for _, p := range word {
		length += p.length * speed
	}
	at := rng.Float64() * (float64(len(x))/WordRate - length)
	for _, p := range word {
		from, n := int(at*WordRate), int(p.length*speed*WordRate)
		at += p.length * speed
		var filtered, before float64
		for i := range n {
			if from+i >= len(x) {
				break
			}
			t := float64(from+i) / WordRate
			// Every sound begins and ends softly.
			edge := min(1, float64(min(i, n-i))/(0.01*WordRate))
			var v float64
			switch {
			case p.hiss > 0:
				// Noise through a simple resonance.
				turn, damp := 2*math.Pi*p.hiss*mouth/WordRate, 0.8
				next := 2*damp*math.Cos(turn)*filtered - damp*damp*before + 0.3*rng.NormFloat64()
				before, filtered = filtered, next
				v = 0.5 * next
			case p.first > 0:
				for h := 1; float64(h)*pitch < 3600; h++ {
					hz := float64(h) * pitch
					strength := resonance(hz, p.first*mouth, 90) + 0.5*resonance(hz, p.second*mouth, 130)
					v += strength * math.Sin(2*math.Pi*hz*t)
				}
			}
			x[from+i] += loud * edge * v
		}
	}
}

func resonance(hz, center, width float64) float64 {
	d := (hz - center) / width
	return 1 / (1 + d*d)
}
