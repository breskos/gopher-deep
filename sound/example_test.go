package sound_test

import (
	"fmt"
	"log"
	"math"

	"github.com/breskos/gopher-deep/sound"
)

// A high tone is strong in another band than a low one.
func ExampleFeatures_Compute() {
	f, err := sound.NewFeatures(sound.Config{Rate: 8000, Bands: 10})
	if err != nil {
		log.Fatal(err)
	}
	for _, hertz := range []float64{200, 2000} {
		clip := &sound.Clip{Rate: 8000, Samples: make([]float32, 4000)} // half a second
		for i := range clip.Samples {
			clip.Samples[i] = float32(math.Sin(2 * math.Pi * hertz * float64(i) / 8000))
		}
		x, err := f.Compute(clip)
		if err != nil {
			log.Fatal(err)
		}
		first, strongest := x.Data()[:f.Bands()], 0
		for band, v := range first {
			if v > first[strongest] {
				strongest = band
			}
		}
		fmt.Printf("%v Hz: %d steps, strongest in band %d of %d\n", hertz, x.Dim(0), strongest+1, f.Bands())
	}
	// Output:
	// 200 Hz: 48 steps, strongest in band 1 of 10
	// 2000 Hz: 48 steps, strongest in band 8 of 10
}
