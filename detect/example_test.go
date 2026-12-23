package detect_test

import (
	"context"
	"fmt"
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/detect"
	"github.com/breskos/gopher-deep/tensor"
)

// A pump repeats the same movement. The detector learns it and notices when the
// pump gets stuck, although the value itself is a usual one.
func Example() {
	const steps = 20
	pump := func(i int) float32 { return float32(math.Sin(float64(i) / 3)) }
	series, err := tensor.New(1000, 1)
	if err != nil {
		panic(err)
	}
	for i := range series.Data() {
		series.Data()[i] = pump(i)
	}
	normal, err := data.Windows(series, steps, 1)
	if err != nil {
		panic(err)
	}
	d, err := detect.Train(context.Background(), normal, detect.Config{Rand: rand.New(rand.NewPCG(1, 2))})
	if err != nil {
		panic(err)
	}

	stream, err := d.NewStream()
	if err != nil {
		panic(err)
	}
	for i := range 200 {
		v := pump(i)
		if i >= 100 {
			v = 0.5 // stuck
		}
		r, ok, err := stream.Step(v)
		if err != nil {
			panic(err)
		}
		if ok && i >= 100 && r.Unusual {
			fmt.Println("noticed within 5 steps:", i < 105)
			break
		}
	}
	// Output: noticed within 5 steps: true
}
