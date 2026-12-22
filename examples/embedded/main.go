// Command embedded recognizes digits with a network that is part of the
// program. It has no other files and runs wherever Go runs, for example on
// small ARM boards or as WebAssembly.
package main

import (
	"bytes"
	_ "embed"
	"fmt"
	"log"
	"runtime"
	"time"

	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/persist"
)

// The network was trained and stored with int8 weights by:
//
//	go run ./examples/digits -compact -out examples/embedded/digits.safetensors
//
//go:embed digits.safetensors
var model []byte

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

func run() error {
	net, err := persist.ReadNetwork(bytes.NewReader(model), int64(len(model)))
	if err != nil {
		return err
	}
	fmt.Printf("%s/%s, model of %d KB\n", runtime.GOOS, runtime.GOARCH, len(model)/1000)

	const n = 500
	test, err := synth.Digits(n, 7)
	if err != nil {
		return err
	}
	p := net.NewPredictor()
	right := 0
	var spent time.Duration
	for i := range n {
		b, err := test.Batch([]int{i})
		if err != nil {
			return err
		}
		x, err := b.X.Row(0)
		if err != nil {
			return err
		}
		start := time.Now()
		label, err := p.Classify(x)
		if err != nil {
			return err
		}
		spent += time.Since(start)
		if label == fmt.Sprint(b.Classes[0]) {
			right++
		}
	}
	fmt.Printf("%d of %d digits right, %v per image\n", right, n, (spent / n).Round(time.Microsecond))
	return nil
}
