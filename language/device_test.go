package language

import (
	"context"
	"math"
	"testing"

	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/internal/gguf"
)

// A model on a device gives the scores it gives on the processor.
func TestDevice(t *testing.T) {
	for _, typ := range []gguf.Type{gguf.Q4_0, gguf.Q8_0} {
		n := newTiny("llama")
		path := n.writeGGUF(t, typ, n.settings())
		ref := &device.Reference{}
		cpu, card := open(t, path, Config{}), open(t, path, Config{Device: ref})
		a, b := cpu.NewSession(), card.NewSession()
		a.writing, b.writing = true, true
		for _, tokens := range [][]int{{1, 2, 3, 4}, {5}, {6}, {7, 8}} {
			want, err := a.read(context.Background(), tokens, nil)
			if err != nil {
				t.Fatal(err)
			}
			got, err := b.read(context.Background(), tokens, nil)
			if err != nil {
				t.Fatal(err)
			}
			for i := range want {
				// The processor rounds the inputs of packed products to 8 bits.
				if math.Abs(float64(got[i]-want[i])) > 0.05*max(1, math.Abs(float64(want[i]))) {
					t.Fatalf("%v, %v, score %d: %v, want %v", typ, tokens, i, got[i], want[i])
				}
			}
		}
		if ref.Calls[device.LinearBlocks] == 0 || ref.Calls[device.Attend] == 0 {
			t.Errorf("%v: %d products, %d attentions on the device", typ, ref.Calls[device.LinearBlocks], ref.Calls[device.Attend])
		}
		// Cut back, the conversation goes on.
		b.cut(2)
		if _, err := b.read(context.Background(), []int{9}, nil); err != nil {
			t.Fatal(err)
		}
	}
}
