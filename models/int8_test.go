package models

import (
	"testing"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// BenchmarkOptimize measures predictions of one sample on one core and of batches on all.
func BenchmarkOptimize(b *testing.B) {
	photo := []int{3, 224, 224}
	for _, m := range []struct {
		name   string
		input  []int
		layers []nn.Layer
		batch  int
	}{
		{"CNN", []int{1, 28, 28}, CNN(10), 256},
		{"ResNet", []int{1, 28, 28}, ResNet(10, 1, 8), 256},
		{"ResNet18", photo, ResNet18(1000), 16},
		{"MobileNet", photo, MobileNet(1000), 16},
	} {
		n, err := nn.New(nn.Config{Input: m.input, Layers: m.layers})
		if err != nil {
			b.Fatal(err)
		}
		merged, err := n.Optimize()
		if err != nil {
			b.Fatal(err)
		}
		small, err := n.Optimize(nn.Int8())
		if err != nil {
			b.Fatal(err)
		}
		x, _ := tensor.New(m.input...)
		batch, err := tensor.New(append([]int{m.batch}, m.input...)...)
		if err != nil {
			b.Fatal(err)
		}
		for i := range batch.Data() {
			batch.Data()[i] = float32(i*7%61)/30 - 1
		}
		copy(x.Data(), batch.Data())
		for _, v := range []struct {
			name string
			net  *nn.Network
		}{{"as it is", n}, {"optimized", merged}, {"int8", small}} {
			p := v.net.NewPredictor()
			b.Run(m.name+"/"+v.name+"/one", func(b *testing.B) {
				for b.Loop() {
					if _, err := p.Predict(x); err != nil {
						b.Fatal(err)
					}
				}
			})
			b.Run(m.name+"/"+v.name+"/batch", func(b *testing.B) {
				for b.Loop() {
					if _, err := v.net.PredictBatch(batch); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(float64(b.N*m.batch)/b.Elapsed().Seconds(), "samples/s")
			})
		}
	}
}
