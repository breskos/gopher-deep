package gpu

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"net"
	"runtime"
	"slices"
	"sync"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/cluster"
	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/internal/device"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// images returns pictures of two kinds: with a bright row or a bright column.
func images(t testing.TB, n int) (*tensor.Tensor, data.Dataset) {
	t.Helper()
	rng := rand.New(rand.NewPCG(7, 7))
	x, err := tensor.New(n, 1, 12, 12)
	if err != nil {
		t.Fatal(err)
	}
	classes := make([]int, n)
	for i := range classes {
		classes[i] = rng.IntN(2)
		at := rng.IntN(12)
		for k := range 144 {
			v := rng.NormFloat64() * 0.3
			if classes[i] == 0 && k/12 == at || classes[i] == 1 && k%12 == at {
				v++
			}
			x.Data()[i*144+k] = float32(v)
		}
	}
	set, err := data.Classification(x, classes)
	if err != nil {
		t.Fatal(err)
	}
	return x, set
}

// TestFit trains a network on the card. It must learn as well as on the CPU, and
// both must agree about its outputs.
func TestFit(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a network")
	}
	c := card(t)
	c.least = 0 // everything, although it is not worth it
	_, train := images(t, 400)
	x, val := images(t, 200)
	n, err := nn.New(nn.Config{Input: []int{1, 12, 12}, Layers: models.CNN(2), Rand: rand.New(rand.NewPCG(1, 1))})
	if err != nil {
		t.Fatal(err)
	}
	h, err := nn.Fit(context.Background(), n, train, val, nn.FitConfig{Epochs: 6, Device: c, Rand: rand.New(rand.NewPCG(2, 2))})
	if err != nil {
		t.Fatal(err)
	}
	if best := h.Epochs[h.BestEpoch]; best.ValAccuracy < 0.95 {
		t.Errorf("only %.2f right", best.ValAccuracy)
	}
	want, err := n.PredictBatch(x)
	if err != nil {
		t.Fatal(err)
	}
	var wg sync.WaitGroup
	for range 4 { // several goroutines share the card
		wg.Add(1)
		go func() {
			defer wg.Done()
			p := n.PredictorOn(c)
			for range 5 {
				got, err := p.PredictBatch(x)
				if err != nil {
					t.Error(err)
					return
				}
				for i, v := range got.Data() {
					if d := math.Abs(float64(v - want.Data()[i])); !(d < 1e-3) {
						t.Errorf("output %d is %v, on the CPU %v", i, v, want.Data()[i])
						return
					}
				}
			}
		}()
	}
	wg.Wait()
}

// TestActivations trains with every activation and with Muon, on the card and on
// the CPU. Some of them run on the CPU in both cases.
func TestActivations(t *testing.T) {
	c := card(t)
	c.least = 0
	x, train := images(t, 200)
	var outputs [2]*tensor.Tensor
	for i, d := range []grad.Device{nil, c} {
		n, err := nn.New(nn.Config{Input: []int{1, 12, 12}, Rand: rand.New(rand.NewPCG(1, 1)), Layers: []nn.Layer{
			nn.Conv(8, 3), nn.Mish(), nn.Conv(8, 3, nn.Stride(2)), nn.PReLU(), nn.Conv(8, 3), nn.HardSwish(), nn.Flatten(), nn.Dense(16), nn.Softplus(), nn.Dense(2),
		}})
		if err != nil {
			t.Fatal(err)
		}
		if _, err := nn.Fit(context.Background(), n, train, nil, nn.FitConfig{Epochs: 1, Optimizer: nn.Muon(), Device: d, Rand: rand.New(rand.NewPCG(2, 2))}); err != nil {
			t.Fatal(err)
		}
		if outputs[i], err = n.PredictorOn(d).PredictBatch(x); err != nil {
			t.Fatal(err)
		}
	}
	for i, v := range outputs[1].Data() {
		if want := outputs[0].Data()[i]; !(math.Abs(float64(v-want)) < 0.02) {
			t.Fatalf("output %d is %v, on the CPU %v", i, v, want)
		}
	}
}

func TestMaxPool(t *testing.T) {
	c := card(t)
	rng := rand.New(rand.NewPCG(3, 3))
	for _, k := range [][]int{{2, 9, 7, 3, 2, 1}, {1, 8, 8, 2, 2, 0}, {3, 6, 5, 3, 1, 1}} {
		var results [2][]float32
		oh, ow := (k[1]+2*k[5]-k[3])/k[4]+1, (k[2]+2*k[5]-k[3])/k[4]+1
		x, g := make([]float32, k[0]*k[1]*k[2]), make([]float32, k[0]*oh*ow)
		for i := range x {
			x[i] = float32(rng.IntN(9)) // equal values, of which the first one counts
		}
		for i := range g {
			g[i] = float32(rng.NormFloat64())
		}
		for i, d := range []device.Device{&device.Reference{}, c} {
			memory := func(x []float32) device.Memory {
				m, err := d.Alloc(len(x))
				if err != nil {
					t.Fatal(err)
				}
				if err := d.Write(m, x); err != nil {
					t.Fatal(err)
				}
				return m
			}
			y, from, gx := memory(g), memory(g), memory(x)
			for _, r := range []device.Call{
				{Kernel: device.MaxPool, Memory: []device.Memory{y, memory(x), from}, Ints: k},
				{Kernel: device.MaxPoolBack, Memory: []device.Memory{gx, memory(g), from}, Ints: append(k[:6:6], 1)},
			} {
				if err := d.Run(r); err != nil {
					t.Fatal(err)
				}
			}
			a, b := make([]float32, len(g)), make([]float32, len(x))
			if err := d.Read([][]float32{a, b}, []device.Memory{y, gx}); err != nil {
				t.Fatal(err)
			}
			results[i] = append(a, b...)
		}
		for i, v := range results[0] {
			if math.Abs(float64(v-results[1][i])) > 1e-5 {
				t.Errorf("%v: value %d is %v, want %v", k, i, results[1][i], v)
				break
			}
		}
	}
}

func TestMemory(t *testing.T) {
	c := card(t)
	if _, err := c.Alloc(int(c.largest)); !errors.Is(err, ErrMemory) {
		t.Errorf("too much memory: %v", err)
	}
	// The card gets back what nobody uses anymore.
	for range 50 {
		if _, err := c.Alloc(1000); err != nil {
			t.Fatal(err)
		}
	}
	for i := 0; ; i++ {
		runtime.GC()
		if _, err := c.Alloc(1); err != nil { // sorts the returned memory
			t.Fatal(err)
		}
		c.mu.Lock()
		n := len(c.free[1000])
		c.mu.Unlock()
		if n > 0 {
			break
		}
		if i == 1000 {
			t.Fatal("no memory comes back")
		}
	}
	// More results than fit into one transfer, and none at all.
	c.largest = 4000
	m, err := c.Alloc(1000)
	if err != nil {
		t.Fatal(err)
	}
	x := make([]float32, 1000)
	for i := range x {
		x[i] = float32(i)
	}
	if err := errors.Join(c.Write(m, x), c.Write(m, nil)); err != nil {
		t.Fatal(err)
	}
	a, b := make([]float32, 1000), make([]float32, 1000)
	if err := c.Read([][]float32{a, nil, b}, []device.Memory{m, m, m}); err != nil || a[999] != 999 || b[999] != 999 {
		t.Errorf("%v %v %v", a[999], b[999], err)
	}
	if err := c.Read([][]float32{nil}, []device.Memory{m}); err != nil {
		t.Error(err)
	}
	if err := c.Run(device.Call{Kernel: -1}); err == nil {
		t.Error("an unknown kernel must be an error")
	}
	// A kernel that waits must see the values from before a later Write.
	y, err := c.Alloc(1000)
	if err != nil {
		t.Fatal(err)
	}
	double := device.Call{Kernel: device.Unary, Memory: []device.Memory{y, m}, Ints: []int{device.Linear, 0}, Floats: []float32{2, 0}}
	if err := errors.Join(c.Run(double), c.Write(m, make([]float32, 1000)), c.Read([][]float32{a}, []device.Memory{y})); err != nil || a[999] != 1998 {
		t.Errorf("%v %v", a[999], err)
	}
	// Many kernels are sent in several groups.
	for range 2*slots + 5 {
		if err := c.Run(double); err != nil {
			t.Fatal(err)
		}
	}

	if err := c.Run(double); err != nil {
		t.Fatal(err)
	}
	c.Close()
	c.Close()
	_, alloc := c.Alloc(1)
	for i, err := range []error{alloc, c.Write(m, x), c.Read([][]float32{x}, []device.Memory{m}), c.Run(double)} {
		if !errors.Is(err, ErrClosed) {
			t.Errorf("call %d after Close: %v", i, err)
		}
	}
	n, err := nn.New(nn.Config{Input: []int{2000}, Layers: []nn.Layer{nn.Dense(2000)}})
	if err != nil {
		t.Fatal(err)
	}
	many, err := tensor.New(10, 2000)
	if err != nil {
		t.Fatal(err)
	}
	if _, err := n.PredictorOn(c).PredictBatch(many); !errors.Is(err, ErrClosed) {
		t.Errorf("prediction after Close: %v", err)
	}
}

// BenchmarkNetworks measures training steps and predictions on the CPU and on the
// card.
func BenchmarkNetworks(b *testing.B) {
	text := models.TransformerConfig{Width: 256, Heads: 8, Blocks: 4}
	for _, c := range []struct {
		name    string
		input   []int
		tokens  int
		samples int
		layers  func() []nn.Layer
	}{
		{"dense", []int{784}, 0, 256, func() []nn.Layer {
			return []nn.Layer{nn.Dense(1024), nn.ReLU(), nn.Dense(1024), nn.ReLU(), nn.Dense(10)}
		}},
		{"CNN", []int{3, 32, 32}, 0, 128, func() []nn.Layer { return models.CNN(10) }},
		{"ResNet18", []int{3, 224, 224}, 0, 16, func() []nn.Layer { return models.ResNet18(10) }},
		{"MobileNet", []int{3, 224, 224}, 0, 16, func() []nn.Layer { return models.MobileNet(10) }},
		{"transformer", []int{128}, 1000, 32, func() []nn.Layer { return models.LanguageModel(1000, text) }},
	} {
		x, err := tensor.New(append([]int{c.samples}, c.input...)...)
		if err != nil {
			b.Fatal(err)
		}
		rng := rand.New(rand.NewPCG(1, 1))
		for i := range x.Data() {
			x.Data()[i] = float32(rng.NormFloat64())
			if c.tokens > 0 {
				x.Data()[i] = float32(rng.IntN(c.tokens))
			}
		}
		for _, on := range []string{"CPU", "card"} {
			var d grad.Device
			if on == "card" {
				d = card(b)
			}
			n, err := nn.New(nn.Config{Input: c.input, Layers: c.layers(), Rand: rng})
			if err != nil {
				b.Fatal(err)
			}
			b.Run(c.name+"/train/"+on, func(b *testing.B) {
				tr, err := nn.NewTrainer(n, nn.FitConfig{Device: d, Rand: rng})
				if err != nil {
					b.Fatal(err)
				}
				step := func() {
					_, err := tr.Step(func(t *grad.Tape) *grad.Var {
						y := tr.Forward(t, t.Const(x))
						size, _ := tensor.Size(y.Shape())
						return t.CrossEntropy(y, make([]int, size/y.Dim(-1)))
					})
					if err != nil {
						b.Fatal(err)
					}
				}
				step()
				b.ResetTimer()
				for range b.N {
					step()
				}
				b.ReportMetric(float64(b.N*c.samples)/b.Elapsed().Seconds(), "samples/s")
			})
			b.Run(c.name+"/predict/"+on, func(b *testing.B) {
				p := n.PredictorOn(d)
				predict := p.PredictBatch
				if d == nil {
					predict = n.PredictBatch
				}
				if _, err := predict(x); err != nil {
					b.Fatal(err)
				}
				b.ResetTimer()
				for range b.N {
					if _, err := predict(x); err != nil {
						b.Fatal(err)
					}
				}
				b.ReportMetric(float64(b.N*c.samples)/b.Elapsed().Seconds(), "samples/s")
			})
		}
	}
}

// One computer trains on its card, the other on its processor. Both round differently, so
// the weights of the card must follow those that the team agrees on.
func TestTeam(t *testing.T) {
	if testing.Short() {
		t.Skip("trains a network")
	}
	c := card(t)
	c.least = 0
	_, train := images(t, 400)
	_, val := images(t, 200)
	free, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := free.Addr().String()
	_ = free.Close()
	ctx, cancel := context.WithTimeout(context.Background(), time.Minute)
	defer cancel()
	settings := cluster.Config{Secret: "a secret for the tests"}
	var nets [2]*nn.Network
	fit := func(rank int) error {
		var team *cluster.Team
		var err error
		var device grad.Device
		if rank == 0 {
			device = c
			team, err = cluster.Lead(ctx, address, 2, settings)
		} else {
			team, err = cluster.Join(ctx, address, settings)
		}
		if err != nil {
			return err
		}
		defer func() { _ = team.Close() }()
		if nets[rank], err = nn.New(nn.Config{Input: []int{1, 12, 12}, Layers: models.CNN(2)}); err != nil {
			return err
		}
		h, err := nn.Fit(ctx, nets[rank], train, val, nn.FitConfig{Epochs: 6, Device: device, Team: team})
		if err == nil && h.Epochs[h.BestEpoch].ValAccuracy < 0.9 {
			err = fmt.Errorf("computer %d: only %v right", rank, h.Epochs[h.BestEpoch].ValAccuracy)
		}
		return err
	}
	other := make(chan error, 1)
	go func() { other <- fit(1) }()
	if err := errors.Join(fit(0), <-other); err != nil {
		t.Fatal(err)
	}
	for i, p := range nets[0].Params() {
		if !slices.Equal(p.Value.Data(), nets[1].Params()[i].Value.Data()) {
			t.Errorf("%s differs", p.Name)
		}
	}
}
