// Package serve runs networks in servers: it collects requests that arrive at
// the same time into batches, answers them over HTTP, and warns when the inputs
// no longer look like the training data.
//
//	h, err := serve.NewHandler(net, serve.Config{})
//	defer h.Close()
//	err = serve.ListenAndServe(ctx, "localhost:8080", h)
//
// Handler.Swap replaces the network while the server runs, Handler.Rollback goes
// back, and Handler.Try lets a candidate compute the same requests first.
package serve

import (
	"cmp"
	"context"
	"errors"
	"fmt"
	"log/slog"
	"runtime"
	"slices"
	"sync"
	"time"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

var (
	// ErrBusy is returned if too many requests are waiting.
	ErrBusy = errors.New("serve: too many requests")
	// ErrClosed is returned after Close.
	ErrClosed = errors.New("serve: closed")

	errPanic = errors.New("serve: the network panicked")
)

// Config controls Batcher and Handler. The zero value of every field selects
// its default.
type Config struct {
	// BatchSize is the largest number of samples computed together. Default 32.
	BatchSize int
	// Wait is how long the first request waits for others. The default 0 takes
	// only those that are already there, which costs no time and still forms
	// batches under load.
	Wait time.Duration
	// Queue is the number of requests that may wait. Default 1024. Further ones
	// get ErrBusy, so that a server does not fall behind without end.
	Queue int
	// Workers is the number of goroutines that compute a batch. Zero uses GOMAXPROCS, as in
	// the other packages.
	Workers int
	// Device computes on a graphics card, see the module gopher-deep/gpu. Nil uses
	// the CPU.
	Device grad.Device
	// MaxBody is the largest size of an HTTP request in bytes. The default allows
	// 32 bytes per input value for the number of samples in a batch.
	MaxBody int64
	// Drift observes all inputs of a Handler, or is nil.
	Drift *Drift
	// Limits reject strange inputs of a Handler, or are nil.
	Limits *Limits
	// Version names the network in a Handler.
	Version string
	// Feedback collects predictions of a Handler and their corrections, or is nil.
	Feedback *Feedback
	// Logger gets changes of the model as Info, failures of the server as Error and
	// every request as Debug, never the inputs. The default is slog.Default().
	Logger *slog.Logger
}

type request struct {
	ctx    context.Context
	x      []float32
	answer chan answer
}

type answer struct {
	y   []float32
	err error
}

// Batcher computes predictions of several goroutines together. For small
// networks, nn.Network.Predict is faster; batches help if a prediction takes
// longer than about a tenth of a millisecond and requests overlap. It is safe for
// concurrent use.
type Batcher struct {
	n     *nn.Network
	cfg   Config
	queue chan request
	done  chan struct{}
	mu    sync.RWMutex // protects closed
	shut  bool
}

// NewBatcher starts a Batcher. Close it to release its goroutine.
func NewBatcher(n *nn.Network, cfg Config) (*Batcher, error) {
	if n == nil {
		return nil, errors.New("serve: no network")
	}
	if cfg.BatchSize < 0 || cfg.Queue < 0 || cfg.Wait < 0 || cfg.Workers < 0 || cfg.MaxBody < 0 {
		return nil, fmt.Errorf("serve: negative values in %+v", cfg)
	}
	if cfg.BatchSize == 0 {
		cfg.BatchSize = 32
	}
	if cfg.Queue == 0 {
		cfg.Queue = 1024
	}
	b := &Batcher{n: n, cfg: cfg, queue: make(chan request, cfg.Queue), done: make(chan struct{})}
	go b.run()
	return b, nil
}

// Predict returns the raw outputs for one sample, the same as
// nn.Network.Predict. Do not change x before it returns. If ctx ends, Predict
// returns its error at once.
func (b *Batcher) Predict(ctx context.Context, x *tensor.Tensor) ([]float32, error) {
	if x == nil || !slices.Equal(x.Shape(), b.n.Input()) {
		return nil, fmt.Errorf("%w: got %v, the network expects %v", nn.ErrShape, x, b.n.Input())
	}
	// The copy allows the caller to go on if ctx ends before the batch.
	r := request{ctx: ctx, x: slices.Clone(x.Data()), answer: make(chan answer, 1)}
	if err := b.enqueue(r); err != nil {
		return nil, err
	}
	select {
	case a := <-r.answer:
		return a.y, a.err
	case <-ctx.Done():
		return nil, ctx.Err()
	}
}

func (b *Batcher) enqueue(r request) error {
	b.mu.RLock()
	defer b.mu.RUnlock()
	if b.shut {
		return ErrClosed
	}
	select {
	case b.queue <- r:
		return nil
	default:
		return ErrBusy
	}
}

// Close answers the waiting requests and ends the goroutine. Later calls of
// Predict return ErrClosed.
func (b *Batcher) Close() {
	b.mu.Lock()
	if !b.shut {
		b.shut = true
		close(b.queue)
	}
	b.mu.Unlock()
	<-b.done
}

func (b *Batcher) run() {
	defer close(b.done)
	t := grad.NewTape(grad.NoGrad(), grad.Workers(cmp.Or(b.cfg.Workers, runtime.GOMAXPROCS(0))), grad.On(b.cfg.Device), grad.KeepParams())
	for first := range b.queue {
		b.compute(t, b.collect(first))
	}
}

// collect waits for further requests.
func (b *Batcher) collect(first request) []request {
	batch := []request{first}
	var late <-chan time.Time
	if b.cfg.Wait > 0 {
		timer := time.NewTimer(b.cfg.Wait)
		defer timer.Stop()
		late = timer.C
	}
	for len(batch) < b.cfg.BatchSize {
		if late == nil {
			select {
			case r, ok := <-b.queue:
				if !ok {
					return batch
				}
				batch = append(batch, r)
				continue
			default:
				return batch
			}
		}
		select {
		case r, ok := <-b.queue:
			if !ok {
				return batch
			}
			batch = append(batch, r)
		case <-late:
			return batch
		}
	}
	return batch
}

func (b *Batcher) compute(t *grad.Tape, batch []request) {
	batch = slices.DeleteFunc(batch, func(r request) bool { return r.ctx.Err() != nil }) // nobody waits
	if len(batch) == 0 {
		return
	}
	outputs, err := b.forward(t, batch)
	if err != nil && len(batch) > 1 {
		// One bad sample, such as a token that does not exist, must not spoil the
		// answers for the others.
		for _, r := range batch {
			b.compute(t, []request{r})
		}
		return
	}
	size := len(outputs) / len(batch)
	for i, r := range batch {
		if err != nil {
			r.answer <- answer{err: err}
			continue
		}
		r.answer <- answer{y: slices.Clone(outputs[i*size : (i+1)*size])}
	}
}

func (b *Batcher) forward(t *grad.Tape, batch []request) (y []float32, err error) {
	defer func() { // a layer of the user must not end the server
		if p := recover(); p != nil {
			err = fmt.Errorf("%w: %v", errPanic, p)
		}
	}()
	var all []float32
	for _, r := range batch {
		all = append(all, r.x...)
	}
	x, err := tensor.FromSlice(all, append([]int{len(batch)}, b.n.Input()...)...)
	if err != nil {
		return nil, err
	}
	t.Reset()
	out := b.n.Forward(t, t.Const(x))
	return out.Data(), t.Err()
}
