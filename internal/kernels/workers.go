package kernels

import (
	"runtime"
	"sync"
	"sync/atomic"
	"time"
)

// Workers is the number of goroutines a kernel may use. The results never
// depend on it.
type Workers int

// minWork is the number of multiply-adds that is worth a goroutine. Starting
// one takes about a microsecond.
const minWork = 50_000

// Serial reports whether n items with the given cost in multiply-adds should
// run on the calling goroutine.
func (w Workers) Serial(n, cost int) bool { return w <= 1 || n <= 1 || n*cost < 2*minWork }

// Do calls f for ranges that together cover 0 to n and waits for all calls.
// cost is the work per item in multiply-adds. The ranges are small and handed
// out one by one, because the cores of many processors differ in speed. f must
// give the same result for every division into ranges.
func (w Workers) Do(n, cost int, f func(lo, hi int)) { w.divide(n, cost, 4, f, start) }

// DoSoon is Do for kernels that follow each other quickly. Its goroutines stay awake for a
// moment to help with the next one, which pays off only if hardly anything else happens
// between them. The items are large, so ranges can have any size.
func (w Workers) DoSoon(n, cost int, f func(lo, hi int)) { w.divide(n, cost, 1, f, together) }

// divide makes ranges with a multiple of rows items.
func (w Workers) divide(n, cost, rows int, f func(lo, hi int), run func(goroutines int, work func())) {
	if w.Serial(n, cost) {
		if n > 0 {
			f(0, n)
		}
		return
	}
	goroutines := min(int(w), n, n*cost/minWork)
	step := (n + 4*goroutines - 1) / (4 * goroutines)
	step = (step + rows - 1) / rows * rows // the matrix kernels work on four rows
	var next atomic.Int64
	run(goroutines, func() {
		for {
			lo := int(next.Add(int64(step))) - step
			if lo >= n {
				return
			}
			f(lo, min(lo+step, n))
		}
	})
}

// Each calls f for every index from 0 to n-1 on several goroutines. worker
// numbers the goroutines, for example to give each its own memory.
func (w Workers) Each(n int, f func(worker, i int)) {
	var next, workers atomic.Int64
	start(max(min(int(w), n), 1), func() {
		worker := int(workers.Add(1)) - 1
		for {
			i := int(next.Add(1)) - 1
			if i >= n {
				return
			}
			f(worker, i)
		}
	})
}

// start calls work on n goroutines, one of which is that of the caller, and waits for all.
func start(n int, work func()) {
	var wg sync.WaitGroup
	for range n - 1 {
		wg.Add(1)
		go func() { defer wg.Done(); work() }()
	}
	work()
	wg.Wait()
}

// Waking up a sleeping thread takes longer than some kernels. So a goroutine that has helped
// with together stays awake for a moment and waits for more work. Each has a seat where the
// next caller finds it.

// awake is the time for which a helper waits. It is longer than what usually lies between two
// kernels.
const awake = 50 * time.Microsecond

type job struct {
	work    func()
	pending atomic.Int32 // helpers that have not finished
	done    sync.WaitGroup
}

func (j *job) run() {
	j.work()
	j.pending.Add(-1)
	j.done.Done()
}

// seat holds nil if nobody sits there, waiting, or a job for the helper.
type seat struct {
	job atomic.Pointer[job]
	_   [56]byte // every seat has its own cache line
}

var (
	seats   [32]seat
	waiting = new(job)
)

// together is start with helpers that stay awake.
func together(n int, work func()) {
	j := &job{work: work}
	j.pending.Store(int32(n - 1))
	j.done.Add(n - 1)
	needed := n - 1
	for i := 0; i < len(seats) && needed > 0; i++ {
		if s := &seats[i].job; s.Load() == waiting && s.CompareAndSwap(waiting, j) {
			needed--
		}
	}
	for range needed {
		go help(j)
	}
	work()
	// All the work is handed out. Helpers that have not noticed their job are not needed.
	if j.pending.Load() > 0 {
		for i := range seats {
			if s := &seats[i].job; s.Load() == j && s.CompareAndSwap(j, waiting) {
				j.pending.Add(-1)
				j.done.Done()
			}
		}
	}
	for begin := time.Now(); j.pending.Load() > 0 && time.Since(begin) < awake; {
		pause()
	}
	j.done.Wait()
}

// help works on a job and then waits for others.
func help(j *job) {
	for j != nil {
		j.run()
		j = next()
	}
}

// next waits for a job and returns nil if none comes.
func next() *job {
	// Only as many helpers may wait as there are processors besides the caller's.
	for i := range min(len(seats), runtime.GOMAXPROCS(0)-1) {
		s := &seats[i].job
		if s.Load() != nil || !s.CompareAndSwap(nil, waiting) {
			continue
		}
		for begin := time.Now(); time.Since(begin) < awake; pause() {
			if s.Load() != waiting {
				break
			}
		}
		if j := s.Swap(nil); j != waiting {
			return j
		}
		return nil
	}
	return nil
}

// pause passes some nanoseconds without disturbing other processors.
func pause() {
	for range 20 {
		idle()
	}
}

//go:noinline
func idle() {}
