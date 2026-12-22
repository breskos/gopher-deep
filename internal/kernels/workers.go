package kernels

import (
	"sync"
	"sync/atomic"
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
func (w Workers) Do(n, cost int, f func(lo, hi int)) {
	if w.Serial(n, cost) {
		if n > 0 {
			f(0, n)
		}
		return
	}
	goroutines := min(int(w), n, n*cost/minWork)
	step := (n + 4*goroutines - 1) / (4 * goroutines)
	step = (step + 3) / 4 * 4 // the matrix kernels work on four rows
	var next atomic.Int64
	work := func() {
		for {
			lo := int(next.Add(int64(step))) - step
			if lo >= n {
				return
			}
			f(lo, min(lo+step, n))
		}
	}
	var wg sync.WaitGroup
	for range goroutines - 1 {
		wg.Add(1)
		go func() { defer wg.Done(); work() }()
	}
	work()
	wg.Wait()
}

// Each calls f for every index from 0 to n-1 on several goroutines. worker
// numbers the goroutines, for example to give each its own memory.
func (w Workers) Each(n int, f func(worker, i int)) {
	goroutines := max(min(int(w), n), 1)
	var next atomic.Int64
	work := func(worker int) {
		for {
			i := int(next.Add(1)) - 1
			if i >= n {
				return
			}
			f(worker, i)
		}
	}
	var wg sync.WaitGroup
	for g := 1; g < goroutines; g++ {
		wg.Add(1)
		go func() { defer wg.Done(); work(g) }()
	}
	work(0)
	wg.Wait()
}
