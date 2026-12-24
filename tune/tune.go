// Package tune helps with experiments: it searches for good settings, measures
// with cross-validation, and keeps a log to compare the runs.
//
//	space := tune.Space{"rate": tune.Log(1e-4, 1e-1), "hidden": tune.Choice(16, 32, 64)}
//	result, err := tune.Search(ctx, space, func(ctx context.Context, t *tune.Trial) (float64, error) {
//		net, err := newNetwork(t.Int("hidden"), t.Rand)
//		...
//		h, err := nn.Fit(ctx, net, train, val, nn.FitConfig{LearningRate: t.Get("rate"), OnEpoch: t.OnEpoch})
//		return h.Epochs[h.BestEpoch].ValLoss, err
//	}, tune.Config{Trials: 30})
//	fmt.Println(result.Best().Settings)
package tune

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"slices"
	"strings"
	"sync"
	"time"

	"github.com/breskos/gopher-deep/nn"
)

// Values describes the possible values of a setting. Create it with Choice,
// Range or Log.
type Values struct {
	choices   []float64
	low, high float64
	log       bool
}

// Choice allows only the given values.
func Choice(v ...float64) Values { return Values{choices: slices.Clone(v)} }

// Range allows all values from low to high.
func Range(low, high float64) Values { return Values{low: low, high: high} }

// Log allows all values from low to high and tries small ones as often as large
// ones: as many between 0.001 and 0.01 as between 0.01 and 0.1. It suits learning
// rates and WeightDecay.
func Log(low, high float64) Values { return Values{low: low, high: high, log: true} }

func (v Values) check() error {
	if len(v.choices) > 0 {
		return nil
	}
	if !(v.low < v.high) || math.IsInf(v.high-v.low, 0) || v.log && !(v.low > 0) {
		return fmt.Errorf("invalid range from %v to %v", v.low, v.high)
	}
	return nil
}

func (v Values) draw(rng *rand.Rand) float64 {
	u := rng.Float64()
	switch {
	case len(v.choices) > 0:
		return v.choices[int(u*float64(len(v.choices)))]
	case v.log:
		return math.Exp(math.Log(v.low) + u*(math.Log(v.high)-math.Log(v.low)))
	}
	return v.low + u*(v.high-v.low)
}

// Space names the settings to search and their values.
type Space map[string]Values

func (s Space) names() []string {
	out := make([]string, 0, len(s))
	for n := range s {
		out = append(out, n)
	}
	slices.Sort(out)
	return out
}

// Config controls Search. The zero value of every field selects its default.
type Config struct {
	// Trials is the number of random combinations. Zero tries all combinations;
	// then every setting must be a Choice.
	Trials int
	// Higher tells that larger results are better. The default is that smaller
	// ones are, as for a loss.
	Higher bool
	// Parallel is the number of trials at the same time. Default 1, because a training
	// already uses all cores. The results do not depend on it, unless trials are stopped
	// early with Trial.OnEpoch.
	Parallel int
	// Rand chooses the combinations and the sources of the trials. The same seed repeats a
	// search. Nil uses a randomly seeded source.
	Rand *rand.Rand
	// Patience is the number of epochs before Trial.OnEpoch may stop a trial. Default 3.
	Patience int
	// OnTrial is called after every trial, for example to write it to a file with Append. It
	// is never called twice at the same time. Returning false starts no further trials;
	// those that run finish.
	OnTrial func(Trial) bool
}

// Trial is one combination of settings.
type Trial struct {
	// Number counts from 0.
	Number int `json:"number"`
	// Settings holds the values by name.
	Settings map[string]float64 `json:"settings"`
	// Value is the result.
	Value float64 `json:"value"`
	// Stopped tells that OnEpoch ended the training early.
	Stopped bool `json:"stopped,omitempty"`
	// Err is the error of the trial, or nil.
	Err error `json:"-"`
	// Duration is the time that the trial took.
	Duration time.Duration `json:"duration"`
	// Rand is a source for the start values and the training. It is different for
	// every trial and the same in every repetition of the search.
	Rand *rand.Rand `json:"-"`

	search *search
}

// Get returns a setting. It panics if the Space has none with this name, because
// this is a mistake in the program.
func (t *Trial) Get(name string) float64 {
	v, ok := t.Settings[name]
	if !ok {
		panic(fmt.Sprintf("tune: no setting %q", name))
	}
	return v
}

// Int returns a setting rounded to a whole number.
func (t *Trial) Int(name string) int { return int(math.Round(t.Get(name))) }

// OnEpoch is for nn.FitConfig.OnEpoch. It ends the training of a trial whose
// validation loss is worse than that of half of the other trials after the same
// epoch, which saves much of the time.
func (t *Trial) OnEpoch(e nn.EpochStats) bool {
	if t.search == nil || !e.HasVal {
		return true
	}
	t.Stopped = !t.search.report(e.Epoch, e.ValLoss)
	return !t.Stopped
}

// search is the common state of all trials.
type search struct {
	mu      sync.Mutex
	losses  [][]float64 // per epoch
	patient int
}

// report stores the loss of a trial and tells whether it may go on.
func (s *search) report(epoch int, loss float64) bool {
	s.mu.Lock()
	defer s.mu.Unlock()
	for len(s.losses) <= epoch {
		s.losses = append(s.losses, nil)
	}
	others := s.losses[epoch]
	s.losses[epoch] = append(others, loss)
	if epoch+1 < s.patient || len(others) < 4 {
		return true
	}
	sorted := slices.Clone(others)
	slices.Sort(sorted)
	return loss <= sorted[len(sorted)/2]
}

// Result holds all trials, the best first. Trials with an error are at the end.
type Result struct {
	Trials []Trial
}

// Best returns the best trial.
func (r *Result) Best() Trial { return r.Trials[0] }

// Search tries combinations of settings and compares the results of run. Random
// combinations find good settings faster than a grid if only some of the
// settings matter, which is common.
//
// A trial that fails does not end the search; Search returns an error if all
// fail. If ctx ends, it returns the finished trials together with the error of
// ctx. Judge the final network on test data that the search
// has not seen: the best of many results is always a little lucky.
func Search(ctx context.Context, space Space, run func(ctx context.Context, t *Trial) (float64, error), cfg Config) (*Result, error) {
	if len(space) == 0 || run == nil || cfg.Trials < 0 {
		return nil, errors.New("tune: Search needs settings, a function and no negative number of trials")
	}
	for name, v := range space {
		if err := v.check(); err != nil {
			return nil, fmt.Errorf("tune: %s: %w", name, err)
		}
	}
	seed := rand.Uint64()
	if cfg.Rand != nil {
		seed = cfg.Rand.Uint64()
	}
	combinations, err := space.combinations(cfg, seed)
	if err != nil {
		return nil, err
	}
	if cfg.Patience <= 0 {
		cfg.Patience = 3
	}
	s := &search{patient: cfg.Patience}
	trials := make([]Trial, len(combinations))
	var next int
	stop := false     // by OnTrial
	var mu sync.Mutex // for next and OnTrial
	var wg sync.WaitGroup
	for range min(max(cfg.Parallel, 1), len(trials)) {
		wg.Add(1)
		go func() {
			defer wg.Done()
			for {
				mu.Lock()
				i := next
				next++
				if stop {
					i = len(trials)
				}
				mu.Unlock()
				if i >= len(trials) || ctx.Err() != nil {
					return
				}
				t := &trials[i]
				*t = Trial{Number: i, Settings: combinations[i], Rand: rand.New(rand.NewPCG(seed, uint64(i)+1)), search: s}
				start := time.Now()
				t.Value, t.Err = run(ctx, t)
				if t.Err == nil && math.IsNaN(t.Value) {
					t.Err = errors.New("tune: the result is NaN")
				}
				t.Duration = time.Since(start)
				if cfg.OnTrial != nil {
					mu.Lock()
					if !cfg.OnTrial(*t) {
						stop = true
					}
					mu.Unlock()
				}
			}
		}()
	}
	wg.Wait()
	trials = slices.DeleteFunc(trials, func(t Trial) bool { return t.Settings == nil || ctx.Err() != nil && errors.Is(t.Err, ctx.Err()) })
	if len(trials) == 0 {
		return nil, ctx.Err()
	}
	slices.SortStableFunc(trials, func(a, b Trial) int {
		switch {
		case (a.Err != nil) != (b.Err != nil):
			if a.Err != nil {
				return 1
			}
			return -1
		case a.Err != nil || a.Value == b.Value:
			return 0
		case (a.Value > b.Value) == cfg.Higher:
			return -1
		}
		return 1
	})
	if err := trials[0].Err; err != nil {
		return nil, fmt.Errorf("tune: all trials failed: %w", err)
	}
	return &Result{Trials: trials}, ctx.Err()
}

// maxCombinations limits a complete search.
const maxCombinations = 100000

func (s Space) combinations(cfg Config, seed uint64) ([]map[string]float64, error) {
	names := s.names()
	if cfg.Trials > 0 {
		rng := rand.New(rand.NewPCG(seed, 0))
		out := make([]map[string]float64, cfg.Trials)
		for i := range out {
			out[i] = map[string]float64{}
			for _, n := range names {
				out[i][n] = s[n].draw(rng)
			}
		}
		return out, nil
	}
	total := 1
	for _, n := range names {
		if len(s[n].choices) == 0 {
			return nil, fmt.Errorf("tune: %s has no Choice, so set Config.Trials", n)
		}
		if total *= len(s[n].choices); total > maxCombinations {
			return nil, fmt.Errorf("tune: more than %d combinations", maxCombinations)
		}
	}
	out := make([]map[string]float64, total)
	for i := range out {
		out[i] = map[string]float64{}
		k := i
		for _, n := range names {
			c := s[n].choices
			out[i][n] = c[k%len(c)]
			k /= len(c)
		}
	}
	return out, nil
}

// settings formats settings in alphabetical order.
func settings(m map[string]float64) string {
	parts := make([]string, 0, len(m))
	for k, v := range m {
		parts = append(parts, fmt.Sprintf("%s=%.4g", k, v))
	}
	slices.Sort(parts)
	return strings.Join(parts, " ")
}
