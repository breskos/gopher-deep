package tune_test

import (
	"context"
	"fmt"

	"github.com/breskos/gopher-deep/tune"
)

// Tries all combinations. Usually, the function trains a network.
func ExampleSearch() {
	space := tune.Space{"hidden": tune.Choice(16, 32, 64), "layers": tune.Choice(1, 2)}
	result, err := tune.Search(context.Background(), space, func(_ context.Context, t *tune.Trial) (float64, error) {
		loss := 32/t.Get("hidden") + t.Get("hidden")/32 + t.Get("layers")
		return loss, nil
	}, tune.Config{})
	if err != nil {
		panic(err)
	}
	fmt.Println(len(result.Trials), "trials, best:", result.Best().Settings)
	// Output: 6 trials, best: map[hidden:32 layers:1]
}
