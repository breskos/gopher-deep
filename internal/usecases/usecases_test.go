package usecases

import (
	"context"
	"errors"
	"os"
	"testing"
)

// TestUseCases trains every use case and demands its score. It needs a
// checkout of gopher-deep-data and takes about two minutes:
//
//	GOPHER_DEEP_DATA=../../../gopher-deep-data go test -v ./internal/usecases
func TestUseCases(t *testing.T) {
	root := os.Getenv("GOPHER_DEEP_DATA")
	if root == "" {
		t.Skip("set GOPHER_DEEP_DATA to a checkout of gopher-deep-data")
	}
	for _, c := range All() {
		t.Run(c.Name, func(t *testing.T) {
			if c.Slow && os.Getenv("GOPHER_DEEP_SLOW") == "" {
				t.Skip("trains for a long time, set GOPHER_DEEP_SLOW=1")
			}
			r, err := c.Run(context.Background(), root)
			if errors.Is(err, ErrNoData) {
				t.Skip(err)
			}
			if err != nil {
				t.Fatal(err)
			}
			t.Logf("%s: %.3f, %s: %.3f", c.Metric, r.Score, r.Simple, r.Baseline)
			if c.Lower && r.Score > c.Want || !c.Lower && r.Score < c.Want {
				t.Errorf("score %.3f, want %.3f", r.Score, c.Want)
			}
		})
	}
}
