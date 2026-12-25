package tune

import (
	"math/rand/v2"
	"os"
	"path/filepath"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
)

// fickle has three samples until it is read, then two.
type fickle struct{ read bool }

func (f *fickle) Len() int {
	if f.read {
		return 2
	}
	return 3
}

func (f *fickle) Batch([]int) (data.Batch, error) {
	f.read = true
	return data.Batch{}, nil
}

// A data set that shrinks fails in the training or the test part of a fold,
// depending on where its last sample lands.
func TestFoldsOfAShrinkingSet(t *testing.T) {
	for seed := range uint64(10) {
		if folds, err := Folds(&fickle{}, 3, rand.New(rand.NewPCG(seed, seed))); err == nil {
			t.Errorf("seed %d: %v", seed, folds)
		}
	}
}

func TestTensorBoardWithoutRights(t *testing.T) {
	if os.Getuid() == 0 {
		t.Skip("root writes everywhere")
	}
	dir := filepath.Join(t.TempDir(), "locked")
	if err := os.Mkdir(dir, 0o500); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o750) })
	if err := WriteTensorBoard(dir, &nn.History{}); err == nil {
		t.Error("no error")
	}
}
