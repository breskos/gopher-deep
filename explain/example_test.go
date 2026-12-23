package explain_test

import (
	"fmt"

	"github.com/breskos/gopher-deep/explain"
	"github.com/breskos/gopher-deep/tensor"
)

// Finds the rows that point in the same direction as a new one.
func ExampleIndex_Search() {
	rows, _ := tensor.FromRows([][]float64{{1, 0}, {0, 1}, {1, 1}})
	index, err := explain.NewIndex(rows)
	if err != nil {
		panic(err)
	}
	matches, err := index.Search([]float32{2, 0.1}, 2)
	if err != nil {
		panic(err)
	}
	for _, m := range matches {
		fmt.Printf("row %d, similarity %.2f\n", m.Row, m.Similarity)
	}
	// Output:
	// row 0, similarity 1.00
	// row 2, similarity 0.74
}
