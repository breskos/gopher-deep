package evaluation_test

import (
	"fmt"

	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/tensor"
)

// Four outputs of a network with two classes. One cat was taken for a dog.
func ExampleNewClassification() {
	out, _ := tensor.FromRows([][]float64{{2, 0}, {0, 1}, {0, 3}, {-1, 1}})
	e, err := evaluation.NewClassification([]string{"cat", "dog"}, out, []int{0, 0, 1, 1})
	if err != nil {
		panic(err)
	}
	fmt.Printf("accuracy %.2f, recall of cats %.2f\n", e.Accuracy(), e.Recall("cat"))
	fmt.Println(e.Confusion)
	// Output:
	// accuracy 0.75, recall of cats 0.50
	// [[1 1] [0 2]]
}
