package grad_test

import (
	"fmt"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// The gradient of w² + 3w at w = 2 is 2w + 3 = 7.
func ExampleTape() {
	value, _ := tensor.FromSlice([]float32{2}, 1)
	w := grad.NewParam("w", value)

	t := grad.NewTape()
	x := t.Param(w)
	loss := t.Sum(t.Add(t.Mul(x, x), t.Scale(x, 3)))
	if err := t.Backward(loss); err != nil {
		panic(err)
	}
	fmt.Println(loss.Item(), w.Grad.Data())
	// Output: 10 [7]
}

// The first mistake is reported with the operation and the shapes.
func ExampleTape_Err() {
	a, _ := tensor.New(4, 3)
	b, _ := tensor.New(5, 2)

	t := grad.NewTape()
	t.Tanh(t.MatMul(t.Const(a), t.Const(b)))
	fmt.Println(t.Err())
	// Output: grad: MatMul: shape mismatch: [4 3] and [5 2]
}
