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

func ExampleTape_Einsum() {
	a, _ := tensor.FromSlice([]float32{1, 2, 3, 4}, 2, 2)
	b, _ := tensor.FromSlice([]float32{10, 1}, 2)
	t := grad.NewTape()
	y := t.Einsum("ij,j->i", t.Const(a), t.Const(b))
	fmt.Println(y.Data(), t.Err())
	// Output: [12 34] <nil>
}

func ExampleTape_TopK() {
	x, _ := tensor.FromSlice([]float32{0.1, 0.7, 0.2}, 3)
	t := grad.NewTape()
	values, positions := t.TopK(t.Const(x), 2)
	fmt.Println(values.Data(), positions)
	// Output: [0.7 0.2] [1 2]
}

func ExampleTape_Quantize() {
	x, _ := tensor.FromSlice([]float32{0.12, -0.3, 2}, 3)
	tp := grad.NewTape(grad.NoGrad())
	// As uint8 with a scale of 0.1 and the zero at 10: from -1 to 24.5.
	y := tp.Quantize(tp.Const(x), 0.1, 10, 0, 255)
	fmt.Println(y.Data(), tp.Err())
	// Output: [0.1 -0.3 2] <nil>
}

func ExampleTape_Grad() {
	x, _ := tensor.FromSlice([]float32{2}, 1)
	tp := grad.NewTape()
	v := tp.Const(x)
	tp.Track(v)
	y := tp.Sum(tp.Pow(v, 3))        // x³
	dy := tp.Grad(y, v)[0]           // 3x²
	ddy := tp.Grad(tp.Sum(dy), v)[0] // 6x
	fmt.Println(dy.Data(), ddy.Data(), tp.Err())
	// Output: [12] [12] <nil>
}
