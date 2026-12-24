//go:build !(goexperiment.simd && go1.27) && (purego || !(arm64 || amd64))

package kernels

// vector reports whether the kernels with vector instructions can be used.
const vector = false

func matMul32(_, _, _ []float32, _, _, _ int) bool { return false }

func matMulT32(_, _, _ []float32, _, _, _ int) bool { return false }

func vectorMatMulT32(_, _, _ []float32, _, _, _ int) bool { return false }

func axpy32(_ float32, _, _ []float32) bool { return false }

func fewRowsT32(_, _, _ []float32, _, _, _ int) bool { return false }

// windows is only faster in assembly.
func windows[T Float](Conv, []T, []T, []T, []T) bool { return false }
