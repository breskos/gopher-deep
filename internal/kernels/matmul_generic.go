//go:build !(goexperiment.simd && go1.27)

package kernels

// SIMD reports whether the vector kernels are part of this build.
const SIMD = false

func matMul32(_, _, _ []float32, _, _, _ int) {}

func matMulT32(_, _, _ []float32, _, _, _ int) bool { return false }
