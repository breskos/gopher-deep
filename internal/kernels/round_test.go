//go:build !(goexperiment.simd && go1.27 && (purego || !(arm64 || amd64)))

package kernels

// roundsLikeAxpy is true: the matrix kernels of this build round as Axpy does.
const roundsLikeAxpy = true
