//go:build goexperiment.simd && go1.27 && (purego || !(arm64 || amd64))

package kernels

// roundsLikeAxpy is false where the vector kernels of package simd round sums of
// products once and Axpy rounds twice, as on amd64.
const roundsLikeAxpy = sameRounding
