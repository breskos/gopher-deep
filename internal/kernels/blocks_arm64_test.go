//go:build !purego

package kernels

import "testing"

// others calls f with the kernels for processors without SDOT.
func others(t *testing.T, f func(four func(y *float32, a *int8, f *float32, w *byte, blocks, planes int), one func(y *float32, a *int8, f *float32, w *byte, blocks, planes, apart int))) {
	t.Helper()
	f(wideBlock4x16, wideBlock1x16)
}
