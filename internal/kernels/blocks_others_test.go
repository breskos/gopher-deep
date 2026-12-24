//go:build purego || !arm64

package kernels

import "testing"

func others(*testing.T, func(four func(y *float32, a *int8, f *float32, w *byte, blocks, planes int), one func(y *float32, a *int8, f *float32, w *byte, blocks, planes, apart int))) {
}
