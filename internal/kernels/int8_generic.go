//go:build purego || !(arm64 || amd64)

package kernels

// int8Vector reports whether there are kernels for integers.
const int8Vector = false

func int8Tile(*int32, *uint8, int, *int8, int, int) bool { return false }

// int8Vector is false and these are never called.
func measure16(*float32, int) (low, high float32, odd uint32)               { return 0, 0, 1 }
func round16(*uint8, *float32, int, float32, float32)                       {}
func finish16(*float32, *int32, *int32, *float32, *float32, int32, float32) {}
