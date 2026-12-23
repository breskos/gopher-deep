package data

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"fmt"
	"hash"
	"math"

	"github.com/breskos/gopher-deep/tensor"
)

// Fingerprint returns a short name for the content of a data set, the first 16
// hexadecimal digits of a SHA-256. Store it with a model to know later with which
// data it was trained. Any other value, target or order gives another
// fingerprint, so a set with random changes from Apply has none that lasts.
func Fingerprint(set Dataset) (string, error) {
	if set == nil {
		return "", fmt.Errorf("%w: no data set", ErrData)
	}
	h := sha256.New()
	number(h, uint64(set.Len()))
	for i := range set.Len() { // one by one, so that no batch size matters
		b, err := set.Batch([]int{i})
		if err != nil {
			return "", err
		}
		values(h, b.X)
		number(h, uint64(len(b.Classes)))
		for _, c := range b.Classes {
			number(h, uint64(c))
		}
		values(h, b.Y)
	}
	return hex.EncodeToString(h.Sum(nil))[:16], nil
}

func number(h hash.Hash, v uint64) { _, _ = h.Write(binary.LittleEndian.AppendUint64(nil, v)) }

func values(h hash.Hash, x *tensor.Tensor) {
	if x == nil {
		number(h, 0)
		return
	}
	number(h, uint64(x.Dims()))
	for _, d := range x.Shape() {
		number(h, uint64(d))
	}
	b := make([]byte, 0, 4*x.Len())
	for _, v := range x.Data() {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
	}
	_, _ = h.Write(b)
}
