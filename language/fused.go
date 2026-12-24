package language

import (
	"fmt"
	"regexp"

	"github.com/breskos/gopher-deep/internal/gguf"
)

// fused lets Phi 3 look like Llama: its files keep the queries, keys and values of a block in
// one tensor attn_qkv, and the gate with the up layer in ffn_up. fused shows their rows as
// tensors of their own.
type fused struct {
	source
}

var fusedName = regexp.MustCompile(`^blk\.(\d+)\.(attn_q|attn_k|attn_v|ffn_gate|ffn_up)\.weight$`)

// piece returns the tensor and the rows that a name stands for.
func (f fused) piece(name string) (real string, first, rows int, ok bool) {
	m := fusedName.FindStringSubmatch(name)
	if m == nil {
		return name, 0, 0, false
	}
	set := f.describe()
	switch block := "blk." + m[1] + "."; m[2] {
	case "ffn_gate", "ffn_up":
		shape, _, ok := f.source.shape(block + "ffn_up.weight")
		if !ok || len(shape) != 2 || shape[0]%2 != 0 {
			return name, 0, 0, false
		}
		if m[2] == "ffn_gate" { // the first half
			return block + "ffn_up.weight", 0, shape[0] / 2, true
		}
		return block + "ffn_up.weight", shape[0] / 2, shape[0] / 2, true
	default:
		queries, keys := set.heads*set.size, set.keyHeads*set.size
		first := map[string]int{"attn_q": 0, "attn_k": queries, "attn_v": queries + keys}[m[2]]
		rows := map[string]int{"attn_q": queries, "attn_k": keys, "attn_v": keys}[m[2]]
		return block + "attn_qkv.weight", first, rows, true
	}
}

func (f fused) shape(name string) ([]int, int, bool) {
	real, _, rows, ok := f.piece(name)
	shape, bits, found := f.source.shape(real)
	if !ok || !found {
		return shape, bits, found
	}
	if len(shape) != 2 {
		return nil, 0, false
	}
	return []int{rows, shape[1]}, bits, true
}

func (f fused) suggest(name string) int {
	real, _, _, _ := f.piece(name)
	return f.source.suggest(real)
}

func (f fused) rows(name string, first, n int, buffer []byte) ([]byte, error) {
	real, start, rows, ok := f.piece(name)
	if ok && first+n > rows {
		return nil, fmt.Errorf("%w: %s has no rows %d to %d", ErrModel, name, first, first+n)
	}
	return f.source.rows(real, start+first, n, buffer)
}

func (f fused) decode(name string, b []byte, x []float32) error {
	real, _, _, _ := f.piece(name)
	return f.source.decode(real, b, x)
}

func (f fused) groups(name string, b []byte, g func(int, *gguf.Group)) {
	real, _, _, _ := f.piece(name)
	f.source.groups(real, b, g)
}
