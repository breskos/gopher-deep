package evaluation

import (
	"fmt"
	"strings"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// Edits returns the smallest number of elements that must be replaced, added or
// removed to turn got into want.
func Edits[E comparable](got, want []E) int {
	row := make([]int, len(want)+1)
	for j := range row {
		row[j] = j
	}
	for i, g := range got {
		corner := row[0]
		row[0] = i + 1
		for j, w := range want {
			change := corner
			if g != w {
				change++
			}
			corner = row[j+1]
			row[j+1] = min(change, row[j]+1, corner+1)
		}
	}
	return row[len(want)]
}

// WordErrors returns the word error rate: the number of wrong, missing and
// superfluous words, divided by the number of words that are right. It can be more
// than 1.
func WordErrors(got, want []string) (float64, error) { return errorRate(got, want, strings.Fields) }

// CharacterErrors is WordErrors for characters.
func CharacterErrors(got, want []string) (float64, error) {
	return errorRate(got, want, func(s string) []string { return strings.Split(s, "") })
}

func errorRate(got, want []string, split func(string) []string) (float64, error) {
	if len(got) != len(want) {
		return 0, fmt.Errorf("%w: %d texts for %d", ErrTargets, len(got), len(want))
	}
	edits, all := 0, 0
	for i, w := range want {
		parts := split(w)
		edits += Edits(split(got[i]), parts)
		all += len(parts)
	}
	if all == 0 {
		return 0, fmt.Errorf("%w: the texts are empty", ErrTargets)
	}
	return float64(edits) / float64(all), nil
}

// TokenErrors is the share of wrong tokens in the texts of a network trained with
// nn.CTC, as a metric for nn.FitConfig. The accuracy that Fit reports has no
// meaning there.
var TokenErrors = nn.Metric{Name: "token errors", Value: func(out *tensor.Tensor, want data.Batch) (float64, error) {
	if out == nil || out.Dims() != 3 || len(want.Classes) == 0 || len(want.Classes)%out.Dim(0) != 0 {
		return 0, fmt.Errorf("%w: need outputs [samples, steps, tokens] and texts, got %v and %d tokens", ErrTargets, out, len(want.Classes))
	}
	samples, n := out.Dim(0), out.Dim(2)
	size, per := out.Len()/samples, len(want.Classes)/samples
	edits, all := 0, 0
	for i := range samples {
		var got, text []int
		last := 0
		for o := i * size; o < (i+1)*size; o += n {
			token := nn.ArgMax(out.Data()[o : o+n])
			if token != 0 && token != last {
				got = append(got, token)
			}
			last = token
		}
		for _, c := range want.Classes[i*per : (i+1)*per] {
			if c >= 0 {
				text = append(text, c)
			}
		}
		edits += Edits(got, text)
		all += len(text)
	}
	return float64(edits) / float64(max(all, 1)), nil
}}
