package language

import (
	"context"
	"errors"
	"fmt"
	"math"

	"github.com/breskos/gopher-deep/tensor"
)

// Embed returns a vector that describes the meaning of a text: Info().Width values with
// length 1, so that the dot product of two vectors is their cosine similarity. It joins the
// last hidden values of the tokens as Info().Pooling says. Models made for this, such as
// Qwen3-Embedding, give the best vectors; for most of them, a question to search with needs
// the instruction that their card describes before it, the texts to be found do not.
func (m *Model) Embed(ctx context.Context, text string) ([]float32, error) {
	tokens := m.words.Encode(text)
	if len(tokens) == 0 {
		return nil, errors.New("language: Embed needs a text")
	}
	if len(tokens) > m.info.Context {
		return nil, fmt.Errorf("%w: %d tokens do not fit in %d", ErrTooLong, len(tokens), m.info.Context)
	}
	s := m.borrow()
	defer m.giveBack(s)
	out := make([]float64, m.info.Width)
	for from := 0; from < len(tokens); from += portion {
		if err := ctx.Err(); err != nil {
			return nil, err
		}
		part := tokens[from:min(from+portion, len(tokens))]
		x, _ := tensor.New(1, len(part)) // part is not empty
		for i, token := range part {
			x.Data()[i] = float32(token)
		}
		t := s.tape
		t.Reset()
		s.turns.move(from, len(part))
		h := m.forward(t, t.Const(x), []row{{s.turns, s.caches}}, nil)
		if err := t.Err(); err != nil {
			return nil, fmt.Errorf("language: %w", err)
		}
		rows := h.Data()
		for i := range part {
			at := from + i
			if m.info.Pooling == "first" && at != 0 || m.info.Pooling == "last" && at != len(tokens)-1 {
				continue
			}
			for j, v := range rows[i*m.info.Width : (i+1)*m.info.Width] {
				out[j] += float64(v)
			}
		}
	}
	norm := 0.0
	for _, v := range out {
		norm += v * v
	}
	norm = math.Sqrt(norm)
	if norm == 0 {
		norm = 1
	}
	vector := make([]float32, len(out))
	for i, v := range out {
		vector[i] = float32(v / norm)
	}
	return vector, nil
}
