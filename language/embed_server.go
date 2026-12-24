package language

import (
	"encoding/base64"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"math"
	"net/http"
	"strings"
)

// embeddings answers POST /v1/embeddings.
func (h *Handler) embeddings(w http.ResponseWriter, r *http.Request) {
	if h.draining.Load() {
		refuse(w, http.StatusServiceUnavailable, errors.New("the server stops"))
		return
	}
	var q struct {
		Model      string `json:"model"`
		Input      texts  `json:"input"`
		Format     string `json:"encoding_format"`
		Dimensions int    `json:"dimensions"`
	}
	if err := json.NewDecoder(http.MaxBytesReader(w, r.Body, h.cfg.MaxBody)).Decode(&q); err != nil {
		refuse(w, http.StatusBadRequest, fmt.Errorf("the request is not possible; input must be a text or a list of texts: %v", err))
		return
	}
	e, name := h.embedder(q.Model)
	if e == nil {
		refuse(w, http.StatusNotFound, fmt.Errorf("there is no model %q; known are %s", q.Model, strings.Join(h.names, ", ")))
		return
	}
	if len(q.Input) == 0 || q.Dimensions < 0 || q.Format != "" && q.Format != "float" && q.Format != "base64" {
		refuse(w, http.StatusBadRequest, errors.New("input must not be empty, dimensions not negative, encoding_format float or base64"))
		return
	}
	leave, ok := h.enter(w, r)
	if !ok {
		return
	}
	defer leave()
	data := make([]any, len(q.Input))
	read := 0
	for i, text := range q.Input {
		v, err := e.Embed(r.Context(), text)
		if err != nil {
			if r.Context().Err() == nil {
				refuse(w, http.StatusBadRequest, err)
			}
			return
		}
		if m, ok := e.(*Model); ok {
			read += len(m.words.Encode(text))
		}
		if q.Dimensions > 0 && q.Dimensions < len(v) {
			v = shorten(v, q.Dimensions)
		}
		var out any = v
		if q.Format == "base64" {
			b := make([]byte, 4*len(v))
			for j, x := range v {
				binary.LittleEndian.PutUint32(b[4*j:], math.Float32bits(x))
			}
			out = base64.StdEncoding.EncodeToString(b)
		}
		data[i] = map[string]any{"object": "embedding", "index": i, "embedding": out}
	}
	answer(w, http.StatusOK, map[string]any{
		"object": "list", "data": data, "model": name,
		"usage": map[string]int{"prompt_tokens": read, "total_tokens": read},
	})
}

// embedder returns the embedder of a name: those of ServerConfig.Embedders first, then the
// language models. Without a name, it is the only embedder if there is one.
func (h *Handler) embedder(name string) (Embedder, string) {
	if e, ok := h.cfg.Embedders[name]; ok {
		return e, name
	}
	if name == "" && len(h.cfg.Embedders) == 1 {
		for n, e := range h.cfg.Embedders {
			return e, n
		}
	}
	if m, ok := h.models[name]; ok {
		return m, m.info.Name
	}
	return nil, ""
}

// shorten keeps the first n values and gives them length 1 again, as models such as
// Qwen3-Embedding have learned.
func shorten(v []float32, n int) []float32 {
	out := v[:n:n]
	sum := 0.0
	for _, x := range out {
		sum += float64(x) * float64(x)
	}
	if sum > 0 {
		inv := float32(1 / math.Sqrt(sum))
		for i := range out {
			out[i] *= inv
		}
	}
	return out
}
