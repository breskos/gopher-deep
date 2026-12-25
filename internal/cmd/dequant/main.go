// Command dequant writes the tensors of a GGUF file as float32, so that a reference
// implementation in another language can compute with exactly the weights that package
// language reads. Every tensor becomes NAME.f32, raw and little endian, in the order of its
// shape; index.json has the settings of the file and the shapes, and tokenizer.json the
// tokens and merges of its tokenizer.
//
//	go run ./internal/cmd/dequant model.gguf dir
//	go run ./internal/cmd/dequant -settings model.gguf dir   (index.json and tokenizer.json only)
//
// language/testdata/reference.py compares a model with the transformers package of Python.
// The files need four bytes for every weight: 12 GB for 3 billion.
package main

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"flag"
	"fmt"
	"math"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-deep/internal/gguf"
)

func main() {
	settings := flag.Bool("settings", false, "write only index.json and tokenizer.json")
	flag.Parse()
	if flag.NArg() != 2 {
		fmt.Fprintln(os.Stderr, "usage: dequant [-settings] model.gguf dir")
		os.Exit(2)
	}
	if err := run(flag.Arg(0), flag.Arg(1), *settings); err != nil {
		fmt.Fprintln(os.Stderr, "dequant:", err)
		os.Exit(1)
	}
}

func run(path, out string, settings bool) error {
	f, err := gguf.Open(path)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()
	if err := os.MkdirAll(out, 0o755); err != nil {
		return err
	}
	values := map[string]any{}
	for k, v := range f.Values {
		if long(v) {
			continue // the lists of the tokenizer go to tokenizer.json
		}
		values[k] = v
	}
	shapes := map[string][]int{}
	for _, name := range f.Names() {
		t, _ := f.Tensor(name)
		shapes[name] = t.Shape
		if !settings {
			if err := write(f, t, filepath.Join(out, name+".f32")); err != nil {
				return err
			}
		}
	}
	if err := save(filepath.Join(out, "index.json"), map[string]any{"values": values, "shapes": shapes}); err != nil {
		return err
	}
	return save(filepath.Join(out, "tokenizer.json"), map[string]any{
		"tokens": f.Texts("tokenizer.ggml.tokens"), "merges": f.Texts("tokenizer.ggml.merges"), "types": f.Ints("tokenizer.ggml.token_type")})
}

// long reports whether a setting is one of the long lists of a tokenizer.
func long(v any) bool {
	switch v := v.(type) {
	case []string:
		return len(v) > 1000
	case []int64:
		return len(v) > 1000
	case []float64:
		return len(v) > 1000
	}
	return false
}

// write decodes a tensor row by row.
func write(f *gguf.File, t gguf.Tensor, path string) error {
	file, err := os.Create(path)
	if err != nil {
		return err
	}
	w := bufio.NewWriterSize(file, 1<<20)
	rows, length := t.Rows()
	row, buf := make([]float32, length), make([]byte, 4*length)
	var raw []byte
	for r := range rows {
		if raw, err = f.Bytes(t, r, 1, raw); err != nil {
			_ = file.Close()
			return err
		}
		t.Type.Decode(row, raw)
		for i, v := range row {
			binary.LittleEndian.PutUint32(buf[4*i:], math.Float32bits(v))
		}
		if _, err := w.Write(buf); err != nil {
			_ = file.Close()
			return err
		}
	}
	if err := w.Flush(); err != nil {
		_ = file.Close()
		return err
	}
	return file.Close()
}

func save(path string, v any) error {
	b, err := json.Marshal(v)
	if err != nil {
		return err
	}
	return os.WriteFile(path, b, 0o644)
}
