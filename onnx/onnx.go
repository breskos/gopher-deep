// Package onnx reads and writes networks in the ONNX format, which most programs
// for deep learning know.
//
// Load turns a file into an ordinary network that can predict, learn, be saved
// and be served. Operators that it does not know are an error.
//
//	net, err := onnx.Load("model.onnx", onnx.Config{})
//
// Save lets other programs run a network: ONNX Runtime on servers, phones and in
// browsers, or tools for special hardware.
//
//	err := onnx.Save("model.onnx", net)
//
// A written model has the input "input" with a free batch size as first dimension, and
// the output "output" with the same values as nn.Network.PredictBatch. The input
// contains whole numbers of type int64 if the network starts with an Embedding,
// float32 values otherwise. Labels and temperature are in the metadata.
package onnx

import (
	"bufio"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"os"
	"path/filepath"
	"strconv"

	"github.com/breskos/gopher-deep/nn"
)

// maxSize is the largest message of protobuf, the format that ONNX is based on.
const maxSize = 1<<31 - 1

// Save writes a network to a file. The file is replaced only after the new one
// is complete.
func Save(path string, n *nn.Network) (err error) {
	f, err := os.CreateTemp(filepath.Dir(path), ".onnx-*")
	if err != nil {
		return err
	}
	defer func() {
		if err != nil {
			_ = f.Close()
			_ = os.Remove(f.Name())
		}
	}()
	w := bufio.NewWriter(f)
	if err := Write(w, n); err != nil {
		return err
	}
	if err := errors.Join(w.Flush(), f.Sync(), f.Chmod(0o644), f.Close()); err != nil {
		return err
	}
	return os.Rename(f.Name(), path)
}

// Write writes a network in the ONNX format. All layers of package nn are
// supported; layers of your own are an error, and LoRA must be merged before.
func Write(w io.Writer, n *nn.Network) error {
	if n == nil {
		return errors.New("onnx: no network")
	}
	js, err := n.Architecture()
	if err != nil {
		return fmt.Errorf("onnx: %w", err)
	}
	var a struct {
		Layers []layer `json:"layers"`
	}
	if err := json.Unmarshal(js, &a); err != nil {
		return fmt.Errorf("onnx: %w", err)
	}
	g := &graph{params: map[string]values{}}
	size := 0
	for _, p := range n.Params() {
		g.params[p.Name] = values{p.Value.Shape(), p.Value.Data()}
		size += 4 * p.Value.Len()
	}
	if size > maxSize-1<<24 {
		return errors.New("onnx: networks of more than 2 GB cannot be stored in one file")
	}
	in := result{name: "input", shape: n.Input()}
	kind := typeFloat
	if len(a.Layers) > 0 && a.Layers[0].Type == "embedding" {
		in.tokens, kind = true, typeInt
	}
	out, err := g.sequential(a.Layers, "", in)
	if err != nil {
		return fmt.Errorf("onnx: %w", err)
	}
	g.node("Identity", []string{out.name}, "output")

	var m message
	m.int(1, 8) // version of the format
	m.string(2, "gopher-deep")
	m.bytes(7, g.encode(in, kind, n.Output()))
	var set message
	set.string(1, "") // the standard operators
	set.int(2, 13)
	m.bytes(8, set)
	meta := func(key, text string) {
		var e message
		e.string(1, key)
		e.string(2, text)
		m.bytes(14, e)
	}
	if labels := n.Labels(); len(labels) > 0 {
		text, err := json.Marshal(labels)
		if err != nil {
			return fmt.Errorf("onnx: %w", err)
		}
		meta("labels", string(text))
		meta("temperature", strconv.FormatFloat(n.Temperature(), 'g', -1, 64))
	}
	_, err = w.Write(m)
	return err
}
