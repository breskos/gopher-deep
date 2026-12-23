package persist

import (
	"crypto/sha256"
	"encoding/binary"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"maps"
	"math"
	"slices"
	"time"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrSelfTest is returned if a model computes other values than on the computer
// on which it was saved.
var ErrSelfTest = errors.New("persist: the model does not compute what it should")

// maxSamples limits the values in all samples of a model file.
const maxSamples = 4 << 20

// Model is a network with its origin and a test of itself.
type Model struct {
	Network *nn.Network
	// Version names the model, for example "2026-12-23" or "v7".
	Version string
	// Created is the time of the training. SaveModel uses the current time if it
	// is zero.
	Created time.Time
	// Data identifies the training data, for example with data.Fingerprint.
	Data string
	// Metrics are the measured qualities, for example {"accuracy": 0.97}.
	Metrics map[string]float64
	// Notes are free text.
	Notes string
	// Samples are a few typical inputs. The file stores them with the outputs of
	// the network, and LoadModel compares. Do not use private data: everyone who
	// has the file can read them.
	Samples []*tensor.Tensor
}

// modelInfo is the JSON in the metadata of a file.
type modelInfo struct {
	Version string             `json:"version,omitempty"`
	Created time.Time          `json:"created"`
	Data    string             `json:"data,omitempty"`
	Metrics map[string]float64 `json:"metrics,omitempty"`
	Notes   string             `json:"notes,omitempty"`
	Tests   []modelTest        `json:"tests,omitempty"`
}

// modelTest holds float32 values in little-endian order.
type modelTest struct {
	Input  []byte `json:"input"`
	Output []byte `json:"output"`
}

// SaveModel writes a model to a file. LoadNetwork reads the file too, but
// without the checks of LoadModel.
func SaveModel(path string, m *Model) error {
	return save(path, func(w io.Writer) error { return WriteModel(w, m) })
}

// WriteModel writes the content of SaveModel to w.
func WriteModel(w io.Writer, m *Model) error {
	if m == nil || m.Network == nil {
		return errors.New("persist: no network")
	}
	arch, err := m.Network.Architecture()
	if err != nil {
		return fmt.Errorf("persist: %w", err)
	}
	for _, p := range m.Network.Params() {
		if !finite(p.Value.Data()) {
			return fmt.Errorf("persist: %s contains NaN or infinite values", p.Name)
		}
	}
	info := modelInfo{Version: m.Version, Created: m.Created, Data: m.Data, Metrics: m.Metrics, Notes: m.Notes}
	if info.Created.IsZero() {
		info.Created = time.Now().UTC().Truncate(time.Second)
	}
	size := 0
	for i, x := range m.Samples {
		y, err := m.Network.Predict(x)
		if err != nil {
			return fmt.Errorf("persist: sample %d: %w", i, err)
		}
		if !finite(x.Data()) || !finite(y) {
			return fmt.Errorf("persist: sample %d or its output contains NaN or infinite values", i)
		}
		if size += x.Len() + len(y); size > maxSamples {
			return fmt.Errorf("persist: the samples have more than %d values; a few samples are enough", maxSamples)
		}
		info.Tests = append(info.Tests, modelTest{toBytes(x.Data()), toBytes(y)})
	}
	about, err := json.Marshal(info)
	if err != nil {
		return fmt.Errorf("persist: %w", err)
	}
	return write(w, m.Network, map[string]string{
		"architecture": string(arch), "model": string(about), "sha256": checksum(string(arch), string(about), m.Network),
	})
}

// LoadModel reads a file written by SaveModel. It returns ErrFormat if anything
// in the file has changed, and ErrSelfTest if the network computes other outputs
// for the samples than when it was saved. Differences in the last digits, as
// between types of processors, are fine.
//
// A file written by SaveNetwork gives a model with nothing but the network.
//
// The checksum finds damaged files. It does not protect from someone who
// changes a file on purpose, because they can change the checksum too.
func LoadModel(path string) (*Model, error) {
	f, err := safetensors.Open(path)
	if err != nil {
		return nil, formatError(err)
	}
	defer func() { _ = f.Close() }()
	return readModel(f)
}

// ReadModel reads a model of the given size from r, like LoadModel.
func ReadModel(r io.ReaderAt, size int64) (*Model, error) {
	f, err := safetensors.Read(r, size)
	if err != nil {
		return nil, formatError(err)
	}
	return readModel(f)
}

func readModel(f *safetensors.File) (*Model, error) {
	n, err := restore(f)
	if err != nil {
		return nil, err
	}
	about, ok := f.Metadata["model"]
	if !ok {
		return &Model{Network: n}, nil
	}
	if f.Metadata["sha256"] != checksum(f.Metadata["architecture"], about, n) {
		return nil, fmt.Errorf("%w: the checksum is wrong, the file was changed or damaged", ErrFormat)
	}
	var info modelInfo
	if err := json.Unmarshal([]byte(about), &info); err != nil {
		return nil, fmt.Errorf("%w: %w", ErrFormat, err)
	}
	m := &Model{Network: n, Version: info.Version, Created: info.Created, Data: info.Data, Metrics: info.Metrics, Notes: info.Notes}
	for i, test := range info.Tests {
		x, err := tensor.FromSlice(fromBytes(test.Input), n.Input()...)
		if err != nil {
			return nil, fmt.Errorf("%w: sample %d: %w", ErrFormat, i, err)
		}
		y, err := n.Predict(x)
		if err != nil {
			return nil, fmt.Errorf("%w: sample %d: %w", ErrSelfTest, i, err)
		}
		if want := fromBytes(test.Output); !similar(y, want) {
			return nil, fmt.Errorf("%w: sample %d gives %.6g, expected %.6g", ErrSelfTest, i, y[:min(len(y), 5)], want[:min(len(want), 5)])
		}
		m.Samples = append(m.Samples, x)
	}
	return m, nil
}

// similar allows a thousandth of the largest output.
func similar(got, want []float32) bool {
	if len(got) != len(want) {
		return false
	}
	largest := 0.0
	for _, v := range want {
		largest = max(largest, math.Abs(float64(v)))
	}
	for i, v := range got {
		if !(math.Abs(float64(v)-float64(want[i])) <= 1e-3*largest+1e-6) { // also for NaN
			return false
		}
	}
	return true
}

// checksum returns the SHA-256 of everything in a model file. Names and shapes
// of the weights follow from the architecture.
func checksum(arch, about string, n *nn.Network) string {
	h := sha256.New()
	for _, s := range []string{arch, about} {
		_, _ = fmt.Fprintf(h, "%d:%s", len(s), s) // a hash returns no errors
	}
	for _, p := range n.Params() {
		for part := range slices.Chunk(p.Value.Data(), 4096) {
			_, _ = h.Write(toBytes(part))
		}
	}
	return hex.EncodeToString(h.Sum(nil))
}

func finite(x []float32) bool {
	return !slices.ContainsFunc(x, func(v float32) bool { return math.IsNaN(float64(v)) || math.IsInf(float64(v), 0) })
}

func toBytes(x []float32) []byte {
	b := make([]byte, 0, 4*len(x))
	for _, v := range x {
		b = binary.LittleEndian.AppendUint32(b, math.Float32bits(v))
	}
	return b
}

func fromBytes(b []byte) []float32 {
	x := make([]float32, len(b)/4)
	for i := range x {
		x[i] = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
	}
	return x
}

// WriteSummary prints version, date, origin and metrics of a model.
func (m *Model) WriteSummary(w io.Writer) error {
	out := fmt.Sprintf("version  %s\ncreated  %s\ndata     %s\n", m.Version, m.Created.Format(time.RFC3339), m.Data)
	for _, name := range slices.Sorted(maps.Keys(m.Metrics)) {
		out += fmt.Sprintf("%-8s %.4g\n", name, m.Metrics[name])
	}
	if m.Notes != "" {
		out += "notes    " + m.Notes + "\n"
	}
	_, err := io.WriteString(w, out)
	return err
}
