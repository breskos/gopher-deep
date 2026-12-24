package tune

import (
	"bufio"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"hash/crc32"
	"io"
	"math"
	"os"
	"path/filepath"
	"slices"
	"text/tabwriter"
	"time"

	"github.com/breskos/gopher-deep/nn"
)

// Run is an entry in a log of experiments.
type Run struct {
	// Name describes the run, for example "dropout 0.5".
	Name string `json:"name"`
	// Time is the time of the entry. Append sets it if it is zero.
	Time time.Time `json:"time"`
	// Settings holds the settings that you want to compare.
	Settings map[string]float64 `json:"settings,omitempty"`
	// Results holds the measured values, for example "accuracy". NaN and infinite
	// values are not possible.
	Results map[string]float64 `json:"results,omitempty"`
	// History is the course of the training, or nil.
	History *nn.History `json:"history,omitempty"`
}

// Append adds a run to a log, a text file with one JSON object per line. It
// creates the file if necessary.
func Append(path string, r Run) error {
	if r.Time.IsZero() {
		r.Time = time.Now()
	}
	b, err := json.Marshal(r)
	if err != nil {
		return fmt.Errorf("tune: %w", err)
	}
	f, err := os.OpenFile(path, os.O_APPEND|os.O_CREATE|os.O_WRONLY, 0o644)
	if err != nil {
		return err
	}
	_, err = f.Write(append(b, '\n'))
	return errors.Join(err, f.Close())
}

// Runs reads a log.
func Runs(path string) ([]Run, error) {
	f, err := os.Open(path)
	if err != nil {
		return nil, err
	}
	defer func() { _ = f.Close() }()
	var out []Run
	dec := json.NewDecoder(f)
	for {
		var r Run
		if err := dec.Decode(&r); err == io.EOF {
			return out, nil
		} else if err != nil {
			return nil, fmt.Errorf("tune: %s: run %d: %w", path, len(out)+1, err)
		}
		out = append(out, r)
	}
}

// WriteRuns writes a table of runs, sorted by one of the results with the best
// first. Runs without this result are at the end.
func WriteRuns(w io.Writer, runs []Run, result string, higher bool) error {
	runs = slices.Clone(runs)
	value := func(r Run) float64 {
		v, ok := r.Results[result]
		if !ok {
			return math.Inf(1)
		}
		if higher {
			return -v
		}
		return v
	}
	slices.SortStableFunc(runs, func(a, b Run) int {
		switch x, y := value(a), value(b); {
		case x < y:
			return -1
		case x > y:
			return 1
		}
		return 0
	})
	tw := tabwriter.NewWriter(w, 0, 0, 2, ' ', 0) // Flush returns the errors
	_, _ = fmt.Fprintf(tw, "%s\tname\ttime\tsettings\n", result)
	for _, r := range runs {
		text := "-"
		if v, ok := r.Results[result]; ok {
			text = fmt.Sprintf("%.4g", v)
		}
		_, _ = fmt.Fprintf(tw, "%s\t%s\t%s\t%s\n", text, r.Name, r.Time.Format("2006-01-02 15:04"), settings(r.Settings))
	}
	return tw.Flush()
}

// WriteTensorBoard writes the course of a training for the program TensorBoard.
// Give every run a folder of its own, such as runs/first, and start TensorBoard
// with the folder that contains them: tensorboard --logdir runs
func WriteTensorBoard(dir string, h *nn.History) (err error) {
	if h == nil {
		return errors.New("tune: no history")
	}
	if err := os.MkdirAll(dir, 0o755); err != nil {
		return err
	}
	now := time.Now()
	f, err := os.Create(filepath.Join(dir, fmt.Sprintf("events.out.tfevents.%010d.%d.gopher-deep", now.Unix(), now.Nanosecond())))
	if err != nil {
		return err
	}
	defer func() { err = errors.Join(err, f.Close()) }()
	w := bufio.NewWriter(f) // keeps the first error for Flush
	var ends time.Duration
	for _, e := range h.Epochs {
		ends += e.Duration
	}
	at := now.Add(-ends)
	record(w, event(at, 0, "", 0))
	for _, e := range h.Epochs {
		at = at.Add(e.Duration)
		add := func(tag string, v float64) { record(w, event(at, e.Epoch+1, tag, v)) }
		add("loss/training", e.TrainLoss)
		add("learning rate", e.LearningRate)
		if e.HasVal {
			add("loss/validation", e.ValLoss)
			if e.ValAccuracy > 0 {
				add("accuracy/validation", e.ValAccuracy)
			}
		}
		names := make([]string, 0, len(e.Metrics))
		for name := range e.Metrics {
			names = append(names, name)
		}
		slices.Sort(names)
		for _, name := range names {
			add("metrics/"+name, e.Metrics[name])
		}
	}
	return w.Flush()
}

// event encodes a protobuf message Event with one value, or with the version of
// the format if tag is empty.
func event(at time.Time, step int, tag string, v float64) []byte {
	bytes := func(dst []byte, field int, b []byte) []byte {
		dst = binary.AppendUvarint(append(dst, byte(field<<3|2)), uint64(len(b)))
		return append(dst, b...)
	}
	b := binary.LittleEndian.AppendUint64([]byte{1<<3 | 1}, math.Float64bits(float64(at.UnixNano())/1e9))
	if tag == "" {
		return bytes(b, 3, []byte("brain.Event:2"))
	}
	b = binary.AppendUvarint(append(b, 2<<3), uint64(step))
	value := bytes(nil, 1, []byte(tag))
	value = binary.LittleEndian.AppendUint32(append(value, 2<<3|5), math.Float32bits(float32(v)))
	return bytes(b, 5, bytes(nil, 1, value))
}

var castagnoli = crc32.MakeTable(crc32.Castagnoli)

// record writes a message in the format TFRecord: length, checksum of the
// length, message, checksum of the message.
func record(w io.Writer, b []byte) {
	sum := func(b []byte) []byte {
		c := crc32.Checksum(b, castagnoli)
		return binary.LittleEndian.AppendUint32(nil, (c>>15|c<<17)+0xa282ead8)
	}
	size := binary.LittleEndian.AppendUint64(nil, uint64(len(b)))
	for _, part := range [][]byte{size, sum(size), b, sum(b)} {
		_, _ = w.Write(part)
	}
}
