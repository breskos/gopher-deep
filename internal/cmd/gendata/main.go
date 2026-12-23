// Command gendata writes the files of gopher-deep-data. The digits and the
// machine faults are generated; the other files are made from the original
// downloads, which the README files of the folders name:
//
//	go run ./internal/cmd/gendata -out ../gopher-deep-data [-bikes hour.csv] [-reviews folder] [-grimm pg2591.txt]
package main

import (
	"compress/gzip"
	"encoding/binary"
	"encoding/csv"
	"errors"
	"flag"
	"fmt"
	"io"
	"log"
	"math"
	"os"
	"path/filepath"
	"strconv"
	"strings"
	"time"

	"github.com/breskos/gopher-deep/internal/synth"
)

func main() {
	out := flag.String("out", "../gopher-deep-data", "folder to write to")
	bikes := flag.String("bikes", "", "hour.csv of the Bike Sharing data set")
	reviews := flag.String("reviews", "", "folder of the Sentiment Labelled Sentences")
	grimm := flag.String("grimm", "", "pg2591.txt of Project Gutenberg")
	flag.Parse()
	err := errors.Join(writeDigits(*out+"/images/digits"), writeFaults(*out+"/sensors/machine-faults"))
	if *bikes != "" {
		err = errors.Join(err, writeBikes(*out+"/sequences/bike-demand", *bikes))
	}
	if *reviews != "" {
		err = errors.Join(err, writeReviews(*out+"/text/reviews", *reviews))
	}
	if *grimm != "" {
		err = errors.Join(err, writeGrimm(*out+"/text/fairy-tales", *grimm))
	}
	if err != nil {
		log.Fatal(err)
	}
}

// create writes a file, with its folder.
func create(path string, write func(io.Writer) error) error {
	if err := os.MkdirAll(filepath.Dir(path), 0o750); err != nil {
		return err
	}
	f, err := os.Create(path)
	if err != nil {
		return err
	}
	return errors.Join(write(f), f.Close())
}

func writeCSV(path string, rows [][]string) error {
	return create(path, func(w io.Writer) error { return csv.NewWriter(w).WriteAll(rows) })
}

func writeDigits(dir string) error {
	for _, part := range []struct {
		name string
		n    int
		seed uint64
	}{{"train", 10000, 101}, {"t10k", 2000, 102}} {
		set, err := synth.Digits(part.n, part.seed)
		if err != nil {
			return err
		}
		images := binary.BigEndian.AppendUint32(nil, 0x803)
		labels := binary.BigEndian.AppendUint32(nil, 0x801)
		for _, d := range []int{part.n, 28, 28} {
			images = binary.BigEndian.AppendUint32(images, uint32(d))
		}
		labels = binary.BigEndian.AppendUint32(labels, uint32(part.n))
		for i := range part.n {
			b, err := set.Batch([]int{i})
			if err != nil {
				return err
			}
			for _, v := range b.X.Data() {
				images = append(images, byte(math.Round(255*float64(min(max(v, 0), 1)))))
			}
			labels = append(labels, byte(b.Classes[0]))
		}
		for name, content := range map[string][]byte{"images-idx3": images, "labels-idx1": labels} {
			if err := create(filepath.Join(dir, part.name+"-"+name+"-ubyte.gz"), func(w io.Writer) error {
				z := gzip.NewWriter(w)
				_, err := z.Write(content)
				return errors.Join(err, z.Close())
			}); err != nil {
				return err
			}
		}
	}
	return nil
}

// writeFaults simulates the vibration of rotating machines, 128 values at 1000
// per second. Speed, load and noise differ from sample to sample.
//
//   - ok: a weak vibration with the speed of rotation
//   - imbalance: a stronger one
//   - looseness: multiples of the speed of rotation
//   - bearing: short impacts that ring at a high frequency
func writeFaults(dir string) error {
	const steps, rate = 128, 1000.0
	states := []string{"ok", "imbalance", "looseness", "bearing"}
	for _, part := range []struct {
		name string
		n    int
		seed uint64
	}{{"train", 3000, 201}, {"test", 1000, 202}} {
		rng := synth.Rand(part.seed)
		head := []string{"state"}
		for i := range steps {
			head = append(head, "v"+strconv.Itoa(i))
		}
		rows := [][]string{head}
		for i := range part.n {
			state := states[i%len(states)]
			speed := 20 + 20*rng.Float64() // rotations per second
			load, phase := 0.6+0.8*rng.Float64(), 2*math.Pi*rng.Float64()
			noise := 0.15 + 0.35*rng.Float64()
			strength := 0.4 + 0.3*rng.Float64()
			if state == "imbalance" {
				strength = 0.7 + 0.8*rng.Float64()
			}
			second, third := 0.1*rng.Float64(), 0.1*rng.Float64()
			if state == "looseness" {
				second, third = 0.3+0.4*rng.Float64(), 0.2+0.4*rng.Float64()
			}
			impact, every, ring := 0.0, 1/(speed*(3+rng.Float64())), 260+120*rng.Float64()
			if state == "bearing" {
				impact = 0.6 + 0.9*rng.Float64()
			}
			offset := every * rng.Float64()
			row := []string{state}
			for k := range steps {
				t := float64(k) / rate
				a := 2*math.Pi*speed*t + phase
				v := strength*math.Sin(a) + second*math.Sin(2*a+1) + third*math.Sin(3*a+2)
				since := math.Mod(t+offset, every)
				v += impact * math.Exp(-since*250) * math.Sin(2*math.Pi*ring*since)
				row = append(row, strconv.FormatFloat(load*v+noise*rng.NormFloat64(), 'f', 3, 64))
			}
			rows = append(rows, row)
		}
		if err := writeCSV(filepath.Join(dir, part.name+".csv"), rows); err != nil {
			return err
		}
	}
	return nil
}

// writeBikes keeps the columns that a forecast can use, with clear names, and
// adds the hours without any rental, which the original leaves out.
func writeBikes(dir, path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()
	all, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return err
	}
	col := map[string]int{}
	for i, name := range all[0] {
		col[name] = i
	}
	rows := [][]string{{"time", "hour", "weekday", "workingday", "weather", "temperature", "humidity", "windspeed", "bikes"}}
	var last time.Time
	for _, r := range all[1:] {
		now, err := time.Parse("2006-01-02 15", r[col["dteday"]]+" "+fmt.Sprintf("%02s", r[col["hr"]]))
		if err != nil {
			return err
		}
		row := func(t time.Time, bikes string) []string {
			return []string{t.Format("2006-01-02T15"), strconv.Itoa(t.Hour()), strconv.Itoa(int(t.Weekday())), r[col["workingday"]], r[col["weathersit"]],
				r[col["temp"]], r[col["hum"]], r[col["windspeed"]], bikes}
		}
		for t := last.Add(time.Hour); !last.IsZero() && t.Before(now); t = t.Add(time.Hour) {
			rows = append(rows, row(t, "0"))
		}
		rows = append(rows, row(now, r[col["cnt"]]))
		last = now
	}
	return writeCSV(filepath.Join(dir, "hours.csv"), rows)
}

// writeReviews joins the three files and marks every fifth sentence of each
// label and source as test data, after shuffling. Repeated sentences are left
// out, so none is in both parts.
func writeReviews(dir, from string) error {
	rows := [][]string{{"part", "source", "label", "text"}}
	seen := map[string]bool{}
	for i, source := range []string{"amazon_cells", "imdb", "yelp"} {
		b, err := os.ReadFile(filepath.Join(from, source+"_labelled.txt"))
		if err != nil {
			return err
		}
		lines := strings.Split(strings.TrimSpace(string(b)), "\n")
		count := map[string]int{}
		for _, k := range synth.Rand(uint64(300 + i)).Perm(len(lines)) {
			text, label, ok := strings.Cut(strings.TrimRight(lines[k], "\r"), "\t")
			for strings.Contains(label, "\t") { // the text itself contains a tab
				var more string
				more, label, _ = strings.Cut(label, "\t")
				text += " " + more
			}
			text = strings.TrimSpace(text)
			key := strings.ToLower(text)
			if !ok || seen[key] {
				continue
			}
			seen[key] = true
			name := map[string]string{"0": "negative", "1": "positive"}[strings.TrimSpace(label)]
			if name == "" {
				return fmt.Errorf("%s, line %d: label %q", source, k+1, label)
			}
			part := "train"
			if count[name]%5 == 4 {
				part = "test"
			}
			count[name]++
			rows = append(rows, []string{part, strings.TrimSuffix(source, "_cells"), name, text})
		}
	}
	return writeCSV(filepath.Join(dir, "reviews.csv"), rows)
}

// writeGrimm keeps the text of the book without the notes of Project
// Gutenberg, one line per paragraph.
func writeGrimm(dir, path string) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	text := strings.TrimPrefix(strings.ReplaceAll(string(b), "\r\n", "\n"), "\ufeff")
	_, text, ok := strings.Cut(text, "*** START OF THE PROJECT GUTENBERG EBOOK")
	if !ok {
		return errors.New("grimm: the start of the book is missing")
	}
	text, _, _ = strings.Cut(text, "*** END OF THE PROJECT GUTENBERG EBOOK")
	// The table of contents names every tale once; the book starts with the
	// second appearance of the first one.
	const first = "THE GOLDEN BIRD"
	parts := strings.SplitN(text, first, 3)
	if len(parts) != 3 {
		return errors.New("grimm: the first tale is missing")
	}
	text = first + parts[2]
	replace := strings.NewReplacer("‘", "'", "’", "'", "“", `"`, "”", `"`, "—", "--", "_", "")
	var out strings.Builder
	for _, p := range strings.Split(text, "\n\n") {
		if p = strings.Join(strings.Fields(replace.Replace(p)), " "); p != "" && strings.Trim(p, "* ") != "" {
			out.WriteString(p + "\n")
		}
	}
	return create(filepath.Join(dir, "grimm.txt"), func(w io.Writer) error {
		_, err := io.WriteString(w, out.String())
		return err
	})
}
