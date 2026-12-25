package data

import (
	"bytes"
	"compress/gzip"
	"encoding/binary"
	"encoding/json"
	"errors"
	"hash/crc32"
	"image"
	"image/color"
	"image/png"
	"math"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

// oddSet is a data set whose batches come from a function.
type oddSet struct {
	n     int
	batch func(indices []int) (Batch, error)
}

func (o oddSet) Len() int                           { return o.n }
func (o oddSet) Batch(indices []int) (Batch, error) { return o.batch(indices) }

func fixed(x *tensor.Tensor) func([]int) (Batch, error) {
	return func([]int) (Batch, error) { return Batch{X: x}, nil }
}

// Data sets whose batches are not what they promise give errors, not panics.
func TestOddBatches(t *testing.T) {
	scalar, _ := tensor.New()
	line, _ := tensor.New(3)
	few, _ := tensor.New(2, 3)
	for name, batch := range map[string]func([]int) (Batch, error){
		"nil":      fixed(nil),
		"scalar":   fixed(scalar),
		"line":     fixed(line),
		"few rows": fixed(few),
		"error":    func([]int) (Batch, error) { return Batch{}, errors.New("disk on fire") },
	} {
		set := oddSet{3, batch}
		if _, err := Analyze(set); err == nil {
			t.Errorf("Analyze, %s: no error", name)
		}
		if _, _, err := Moments(set); err == nil {
			t.Errorf("Moments, %s: no error", name)
		}
	}
}

// changing gives samples of another width after some calls.
func changing() func([]int) (Batch, error) {
	calls := 0
	return func(i []int) (Batch, error) {
		calls++
		x, _ := tensor.New(len(i), 2+min(calls-1, 1))
		return Batch{X: x}, nil
	}
}

func TestAnalyzeEdges(t *testing.T) {
	if _, err := Analyze(oddSet{100, changing()}); err == nil {
		t.Error("samples of different shapes")
	}
	// The second reading fails.
	x := rows(t, 3, 2)
	calls := 0
	late := func(i []int) (Batch, error) {
		if calls++; calls > 1 {
			return Batch{}, errors.New("disk on fire")
		}
		return Batch{X: x}, nil
	}
	if _, err := Analyze(oddSet{3, late}); err == nil {
		t.Error("the second reading fails")
	}
	// A column of NaN only, and a class without samples.
	nan := rows(t, 3, 2)
	for i := range 3 {
		nan.Data()[2*i] = float32(math.NaN())
	}
	set, err := Classification(nan, []int{0, 2, 2})
	if err != nil {
		t.Fatal(err)
	}
	a, err := Analyze(set)
	if err != nil {
		t.Fatal(err)
	}
	if !math.IsNaN(a.Columns[0].Mean) || !slices.ContainsFunc(a.Findings(), func(s string) bool { return strings.Contains(s, "no samples") }) {
		t.Errorf("%+v %v", a.Columns[0], a.Findings())
	}
}

func TestEmptyBatches(t *testing.T) {
	series := rows(t, 10, 2)
	w, err := Windows(series, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	next, err := NextTokens([]int{1, 2, 3, 4, 5}, 2, 1)
	if err != nil {
		t.Fatal(err)
	}
	pairs, err := Pairs([][]int{{5, 6}}, [][]int{{3}}, 3, 4, 10, 11)
	if err != nil {
		t.Fatal(err)
	}
	masked, err := MaskedTokens([]int{5, 6, 7, 8, 9, 10}, 3, 4, 20, 0.5, nil)
	if err != nil {
		t.Fatal(err)
	}
	f := Func(2, func(int) (Sample, error) { return Sample{X: series}, nil })
	for name, set := range map[string]Dataset{"windows": w, "next": next, "pairs": pairs, "masked": masked, "func": f} {
		if _, err := set.Batch(nil); err == nil {
			t.Errorf("%s: no error for no samples", name)
		}
	}
}

func TestWrappersOfOddSets(t *testing.T) {
	broken := oddSet{4, func([]int) (Batch, error) { return Batch{}, errors.New("disk on fire") }}
	few := oddSet{4, fixed(rows(t, 1, 2))}
	rng := rand.New(rand.NewPCG(1, 2))
	for name, set := range map[string]Dataset{"broken": broken, "few": few} {
		mix, err := MixUp(set, 2, 1, rng)
		if err != nil {
			t.Fatal(err)
		}
		views, err := Views(set, 2, rng)
		if err != nil {
			t.Fatal(err)
		}
		joined, err := Join(set, set)
		if err != nil || joined.Len() != 4 {
			t.Fatal(err)
		}
		for kind, s := range map[string]Dataset{"mix": mix, "apply": Apply(set, rng), "views": views, "join": joined} {
			if _, err := s.Batch([]int{0, 1}); err == nil {
				t.Errorf("%s of %s: no error", kind, name)
			}
		}
	}
	// Too many classes or views for the memory.
	set, err := Classification(rows(t, 4, 2), []int{0, 1, 0, 1})
	if err != nil {
		t.Fatal(err)
	}
	mix, _ := MixUp(set, math.MaxInt/2, 1, rng)
	if _, err := mix.Batch([]int{0, 1}); err == nil {
		t.Error("mixing too many classes")
	}
	if c, err := SampleClasses(mix); err != nil || len(c) != 4 || mix.Len() != 4 {
		t.Errorf("classes of a mixture: %v %v", c, err)
	}
	views, _ := Views(set, math.MaxInt/4, rng)
	if _, err := views.Batch([]int{0, 1}); err == nil {
		t.Error("too many views")
	}
}

func TestEmptyImages(t *testing.T) {
	var empty tensor.Tensor
	Light(0.2)(rand.New(rand.NewPCG(1, 2)), &empty)
	sample(&empty, func(r, c float64) (float64, float64) { return r, c })
}

func TestClassesEdges(t *testing.T) {
	x := rows(t, 5, 2)
	set, err := Classification(x, []int{0, 0, 0, 1, 1})
	if err != nil {
		t.Fatal(err)
	}
	balanced, err := Balance(set, nil)
	if err != nil || balanced.Len() != 6 {
		t.Fatalf("%v %v", balanced, err)
	}
	broken := oddSet{4, func([]int) (Batch, error) { return Batch{}, errors.New("disk on fire") }}
	if _, err := ClassWeights(broken, 2); err == nil {
		t.Error("weights of a broken set")
	}
	if _, err := ClassWeights(set, 0); err == nil {
		t.Error("weights of too few classes")
	}
	if _, err := Balance(broken, nil); err == nil {
		t.Error("balance of a broken set")
	}
	if _, err := SampleClasses(&subset{set: broken, indices: []int{0}}); err == nil {
		t.Error("classes of a subset of a broken set")
	}
	// Several classes per row, as for steps.
	steps, err := tensor.New(2, 3, 1)
	if err != nil {
		t.Fatal(err)
	}
	tagged, err := Classification(steps, []int{0, 1, 0, 1, 0, 1})
	if err == nil {
		if _, err := SampleClasses(tagged); err == nil {
			t.Error("one class per sample from a set with several")
		}
	}
}

func TestPretrainedEdges(t *testing.T) {
	bad := filepath.Join(t.TempDir(), "tokenizer.json")
	if err := os.WriteFile(bad, []byte("{"), 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := ReadTokenizer(bad); err == nil || !strings.Contains(err.Error(), "tokenizer.json") {
		t.Errorf("broken file: %v", err)
	}
	pre := `"pre_tokenizer":{"type":"ByteLevel"}`
	words := `"model":{"type":"WordPiece","unk_token":"a","vocab":{"a":0,"b":1,"i̇":2}`
	split := `"pre_tokenizer":{"type":"BertPreTokenizer"}`
	for name, file := range map[string]string{
		"other model": `{"model":{"type":"Other"}}`,
		"added twice": `{` + words + `},` + split + `,"added_tokens":[{"id":0,"content":"z"}]}`,
	} {
		if _, err := newPretrained([]byte(file)); !errors.Is(err, ErrData) {
			t.Errorf("%s: %v", name, err)
		}
	}
	// An older file without the type of the model, with a byte that is not a token and
	// a token that is not a byte.
	old, err := newPretrained([]byte(`{"model":{"vocab":{"a":0,"b":1,"ab":2,"?":3,"€":4},"merges":["a b"],"unk_token":"?"},` + pre + `}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := old.encode("c", 0); len(got) == 0 || got[len(got)-1] != 3 {
		t.Errorf("unknown byte: %v", got)
	}
	if got := string(old.bytes(4)); got != "€" {
		t.Errorf("bytes of a token that is no byte: %q", got)
	}
	// Words without punctuation, too long words, a letter that becomes two, and an
	// added token that takes the spaces after it.
	wp, err := newPretrained([]byte(`{` + words + `,"max_input_chars_per_word":2},"pre_tokenizer":{"type":"WhitespaceSplit"},` +
		`"normalizer":{"type":"BertNormalizer","strip_accents":false},"added_tokens":[{"id":3,"content":"[X]","rstrip":true}]}`))
	if err != nil {
		t.Fatal(err)
	}
	if got := wp.encode("a aaa İ [X]  b", 0); !slices.Equal(got, []int{0, 0, 2, 3, 1}) {
		t.Errorf("got %v", got)
	}
	if got := string(wp.bytes(1)); got != "b" {
		t.Errorf("bytes of a word piece: %q", got)
	}
	var v Vocabulary
	if err := v.UnmarshalJSON([]byte(`{"tokenizer":"pretrained","file":{}}`)); err == nil {
		t.Error("a saved tokenizer without a model")
	}
}

func TestUnigramBytesAndLetters(t *testing.T) {
	chars, err := newCharacters(charactersTable(map[string]string{"a": "e"}))
	if err != nil {
		t.Fatal(err)
	}
	// a with an accent is not in the table, but a is.
	if got := chars.replace("a\u0301\u0302\u0303"); !strings.HasPrefix(got, "e") {
		t.Errorf("got %q", got)
	}
	p, err := newPretrained(unigramFile(t, nil, map[string]any{"type": "Metaspace", "replacement": "▁"}))
	if err != nil {
		t.Fatal(err)
	}
	if got := string(p.bytes(5)); got != " the" {
		t.Errorf("bytes %q", got)
	}
}

func TestOwnVocabulary(t *testing.T) {
	v, err := NewVocabulary(Words, []string{"a b a"}, 10)
	if err != nil {
		t.Fatal(err)
	}
	if v.Padding() != PadToken || len(v.Special()) != 0 || string(v.Bytes(2)) == "" || v.Bytes(1000) != nil {
		t.Errorf("padding %d, special %v", v.Padding(), v.Special())
	}
	if w, err := v.WithSpecial("<end>"); err != nil || len(w.Special()) != 1 {
		t.Errorf("special tokens: %v", err)
	}
	// Many characters for a small vocabulary, and pairs that occur only once.
	if _, err := NewVocabulary(Subwords, []string{"abcdefghij klmnop"}, 6); err != nil {
		t.Fatal(err)
	}
	if _, err := NewVocabulary(Subwords, []string{"ab cd"}, 100); err != nil {
		t.Fatal(err)
	}
}

// locked makes a folder unreadable for the rest of the test.
func locked(t *testing.T, dir string) {
	t.Helper()
	if os.Geteuid() == 0 {
		t.Skip("root reads every folder")
	}
	if err := os.Chmod(dir, 0); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = os.Chmod(dir, 0o755) })
}

func TestFoldersThatCannotBeRead(t *testing.T) {
	size := ImageSize{Width: 2, Height: 2}
	dir := t.TempDir()
	writePNG(t, filepath.Join(dir, "cat", "a", "1.png"), color.White)
	writePNG(t, filepath.Join(dir, "dog", "b", "1.png"), color.White)
	set, _, err := ImageFolder(filepath.Join(dir, "cat"), size)
	if err != nil {
		t.Fatal(err)
	}
	if c, err := SampleClasses(set); err != nil || len(c) != 1 {
		t.Errorf("classes of a folder: %v %v", c, err)
	}
	locked(t, filepath.Join(dir, "dog", "b"))
	if _, _, err := ImageFolder(filepath.Join(dir, "dog"), size); err == nil {
		t.Error("images that cannot be listed")
	}
	if _, _, err := FrameFolder(dir, 1, size); err == nil {
		t.Error("frames that cannot be listed")
	}
	locked(t, filepath.Join(dir, "dog"))
	if _, _, err := FrameFolder(dir, 1, size); err == nil {
		t.Error("samples that cannot be listed")
	}
}

// pngOf returns a PNG of the given size whose header claims another size.
func pngOf(t *testing.T, w, h int) []byte {
	t.Helper()
	var buf bytes.Buffer
	if err := png.Encode(&buf, image.NewGray(image.Rect(0, 0, 2, 2))); err != nil {
		t.Fatal(err)
	}
	b := buf.Bytes()
	binary.BigEndian.PutUint32(b[16:], uint32(w))
	binary.BigEndian.PutUint32(b[20:], uint32(h))
	binary.BigEndian.PutUint32(b[29:], crc32.ChecksumIEEE(b[12:29]))
	return b
}

func TestReadImageEdges(t *testing.T) {
	dir := t.TempDir()
	write := func(name string, b []byte) string {
		path := filepath.Join(dir, name)
		if err := os.WriteFile(path, b, 0o600); err != nil {
			t.Fatal(err)
		}
		return path
	}
	size := ImageSize{Width: 2, Height: 2}
	full := pngOf(t, 2, 2)
	for name, path := range map[string]string{
		"huge":      write("huge.png", pngOf(t, 100_000, 100_000)),
		"cut":       write("cut.png", full[:len(full)-20]),
		"no pixels": write("none.png", pngOf(t, 0, 2)),
	} {
		if _, err := ReadImage(path, size); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
}

func TestMNISTCutOff(t *testing.T) {
	idx := append([]byte{0, 0, 8, 3, 0, 0, 0, 10, 0, 0, 0, 28, 0, 0, 0, 28}, make([]byte, 10*28*28)...)
	for i := range idx[16:] {
		idx[16+i] = byte(i * 7919 >> 3)
	}
	var buf bytes.Buffer
	w := gzip.NewWriter(&buf)
	_, _ = w.Write(idx)
	_ = w.Close()
	path := filepath.Join(t.TempDir(), "images.gz")
	if err := os.WriteFile(path, buf.Bytes()[:buf.Len()/2], 0o600); err != nil {
		t.Fatal(err)
	}
	if _, _, err := readIDXFile(path, 3); err == nil {
		t.Error("a file that ends early")
	}
}

func TestCSVChangedAfterOpening(t *testing.T) {
	path := writeFile(t, "a,b,y\n1,2,3\n4,5,6\n")
	c, err := OpenCSV(path, CSVConfig{Targets: []string{"y"}})
	if err != nil {
		t.Fatal(err)
	}
	defer func() { _ = c.Close() }()
	if _, err := c.Batch([]int{5}); err == nil {
		t.Error("a row that does not exist")
	}
	if _, err := c.Batch(nil); err == nil {
		t.Error("no rows")
	}
	for _, content := range []string{"a,b,y\nx,2,3\n4,5,6\n", "a,b,y\n1,2,x\n4,5,6\n", "a,b,y\n1,2\n\n4,5,6\n"} {
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := c.Batch([]int{0}); err == nil {
			t.Errorf("%q: no error", content)
		}
	}
}

func TestCLIPPieces(t *testing.T) {
	got := clipPieces("<|startoftext|>it's x'y<|endoftext|>")
	want := []string{"<|startoftext|>", "it", "'s", "x", "'", "y", "<|endoftext|>"}
	if !slices.Equal(got, want) {
		t.Errorf("got %q", got)
	}
}

// A tokenizer like that of CLIP: lower case, single spaces, and a mark at the end of words.
func TestCLIPTokenizer(t *testing.T) {
	type object = map[string]any
	file, err := json.Marshal(object{
		"added_tokens": []any{object{"id": 3, "content": "<|endoftext|>", "special": true}},
		"normalizer": object{"type": "Sequence", "normalizers": []any{
			object{"type": "NFC"}, object{"type": "Replace", "pattern": object{"Regex": `\s+`}, "content": " "}, object{"type": "Lowercase"},
		}},
		"pre_tokenizer": object{"type": "Sequence", "pretokenizers": []any{
			object{"type": "Split", "pattern": object{"Regex": clipPattern}}, object{"type": "ByteLevel"},
		}},
		"model": object{"type": "BPE", "end_of_word_suffix": "</w>", "vocab": object{"a</w>": 0, "a": 1, "b</w>": 2, "<|endoftext|>": 3, "b": 4}, "merges": []any{}},
	})
	if err != nil {
		t.Fatal(err)
	}
	p, err := newPretrained(file)
	if err != nil {
		t.Fatal(err)
	}
	if got := p.encode("  ", 0); len(got) != 0 {
		t.Errorf("only spaces: %v", got)
	}
	if got := p.encode("A  b", 0); !slices.Equal(got, []int{0, 2}) {
		t.Errorf("got %v", got)
	}
	if got := string(p.bytes(0)); got != "a " {
		t.Errorf("bytes %q", got)
	}
	v := &Vocabulary{tokenizer: pretrainedTokenizer, pretrained: p}
	if s := v.Special(); s["<|endoftext|>"] != 3 || len(s) != 1 {
		t.Errorf("special %v", s)
	}
}
