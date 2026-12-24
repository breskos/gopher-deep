package hub

import (
	"bytes"
	"context"
	"crypto/sha1" //nolint:gosec // see hub.go
	"crypto/sha256"
	"encoding/json"
	"errors"
	"fmt"
	"net/http"
	"net/http/httptest"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
	"github.com/breskos/gopher-deep/tensor"
)

func sha(b []byte) string { return fmt.Sprintf("sha256:%x", sha256.Sum256(b)) }

func git(b []byte) string {
	return fmt.Sprintf("git:%x", sha1.Sum(append(fmt.Appendf(nil, "blob %d\x00", len(b)), b...))) //nolint:gosec // see hub.go
}

func serve(t *testing.T, h http.HandlerFunc) string {
	t.Helper()
	old := pause
	pause = time.Millisecond
	s := httptest.NewServer(h)
	t.Cleanup(func() { s.Close(); pause = old })
	return s.URL
}

func one(url string, content []byte, sum string) Model {
	return Model{Name: "mine", Files: []File{{Name: "a.bin", URL: url, Size: int64(len(content)), Hash: sum}}}
}

func TestFetch(t *testing.T) {
	content := bytes.Repeat([]byte("gopher"), 1000)
	calls := 0
	url := serve(t, func(w http.ResponseWriter, _ *http.Request) { calls++; _, _ = w.Write(content) })
	for _, sum := range []string{sha(content), git(content)} {
		calls = 0
		m, cfg := one(url, content, sum), Config{Dir: t.TempDir(), Progress: &strings.Builder{}}
		if _, err := m.Fetch(t.Context(), Config{Dir: cfg.Dir, Offline: true}); !errors.Is(err, ErrOffline) {
			t.Fatalf("offline: %v", err)
		}
		for range 2 {
			dir, err := m.Fetch(t.Context(), cfg)
			if err != nil {
				t.Fatal(err)
			}
			if got, _ := os.ReadFile(filepath.Join(dir, "a.bin")); !bytes.Equal(got, content) {
				t.Fatal("wrong content")
			}
		}
		if calls != 1 || !strings.Contains(fmt.Sprint(cfg.Progress), "downloading "+url) {
			t.Fatalf("%d downloads, progress %q", calls, cfg.Progress)
		}
		// A damaged file is replaced.
		path := filepath.Join(cfg.Dir, "mine", "a.bin")
		if err := os.WriteFile(path, []byte("broken"), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := m.Fetch(t.Context(), cfg); err != nil || calls != 2 {
			t.Fatalf("%v after %d downloads", err, calls)
		}
		if _, err := m.Fetch(t.Context(), Config{Dir: cfg.Dir, Offline: true}); err != nil {
			t.Fatal(err)
		}
	}
}

func TestFetchResumes(t *testing.T) {
	content := bytes.Repeat([]byte("0123456789"), 5000)
	for _, ranges := range []bool{true, false} {
		calls, asked := 0, ""
		url := serve(t, func(w http.ResponseWriter, r *http.Request) {
			calls++
			switch calls {
			case 1:
				w.WriteHeader(http.StatusServiceUnavailable)
			case 2: // breaks off
				w.Header().Set("Content-Length", fmt.Sprint(len(content)))
				_, _ = w.Write(content[:20000])
			default:
				if asked = r.Header.Get("Range"); ranges {
					w.WriteHeader(http.StatusPartialContent)
					_, _ = w.Write(content[20000:])
					return
				}
				_, _ = w.Write(content)
			}
		})
		if _, err := one(url, content, sha(content)).Fetch(t.Context(), Config{Dir: t.TempDir()}); err != nil {
			t.Fatal(err)
		}
		if calls != 3 || asked != "bytes=20000-" {
			t.Fatalf("%d calls, the last one for %q", calls, asked)
		}
	}
}

func TestFetchRefuses(t *testing.T) {
	content := []byte("content")
	status, calls := http.StatusOK, 0
	url := serve(t, func(w http.ResponseWriter, _ *http.Request) {
		calls++
		w.WriteHeader(status)
		_, _ = w.Write(content)
	})
	refused := func(name string, m Model, want error) {
		t.Helper()
		dir := t.TempDir()
		_, err := m.Fetch(t.Context(), Config{Dir: dir})
		if err == nil || want != nil && !errors.Is(err, want) {
			t.Errorf("%s: %v", name, err)
		}
		left, _ := filepath.Glob(filepath.Join(dir, "mine", "*"))
		hidden, _ := filepath.Glob(filepath.Join(dir, "mine", ".*"))
		if len(left)+len(hidden) > 0 {
			t.Errorf("%s: files are left: %v %v", name, left, hidden)
		}
	}
	good := one(url, content, sha(content))
	refused("other content", one(url, content, sha([]byte("other"))), ErrHash)
	short := one(url, content, sha(content))
	short.Files[0].Size--
	refused("too large", short, ErrHash)
	refused("no checksum", one(url, content, "md5:12"), nil)
	refused("no files", Model{Name: "mine"}, nil)
	outside := one(url, content, sha(content))
	outside.Files[0].Name = "../a.bin"
	refused("file outside", outside, nil)
	outside = one(url, content, sha(content))
	outside.Name = "../mine"
	refused("model outside", outside, nil)
	refused("address", one("http://%zz", content, sha(content)), nil)

	status, calls = http.StatusNotFound, 0
	if refused("not found", good, nil); calls != 1 {
		t.Errorf("%d attempts for a missing file", calls)
	}
	status, calls = http.StatusTooManyRequests, 0
	if refused("busy", good, nil); calls != attempts {
		t.Errorf("%d attempts for a busy server", calls)
	}
	ctx, cancel := context.WithCancel(t.Context())
	cancel()
	if _, err := good.Fetch(ctx, Config{Dir: t.TempDir()}); !errors.Is(err, context.Canceled) {
		t.Errorf("canceled: %v", err)
	}
	pause = time.Hour
	ctx, cancel = context.WithTimeout(t.Context(), 100*time.Millisecond)
	defer cancel()
	if _, err := good.Fetch(ctx, Config{Dir: t.TempDir()}); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("deadline: %v", err)
	}
	// A file is where the folder should be, and a folder where the file should be.
	dir := t.TempDir()
	if err := os.WriteFile(filepath.Join(dir, "mine"), nil, 0o600); err != nil {
		t.Fatal(err)
	}
	if _, err := good.Fetch(t.Context(), Config{Dir: dir}); err == nil {
		t.Error("a file as folder")
	}
	dir = t.TempDir()
	if err := os.MkdirAll(filepath.Join(dir, "mine", "a.bin"), 0o750); err != nil {
		t.Fatal(err)
	}
	if _, err := good.Fetch(t.Context(), Config{Dir: dir}); err == nil {
		t.Error("a folder as file")
	}
}

func TestDefaultFolder(t *testing.T) {
	home := t.TempDir()
	for _, v := range []string{"HOME", "XDG_CACHE_HOME", "LocalAppData"} {
		t.Setenv(v, home)
	}
	_, err := one("", []byte("x"), sha([]byte("x"))).Fetch(t.Context(), Config{Offline: true})
	if !errors.Is(err, ErrOffline) || !strings.Contains(err.Error(), "gopher-deep") {
		t.Fatal(err)
	}
	for _, v := range []string{"HOME", "XDG_CACHE_HOME", "LocalAppData"} {
		t.Setenv(v, "")
	}
	if _, err := one("", []byte("x"), sha([]byte("x"))).Fetch(t.Context(), Config{Offline: true}); err == nil || errors.Is(err, ErrOffline) {
		t.Fatal(err)
	}
}

func TestModels(t *testing.T) {
	seen := map[string]bool{}
	for _, m := range Models() {
		if seen[m.Name] || m.About == "" || m.License == "" || m.Size() < 1e6 {
			t.Errorf("%+v", m)
		}
		seen[m.Name] = true
		for _, f := range m.Files {
			if _, _, err := f.checker(); err != nil || f.Name != classes.Name && !strings.HasPrefix(f.URL, m.Source+"/resolve/") {
				t.Errorf("%s: %+v, %v", m.Name, f, err)
			}
		}
	}
	if _, err := Find("nothing"); !errors.Is(err, ErrUnknown) || !strings.Contains(err.Error(), "resnet18") {
		t.Error(err)
	}
}

func small(classes int) []nn.Layer {
	return []nn.Layer{nn.Conv(2, 3, nn.Stride(8)), nn.GlobalAvgPool(), nn.Dense(classes)}
}

// tiny publishes a small network for photos.
func tiny(t *testing.T) (Model, *nn.Network) {
	t.Helper()
	n, err := nn.New(nn.Config{Input: PhotoSize().Shape(), Layers: small(1000)})
	if err != nil {
		t.Fatal(err)
	}
	var b bytes.Buffer
	if err := persist.WriteWeights(&b, n); err != nil {
		t.Fatal(err)
	}
	names := map[string]string{}
	for i := range 1000 {
		names[fmt.Sprint(i)] = fmt.Sprintf("thing %d, object", i)
	}
	names["1"], names["2"] = "crane", "crane"
	list, err := json.Marshal(map[string]any{"id2label": names})
	if err != nil {
		t.Fatal(err)
	}
	url := serve(t, func(w http.ResponseWriter, r *http.Request) {
		if r.URL.Path == "/classes" {
			_, _ = w.Write(list)
			return
		}
		_, _ = w.Write(b.Bytes())
	})
	m := one(url, b.Bytes(), sha(b.Bytes()))
	m.Files = append(m.Files, File{Name: classes.Name, URL: url + "/classes", Size: int64(len(list)), Hash: git(list)})
	m.photos, m.head = small, "2"
	m.names = func(head bool) func(string) string {
		return func(p string) string {
			if !head && strings.HasPrefix(p, "2.") {
				return ""
			}
			return p
		}
	}
	return m, n
}

func TestPhotos(t *testing.T) {
	m, original := tiny(t)
	cfg := PhotoConfig{Config: Config{Dir: t.TempDir()}}
	n, err := m.network(t.Context(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if l := n.Labels(); l[0] != "thing 0" || l[1] != "crane" || l[2] != "crane (2)" {
		t.Fatal(l[:3])
	}
	x, err := tensor.New(PhotoSize().Shape()...)
	if err != nil {
		t.Fatal(err)
	}
	for i := range x.Data() {
		x.Data()[i] = float32(i%7) / 7
	}
	a, err1 := n.Predict(x)
	b, err2 := original.Predict(x)
	if err := errors.Join(err1, err2); err != nil {
		t.Fatal(err)
	}
	for i, v := range a {
		if v != b[i] {
			t.Fatal("another result than the original")
		}
	}
	cfg.Labels = []string{"ant", "bee"}
	if n, err = m.network(t.Context(), cfg); err != nil {
		t.Fatal(err)
	}
	for _, p := range n.Params() {
		if p.Frozen == strings.HasPrefix(p.Name, "2.") {
			t.Errorf("%s frozen: %v", p.Name, p.Frozen)
		}
	}
	if _, err := n.Classify(x); err != nil {
		t.Error(err)
	}
	m.head = "9" // the weights of the last layer are now missing
	if _, err := m.network(t.Context(), cfg); err == nil {
		t.Error("missing weights")
	}
	m.names = func(bool) func(string) string { return func(string) string { return "x" } }
	if _, err := m.network(t.Context(), cfg); err == nil {
		t.Error("wrong names")
	}
	m.photos = func(int) []nn.Layer { return []nn.Layer{nn.Dense(-1)} }
	if _, err := m.network(t.Context(), cfg); err == nil {
		t.Error("wrong layers")
	}
}

func TestWrongKind(t *testing.T) {
	offline := Config{Dir: t.TempDir(), Offline: true}
	for name, want := range map[string]error{"nothing": ErrUnknown, "resnet18": ErrOffline, "minilm": nil} {
		if _, err := Photos(t.Context(), name, PhotoConfig{Config: offline}); err == nil || want != nil && !errors.Is(err, want) {
			t.Errorf("photos %s: %v", name, err)
		}
	}
	for name, want := range map[string]error{"nothing": ErrUnknown, "minilm": ErrOffline, "resnet18": nil} {
		if _, _, err := Texts(t.Context(), name, TextConfig{Config: offline}); err == nil || want != nil && !errors.Is(err, want) {
			t.Errorf("texts %s: %v", name, err)
		}
	}
}

func TestReadClasses(t *testing.T) {
	path := filepath.Join(t.TempDir(), "c.json")
	if _, err := readClasses(path); !errors.Is(err, os.ErrNotExist) {
		t.Error(err)
	}
	for _, content := range []string{"{", `{"id2label":{"0":"ant","2":"bee"}}`} {
		if err := os.WriteFile(path, []byte(content), 0o600); err != nil {
			t.Fatal(err)
		}
		if _, err := readClasses(path); err == nil {
			t.Errorf("%s is accepted", content)
		}
	}
}

// encoder publishes a tiny network for texts.
func encoder(t *testing.T) Model {
	t.Helper()
	const width = 4
	shapes := map[string][]int{
		"embeddings.word_embeddings.weight": {5, width}, "embeddings.position_embeddings.weight": {8, width},
		"embeddings.token_type_embeddings.weight": {2, width},
	}
	both := func(name string, shape ...int) { shapes[name+".weight"], shapes[name+".bias"] = shape, shape[:1] }
	both("embeddings.LayerNorm", width)
	for _, part := range []string{"attention.self.query", "attention.self.key", "attention.self.value", "attention.output.dense", "intermediate.dense", "output.dense"} {
		both("encoder.layer.0."+part, width, width)
	}
	both("encoder.layer.0.attention.output.LayerNorm", width)
	both("encoder.layer.0.output.LayerNorm", width)
	var all []safetensors.Entry
	for name, shape := range shapes {
		size, _ := tensor.Size(shape)
		values := make([]float32, size)
		for i := range values {
			values[i] = float32(i%5) - 1.5
		}
		all = append(all, safetensors.Entry{Name: name, Shape: shape, Data: values})
	}
	var weights bytes.Buffer
	if err := safetensors.Write(&weights, nil, all); err != nil {
		t.Fatal(err)
	}
	files := map[string][]byte{
		"model.safetensors": weights.Bytes(),
		"config.json": []byte(`{"model_type":"bert","vocab_size":5,"hidden_size":4,"intermediate_size":4,"num_hidden_layers":1,
			"num_attention_heads":2,"max_position_embeddings":8,"pad_token_id":0}`),
		"tokenizer.json": []byte(`{"model":{"type":"WordPiece","unk_token":"[UNK]","continuing_subword_prefix":"##","max_input_chars_per_word":100,
			"vocab":{"[PAD]":0,"[UNK]":1,"good":2,"bad":3,"##ly":4}},"normalizer":{"type":"BertNormalizer","lowercase":true},"pre_tokenizer":{"type":"BertPreTokenizer"}}`),
	}
	url := serve(t, func(w http.ResponseWriter, r *http.Request) { _, _ = w.Write(files[r.URL.Path[1:]]) })
	m := Model{Name: "mine"}
	for name, content := range files {
		m.Files = append(m.Files, File{Name: name, URL: url + "/" + name, Size: int64(len(content)), Hash: sha(content)})
	}
	return m
}

func TestTexts(t *testing.T) {
	m, dir := encoder(t), t.TempDir()
	cfg := TextConfig{Config: Config{Dir: dir}}
	cfg.Steps, cfg.Head, cfg.Labels = 6, []nn.Layer{nn.Dense(2)}, []string{"no", "yes"}
	n, words, err := m.encoder(t.Context(), cfg)
	if err != nil {
		t.Fatal(err)
	}
	if ids := words.Encode("Badly good"); !slices.Equal(ids, []int{3, 4, 2}) {
		t.Error(ids)
	}
	if n.Input()[0] != 6 || len(n.Labels()) != 2 {
		t.Error(n.Input(), n.Labels())
	}
	broken := []byte("{")
	for i, f := range m.Files {
		if f.Name != "tokenizer.json" {
			continue
		}
		m.Files[i] = File{Name: f.Name, URL: serve(t, func(w http.ResponseWriter, _ *http.Request) { _, _ = w.Write(broken) }), Size: 1, Hash: sha(broken)}
	}
	if _, _, err := m.encoder(t.Context(), cfg); err == nil {
		t.Error("a broken vocabulary is accepted")
	}
}
