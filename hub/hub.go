// Package hub loads pretrained networks by name. It downloads their files once from the
// place where their authors have published them, checks that every byte is right, and
// keeps them on the computer.
//
//	net, err := hub.Photos(ctx, "resnet18", hub.PhotoConfig{Labels: []string{"ant", "bee"}})
//	net, words, err := hub.Texts(ctx, "minilm", hub.TextConfig{})
//
// Nothing is downloaded before one of the functions is called. The files have licenses of
// their own, see Model.License.
package hub

import (
	"context"
	"crypto/sha1" //nolint:gosec // the hash of files in Git, together with a fixed version
	"crypto/sha256"
	"encoding/hex"
	"encoding/json"
	"errors"
	"fmt"
	"hash"
	"io"
	"math/rand/v2"
	"net/http"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
)

var (
	// ErrUnknown is returned for a name that is not in Models.
	ErrUnknown = errors.New("hub: unknown model")
	// ErrHash is returned if a file is not what its author has published.
	ErrHash = errors.New("hub: wrong checksum")
	// ErrOffline is returned if a file is missing and Config.Offline is set.
	ErrOffline = errors.New("hub: the file is not on this computer")
)

// File is one file of a model.
type File struct {
	// Name is the name of the file on this computer.
	Name string
	// URL is where it comes from. It should name a fixed version.
	URL string
	// Size is the number of bytes.
	Size int64
	// Hash is the checksum: "sha256:" or "git:" with hexadecimal digits. The second one is
	// what Git calls the object ID of a file.
	Hash string
}

// Model is a pretrained network that someone has published.
type Model struct {
	// Name is the name for Photos, Texts and Find.
	Name string
	// About says in a few words what it is.
	About string
	// License is the license of the files, Source the page of the model.
	License, Source string
	Files           []File

	photos func(classes int) []nn.Layer
	names  func(head bool) func(string) string
	head   string
}

// Size returns the number of bytes of all files.
func (m Model) Size() (n int64) {
	for _, f := range m.Files {
		n += f.Size
	}
	return n
}

func hugging(id, version string, files ...File) (source string, out []File) {
	source = "https://huggingface.co/" + id
	for _, f := range files {
		f.URL = source + "/resolve/" + version + "/" + f.Name
		out = append(out, f)
	}
	return source, out
}

// classes has the names of the 1,000 classes of ImageNet, Apache-2.0.
var classes = File{
	Name: "classes.json", Size: 69548, Hash: "git:be9ec1cb232f596559a0c780dedcf3d42fe11613",
	URL: "https://huggingface.co/microsoft/resnet-18/resolve/65a5785d9156231087c481e0c7dd33a5ff6f7e3e/config.json",
}

func photos(name, about, license, id, version string, size int64, sum string, layers func(int) []nn.Layer, names func(bool) func(string) string, head string) Model {
	source, files := hugging(id, version, File{Name: "model.safetensors", Size: size, Hash: "sha256:" + sum})
	return Model{name, about, license, source, append(files, classes), layers, names, head}
}

func texts(name, about, license, id, version string, files ...File) Model {
	source, files := hugging(id, version, files...)
	return Model{Name: name, About: about, License: license, Source: source, Files: files}
}

// Models returns all models that this package knows by name.
func Models() []Model {
	return []Model{
		photos("mobilenet", "photos, 3.5 million parameters, fast", "Apache-2.0", "timm/mobilenetv2_100.ra_in1k", "5afa12513b048c79b9147a5d210e9bdc50035481",
			14184144, "55ea4fb3a96010b933710ebf44fc965b070d5cd054d3f35e44f2d1320b4a714e", models.MobileNet, models.MobileNetTimmNames, models.MobileNetHead),
		photos("efficientnet", "photos, 5.3 million parameters, the most accurate", "Apache-2.0", "timm/efficientnet_b0.ra_in1k", "1b5383e5f79cc0f7fc067e372f8f26a5fa73f26a",
			21355344, "d569899762ea9b1384ee07f4af64805cf8caa1c55f9253ebb1080dc40e87a2cd", models.EfficientNet, models.EfficientNetNames, models.EfficientNetHead),
		photos("resnet18", "photos, 11.7 million parameters", "BSD-3-Clause", "timm/resnet18.tv_in1k", "bbd144b3e5565108aad885f145491d11bc6ce807",
			46807446, "694f673df6520a3158624e8a89af086f59923ee4cd7436fe5bc3bc71d295ad81", models.ResNet18, models.ResNet18Names, models.ResNet18Head),
		photos("resnet34", "photos, 21.8 million parameters", "BSD-3-Clause", "timm/resnet34.tv_in1k", "1b7b21cca82ff974d341713f777bf740c2db38c4",
			87278522, "0bb82595a564991a9d424708b33f5d843f5aaed7f6c0886ff10849ff97022235", models.ResNet34, models.ResNet34Names, models.ResNet34Head),
		photos("resnet50", "photos, 25.6 million parameters", "BSD-3-Clause", "timm/resnet50.tv_in1k", "78f3ecfdb38e06d9b8397f662e7ab8fee96026fa",
			102469840, "5d061a3c593d795bfe682d9b152bafbcf550579873492def3515b46db1189888", models.ResNet50, models.ResNet50Names, models.ResNet50Head),
		texts("minilm", "English texts, 22.7 million parameters", "Apache-2.0", "sentence-transformers/all-MiniLM-L6-v2", "1110a243fdf4706b3f48f1d95db1a4f5529b4d41",
			File{Name: "config.json", Size: 612, Hash: "git:72b987fd805cfa2b58c4c8c952b274a11bfd5a00"},
			File{Name: "tokenizer.json", Size: 466247, Hash: "git:cb202bfe2e3c98645018a6d12f182a434c9d3e02"},
			File{Name: "model.safetensors", Size: 90868376, Hash: "sha256:53aa51172d142c89d9012cce15ae4d6cc0ca6895895114379cacb4fab128d9db"}),
		texts("e5-small", "texts in about 100 languages, 118 million parameters", "MIT", "intfloat/multilingual-e5-small", "614241f622f53c4eeff9890bdc4f31cfecc418b3",
			File{Name: "config.json", Size: 655, Hash: "git:60a2a84020f1d74cc53ea9e8c4e91cf4af6c2b68"},
			File{Name: "tokenizer.json", Size: 17082730, Hash: "sha256:0b44a9d7b51c3c62626640cda0e2c2f70fdacdc25bbbd68038369d14ebdf4c39"},
			File{Name: "model.safetensors", Size: 470641600, Hash: "sha256:1a55775f53449dac10a2bcbc312469fac40b96d53198c407081a831f81c98477"}),
	}
}

// Find returns the model with a name.
func Find(name string) (Model, error) {
	var known []string
	for _, m := range Models() {
		if m.Name == name {
			return m, nil
		}
		known = append(known, m.Name)
	}
	return Model{}, fmt.Errorf("%w: %q, there are %s", ErrUnknown, name, strings.Join(known, ", "))
}

// Config sets where files are kept. The zero value of every field selects its default.
type Config struct {
	// Dir is the folder for all models. The default is gopher-deep in the folder of the
	// system for such files, see os.UserCacheDir.
	Dir string
	// Offline forbids downloads. Files that are already there are used.
	Offline bool
	// Client makes the requests. The default is http.DefaultClient.
	Client *http.Client
	// Progress receives a line about every download, for example os.Stderr.
	Progress io.Writer
}

// Fetch downloads the files that are missing and returns their folder. Files that are
// there are checked again. It works for models of your own, too:
//
//	dir, err := hub.Model{Name: "mine", Files: []hub.File{{Name: "a.safetensors", URL: url, Size: n, Hash: "sha256:…"}}}.Fetch(ctx, hub.Config{})
func (m Model) Fetch(ctx context.Context, cfg Config) (dir string, err error) {
	if cfg.Dir == "" {
		cache, err := os.UserCacheDir()
		if err != nil {
			return "", fmt.Errorf("hub: %w; set Config.Dir", err)
		}
		cfg.Dir = filepath.Join(cache, "gopher-deep")
	}
	if cfg.Client == nil {
		cfg.Client = http.DefaultClient
	}
	if len(m.Files) == 0 || !filepath.IsLocal(m.Name) {
		return "", fmt.Errorf("hub: %q has no files or no valid name", m.Name)
	}
	dir = filepath.Join(cfg.Dir, m.Name)
	for _, f := range m.Files {
		if !filepath.IsLocal(f.Name) || f.Size < 1 {
			return "", fmt.Errorf("hub: invalid file %q with %d bytes", f.Name, f.Size)
		}
		if err := f.fetch(ctx, filepath.Join(dir, f.Name), cfg); err != nil {
			return "", fmt.Errorf("%s of %s: %w", f.Name, m.Name, err)
		}
	}
	return dir, nil
}

// checker returns the hash of the file before its first byte, and the wanted result.
func (f File) checker() (hash.Hash, string, error) {
	kind, want, _ := strings.Cut(f.Hash, ":")
	switch {
	case kind == "sha256" && len(want) == 2*sha256.Size:
		return sha256.New(), want, nil
	case kind == "git" && len(want) == 2*sha1.Size:
		h := sha1.New() //nolint:gosec // see above
		_, _ = fmt.Fprintf(h, "blob %d\x00", f.Size)
		return h, want, nil
	}
	return nil, "", fmt.Errorf("hub: %q is not a checksum, which starts with sha256: or git: and has hexadecimal digits", f.Hash)
}

// present reports whether a file is there and right.
func (f File) present(path string) (bool, error) {
	sum, want, err := f.checker()
	if err != nil {
		return false, err
	}
	r, err := os.Open(path)
	if errors.Is(err, os.ErrNotExist) {
		return false, nil
	}
	if err != nil {
		return false, err
	}
	defer func() { _ = r.Close() }()
	if _, err := io.Copy(sum, r); err != nil {
		return false, err
	}
	return hex.EncodeToString(sum.Sum(nil)) == want, nil
}

const attempts = 4

// pause is the time before the second attempt; it doubles every time.
var pause = time.Second

func (f File) fetch(ctx context.Context, path string, cfg Config) error {
	if ok, err := f.present(path); ok || err != nil {
		return err
	}
	if cfg.Offline {
		return fmt.Errorf("%w: %s", ErrOffline, path)
	}
	if err := os.MkdirAll(filepath.Dir(path), 0o750); err != nil {
		return err
	}
	// Others see the file only when it is complete and right.
	tmp, err := os.CreateTemp(filepath.Dir(path), ".download-*")
	if err != nil {
		return err
	}
	defer func() { _ = tmp.Close(); _ = os.Remove(tmp.Name()) }()
	if cfg.Progress != nil {
		_, _ = fmt.Fprintf(cfg.Progress, "downloading %s (%.1f MB)\n", f.URL, float64(f.Size)/1e6)
	}
	sum, want, err := f.checker()
	if err != nil {
		return err
	}
	done, wait := int64(0), pause
	for try := 1; ; try++ {
		n, again, err := f.read(ctx, cfg.Client, io.MultiWriter(tmp, sum), done)
		if done += n; err == nil {
			break
		}
		if !again || try == attempts || ctx.Err() != nil {
			return fmt.Errorf("hub: %w", err)
		}
		select {
		case <-ctx.Done():
			return ctx.Err()
		case <-time.After(wait):
		}
		wait *= 2
	}
	if got := hex.EncodeToString(sum.Sum(nil)); got != want {
		return fmt.Errorf("%w: got %s, want %s", ErrHash, got, want)
	}
	if err := errors.Join(tmp.Sync(), tmp.Close()); err != nil {
		return err
	}
	return os.Rename(tmp.Name(), path)
}

// read writes the bytes of the file from done on to w. again tells whether another attempt
// can help.
func (f File) read(ctx context.Context, client *http.Client, w io.Writer, done int64) (n int64, again bool, err error) {
	req, err := http.NewRequestWithContext(ctx, http.MethodGet, f.URL, nil)
	if err != nil {
		return 0, false, err
	}
	if done > 0 {
		req.Header.Set("Range", fmt.Sprintf("bytes=%d-", done))
	}
	res, err := client.Do(req)
	if err != nil {
		return 0, true, err
	}
	defer func() { _ = res.Body.Close() }()
	switch {
	case res.StatusCode >= 500 || res.StatusCode == http.StatusTooManyRequests:
		return 0, true, fmt.Errorf("the server answers %s", res.Status)
	case done == 0 && res.StatusCode != http.StatusOK || done > 0 && res.StatusCode != http.StatusPartialContent && res.StatusCode != http.StatusOK:
		return 0, false, fmt.Errorf("the server answers %s", res.Status)
	}
	if done > 0 && res.StatusCode == http.StatusOK { // it does not know Range and starts again
		if _, err := io.CopyN(io.Discard, res.Body, done); err != nil {
			return 0, true, err
		}
	}
	n, err = io.Copy(w, io.LimitReader(res.Body, f.Size-done+1))
	switch {
	case err != nil:
		return n, true, err
	case done+n < f.Size:
		return n, true, io.ErrUnexpectedEOF
	case done+n > f.Size:
		return n, false, fmt.Errorf("%w: the file is larger than %d bytes", ErrHash, f.Size)
	}
	return n, false, nil
}

// PhotoConfig sets how Photos prepares a network.
type PhotoConfig struct {
	Config
	// Labels are the names of your own classes. The network gets a new last layer for
	// them, and only this one learns at first; see nn.Network.Unfreeze. Without Labels, the
	// network tells apart the 1,000 classes of ImageNet, such as "ant" or "teapot".
	Labels []string
	// Rand chooses the weights of the new layer. The default is a random seed.
	Rand *rand.Rand
}

// PhotoSize is the size of the photos that the networks of Photos expect.
func PhotoSize() data.ImageSize { return data.ImageSize{Width: 224, Height: 224, Crop: true} }

// Photos loads a network that has learned from 1.2 million photos to recognize things:
// "mobilenet", "efficientnet", "resnet18", "resnet34" or "resnet50". Its input are images of PhotoSize.
func Photos(ctx context.Context, name string, cfg PhotoConfig) (*nn.Network, error) {
	m, err := Find(name)
	if err != nil {
		return nil, err
	}
	return m.network(ctx, cfg)
}

func (m Model) network(ctx context.Context, cfg PhotoConfig) (*nn.Network, error) {
	if m.photos == nil {
		return nil, fmt.Errorf("hub: %s is not for photos", m.Name)
	}
	dir, err := m.Fetch(ctx, cfg.Config)
	if err != nil {
		return nil, err
	}
	own, labels := len(cfg.Labels) > 0, cfg.Labels
	if !own {
		if labels, err = readClasses(filepath.Join(dir, classes.Name)); err != nil {
			return nil, err
		}
	}
	n, err := nn.New(nn.Config{Input: PhotoSize().Shape(), Layers: m.photos(len(labels)), Labels: labels, Rand: cfg.Rand})
	if err != nil {
		return nil, err
	}
	missing, err := persist.LoadPretrained(filepath.Join(dir, m.Files[0].Name), n, m.names(!own))
	if err != nil {
		return nil, err
	}
	missing = slices.DeleteFunc(missing, func(p string) bool {
		return own && strings.HasPrefix(p, m.head+".")
	})
	if len(missing) > 0 {
		return nil, fmt.Errorf("hub: %s has no values for %v", m.Name, missing)
	}
	if !own {
		return n, nil
	}
	return n, errors.Join(n.Freeze(), n.Unfreeze(m.head))
}

// readClasses reads the names of the classes. Of several names for the same thing, it takes
// the first. If two classes have the same name, the second one gets its number as well.
func readClasses(path string) ([]string, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	var c struct {
		Labels map[int]string `json:"id2label"`
	}
	if err := json.Unmarshal(b, &c); err != nil {
		return nil, fmt.Errorf("hub: %s: %w", path, err)
	}
	labels, seen := make([]string, len(c.Labels)), map[string]bool{}
	for i := range labels {
		name, _, _ := strings.Cut(c.Labels[i], ",")
		if name == "" {
			return nil, fmt.Errorf("hub: %s: class %d has no name", path, i)
		}
		if seen[name] {
			name = fmt.Sprintf("%s (%d)", name, i)
		}
		seen[name] = true
		labels[i] = name
	}
	return labels, nil
}

// TextConfig sets how Texts prepares a network.
type TextConfig struct {
	Config
	// TextEncoderConfig sets the number of tokens and the layers for a task of your own.
	persist.TextEncoderConfig
}

// Texts loads a network that turns texts into rows of values, similar ones for a similar
// meaning, and the vocabulary for its tokens: "minilm" or "e5-small".
func Texts(ctx context.Context, name string, cfg TextConfig) (*nn.Network, *data.Vocabulary, error) {
	m, err := Find(name)
	if err != nil {
		return nil, nil, err
	}
	return m.encoder(ctx, cfg)
}

func (m Model) encoder(ctx context.Context, cfg TextConfig) (*nn.Network, *data.Vocabulary, error) {
	if m.photos != nil {
		return nil, nil, fmt.Errorf("hub: %s is not for texts", m.Name)
	}
	dir, err := m.Fetch(ctx, cfg.Config)
	if err != nil {
		return nil, nil, err
	}
	words, err := data.ReadTokenizer(filepath.Join(dir, "tokenizer.json"))
	if err != nil {
		return nil, nil, err
	}
	n, err := persist.LoadTextEncoder(dir, cfg.TextEncoderConfig)
	return n, words, err
}
