package persist

import (
	"encoding/json"
	"errors"
	"fmt"
	"io/fs"
	"math/rand/v2"
	"os"
	"path/filepath"

	"github.com/breskos/gopher-deep/internal/safetensors"
	"github.com/breskos/gopher-deep/nn"
)

// TextEncoderConfig changes what LoadTextEncoder builds. The zero value of every
// field selects its default.
type TextEncoderConfig struct {
	// Steps is the number of tokens the network reads. Longer texts lose their
	// end. Fewer are faster. The default is 128 or what the model allows.
	Steps int
	// Head are layers after the encoder, for a task of your own. They get one row
	// of values per text and start with random weights.
	Head []nn.Layer
	// Labels are the names of the classes that Head distinguishes.
	Labels []string
	// Dropout is the share of values that is dropped in training. The default
	// is 0.1; a negative value turns it off.
	Dropout float64
	// Rand chooses the weights of Head. The default is a random seed.
	Rand *rand.Rand
}

// encoderConfig is the config.json of a model from the Hugging Face hub.
type encoderConfig struct {
	Type      string  `json:"model_type"`
	Entries   int     `json:"vocab_size"`
	Width     int     `json:"hidden_size"`
	Hidden    int     `json:"intermediate_size"`
	Blocks    int     `json:"num_hidden_layers"`
	Heads     int     `json:"num_attention_heads"`
	Positions int     `json:"max_position_embeddings"`
	Epsilon   float64 `json:"layer_norm_eps"`
	Act       string  `json:"hidden_act"`
	Padding   int     `json:"pad_token_id"`
	Relative  string  `json:"position_embedding_type"`
}

// LoadTextEncoder reads a pretrained text encoder from a folder of the Hugging
// Face hub with the files config.json and model.safetensors. It knows the
// architectures BERT, RoBERTa and XLM-RoBERTa, on which most models for the
// similarity and classification of texts are based.
//
// The network turns the tokens of a text into one row of values: the mean of all
// tokens that are not padding or, if the folder says so in
// 1_Pooling/config.json, the values of the first token. Texts with a similar
// meaning get similar rows. data.ReadTokenizer reads the vocabularies of BERT and
// RoBERTa.
// Everything that such models do afterwards, for example a normalization to
// length 1, is up to you.
//
//	net, err := persist.LoadTextEncoder("minilm", persist.TextEncoderConfig{
//		Head: []nn.Layer{nn.Dense(2)}, Labels: []string{"bad", "good"},
//	})
//
// Freeze the first layers to train only the new ones, see nn.Network.Freeze.
func LoadTextEncoder(dir string, cfg TextEncoderConfig) (*nn.Network, error) {
	n, err := loadTextEncoder(dir, cfg)
	if err != nil {
		return nil, fmt.Errorf("persist: text encoder %s: %w", dir, err)
	}
	return n, nil
}

func loadTextEncoder(dir string, cfg TextEncoderConfig) (n *nn.Network, err error) {
	c := encoderConfig{Epsilon: 1e-12, Act: "gelu"}
	if err := readJSON(filepath.Join(dir, "config.json"), &c); err != nil {
		return nil, err
	}
	if err := c.findPadding(dir); err != nil {
		return nil, err
	}
	first := 0 // position of the first token
	switch c.Type {
	case "bert":
	case "roberta", "xlm-roberta", "camembert":
		first = c.Padding + 1
	default:
		return nil, fmt.Errorf("the architecture %q is not supported", c.Type)
	}
	if c.Act != "gelu" && c.Act != "relu" || c.Relative != "" && c.Relative != "absolute" {
		return nil, fmt.Errorf("the activation %q or the positions %q are not supported", c.Act, c.Relative)
	}
	const largest = 1 << 24
	for _, v := range []int{c.Entries, c.Width, c.Hidden, c.Blocks, c.Heads, c.Positions - first} {
		if v < 1 || v > largest {
			return nil, errors.New("config.json has no valid sizes")
		}
	}
	if c.Blocks > 1000 || first < 0 {
		return nil, errors.New("config.json has no valid sizes")
	}
	if cfg.Steps == 0 {
		cfg.Steps = min(128, c.Positions-first)
	}
	if cfg.Steps < 1 || cfg.Steps > c.Positions-first {
		return nil, fmt.Errorf("the model reads 1 to %d tokens, not %d", c.Positions-first, cfg.Steps)
	}
	var pooling struct {
		First bool `json:"pooling_mode_cls_token"`
		Mean  bool `json:"pooling_mode_mean_tokens"`
		Max   bool `json:"pooling_mode_max_tokens"`
	}
	pooling.Mean = true
	if err := readJSON(filepath.Join(dir, "1_Pooling", "config.json"), &pooling); err != nil && !errors.Is(err, fs.ErrNotExist) {
		return nil, err
	}
	if pooling.Max || pooling.First == pooling.Mean {
		return nil, errors.New("only the mean of all tokens or the first one is supported as result")
	}
	f, err := safetensors.Open(filepath.Join(dir, "model.safetensors"))
	if err != nil {
		return nil, err
	}
	defer func() { err = errors.Join(err, f.Close()) }()

	layers, names := c.layers(cfg)
	if pooling.First {
		layers = append(layers, nn.Steps(0, 1), nn.Flatten())
	} else {
		layers = append(layers, nn.MeanTokens())
	}
	if n, err = nn.New(nn.Config{Input: []int{cfg.Steps}, Layers: append(layers, cfg.Head...), Labels: cfg.Labels, Rand: cfg.Rand}); err != nil {
		return nil, err
	}
	prefix := ""
	for _, p := range []string{"bert.", "roberta."} {
		if _, ok := f.Tensor(p + "embeddings.word_embeddings.weight"); ok {
			prefix = p
		}
	}
	for _, p := range n.Params() {
		name, ok := names[p.Name]
		if !ok {
			continue // part of the head
		}
		if p.Name == "1.weight" {
			err = c.positions(f, prefix+"embeddings.", first, cfg.Steps, p.Value.Data())
		} else {
			var v []float32
			if v, err = values(f, prefix+name, p.Value.Shape()); err == nil {
				copy(p.Value.Data(), v)
			}
		}
		if err != nil {
			return nil, fmt.Errorf("%w: %s: %w", ErrMismatch, name, err)
		}
	}
	return n, nil
}

// findPadding looks for the token that fills up short texts. The tokenizer knows
// it better than config.json, which contains a wrong number for some models.
func (c *encoderConfig) findPadding(dir string) error {
	var tokenizer struct {
		Added []struct {
			ID      int    `json:"id"`
			Content string `json:"content"`
		} `json:"added_tokens"`
	}
	err := readJSON(filepath.Join(dir, "tokenizer.json"), &tokenizer)
	if errors.Is(err, fs.ErrNotExist) {
		return nil
	}
	for _, t := range tokenizer.Added {
		if t.Content == "[PAD]" || t.Content == "<pad>" {
			c.Padding = t.ID
		}
	}
	return err
}

func readJSON(path string, v any) error {
	b, err := os.ReadFile(path)
	if err != nil {
		return err
	}
	if err := json.Unmarshal(b, v); err != nil {
		return fmt.Errorf("%s: %w", filepath.Base(path), err)
	}
	return nil
}

// layers returns the layers and the names of their parameters in the file.
func (c encoderConfig) layers(cfg TextEncoderConfig) ([]nn.Layer, map[string]string) {
	rate := cfg.Dropout
	if rate == 0 {
		rate = 0.1
	}
	drop := func() nn.Layer { return nn.Dropout(max(rate, 0)) }
	norm := func() nn.Layer { return nn.LayerNorm(nn.Epsilon(c.Epsilon)) }
	activation := nn.GELU
	if c.Act == "relu" {
		activation = nn.ReLU
	}
	names := map[string]string{"0.weight": "embeddings.word_embeddings.weight", "1.weight": "embeddings.position_embeddings.weight"}
	add := func(ours, theirs, weight, bias string) {
		names[ours+"."+weight], names[ours+"."+bias] = theirs+".weight", theirs+".bias"
	}
	add("2", "embeddings.LayerNorm", "gain", "shift")
	layers := []nn.Layer{nn.Embedding(c.Entries, c.Width, nn.MarkPadding(c.Padding)), nn.Positions(), norm(), drop()}
	for i := range c.Blocks {
		at, theirs := len(layers), fmt.Sprintf("encoder.layer.%d.", i)
		for _, part := range []string{"query", "key", "value"} {
			add(fmt.Sprintf("%d.body.0.%s", at, part), theirs+"attention.self."+part, "weight", "bias")
		}
		add(fmt.Sprintf("%d.body.0.output", at), theirs+"attention.output.dense", "weight", "bias")
		add(fmt.Sprint(at+1), theirs+"attention.output.LayerNorm", "gain", "shift")
		add(fmt.Sprintf("%d.body.0", at+2), theirs+"intermediate.dense", "weight", "bias")
		add(fmt.Sprintf("%d.body.2", at+2), theirs+"output.dense", "weight", "bias")
		add(fmt.Sprint(at+3), theirs+"output.LayerNorm", "gain", "shift")
		layers = append(layers,
			nn.Residual(nn.Attention(c.Heads, nn.IgnorePadding()), drop()), norm(),
			nn.Residual(nn.Dense(c.Hidden), activation(), nn.Dense(c.Width), drop()), norm())
	}
	return layers, names
}

// positions reads the rows for the tokens. All of them belong to the first kind
// of text; its row, which some models have, is added.
func (c encoderConfig) positions(f *safetensors.File, prefix string, first, steps int, dst []float32) error {
	table, shape, err := f.Float32(prefix + "position_embeddings.weight")
	if err != nil {
		return err
	}
	if len(shape) != 2 || shape[0] < first+steps || shape[1] != c.Width {
		return fmt.Errorf("shape %v", shape)
	}
	copy(dst, table[first*c.Width:])
	name := prefix + "token_type_embeddings.weight"
	if _, ok := f.Tensor(name); !ok {
		return nil
	}
	kinds, shape, err := f.Float32(name)
	if err != nil {
		return err
	}
	if len(shape) != 2 || shape[0] < 1 || shape[1] != c.Width {
		return fmt.Errorf("shape %v of the kinds of texts", shape)
	}
	for i := range dst {
		dst[i] += kinds[i%c.Width]
	}
	return nil
}
