package nn

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"strings"

	"github.com/breskos/gopher-deep/grad"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrCustomLayer is returned by Architecture for networks with layers that are
// not part of this package.
var ErrCustomLayer = errors.New("nn: custom layers have no saved architecture")

// spec describes a built-in layer in saved files. Only the fields that a layer
// uses are written.
type spec struct {
	Type      string    `json:"type"`
	Size      int       `json:"size,omitempty"`
	Entries   int       `json:"entries,omitempty"`
	Heads     int       `json:"heads,omitempty"`
	Causal    bool      `json:"causal,omitempty"`
	OverSteps bool      `json:"over_steps,omitempty"`
	Rate      float64   `json:"rate,omitempty"`
	Kernel    int       `json:"kernel,omitempty"`
	Stride    int       `json:"stride,omitempty"`
	Pad       int       `json:"pad,omitempty"`
	NoBias    bool      `json:"no_bias,omitempty"`
	Mean      []float32 `json:"mean,omitempty"`
	Deviation []float32 `json:"deviation,omitempty"`
	Layers    []spec    `json:"layers,omitempty"`

	Groups        int   `json:"groups,omitempty"`
	Bidirectional bool  `json:"bidirectional,omitempty"`
	Padding       bool  `json:"padding,omitempty"`
	Rotary        bool  `json:"rotary,omitempty"`
	From          int   `json:"from,omitempty"`
	To            int   `json:"to,omitempty"`
	Shape         []int `json:"shape,omitempty"`

	Nodes   []nodeSpec `json:"nodes,omitempty"`
	Epsilon float64    `json:"epsilon,omitempty"`

	Dilation int  `json:"dilation,omitempty"`
	Flat     bool `json:"flat,omitempty"`
	Gather   int  `json:"gather,omitempty"`
	KeyHeads int  `json:"key_heads,omitempty"`
}

// specifier is implemented by all built-in layers.
type specifier interface{ spec() spec }

// layerName returns the name of a layer for messages.
func layerName(l Layer) string {
	if s, ok := l.(specifier); ok {
		return s.spec().Type
	}
	return strings.TrimPrefix(fmt.Sprintf("%T", l), "*")
}

func specsOf(layers []Layer) []spec {
	out := make([]spec, len(layers))
	for i, l := range layers {
		if s, ok := l.(specifier); ok {
			out[i] = s.spec()
		}
	}
	return out
}

// complete reports whether every layer is a built-in one.
func complete(specs []spec) bool {
	for _, s := range specs {
		if s.Type == "" || !complete(s.Layers) {
			return false
		}
	}
	return true
}

// maxDepth limits nested blocks in saved files.
const maxDepth = 32

func layersFrom(specs []spec, depth int) ([]Layer, error) {
	if depth > maxDepth {
		return nil, errors.New("nn: layers are nested too deeply")
	}
	out := make([]Layer, len(specs))
	for i, s := range specs {
		var inner []Layer
		if s.Type != "inputs" && s.Type != "towers" && s.Type != "conditional" {
			var err error
			if inner, err = layersFrom(s.Layers, depth+1); err != nil {
				return nil, err
			}
		}
		switch s.Type {
		case "dense":
			out[i] = Dense(s.Size)
		case "relu":
			out[i] = ReLU()
		case "sigmoid":
			out[i] = Sigmoid()
		case "tanh":
			out[i] = Tanh()
		case "dropout":
			out[i] = Dropout(s.Rate)
		case "flatten":
			out[i] = Flatten()
		case "conv", "conv1d":
			opts := []ConvOption{Stride(s.Stride)}
			if s.Causal {
				opts = append(opts, PastOnly())
			} else {
				opts = append(opts, Padding(s.Pad))
			}
			if s.Dilation != 0 {
				opts = append(opts, Dilation(s.Dilation))
			}
			if s.NoBias {
				opts = append(opts, NoBias())
			}
			if s.Groups != 0 {
				opts = append(opts, Groups(s.Groups))
			}
			if s.Flat {
				opts = append(opts, Flat())
			}
			if s.Type == "conv1d" {
				out[i] = Conv1D(s.Size, s.Kernel, opts...)
			} else {
				out[i] = Conv(s.Size, s.Kernel, opts...)
			}
		case "maxpool", "avgpool":
			opts := []ConvOption{Padding(s.Pad)}
			if s.Stride != 0 {
				opts = append(opts, Stride(s.Stride))
			}
			if s.Flat {
				opts = append(opts, Flat())
			}
			if s.Type == "maxpool" {
				out[i] = MaxPool(s.Size, opts...)
			} else {
				out[i] = AvgPool(s.Size, opts...)
			}
		case "globalavgpool":
			out[i] = GlobalAvgPool()
		case "normalize":
			out[i] = Normalize(s.Mean, s.Deviation)
		case "batchnorm":
			out[i] = &batchNorm{steps: s.OverSteps}
		case "embedding":
			out[i] = &embedding{entries: s.Entries, size: s.Size, padding: s.Padding, pad: s.Pad}
		case "gru", "lstm":
			out[i] = &recurrent{lstm: s.Type == "lstm", hidden: s.Size, both: s.Bidirectional}
		case "attention", "crossattention":
			out[i] = &attention{
				heads: s.Heads, causal: s.Causal, ignorePadding: s.Padding, rotary: s.Rotary,
				cross: s.Type == "crossattention", source: s.To, keyHeads: s.KeyHeads, shared: s.KeyHeads != 0,
			}
		case "steps":
			out[i] = Steps(s.From, s.To)
		case "part":
			out[i] = Part(s.From, s.To, inner...)
		case "groupnorm":
			out[i] = GroupNorm(s.Groups)
		case "upsample":
			out[i] = Upsample(s.Size)
		case "convtranspose":
			opts := []ConvOption{Stride(s.Stride), Padding(s.Pad)}
			if s.NoBias {
				opts = append(opts, NoBias())
			}
			if s.Flat {
				opts = append(opts, Flat())
			}
			out[i] = ConvTranspose(s.Size, s.Kernel, opts...)
		case "leakyrelu":
			out[i] = LeakyReLU(s.Rate)
		case "relu6":
			out[i] = ReLU6()
		case "channelslast":
			out[i] = ChannelsLast()
		case "variational":
			out[i] = Variational()
		case "pixelsteps":
			out[i] = PixelSteps()
		case "silu":
			out[i] = SiLU()
		case "softplus":
			out[i] = Softplus()
		case "mish":
			out[i] = Mish()
		case "hardswish":
			out[i] = HardSwish()
		case "prelu":
			out[i] = PReLU()
		case "meantokens":
			out[i] = MeanTokens()
		case "reshape":
			out[i] = Reshape(s.Shape...)
		case "parallel":
			out[i] = Parallel(inner...)
		case "skip":
			out[i] = Skip(inner...)
		case "linked":
			out[i] = Linked(s.Entries, s.Size, inner...)
		case "message":
			out[i] = &message{size: s.Size, how: grad.Gathering(s.Gather)}
		case "linkattention":
			out[i] = LinkAttention(s.Heads)
		case "modulate":
			out[i] = Modulate()
		case "inputs", "towers", "conditional":
			inputs := make([]Input, len(s.Layers))
			for k, l := range s.Layers {
				if l.Type != "input" {
					return nil, fmt.Errorf("nn: unknown input type %q", l.Type)
				}
				layers, err := layersFrom(l.Layers, depth+1)
				if err != nil {
					return nil, err
				}
				inputs[k] = Input{Shape: l.Shape, Layers: layers}
			}
			switch s.Type {
			case "conditional":
				if len(inputs) != 2 {
					return nil, fmt.Errorf("nn: conditional needs 2 inputs, not %d", len(inputs))
				}
				out[i] = Conditional(inputs[0], inputs[1])
			case "towers":
				out[i] = Towers(inputs...)
			default:
				out[i] = Inputs(inputs...)
			}
		case "twins":
			out[i] = Twins(inner...)
		case "recompute":
			out[i] = Recompute(inner...)
		case "unitlength":
			out[i] = UnitLength()
		case "dot":
			out[i] = Dot()
		case "graph":
			g, err := graphFrom(s.Nodes, inner)
			if err != nil {
				return nil, err
			}
			out[i] = g
		case "layernorm":
			out[i] = LayerNorm(Epsilon(s.Epsilon))
		case "rmsnorm":
			out[i] = RMSNorm()
		case "swiglu":
			out[i] = SwiGLU(s.Size)
		case "positions":
			out[i] = Positions()
		case "gelu":
			out[i] = GELU()
		case "laststep":
			out[i] = LastStep()
		case "meansteps":
			out[i] = MeanSteps()
		case "maxsteps":
			out[i] = MaxSteps()
		case "residual":
			out[i] = Residual(inner...)
		case "sequential":
			out[i] = Sequential(inner...)
		default:
			return nil, fmt.Errorf("nn: unknown layer type %q", s.Type)
		}
	}
	return out, nil
}

type architecture struct {
	Input  []int    `json:"input"`
	Layers []spec   `json:"layers"`
	Labels []string `json:"labels,omitempty"`

	Temperature float64 `json:"temperature,omitempty"`
}

// Architecture returns the layers, input shape and labels as JSON, without the
// parameters. It fails with ErrCustomLayer if the network contains layers that
// are not part of this package, and with ErrLoRA before MergeLoRA.
func (n *Network) Architecture() ([]byte, error) {
	if n.adapted() {
		return nil, ErrLoRA
	}
	specs := specsOf(n.body.layers)
	if !complete(specs) {
		return nil, ErrCustomLayer
	}
	return json.Marshal(architecture{Input: n.input, Layers: specs, Labels: n.labels, Temperature: n.temperature})
}

// Source returns the saved values of a parameter with the given name and
// shape. The network takes over the slice.
type Source func(name string, shape []int) ([]float32, error)

// Restore creates a network from the JSON written by Architecture. It asks
// source for the values of every parameter before it reserves memory for them,
// so a damaged file cannot make it allocate more than the file contains.
func Restore(data []byte, source Source) (*Network, error) {
	var a architecture
	// Ignoring settings of newer versions would give wrong predictions.
	dec := json.NewDecoder(bytes.NewReader(data))
	dec.DisallowUnknownFields()
	if err := dec.Decode(&a); err != nil {
		return nil, fmt.Errorf("nn: architecture: %w", err)
	}
	if _, err := tensor.Size(a.Input); err != nil || len(a.Input) == 0 {
		return nil, fmt.Errorf("nn: invalid input shape %v", a.Input)
	}
	layers, err := layersFrom(a.Layers, 0)
	if err != nil {
		return nil, err
	}
	n, err := build(Config{Input: a.Input, Layers: layers, Labels: a.Labels}, &Builder{source: source})
	if err != nil || a.Temperature == 0 {
		return n, err
	}
	return n, n.SetTemperature(a.Temperature)
}
