package onnx

import (
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math/rand/v2"
	"os"
	"path/filepath"
	"slices"
	"strconv"
	"strings"

	"github.com/breskos/gopher-deep/nn"
)

// ErrUnsupported is returned for files with operators or settings that networks
// of package nn cannot compute. The message names them.
var ErrUnsupported = errors.New("not supported by gopher-deep")

// Config changes how Load and Read understand a file. The zero value fits most
// files with one input and one output.
type Config struct {
	// Inputs are the shapes of inputs without the samples, by name. They are
	// only needed if the file leaves a dimension open, such as the number of
	// tokens of a text or the size of images.
	Inputs map[string][]int
	// Fixed are inputs that always have the same value and are no longer inputs
	// of the network, such as "token_type_ids": 0.
	Fixed map[string]float64
	// Output is the name of the result. Any result in the file is possible, for
	// example to get the features before the last layer. The default is the first
	// output of the file.
	Output string
	// Labels are the names of the classes. The default are the labels in files
	// of this package. With labels, a softmax at the end is left out, because
	// Classify and Scores contain it.
	Labels []string
	// Head replaces the last layer that has weights, and everything after it, for
	// a task of your own. The new layers start with random weights.
	Head []nn.Layer
	// Rand chooses the weights of Head. The default is a random seed.
	Rand *rand.Rand
}

// Load reads a network from a file in the ONNX format, for example an export
// from PyTorch or TensorFlow. The network can do everything that one built with
// package nn can: predict, learn, be saved and be served.
//
// The first dimension of every input must be the samples. If there are several
// inputs, the network expects their values behind each other in one row, in the
// order of the file, as with nn.Inputs.
//
// Files can contain operators that no layer of this library knows. They are
// refused with ErrUnsupported; docs/onnx.md lists what works. Weights in extra
// files are read from the same folder.
func Load(path string, c Config) (*nn.Network, error) {
	b, err := os.ReadFile(path)
	if err != nil {
		return nil, err
	}
	return read(b, c, func(name string, offset, length int64) (content []byte, err error) {
		root, err := os.OpenRoot(filepath.Dir(path)) // never leaves the folder
		if err != nil {
			return nil, err
		}
		defer func() { err = errors.Join(err, root.Close()) }()
		f, err := root.Open(name)
		if err != nil {
			return nil, err
		}
		defer func() { err = errors.Join(err, f.Close()) }()
		info, err := f.Stat()
		if err != nil {
			return nil, err
		}
		if offset < 0 || length < 0 || offset > info.Size()-length {
			return nil, fmt.Errorf("%w: %s is too short", ErrFormat, name)
		}
		content = make([]byte, length)
		_, err = f.ReadAt(content, offset)
		if errors.Is(err, io.EOF) && length == 0 {
			err = nil
		}
		return content, err
	})
}

// Read is like Load for a file that is already open. It must contain all
// weights.
func Read(r io.Reader, c Config) (*nn.Network, error) {
	b, err := io.ReadAll(r)
	if err != nil {
		return nil, err
	}
	return read(b, c, nil)
}

func read(b []byte, c Config, load external) (*nn.Network, error) {
	n, err := translate(b, c, load)
	if err != nil {
		return nil, fmt.Errorf("onnx: %w", err)
	}
	return n, nil
}

func translate(b []byte, c Config, load external) (*nn.Network, error) {
	f, err := decodeFile(b, load)
	if err != nil {
		return nil, err
	}
	if len(c.Labels) == 0 && f.metadata["labels"] != "" && c.Head == nil && c.Output == "" {
		if err := json.Unmarshal([]byte(f.metadata["labels"]), &c.Labels); err != nil {
			return nil, fmt.Errorf("%w: labels: %w", ErrFormat, err)
		}
	}
	r := &importer{file: f, config: c, values: map[string]value{}, users: map[string][]int{}, done: map[int]bool{}}
	out, err := r.run()
	if err != nil {
		return nil, err
	}
	n, err := r.network(out)
	if err != nil {
		return nil, err
	}
	if t, err := strconv.ParseFloat(f.metadata["temperature"], 64); err == nil && c.Head == nil {
		if err := n.SetTemperature(t); err != nil {
			return nil, fmt.Errorf("%w: %w", ErrFormat, err)
		}
	}
	return n, nil
}

// loadOutside reads weights from another file.
func loadOutside(where map[string]string, load external, size int64) ([]byte, error) {
	if load == nil {
		return nil, errors.New("the values are in another file; use Load")
	}
	var offset int64
	if s := where["offset"]; s != "" {
		var err error
		if offset, err = strconv.ParseInt(s, 10, 64); err != nil {
			return nil, fmt.Errorf("%w: position %q", ErrFormat, s)
		}
	}
	if s := where["length"]; s != "" && s != strconv.FormatInt(size, 10) {
		return nil, fmt.Errorf("%w: %s bytes instead of %d", ErrFormat, s, size)
	}
	return load(where["location"], offset, size)
}

// value is a result in a file. The network stores the samples always as first
// dimension, whatever the position in the file.
type value struct {
	known *array // the values, if they do not depend on the input
	id    int    // the number of the value in the graph otherwise
	inner []int  // the shape without the samples
	at    int    // the position of the samples in the file, or -1 without
	kind  int    // kindFloat, kindInt64 or kindBool
	// whole is true for values that must turn out to be whole numbers, because
	// the file removes the fractions.
	whole  bool
	absent bool  // an optional input that is not used
	grid   *grid // the values stand for whole numbers with 8 bits
	// dyn is not zero for values that are multiplied by the scale of a
	// DynamicQuantizeLinear to the power power. zero marks its zero.
	dyn, power int
	zero       bool
}

// shape returns the shape in the file.
func (v value) shape() []int {
	if v.at < 0 {
		return slices.Clone(v.inner)
	}
	return slices.Insert(slices.Clone(v.inner), v.at, batch)
}

func constant(a *array) value {
	kind := kindFloat
	if a.whole {
		kind = kindInt64
	}
	return value{known: a, inner: a.shape, at: -1, kind: kind}
}

// importer translates the operators of a file into the nodes of a graph.
type importer struct {
	file    *file
	config  Config
	values  map[string]value
	users   map[string][]int // the operators that need a result
	done    map[int]bool     // operators that another one has included
	current int
	fixed   int // the number of samples in the file, or 0 if it is free
	folded  int // number of created constant values

	nodes  []nn.Node
	shapes [][]int                // of the values in the graph; number 0 is the input
	params []map[string][]float32 // the parameters of layers, for every node
}

// stored is the shape of a value in the graph, which needs a dimension.
func stored(inner []int) []int {
	if len(inner) == 0 {
		return []int{1}
	}
	return inner
}

func (r *importer) run() (value, error) {
	var none value
	target := r.config.Output
	if target == "" {
		if len(r.file.outputs) == 0 {
			return none, fmt.Errorf("%w: no output", ErrFormat)
		}
		target = r.file.outputs[0].name
	}
	needed := r.needed(target)
	if len(needed) == 0 && !slices.ContainsFunc(r.file.inputs, func(p port) bool { return p.name == target }) {
		return none, fmt.Errorf("there is no result %q", target)
	}
	if err := r.inputs(needed); err != nil {
		return none, err
	}
	for name, a := range r.file.weights {
		// Fractions with more than one value are weights, unless they only mark
		// something.
		a.trained = !a.whole && a.len() > 1 && !a.all(func(v float64) bool { return v == 0 || v == 1 || v >= 1e4 || v <= -1e4 })
		r.values[name] = constant(a)
	}
	for i, o := range r.file.nodes {
		if !needed[i] || r.done[i] {
			continue
		}
		r.current = i
		out, err := r.operator(o)
		if err != nil {
			name := ""
			if o.name != "" {
				name = " " + strconv.Quote(o.name)
			}
			return none, fmt.Errorf("operator %s%s: %w", o.op, name, err)
		}
		for k, v := range out {
			if k < len(o.out) {
				if _, ok := r.values[o.out[k]]; ok && o.out[k] != "" {
					return none, fmt.Errorf("%w: the result %q exists twice", ErrFormat, o.out[k])
				}
				r.values[o.out[k]] = v
			}
		}
	}
	out := r.values[target]
	if out.known != nil {
		return none, errors.New("the output does not depend on the input")
	}
	return out, nil
}

// needed finds the operators that the output depends on.
func (r *importer) needed(target string) map[int]bool {
	source := map[string]int{}
	for i, o := range r.file.nodes {
		for _, name := range o.out {
			source[name] = i
		}
	}
	needed := map[int]bool{}
	open := []string{target}
	for len(open) > 0 {
		name := open[len(open)-1]
		open = open[:len(open)-1]
		i, ok := source[name]
		if !ok || name == "" || needed[i] {
			continue
		}
		needed[i] = true
		open = append(open, r.file.nodes[i].in...)
	}
	for i, o := range r.file.nodes {
		if !needed[i] {
			continue
		}
		for _, name := range o.in {
			if name == "" {
				continue // an optional input that is not used
			}
			r.users[name] = append(r.users[name], i)
		}
	}
	r.users[target] = append(r.users[target], -1)
	return needed
}

// inputs creates the inputs of the network.
func (r *importer) inputs(needed map[int]bool) error {
	for name := range r.config.Inputs {
		if !slices.ContainsFunc(r.file.inputs, func(p port) bool { return p.name == name }) {
			return fmt.Errorf("there is no input %q", name)
		}
	}
	var used []port
	for _, p := range r.file.inputs {
		if len(r.users[p.name]) == 0 {
			continue
		}
		inner, given := r.config.Inputs[p.name]
		if !given {
			if !p.known || len(p.shape) == 0 {
				return fmt.Errorf("the file has no shape for the input %q; set Config.Inputs", p.name)
			}
			inner = p.shape[1:]
		}
		if len(p.shape) > 0 && p.shape[0] > 0 {
			r.fixed = p.shape[0]
		}
		if slices.ContainsFunc(inner, func(d int) bool { return d < 1 }) {
			return fmt.Errorf("the shape %v of the input %q has an open dimension; set Config.Inputs", inner, p.name)
		}
		if n, err := count(inner); err != nil || n > maxFolded {
			return fmt.Errorf("the shape %v of the input %q is too large", inner, p.name)
		}
		p.shape = inner
		v := value{inner: inner, kind: kindFloat}
		switch p.kind {
		case kindFloat, kindHalf, kindDouble, kindBrain, 0:
		case kindBool:
			v.kind = kindBool
		case kindUint8, kindInt8, kindInt32, kindInt64:
			v.kind = kindInt64
		default:
			return fmt.Errorf("input %q: %w", p.name, unsupported("the type %d", p.kind))
		}
		if fixed, ok := r.config.Fixed[p.name]; ok {
			v.known = newArray(v.kind != kindFloat, inner)
			for i := range v.known.len() {
				v.known.set(i, fixed)
			}
			r.values[p.name] = v
			continue
		}
		r.values[p.name] = v
		used = append(used, p)
	}
	for name := range r.config.Fixed {
		if !slices.ContainsFunc(r.file.inputs, func(p port) bool { return p.name == name }) {
			return fmt.Errorf("there is no input %q", name)
		}
	}
	switch len(used) {
	case 0:
		return errors.New("the output does not depend on an input")
	case 1:
		r.shapes = [][]int{stored(used[0].shape)}
		return nil
	}
	total := 0
	for _, p := range used {
		total += product(p.shape)
	}
	row := value{inner: []int{total}, kind: kindFloat}
	r.shapes = [][]int{row.inner}
	at := 0
	for _, p := range used {
		n := product(p.shape)
		v := r.slice(row, 0, at, at+n)
		at += n
		v = r.reshape(v, p.shape)
		v.kind = r.values[p.name].kind
		r.values[p.name] = v
	}
	return nil
}

// emit adds a node and returns its result, with the samples where v has them.
func (r *importer) emit(op string, out []int, dims []int, args []float64, in ...value) value {
	n := nn.Node{Op: op, Dims: slices.Clone(dims), Args: args}
	at := -1
	for _, v := range in {
		n.In = append(n.In, r.use(v))
		at = max(at, v.at)
	}
	return r.add(n, out, at)
}

func (r *importer) add(n nn.Node, out []int, at int) value {
	r.nodes = append(r.nodes, n)
	r.params = append(r.params, nil)
	r.shapes = append(r.shapes, stored(out))
	return value{id: len(r.nodes), inner: slices.Clone(out), at: at, kind: kindFloat}
}

// use returns the number of a value in the graph.
func (r *importer) use(v value) int {
	if v.known == nil {
		return v.id
	}
	op := "constant"
	if v.known.trained {
		op = "parameter"
	}
	return r.add(nn.Node{Op: op, Dims: slices.Clone(stored(v.known.shape)), Values: v.known.float32s()}, v.known.shape, -1).id
}

// layer adds a layer with its parameters.
func (r *importer) layer(l nn.Layer, x value, out []int, params map[string][]float32) value {
	y := r.emit("layer", out, nil, nil, x)
	r.nodes[y.id-1].Layer = l
	r.params[y.id-1] = params
	return y
}

// network turns the graph into layers. Where only one value is needed for
// everything that follows, a new layer begins, so that most networks become a
// simple list whose parts can be frozen and replaced.
func (r *importer) network(out value) (*nn.Network, error) {
	last := out.id
	if len(r.config.Labels) > 0 && last > 0 && r.nodes[last-1].Op == "softmax" {
		last = r.nodes[last-1].In[0]
	}
	if last == 0 {
		return nil, errors.New("the file has no operators")
	}
	last = r.compact(last)

	// reach[i] is the first value that node i or a later one needs.
	reach := make([]int, last+1)
	first := last
	for i := last; i > 0; i-- {
		reach[i] = first
		for _, from := range r.nodes[i-1].In {
			first = min(first, from)
		}
	}
	var layers []nn.Layer
	var trained []bool
	params := map[string][]float32{}
	start := 0
	for i := 1; i <= last; i++ {
		if reach[i] < i || r.nodes[i-1].Op == "constant" || r.nodes[i-1].Op == "parameter" {
			continue
		}
		path := strconv.Itoa(len(layers)) + "."
		l := nn.Layer(nil)
		if i == start+1 {
			l = plain(r.nodes[i-1], r.shapes[start])
		}
		has := false
		if l == nil {
			var part []nn.Node
			for k := start; k < i; k++ {
				n := r.nodes[k]
				n.In = slices.Clone(n.In)
				for j := range n.In {
					n.In[j] -= start
				}
				part = append(part, n)
				has = has || n.Op == "parameter" || len(r.params[k]) > 0
				for name, v := range r.params[k] {
					params[path+strconv.Itoa(k-start+1)+"."+name] = v
				}
			}
			l = nn.Graph(part...)
		} else {
			has = len(r.params[i-1]) > 0
			for name, v := range r.params[i-1] {
				params[path+name] = v
			}
		}
		layers, trained = append(layers, l), append(trained, has)
		start = i
	}
	if r.config.Head != nil {
		at := len(trained) - 1
		for at >= 0 && !trained[at] {
			at--
		}
		if at < 0 {
			return nil, errors.New("there is no layer with weights that Head could replace")
		}
		layers = append(layers[:at], r.config.Head...)
		for name := range params {
			if k, _ := strconv.Atoi(name[:strings.Index(name, ".")]); k >= at {
				delete(params, name)
			}
		}
	}
	n, err := nn.New(nn.Config{Input: r.shapes[0], Layers: layers, Labels: r.config.Labels, Rand: r.config.Rand})
	if err != nil {
		return nil, err
	}
	for _, p := range n.Params() {
		if v, ok := params[p.Name]; ok {
			if len(v) != p.Value.Len() {
				return nil, fmt.Errorf("%w: %d values for %s %v", ErrFormat, len(v), p.Name, p.Value.Shape())
			}
			copy(p.Value.Data(), v)
			delete(params, p.Name)
		}
	}
	if len(params) > 0 {
		return nil, fmt.Errorf("%w: %d weights belong nowhere", ErrFormat, len(params))
	}
	return n, nil
}

// compact removes nodes whose results nobody needs and returns the new number
// of the last one.
func (r *importer) compact(last int) int {
	needed := make([]bool, last+1)
	needed[last] = true
	for i := last; i > 0; i-- {
		if needed[i] {
			for _, from := range r.nodes[i-1].In {
				needed[from] = true
			}
		}
	}
	number := make([]int, last+1)
	n := 0
	for i := 1; i <= last; i++ {
		if !needed[i] {
			continue
		}
		node := r.nodes[i-1]
		for k := range node.In {
			node.In[k] = number[node.In[k]]
		}
		r.nodes[n], r.params[n], r.shapes[n+1] = node, r.params[i-1], r.shapes[i]
		n++
		number[i] = n
	}
	r.nodes = r.nodes[:n]
	return n
}

// plain returns the layer of package nn that does the same as a node, or nil.
func plain(n nn.Node, in []int) nn.Layer {
	switch n.Op {
	case "layer":
		return n.Layer
	case "relu":
		return nn.ReLU()
	case "sigmoid":
		return nn.Sigmoid()
	case "tanh":
		return nn.Tanh()
	case "gelu":
		return nn.GELU()
	case "softplus":
		return nn.Softplus()
	case "mish":
		return nn.Mish()
	case "hardswish":
		return nn.HardSwish()
	case "clamp":
		if n.Args[0] == 0 && n.Args[1] == 6 {
			return nn.ReLU6()
		}
	case "reshape":
		if len(n.Dims) == 1 {
			return nn.Flatten()
		}
		return nn.Reshape(n.Dims...)
	case "mean":
		if len(n.Args) == 0 && (len(in) == 3 && slices.Equal(n.Dims, []int{1, 2}) || len(in) == 4 && slices.Equal(n.Dims, []int{1, 2, 3})) {
			return nn.GlobalAvgPool()
		}
		if len(n.Args) == 0 && len(in) == 2 && slices.Equal(n.Dims, []int{0}) {
			return nn.MeanSteps()
		}
	case "max":
		if len(n.Args) == 0 && len(in) == 2 && slices.Equal(n.Dims, []int{0}) {
			return nn.MaxSteps()
		}
	}
	return nil
}
