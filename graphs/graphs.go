// Package graphs learns from things and the links between them: molecules, social
// networks, streets, payments between accounts.
//
// Many small graphs become samples with Shape.Pack. For one large graph, NewNeighborhoods
// cuts out the surroundings of a node, so the size of the whole graph does not matter.
//
//	shape, err := graphs.ShapeOf(molecules)
//	x, err := shape.Pack(molecules)
//	set, err := data.Classification(x, classes)
//	net, err := nn.New(nn.Config{Input: shape.Input(), Layers: graphs.Classifier(2, 32, 3, shape)})
package graphs

import (
	"errors"
	"fmt"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

// ErrGraph is returned for graphs that contradict themselves.
var ErrGraph = errors.New("graphs: invalid graph")

// Graph is a number of nodes and the links between them.
type Graph struct {
	// Nodes holds the values that describe every node, equally many for all. If nothing
	// is known about them, use a single value, for example the number of links.
	Nodes [][]float32
	// Links holds pairs of numbers of nodes, counted from 0.
	Links [][2]int
	// About describes every link with a few values, for example its kind or strength. It
	// may be nil.
	About [][]float32
	// Directed links lead from the first node to the second, which reads the first.
	// Otherwise, both read each other.
	Directed bool
}

// check returns the number of values of a node and of a link.
func (g *Graph) check() (values, about int, err error) {
	if len(g.Nodes) == 0 || len(g.Nodes[0]) == 0 {
		return 0, 0, fmt.Errorf("%w: no nodes, or nodes without values", ErrGraph)
	}
	values = len(g.Nodes[0])
	for i, n := range g.Nodes {
		if len(n) != values {
			return 0, 0, fmt.Errorf("%w: node %d has %d values, node 0 has %d", ErrGraph, i, len(n), values)
		}
	}
	for i, l := range g.Links {
		if min(l[0], l[1]) < 0 || max(l[0], l[1]) >= len(g.Nodes) {
			return 0, 0, fmt.Errorf("%w: link %d connects %v of %d nodes", ErrGraph, i, l, len(g.Nodes))
		}
	}
	if g.About == nil {
		return values, 0, nil
	}
	if len(g.About) != len(g.Links) {
		return 0, 0, fmt.Errorf("%w: %d descriptions of %d links", ErrGraph, len(g.About), len(g.Links))
	}
	for i, a := range g.About {
		if len(a) != len(g.About[0]) {
			return 0, 0, fmt.Errorf("%w: link %d has %d values, link 0 has %d", ErrGraph, i, len(a), len(g.About[0]))
		}
	}
	if len(g.About) > 0 {
		about = len(g.About[0])
	}
	return values, about, nil
}

// readers stores for every node which nodes it reads, one after another. link holds
// the number of the link for each of them.
type readers struct {
	start []int
	from  []int32
	link  []int32
}

func (g *Graph) readers() readers {
	r := readers{start: make([]int, len(g.Nodes)+1)}
	each := func(f func(reader, from, link int)) {
		for i, l := range g.Links {
			f(l[1], l[0], i)
			if !g.Directed && l[0] != l[1] {
				f(l[0], l[1], i)
			}
		}
	}
	total := 0
	each(func(reader, _, _ int) { r.start[reader+1]++; total++ })
	for i := range g.Nodes {
		r.start[i+1] += r.start[i]
	}
	r.from, r.link = make([]int32, total), make([]int32, total)
	next := append([]int(nil), r.start...)
	each(func(reader, from, link int) {
		r.from[next[reader]], r.link[next[reader]] = int32(from), int32(link)
		next[reader]++
	})
	return r
}

// most returns the largest number of nodes that one node reads.
func (r readers) most() (n int) {
	for i := range len(r.start) - 1 {
		n = max(n, r.start[i+1]-r.start[i])
	}
	return n
}

// Shape is the size of samples with one graph each. It must be the same in training and
// for predictions.
type Shape struct {
	// Nodes is the largest number of nodes, Values the number of values of each.
	Nodes, Values int
	// Links is the largest number of links of a node, About the number of values of each.
	Links, About int
}

// Input returns the input shape for a network.
func (s Shape) Input() []int { return []int{s.Nodes, s.width()} }

func (s Shape) width() int { return s.Values + s.Links*(1+s.About) }

func (s Shape) check() error {
	if min(s.Nodes, s.Values, s.Links) < 1 || s.About < 0 {
		return fmt.Errorf("graphs: invalid shape %+v", s)
	}
	return nil
}

// ShapeOf returns the smallest shape that fits all graphs. Leave some room if later
// graphs can be larger. A few nodes with very many links make all samples large; a
// smaller number for Links leaves out some links of such nodes.
func ShapeOf(graphs []Graph) (Shape, error) {
	s := Shape{Links: 1}
	if len(graphs) == 0 {
		return s, errors.New("graphs: no graphs")
	}
	for i := range graphs {
		values, about, err := graphs[i].check()
		if err != nil {
			return s, fmt.Errorf("graph %d: %w", i, err)
		}
		if i > 0 && s.Values != values || about != 0 && s.About != 0 && s.About != about {
			return s, fmt.Errorf("%w: graph %d has %d values per node and %d per link, others %d and %d", ErrGraph, i, values, about, s.Values, s.About)
		}
		s.Values, s.About = values, max(s.About, about)
		s.Nodes, s.Links = max(s.Nodes, len(graphs[i].Nodes)), max(s.Links, graphs[i].readers().most())
	}
	return s, nil
}

// Pack returns one sample per graph, [graphs, nodes, ...], for the data sets of package
// data and for predictions. If a node has more links than fit, the first ones count.
func (s Shape) Pack(graphs []Graph) (*tensor.Tensor, error) {
	if err := s.check(); err != nil {
		return nil, err
	}
	x, err := tensor.New(append([]int{max(len(graphs), 1)}, s.Input()...)...)
	if err != nil {
		return nil, err
	}
	if len(graphs) == 0 {
		return nil, errors.New("graphs: no graphs")
	}
	width := s.width()
	for i := range graphs {
		g := &graphs[i]
		values, about, err := g.check()
		if err != nil {
			return nil, fmt.Errorf("graph %d: %w", i, err)
		}
		if values != s.Values || about != s.About && len(g.Links) > 0 || len(g.Nodes) > s.Nodes {
			return nil, fmt.Errorf("%w: graph %d with %d nodes of %d values and links of %d does not fit %+v", ErrGraph, i, len(g.Nodes), values, about, s)
		}
		sample, r := x.Data()[i*s.Nodes*width:(i+1)*s.Nodes*width], g.readers()
		for n := range s.Nodes {
			row := sample[n*width : (n+1)*width]
			if n >= len(g.Nodes) {
				row[s.Values] = -1
				continue
			}
			copy(row, g.Nodes[n])
			for k, at := 0, r.start[n]; at < r.start[n+1] && k < s.Links; k, at = k+1, at+1 {
				row[s.Values+k] = float32(r.from[at] + 1)
				if about > 0 {
					copy(row[s.Values+s.Links+k*about:], g.About[r.link[at]])
				}
			}
		}
	}
	return x, nil
}

// blocks returns the common part of all networks: every block lets the nodes read the
// ones that are linked to them.
func blocks(width, count int, opts ...nn.MessageOption) []nn.Layer {
	layers := []nn.Layer{nn.Dense(width)}
	for range count {
		layers = append(layers, nn.Residual(nn.LayerNorm(), nn.Message(2*width, opts...), nn.GELU(), nn.Dense(width)))
	}
	return append(layers, nn.LayerNorm())
}

// Classifier returns a network that assigns one of the classes to every graph; with one
// output and another loss, it predicts a value. width is the number of values per node
// inside, 16 to 128. After every block, a node knows about nodes that are one link
// further away; 2 to 5 blocks are common.
func Classifier(classes, width, count int, s Shape) []nn.Layer {
	layers := append(blocks(width, count, nn.SumLinks()), nn.Parallel(nn.MeanTokens(), nn.MeanSteps()))
	return []nn.Layer{nn.Linked(s.Links, s.About, layers...), nn.Dense(width), nn.GELU(), nn.Dense(classes)}
}

// Nodes returns a network that assigns one of the classes to the middle of every
// neighborhood, see NewNeighborhoods. It needs as many blocks as the neighborhoods have
// hops.
func Nodes(classes, width, count int, s Shape) []nn.Layer {
	return []nn.Layer{nn.Linked(s.Links, s.About, blocks(width, count)...), nn.Steps(0, 1), nn.Flatten(), nn.Dense(classes)}
}

// EveryNode returns a network that assigns one of the classes to every node of a graph,
// [nodes, classes]. The data needs one class per node and sample, and -1 for nodes that
// do not exist.
func EveryNode(classes, width, count int, s Shape) []nn.Layer {
	return []nn.Layer{nn.Linked(s.Links, s.About, append(blocks(width, count, nn.SumLinks()), nn.Dense(classes))...)}
}

// Pairs returns a network that tells whether two nodes belong together, for samples of
// Neighborhoods.Pairs. It has two outputs: no and yes.
func Pairs(width, count int, s Shape) []nn.Layer {
	node := []nn.Layer{nn.Linked(s.Links, s.About, blocks(width, count)...), nn.Steps(0, 1), nn.Flatten(), nn.Dense(width)}
	return []nn.Layer{nn.Twins(node...), nn.Parallel(nn.Dot(), nn.Sequential(nn.MeanSteps(), nn.Dense(width), nn.GELU())), nn.Dense(2)}
}
