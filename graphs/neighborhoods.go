package graphs

import (
	"cmp"
	"errors"
	"fmt"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/tensor"
)

// NeighborhoodConfig sets how much of a large graph belongs to a sample.
type NeighborhoodConfig struct {
	// Hops is the number of links between the middle and the farthest nodes. Default 2.
	Hops int
	// Links is the largest number of links of a node that count. Default 8.
	Links int
	// Nodes is the largest number of nodes of a sample. Default 64.
	Nodes int
	// Rand chooses other links every time if a node has more than Links, which helps in
	// training. Nil always chooses the same ones; use that for tests and predictions. Data
	// sets with Rand must not be read by several goroutines at once.
	Rand *rand.Rand
}

// Neighborhoods cuts samples out of one large graph.
type Neighborhoods struct {
	g     *Graph
	r     readers
	cfg   NeighborhoodConfig
	shape Shape
}

// NewNeighborhoods prepares a graph for samples of single nodes or pairs of nodes. The
// graph must not change afterwards.
func NewNeighborhoods(g *Graph, cfg NeighborhoodConfig) (*Neighborhoods, error) {
	if g == nil {
		return nil, fmt.Errorf("%w: nil", ErrGraph)
	}
	values, about, err := g.check()
	if err != nil {
		return nil, err
	}
	cfg.Hops, cfg.Links, cfg.Nodes = cmp.Or(cfg.Hops, 2), cmp.Or(cfg.Links, 8), cmp.Or(cfg.Nodes, 64)
	h := &Neighborhoods{g: g, r: g.readers(), cfg: cfg, shape: Shape{Nodes: cfg.Nodes, Values: values, Links: cfg.Links, About: about}}
	if cfg.Hops < 0 {
		return nil, errors.New("graphs: Hops must not be negative")
	}
	return h, h.shape.check()
}

// Shape returns the shape of a neighborhood.
func (h *Neighborhoods) Shape() Shape { return h.shape }

// cut writes the surroundings of a node into a sample. The node comes first. The link
// between the node and without is left out.
func (h *Neighborhoods) cut(sample []float32, node, without int) {
	s, width := h.shape, h.shape.width()
	place := map[int32]int{int32(node): 0}
	order := make([]int32, 1, s.Nodes)
	order[0] = int32(node)
	var picks []int
	last := 0 // nodes before it have been looked at
	for hop := 0; hop <= h.cfg.Hops; hop++ {
		end := len(order)
		for ; last < end; last++ {
			n := int(order[last])
			row := sample[last*width : (last+1)*width]
			copy(row, h.g.Nodes[n])
			if hop == h.cfg.Hops {
				// The farthest nodes only give; what they read lies outside.
				continue
			}
			picks = picks[:0]
			for at := h.r.start[n]; at < h.r.start[n+1]; at++ {
				from := int(h.r.from[at])
				if without >= 0 && (n == node && from == without || n == without && from == node) {
					continue
				}
				picks = append(picks, at)
			}
			if len(picks) > s.Links {
				h.choose(picks, n)
				picks = picks[:s.Links]
			}
			k := 0
			for _, at := range picks {
				from := h.r.from[at]
				to, ok := place[from]
				if !ok {
					if len(order) == s.Nodes {
						continue // no room for another node
					}
					to = len(order)
					place[from], order = to, append(order, from)
				}
				row[s.Values+k] = float32(to + 1)
				if s.About > 0 {
					copy(row[s.Values+s.Links+k*s.About:], h.g.About[h.r.link[at]])
				}
				k++
			}
		}
	}
	for i := len(order); i < s.Nodes; i++ {
		sample[i*width+s.Values] = -1
	}
}

// choose moves a random choice of links to the front.
func (h *Neighborhoods) choose(picks []int, node int) {
	rng := h.cfg.Rand
	if rng == nil {
		rng = rand.New(rand.NewPCG(uint64(node), 1))
	}
	for i := range h.shape.Links {
		k := i + rng.IntN(len(picks)-i)
		picks[i], picks[k] = picks[k], picks[i]
	}
}

// samples is a data set of neighborhoods.
type samples struct {
	h       *Neighborhoods
	nodes   []int
	each    int // nodes per sample
	classes []int
}

// Nodes returns a data set with one sample per given node: its surroundings, with the
// node itself in the first place. classes has one entry per sample, or is nil.
func (h *Neighborhoods) Nodes(nodes, classes []int) (data.Dataset, error) {
	return h.samples(slices.Clone(nodes), 1, classes)
}

// Pairs returns a data set with one sample [2, nodes, ...] per pair of nodes, for
// networks that tell whether two nodes belong together. If the two are linked in the
// graph, this link is left out, so the network cannot simply read the answer. classes
// has one entry per pair, 1 for yes and 0 for no, or is nil.
func (h *Neighborhoods) Pairs(pairs [][2]int, classes []int) (data.Dataset, error) {
	nodes := make([]int, 0, 2*len(pairs))
	for _, p := range pairs {
		nodes = append(nodes, p[0], p[1])
	}
	return h.samples(nodes, 2, classes)
}

func (h *Neighborhoods) samples(nodes []int, each int, classes []int) (data.Dataset, error) {
	if len(nodes) == 0 {
		return nil, errors.New("graphs: no nodes")
	}
	for _, n := range nodes {
		if n < 0 || n >= len(h.g.Nodes) {
			return nil, fmt.Errorf("graphs: no node %d of %d", n, len(h.g.Nodes))
		}
	}
	if classes != nil && len(classes) != len(nodes)/each {
		return nil, fmt.Errorf("graphs: %d classes for %d samples", len(classes), len(nodes)/each)
	}
	return &samples{h, nodes, each, slices.Clone(classes)}, nil
}

func (s *samples) Len() int { return len(s.nodes) / s.each }

func (s *samples) Batch(indices []int) (data.Batch, error) {
	shape := []int{len(indices)}
	if s.each > 1 {
		shape = append(shape, s.each)
	}
	x, err := tensor.New(append(shape, s.h.shape.Input()...)...)
	if err != nil {
		return data.Batch{}, fmt.Errorf("graphs: batch: %w", err)
	}
	b, size := data.Batch{X: x}, s.h.shape.Nodes*s.h.shape.width()
	for k, i := range indices {
		if i < 0 || i >= s.Len() {
			return data.Batch{}, fmt.Errorf("graphs: no sample %d of %d", i, s.Len())
		}
		for e := range s.each {
			without := -1
			if s.each == 2 {
				without = s.nodes[2*i+1-e]
			}
			at := k*s.each + e
			s.h.cut(x.Data()[at*size:(at+1)*size], s.nodes[i*s.each+e], without)
		}
		if s.classes != nil {
			b.Classes = append(b.Classes, s.classes[i])
		}
	}
	return b, nil
}

// NewPairs returns pairs of nodes to learn from: count that are linked and as many that
// are not, in random order, with classes for Pairs. It fails if the graph has no links or
// if almost all nodes are linked.
func (h *Neighborhoods) NewPairs(count int, rng *rand.Rand) (pairs [][2]int, classes []int, err error) {
	if rng == nil {
		rng = rand.New(rand.NewPCG(rand.Uint64(), rand.Uint64()))
	}
	if count < 1 || len(h.g.Links) == 0 {
		return nil, nil, errors.New("graphs: needs a positive number of pairs and a graph with links")
	}
	known := make(map[[2]int]bool, len(h.g.Links))
	for _, l := range h.g.Links {
		known[l] = true
		if !h.g.Directed {
			known[[2]int{l[1], l[0]}] = true
		}
	}
	for range count {
		pairs, classes = append(pairs, h.g.Links[rng.IntN(len(h.g.Links))]), append(classes, 1)
		tries := 0
		for ; tries < 1000; tries++ {
			p := [2]int{rng.IntN(len(h.g.Nodes)), rng.IntN(len(h.g.Nodes))}
			if p[0] != p[1] && !known[p] {
				pairs, classes = append(pairs, p), append(classes, 0)
				break
			}
		}
		if tries == 1000 {
			return nil, nil, errors.New("graphs: almost all nodes are linked")
		}
	}
	rng.Shuffle(len(pairs), func(i, j int) {
		pairs[i], pairs[j] = pairs[j], pairs[i]
		classes[i], classes[j] = classes[j], classes[i]
	})
	return pairs, classes, nil
}
