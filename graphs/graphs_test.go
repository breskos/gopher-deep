package graphs

import (
	"context"
	"errors"
	"math"
	"math/rand/v2"
	"slices"
	"testing"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

func seeded(n uint64) *rand.Rand { return rand.New(rand.NewPCG(n, 1)) }

func must[T any](v T, err error) T {
	if err != nil {
		panic(err)
	}
	return v
}

func accuracy(t *testing.T, input []int, layers []nn.Layer, train, test data.Dataset, fit nn.FitConfig) float64 {
	t.Helper()
	n, err := nn.New(nn.Config{Input: input, Layers: layers, Rand: seeded(1)})
	if err != nil {
		t.Fatal(err)
	}
	fit.Rand = seeded(2)
	if _, err := nn.Fit(context.Background(), n, train, nil, fit); err != nil {
		t.Fatal(err)
	}
	e, err := nn.Evaluate(context.Background(), n, test)
	if err != nil {
		t.Fatal(err)
	}
	return e.Accuracy
}

func molecules(n int, seed uint64) (all []Graph, classes []int) {
	for _, m := range synth.Molecules(n, seed) {
		g := Graph{Links: m.Bonds}
		for _, a := range m.Atoms {
			row := make([]float32, 4)
			row[a] = 1
			g.Nodes = append(g.Nodes, row)
		}
		for _, k := range m.Kinds {
			row := make([]float32, 2)
			row[k] = 1
			g.About = append(g.About, row)
		}
		class := 0
		if m.Reacts {
			class = 1
		}
		all, classes = append(all, g), append(classes, class)
	}
	return all, classes
}

func TestMolecules(t *testing.T) {
	t.Parallel()
	graphs, classes := molecules(1500, 1)
	others, want := molecules(400, 2)
	shape := must(ShapeOf(slices.Concat(graphs, others)))
	train := must(data.Classification(must(shape.Pack(graphs)), classes))
	test := must(data.Classification(must(shape.Pack(others)), want))
	fit := nn.FitConfig{Epochs: 12, LearningRate: 0.003}
	good := accuracy(t, shape.Input(), Classifier(2, 24, 2, shape), train, test, fit)
	// Attention instead of messages.
	attention := accuracy(t, shape.Input(), []nn.Layer{
		nn.Linked(shape.Links, shape.About, nn.Dense(24),
			nn.Residual(nn.LayerNorm(), nn.LinkAttention(4)), nn.Residual(nn.LayerNorm(), nn.Dense(48), nn.GELU(), nn.Dense(24)),
			nn.Residual(nn.LayerNorm(), nn.LinkAttention(4)), nn.Residual(nn.LayerNorm(), nn.Dense(48), nn.GELU(), nn.Dense(24)),
			nn.Parallel(nn.MeanTokens(), nn.MeanSteps())),
		nn.Dense(24), nn.GELU(), nn.Dense(2),
	}, train, test, fit)
	// The simple method knows all atoms, but not how they are linked.
	simple := accuracy(t, shape.Input(), []nn.Layer{
		nn.Linked(shape.Links, shape.About, nn.Dense(24), nn.GELU(), nn.MeanTokens()), nn.Dense(24), nn.GELU(), nn.Dense(2),
	}, train, test, fit)
	t.Logf("messages %.3f, attention %.3f, atoms alone %.3f", good, attention, simple)
	if good < 0.95 || attention < 0.8 || simple > 0.75 {
		t.Errorf("messages %.3f, attention %.3f, atoms alone %.3f", good, attention, simple)
	}
}

func TestCommunity(t *testing.T) {
	t.Parallel()
	people, links, group := synth.Community(2000, 4, 6, 1)
	g := &Graph{Nodes: people, Links: links}
	order := seeded(3).Perm(len(people))
	pick := func(nodes []int) (classes []int) {
		for _, n := range nodes {
			classes = append(classes, group[n])
		}
		return classes
	}
	known, rest := order[:300], order[300:800]
	moving := must(NewNeighborhoods(g, NeighborhoodConfig{Rand: seeded(4)}))
	fixed := must(NewNeighborhoods(g, NeighborhoodConfig{}))
	train, test := must(moving.Nodes(known, pick(known))), must(fixed.Nodes(rest, pick(rest)))
	shape := fixed.Shape()
	good := accuracy(t, shape.Input(), Nodes(4, 16, 2, shape), train, test, nn.FitConfig{Epochs: 20, LearningRate: 0.003, WeightDecay: 0.01})
	alone := func(nodes []int) data.Dataset {
		x := must(tensor.New(len(nodes), 6))
		for i, n := range nodes {
			copy(x.Data()[i*6:], people[n])
		}
		return must(data.Classification(x, pick(nodes)))
	}
	simple := accuracy(t, []int{6}, []nn.Layer{nn.Dense(4)}, alone(known), alone(rest), nn.FitConfig{Epochs: 60, LearningRate: 0.01})
	t.Logf("groups: %.3f, without the links %.3f", good, simple)
	if good < 0.85 || good < simple+0.15 {
		t.Errorf("groups: %.3f, without the links %.3f", good, simple)
	}
}

func TestPairs(t *testing.T) {
	t.Parallel()
	people, links := synth.Friends(800, 1)
	// The network does not see a tenth of the links; it must find them.
	rng := seeded(5)
	rng.Shuffle(len(links), func(i, j int) { links[i], links[j] = links[j], links[i] })
	cut := len(links) / 10
	all := must(NewNeighborhoods(&Graph{Nodes: people, Links: links}, NeighborhoodConfig{}))
	seen := &Graph{Nodes: people, Links: links[cut:]}
	h := must(NewNeighborhoods(seen, NeighborhoodConfig{Rand: seeded(6), Hops: 1}))
	pairs, classes, err := h.NewPairs(1500, rng)
	if err != nil {
		t.Fatal(err)
	}
	train := must(h.Pairs(pairs, classes))
	hidden, answers := slices.Clone(links[:cut]), slices.Repeat([]int{1}, cut)
	random, yes, err := all.NewPairs(2*cut, rng)
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range random {
		if yes[i] == 0 && len(hidden) < 2*cut {
			hidden, answers = append(hidden, p), append(answers, 0)
		}
	}
	calm := must(NewNeighborhoods(seen, NeighborhoodConfig{Hops: 1}))
	test := must(calm.Pairs(hidden, answers))
	shape := h.Shape()
	good := accuracy(t, append([]int{2}, shape.Input()...), Pairs(32, 1, shape), train, test, nn.FitConfig{Epochs: 12, LearningRate: 0.003})
	alone := func(pairs [][2]int, classes []int) data.Dataset {
		x := must(tensor.New(len(pairs), 4))
		for i, p := range pairs {
			copy(x.Data()[4*i:], people[p[0]])
			copy(x.Data()[4*i+2:], people[p[1]])
		}
		return must(data.Classification(x, classes))
	}
	simple := accuracy(t, []int{4}, []nn.Layer{nn.Dense(32), nn.GELU(), nn.Dense(32), nn.GELU(), nn.Dense(2)}, alone(pairs, classes), alone(hidden, answers), nn.FitConfig{Epochs: 40, LearningRate: 0.003})
	t.Logf("missing links: %.3f, without the graph %.3f", good, simple)
	if good < 0.85 || good < simple+0.02 {
		t.Errorf("missing links: %.3f, without the graph %.3f", good, simple)
	}
}

func TestPack(t *testing.T) {
	small := Graph{Nodes: [][]float32{{1}, {2}}, Links: [][2]int{{0, 1}}, About: [][]float32{{7}}}
	directed := Graph{Nodes: [][]float32{{3}, {4}, {5}}, Links: [][2]int{{0, 2}, {1, 2}}, About: [][]float32{{8}, {9}}, Directed: true}
	shape := must(ShapeOf([]Graph{small, directed}))
	if shape != (Shape{Nodes: 3, Values: 1, Links: 2, About: 1}) || !slices.Equal(shape.Input(), []int{3, 5}) {
		t.Fatalf("shape %+v", shape)
	}
	x := must(shape.Pack([]Graph{small, directed}))
	want := []float32{
		1, 2, 0, 7, 0, 2, 1, 0, 7, 0, 0, -1, 0, 0, 0,
		3, 0, 0, 0, 0, 4, 0, 0, 0, 0, 5, 1, 2, 8, 9,
	}
	if !slices.Equal(x.Data(), want) {
		t.Errorf("got %v, want %v", x.Data(), want)
	}
	shape.Links = 1
	if x = must(shape.Pack([]Graph{directed})); !slices.Equal(x.Data()[6:], []float32{5, 1, 8}) {
		t.Errorf("fewer links: %v", x.Data())
	}
	// A class for every node.
	n := must(nn.New(nn.Config{Input: shape.Input(), Layers: EveryNode(4, 8, 1, shape), Rand: seeded(1)}))
	if !slices.Equal(n.Output(), []int{3, 4}) {
		t.Errorf("output %v", n.Output())
	}
	about := Graph{Nodes: [][]float32{{1}}, Links: [][2]int{{0, 0}}, About: [][]float32{{1, 2}}}
	for name, graphs := range map[string][]Graph{
		"none": nil, "empty": {{}}, "values": {small, {Nodes: [][]float32{{1, 2}}}}, "uneven": {{Nodes: [][]float32{{1}, {}}}},
		"link": {{Nodes: [][]float32{{1}}, Links: [][2]int{{0, 1}}}}, "about": {small, about},
		"few descriptions":    {{Nodes: [][]float32{{1}}, Links: [][2]int{{0, 0}}, About: [][]float32{}}},
		"uneven descriptions": {{Nodes: [][]float32{{1}}, Links: [][2]int{{0, 0}, {0, 0}}, About: [][]float32{{1}, {}}}},
	} {
		if _, err := ShapeOf(graphs); err == nil {
			t.Errorf("%s: ShapeOf gives no error", name)
		}
		if _, err := shape.Pack(graphs); err == nil {
			t.Errorf("%s: Pack gives no error", name)
		}
	}
	if _, err := (Shape{}).Pack([]Graph{small}); err == nil {
		t.Error("an empty shape")
	}
	if _, err := (Shape{Nodes: math.MaxInt / 8, Values: 8, Links: 1}).Pack([]Graph{small}); err == nil {
		t.Error("a shape that is too large")
	}
}

func TestNeighborhoods(t *testing.T) {
	// 0 - 1 - 2 - 3 and many links from 4.
	g := &Graph{Nodes: [][]float32{{10}, {11}, {12}, {13}, {14}, {15}}, Links: [][2]int{{0, 1}, {1, 2}, {2, 3}, {4, 0}, {4, 1}, {4, 2}, {4, 3}, {4, 5}}, About: [][]float32{{1}, {2}, {3}, {4}, {5}, {6}, {7}, {8}}, Directed: true}
	h := must(NewNeighborhoods(g, NeighborhoodConfig{Hops: 1, Links: 2, Nodes: 3}))
	b := must(must(h.Nodes([]int{3, 0}, []int{1, 0})).Batch([]int{0, 1}))
	want := []float32{
		13, 2, 3, 3, 7, 12, 0, 0, 0, 0, 14, 0, 0, 0, 0, // 3 reads 2 and 4
		10, 2, 0, 4, 0, 14, 0, 0, 0, 0, 0, -1, 0, 0, 0,
	}
	if !slices.Equal(b.X.Data(), want) || !slices.Equal(b.Classes, []int{1, 0}) {
		t.Errorf("got %v, want %v", b.X.Data(), want)
	}
	// The link between a pair is hidden.
	b = must(must(h.Pairs([][2]int{{2, 3}}, nil)).Batch([]int{0}))
	if x := b.X.Data()[15:20]; !slices.Equal(b.X.Shape(), []int{1, 2, 3, 5}) || !slices.Equal(x, []float32{13, 2, 0, 7, 0}) || b.Classes != nil {
		t.Errorf("shape %v, node 3 %v", b.X.Shape(), x)
	}
	// Too few places for all nodes, and a choice among many links.
	round := &Graph{Nodes: g.Nodes, Links: [][2]int{{0, 1}, {0, 2}, {0, 3}, {0, 4}, {0, 5}}}
	tight := must(NewNeighborhoods(round, NeighborhoodConfig{Links: 4, Nodes: 3}))
	b = must(must(tight.Nodes([]int{0}, nil)).Batch([]int{0}))
	if x := b.X.Data(); x[1] != 2 || x[2] != 3 || x[3] != 0 {
		t.Errorf("no room: %v", x)
	}
	moving := must(NewNeighborhoods(round, NeighborhoodConfig{Links: 2, Rand: seeded(1)}))
	set, seen := must(moving.Nodes([]int{0}, nil)), map[float32]bool{}
	for range 30 {
		x := must(set.Batch([]int{0})).X.Data()
		seen[x[moving.Shape().width()]] = true
	}
	if len(seen) != 5 {
		t.Errorf("only the links to %v are chosen", seen)
	}
	pairs, classes, err := tight.NewPairs(20, nil)
	if err != nil {
		t.Fatal(err)
	}
	for i, p := range pairs {
		if linked := min(p[0], p[1]) == 0; linked != (classes[i] == 1) || p[0] == p[1] {
			t.Errorf("pair %v has the class %d", p, classes[i])
		}
	}
	full := must(NewNeighborhoods(&Graph{Nodes: g.Nodes[:2], Links: [][2]int{{0, 1}}}, NeighborhoodConfig{}))
	fails := map[string]error{}
	_, fails["nil"] = NewNeighborhoods(nil, NeighborhoodConfig{})
	_, fails["graph"] = NewNeighborhoods(&Graph{}, NeighborhoodConfig{})
	_, fails["hops"] = NewNeighborhoods(g, NeighborhoodConfig{Hops: -1})
	_, fails["links"] = NewNeighborhoods(g, NeighborhoodConfig{Links: -1})
	_, fails["no nodes"] = h.Nodes(nil, nil)
	_, fails["node"] = h.Nodes([]int{6}, nil)
	_, fails["classes"] = h.Pairs([][2]int{{0, 1}}, []int{1, 2})
	_, fails["sample"] = set.Batch([]int{1})
	_, fails["batch"] = set.Batch(nil)
	_, _, fails["pairs"] = h.NewPairs(0, nil)
	_, _, fails["complete"] = full.NewPairs(1, nil)
	for name, err := range fails {
		if err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	if !errors.Is(fails["graph"], ErrGraph) {
		t.Errorf("got %v", fails["graph"])
	}
}
