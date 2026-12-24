// Command graphs learns from things and the links between them: which molecules react, to
// which group people in a network belong, and who probably knows whom.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/graphs"
	"github.com/breskos/gopher-deep/internal/synth"
	"github.com/breskos/gopher-deep/nn"
)

func main() {
	what := flag.String("what", "molecules", "molecules, groups or friends")
	epochs := flag.Int("epochs", 12, "passes over the training data")
	flag.Parse()
	run := map[string]func(int) error{"molecules": molecules, "groups": groups, "friends": friends}[*what]
	if run == nil {
		log.Fatalf("unknown data %q", *what)
	}
	if err := run(*epochs); err != nil {
		log.Fatal(err)
	}
}

func fit(input []int, layers []nn.Layer, train, test data.Dataset, epochs int) error {
	rng, ctx := rand.New(rand.NewPCG(1, 2)), context.Background()
	net, err := nn.New(nn.Config{Input: input, Layers: layers, Rand: rng})
	if err != nil {
		return err
	}
	fmt.Println(net)
	if _, err := nn.Fit(ctx, net, train, nil, nn.FitConfig{Epochs: epochs, LearningRate: 0.003, Rand: rng, Progress: os.Stderr}); err != nil {
		return err
	}
	e, err := nn.Evaluate(ctx, net, test)
	if err != nil {
		return err
	}
	fmt.Printf("%.1f %% of the answers for new data are right\n", 100*e.Accuracy)
	return nil
}

func oneOf(n, count int) []float32 {
	row := make([]float32, count)
	row[n] = 1
	return row
}

// molecules assigns a class to whole graphs.
func molecules(epochs int) error {
	var all []graphs.Graph
	var classes []int
	for _, m := range synth.Molecules(2000, 1) {
		g := graphs.Graph{Links: m.Bonds}
		for _, atom := range m.Atoms {
			g.Nodes = append(g.Nodes, oneOf(atom, 4))
		}
		for _, kind := range m.Kinds {
			g.About = append(g.About, oneOf(kind, 2))
		}
		class := 0
		if m.Reacts {
			class = 1
		}
		all, classes = append(all, g), append(classes, class)
	}
	shape, err := graphs.ShapeOf(all)
	if err != nil {
		return err
	}
	x, err := shape.Pack(all)
	if err != nil {
		return err
	}
	set, err := data.Classification(x, classes)
	if err != nil {
		return err
	}
	train, test, err := data.Split(set, 0.2, rand.New(rand.NewPCG(3, 4)))
	if err != nil {
		return err
	}
	return fit(shape.Input(), graphs.Classifier(2, 24, 2, shape), train, test, epochs)
}

// groups assigns a class to single nodes of a large graph. Only a few are known.
func groups(epochs int) error {
	people, links, group := synth.Community(20_000, 4, 6, 1)
	g := &graphs.Graph{Nodes: people, Links: links}
	order := rand.New(rand.NewPCG(3, 4)).Perm(len(people))
	pick := func(nodes []int, rng *rand.Rand) (data.Dataset, graphs.Shape, error) {
		h, err := graphs.NewNeighborhoods(g, graphs.NeighborhoodConfig{Rand: rng})
		if err != nil {
			return nil, graphs.Shape{}, err
		}
		classes := make([]int, len(nodes))
		for i, n := range nodes {
			classes[i] = group[n]
		}
		set, err := h.Nodes(nodes, classes)
		return set, h.Shape(), err
	}
	train, shape, err := pick(order[:1000], rand.New(rand.NewPCG(5, 6)))
	if err != nil {
		return err
	}
	test, _, err := pick(order[1000:3000], nil)
	if err != nil {
		return err
	}
	return fit(shape.Input(), graphs.Nodes(4, 16, 2, shape), train, test, epochs)
}

// friends finds links that are missing in a graph.
func friends(epochs int) error {
	people, links := synth.Friends(2000, 1)
	rng := rand.New(rand.NewPCG(3, 4))
	rng.Shuffle(len(links), func(i, j int) { links[i], links[j] = links[j], links[i] })
	hidden, known := links[:500], links[500:]

	all, err := graphs.NewNeighborhoods(&graphs.Graph{Nodes: people, Links: links}, graphs.NeighborhoodConfig{})
	if err != nil {
		return err
	}
	h, err := graphs.NewNeighborhoods(&graphs.Graph{Nodes: people, Links: known}, graphs.NeighborhoodConfig{Hops: 1})
	if err != nil {
		return err
	}
	pairs, classes, err := h.NewPairs(3000, rng)
	if err != nil {
		return err
	}
	train, err := h.Pairs(pairs, classes)
	if err != nil {
		return err
	}
	// Test with the hidden links and as many pairs that are not linked.
	others, linked, err := all.NewPairs(len(hidden), rng)
	if err != nil {
		return err
	}
	var ask [][2]int
	var want []int
	for i, pair := range others {
		if linked[i] == 0 {
			ask, want = append(ask, pair, hidden[len(ask)/2]), append(want, 0, 1)
		}
	}
	test, err := h.Pairs(ask, want)
	if err != nil {
		return err
	}
	shape := h.Shape()
	return fit(append([]int{2}, shape.Input()...), graphs.Pairs(32, 1, shape), train, test, epochs)
}
