// Command recommend learns from purchases which products suit which customers.
package main

import (
	"context"
	"fmt"
	"log"
	"math/rand/v2"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/evaluation"
	"github.com/breskos/gopher-deep/explain"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

const (
	customers = 300
	products  = 80
)

var kinds = []string{"garden", "kitchen", "books", "sport"}

func main() {
	if err := run(); err != nil {
		log.Fatal(err)
	}
}

// name returns the name of a product. The network never sees it.
func name(product int) string { return fmt.Sprintf("%s %d", kinds[product%len(kinds)], product) }

// purchases invents customers who prefer one or two kinds of products.
func purchases(rng *rand.Rand) (bought [][]int) {
	for c := range customers {
		first, second := c%len(kinds), rng.IntN(len(kinds))
		var list []int
		for len(list) < 10 {
			kind := first
			if rng.Float64() < 0.3 {
				kind = second
			}
			p := rng.IntN(products/len(kinds))*len(kinds) + kind
			if !slices.Contains(list, p) {
				list = append(list, p)
			}
		}
		bought = append(bought, list)
	}
	return bought
}

// pairs returns one sample per purchase: customer and product. The product is
// also the class, because several customers can buy the same one.
func pairs(bought [][]int) (data.Dataset, error) {
	var x []float32
	var ids []int
	for c, list := range bought {
		for _, p := range list {
			x, ids = append(x, float32(c), float32(p)), append(ids, p)
		}
	}
	t, err := tensor.FromSlice(x, len(ids), 2)
	if err != nil {
		return nil, err
	}
	return data.Classification(t, ids)
}

func run() error {
	ctx, rng := context.Background(), rand.New(rand.NewPCG(1, 2))
	bought := purchases(rng)
	// The last two purchases of everybody are the test.
	known, later := make([][]int, customers), make([][]int, customers)
	for c, list := range bought {
		known[c], later[c] = list[:8], list[8:]
	}
	train, err := pairs(known)
	if err != nil {
		return err
	}
	net, err := nn.New(nn.Config{Input: []int{2}, Layers: models.Recommender(customers, products, 16), Rand: rng})
	if err != nil {
		return err
	}
	if _, err := nn.Fit(ctx, net, train, nil, nn.FitConfig{
		Epochs: 20, BatchSize: 128, LearningRate: 0.01, Loss: nn.MatchPairs(0.2), Rand: rng,
	}); err != nil {
		return err
	}

	// Every tower is a network of its own.
	customer, err := net.Tower(0)
	if err != nil {
		return err
	}
	product, err := net.Tower(1)
	if err != nil {
		return err
	}
	all, err := tensor.New(products, 1)
	if err != nil {
		return err
	}
	for p := range products {
		all.Data()[p] = float32(p)
	}
	rows, err := product.PredictBatch(all)
	if err != nil {
		return err
	}
	index, err := explain.NewIndex(rows)
	if err != nil {
		return err
	}

	scores, err := tensor.New(customers, products)
	if err != nil {
		return err
	}
	for c := range customers {
		x, err := tensor.FromSlice([]float32{float32(c)}, 1)
		if err != nil {
			return err
		}
		row, err := customer.Predict(x)
		if err != nil {
			return err
		}
		matches, err := index.Search(row, products)
		if err != nil {
			return err
		}
		var best []string
		for _, m := range matches {
			if slices.Contains(known[c], m.Row) {
				scores.Data()[c*products+m.Row] = -2 // has it already
				continue
			}
			scores.Data()[c*products+m.Row] = float32(m.Similarity)
			if len(best) < 4 {
				best = append(best, name(m.Row))
			}
		}
		if c < 4 {
			var has []string
			for _, p := range known[c][:4] {
				has = append(has, name(p))
			}
			fmt.Printf("customer %d has     %q\n           suggested %q\n", c, has, best)
		}
	}
	ranking, err := evaluation.NewRanking(scores, later)
	if err != nil {
		return err
	}
	fmt.Printf("\nlater purchases among the first 10 suggestions: %.0f %%, by chance %.0f %%\n",
		100*ranking.Recall(10), 100*10.0/(products-8))
	return nil
}
