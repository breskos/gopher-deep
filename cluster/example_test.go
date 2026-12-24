package cluster_test

import (
	"context"
	"log"
	"os"

	"github.com/breskos/gopher-deep/cluster"
	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
)

// The computer that leads. The other one calls cluster.Join with its address instead.
func Example() {
	train := func(ctx context.Context, net *nn.Network, set, val data.Dataset) error {
		team, err := cluster.Lead(ctx, ":7070", 2, cluster.Config{Secret: os.Getenv("CLUSTER_SECRET")})
		if err != nil {
			return err
		}
		defer func() { _ = team.Close() }()
		_, err = nn.Fit(ctx, net, set, val, nn.FitConfig{Team: team})
		return err
	}
	if err := train(context.Background(), nil, nil, nil); err != nil {
		log.Print(err)
	}
}
