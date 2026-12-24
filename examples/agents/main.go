// Command agents learns by reward: to balance a pole, to swing up a pendulum with a weak
// motor, or to find the way out of a maze.
package main

import (
	"context"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"time"

	"github.com/breskos/gopher-deep/agents"
	"github.com/breskos/gopher-deep/internal/worlds"
)

func main() {
	what := flag.String("world", "pole", "pole, pendulum or maze")
	way := flag.String("way", "ppo", "ppo or dqn")
	steps := flag.Int("steps", 0, "steps in all worlds together, 0 for a suitable number")
	save := flag.String("save", "", "file for the agent")
	flag.Parse()
	if err := run(*what, *way, *steps, *save); err != nil {
		log.Fatal(err)
	}
}

func run(what, way string, steps int, save string) error {
	cfg := agents.Config{Steps: steps, Rand: rand.New(rand.NewPCG(1, 2)), Progress: os.Stderr}
	var world func(seed uint64) agents.World
	switch what {
	case "pole":
		world = func(seed uint64) agents.World { return worlds.NewPole(seed) }
		cfg.MaxSteps = 500
	case "pendulum":
		world = func(seed uint64) agents.World { return worlds.NewSwing(seed) }
		cfg.MaxSteps, cfg.Discount = 200, 0.95
	case "maze":
		world = func(seed uint64) agents.World { return worlds.NewMaze(6, seed) }
		cfg.MaxSteps, cfg.Discount = 60, 0.95
	default:
		return fmt.Errorf("unknown world %q", what)
	}
	train := agents.TrainPPO
	if way == "dqn" {
		train = agents.TrainDQN
	}
	ctx, seed, begin := context.Background(), uint64(0), time.Now()
	agent, err := train(ctx, func() (agents.World, error) { seed++; return world(seed), nil }, cfg)
	if err != nil {
		return err
	}
	fmt.Println("learned in", time.Since(begin).Round(100*time.Millisecond))
	r, err := agent.Play(ctx, world(1000), 100, cfg.MaxSteps)
	if err != nil {
		return err
	}
	fmt.Printf("100 new episodes: mean reward %.2f, mean length %.1f steps\n", r.Mean, r.Steps)
	if save != "" {
		return agent.Save(save)
	}
	return nil
}
