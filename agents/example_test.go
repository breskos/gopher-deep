package agents_test

import (
	"context"
	"fmt"

	"github.com/breskos/gopher-deep/agents"
)

// corridor is a world of five cells. The agent starts in the middle and is rewarded
// for reaching the right end.
type corridor struct{ at int }

func (c *corridor) Spec() ([]int, agents.Actions) { return []int{1}, agents.Actions{Choices: 2} }

func (c *corridor) Reset() ([]float32, error) {
	c.at = 2
	return []float32{float32(c.at)}, nil
}

func (c *corridor) Step(a agents.Action) ([]float32, float64, bool, error) {
	if a.Choice == 1 {
		c.at++
	} else {
		c.at--
	}
	switch c.at {
	case 4:
		return []float32{4}, 1, true, nil
	case 0:
		return []float32{0}, -1, true, nil
	}
	return []float32{float32(c.at)}, -0.1, false, nil
}

// Play measures a fixed rule in a world, as a baseline for an agent.
func ExamplePlay() {
	right := func([]float32, []bool) (agents.Action, error) { return agents.Action{Choice: 1}, nil }
	result, err := agents.Play(context.Background(), &corridor{}, right, 10, 100)
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Printf("mean reward %.1f in %.0f steps\n", result.Mean, result.Steps)
	// Output: mean reward 0.9 in 2 steps
}

// TrainPPO lets an agent learn a world by trying. Every world gets its own copy.
func ExampleTrainPPO() {
	ctx := context.Background()
	agent, err := agents.TrainPPO(ctx, func() (agents.World, error) { return &corridor{}, nil }, agents.Config{Steps: 20000, MaxSteps: 50})
	if err != nil {
		fmt.Println(err)
		return
	}
	action, err := agent.Act([]float32{2})
	if err != nil {
		fmt.Println(err)
		return
	}
	fmt.Println(action.Choice) // 1: to the right
}
