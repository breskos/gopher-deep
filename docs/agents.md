# Learning by reward

Sometimes nobody can say what the right answer is, only whether things went well in the end: in games, in control, in decisions with late consequences. Package `agents` learns from trying.

## Describe the world

An agent acts in a `World`. It sees some values, does something, and gets a reward:

```go
type Heating struct {
	inside, outside float64
	rng             *rand.Rand
}

// Spec tells that the agent sees two values and has three choices.
func (h *Heating) Spec() ([]int, agents.Actions) { return []int{2}, agents.Actions{Choices: 3} }

// Reset starts a new episode.
func (h *Heating) Reset() ([]float32, error) {
	h.inside, h.outside = 15, 20*h.rng.Float64()-10
	return h.see(), nil
}

// Step carries out an action: off, half or full power.
func (h *Heating) Step(a agents.Action) (seen []float32, reward float64, done bool, err error) {
	h.inside += 0.1*(h.outside-h.inside) + 2*float64(a.Choice)
	return h.see(), -math.Abs(h.inside-21) - 0.2*float64(a.Choice), false, nil
}

func (h *Heating) see() []float32 { return []float32{float32(h.inside), float32(h.outside)} }
```

- **What it sees** can be a few values or an image `[channels, height, width]`. It needs everything that matters for the decision. If speed matters, show it, or show the last few images.
- **What it does** is one of several `Choices`, or a number of `Values` from −1 to 1, for example for a motor.
- **The reward** says what you want, and the agent takes it literally. If it gets points for being near the goal, it may stay near the goal forever.
- If some choices are not always possible, add a method `Allowed() []bool`.

## Train

```go
agent, err := agents.TrainPPO(ctx, func() (agents.World, error) { return &Heating{rng: rand.New(rand.NewPCG(rand.Uint64(), 1))}, nil }, agents.Config{
	MaxSteps: 200, // this world never ends on its own
	Progress: os.Stderr,
})
action, err := agent.Act([]float32{18.5, -3})
```

The function is called once for each of several worlds, which run at the same time on all cores. A world that uses random numbers needs a seed of its own.

| | `TrainPPO` | `TrainDQN` |
| --- | --- | --- |
| Actions | `Choices` or `Values` | `Choices` |
| Learns from | what it has just done | everything it remembers, many times |
| Steps in the world | many | fewer |
| Good for | almost everything; start here | worlds in which steps are slow or expensive |

## Settings

| Field | Meaning |
| --- | --- |
| `Steps` | Steps in all worlds together. More helps most of the time |
| `Discount` | How far to look ahead: 0.9 about 10 steps, 0.95 about 20, 0.99 about 100. Often the most important setting |
| `Explore` | More of it if the agent always does the same too soon |
| `Body` | Your own layers, for example for large images |
| `Worlds`, `Width`, `LearningRate`, `Memory` | The defaults are good for a start |

What the agent sees is brought to a common scale on its own. For `TrainPPO`, that is true for rewards too; for `TrainDQN`, keep them between about −1 and 1.

## Judge

Always compare with a simple rule. `agents.Play` lets any function act in the same world:

```go
r, err := agent.Play(ctx, world, 100, 200) // 100 episodes with up to 200 steps
simple, err := agents.Play(ctx, world, func(seen []float32, allowed []bool) (agents.Action, error) {
	if seen[0] < 21 {
		return agents.Action{Choice: 2}, nil
	}
	return agents.Action{}, nil
}, 100, 200)
fmt.Println(r.Mean, simple.Mean)
```

The tests do the same, on an Apple M4:

| World | Agent | Training | Reward | Simple rule | Reward |
| --- | --- | ---: | ---: | --- | ---: |
| Balance a pole, at most 500 steps | `TrainPPO`, 60,000 steps | 1 s | **500** | push to where it leans | 42 |
| | `TrainDQN`, 30,000 steps | 1.5 s | **482** | | |
| Swing up a pendulum, 0 is perfect | `TrainPPO`, 200,000 steps | 2 s | **−153** | push along the movement | −1610 |
| A new maze every time | `TrainPPO`, 50,000 steps | 3 s | **0.84** | by chance | 0.02 |

[examples/agents](../examples/agents) trains them with progress:

```
go run ./examples/agents -world pole
go run ./examples/agents -world pendulum
go run ./examples/agents -world maze
```

Results differ from seed to seed, more than with other kinds of learning. Train with three to five seeds before you compare settings.

## If it does not learn

1. **Can it know?** Play a few steps yourself with nothing but the numbers the agent sees.
2. **Does it ever get a reward?** If the goal is almost never reached by chance, nothing can be learned. Start near the goal, or give small rewards on the way.
3. **Is `Discount` right?** It must reach from an action to its consequences, but not much further.
4. **Is `MaxSteps` set?** Without it, one endless episode may be all it ever sees.

## Use

```go
err = agent.Save("heating.safetensors")
agent, err = agents.Load("heating.safetensors")
```

`Act` always takes the action that seems best, without trying things, and may be called by several goroutines. An agent only knows the world it has learned in. If a simulation differs from reality, vary its settings in `Reset`, so that the agent learns to cope with all of them, and limit in your own code what it can do.
