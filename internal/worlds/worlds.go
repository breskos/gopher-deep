// Package worlds holds small worlds for package agents: a pole, a pendulum and a maze.
package worlds

import (
	"math"
	"math/rand/v2"

	"github.com/breskos/gopher-deep/agents"
	"github.com/breskos/gopher-deep/internal/synth"
)

// Pole is a pole on a cart that must not fall. The agent pushes the cart to the left or
// to the right and gets a point for every step.
type Pole struct {
	rng *rand.Rand
	s   [4]float64 // place and speed of the cart, angle and speed of the pole
}

// NewPole returns a Pole.
func NewPole(seed uint64) *Pole { return &Pole{rng: synth.Rand(seed)} }

// Spec implements agents.World.
func (*Pole) Spec() ([]int, agents.Actions) { return []int{4}, agents.Actions{Choices: 2} }

func (p *Pole) see() []float32 {
	return []float32{float32(p.s[0]), float32(p.s[1]), float32(p.s[2]), float32(p.s[3])}
}

// Reset implements agents.World.
func (p *Pole) Reset() ([]float32, error) {
	for i := range p.s {
		p.s[i] = 0.1*p.rng.Float64() - 0.05
	}
	return p.see(), nil
}

// Step implements agents.World.
func (p *Pole) Step(a agents.Action) ([]float32, float64, bool, error) {
	const gravity, cart, pole, half, dt = 9.8, 1.0, 0.1, 0.5, 0.02
	force := 10.0
	if a.Choice == 0 {
		force = -force
	}
	sin, cos := math.Sincos(p.s[2])
	push := (force + pole*half*p.s[3]*p.s[3]*sin) / (cart + pole)
	turn := (gravity*sin - cos*push) / (half * (4.0/3 - pole*cos*cos/(cart+pole)))
	move := push - pole*half*turn*cos/(cart+pole)
	p.s[0] += dt * p.s[1]
	p.s[1] += dt * move
	p.s[2] += dt * p.s[3]
	p.s[3] += dt * turn
	return p.see(), 1, math.Abs(p.s[0]) > 2.4 || math.Abs(p.s[2]) > 12*math.Pi/180, nil
}

// Swing is a hanging pole that the agent has to swing up and hold, with a motor that is
// too weak to lift it at once. The rewards are negative: 0 is perfect.
type Swing struct {
	rng          *rand.Rand
	angle, speed float64 // 0 is upright
}

// NewSwing returns a Swing. Its episodes do not end on their own; 200 steps are common.
func NewSwing(seed uint64) *Swing { return &Swing{rng: synth.Rand(seed)} }

// Spec implements agents.World.
func (*Swing) Spec() ([]int, agents.Actions) { return []int{3}, agents.Actions{Values: 1} }

func (s *Swing) see() []float32 {
	sin, cos := math.Sincos(s.angle)
	return []float32{float32(cos), float32(sin), float32(s.speed)}
}

// Reset implements agents.World.
func (s *Swing) Reset() ([]float32, error) {
	s.angle, s.speed = 2*math.Pi*s.rng.Float64()-math.Pi, 2*s.rng.Float64()-1
	return s.see(), nil
}

// Step implements agents.World.
func (s *Swing) Step(a agents.Action) ([]float32, float64, bool, error) {
	const dt = 0.05
	motor := 2 * float64(a.Values[0])
	off := math.Remainder(s.angle, 2*math.Pi)
	cost := off*off + 0.1*s.speed*s.speed + 0.001*motor*motor
	s.speed = min(max(s.speed+(15*math.Sin(s.angle)+3*motor)*dt, -8), 8)
	s.angle += s.speed * dt
	return s.see(), -cost, false, nil
}

// Maze is a field of size×size places with walls. The agent sees itself, the walls and
// the exit as an image with three channels and must find the way. Every step costs a
// little. Steps into walls are not allowed.
type Maze struct {
	rng        *rand.Rand
	size       int
	walls      []bool
	at, exit   int
	directions [4]int
}

// NewMaze returns a Maze that looks different in every episode.
func NewMaze(size int, seed uint64) *Maze {
	return &Maze{rng: synth.Rand(seed), size: size, directions: [4]int{-1, 1, -size, size}}
}

// Spec implements agents.World.
func (m *Maze) Spec() ([]int, agents.Actions) {
	return []int{3, m.size, m.size}, agents.Actions{Choices: 4}
}

func (m *Maze) see() []float32 {
	n := m.size * m.size
	image := make([]float32, 3*n)
	image[m.at], image[2*n+m.exit] = 1, 1
	for i, wall := range m.walls {
		if wall {
			image[n+i] = 1
		}
	}
	return image
}

// Distance returns the number of steps from the agent to the exit, or -1.
func (m *Maze) Distance() int {
	far := make([]int, len(m.walls))
	for i := range far {
		far[i] = -1
	}
	far[m.at] = 0
	for queue := []int{m.at}; len(queue) > 0; queue = queue[1:] {
		for d := range m.directions {
			if to, ok := m.next(queue[0], d); ok && far[to] < 0 {
				far[to] = far[queue[0]] + 1
				queue = append(queue, to)
			}
		}
	}
	return far[m.exit]
}

func (m *Maze) next(at, direction int) (int, bool) {
	to := at + m.directions[direction]
	inside := to >= 0 && to < len(m.walls) && (direction > 1 || to/m.size == at/m.size)
	return to, inside && !m.walls[to]
}

// Reset implements agents.World.
func (m *Maze) Reset() ([]float32, error) {
	n := m.size * m.size
	for {
		m.walls = make([]bool, n)
		for i := range m.walls {
			m.walls[i] = m.rng.Float64() < 0.25
		}
		m.at, m.exit = m.rng.IntN(n), m.rng.IntN(n)
		m.walls[m.at], m.walls[m.exit] = false, false
		if m.Distance() > 0 {
			return m.see(), nil
		}
	}
}

// Allowed implements agents.Limited.
func (m *Maze) Allowed() []bool {
	allowed := make([]bool, 4)
	for d := range allowed {
		_, allowed[d] = m.next(m.at, d)
	}
	return allowed
}

// Step implements agents.World.
func (m *Maze) Step(a agents.Action) ([]float32, float64, bool, error) {
	if to, ok := m.next(m.at, a.Choice); ok {
		m.at = to
	}
	if m.at == m.exit {
		return m.see(), 1, true, nil
	}
	return m.see(), -0.02, false, nil
}
