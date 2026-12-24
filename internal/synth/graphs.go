package synth

import "math"

// Molecule is a small graph with the kind of every atom and every bond.
type Molecule struct {
	Atoms []int // 0 to 3
	Bonds [][2]int
	Kinds []int // 0 or 1, one per bond
	// Reacts tells whether an atom of kind 1 and one of kind 2 are linked by a bond of
	// kind 1. All molecules have such atoms and bonds, so counting them does not help.
	Reacts bool
}

// Molecules returns n random trees with a few rings. Half of them react.
func Molecules(n int, seed uint64) []Molecule {
	rng := Rand(seed)
	out := make([]Molecule, 0, n)
	for len(out) < n {
		size := 8 + rng.IntN(9)
		m := Molecule{Atoms: make([]int, size)}
		for i := range m.Atoms {
			m.Atoms[i] = rng.IntN(4)
			if i > 0 {
				m.Bonds = append(m.Bonds, [2]int{max(i-1-rng.IntN(3), 0), i})
			}
		}
		for range rng.IntN(3) {
			if a, b := rng.IntN(size), rng.IntN(size); a != b {
				m.Bonds = append(m.Bonds, [2]int{a, b})
			}
		}
		for _, b := range m.Bonds {
			kind := rng.IntN(2)
			m.Kinds = append(m.Kinds, kind)
			x, y := m.Atoms[b[0]], m.Atoms[b[1]]
			m.Reacts = m.Reacts || kind == 1 && min(x, y) == 1 && max(x, y) == 2
		}
		// Exactly every second one reacts.
		if m.Reacts == (len(out)%2 == 1) {
			out = append(out, m)
		}
	}
	return out
}

// Community returns a network of n people in a number of groups. Two people of the same
// group know each other far more often. values describes every person with a few numbers
// that say little about the group.
func Community(n, groups, values int, seed uint64) (people [][]float32, links [][2]int, group []int) {
	rng := Rand(seed)
	centers := make([][]float64, groups)
	for g := range centers {
		for range values {
			centers[g] = append(centers[g], 0.5*rng.NormFloat64())
		}
	}
	members := make([][]int, groups)
	for i := range n {
		g := rng.IntN(groups)
		group, members[g] = append(group, g), append(members[g], i)
		row := make([]float32, values)
		for k := range row {
			row[k] = float32(centers[g][k] + rng.NormFloat64())
		}
		people = append(people, row)
	}
	known := map[[2]int]bool{}
	for i := range n {
		for range 4 {
			j := rng.IntN(n)
			if rng.Float64() < 0.8 {
				j = members[group[i]][rng.IntN(len(members[group[i]]))]
			}
			pair := [2]int{min(i, j), max(i, j)}
			if i != j && !known[pair] {
				known[pair] = true
				links = append(links, pair)
			}
		}
	}
	return people, links, group
}

// Friends is Community with links that depend on how near people live to each other,
// not on a group. Who knows whom cannot be told from single values.
func Friends(n int, seed uint64) (people [][]float32, links [][2]int) {
	rng := Rand(seed)
	at := make([][2]float64, n)
	for i := range at {
		at[i] = [2]float64{rng.Float64(), rng.Float64()}
		people = append(people, []float32{float32(at[i][0] + 0.15*rng.NormFloat64()), float32(at[i][1] + 0.15*rng.NormFloat64())})
	}
	reach := math.Sqrt(8 / (math.Pi * float64(n))) // about 8 friends
	for i := range n {
		for j := range i {
			if math.Hypot(at[i][0]-at[j][0], at[i][1]-at[j][1]) < reach {
				links = append(links, [2]int{j, i})
			}
		}
	}
	return people, links
}
