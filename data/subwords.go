package data

import (
	"cmp"
	"container/heap"
	"fmt"
	"slices"
	"strings"
	"unicode"
)

// pieces divides a text into words with the space in front of them, numbers,
// punctuation and other white space, like GPT-2. Put together, they are the
// text again.
func pieces(text string) []string {
	var out []string
	rs := []rune(text)
	for i := 0; i < len(rs); {
		j := pieceEnd(rs, i)
		out = append(out, string(rs[i:j]))
		i = j
	}
	return out
}

func isOther(r rune) bool { return !unicode.IsSpace(r) && !unicode.IsLetter(r) && !unicode.IsNumber(r) }

// pieceEnd returns the end of the piece that starts at i. It matches the
// pattern of GPT-2:
//
//	's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+
func pieceEnd(rs []rune, i int) int {
	rest := rs[i:]
	if rest[0] == '\'' {
		for _, s := range []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"} {
			if len(rest) >= len(s) && string(rest[:len(s)]) == s {
				return i + len(s)
			}
		}
	}
	for _, class := range []func(rune) bool{unicode.IsLetter, unicode.IsNumber, isOther} {
		j := 0
		if rest[0] == ' ' {
			j = 1
		}
		if j == len(rest) || !class(rest[j]) {
			continue
		}
		for j < len(rest) && class(rest[j]) {
			j++
		}
		return i + j
	}
	// The last space belongs to the next word.
	j := 0
	for j < len(rest) && unicode.IsSpace(rest[j]) {
		j++
	}
	if j < len(rest) && j > 1 {
		j--
	}
	return i + max(j, 1)
}

// merges knows which neighboring tokens become one, the first rule first.
type merges struct {
	list [][2]string
	rank map[[2]string]int
}

func newMerges(list [][2]string) *merges {
	m := &merges{list: list, rank: make(map[[2]string]int, len(list))}
	for i, p := range list {
		if _, ok := m.rank[p]; !ok {
			m.rank[p] = i
		}
	}
	return m
}

// apply merges the parts of one piece until no rule fits.
func (m *merges) apply(parts []string) []string {
	if len(parts) > 40 {
		return m.applyLong(parts)
	}
	for len(parts) > 1 {
		best, pair := len(m.list), [2]string{}
		for i := range len(parts) - 1 {
			if r, ok := m.rank[[2]string{parts[i], parts[i+1]}]; ok && r < best {
				best, pair = r, [2]string{parts[i], parts[i+1]}
			}
		}
		if best == len(m.list) {
			break
		}
		parts = replace(parts, pair)
	}
	return parts
}

// place is a pair of neighbors in a long piece that could be joined.
type place struct {
	rank, at int
	size     int // of both, to notice that one has changed
}

type places []place

func (p places) Len() int { return len(p) }
func (p places) Less(i, j int) bool {
	return p[i].rank < p[j].rank || p[i].rank == p[j].rank && p[i].at < p[j].at
}
func (p places) Swap(i, j int) { p[i], p[j] = p[j], p[i] }
func (p *places) Push(x any)   { *p = append(*p, x.(place)) }
func (p *places) Pop() any {
	old := *p
	x := old[len(old)-1]
	*p = old[:len(old)-1]
	return x
}

// applyLong is apply for long pieces. Its time grows only a little faster than their length.
func (m *merges) applyLong(parts []string) []string {
	parts = slices.Clone(parts)
	n := len(parts)
	next, before := make([]int, n), make([]int, n)
	for i := range parts {
		next[i], before[i] = i+1, i-1
	}
	var queue places
	look := func(at int) {
		if at < 0 || next[at] >= n {
			return
		}
		b := parts[next[at]]
		if r, ok := m.rank[[2]string{parts[at], b}]; ok {
			heap.Push(&queue, place{r, at, len(parts[at]) + len(b)})
		}
	}
	for i := range parts {
		look(i)
	}
	for queue.Len() > 0 {
		p := heap.Pop(&queue).(place)
		if parts[p.at] == "" || next[p.at] >= n {
			continue
		}
		other := next[p.at]
		if r, ok := m.rank[[2]string{parts[p.at], parts[other]}]; !ok || r != p.rank || len(parts[p.at])+len(parts[other]) != p.size {
			continue // an old entry
		}
		parts[p.at] += parts[other]
		parts[other] = ""
		next[p.at] = next[other]
		if next[p.at] < n {
			before[next[p.at]] = p.at
		}
		look(before[p.at])
		look(p.at)
	}
	return slices.DeleteFunc(parts, func(s string) bool { return s == "" })
}

// replace joins every occurrence of pair, from the left.
func replace(parts []string, pair [2]string) []string {
	out := parts[:0:0]
	for i := 0; i < len(parts); i++ {
		if i+1 < len(parts) && parts[i] == pair[0] && parts[i+1] == pair[1] {
			out = append(out, pair[0]+pair[1])
			i++
		} else {
			out = append(out, parts[i])
		}
	}
	return out
}

// candidate is a pair with the frequency it had when it was put in the queue.
type candidate struct {
	pair  [2]string
	count int
}

type candidates []candidate

func (c candidates) Len() int { return len(c) }
func (c candidates) Less(i, j int) bool {
	if c[i].count != c[j].count {
		return c[i].count > c[j].count
	}
	return cmp.Or(strings.Compare(c[i].pair[0], c[j].pair[0]), strings.Compare(c[i].pair[1], c[j].pair[1])) < 0
}
func (c candidates) Swap(i, j int) { c[i], c[j] = c[j], c[i] }
func (c *candidates) Push(x any)   { *c = append(*c, x.(candidate)) }
func (c *candidates) Pop() any {
	old := *c
	x := old[len(old)-1]
	*c = old[:len(old)-1]
	return x
}

// newSubwords learns up to limit tokens from texts by byte pair encoding: it
// starts with single characters and joins the most frequent pair again and
// again.
func newSubwords(texts []string, limit int) (*Vocabulary, error) {
	if limit == 0 {
		return nil, fmt.Errorf("%w: Subwords needs a maximum number of tokens", ErrData)
	}
	count, characters := map[string]int{}, map[string]int{}
	for _, text := range texts {
		for _, p := range pieces(text) {
			count[p]++
		}
	}
	type word struct {
		parts []string
		count int
	}
	words := make([]word, 0, len(count))
	for _, p := range byFrequency(count) { // a fixed order
		w := word{strings.Split(p, ""), count[p]}
		words = append(words, w)
		for _, c := range w.parts {
			characters[c] += w.count
		}
	}
	tokens := byFrequency(characters)
	tokens = tokens[:min(len(tokens), limit-2)]
	known := map[string]bool{}
	for _, t := range tokens {
		known[t] = true
	}

	pairs, places := map[[2]string]int{}, map[[2]string]map[int]bool{}
	add := func(i, sign int, touched map[[2]string]bool) {
		w := words[i]
		for k := range len(w.parts) - 1 {
			p := [2]string{w.parts[k], w.parts[k+1]}
			if !known[p[0]] || !known[p[1]] {
				continue
			}
			pairs[p] += sign * w.count
			if places[p] == nil {
				places[p] = map[int]bool{}
			}
			places[p][i] = true
			if touched != nil {
				touched[p] = true
			}
		}
	}
	for i := range words {
		add(i, 1, nil)
	}
	queue := make(candidates, 0, len(pairs))
	for p, n := range pairs {
		queue = append(queue, candidate{p, n})
	}
	heap.Init(&queue)
	var list [][2]string
	for len(tokens) < limit-2 && queue.Len() > 0 {
		top := heap.Pop(&queue).(candidate)
		if top.count != pairs[top.pair] {
			continue // an old entry
		}
		if top.count < 2 {
			break
		}
		joined := top.pair[0] + top.pair[1]
		list = append(list, top.pair)
		if !known[joined] {
			known[joined] = true
			tokens = append(tokens, joined)
		}
		touched := map[[2]string]bool{}
		for i := range places[top.pair] {
			add(i, -1, touched)
			words[i].parts = replace(words[i].parts, top.pair)
			add(i, 1, touched)
		}
		for p := range touched {
			if pairs[p] > 0 {
				heap.Push(&queue, candidate{p, pairs[p]})
			}
		}
		delete(pairs, top.pair)
		delete(places, top.pair)
	}
	v, err := vocabulary(Subwords, tokens)
	if err == nil {
		v.merges = newMerges(list)
	}
	return v, err
}

// byFrequency returns the keys, the most frequent first.
func byFrequency(count map[string]int) []string {
	keys := make([]string, 0, len(count))
	for k := range count {
		keys = append(keys, k)
	}
	slices.SortFunc(keys, func(a, b string) int { return cmp.Or(count[b]-count[a], strings.Compare(a, b)) })
	return keys
}
