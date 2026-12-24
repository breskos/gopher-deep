package language

import (
	"bytes"
	"cmp"
	"errors"
	"math"
	"slices"
	"sync"
	"unicode/utf8"
)

// tokenTexts are the texts of the tokens of a model, sorted, so that the tokens that may
// follow in a JSON text are found quickly: tokens with the same start share the work.
type tokenTexts struct {
	once  sync.Once
	texts [][]byte
	all   sorted
	// plain are whole characters without quote, backslash or control character, so that they
	// may follow in any string; others are the rest.
	plain  []int
	others sorted
}

// sorted are tokens sorted by their texts; common[i] is the length of the start that token i
// shares with the one before.
type sorted struct {
	tokens, common []int
}

func (m *Model) tokenTexts() *tokenTexts {
	t := m.texts
	t.once.Do(func() {
		n := m.words.Len()
		t.texts = make([][]byte, n)
		var all []int
		for i := range n {
			if b := m.words.Bytes(i); len(b) > 0 && !slices.Contains(m.ends, i) {
				t.texts[i] = b
				all = append(all, i)
			}
		}
		slices.SortFunc(all, func(a, b int) int { return cmp.Or(bytes.Compare(t.texts[a], t.texts[b]), a-b) })
		var others []int
		for _, i := range all {
			if !utf8.Valid(t.texts[i]) || bytes.ContainsFunc(t.texts[i], func(r rune) bool { return r == '"' || r == '\\' || r < 0x20 }) {
				others = append(others, i)
			} else {
				t.plain = append(t.plain, i)
			}
		}
		t.all, t.others = t.sort(all), t.sort(others)
	})
	return t
}

func (t *tokenTexts) sort(tokens []int) sorted {
	s := sorted{tokens: tokens, common: make([]int, len(tokens))}
	for i := 1; i < len(tokens); i++ {
		a, b := t.texts[tokens[i-1]], t.texts[tokens[i]]
		n := 0
		for n < min(len(a), len(b)) && a[n] == b[n] {
			n++
		}
		s.common[i] = n
	}
	return s
}

// guide lets a model write only what a schema allows. A lazy guide waits for a text, the
// trigger, before it starts, and stops at the end of the JSON value, for calls of tools in
// an answer that may also have other text.
type guide struct {
	m      *Model
	s      *Schema
	before string // the texts before and after the value, for a guide that is not lazy
	after  string
	alts   []*frame
	active bool

	lazy    bool
	trigger []byte
	include bool // the trigger is the start of the value
	atStart bool // the trigger counts only at the start of the answer
	never   bool // the answer has started without the trigger
	seen    []byte
	ok      []bool
}

func newGuide(m *Model, s *Schema, before, after string) *guide {
	return &guide{m: m, s: s, before: before, after: after, alts: start(s, before, after), active: true}
}

func lazyGuide(m *Model, s *Schema, trigger string, include, atStart bool) *guide {
	return &guide{m: m, s: s, lazy: true, trigger: []byte(trigger), include: include, atStart: atStart}
}

// errNoToken tells that no token fits the schema.
var errNoToken = errors.New("no token fits the schema")

// allow sets the scores of the tokens that the schema does not allow to -Inf.
func (g *guide) allow(scores []float32) error {
	if !g.active {
		return nil
	}
	t := g.m.tokenTexts()
	if cap(g.ok) < len(scores) {
		g.ok = make([]bool, len(scores))
	}
	ok := g.ok[:len(scores)]
	clear(ok)
	if f := g.alts; len(f) == 1 && f[0] != nil && f[0].kind == fString && f[0].step == sNormal && f[0].more == 0 && f[0].s.maxLen < 0 {
		// Inside a string without a limit, the plain tokens all fit.
		for _, i := range t.plain {
			if i < len(ok) {
				ok[i] = true
			}
		}
		g.walk(t, t.others, ok)
	} else {
		g.walk(t, t.all, ok)
	}
	if !g.lazy && complete(g.alts) {
		for _, i := range g.m.ends {
			if i < len(ok) {
				ok[i] = true
			}
		}
	}
	any := false
	for i, fits := range ok {
		if fits {
			any = true
		} else {
			scores[i] = float32(math.Inf(-1))
		}
	}
	if !any {
		return errNoToken
	}
	return nil
}

// walk marks the tokens of list whose texts the schema allows.
func (g *guide) walk(t *tokenTexts, list sorted, ok []bool) {
	states := [][]*frame{g.alts}
	done := -1 // a lazy guide was complete after this many bytes of the token before
	for k, token := range list.tokens {
		text, common := t.texts[token], list.common[k]
		if done >= 0 && common >= done {
			if token < len(ok) {
				ok[token] = true
			}
			continue
		}
		done = -1
		if common >= len(states) {
			continue // it starts with what did not fit for the token before
		}
		states = states[:common+1]
		fits := true
		for d := common; d < len(text); d++ {
			if g.lazy && slices.Contains(states[d], nil) {
				done = d
				break
			}
			next := advance(states[d], text[d])
			if len(next) == 0 {
				fits = false
				break
			}
			states = append(states, next)
		}
		if fits && token < len(ok) {
			ok[token] = true
		}
	}
}

// take follows the text of a token that the model has written.
func (g *guide) take(text []byte) {
	if g.active {
		for i, b := range text {
			if g.lazy && slices.Contains(g.alts, nil) {
				g.stop(text[i:])
				return
			}
			g.alts = advance(g.alts, b)
			if len(g.alts) == 0 {
				g.stop(text[i+1:])
				return
			}
		}
		if g.lazy && slices.Contains(g.alts, nil) {
			g.stop(nil)
		}
		return
	}
	if !g.lazy || g.never {
		return
	}
	g.seen = append(g.seen, text...)
	if g.atStart {
		rest := bytes.TrimLeft(g.seen, " \t\r\n")
		if len(rest) == 0 {
			return
		}
		if !bytes.HasPrefix(rest, g.trigger) {
			if !bytes.HasPrefix(g.trigger, rest) {
				g.never = true
			}
			return
		}
		g.seen = rest
	}
	i := bytes.Index(g.seen, g.trigger)
	if i < 0 {
		return
	}
	rest := g.seen[i+len(g.trigger):]
	if g.include {
		rest = g.seen[i:]
	}
	g.active, g.alts, g.seen = true, start(g.s, "", ""), nil
	g.take(slices.Clone(rest))
}

// stop ends a lazy guide; the rest of the text may be the start of the next trigger.
func (g *guide) stop(rest []byte) {
	g.active, g.alts = false, nil
	if g.atStart {
		g.never = true
		return
	}
	g.take(slices.Clone(rest))
}
