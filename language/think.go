package language

import (
	"strings"
	"unicode"
)

// Models such as SmolLM3, Qwen3 and the distilled DeepSeek-R1 think before they answer and
// write their thoughts between <think> and </think> at the start.
const (
	thinkOpen  = "<think>"
	thinkClose = "</think>"
)

// thinking divides the pieces of an answer into the thoughts at its start and the answer.
type thinking struct {
	state int    // undecided, in the thoughts, or in the answer
	held  string // text that may still be part of a mark
	trim  bool   // white space at the start of the answer is left out
}

const (
	undecided = iota
	inThought
	inAnswer
)

// newThinking returns a thinking for an answer whose prompt may already have opened the
// thoughts.
func newThinking(open bool) *thinking {
	if open {
		return &thinking{state: inThought}
	}
	return &thinking{}
}

// add takes the next piece and returns what of it is certainly thought and answer.
func (t *thinking) add(piece string) (thought, text string) {
	t.held += piece
	if t.state == undecided {
		start := strings.TrimLeftFunc(t.held, unicode.IsSpace)
		switch {
		case strings.HasPrefix(start, thinkOpen):
			t.state, t.held = inThought, start[len(thinkOpen):]
		case strings.HasPrefix(thinkOpen, start):
			return "", "" // perhaps the start of the mark
		default:
			t.state = inAnswer
		}
	}
	if t.state == inThought {
		if i := strings.Index(t.held, thinkClose); i >= 0 {
			thought, t.held = t.held[:i], t.held[i+len(thinkClose):]
			t.state, t.trim = inAnswer, true
		} else {
			keep := 0
			for n := min(len(thinkClose)-1, len(t.held)); n > 0; n-- {
				if strings.HasSuffix(t.held, thinkClose[:n]) {
					keep = n
					break
				}
			}
			thought, t.held = t.held[:len(t.held)-keep], t.held[len(t.held)-keep:]
			return thought, ""
		}
	}
	if t.trim {
		if t.held = strings.TrimLeftFunc(t.held, unicode.IsSpace); t.held == "" {
			return thought, ""
		}
		t.trim = false
	}
	text, t.held = t.held, ""
	return thought, text
}

// finish returns what is still held.
func (t *thinking) finish() (thought, text string) {
	held := t.held
	t.held = ""
	if t.state == inThought {
		return held, ""
	}
	if t.trim {
		held = strings.TrimLeftFunc(held, unicode.IsSpace)
	}
	return "", held
}

// divideThought divides a whole answer into thoughts and answer.
func divideThought(all string, open bool) (thought, text string) {
	t := newThinking(open)
	th, tx := t.add(all)
	th2, tx2 := t.finish()
	return th + th2, tx + tx2
}

// opensThought reports whether the prompt ends with the mark that starts the thoughts, so
// that the model writes only their end.
func (m *Model) opensThought(tokens []int) bool {
	id, ok := m.words.Token(thinkOpen)
	if !ok {
		return false
	}
	for i := len(tokens) - 1; i >= max(0, len(tokens)-4); i-- {
		if tokens[i] == id {
			return true
		}
		if strings.TrimSpace(string(m.words.Bytes(tokens[i]))) != "" {
			return false
		}
	}
	return false
}
