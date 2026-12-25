// Package jinja runs the templates in which language models describe their conversations,
// written in the language Jinja as transformers and llama.cpp read them: trim_blocks and
// lstrip_blocks are on, and the functions raise_exception and strftime_now exist.
//
// It covers the part of Jinja that such templates use: output, if, for with loop and else,
// set with namespaces, macros, filters, tests, the methods of strings, lists and dicts that
// Python offers, and the operators of Python. Values that come from outside are text of
// people: the result keeps them apart from what the template itself writes, so that a
// caller can treat only the latter as control tokens.
package jinja

import (
	"errors"
	"fmt"
	"regexp"
	"strconv"
	"strings"
	"unicode"
)

var rawEnd = regexp.MustCompile(`\{%[-+]?\s*endraw\s*[-+]?%\}`)

// ErrTemplate reports a template that cannot be read or run.
var ErrTemplate = errors.New("jinja")

func fail(format string, args ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{ErrTemplate}, args...)...)
}

// Template is a parsed template.
type Template struct {
	body []node
}

// node is a statement or a piece of text.
type node interface{}

type (
	textNode   struct{ text string }
	outputNode struct{ e expr }
	ifNode     struct {
		conds  []expr
		bodies [][]node // one more than conds if there is an else
	}
	forNode struct {
		names []string
		seq   expr
		cond  expr
		body  []node
		els   []node
	}
	setNode struct {
		target expr // name, attribute or tuple of names
		value  expr
		body   []node // {% set x %}…{% endset %}
	}
	macroNode struct {
		name     string
		params   []string
		defaults []expr
		body     []node
	}
	breakNode    struct{}
	continueNode struct{}
	filterNode   struct {
		filter *filterExpr // its value is ignored
		body   []node
	}
)

// Parse reads a template.
func Parse(src string) (*Template, error) {
	// As Jinja does: line breaks become \n, and the last one of the source goes.
	src = strings.ReplaceAll(strings.ReplaceAll(src, "\r\n", "\n"), "\r", "\n")
	src = strings.TrimSuffix(src, "\n")
	toks, err := lex(src)
	if err != nil {
		return nil, err
	}
	p := &parser{toks: toks}
	body, end, err := p.nodes()
	if err != nil {
		return nil, err
	}
	if end != "" {
		return nil, fail("unexpected {%% %s %%}", end)
	}
	return &Template{body: body}, nil
}

// token kinds of the outer level
const (
	tText = iota
	tOutput
	tBlock
)

type token struct {
	kind int
	text string // the text, or the inside of a tag
	line int
}

// lex divides a template into texts and tags and applies the rules for white space.
func lex(src string) ([]token, error) {
	var toks []token
	line := 1
	trimNext := false // remove white space at the start of the next text
	for len(src) > 0 {
		i := strings.Index(src, "{")
		for i >= 0 && i+1 < len(src) && !strings.ContainsRune("{%#", rune(src[i+1])) {
			j := strings.Index(src[i+1:], "{")
			if j < 0 {
				i = -1
				break
			}
			i += j + 1
		}
		if i < 0 || i+1 >= len(src) {
			toks = appendText(toks, src, trimNext, line)
			break
		}
		text, rest := src[:i], src[i:]
		open := rest[1]
		inner := rest[2:]
		stripBefore := strings.HasPrefix(inner, "-")
		keep := strings.HasPrefix(inner, "+")
		if stripBefore || keep {
			inner = inner[1:]
		}
		if stripBefore {
			text = strings.TrimRightFunc(text, unicode.IsSpace)
		} else if open != '{' && !keep {
			text = lstrip(text) // lstrip_blocks
		}
		toks = appendText(toks, text, trimNext, line)
		line += strings.Count(src[:i], "\n")
		closing := map[byte]string{'{': "}}", '%': "%}", '#': "#}"}[open]
		var end int
		if open == '#' {
			end = strings.Index(inner, closing)
		} else {
			end = closingTag(inner, closing)
		}
		if end < 0 {
			return nil, fail("line %d: %s{ without its end", line, string(open))
		}
		body := inner[:end]
		after := inner[end+2:]
		trimNext = false
		if strings.HasSuffix(body, "-") {
			body, trimNext = body[:len(body)-1], true
		} else if strings.HasSuffix(body, "+") && open != '{' {
			body = body[:len(body)-1]
		} else if open != '{' && strings.HasPrefix(after, "\n") {
			after = after[1:] // trim_blocks
		}
		line += strings.Count(rest[:len(rest)-len(after)], "\n")
		switch open {
		case '{':
			toks = append(toks, token{tOutput, body, line})
		case '%':
			if name, _ := split(strings.TrimSpace(body)); name == "raw" {
				end := rawEnd.FindStringIndex(after)
				if end == nil {
					return nil, fail("line %d: raw without endraw", line)
				}
				raw := after[:end[0]]
				if strings.Contains(after[end[0]:end[1]], "{%-") {
					raw = strings.TrimRightFunc(raw, unicode.IsSpace)
				}
				toks = appendText(toks, raw, trimNext, line)
				trimNext = strings.Contains(after[end[0]:end[1]], "-%}")
				src = after[end[1]:]
				continue
			}
			toks = append(toks, token{tBlock, body, line})
		}
		src = after
	}
	return toks, nil
}

func appendText(toks []token, text string, trim bool, line int) []token {
	if trim {
		text = strings.TrimLeftFunc(text, unicode.IsSpace)
	}
	if text == "" {
		return toks
	}
	return append(toks, token{tText, text, line})
}

// lstrip removes spaces and tabs between the last line break and a tag.
func lstrip(text string) string {
	i := len(text)
	for i > 0 && (text[i-1] == ' ' || text[i-1] == '\t') {
		i--
	}
	if i == 0 || text[i-1] == '\n' {
		return text[:i]
	}
	return text
}

// closingTag finds the end of a tag, outside of strings.
func closingTag(s, closing string) int {
	var quote byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case quote != 0:
			if c == '\\' {
				i++
			} else if c == quote {
				quote = 0
			}
		case c == '\'' || c == '"':
			quote = c
		case strings.HasPrefix(s[i:], closing):
			return i
		}
	}
	return -1
}

func split(s string) (string, string) {
	i := strings.IndexFunc(s, func(r rune) bool { return !(unicode.IsLetter(r) || r == '_' || unicode.IsDigit(r)) })
	if i < 0 {
		return s, ""
	}
	return s[:i], strings.TrimSpace(s[i:])
}

type parser struct {
	toks []token
	pos  int
}

// nodes reads nodes up to a block tag that it does not know, which it returns.
func (p *parser) nodes() ([]node, string, error) {
	var out []node
	for p.pos < len(p.toks) {
		t := p.toks[p.pos]
		p.pos++
		switch t.kind {
		case tText:
			out = append(out, textNode{t.text})
		case tOutput:
			e, err := parseExpr(t.text)
			if err != nil {
				return nil, "", fmt.Errorf("line %d: %w", t.line, err)
			}
			out = append(out, outputNode{e})
		case tBlock:
			n, end, err := p.block(t)
			if err != nil {
				return nil, "", fmt.Errorf("line %d: %w", t.line, err)
			}
			if end != "" {
				p.pos--
				return out, end, nil
			}
			if n != nil {
				out = append(out, n)
			}
		}
	}
	return out, "", nil
}

// until reads nodes up to one of the given tags and returns its name and the rest of it.
func (p *parser) until(names ...string) ([]node, string, string, error) {
	body, end, err := p.nodes()
	if err != nil {
		return nil, "", "", err
	}
	for _, n := range names {
		if end == n {
			_, rest := split(strings.TrimSpace(p.toks[p.pos].text))
			p.pos++
			if rest != "" && end != "elif" {
				return nil, "", "", fail("{%% %s %%} takes nothing more", end)
			}
			return body, end, rest, nil
		}
	}
	if end == "" {
		return nil, "", "", fail("missing {%% %s %%}", names[len(names)-1])
	}
	return nil, "", "", fail("unexpected {%% %s %%}", end)
}

var ends = map[string]bool{"endif": true, "elif": true, "else": true, "endfor": true, "endset": true,
	"endmacro": true, "endfilter": true, "endgeneration": true, "endcall": true}

func (p *parser) block(t token) (node, string, error) {
	name, rest := split(strings.TrimSpace(t.text))
	if ends[name] {
		return nil, name, nil
	}
	switch name {
	case "if":
		return p.ifBlock(rest)
	case "for":
		return p.forBlock(rest)
	case "set":
		return p.setBlock(rest)
	case "macro":
		return p.macroBlock(rest)
	case "break", "continue":
		if rest != "" {
			return nil, "", fail("{%% %s %%} takes nothing more", name)
		}
		if name == "break" {
			return breakNode{}, "", nil
		}
		return continueNode{}, "", nil
	case "generation":
		body, _, _, err := p.until("endgeneration")
		return filterNode{body: body}, "", err
	case "filter":
		e, err := parseExpr("x|" + rest)
		if err != nil {
			return nil, "", err
		}
		body, _, _, err := p.until("endfilter")
		f, _ := e.(*filterExpr)
		return filterNode{filter: f, body: body}, "", err
	case "do":
		e, err := parseExpr(rest)
		if err != nil {
			return nil, "", err
		}
		return setNode{value: e}, "", nil
	}
	return nil, "", fail("unknown tag %q", name)
}

func (p *parser) ifBlock(cond string) (node, string, error) {
	n := &ifNode{}
	for {
		e, err := parseExpr(cond)
		if err != nil {
			return nil, "", err
		}
		body, end, rest, err := p.until("elif", "else", "endif")
		if err != nil {
			return nil, "", err
		}
		n.conds, n.bodies = append(n.conds, e), append(n.bodies, body)
		switch end {
		case "elif":
			cond = rest
			continue
		case "else":
			body, _, _, err := p.until("endif")
			if err != nil {
				return nil, "", err
			}
			n.bodies = append(n.bodies, body)
		}
		return n, "", nil
	}
}

func (p *parser) forBlock(head string) (node, string, error) {
	in := findWord(head, "in")
	if in < 0 {
		return nil, "", fail("for without in: %q", head)
	}
	n := &forNode{}
	for _, v := range strings.Split(head[:in], ",") {
		v = strings.TrimSpace(strings.Trim(strings.TrimSpace(v), "()"))
		if !isName(v) {
			return nil, "", fail("for over %q", head[:in])
		}
		n.names = append(n.names, v)
	}
	seq := head[in+2:]
	if i := findWord(seq, "if"); i >= 0 {
		c, err := parseExpr(seq[i+2:])
		if err != nil {
			return nil, "", err
		}
		n.cond, seq = c, seq[:i]
	}
	if i := findWord(seq, "recursive"); i >= 0 {
		return nil, "", fail("recursive loops are not supported")
	}
	var err error
	if n.seq, err = parseExpr(seq); err != nil {
		return nil, "", err
	}
	body, end, _, err := p.until("else", "endfor")
	if err != nil {
		return nil, "", err
	}
	n.body = body
	if end == "else" {
		if n.els, _, _, err = p.until("endfor"); err != nil {
			return nil, "", err
		}
	}
	return n, "", nil
}

func (p *parser) setBlock(rest string) (node, string, error) {
	eq := assignment(rest)
	if eq < 0 {
		target, err := parseTarget(rest)
		if err != nil {
			return nil, "", err
		}
		body, _, _, err := p.until("endset")
		return setNode{target: target, body: body}, "", err
	}
	target, err := parseTarget(rest[:eq])
	if err != nil {
		return nil, "", err
	}
	value, err := parseExpr(rest[eq+1:])
	if err != nil {
		return nil, "", err
	}
	return setNode{target: target, value: value}, "", nil
}

func (p *parser) macroBlock(rest string) (node, string, error) {
	e, err := parseExpr(rest)
	if err != nil {
		return nil, "", err
	}
	call, ok := e.(*callExpr)
	if !ok {
		return nil, "", fail("macro %q", rest)
	}
	fn, ok := call.fn.(nameExpr)
	if !ok {
		return nil, "", fail("macro %q", rest)
	}
	n := &macroNode{name: string(fn)}
	for _, a := range call.args {
		name, ok := a.(nameExpr)
		if !ok {
			return nil, "", fail("parameter of macro %q", rest)
		}
		n.params, n.defaults = append(n.params, string(name)), append(n.defaults, nil)
	}
	for _, kw := range call.kwargs {
		n.params, n.defaults = append(n.params, kw.name), append(n.defaults, kw.value)
	}
	if n.body, _, _, err = p.until("endmacro"); err != nil {
		return nil, "", err
	}
	return n, "", nil
}

// assignment finds the = of a set; the target before it has no strings or comparisons.
func assignment(s string) int { return strings.IndexByte(s, '=') }

// findWord finds a keyword outside of strings and brackets.
func findWord(s, word string) int {
	depth := 0
	var quote byte
	for i := 0; i < len(s); i++ {
		c := s[i]
		switch {
		case quote != 0:
			if c == '\\' {
				i++
			} else if c == quote {
				quote = 0
			}
		case c == '\'' || c == '"':
			quote = c
		case strings.ContainsRune("([{", rune(c)):
			depth++
		case strings.ContainsRune(")]}", rune(c)):
			depth--
		case depth == 0 && strings.HasPrefix(s[i:], word) && (i == 0 || !isWordByte(s[i-1])) &&
			(i+len(word) == len(s) || !isWordByte(s[i+len(word)])):
			return i
		}
	}
	return -1
}

func isWordByte(c byte) bool {
	return c == '_' || c >= 'a' && c <= 'z' || c >= 'A' && c <= 'Z' || c >= '0' && c <= '9'
}

func isName(s string) bool {
	if s == "" || s[0] >= '0' && s[0] <= '9' {
		return false
	}
	for i := range len(s) {
		if !isWordByte(s[i]) {
			return false
		}
	}
	return true
}

func parseTarget(s string) (expr, error) {
	s = strings.TrimSpace(s)
	if strings.Contains(s, ",") {
		var names tupleExpr
		for _, v := range strings.Split(strings.Trim(s, "()"), ",") {
			v = strings.TrimSpace(v)
			if !isName(v) {
				return nil, fail("set %q", s)
			}
			names = append(names, nameExpr(v))
		}
		return names, nil
	}
	e, err := parseExpr(s)
	if err != nil {
		return nil, err
	}
	switch e.(type) {
	case nameExpr, *attrExpr:
		return e, nil
	}
	return nil, fail("set %q", s)
}

// unquote reads a string literal of Python.
func unquote(s string) (string, error) {
	body := s[1 : len(s)-1]
	if !strings.ContainsRune(body, '\\') {
		return body, nil
	}
	var b strings.Builder
	for i := 0; i < len(body); i++ {
		c := body[i]
		if c != '\\' || i+1 == len(body) {
			b.WriteByte(c)
			continue
		}
		i++
		switch e := body[i]; e {
		case 'n':
			b.WriteByte('\n')
		case 't':
			b.WriteByte('\t')
		case 'r':
			b.WriteByte('\r')
		case 'b':
			b.WriteByte('\b')
		case 'f':
			b.WriteByte('\f')
		case 'v':
			b.WriteByte('\v')
		case 'a':
			b.WriteByte('\a')
		case '0':
			b.WriteByte(0)
		case '\\', '\'', '"':
			b.WriteByte(e)
		case 'u', 'x', 'U':
			n := map[byte]int{'x': 2, 'u': 4, 'U': 8}[e]
			if i+1+n > len(body) {
				return "", fail("escape in %s", s)
			}
			r, err := strconv.ParseUint(body[i+1:i+1+n], 16, 32)
			if err != nil {
				return "", fail("escape in %s", s)
			}
			b.WriteRune(rune(r))
			i += n
		default:
			b.WriteByte('\\')
			b.WriteByte(e)
		}
	}
	return b.String(), nil
}
