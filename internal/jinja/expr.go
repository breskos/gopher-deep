package jinja

import (
	"strconv"
	"strings"
)

type expr interface{}

type (
	nameExpr  string
	constExpr struct{ v value }
	listExpr  []expr
	tupleExpr []expr
	dictExpr  struct{ keys, values []expr }
	attrExpr  struct {
		x    expr
		name string
	}
	indexExpr struct{ x, index expr }
	sliceExpr struct{ x, lo, hi, step expr }
	kwarg     struct {
		name  string
		value expr
	}
	callExpr struct {
		fn     expr
		args   []expr
		kwargs []kwarg
	}
	filterExpr struct {
		x      expr
		name   string
		args   []expr
		kwargs []kwarg
	}
	testExpr struct {
		x    expr
		name string
		args []expr
		not  bool
	}
	unaryExpr struct {
		op string
		x  expr
	}
	binaryExpr struct {
		op   string
		l, r expr
	}
	condExpr struct{ cond, yes, no expr }
)

// lexeme kinds
const (
	kName = iota
	kNumber
	kString
	kOp
	kEnd
)

type lexeme struct {
	kind int
	text string
}

func lexExpr(s string) ([]lexeme, error) {
	var out []lexeme
	for i := 0; i < len(s); {
		c := s[i]
		switch {
		case c == ' ' || c == '\t' || c == '\n' || c == '\r':
			i++
		case c == '\'' || c == '"':
			j := i + 1
			for j < len(s) && s[j] != c {
				if s[j] == '\\' {
					j++
				}
				j++
			}
			if j >= len(s) {
				return nil, fail("string without end in %q", s)
			}
			out = append(out, lexeme{kString, s[i : j+1]})
			i = j + 1
		case c >= '0' && c <= '9':
			j := i
			for j < len(s) && (s[j] >= '0' && s[j] <= '9' || s[j] == '_' ||
				s[j] == '.' && j+1 < len(s) && s[j+1] >= '0' && s[j+1] <= '9' ||
				(s[j] == 'e' || s[j] == 'E') && j+1 < len(s) && (s[j+1] >= '0' && s[j+1] <= '9' || s[j+1] == '-' || s[j+1] == '+') ||
				(s[j] == '-' || s[j] == '+') && (s[j-1] == 'e' || s[j-1] == 'E')) {
				j++
			}
			out = append(out, lexeme{kNumber, s[i:j]})
			i = j
		case isWordByte(c):
			j := i
			for j < len(s) && isWordByte(s[j]) {
				j++
			}
			out = append(out, lexeme{kName, s[i:j]})
			i = j
		default:
			op := ""
			for _, o := range []string{"//", "**", "==", "!=", "<=", ">="} {
				if strings.HasPrefix(s[i:], o) {
					op = o
					break
				}
			}
			if op == "" {
				if !strings.ContainsRune("()[]{},:.|~+-*/%<>=", rune(c)) {
					return nil, fail("unexpected %q in %q", string(c), s)
				}
				op = string(c)
			}
			out = append(out, lexeme{kOp, op})
			i += len(op)
		}
	}
	return append(out, lexeme{kind: kEnd}), nil
}

type exprParser struct {
	l   []lexeme
	pos int
	src string
}

func parseExpr(s string) (expr, error) {
	l, err := lexExpr(s)
	if err != nil {
		return nil, err
	}
	p := &exprParser{l: l, src: s}
	e, err := p.tuple()
	if err != nil {
		return nil, err
	}
	if p.peek().kind != kEnd {
		return nil, fail("unexpected %q in %q", p.peek().text, s)
	}
	return e, nil
}

func (p *exprParser) peek() lexeme { return p.l[p.pos] }

func (p *exprParser) next() lexeme {
	t := p.l[p.pos]
	if t.kind != kEnd {
		p.pos++
	}
	return t
}

func (p *exprParser) is(text string) bool {
	t := p.peek()
	return (t.kind == kOp || t.kind == kName) && t.text == text
}

func (p *exprParser) accept(text string) bool {
	if p.is(text) {
		p.pos++
		return true
	}
	return false
}

func (p *exprParser) expect(text string) error {
	if !p.accept(text) {
		return fail("expected %q in %q", text, p.src)
	}
	return nil
}

// tuple reads an expression or a tuple without brackets.
func (p *exprParser) tuple() (expr, error) {
	e, err := p.cond()
	if err != nil || !p.is(",") {
		return e, err
	}
	t := tupleExpr{e}
	for p.accept(",") {
		if p.peek().kind == kEnd || p.is(")") {
			break
		}
		e, err := p.cond()
		if err != nil {
			return nil, err
		}
		t = append(t, e)
	}
	return t, nil
}

func (p *exprParser) cond() (expr, error) {
	e, err := p.or()
	if err != nil {
		return nil, err
	}
	for p.accept("if") {
		c, err := p.or()
		if err != nil {
			return nil, err
		}
		var no expr = constExpr{undefined{}}
		if p.accept("else") {
			if no, err = p.cond(); err != nil {
				return nil, err
			}
		}
		e = condExpr{c, e, no}
	}
	return e, nil
}

func (p *exprParser) or() (expr, error) {
	return p.binary(p.and, "or")
}

func (p *exprParser) and() (expr, error) {
	return p.binary(p.not, "and")
}

func (p *exprParser) not() (expr, error) {
	if p.accept("not") {
		x, err := p.not()
		return unaryExpr{"not", x}, err
	}
	return p.compare()
}

func (p *exprParser) compare() (expr, error) {
	e, err := p.math1()
	if err != nil {
		return nil, err
	}
	for {
		var op string
		switch t := p.peek(); {
		case t.kind == kOp && (t.text == "==" || t.text == "!=" || t.text == "<" || t.text == ">" || t.text == "<=" || t.text == ">="):
			op = t.text
			p.pos++
		case p.is("in"):
			op = "in"
			p.pos++
		case p.is("not") && p.l[p.pos+1].kind == kName && p.l[p.pos+1].text == "in":
			op = "not in"
			p.pos += 2
		default:
			return e, nil
		}
		r, err := p.math1()
		if err != nil {
			return nil, err
		}
		e = binaryExpr{op, e, r}
	}
}

func (p *exprParser) math1() (expr, error) { return p.binary(p.concat, "+", "-") }

func (p *exprParser) concat() (expr, error) { return p.binary(p.math2, "~") }

func (p *exprParser) math2() (expr, error) { return p.binary(p.pow, "*", "/", "//", "%") }

func (p *exprParser) pow() (expr, error) {
	return p.binary(func() (expr, error) { return p.unary(true) }, "**")
}

func (p *exprParser) binary(sub func() (expr, error), ops ...string) (expr, error) {
	e, err := sub()
	if err != nil {
		return nil, err
	}
	for {
		op := ""
		for _, o := range ops {
			if p.is(o) {
				op = o
			}
		}
		if op == "" {
			return e, nil
		}
		p.pos++
		r, err := sub()
		if err != nil {
			return nil, err
		}
		e = binaryExpr{op, e, r}
	}
}

// unary reads a value with its signs; as in Jinja, filters come after the sign: -3|abs is 3.
func (p *exprParser) unary(withFilters bool) (expr, error) {
	var x expr
	var err error
	if p.is("-") || p.is("+") {
		op := p.next().text
		if x, err = p.unary(false); err != nil {
			return nil, err
		}
		x = unaryExpr{op, x}
	} else {
		if x, err = p.primary(); err != nil {
			return nil, err
		}
		if x, err = p.postfix(x); err != nil {
			return nil, err
		}
	}
	if !withFilters {
		return x, nil
	}
	return p.filters(x)
}

func (p *exprParser) filters(x expr) (expr, error) {
	for {
		switch {
		case p.accept("|"):
			t := p.next()
			if t.kind != kName {
				return nil, fail("filter name expected in %q", p.src)
			}
			f := &filterExpr{x: x, name: t.text}
			for p.accept(".") { // filters with dots are not used, but names stay whole
				f.name += "." + p.next().text
			}
			if p.accept("(") {
				var err error
				if f.args, f.kwargs, err = p.arguments(); err != nil {
					return nil, err
				}
			}
			x = f
		case p.accept("is"):
			t := &testExpr{x: x, not: p.accept("not")}
			n := p.next()
			if n.kind != kName {
				return nil, fail("test name expected in %q", p.src)
			}
			t.name = n.text
			switch {
			case p.accept("("):
				args, _, err := p.arguments()
				if err != nil {
					return nil, err
				}
				t.args = args
			case p.peek().kind == kNumber || p.peek().kind == kString || p.peek().kind == kName && !isKeyword(p.peek().text):
				a, err := p.primary()
				if err != nil {
					return nil, err
				}
				if a, err = p.postfix(a); err != nil {
					return nil, err
				}
				t.args = []expr{a}
			}
			x = t
		default:
			return x, nil
		}
	}
}

func isKeyword(s string) bool {
	switch s {
	case "and", "or", "not", "in", "is", "if", "else":
		return true
	}
	return false
}

func (p *exprParser) postfix(x expr) (expr, error) {
	for {
		switch {
		case p.accept("."):
			t := p.next()
			if t.kind != kName && t.kind != kNumber {
				return nil, fail("attribute expected in %q", p.src)
			}
			x = &attrExpr{x, t.text}
		case p.accept("["):
			var parts [3]expr
			n := 0
			slice := false
			for !p.is("]") {
				if p.accept(":") {
					slice = true
					n++
					if n > 2 {
						return nil, fail("slice in %q", p.src)
					}
					continue
				}
				e, err := p.cond()
				if err != nil {
					return nil, err
				}
				parts[n] = e
			}
			p.pos++
			if slice {
				x = sliceExpr{x, parts[0], parts[1], parts[2]}
			} else if parts[0] == nil {
				return nil, fail("empty index in %q", p.src)
			} else {
				x = indexExpr{x, parts[0]}
			}
		case p.accept("("):
			args, kwargs, err := p.arguments()
			if err != nil {
				return nil, err
			}
			x = &callExpr{x, args, kwargs}
		default:
			return x, nil
		}
	}
}

// arguments reads arguments up to the closing bracket.
func (p *exprParser) arguments() ([]expr, []kwarg, error) {
	var args []expr
	var kwargs []kwarg
	for !p.accept(")") {
		if t := p.peek(); t.kind == kName && p.l[p.pos+1].kind == kOp && p.l[p.pos+1].text == "=" {
			p.pos += 2
			v, err := p.cond()
			if err != nil {
				return nil, nil, err
			}
			kwargs = append(kwargs, kwarg{t.text, v})
		} else {
			if p.peek().kind == kEnd {
				return nil, nil, fail("missing ) in %q", p.src)
			}
			v, err := p.cond()
			if err != nil {
				return nil, nil, err
			}
			args = append(args, v)
		}
		if !p.accept(",") {
			if err := p.expect(")"); err != nil {
				return nil, nil, err
			}
			break
		}
	}
	return args, kwargs, nil
}

func (p *exprParser) primary() (expr, error) {
	t := p.next()
	switch t.kind {
	case kNumber:
		s := strings.ReplaceAll(t.text, "_", "")
		if strings.ContainsAny(s, ".eE") {
			f, err := strconv.ParseFloat(s, 64)
			if err != nil {
				return nil, fail("number %q", t.text)
			}
			return constExpr{f}, nil
		}
		n, err := strconv.ParseInt(s, 10, 64)
		if err != nil {
			return nil, fail("number %q", t.text)
		}
		return constExpr{int(n)}, nil
	case kString:
		s, err := unquote(t.text)
		if err != nil {
			return nil, err
		}
		for p.peek().kind == kString { // adjacent strings are joined
			more, err := unquote(p.next().text)
			if err != nil {
				return nil, err
			}
			s += more
		}
		return constExpr{literal(s)}, nil
	case kName:
		switch t.text {
		case "true", "True":
			return constExpr{true}, nil
		case "false", "False":
			return constExpr{false}, nil
		case "none", "None":
			return constExpr{nil}, nil
		}
		return nameExpr(t.text), nil
	case kOp:
		switch t.text {
		case "(":
			if p.accept(")") {
				return tupleExpr{}, nil
			}
			e, err := p.tuple()
			if err != nil {
				return nil, err
			}
			return e, p.expect(")")
		case "[":
			var l listExpr
			for !p.accept("]") {
				e, err := p.cond()
				if err != nil {
					return nil, err
				}
				l = append(l, e)
				if !p.accept(",") {
					if err := p.expect("]"); err != nil {
						return nil, err
					}
					break
				}
			}
			return l, nil
		case "{":
			var d dictExpr
			for !p.accept("}") {
				k, err := p.cond()
				if err != nil {
					return nil, err
				}
				if err := p.expect(":"); err != nil {
					return nil, err
				}
				v, err := p.cond()
				if err != nil {
					return nil, err
				}
				d.keys, d.values = append(d.keys, k), append(d.values, v)
				if !p.accept(",") {
					if err := p.expect("}"); err != nil {
						return nil, err
					}
					break
				}
			}
			return d, nil
		}
	}
	return nil, fail("unexpected %q in %q", t.text, p.src)
}
