package jinja

import (
	"errors"
	"math"
	"slices"
	"strconv"
	"strings"
	"time"
)

// Piece is a part of a rendered template.
type Piece struct {
	Text string
	// Template says that the template wrote the text itself; otherwise it comes from a
	// value given to Render.
	Template bool
}

// Options are what a template finds besides its variables.
type Options struct {
	// Now gives the time for strftime_now; nil uses time.Now.
	Now func() time.Time
}

// maxSteps limits loops and calls, so that no template runs forever; maxDepth limits
// macros that call themselves. maxText limits every string and the output, and maxWork the
// bytes of all strings that a template makes, so that a template from a model file can
// neither fill the memory nor keep the processor busy for long.
const (
	maxSteps = 1 << 20
	maxDepth = 100
	maxText  = 1 << 24
	maxWork  = 1 << 30
)

type scope struct {
	vars   map[string]value
	parent *scope
}

func (s *scope) lookup(name string) (value, bool) {
	for ; s != nil; s = s.parent {
		if v, ok := s.vars[name]; ok {
			return v, true
		}
	}
	return nil, false
}

type renderer struct {
	out   text
	steps int
	depth int
	work  int // bytes of strings made and written so far
	wrote int // bytes written
	opts  Options
}

// errLarge is returned when a template makes a string or an output larger than maxText.
func errLarge() error { return fail("the template writes too much") }

// charge counts what a value cost to make, and refuses values that are too large.
func (r *renderer) charge(v value, err error) (value, error) {
	if err != nil {
		return v, err
	}
	n := 0
	switch v := v.(type) {
	case text:
		if n = v.size() + len(v); v.size() > maxText {
			return nil, errLarge()
		}
	case *list:
		if n = len(v.items); n > maxSteps {
			return nil, fail("the template makes a list that is too long")
		}
	}
	if r.work += n; r.work > maxWork {
		return nil, fail("the template runs too long")
	}
	return v, nil
}

// emit writes t to the output.
func (r *renderer) emit(t text) error {
	if _, err := r.charge(t, nil); err != nil {
		return err
	}
	r.out = append(r.out, t...)
	if r.wrote += t.size(); r.wrote > maxText {
		return errLarge()
	}
	return nil
}

// errBreak and errContinue end an iteration of a loop.
var (
	errBreak    = errors.New("break")
	errContinue = errors.New("continue")
)

// Render runs the template with the variables. Strings among them, also inside lists and
// Objects, are text from outside unless they are Trusted; json.RawMessage is read as JSON.
func (t *Template) Render(vars map[string]any, opts Options) ([]Piece, error) {
	r := &renderer{opts: opts}
	if r.opts.Now == nil {
		r.opts.Now = time.Now
	}
	global := &scope{vars: map[string]value{}}
	r.globals(global)
	top := &scope{vars: map[string]value{}, parent: global}
	for k, v := range vars {
		c, err := convert(v)
		if err != nil {
			return nil, err
		}
		top.vars[k] = c
	}
	if err := r.run(t.body, top); err != nil {
		if errors.Is(err, errBreak) || errors.Is(err, errContinue) {
			return nil, fail("break or continue outside of a loop")
		}
		return nil, err
	}
	out := make([]Piece, 0, len(r.out))
	for _, s := range r.out.concat(nil) {
		out = append(out, Piece{s.s, s.lit})
	}
	return out, nil
}

func (r *renderer) step() error {
	if r.steps++; r.steps > maxSteps {
		return fail("the template runs too long")
	}
	return nil
}

func (r *renderer) run(nodes []node, s *scope) error {
	for _, n := range nodes {
		if err := r.exec(n, s); err != nil {
			return err
		}
	}
	return nil
}

func (r *renderer) exec(n node, s *scope) error {
	switch n := n.(type) {
	case textNode:
		return r.emit(literal(n.text))
	case outputNode:
		v, err := r.eval(n.e, s)
		if err != nil {
			return err
		}
		return r.emit(str(v))
	case *ifNode:
		for i, c := range n.conds {
			v, err := r.eval(c, s)
			if err != nil {
				return err
			}
			if truth(v) {
				return r.run(n.bodies[i], s)
			}
		}
		if len(n.bodies) > len(n.conds) {
			return r.run(n.bodies[len(n.conds)], s)
		}
	case *forNode:
		return r.loop(n, s)
	case setNode:
		return r.set(n, s)
	case *macroNode:
		s.vars[n.name] = r.macro(n, s)
	case breakNode:
		return errBreak
	case continueNode:
		return errContinue
	case filterNode:
		if n.filter == nil {
			return r.run(n.body, s)
		}
		saved := r.out
		r.out = nil
		if err := r.run(n.body, s); err != nil {
			return err
		}
		body := r.out
		r.out = saved
		v, err := r.filter(n.filter.name, body, n.filter.args, n.filter.kwargs, s)
		if err != nil {
			return err
		}
		return r.emit(str(v))
	}
	return nil
}

func (r *renderer) loop(n *forNode, s *scope) error {
	seq, err := r.eval(n.seq, s)
	if err != nil {
		return err
	}
	all, err := items(seq)
	if err != nil {
		return err
	}
	// The scope of an item is made when its turn comes, so that a long loop keeps only
	// its items, not a scope for each of them.
	chosen := all
	if n.cond != nil {
		chosen = nil
		for _, x := range all {
			inner := &scope{vars: map[string]value{}, parent: s}
			if err := assign(inner, n.names, x); err != nil {
				return err
			}
			c, err := r.eval(n.cond, inner)
			if err != nil {
				return err
			}
			if truth(c) {
				chosen = append(chosen, x)
			}
		}
	}
	if len(chosen) == 0 {
		return r.run(n.els, s)
	}
	for i, x := range chosen {
		if err := r.step(); err != nil {
			return err
		}
		inner := &scope{vars: map[string]value{}, parent: s}
		if err := assign(inner, n.names, x); err != nil {
			return err
		}
		l := newDict()
		l.set("index", i+1)
		l.set("index0", i)
		l.set("revindex", len(chosen)-i)
		l.set("revindex0", len(chosen)-i-1)
		l.set("first", i == 0)
		l.set("last", i == len(chosen)-1)
		l.set("length", len(chosen))
		l.set("depth", 1)
		l.set("depth0", 0)
		var prev, next value = undefined{"previtem"}, undefined{"nextitem"}
		if i > 0 {
			prev = chosen[i-1]
		}
		if i < len(chosen)-1 {
			next = chosen[i+1]
		}
		l.set("previtem", prev)
		l.set("nextitem", next)
		l.set("cycle", callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) == 0 {
				return nil, fail("loop.cycle needs values")
			}
			return args[i%len(args)], nil
		}))
		inner.vars["loop"] = l
		err := r.run(n.body, inner)
		if errors.Is(err, errBreak) {
			break
		}
		if err != nil && !errors.Is(err, errContinue) {
			return err
		}
	}
	return nil
}

func assign(s *scope, names []string, x value) error {
	if len(names) == 1 {
		s.vars[names[0]] = x
		return nil
	}
	parts, err := items(x)
	if err != nil || len(parts) != len(names) {
		return fail("cannot unpack %s into %d names", typeName(x), len(names))
	}
	for i, n := range names {
		s.vars[n] = parts[i]
	}
	return nil
}

func (r *renderer) set(n setNode, s *scope) error {
	var v value
	if n.body != nil {
		saved := r.out
		r.out = nil
		if err := r.run(n.body, s); err != nil {
			return err
		}
		v, r.out = r.out.concat(nil), saved
	} else {
		var err error
		if v, err = r.eval(n.value, s); err != nil {
			return err
		}
	}
	switch t := n.target.(type) {
	case nil: // {% do %}
	case nameExpr:
		s.vars[string(t)] = v
	case tupleExpr:
		names := make([]string, len(t))
		for i, e := range t {
			names[i] = string(e.(nameExpr))
		}
		return assign(s, names, v)
	case *attrExpr:
		obj, err := r.eval(t.x, s)
		if err != nil {
			return err
		}
		ns, ok := obj.(*namespace)
		if !ok {
			return fail("cannot set an attribute of %s", typeName(obj))
		}
		ns.d.set(t.name, v)
	}
	return nil
}

func (r *renderer) macro(n *macroNode, defined *scope) callable {
	return func(args []value, kwargs map[string]value) (value, error) {
		if r.depth++; r.depth > maxDepth {
			return nil, fail("macros call each other too deeply")
		}
		defer func() { r.depth-- }()
		inner := &scope{vars: map[string]value{}, parent: defined}
		for i, p := range n.params {
			switch {
			case i < len(args):
				inner.vars[p] = args[i]
			case kwargs[p] != nil:
				inner.vars[p] = kwargs[p]
			case n.defaults[i] != nil:
				v, err := r.eval(n.defaults[i], defined)
				if err != nil {
					return nil, err
				}
				inner.vars[p] = v
			default:
				inner.vars[p] = undefined{p}
			}
		}
		saved := r.out
		r.out = nil
		if err := r.run(n.body, inner); err != nil {
			return nil, err
		}
		out := r.out.concat(nil)
		r.out = saved
		return out, nil
	}
}

func (r *renderer) eval(e expr, s *scope) (value, error) {
	switch e := e.(type) {
	case constExpr:
		return e.v, nil
	case nameExpr:
		if v, ok := s.lookup(string(e)); ok {
			return v, nil
		}
		return undefined{string(e)}, nil
	case listExpr:
		l := &list{}
		for _, x := range e {
			v, err := r.eval(x, s)
			if err != nil {
				return nil, err
			}
			l.items = append(l.items, v)
		}
		return l, nil
	case tupleExpr:
		return r.eval(listExpr(e), s)
	case dictExpr:
		d := newDict()
		for i, k := range e.keys {
			kv, err := r.eval(k, s)
			if err != nil {
				return nil, err
			}
			v, err := r.eval(e.values[i], s)
			if err != nil {
				return nil, err
			}
			d.set(str(kv).String(), v)
		}
		return d, nil
	case *attrExpr:
		x, err := r.eval(e.x, s)
		if err != nil {
			return nil, err
		}
		return attribute(x, e.name)
	case indexExpr:
		x, err := r.eval(e.x, s)
		if err != nil {
			return nil, err
		}
		i, err := r.eval(e.index, s)
		if err != nil {
			return nil, err
		}
		return index(x, i)
	case sliceExpr:
		return r.charge(r.slice(e, s))
	case *callExpr:
		return r.charge(r.call(e, s))
	case *filterExpr:
		x, err := r.eval(e.x, s)
		if err != nil {
			return nil, err
		}
		return r.charge(r.filter(e.name, x, e.args, e.kwargs, s))
	case *testExpr:
		x, err := r.eval(e.x, s)
		if err != nil {
			return nil, err
		}
		args, err := r.evalAll(e.args, s)
		if err != nil {
			return nil, err
		}
		ok, err := test(e.name, x, args, s)
		return ok != e.not, err
	case unaryExpr:
		x, err := r.eval(e.x, s)
		if err != nil {
			return nil, err
		}
		switch e.op {
		case "not":
			return !truth(x), nil
		case "-":
			switch x := x.(type) {
			case int:
				return -x, nil
			case float64:
				return -x, nil
			}
			return nil, fail("cannot negate %s", typeName(x))
		}
		return x, nil
	case binaryExpr:
		return r.charge(r.binary(e, s))
	case condExpr:
		c, err := r.eval(e.cond, s)
		if err != nil {
			return nil, err
		}
		if truth(c) {
			return r.eval(e.yes, s)
		}
		return r.eval(e.no, s)
	}
	return nil, fail("cannot evaluate %T", e)
}

func (r *renderer) evalAll(es []expr, s *scope) ([]value, error) {
	out := make([]value, len(es))
	for i, e := range es {
		v, err := r.eval(e, s)
		if err != nil {
			return nil, err
		}
		out[i] = v
	}
	return out, nil
}

func (r *renderer) kwargs(kws []kwarg, s *scope) (map[string]value, error) {
	out := map[string]value{}
	for _, kw := range kws {
		v, err := r.eval(kw.value, s)
		if err != nil {
			return nil, err
		}
		out[kw.name] = v
	}
	return out, nil
}

func (r *renderer) binary(e binaryExpr, s *scope) (value, error) {
	l, err := r.eval(e.l, s)
	if err != nil {
		return nil, err
	}
	switch e.op {
	case "and":
		if !truth(l) {
			return l, nil
		}
		return r.eval(e.r, s)
	case "or":
		if truth(l) {
			return l, nil
		}
		return r.eval(e.r, s)
	}
	rv, err := r.eval(e.r, s)
	if err != nil {
		return nil, err
	}
	switch e.op {
	case "==":
		return equal(l, rv), nil
	case "!=":
		return !equal(l, rv), nil
	case "<", ">", "<=", ">=":
		c, err := compare(l, rv)
		if err != nil {
			return nil, err
		}
		return map[string]bool{"<": c < 0, ">": c > 0, "<=": c <= 0, ">=": c >= 0}[e.op], nil
	case "in", "not in":
		ok, err := contains(rv, l)
		return ok == (e.op == "in"), err
	case "~":
		a, b := str(l), str(rv)
		if a.size()+b.size() > maxText {
			return nil, errLarge()
		}
		return a.concat(b), nil
	}
	return arithmetic(e.op, l, rv)
}

func contains(container, x value) (bool, error) {
	switch c := container.(type) {
	case text:
		t, ok := x.(text)
		if !ok {
			return false, fail("'in <string>' needs a string, not %s", typeName(x))
		}
		return strings.Contains(c.String(), t.String()), nil
	case *list:
		return slices.ContainsFunc(c.items, func(v value) bool { return equal(v, x) }), nil
	case *dict:
		t, ok := x.(text)
		if !ok {
			return false, nil
		}
		_, ok = c.values[t.String()]
		return ok, nil
	case *namespace:
		return contains(c.d, x)
	case undefined, nil:
		return false, nil
	}
	return false, fail("'in' needs a container, not %s", typeName(container))
}

func arithmetic(op string, l, r value) (value, error) {
	if op == "+" {
		switch a := l.(type) {
		case text:
			if b, ok := r.(text); ok {
				if a.size()+b.size() > maxText {
					return nil, errLarge()
				}
				return a.concat(b), nil
			}
		case *list:
			if b, ok := r.(*list); ok {
				if len(a.items)+len(b.items) > maxSteps {
					return nil, fail("the template makes a list that is too long")
				}
				return &list{append(slices.Clone(a.items), b.items...)}, nil
			}
		}
	}
	if op == "*" {
		if a, ok := l.(text); ok {
			if n, ok := r.(int); ok {
				if n > 0 && a.size() > maxText/n {
					return nil, errLarge()
				}
				return a.derived(strings.Repeat(a.String(), max(n, 0))), nil
			}
		}
		if a, ok := l.(*list); ok {
			if n, ok := r.(int); ok {
				if n > 0 && len(a.items) > maxSteps/n {
					return nil, fail("the template makes a list that is too long")
				}
				out := &list{}
				for range max(n, 0) {
					out.items = append(out.items, a.items...)
				}
				return out, nil
			}
		}
	}
	x, xi, ok1 := number(l)
	y, yi, ok2 := number(r)
	if !ok1 || !ok2 {
		return nil, fail("cannot compute %s %s %s", typeName(l), op, typeName(r))
	}
	ints := xi && yi
	var f float64
	switch op {
	case "+":
		f = x + y
	case "-":
		f = x - y
	case "*":
		f = x * y
	case "/":
		if y == 0 {
			return nil, fail("division by zero")
		}
		return x / y, nil
	case "//":
		if y == 0 {
			return nil, fail("division by zero")
		}
		f = math.Floor(x / y)
	case "%":
		if y == 0 {
			return nil, fail("division by zero")
		}
		f = x - y*math.Floor(x/y)
	case "**":
		f = math.Pow(x, y)
		if ints && y < 0 {
			return f, nil
		}
	}
	if ints {
		return int(f), nil
	}
	return f, nil
}

func attribute(x value, name string) (value, error) {
	switch x := x.(type) {
	case *dict:
		if v, ok := x.values[name]; ok {
			return v, nil
		}
		if m := dictMethod(x, name); m != nil {
			return m, nil
		}
		return undefined{name}, nil
	case *namespace:
		if v, ok := x.d.values[name]; ok {
			return v, nil
		}
		return undefined{name}, nil
	case text:
		if m := textMethod(x, name); m != nil {
			return m, nil
		}
	case *list:
		if m := listMethod(x, name); m != nil {
			return m, nil
		}
	case undefined:
		return nil, fail("%q is undefined", x.name)
	case nil:
		return nil, fail("None has no attribute %q", name)
	}
	return undefined{name}, nil
}

func index(x, i value) (value, error) {
	switch x := x.(type) {
	case *dict:
		k, ok := i.(text)
		if !ok {
			k = str(i)
		}
		if v, ok := x.values[k.String()]; ok {
			return v, nil
		}
		return undefined{k.String()}, nil
	case *namespace:
		return index(x.d, i)
	case *list:
		n, ok := i.(int)
		if !ok {
			return nil, fail("list index must be an int, not %s", typeName(i))
		}
		if n < 0 {
			n += len(x.items)
		}
		if n < 0 || n >= len(x.items) {
			return undefined{"index"}, nil
		}
		return x.items[n], nil
	case text:
		n, ok := i.(int)
		if !ok {
			return nil, fail("string index must be an int, not %s", typeName(i))
		}
		rs := []rune(x.String())
		if n < 0 {
			n += len(rs)
		}
		if n < 0 || n >= len(rs) {
			return undefined{"index"}, nil
		}
		return x.derived(string(rs[n])), nil
	case undefined:
		return nil, fail("%q is undefined", x.name)
	}
	if t, ok := i.(text); ok {
		return attribute(x, t.String())
	}
	return nil, fail("cannot index %s", typeName(x))
}

func (r *renderer) slice(e sliceExpr, s *scope) (value, error) {
	x, err := r.eval(e.x, s)
	if err != nil {
		return nil, err
	}
	var bounds [3]*int
	for i, b := range []expr{e.lo, e.hi, e.step} {
		if b == nil {
			continue
		}
		v, err := r.eval(b, s)
		if err != nil {
			return nil, err
		}
		if v == nil {
			continue
		}
		n, ok := v.(int)
		if !ok {
			return nil, fail("slice bounds must be ints")
		}
		bounds[i] = &n
	}
	var elems []value
	var t text
	switch x := x.(type) {
	case *list:
		elems = x.items
	case text:
		t = x
		for _, c := range x.String() {
			elems = append(elems, string(c))
		}
	case undefined, nil:
		return &list{}, nil
	default:
		return nil, fail("cannot slice %s", typeName(x))
	}
	picked := pyslice(len(elems), bounds)
	if t != nil {
		var b strings.Builder
		for _, i := range picked {
			b.WriteString(elems[i].(string))
		}
		return t.derived(b.String()), nil
	}
	out := &list{}
	for _, i := range picked {
		out.items = append(out.items, elems[i])
	}
	return out, nil
}

// pyslice returns the indices of a[lo:hi:step] in Python.
func pyslice(n int, b [3]*int) []int {
	step := 1
	if b[2] != nil && *b[2] != 0 {
		step = *b[2]
	}
	clamp := func(p *int, def int) int {
		if p == nil {
			return def
		}
		v := *p
		if v < 0 {
			v += n
		}
		if step > 0 {
			return min(max(v, 0), n)
		}
		return min(max(v, -1), n-1)
	}
	var out []int
	if step > 0 {
		for i := clamp(b[0], 0); i < clamp(b[1], n); i += step {
			out = append(out, i)
		}
	} else {
		for i := clamp(b[0], n-1); i > clamp(b[1], -1); i += step {
			out = append(out, i)
		}
	}
	return out
}

func (r *renderer) call(e *callExpr, s *scope) (value, error) {
	fn, err := r.eval(e.fn, s)
	if err != nil {
		return nil, err
	}
	args, err := r.evalAll(e.args, s)
	if err != nil {
		return nil, err
	}
	kwargs, err := r.kwargs(e.kwargs, s)
	if err != nil {
		return nil, err
	}
	f, ok := fn.(callable)
	if !ok {
		if u, ok := fn.(undefined); ok {
			return nil, fail("%q is undefined", u.name)
		}
		return nil, fail("cannot call %s", typeName(fn))
	}
	if err := r.step(); err != nil {
		return nil, err
	}
	return f(args, kwargs)
}

func (r *renderer) globals(g *scope) {
	g.vars["raise_exception"] = callable(func(args []value, _ map[string]value) (value, error) {
		msg := "raise_exception"
		if len(args) > 0 {
			msg = str(args[0]).String()
		}
		return nil, &Raised{msg}
	})
	g.vars["strftime_now"] = callable(func(args []value, _ map[string]value) (value, error) {
		if len(args) != 1 {
			return nil, fail("strftime_now needs a format")
		}
		return literal(strftime(r.opts.Now(), str(args[0]).String())), nil
	})
	g.vars["namespace"] = callable(func(args []value, kwargs map[string]value) (value, error) {
		ns := &namespace{newDict()}
		if len(args) == 1 {
			if d, ok := args[0].(*dict); ok {
				for _, k := range d.keys {
					ns.d.set(k, d.values[k])
				}
			}
		}
		for _, k := range slices.Sorted(mapKeys(kwargs)) {
			ns.d.set(k, kwargs[k])
		}
		return ns, nil
	})
	g.vars["range"] = callable(func(args []value, _ map[string]value) (value, error) {
		var b [3]int
		b[2] = 1
		for i, a := range args {
			n, ok := a.(int)
			if !ok || i > 2 {
				return nil, fail("range needs up to three ints")
			}
			b[i] = n
		}
		switch len(args) {
		case 0:
			return nil, fail("range needs an int")
		case 1:
			b[0], b[1] = 0, b[0]
		}
		if b[2] == 0 {
			return nil, fail("range with a step of 0")
		}
		out := &list{}
		for i := b[0]; b[2] > 0 && i < b[1] || b[2] < 0 && i > b[1]; i += b[2] {
			if len(out.items) >= maxSteps {
				return nil, fail("range is too long")
			}
			out.items = append(out.items, i)
		}
		return out, nil
	})
	g.vars["dict"] = callable(func(args []value, kwargs map[string]value) (value, error) {
		d := newDict()
		if len(args) == 1 {
			if src, ok := args[0].(*dict); ok {
				for _, k := range src.keys {
					d.set(k, src.values[k])
				}
			}
		}
		for _, k := range slices.Sorted(mapKeys(kwargs)) {
			d.set(k, kwargs[k])
		}
		return d, nil
	})
	g.vars["len"] = callable(func(args []value, _ map[string]value) (value, error) {
		if len(args) != 1 {
			return nil, fail("len needs one value")
		}
		return length(args[0])
	})
}

// Raised is the error of raise_exception in a template: the template refuses the
// conversation, and Message says why.
type Raised struct{ Message string }

func (e *Raised) Error() string { return "jinja: the template refuses: " + e.Message }

// Is lets errors.Is find ErrTemplate.
func (e *Raised) Is(target error) bool { return target == ErrTemplate }

func mapKeys(m map[string]value) func(func(string) bool) {
	return func(yield func(string) bool) {
		for k := range m {
			if !yield(k) {
				return
			}
		}
	}
}

func length(v value) (value, error) {
	switch v := v.(type) {
	case text:
		return len([]rune(v.String())), nil
	case *list:
		return len(v.items), nil
	case *dict:
		return len(v.keys), nil
	case undefined, nil:
		return 0, nil
	}
	return nil, fail("%s has no length", typeName(v))
}

// strftime formats a time as the function of C does, for the usual directives.
func strftime(t time.Time, format string) string {
	var b strings.Builder
	for i := 0; i < len(format); i++ {
		c := format[i]
		if c != '%' || i+1 == len(format) {
			b.WriteByte(c)
			continue
		}
		i++
		pad := true
		if format[i] == '-' && i+1 < len(format) {
			pad = false
			i++
		}
		num := func(n, width int) {
			s := strconv.Itoa(n)
			if pad {
				for len(s) < width {
					s = "0" + s
				}
			}
			b.WriteString(s)
		}
		switch format[i] {
		case 'Y':
			b.WriteString(strconv.Itoa(t.Year()))
		case 'y':
			num(t.Year()%100, 2)
		case 'm':
			num(int(t.Month()), 2)
		case 'd':
			num(t.Day(), 2)
		case 'e':
			s := strconv.Itoa(t.Day())
			if len(s) == 1 && pad {
				s = " " + s
			}
			b.WriteString(s)
		case 'H':
			num(t.Hour(), 2)
		case 'I':
			num((t.Hour()+11)%12+1, 2)
		case 'M':
			num(t.Minute(), 2)
		case 'S':
			num(t.Second(), 2)
		case 'p':
			b.WriteString(t.Format("PM"))
		case 'B':
			b.WriteString(t.Month().String())
		case 'b', 'h':
			b.WriteString(t.Month().String()[:3])
		case 'A':
			b.WriteString(t.Weekday().String())
		case 'a':
			b.WriteString(t.Weekday().String()[:3])
		case 'j':
			num(t.YearDay(), 3)
		case 'Z':
			b.WriteString(t.Format("MST"))
		case 'z':
			b.WriteString(t.Format("-0700"))
		case '%':
			b.WriteByte('%')
		default:
			b.WriteByte('%')
			b.WriteByte(format[i])
		}
	}
	return b.String()
}
