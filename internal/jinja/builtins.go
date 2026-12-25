package jinja

import (
	"html"
	"math"
	"slices"
	"strconv"
	"strings"
	"unicode"
)

const pySpace = " \t\n\r\x0b\x0c"

func (r *renderer) filter(name string, x value, argExprs []expr, kwExprs []kwarg, s *scope) (value, error) {
	args, err := r.evalAll(argExprs, s)
	if err != nil {
		return nil, err
	}
	kw, err := r.kwargs(kwExprs, s)
	if err != nil {
		return nil, err
	}
	arg := func(i int, key string, def value) value {
		if i >= 0 && i < len(args) {
			return args[i]
		}
		if v, ok := kw[key]; ok {
			return v
		}
		return def
	}
	switch name {
	case "trim", "strip":
		t := asText(x)
		cut := pySpace
		if c, ok := arg(0, "chars", nil).(text); ok {
			cut = c.String()
		}
		return t.trim(cut), nil
	case "tojson":
		indent := ""
		switch n := arg(0, "indent", nil).(type) {
		case int:
			if n > 1000 {
				return nil, fail("an indent of %d is too wide", n)
			}
			indent = strings.Repeat(" ", max(n, 0))
		case text:
			indent = n.String()
		}
		var b strings.Builder
		if err := toJSON(x, indent, truth(arg(-1, "sort_keys", false)), 0, &b); err != nil {
			return nil, err
		}
		return literalOf(x, b.String()), nil
	case "length", "count":
		return length(x)
	case "first", "last":
		all, err := items(x)
		if err != nil {
			return nil, err
		}
		if len(all) == 0 {
			return undefined{name}, nil
		}
		if name == "first" {
			return all[0], nil
		}
		return all[len(all)-1], nil
	case "join":
		all, err := items(x)
		if err != nil {
			return nil, err
		}
		sep := str(arg(0, "d", literal("")))
		attr, _ := arg(1, "attribute", nil).(text)
		parts := make([]text, 0, 2*len(all))
		for i, v := range all {
			if i > 0 {
				parts = append(parts, sep)
			}
			if attr != nil {
				if v, err = attribute(v, attr.String()); err != nil {
					return nil, err
				}
			}
			parts = append(parts, str(v))
		}
		return joined(parts)
	case "upper", "lower", "title", "capitalize":
		t := asText(x)
		return t.derived(caseOf(name, t.String())), nil
	case "replace":
		t := asText(x)
		if len(args) < 2 {
			return nil, fail("replace needs two strings")
		}
		n := -1
		if c, ok := arg(2, "count", nil).(int); ok {
			n = c
		}
		return replace(t, str(args[0]), str(args[1]), n)
	case "default", "d":
		def := arg(0, "default_value", literal(""))
		if _, ok := x.(undefined); ok || truth(arg(1, "boolean", false)) && !truth(x) {
			return def, nil
		}
		return x, nil
	case "list":
		all, err := items(x)
		return &list{all}, err
	case "string":
		return str(x), nil
	case "int":
		switch v := x.(type) {
		case int:
			return v, nil
		case float64:
			return int(v), nil
		case bool:
			return boolNum(v), nil
		case text:
			s := strings.TrimSpace(v.String())
			if n, err := strconv.Atoi(s); err == nil {
				return n, nil
			}
			if f, err := strconv.ParseFloat(s, 64); err == nil {
				return int(f), nil
			}
		}
		return arg(0, "default", 0), nil
	case "float":
		if f, _, ok := number(x); ok {
			return f, nil
		}
		if t, ok := x.(text); ok {
			if f, err := strconv.ParseFloat(strings.TrimSpace(t.String()), 64); err == nil {
				return f, nil
			}
		}
		return arg(0, "default", 0.0), nil
	case "abs":
		switch v := x.(type) {
		case int:
			return max(v, -v), nil
		case float64:
			return math.Abs(v), nil
		}
		return nil, fail("abs of %s", typeName(x))
	case "round":
		f, _, ok := number(x)
		if !ok {
			return nil, fail("round of %s", typeName(x))
		}
		p := 0
		if n, ok := arg(0, "precision", 0).(int); ok {
			p = n
		}
		m := math.Pow(10, float64(p))
		return math.RoundToEven(f*m) / m, nil
	case "items":
		d, ok := x.(*dict)
		if !ok {
			if _, u := x.(undefined); u {
				return &list{}, nil
			}
			return nil, fail("items of %s", typeName(x))
		}
		return dictItems(d), nil
	case "dictsort":
		d, ok := x.(*dict)
		if !ok {
			return nil, fail("dictsort of %s", typeName(x))
		}
		keys := slices.Sorted(slices.Values(d.keys))
		out := &list{}
		for _, k := range keys {
			out.items = append(out.items, &list{[]value{foreign(k), d.values[k]}})
		}
		return out, nil
	case "selectattr", "rejectattr", "select", "reject":
		return r.selectFilter(name, x, args, s)
	case "map":
		all, err := items(x)
		if err != nil {
			return nil, err
		}
		out := &list{}
		if a, ok := kw["attribute"].(text); ok {
			for _, v := range all {
				v, err := attribute(v, a.String())
				if err != nil {
					return nil, err
				}
				if _, u := v.(undefined); u && kw["default"] != nil {
					v = kw["default"]
				}
				out.items = append(out.items, v)
			}
			return out, nil
		}
		if len(args) == 0 {
			return nil, fail("map needs a filter or an attribute")
		}
		f := str(args[0]).String()
		for _, v := range all {
			y, err := r.filter(f, v, constExprs(args[1:]), nil, s)
			if err != nil {
				return nil, err
			}
			out.items = append(out.items, y)
		}
		return out, nil
	case "unique":
		all, err := items(x)
		if err != nil {
			return nil, err
		}
		out := &list{}
		for _, v := range all {
			if !slices.ContainsFunc(out.items, func(o value) bool { return equal(o, v) }) {
				out.items = append(out.items, v)
			}
		}
		return out, nil
	case "reverse":
		if t, ok := x.(text); ok {
			rs := []rune(t.String())
			slices.Reverse(rs)
			return t.derived(string(rs)), nil
		}
		all, err := items(x)
		slices.Reverse(all)
		return &list{all}, err
	case "sort":
		all, err := items(x)
		if err != nil {
			return nil, err
		}
		attr, _ := arg(2, "attribute", nil).(text)
		key := func(v value) value {
			if attr != nil {
				v, _ = attribute(v, attr.String())
			}
			return v
		}
		var cerr error
		slices.SortStableFunc(all, func(a, b value) int {
			c, err := compare(key(a), key(b))
			if err != nil {
				cerr = err
			}
			return c
		})
		if truth(arg(0, "reverse", false)) {
			slices.Reverse(all)
		}
		return &list{all}, cerr
	case "safe":
		return x, nil
	case "e", "escape":
		t := str(x)
		return t.derived(html.EscapeString(t.String())), nil
	case "indent":
		t := str(x)
		width := "    "
		switch w := arg(0, "width", 4).(type) {
		case int:
			if w > 1000 {
				return nil, fail("an indent of %d is too wide", w)
			}
			width = strings.Repeat(" ", max(w, 0))
		case text:
			width = w.String()
		}
		lines := strings.Split(t.String(), "\n")
		for i := range lines {
			if (i > 0 || truth(arg(1, "first", false))) && (lines[i] != "" || truth(arg(2, "blank", false))) {
				lines[i] = width + lines[i]
			}
		}
		return t.derived(strings.Join(lines, "\n")), nil
	case "wordcount":
		return len(strings.Fields(str(x).String())), nil
	case "batch", "slice":
		return nil, fail("filter %q is not supported", name)
	}
	return nil, fail("unknown filter %q", name)
}

func constExprs(vs []value) []expr {
	out := make([]expr, len(vs))
	for i, v := range vs {
		out[i] = constExpr{v}
	}
	return out
}

func (r *renderer) selectFilter(name string, x value, args []value, s *scope) (value, error) {
	all, err := items(x)
	if err != nil {
		return nil, err
	}
	byAttr := name == "selectattr" || name == "rejectattr"
	keep := name == "select" || name == "selectattr"
	out := &list{}
	for _, v := range all {
		subject := v
		rest := args
		if byAttr {
			if len(args) == 0 {
				return nil, fail("%s needs an attribute", name)
			}
			if subject, err = attribute(v, str(args[0]).String()); err != nil {
				return nil, err
			}
			rest = args[1:]
		}
		ok := truth(subject)
		if len(rest) > 0 {
			if ok, err = test(str(rest[0]).String(), subject, rest[1:], s); err != nil {
				return nil, err
			}
		}
		if ok == keep {
			out.items = append(out.items, v)
		}
	}
	return out, nil
}

func asText(x value) text {
	switch v := x.(type) {
	case text:
		return v
	case undefined, nil:
		return literal("")
	}
	return str(x)
}

func caseOf(name, s string) string {
	switch name {
	case "upper":
		return strings.ToUpper(s)
	case "lower":
		return strings.ToLower(s)
	case "capitalize":
		if s == "" {
			return s
		}
		rs := []rune(strings.ToLower(s))
		rs[0] = unicode.ToUpper(rs[0])
		return string(rs)
	}
	// title: the first letter of every word up, the rest down
	var b strings.Builder
	prev := false
	for _, r := range s {
		if unicode.IsLetter(r) {
			if prev {
				b.WriteRune(unicode.ToLower(r))
			} else {
				b.WriteRune(unicode.ToUpper(r))
			}
			prev = true
		} else {
			b.WriteRune(r)
			prev = false
		}
	}
	return b.String()
}

// replace replaces in t; the result is foreign where t or the new text was.
// joined joins texts, as join does; an empty result is a literal.
func joined(parts []text) (value, error) {
	n := 0
	for _, p := range parts {
		n += p.size()
	}
	if n > maxText {
		return nil, errLarge()
	}
	if out := merge(parts...); len(out) > 0 {
		return out, nil
	}
	return literal(""), nil
}

func replace(t, old, repl text, n int) (value, error) {
	s, o := t.String(), old.String()
	if !strings.Contains(s, o) && o != "" {
		return t, nil
	}
	count := strings.Count(s, o)
	if n >= 0 {
		count = min(count, n)
	}
	if grow := len(repl.String()) - len(o); grow > 0 && count > (maxText-len(s))/grow {
		return nil, errLarge()
	}
	if t.lit() && repl.lit() {
		return literal(strings.Replace(s, o, repl.String(), n)), nil
	}
	return foreign(strings.Replace(s, o, repl.String(), n)), nil
}

func dictItems(d *dict) *list {
	out := &list{}
	for _, k := range d.keys {
		out.items = append(out.items, &list{[]value{foreign(k), d.values[k]}})
	}
	return out
}

func test(name string, x value, args []value, s *scope) (bool, error) {
	_, isUndef := x.(undefined)
	arg := func() (value, error) {
		if len(args) == 0 {
			return nil, fail("test %q needs a value", name)
		}
		return args[0], nil
	}
	switch name {
	case "defined":
		return !isUndef, nil
	case "undefined":
		return isUndef, nil
	case "none":
		return x == nil, nil
	case "string":
		_, ok := x.(text)
		return ok, nil
	case "number":
		_, _, ok := number(x)
		_, b := x.(bool)
		return ok && !b, nil
	case "integer":
		_, ok := x.(int)
		return ok, nil
	case "float":
		_, ok := x.(float64)
		return ok, nil
	case "boolean":
		_, ok := x.(bool)
		return ok, nil
	case "true":
		return x == true, nil
	case "false":
		return x == false, nil
	case "mapping":
		switch x.(type) {
		case *dict, *namespace:
			return true, nil
		}
		return false, nil
	case "sequence", "iterable":
		switch x.(type) {
		case *list, text, *dict:
			return true, nil
		}
		return false, nil
	case "callable":
		_, ok := x.(callable)
		return ok, nil
	case "odd", "even", "divisibleby":
		n, ok := x.(int)
		if !ok {
			return false, fail("test %q needs an int", name)
		}
		switch name {
		case "odd":
			return n%2 != 0, nil
		case "even":
			return n%2 == 0, nil
		}
		a, err := arg()
		if err != nil {
			return false, err
		}
		d, ok := a.(int)
		if !ok || d == 0 {
			return false, fail("divisibleby needs an int other than 0")
		}
		return n%d == 0, nil
	case "equalto", "eq", "==", "sameas":
		a, err := arg()
		return err == nil && equal(x, a), err
	case "ne", "!=":
		a, err := arg()
		return err == nil && !equal(x, a), err
	case "lt", "le", "gt", "ge", "lessthan", "greaterthan", "<", "<=", ">", ">=":
		a, err := arg()
		if err != nil {
			return false, err
		}
		c, err := compare(x, a)
		switch name {
		case "lt", "lessthan", "<":
			return c < 0, err
		case "le", "<=":
			return c <= 0, err
		case "gt", "greaterthan", ">":
			return c > 0, err
		}
		return c >= 0, err
	case "in":
		a, err := arg()
		if err != nil {
			return false, err
		}
		return contains(a, x)
	case "lower", "upper":
		t, ok := x.(text)
		return ok && caseOf(name, t.String()) == t.String(), nil
	}
	return false, fail("unknown test %q", name)
}

// textMethod returns a method of a string of Python.
func textMethod(t text, name string) value {
	s := t.String()
	chars := func(args []value) string {
		if len(args) > 0 && args[0] != nil {
			return str(args[0]).String()
		}
		return pySpace
	}
	switch name {
	case "strip":
		return callable(func(args []value, _ map[string]value) (value, error) { return t.trim(chars(args)), nil })
	case "lstrip":
		return callable(func(args []value, _ map[string]value) (value, error) {
			return t.derived(strings.TrimLeft(s, chars(args))), nil
		})
	case "rstrip":
		return callable(func(args []value, _ map[string]value) (value, error) {
			return t.derived(strings.TrimRight(s, chars(args))), nil
		})
	case "upper", "lower", "title", "capitalize":
		return callable(func([]value, map[string]value) (value, error) { return t.derived(caseOf(name, s)), nil })
	case "startswith", "endswith":
		return callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) == 0 {
				return nil, fail("%s needs a string", name)
			}
			var cands []value
			if l, ok := args[0].(*list); ok {
				cands = l.items
			} else {
				cands = args[:1]
			}
			for _, c := range cands {
				p := str(c).String()
				if name == "startswith" && strings.HasPrefix(s, p) || name == "endswith" && strings.HasSuffix(s, p) {
					return true, nil
				}
			}
			return false, nil
		})
	case "split", "rsplit":
		return callable(func(args []value, kw map[string]value) (value, error) {
			n := -1
			if len(args) > 1 {
				n, _ = args[1].(int)
			} else if v, ok := kw["maxsplit"].(int); ok {
				n = v
			}
			var parts []string
			var sep value
			if len(args) > 0 {
				sep = args[0]
			} else if v, ok := kw["sep"]; ok {
				sep = v
			}
			if sep == nil {
				parts = strings.Fields(s)
				if n >= 0 && len(parts) > n+1 {
					// keep the rest whole, as Python does
					rest := strings.TrimLeft(s, pySpace)
					for range n {
						i := strings.IndexAny(rest, pySpace)
						rest = strings.TrimLeft(rest[i:], pySpace)
					}
					parts = append(parts[:n], strings.TrimRight(rest, pySpace))
				}
			} else {
				p := str(sep).String()
				if p == "" {
					return nil, fail("empty separator")
				}
				if name == "rsplit" && n >= 0 {
					parts = rsplit(s, p, n)
				} else {
					if n < 0 {
						n = -2
					}
					parts = strings.SplitN(s, p, n+1)
				}
			}
			out := &list{}
			for _, p := range parts {
				out.items = append(out.items, t.derived(p))
			}
			return out, nil
		})
	case "replace":
		return callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) < 2 {
				return nil, fail("replace needs two strings")
			}
			n := -1
			if len(args) > 2 {
				n, _ = args[2].(int)
			}
			return replace(t, str(args[0]), str(args[1]), n)
		})
	case "find", "rfind", "count", "index":
		return callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) == 0 {
				return nil, fail("%s needs a string", name)
			}
			sub := str(args[0]).String()
			var i int
			switch name {
			case "find", "index":
				i = strings.Index(s, sub)
			case "rfind":
				i = strings.LastIndex(s, sub)
			default:
				return strings.Count(s, sub), nil
			}
			if i >= 0 {
				i = len([]rune(s[:i]))
			} else if name == "index" {
				return nil, fail("substring not found")
			}
			return i, nil
		})
	case "join":
		return callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) == 0 {
				return nil, fail("join needs values")
			}
			all, err := items(args[0])
			if err != nil {
				return nil, err
			}
			parts := make([]text, 0, 2*len(all))
			for i, v := range all {
				if i > 0 {
					parts = append(parts, t)
				}
				parts = append(parts, str(v))
			}
			return joined(parts)
		})
	case "isdigit", "isalpha", "isspace", "isalnum", "islower", "isupper":
		return callable(func([]value, map[string]value) (value, error) {
			if s == "" {
				return false, nil
			}
			check := map[string]func(rune) bool{"isdigit": unicode.IsDigit, "isalpha": unicode.IsLetter,
				"isspace": unicode.IsSpace, "isalnum": func(r rune) bool { return unicode.IsLetter(r) || unicode.IsDigit(r) }}[name]
			if check == nil {
				return caseOf(name[2:], s) == s && strings.ContainsFunc(s, unicode.IsLetter), nil
			}
			for _, r := range s {
				if !check(r) {
					return false, nil
				}
			}
			return true, nil
		})
	case "format":
		return callable(func(args []value, _ map[string]value) (value, error) {
			out := s
			for _, a := range args {
				out = strings.Replace(out, "{}", str(a).String(), 1)
			}
			if t.lit() && !slices.ContainsFunc(args, hasForeign) {
				return literal(out), nil
			}
			return foreign(out), nil
		})
	}
	return nil
}

func rsplit(s, sep string, n int) []string {
	var out []string
	for n > 0 {
		i := strings.LastIndex(s, sep)
		if i < 0 {
			break
		}
		out = append([]string{s[i+len(sep):]}, out...)
		s = s[:i]
		n--
	}
	return append([]string{s}, out...)
}

func listMethod(l *list, name string) value {
	switch name {
	case "append":
		return callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) != 1 {
				return nil, fail("append needs one value")
			}
			l.items = append(l.items, args[0])
			return nil, nil
		})
	case "extend":
		return callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) != 1 {
				return nil, fail("extend needs one value")
			}
			more, err := items(args[0])
			l.items = append(l.items, more...)
			return nil, err
		})
	case "pop":
		return callable(func(args []value, _ map[string]value) (value, error) {
			i := len(l.items) - 1
			if len(args) > 0 {
				n, ok := args[0].(int)
				if !ok {
					return nil, fail("pop needs an int")
				}
				if i = n; i < 0 {
					i += len(l.items)
				}
			}
			if i < 0 || i >= len(l.items) {
				return nil, fail("pop from an empty list or out of range")
			}
			v := l.items[i]
			l.items = slices.Delete(l.items, i, i+1)
			return v, nil
		})
	case "index":
		return callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) == 0 {
				return nil, fail("index needs a value")
			}
			if i := slices.IndexFunc(l.items, func(v value) bool { return equal(v, args[0]) }); i >= 0 {
				return i, nil
			}
			return nil, fail("value not in list")
		})
	case "count":
		return callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) == 0 {
				return nil, fail("count needs a value")
			}
			n := 0
			for _, v := range l.items {
				if equal(v, args[0]) {
					n++
				}
			}
			return n, nil
		})
	}
	return nil
}

func dictMethod(d *dict, name string) value {
	switch name {
	case "items":
		return callable(func([]value, map[string]value) (value, error) { return dictItems(d), nil })
	case "keys":
		return callable(func([]value, map[string]value) (value, error) {
			out := &list{}
			for _, k := range d.keys {
				out.items = append(out.items, foreign(k))
			}
			return out, nil
		})
	case "values":
		return callable(func([]value, map[string]value) (value, error) {
			out := &list{}
			for _, k := range d.keys {
				out.items = append(out.items, d.values[k])
			}
			return out, nil
		})
	case "get":
		return callable(func(args []value, _ map[string]value) (value, error) {
			if len(args) == 0 {
				return nil, fail("get needs a key")
			}
			if v, ok := d.values[str(args[0]).String()]; ok {
				return v, nil
			}
			if len(args) > 1 {
				return args[1], nil
			}
			return nil, nil
		})
	case "update":
		return callable(func(args []value, kw map[string]value) (value, error) {
			if len(args) > 0 {
				if o, ok := args[0].(*dict); ok {
					for _, k := range o.keys {
						d.set(k, o.values[k])
					}
				}
			}
			for _, k := range slices.Sorted(mapKeys(kw)) {
				d.set(k, kw[k])
			}
			return nil, nil
		})
	}
	return nil
}
