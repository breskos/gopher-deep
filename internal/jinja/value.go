package jinja

import (
	"encoding/json"
	"fmt"
	"math"
	"slices"
	"strconv"
	"strings"
)

// value is one of: nil (None), bool, int, float64, text, *list, *dict, *namespace, undefined,
// callable.
type value interface{}

// seg is a piece of text, written by the template (lit) or from outside.
type seg struct {
	s   string
	lit bool
}

// text is a string of Python, in pieces of different origin.
type text []seg

func literal(s string) text { return text{{s, true}} }
func foreign(s string) text { return text{{s, false}} }

func (t text) String() string {
	if len(t) == 1 {
		return t[0].s
	}
	var b strings.Builder
	for _, s := range t {
		b.WriteString(s.s)
	}
	return b.String()
}

// lit reports whether all of t comes from the template.
func (t text) lit() bool {
	for _, s := range t {
		if !s.lit && s.s != "" {
			return false
		}
	}
	return true
}

// derived is the result of an operation on t: written by the template only if all of t was.
func (t text) derived(s string) text {
	return text{{s, t.lit()}}
}

func (t text) concat(u text) text { return merge(t, u) }

// merge joins texts in linear time and joins neighbouring pieces of the same origin.
func merge(parts ...text) text {
	out := text{}
	var b strings.Builder
	lit, open := false, false
	flush := func() {
		if b.Len() > 0 {
			out = append(out, seg{b.String(), lit})
			b.Reset()
		}
	}
	for _, p := range parts {
		for _, s := range p {
			if s.s == "" {
				continue
			}
			if open && s.lit != lit {
				flush()
			}
			lit, open = s.lit, true
			b.WriteString(s.s)
		}
	}
	flush()
	return out
}

// size is the length of t in bytes.
func (t text) size() int {
	n := 0
	for _, s := range t {
		n += len(s.s)
	}
	return n
}

// trimSpace removes white space at both ends and keeps the origin of the rest.
func (t text) trim(cutset string) text {
	out := slices.Clone(t)
	for len(out) > 0 {
		out[0].s = strings.TrimLeft(out[0].s, cutset)
		if out[0].s != "" {
			break
		}
		out = out[1:]
	}
	for len(out) > 0 {
		n := len(out) - 1
		out[n].s = strings.TrimRight(out[n].s, cutset)
		if out[n].s != "" {
			break
		}
		out = out[:n]
	}
	return out
}

type list struct{ items []value }

type dict struct {
	keys   []string
	values map[string]value
}

func newDict() *dict { return &dict{values: map[string]value{}} }

func (d *dict) set(k string, v value) {
	if _, ok := d.values[k]; !ok {
		d.keys = append(d.keys, k)
	}
	d.values[k] = v
}

type namespace struct{ d *dict }

type undefined struct{ name string }

type callable func(args []value, kwargs map[string]value) (value, error)

// Trusted is a string that the caller writes as if the template had: bos_token, for example.
type Trusted string

// Pair is a key and value of an Object.
type Pair struct {
	Key   string
	Value any
}

// Object is a dict whose keys keep their order.
type Object []Pair

// convert turns a Go value into a value of the template. Strings are text from outside.
func convert(v any) (value, error) {
	switch v := v.(type) {
	case nil:
		return nil, nil
	case Trusted:
		return literal(string(v)), nil
	case string:
		return foreign(v), nil
	case bool, float64:
		return v, nil
	case int:
		return v, nil
	case int64:
		return int(v), nil
	case float32:
		return float64(v), nil
	case json.RawMessage:
		return fromJSON(v)
	case []any:
		l := &list{}
		for _, x := range v {
			c, err := convert(x)
			if err != nil {
				return nil, err
			}
			l.items = append(l.items, c)
		}
		return l, nil
	case Object:
		d := newDict()
		for _, p := range v {
			c, err := convert(p.Value)
			if err != nil {
				return nil, err
			}
			d.set(p.Key, c)
		}
		return d, nil
	case map[string]any:
		d := newDict()
		keys := make([]string, 0, len(v))
		for k := range v {
			keys = append(keys, k)
		}
		slices.Sort(keys)
		for _, k := range keys {
			c, err := convert(v[k])
			if err != nil {
				return nil, err
			}
			d.set(k, c)
		}
		return d, nil
	}
	return nil, fail("cannot use a value of type %T", v)
}

// fromJSON reads JSON and keeps the order of the keys.
func fromJSON(b []byte) (value, error) {
	dec := json.NewDecoder(strings.NewReader(string(b)))
	dec.UseNumber()
	v, err := readJSON(dec)
	if err != nil {
		return nil, fail("JSON: %v", err)
	}
	return v, nil
}

func readJSON(dec *json.Decoder) (value, error) {
	t, err := dec.Token()
	if err != nil {
		return nil, err
	}
	switch t := t.(type) {
	case json.Delim:
		if t == '[' {
			l := &list{}
			for dec.More() {
				v, err := readJSON(dec)
				if err != nil {
					return nil, err
				}
				l.items = append(l.items, v)
			}
			_, err := dec.Token()
			return l, err
		}
		d := newDict()
		for dec.More() {
			k, err := dec.Token()
			if err != nil {
				return nil, err
			}
			v, err := readJSON(dec)
			if err != nil {
				return nil, err
			}
			d.set(k.(string), v)
		}
		_, err := dec.Token()
		return d, err
	case json.Number:
		if n, err := t.Int64(); err == nil && !strings.ContainsAny(t.String(), ".eE") {
			return int(n), nil
		}
		f, err := t.Float64()
		return f, err
	case string:
		return foreign(t), nil
	}
	return t, nil // bool or nil
}

func truth(v value) bool {
	switch v := v.(type) {
	case nil, undefined:
		return false
	case bool:
		return v
	case int:
		return v != 0
	case float64:
		return v != 0
	case text:
		return v.String() != ""
	case *list:
		return len(v.items) > 0
	case *dict:
		return len(v.keys) > 0
	}
	return true
}

// str is str() of Python.
func str(v value) text {
	switch v := v.(type) {
	case text:
		return v
	case undefined:
		return nil
	}
	return literalOf(v, repr(v, false))
}

// literalOf marks the text of a value as foreign if any text inside it is.
func literalOf(v value, s string) text {
	if hasForeign(v) {
		return foreign(s)
	}
	return literal(s)
}

func hasForeign(v value) bool {
	switch v := v.(type) {
	case text:
		return !v.lit()
	case *list:
		return slices.ContainsFunc(v.items, hasForeign)
	case *dict:
		for _, k := range v.keys {
			if hasForeign(v.values[k]) {
				return true
			}
		}
	case *namespace:
		return hasForeign(v.d)
	}
	return false
}

// repr is repr() of Python; inner says that strings are quoted.
func repr(v value, inner bool) string {
	switch v := v.(type) {
	case nil:
		return "None"
	case undefined:
		return ""
	case bool:
		if v {
			return "True"
		}
		return "False"
	case int:
		return strconv.Itoa(v)
	case float64:
		return pyFloat(v)
	case text:
		if !inner {
			return v.String()
		}
		return pyQuote(v.String())
	case *list:
		parts := make([]string, len(v.items))
		for i, x := range v.items {
			parts[i] = repr(x, true)
		}
		return "[" + strings.Join(parts, ", ") + "]"
	case *dict:
		parts := make([]string, len(v.keys))
		for i, k := range v.keys {
			parts[i] = pyQuote(k) + ": " + repr(v.values[k], true)
		}
		return "{" + strings.Join(parts, ", ") + "}"
	case *namespace:
		return "<Namespace " + repr(v.d, true) + ">"
	}
	return fmt.Sprintf("<%T>", v)
}

func pyQuote(s string) string {
	q := "'"
	if strings.Contains(s, "'") && !strings.Contains(s, `"`) {
		q = `"`
	}
	var b strings.Builder
	b.WriteString(q)
	for _, r := range s {
		switch {
		case r == '\\':
			b.WriteString(`\\`)
		case string(r) == q:
			b.WriteString(`\` + q)
		case r == '\n':
			b.WriteString(`\n`)
		case r == '\t':
			b.WriteString(`\t`)
		case r == '\r':
			b.WriteString(`\r`)
		case r < 0x20 || r == 0x7f:
			fmt.Fprintf(&b, `\x%02x`, r)
		default:
			b.WriteRune(r)
		}
	}
	b.WriteString(q)
	return b.String()
}

// pyFloat writes a float as Python does.
func pyFloat(f float64) string {
	switch {
	case math.IsInf(f, 1):
		return "inf"
	case math.IsInf(f, -1):
		return "-inf"
	case math.IsNaN(f):
		return "nan"
	}
	e := strconv.FormatFloat(f, 'e', -1, 64) // d.ddde±xx
	mant, exp, _ := strings.Cut(e, "e")
	x, _ := strconv.Atoi(exp)
	if x < -4 || x >= 16 {
		sign := "+"
		if x < 0 {
			sign, x = "-", -x
		}
		return fmt.Sprintf("%se%s%02d", mant, sign, x)
	}
	s := strconv.FormatFloat(f, 'f', -1, 64)
	if !strings.Contains(s, ".") {
		s += ".0"
	}
	return s
}

// toJSON is json.dumps of Python as transformers calls it: ensure_ascii off, separators ", " and
// ": ", or "," and ": " with an indent.
func toJSON(v value, indent string, sortKeys bool, depth int, b *strings.Builder) error {
	nl := func(d int) {
		if indent != "" {
			b.WriteString("\n" + strings.Repeat(indent, d))
		}
	}
	sep := ", "
	if indent != "" {
		sep = ","
	}
	switch v := v.(type) {
	case nil, undefined:
		b.WriteString("null")
	case bool:
		b.WriteString(strconv.FormatBool(v))
	case int:
		b.WriteString(strconv.Itoa(v))
	case float64:
		switch {
		case math.IsInf(v, 1):
			b.WriteString("Infinity")
		case math.IsInf(v, -1):
			b.WriteString("-Infinity")
		case math.IsNaN(v):
			b.WriteString("NaN")
		default:
			b.WriteString(pyFloat(v))
		}
	case text:
		b.WriteString(jsonString(v.String()))
	case *list:
		if len(v.items) == 0 {
			b.WriteString("[]")
			return nil
		}
		b.WriteString("[")
		for i, x := range v.items {
			if i > 0 {
				b.WriteString(sep)
			}
			nl(depth + 1)
			if err := toJSON(x, indent, sortKeys, depth+1, b); err != nil {
				return err
			}
		}
		nl(depth)
		b.WriteString("]")
	case *dict, *namespace:
		d, _ := v.(*dict)
		if ns, ok := v.(*namespace); ok {
			d = ns.d
		}
		if len(d.keys) == 0 {
			b.WriteString("{}")
			return nil
		}
		keys := d.keys
		if sortKeys {
			keys = slices.Sorted(slices.Values(keys))
		}
		b.WriteString("{")
		for i, k := range keys {
			if i > 0 {
				b.WriteString(sep)
			}
			nl(depth + 1)
			b.WriteString(jsonString(k) + ": ")
			if err := toJSON(d.values[k], indent, sortKeys, depth+1, b); err != nil {
				return err
			}
		}
		nl(depth)
		b.WriteString("}")
	default:
		return fail("cannot write %s as JSON", typeName(v))
	}
	return nil
}

// jsonString quotes as Python's json with ensure_ascii off.
func jsonString(s string) string {
	var b strings.Builder
	b.WriteByte('"')
	for _, r := range s {
		switch r {
		case '"':
			b.WriteString(`\"`)
		case '\\':
			b.WriteString(`\\`)
		case '\n':
			b.WriteString(`\n`)
		case '\r':
			b.WriteString(`\r`)
		case '\t':
			b.WriteString(`\t`)
		case '\b':
			b.WriteString(`\b`)
		case '\f':
			b.WriteString(`\f`)
		default:
			if r < 0x20 {
				fmt.Fprintf(&b, `\u%04x`, r)
			} else {
				b.WriteRune(r)
			}
		}
	}
	b.WriteByte('"')
	return b.String()
}

func typeName(v value) string {
	switch v.(type) {
	case nil:
		return "None"
	case bool:
		return "bool"
	case int:
		return "int"
	case float64:
		return "float"
	case text:
		return "str"
	case *list:
		return "list"
	case *dict:
		return "dict"
	case *namespace:
		return "namespace"
	case undefined:
		return "undefined"
	case callable:
		return "function"
	}
	return fmt.Sprintf("%T", v)
}

// equal is == of Python.
func equal(a, b value) bool {
	switch a := a.(type) {
	case nil:
		return b == nil
	case undefined:
		_, ok := b.(undefined)
		return ok
	case bool:
		switch b := b.(type) {
		case bool:
			return a == b
		case int, float64:
			return equal(boolNum(a), b)
		}
		return false
	case int:
		switch b := b.(type) {
		case int:
			return a == b
		case float64:
			return float64(a) == b
		case bool:
			return a == boolNum(b)
		}
	case float64:
		switch b := b.(type) {
		case int:
			return a == float64(b)
		case float64:
			return a == b
		case bool:
			return a == float64(boolNum(b))
		}
	case text:
		bt, ok := b.(text)
		return ok && a.String() == bt.String()
	case *list:
		bl, ok := b.(*list)
		return ok && slices.EqualFunc(a.items, bl.items, equal)
	case *dict:
		bd, ok := b.(*dict)
		if !ok || len(a.keys) != len(bd.keys) {
			return false
		}
		for _, k := range a.keys {
			if v, ok := bd.values[k]; !ok || !equal(a.values[k], v) {
				return false
			}
		}
		return true
	}
	return false
}

func boolNum(b bool) int {
	if b {
		return 1
	}
	return 0
}

// number returns a value as float64 and whether it is an int, for arithmetic.
func number(v value) (float64, bool, bool) {
	switch v := v.(type) {
	case int:
		return float64(v), true, true
	case float64:
		return v, false, true
	case bool:
		return float64(boolNum(v)), true, true
	}
	return 0, false, false
}

// compare orders two values: -1, 0 or 1.
func compare(a, b value) (int, error) {
	if x, _, ok := number(a); ok {
		if y, _, ok := number(b); ok {
			switch {
			case x < y:
				return -1, nil
			case x > y:
				return 1, nil
			}
			return 0, nil
		}
	}
	if x, ok := a.(text); ok {
		if y, ok := b.(text); ok {
			return strings.Compare(x.String(), y.String()), nil
		}
	}
	if x, ok := a.(*list); ok {
		if y, ok := b.(*list); ok {
			for i := range min(len(x.items), len(y.items)) {
				if c, err := compare(x.items[i], y.items[i]); err != nil || c != 0 {
					return c, err
				}
			}
			return cmpInt(len(x.items), len(y.items)), nil
		}
	}
	return 0, fail("cannot compare %s with %s", typeName(a), typeName(b))
}

func cmpInt(a, b int) int {
	switch {
	case a < b:
		return -1
	case a > b:
		return 1
	}
	return 0
}

// items returns what a for loop goes through.
func items(v value) ([]value, error) {
	switch v := v.(type) {
	case nil, undefined:
		return nil, nil
	case *list:
		return slices.Clone(v.items), nil
	case *dict:
		out := make([]value, len(v.keys))
		for i, k := range v.keys {
			out[i] = foreign(k) // keys are names, never control tokens
		}
		return out, nil
	case text:
		var out []value
		for _, r := range v.String() {
			out = append(out, v.derived(string(r)))
		}
		return out, nil
	}
	return nil, fail("cannot loop over %s", typeName(v))
}
