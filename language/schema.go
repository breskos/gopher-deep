package language

import (
	"bytes"
	"encoding/json"
	"errors"
	"fmt"
	"math/bits"
	"slices"
	"strings"
)

// Schema describes the JSON that an answer must be, in the language JSON Schema. With it in
// Options.Schema, a model can write only tokens that keep the answer valid, so that a program
// can always read it.
//
// It knows type (also several), properties, required, additionalProperties, items, minItems,
// maxItems, minLength, maxLength, enum, const, anyOf, oneOf, allOf with one schema, nullable,
// and $ref to #, #/$defs/… and #/definitions/…. It ignores pattern, format, minimum, maximum
// and the other keywords that limit values but not their form. An object with properties may
// have only those, unless additionalProperties says otherwise; one without may have any. The
// properties may come in any order.
type Schema struct {
	root *shape
}

// ErrSchema tells that a JSON Schema is not possible.
var ErrSchema = errors.New("language: schema")

// shape is a compiled part of a schema.
type shape struct {
	kinds    uint8
	props    []prop
	required uint64 // one bit per property
	extra    *shape // the shape of other properties, nil for none
	items    *shape
	minItems int
	maxItems int // -1 for any number
	minLen   int
	maxLen   int      // -1 for any length
	literals [][]byte // enum and const: only these texts, if not nil
	anyOf    []*shape
}

// The kinds of JSON values.
const (
	kObject uint8 = 1 << iota
	kArray
	kString
	kNumber
	kInteger
	kBool
	kNull
	kAll = 1<<iota - 1
)

type prop struct {
	name string
	key  []byte // as JSON, with the quotes
	s    *shape
}

// anything is the shape of any JSON value.
var anything = func() *shape {
	s := &shape{kinds: kAll, maxItems: -1, maxLen: -1}
	s.extra, s.items = s, s
	return s
}()

// NewSchema compiles a JSON Schema.
func NewSchema(schema []byte) (*Schema, error) {
	var v any
	if err := json.Unmarshal(schema, &v); err != nil {
		return nil, fmt.Errorf("%w: %v", ErrSchema, err)
	}
	c := compiler{root: v, refs: map[string]*shape{}}
	s, err := c.compile(v)
	if err != nil {
		return nil, err
	}
	return &Schema{s}, nil
}

// mustSchema compiles a schema that this package writes itself.
func mustSchema(v any) *Schema {
	b, err := json.Marshal(v)
	if err != nil {
		panic(err)
	}
	s, err := NewSchema(b)
	if err != nil {
		panic(err)
	}
	return s
}

type compiler struct {
	root any
	refs map[string]*shape
}

func (c *compiler) fail(format string, args ...any) error {
	return fmt.Errorf("%w: "+format, append([]any{ErrSchema}, args...)...)
}

func (c *compiler) compile(v any) (*shape, error) {
	switch v := v.(type) {
	case bool:
		if !v {
			return nil, c.fail("the schema false allows nothing")
		}
		return anything, nil
	case map[string]any:
		return c.object(v)
	}
	return nil, c.fail("a schema must be an object or true, not %v", v)
}

func (c *compiler) object(m map[string]any) (*shape, error) {
	if ref, ok := m["$ref"].(string); ok {
		return c.ref(ref)
	}
	for _, name := range []string{"anyOf", "oneOf", "allOf"} {
		list, ok := m[name].([]any)
		if !ok {
			continue
		}
		if len(list) == 0 || name == "allOf" && len(list) > 1 {
			return nil, c.fail("%s needs schemas, allOf exactly one", name)
		}
		s := &shape{}
		for _, v := range list {
			alt, err := c.compile(v)
			if err != nil {
				return nil, err
			}
			s.anyOf = append(s.anyOf, alt)
		}
		if len(s.anyOf) == 1 {
			return s.anyOf[0], nil
		}
		return s, nil
	}
	s := &shape{maxItems: -1, maxLen: -1}
	if list, ok := m["enum"].([]any); ok {
		if len(list) == 0 {
			return nil, c.fail("enum is empty")
		}
		for _, v := range list {
			b, _ := json.Marshal(v)
			s.literals = append(s.literals, b)
		}
		return s, nil
	}
	if v, ok := m["const"]; ok {
		b, _ := json.Marshal(v)
		s.literals = [][]byte{b}
		return s, nil
	}
	if err := c.kinds(s, m); err != nil {
		return nil, err
	}
	if err := c.parts(s, m); err != nil {
		return nil, err
	}
	numbers := []struct {
		name string
		to   *int
	}{{"minItems", &s.minItems}, {"maxItems", &s.maxItems}, {"minLength", &s.minLen}, {"maxLength", &s.maxLen}}
	for _, n := range numbers {
		if v, ok := m[n.name]; ok {
			f, ok := v.(float64)
			if !ok || f < 0 || f != float64(int(f)) {
				return nil, c.fail("%s must be a whole number that is not negative", n.name)
			}
			*n.to = int(f)
		}
	}
	if s.maxItems >= 0 && s.maxItems < s.minItems || s.maxLen >= 0 && s.maxLen < s.minLen {
		return nil, c.fail("a maximum is smaller than its minimum")
	}
	return s, nil
}

// kinds reads type and nullable.
func (c *compiler) kinds(s *shape, m map[string]any) error {
	names := map[string]uint8{"object": kObject, "array": kArray, "string": kString, "number": kNumber | kInteger, "integer": kInteger, "boolean": kBool, "null": kNull}
	switch t := m["type"].(type) {
	case nil:
		_, props := m["properties"]
		_, extra := m["additionalProperties"]
		_, required := m["required"]
		_, items := m["items"]
		switch {
		case props || extra || required:
			s.kinds = kObject
		case items:
			s.kinds = kArray
		default:
			s.kinds = kAll
		}
	case string:
		if names[t] == 0 {
			return c.fail("the type %q is not known", t)
		}
		s.kinds = names[t]
	case []any:
		for _, v := range t {
			name, _ := v.(string)
			if names[name] == 0 {
				return c.fail("the type %v is not known", v)
			}
			s.kinds |= names[name]
		}
	default:
		return c.fail("type must be a name or a list of names")
	}
	if b, _ := m["nullable"].(bool); b {
		s.kinds |= kNull
	}
	return nil
}

// parts reads the properties of objects and the items of arrays.
func (c *compiler) parts(s *shape, m map[string]any) error {
	props, _ := m["properties"].(map[string]any)
	if len(props) > 64 {
		return c.fail("an object can have at most 64 properties, not %d", len(props))
	}
	names := make([]string, 0, len(props))
	for name := range props {
		names = append(names, name)
	}
	slices.Sort(names)
	for _, name := range names {
		p, err := c.compile(props[name])
		if err != nil {
			return err
		}
		key, _ := json.Marshal(name)
		s.props = append(s.props, prop{name, key, p})
	}
	required, _ := m["required"].([]any)
	for _, v := range required {
		name, _ := v.(string)
		i := slices.Index(names, name)
		if i < 0 {
			return c.fail("the required property %v is not among the properties", v)
		}
		s.required |= 1 << i
	}
	switch extra := m["additionalProperties"].(type) {
	case nil:
		if props == nil {
			s.extra = anything
		}
	case bool:
		if extra {
			s.extra = anything
		}
	default:
		e, err := c.compile(extra)
		if err != nil {
			return err
		}
		s.extra = e
	}
	s.items = anything
	if items, ok := m["items"]; ok {
		i, err := c.compile(items)
		if err != nil {
			return err
		}
		s.items = i
	}
	return nil
}

func (c *compiler) ref(ref string) (*shape, error) {
	if s, ok := c.refs[ref]; ok {
		return s, nil
	}
	var v any
	switch {
	case ref == "#":
		v = c.root
	case strings.HasPrefix(ref, "#/$defs/") || strings.HasPrefix(ref, "#/definitions/"):
		group, name, _ := strings.Cut(ref[2:], "/")
		defs, _ := c.root.(map[string]any)[group].(map[string]any)
		v = defs[name]
	}
	if v == nil {
		return nil, c.fail("the reference %q is not known", ref)
	}
	// A placeholder lets a schema refer to itself.
	s := &shape{}
	c.refs[ref] = s
	compiled, err := c.compile(v)
	if err != nil {
		return nil, err
	}
	*s = *compiled
	return s, nil
}

// frame is the state of one level of a JSON text that is being written. Frames do not change,
// so that alternatives can share them.
type frame struct {
	up   *frame
	kind uint8
	s    *shape
	step uint8
	n    int    // white space in a row, items of an array, characters of a string, position
	seen uint64 // properties of an object, or candidates of a key
	lits []int  // candidates of a literal
	key  []byte // a key of free choice, as JSON
	text []byte // the text of fText
	next *shape // of the value after the key of an object
	// more is the number of bytes that a character of a string still needs; the next one
	// lies between lo and hi.
	more   uint8
	lo, hi byte
}

// The kinds of frames.
const (
	fValue  = iota // a value of shape s comes
	fObject        // inside an object
	fKey           // a property of s with a candidate in seen, at position n
	fArray         // inside an array
	fString        // inside a string, n characters so far
	fNumber        // a number, in state step
	fLit           // one of lits, at position n
	fText          // exactly text, at position n
)

// The steps of objects, arrays and strings.
const (
	oOpen  = iota // after { or [
	oComma        // after ,
	oColon        // after a key
	oValue        // after the colon
	oAfter        // after a value
)

const (
	sNormal = iota
	sEscape
	sHex // 4 hexadecimal digits follow, n counts them in seen
)

// White space between the parts of JSON is one space or tab, or a line break followed by up
// to maxIndent spaces and tabs, as in the grammars of llama.cpp: small models otherwise fill
// their answers with it. newLine marks the line break in the count of a frame.
const (
	maxIndent = 20
	newLine   = 1 << 20
)

// maxNumber is the most characters of a number.
const maxNumber = 32

// maxAlternatives limits the ways in which a text can be read at the same time.
const maxAlternatives = 64

var (
	litTrue  = [][]byte{[]byte("true")}
	litFalse = [][]byte{[]byte("false")}
	litNull  = [][]byte{[]byte("null")}
)

func isSpace(b byte) bool { return b == ' ' || b == '\n' || b == '\t' || b == '\r' }

// start returns the frames of a document that holds a value of s, between the texts before
// and after.
func start(s *Schema, before, after string) []*frame {
	var f *frame
	if after != "" {
		f = &frame{kind: fText, text: []byte(after)}
	}
	f = &frame{up: f, kind: fValue, s: s.root}
	if before != "" {
		f = &frame{up: f, kind: fText, text: []byte(before)}
	}
	return []*frame{f}
}

// advance returns the ways in which the frames continue with b; nil among them is the end of the
// document. Alternatives that cannot continue disappear.
func advance(alts []*frame, b byte) []*frame {
	var out []*frame
	for _, f := range alts {
		if f != nil {
			out = f.feed(b, out)
		}
	}
	if len(out) > maxAlternatives {
		out = out[:maxAlternatives]
	}
	return out
}

// complete reports whether some alternative is a complete document.
func complete(alts []*frame) bool {
	for _, f := range alts {
		if f == nil || f.up == nil && f.ends() {
			return true
		}
	}
	return false
}

// ends reports whether the frame may end before the next character: numbers and literals.
func (f *frame) ends() bool {
	switch f.kind {
	case fNumber:
		return f.step == 1 || f.step == 2 || f.step == 4 || f.step == 7
	case fLit:
		return slices.ContainsFunc(f.lits, func(i int) bool { return len(f.s.literals[i]) == f.n })
	}
	return false
}

func (f *frame) with(change func(g *frame)) *frame {
	g := *f
	change(&g)
	return &g
}

// space continues a frame with white space, as far as it may go.
func (f *frame) space(b byte, out []*frame) ([]*frame, bool) {
	if !isSpace(b) {
		return out, false
	}
	count, broken := f.n&^newLine, f.n&newLine != 0
	switch {
	case b == '\n' && f.n == 0:
		out = append(out, f.with(func(g *frame) { g.n = newLine }))
	case (b == ' ' || b == '\t') && (broken && count < maxIndent || !broken && count == 0):
		out = append(out, f.with(func(g *frame) { g.n++ }))
	}
	return out, true
}

func (f *frame) feed(b byte, out []*frame) []*frame {
	if f.ends() {
		// The number or literal may be over, and b belongs to what follows.
		if f.up != nil {
			out = f.up.feed(b, out)
		}
	}
	switch f.kind {
	case fText:
		if f.text[f.n] == b {
			if f.n+1 == len(f.text) {
				return append(out, f.up)
			}
			return append(out, f.with(func(g *frame) { g.n++ }))
		}
	case fValue:
		if o, ok := f.space(b, out); ok {
			return o
		}
		return f.s.begin(f.up, b, out)
	case fObject:
		return f.object(b, out)
	case fKey:
		return f.keyOf(b, out)
	case fArray:
		return f.array(b, out)
	case fString:
		return f.str(b, out)
	case fNumber:
		return f.number(b, out)
	case fLit:
		lits := f.s.literals
		var keep []int
		for _, i := range f.lits {
			if f.n < len(lits[i]) && lits[i][f.n] == b {
				keep = append(keep, i)
			}
		}
		if len(keep) > 0 {
			out = append(out, f.with(func(g *frame) { g.lits, g.n = keep, g.n+1 }))
		}
	}
	return out
}

// begin starts a value of shape s with b, above the frame up.
func (s *shape) begin(up *frame, b byte, out []*frame) []*frame {
	if s.anyOf != nil {
		for _, alt := range s.anyOf {
			out = alt.begin(up, b, out)
		}
		return out
	}
	if s.literals != nil {
		f := &frame{up: up, kind: fLit, s: s, lits: make([]int, len(s.literals))}
		for i := range f.lits {
			f.lits[i] = i
		}
		return f.feed(b, out)
	}
	switch {
	case b == '{' && s.kinds&kObject != 0:
		return append(out, &frame{up: up, kind: fObject, s: s, step: oOpen})
	case b == '[' && s.kinds&kArray != 0:
		return append(out, &frame{up: up, kind: fArray, s: s, step: oOpen})
	case b == '"' && s.kinds&kString != 0:
		return append(out, &frame{up: up, kind: fString, s: s})
	case (b == '-' || b >= '0' && b <= '9') && s.kinds&(kNumber|kInteger) != 0:
		return (&frame{up: up, kind: fNumber, s: s}).number(b, out)
	case b == 't' && s.kinds&kBool != 0:
		return (&frame{up: up, kind: fLit, s: &shape{literals: litTrue}, lits: []int{0}}).feed(b, out)
	case b == 'f' && s.kinds&kBool != 0:
		return (&frame{up: up, kind: fLit, s: &shape{literals: litFalse}, lits: []int{0}}).feed(b, out)
	case b == 'n' && s.kinds&kNull != 0:
		return (&frame{up: up, kind: fLit, s: &shape{literals: litNull}, lits: []int{0}}).feed(b, out)
	}
	return out
}

// open returns the properties that may still come.
func (f *frame) open() uint64 {
	all := uint64(1)<<len(f.s.props) - 1
	return all &^ f.seen
}

func (f *frame) object(b byte, out []*frame) []*frame {
	s := f.s
	switch f.step {
	case oOpen, oComma:
		if o, ok := f.space(b, out); ok {
			return o
		}
		if b == '}' && f.step == oOpen && s.required&^f.seen == 0 {
			return append(out, f.up)
		}
		if b != '"' {
			return out
		}
		parent := f.with(func(g *frame) { g.n, g.step = 0, oColon })
		if open := f.open(); open != 0 {
			out = append(out, &frame{up: parent, kind: fKey, s: s, seen: open, n: 1})
		}
		if s.extra != nil {
			out = append(out, &frame{up: parent, kind: fString, s: anything, key: []byte{'"'}})
		}
		return out
	case oColon:
		if o, ok := f.space(b, out); ok {
			return o
		}
		if b == ':' {
			return append(out, f.with(func(g *frame) { g.n, g.step = 0, oValue }))
		}
	case oValue:
		if o, ok := f.space(b, out); ok {
			return o
		}
		parent := f.with(func(g *frame) { g.n, g.step, g.next = 0, oAfter, nil })
		return f.next.begin(parent, b, out)
	case oAfter:
		return f.afterValue(b, out)
	}
	return out
}

// afterValue is the object or array after one of its values.
func (f *frame) afterValue(b byte, out []*frame) []*frame {
	if o, ok := f.space(b, out); ok {
		return o
	}
	switch {
	case f.kind == fObject && b == ',' && (f.open() != 0 || f.s.extra != nil):
		return append(out, f.with(func(g *frame) { g.n, g.step = 0, oComma }))
	case f.kind == fObject && b == '}' && f.s.required&^f.seen == 0:
		return append(out, f.up)
	case f.kind == fArray && b == ',' && (f.s.maxItems < 0 || f.seen < uint64(f.s.maxItems)):
		return append(out, f.with(func(g *frame) { g.n, g.step = 0, oComma }))
	case f.kind == fArray && b == ']' && f.seen >= uint64(f.s.minItems):
		return append(out, f.up)
	}
	return out
}

// keyOf matches the key of a property; the candidates are in seen.
func (f *frame) keyOf(b byte, out []*frame) []*frame {
	var keep uint64
	done := -1
	for c := f.seen; c != 0; c &= c - 1 {
		i := bits.TrailingZeros64(c)
		key := f.s.props[i].key
		if f.n < len(key) && key[f.n] == b {
			keep |= 1 << i
			if f.n+1 == len(key) {
				done = i
			}
		}
	}
	if done >= 0 {
		return append(out, f.up.with(func(g *frame) { g.seen, g.next = g.seen|1<<done, f.s.props[done].s }))
	}
	if keep != 0 {
		out = append(out, f.with(func(g *frame) { g.seen, g.n = keep, g.n+1 }))
	}
	return out
}

func (f *frame) array(b byte, out []*frame) []*frame {
	if f.step == oAfter {
		return f.afterValue(b, out)
	}
	if o, ok := f.space(b, out); ok {
		return o
	}
	if b == ']' && f.step == oOpen && f.s.minItems == 0 {
		return append(out, f.up)
	}
	if f.step == oOpen && f.s.maxItems == 0 {
		return out
	}
	parent := f.with(func(g *frame) { g.n, g.step, g.seen = 0, oAfter, g.seen+1 })
	return f.s.items.begin(parent, b, out)
}

func (f *frame) str(b byte, out []*frame) []*frame {
	full := f.s.maxLen >= 0 && f.n >= f.s.maxLen
	next := func(change func(g *frame)) []*frame {
		g := f.with(change)
		if g.key != nil {
			g.key = append(slices.Clip(f.key), b)
		}
		return append(out, g)
	}
	switch f.step {
	case sNormal:
		if f.more > 0 {
			if b < f.lo || b > f.hi {
				return out
			}
			return next(func(g *frame) { g.more, g.lo, g.hi = g.more-1, 0x80, 0xBF })
		}
		switch {
		case b >= 0x80:
			more, lo, hi := utf8Start(b)
			if more == 0 || full {
				return out
			}
			return next(func(g *frame) { g.n, g.more, g.lo, g.hi = g.n+1, more, lo, hi })
		case b == '"':
			if f.n < f.s.minLen {
				return out
			}
			if f.key != nil {
				return f.closeKey(out)
			}
			return append(out, f.up)
		case b == '\\':
			if full {
				return out
			}
			return next(func(g *frame) { g.step = sEscape })
		case b < 0x20:
			return out
		}
		if full {
			return out
		}
		return next(func(g *frame) { g.n++ })
	case sEscape:
		if b == 'u' {
			return next(func(g *frame) { g.step, g.seen = sHex, 0 })
		}
		if strings.IndexByte(`"\/bfnrt`, b) >= 0 {
			return next(func(g *frame) { g.step, g.n = sNormal, g.n+1 })
		}
	case sHex:
		if b >= '0' && b <= '9' || b >= 'a' && b <= 'f' || b >= 'A' && b <= 'F' {
			if f.seen == 3 {
				return next(func(g *frame) { g.step, g.n = sNormal, g.n+1 })
			}
			return next(func(g *frame) { g.seen++ })
		}
	}
	return out
}

// closeKey ends a key of free choice. A key of a property is matched by fKey instead, so here
// it must be another one.
func (f *frame) closeKey(out []*frame) []*frame {
	var name string
	_ = json.Unmarshal(append(slices.Clip(f.key), '"'), &name) // the frames have checked it

	object := f.up
	if slices.ContainsFunc(object.s.props, func(p prop) bool { return p.name == name }) {
		return out
	}
	return append(out, object.with(func(g *frame) { g.next = object.s.extra }))
}

// utf8Start returns how many bytes follow the first byte of a character, and the range of the
// next one; zero for a byte that cannot start one.
func utf8Start(b byte) (more uint8, lo, hi byte) {
	switch {
	case b >= 0xC2 && b <= 0xDF:
		return 1, 0x80, 0xBF
	case b == 0xE0:
		return 2, 0xA0, 0xBF
	case b == 0xED:
		return 2, 0x80, 0x9F
	case b >= 0xE1 && b <= 0xEF:
		return 2, 0x80, 0xBF
	case b == 0xF0:
		return 3, 0x90, 0xBF
	case b >= 0xF1 && b <= 0xF3:
		return 3, 0x80, 0xBF
	case b == 0xF4:
		return 3, 0x80, 0x8F
	}
	return 0, 0, 0
}

func (f *frame) number(b byte, out []*frame) []*frame {
	if f.n >= maxNumber {
		return out
	}
	digit := b >= '0' && b <= '9'
	integer := f.s.kinds&kNumber == 0
	to := func(step uint8) []*frame {
		return append(out, f.with(func(g *frame) { g.step, g.n = step, g.n+1 }))
	}
	switch f.step {
	case 0: // nothing yet
		if b == '-' {
			return to(8)
		}
		fallthrough
	case 8: // after -
		if b == '0' {
			return to(1)
		}
		if digit {
			return to(2)
		}
	case 1, 2: // after a leading 0, or in the digits of the whole part
		if digit && f.step == 2 {
			return to(2)
		}
		if b == '.' && !integer {
			return to(3)
		}
		if (b == 'e' || b == 'E') && !integer {
			return to(5)
		}
	case 3, 4: // after the point, in the digits of the fraction
		if digit {
			return to(4)
		}
		if (b == 'e' || b == 'E') && f.step == 4 {
			return to(5)
		}
	case 5: // after e
		if b == '+' || b == '-' {
			return to(6)
		}
		if digit {
			return to(7)
		}
	case 6, 7: // after the sign of the exponent, in its digits
		if digit {
			return to(7)
		}
	}
	return out
}

// valid reports whether text is a complete document of the schema.
func (s *Schema) valid(text []byte) bool {
	alts := start(s, "", "")
	for _, b := range bytes.TrimSpace(text) {
		if alts = advance(alts, b); len(alts) == 0 {
			return false
		}
	}
	return complete(alts)
}
