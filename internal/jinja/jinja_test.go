package jinja

import (
	"encoding/json"
	"errors"
	"math"
	"strings"
	"testing"
	"time"
)

func TestLanguage(t *testing.T) {
	vars := map[string]any{
		"s":    "Hello World",
		"n":    7,
		"f":    2.5,
		"l":    []any{3, 1, 2},
		"none": nil,
		"msgs": messages("user", "a", "assistant", "b", "user", "c"),
		"d":    Object{{"b", 1}, {"a", 2}},
		"m":    map[string]any{"z": 1, "y": true},
		"j":    json.RawMessage(`{"x":[1,2.5,"s",true,null],"y":{}}`),
		"i64":  int64(4),
		"f32":  float32(0.5),
		"t":    Trusted("<t>"),
	}
	for _, c := range []struct{ src, want string }{
		// output and operators
		{`{{ 1 + 2 * 3 }}|{{ (1 + 2) * 3 }}|{{ 7 // 2 }}|{{ -7 // 2 }}|{{ 7 % 3 }}|{{ -7 % 3 }}|{{ 2 ** 10 }}|{{ 2 ** -1 }}`, "7|9|3|-4|1|2|1024|0.5"},
		{`{{ 7 / 2 }}|{{ 6 / 2 }}|{{ 1.5 + 1 }}|{{ 1e3 }}|{{ 1_000 }}|{{ 2.5 * 2 }}|{{ true + 1 }}`, "3.5|3.0|2.5|1000.0|1000|5.0|2"},
		{`{{ 'a' ~ 1 ~ none }}|{{ 'ab' * 2 }}|{{ [1] * 2 }}|{{ [1] + [2] }}|{{ -n }}|{{ -f }}|{{ +n }}`, "a1None|abab|[1, 1]|[1, 2]|-7|-2.5|7"},
		{`{{ 1 < 2 }}{{ 2 <= 2 }}{{ 3 > 4 }}{{ 3 >= 4 }}{{ 'a' < 'b' }}{{ [1, 2] < [1, 3] }}{{ [1] < [1, 0] }}{{ 1 == 1.0 }}{{ 1 != 2 }}`, "TrueTrueFalseFalseTrueTrueTrueTrueTrue"},
		{`{{ 'or' in 'World' }}{{ 2 in l }}{{ 5 not in l }}{{ 'a' in d }}{{ 1 in d }}{{ 'x' in none }}{{ 'x' in undefined_thing }}`, "TrueTrueTrueTrueFalseFalseFalse"},
		{`{{ 0 or 'x' }}|{{ 1 and 'y' }}|{{ 0 and 1 }}|{{ not 0 }}|{{ not not 'a' }}|{{ 'x' if n > 5 else 'y' }}|{{ 'x' if n > 50 }}|{{ 'a' if 0 else 'b' if 0 else 'c' }}`, "x|y|0|True|True|x||c"},
		{`{{ none }}|{{ true }}|{{ false }}|{{ True }}|{{ 'it''s' }}|{{ "q\"q" }}|{{ 'a' 'b' }}|{{ '\u00e4\x41\t|' }}`, "None|True|False|True|its|q\"q|ab|äA\t|"},
		{`{{ l }}|{{ d }}|{{ m }}|{{ (1, 2) }}|{{ () }}|{{ ['it\'s', "a\nb", '\\'] }}|{{ [none, true, 1.5] }}`, `[3, 1, 2]|{'b': 1, 'a': 2}|{'y': True, 'z': 1}|[1, 2]|[]|["it's", 'a\nb', '\\']|[None, True, 1.5]`},
		{`{{ i64 + 1 }}|{{ f32 }}|{{ t }}|{{ j.x }}|{{ j.y }}|{{ undefined_thing }}|{{ msgs[0].role }}`, "5|0.5|<t>|[1, 2.5, 's', True, None]|{}||user"},
		// indexing and slicing
		{`{{ l[0] }}{{ l[-1] }}{{ l[9] }}|{{ s[0] }}{{ s[-1] }}{{ s[99] }}|{{ d['a'] }}{{ d.b }}{{ d.c }}{{ d[1] }}`, "32|Hd|21"},
		{`{{ l[1:] }}{{ l[:1] }}{{ l[::-1] }}{{ l[-2:] }}{{ l[5:] }}{{ l[::2] }}{{ s[:5] }}{{ s[::-1] }}{{ l[none:] }}{{ undefined_thing[1:] }}{{ l[2:0:-1] }}`, "[1, 2][3][2, 1, 3][1, 2][][3, 2]HellodlroW olleH[3, 1, 2][][2, 1]"},
		// statements
		{`{% if n > 5 %}big{% elif n > 2 %}mid{% else %}small{% endif %}|{% if n > 50 %}a{% elif n > 5 %}b{% endif %}|{% if 0 %}a{% endif %}`, "big|b|"},
		{`{% for x in l %}{{ loop.index }}{{ loop.index0 }}{{ loop.revindex }}{{ loop.revindex0 }}{{ loop.first }}{{ loop.last }}{{ loop.length }}{{ x }};{% endfor %}`, "1032TrueFalse33;2121FalseFalse31;3210FalseTrue32;"},
		{`{% for x in l if x > 1 %}{{ x }}{{ loop.length }}{% else %}none{% endfor %}|{% for x in [] %}a{% else %}empty{% endfor %}`, "3222|empty"},
		{`{% for x in l %}{% if x == 1 %}{% continue %}{% endif %}{% if x == 2 %}{% break %}{% endif %}{{ x }}{% endfor %}|{% for k, v in d.items() %}{{ k }}={{ v }},{% endfor %}`, "3|b=1,a=2,"},
		{`{% for x in l %}{{ loop.previtem }}{{ loop.nextitem }}{{ loop.cycle('a', 'b') }}{{ loop.depth }}{% endfor %}`, "1a132b11a1"},
		{`{% for k in d %}{{ k }}{% endfor %}|{% for c in 'ab' %}{{ c }}.{% endfor %}|{% for x in none %}x{% endfor %}|{% for (a, b) in [[1, 2]] %}{{ a + b }}{% endfor %}`, "ba|a.b.||3"},
		{`{% set x = 1 %}{% for i in l %}{% set x = i %}{% endfor %}{{ x }}|{% set ns = namespace(x=1) %}{% for i in l %}{% set ns.x = i %}{% endfor %}{{ ns.x }}`, "1|2"},
		{`{% set a, b = 1, 2 %}{{ a }}{{ b }}|{% set c %}in {{ n }}{% endset %}{{ c }}|{% set e = [] %}{% do e.append(1) %}{{ e }}|{% set ns = namespace({'k': 3}) %}{{ ns.k }}{{ ns.none }}{{ ns }}`, "12|in 7|[1]|3<Namespace {'k': 3}>"},
		{`{% macro m(a, b=2, c=none) %}{{ a }}{{ b }}{{ c }}{% endmacro %}{{ m(1) }}|{{ m(1, 3) }}|{{ m(1, c=4) }}|{{ m() }}`, "12None|13None|124|2None"},
		{`{% macro e() %}{% endmacro %}[{{ e() }}]{% filter upper %}up {{ s }}{% endfilter %}{% generation %}gen{% endgeneration %}`, "[]UP HELLO WORLDgen"},
		{`{% raw %}{{ not run }}{% endraw %}|{%- raw -%}  x  {%- endraw -%}  |{# a comment #}{{ 1 }}`, "{{ not run }}|x|1"},
		// white space
		{"a\n  {% if true %}\n  b\n  {% endif %}\nc", "a\n  b\nc"},
		{"a  {%- if true -%}  b  {%- endif -%}  c|{{- ' d ' -}} e", "abc| d e"},
		{"a\n  {%+ if true %}b{% endif %}\r\nc{# x #}\nd", "a\n  bcd"},
		{"{{ '%}' }}{{ \"}}\" }}x{y}z{", "%}}}x{y}z{"},
		// filters
		{`{{ '  a b  ' | trim }}|{{ 'xxaxx' | trim('x') }}|{{ ' a ' | strip }}|{{ none | trim }}|{{ 3 | trim }}`, "a b|a|a||3"},
		{`{{ d | tojson }}|{{ l | tojson(indent=2) }}|{{ m | tojson(sort_keys=true) }}|{{ j | tojson }}|{{ 'ä"\n\\\t' | tojson }}|{{ {} | tojson }}|{{ [] | tojson(indent='\t') }}`,
			"{\"b\": 1, \"a\": 2}|[\n  3,\n  1,\n  2\n]|{\"y\": true, \"z\": 1}|{\"x\": [1, 2.5, \"s\", true, null], \"y\": {}}|\"ä\\\"\\n\\\\\\t\"|{}|[]"},
		{`{{ d | tojson(indent=1) }}|{{ undefined_thing | tojson }}|{{ 1e20 | tojson }}|{{ '\x01\b\f\r' | tojson }}`, "{\n \"b\": 1,\n \"a\": 2\n}|null|1e+20|\"\\u0001\\b\\f\\r\""},
		{`{{ l | length }}{{ s | count }}{{ d | length }}{{ none | length }}|{{ l | first }}{{ l | last }}{{ [] | first }}{{ 'ab' | last }}`, "31120|32b"},
		{`{{ l | join(', ') }}|{{ l | join }}|{{ msgs | join('-', attribute='content') }}|{{ [] | join(',') }}`, "3, 1, 2|312|a-b-c|"},
		{`{{ 'aB c' | upper }}|{{ 'aB c' | lower }}|{{ 'aB cD' | title }}|{{ 'aB cD' | capitalize }}|{{ '' | capitalize }}`, "AB C|ab c|Ab Cd|Ab cd|"},
		{`{{ 'aaa' | replace('a', 'b') }}|{{ 'aaa' | replace('a', 'b', 2) }}|{{ 'abc' | replace('x', 'y') }}|{{ s | replace('o', '0') }}`, "bbb|bba|abc|Hell0 W0rld"},
		{`{{ undefined_thing | default('x') }}|{{ '' | default('x') }}|{{ '' | d('x', true) }}|{{ 0 | default(5, boolean=true) }}`, "x||x|5"},
		{`{{ 'ab' | list }}|{{ 3 | string }}{{ '3' | int + 1 }}{{ '2.7' | int }}{{ 'x' | int }}{{ 'x' | int(9) }}{{ 2.9 | int }}{{ true | int }}|{{ '1.5' | float }}{{ 2 | float }}{{ 'x' | float }}`, "['a', 'b']|3420921|1.52.00.0"},
		{`{{ -3 | abs }}{{ -2.5 | abs }}|{{ 2.567 | round(2) }}|{{ 2.5 | round }}|{{ d | items }}|{{ undefined_thing | items }}|{{ m | dictsort }}`, "32.5|2.57|2.0|[['b', 1], ['a', 2]]|[]|[['y', True], ['z', 1]]"},
		{`{{ msgs | selectattr('role', 'equalto', 'user') | map(attribute='content') | list }}|{{ msgs | rejectattr('role', 'eq', 'user') | list | length }}|{{ [0, 1, 2] | select | list }}|{{ [1, 2, 3, 4] | reject('even') | list }}|{{ msgs | selectattr('role') | list | length }}`, "['a', 'c']|1|[1, 2]|[1, 3]|3"},
		{`{{ l | map('string') | join }}|{{ msgs | map(attribute='x', default='-') | join }}|{{ [1, 1, 2] | unique | list }}|{{ l | reverse | list }}|{{ 'abc' | reverse }}|{{ l | sort }}|{{ l | sort(reverse=true) }}|{{ msgs | sort(attribute='content') | map(attribute='content') | join }}`, "312|---|[1, 2]|[2, 1, 3]|cba|[1, 2, 3]|[3, 2, 1]|abc"},
		{`{{ '<a>' | safe }}{{ '<a>&' | e }}{{ '<b>' | escape }}|{{ 'a\nb\n\nc' | indent(2) }}|{{ 'a\nb' | indent('>', true) }}|{{ 'a b  c' | wordcount }}`, "<a>&lt;a&gt;&amp;&lt;b&gt;|a\n  b\n\n  c|>a\n>b|3"},
		// tests
		{`{{ x is defined }}{{ n is defined }}{{ x is undefined }}{{ none is none }}{{ s is string }}{{ n is number }}{{ true is number }}{{ n is integer }}{{ f is float }}{{ true is boolean }}`, "FalseTrueTrueTrueTrueTrueFalseTrueTrueTrue"},
		{`{{ true is true }}{{ 0 is false }}{{ d is mapping }}{{ ns is mapping }}{{ l is sequence }}{{ s is iterable }}{{ n is iterable }}{{ range is callable }}{{ n is odd }}{{ n is even }}{{ 9 is divisibleby 3 }}{{ 9 is divisibleby(2) }}`, "TrueFalseTrueFalseTrueTrueFalseTrueTrueFalseTrueFalse"},
		{`{{ n is eq 7 }}{{ n is ne 7 }}{{ n is lt 8 }}{{ n is le 7 }}{{ n is gt 8 }}{{ n is ge 7 }}{{ 2 is in l }}{{ 'ab' is lower }}{{ 'Ab' is upper }}{{ n is not odd }}{{ n is sameas 7 }}{{ n is lessthan 3 }}{{ n is greaterthan 3 }}`, "TrueFalseTrueTrueFalseTrueTrueTrueFalseFalseTrueFalseTrue"},
		// methods
		{`{{ ' a '.strip() }}|{{ 'xax'.strip('x') }}|{{ ' a '.lstrip() }}|{{ ' a '.rstrip() }}|{{ 'ab'.upper() }}{{ 'AB'.lower() }}{{ 'a b'.title() }}{{ 'aB'.capitalize() }}`, "a|a|a | a|ABabA BAb"},
		{`{{ s.startswith('He') }}{{ s.endswith('x') }}{{ s.startswith(['x', 'H']) }}{{ s.endswith(('d',)) }}|{{ 'a,b,c'.split(',') }}{{ 'a,b,c'.split(',', 1) }}{{ ' a  b '.split() }}{{ 'a b c'.split(none, 1) }}{{ 'a,b,c'.rsplit(',', 1) }}{{ 'a b'.split(sep=' ') }}{{ 'a b c'.split(maxsplit=1) }}`,
			"TrueFalseTrueTrue|['a', 'b', 'c']['a', 'b,c']['a', 'b']['a', 'b c']['a,b', 'c']['a', 'b']['a', 'b c']"},
		{`{{ 'aaa'.replace('a', 'b', 1) }}|{{ s.find('o') }}{{ s.rfind('o') }}{{ s.find('x') }}{{ s.count('o') }}{{ s.index('W') }}|{{ ', '.join(l) }}|{{ ''.join([]) }}|{{ '12'.isdigit() }}{{ 'ab'.isalpha() }}{{ ' '.isspace() }}{{ 'a1'.isalnum() }}{{ 'ab'.islower() }}{{ 'AB'.isupper() }}{{ ''.isdigit() }}{{ 'a1'.isdigit() }}|{{ '{} and {}'.format(1, 'b') }}`,
			"baa|47-126|3, 1, 2||TrueTrueTrueTrueTrueTrueFalseFalse|1 and b"},
		{`{% set x = [1] %}{% do x.extend([2, 3]) %}{{ x.pop() }}{{ x.pop(0) }}{{ x }}{{ l.index(2) }}{{ [1, 1].count(1) }}|{{ d.keys() }}{{ d.values() }}{{ d.get('a') }}{{ d.get('q') }}{{ d.get('q', 0) }}{% do d.update({'c': 3}, e=4) %}{{ d }}`,
			"31[2]22|['b', 'a'][1, 2]2None0{'b': 1, 'a': 2, 'c': 3, 'e': 4}"},
		// globals
		{`{{ range(3) }}{{ range(1, 3) }}{{ range(3, 0, -1) }}|{{ dict(a=1) }}{{ dict(d) }}|{{ len(l) }}|{{ strftime_now('%Y-%m-%d %H:%M:%S %B %b %A %a %y %j %-d %e %I %p %Z %z %% %Q') }}`,
			"[0, 1, 2][1, 2][3, 2, 1]|{'a': 1}{'b': 1, 'a': 2}|3|2026-03-07 09:05:00 March Mar Saturday Sat 26 066 7  7 09 AM UTC +0000 % %Q"},
		{`{{ 0.1 }}{{ 1e16 }}{{ 1e-5 }}{{ 123456789.5 }}{{ 2.0 ** 0.5 }}`, "0.11e+161e-05123456789.51.4142135623730951"},
	} {
		got, _ := renderString(t, c.src, vars)
		if got != c.want {
			t.Errorf("%s\ngot  %q\nwant %q", c.src, got, c.want)
		}
	}
}

func TestErrors(t *testing.T) {
	for _, src := range []string{
		// parsing
		"{{ 1 ", "{% if x %}", "{% endif %}", "{% for x %}{% endfor %}", "{% for 1 in l %}{% endfor %}", "{% unknown %}", "{# x",
		"{% raw %}x", "{{ 'a }}", "{{ 1 + }}", "{{ a b }}", "{{ x | }}", "{{ x is }}", "{{ x. }}", "{{ x[] }}", "{{ x[1:2:3:4] }}",
		"{{ f(1 }}", "{{ [1 2] }}", "{{ {1 2} }}", "{{ {1: 2 3} }}", "{{ (1 2) }}", "{{ @ }}", "{{ '\\u12' }}", "{{ 1e999x }}",
		"{% set 1 = 2 %}", "{% set a, 1 = 2 %}", "{% set f() = 1 %}", "{% macro 1 %}{% endmacro %}", "{% macro m(1) %}{% endmacro %}",
		"{% macro m %}{% endmacro %}", "{% for x in l recursive %}{% endfor %}", "{% for x in l if %}{% endfor %}", "{% for x in %}{% endfor %}",
		"{% if %}{% endif %}", "{% if x %}{% elif %}{% endif %}", "{% if x %}{% else %}", "{% for x in l %}{% else %}",
		"{% for x in l %}{% endif %}", "{% filter %}{% endfilter %}", "{% filter upper %}", "{% do %}", "{% set x %}", "{% generation %}",
		"{% set x = %}", "{% macro m() %}", "{{ 99999999999999999999 }}", "{% if x %}{% endfor %}", "{{ x is not }}", "{{ x | 1 }}",
		"{{ ) }}",
	} {
		if _, err := Parse(src); !errors.Is(err, ErrTemplate) {
			t.Errorf("Parse(%q): %v", src, err)
		}
	}
	vars := map[string]any{"l": []any{1}, "d": Object{{"a", 1}}, "s": "x", "n": 1}
	for _, src := range []string{
		// running
		"{{ undefined_thing.attr }}", "{{ none.attr }}", "{{ undefined_thing[0] }}", "{{ l['a'] }}", "{{ s['a'] }}", "{{ 1[0] }}",
		"{{ undefined_thing() }}", "{{ 1() }}", "{{ raise_exception() }}", "{{ 'a' + 1 }}", "{{ 1 / 0 }}", "{{ 1 // 0 }}", "{{ 1 % 0 }}",
		"{{ -'a' }}", "{{ 1 < 'a' }}", "{{ 1 in 1 }}", "{{ 1 in 'a' }}", "{{ x | unknown }}", "{{ x is unknown }}", "{% for x in 1 %}{% endfor %}",
		"{% for a, b in [1] %}{% endfor %}", "{% set a, b = 1 %}", "{% set n.x = 1 %}", "{% break %}", "{{ range() }}", "{{ range('a') }}",
		"{{ range(1, 2, 0) }}", "{{ range(1, 2, 3, 4) }}", "{{ len() }}", "{{ len(1) }}", "{{ strftime_now() }}", "{{ loop.cycle() }}",
		"{% for x in l %}{{ loop.cycle() }}{% endfor %}", "{{ l[1:'a'] }}", "{{ 1[1:] }}", "{{ 'a' | abs }}", "{{ 'a' | round }}",
		"{{ 1 | items }}", "{{ 1 | dictsort }}", "{{ l | map }}", "{{ 'a' | replace('a') }}", "{{ l | sort(attribute='x') if false else [1, 'a'] | sort }}",
		"{{ [1] | selectattr }}", "{{ [1] | select('unknown') }}", "{{ l | tojson(indent=none) | batch }}", "{{ l | slice }}",
		"{{ range | tojson }}", "{{ 1 is divisibleby 0 }}", "{{ 'a' is odd }}", "{{ 1 is eq }}", "{{ 1 is lt 'a' }}", "{{ 1 is in }}",
		"{{ s.startswith() }}", "{{ s.split('') }}", "{{ s.replace('a') }}", "{{ s.find() }}", "{{ s.index('q') }}", "{{ s.join() }}", "{{ s.join(1) }}",
		"{{ l.append() }}", "{{ l.extend() }}", "{{ l.extend(1) }}", "{{ l.pop('a') }}", "{{ l.pop(5) }}", "{{ l.index() }}", "{{ l.index(9) }}",
		"{{ l.count() }}", "{{ d.get() }}", "{% for x in range(2000000) %}{% endfor %}", "{% macro m() %}{{ m() }}{% endmacro %}{{ m() }}",
		"{{ l | join(attribute='x.y') if false else (none | first).x }}", "{{ [undefined_thing.x] }}", "{{ {'a': undefined_thing.x} }}",
		"{{ {undefined_thing.x: 1} }}", "{{ (undefined_thing.x)[0] }}", "{{ l[undefined_thing.x] }}", "{{ l[undefined_thing.x:] }}",
		"{{ undefined_thing.x(1) }}", "{{ range(undefined_thing.x) }}", "{{ range(k=undefined_thing.x) }}", "{{ undefined_thing.x | trim }}",
		"{{ s | trim(undefined_thing.x) }}", "{{ s | trim(k=undefined_thing.x) }}", "{{ undefined_thing.x is defined }}", "{{ s is eq undefined_thing.x }}",
		"{{ -undefined_thing.x }}", "{{ undefined_thing.x + 1 }}", "{{ 1 + undefined_thing.x }}", "{{ undefined_thing.x if 1 }}", "{{ 1 if undefined_thing.x }}",
		"{% if undefined_thing.x %}{% endif %}", "{% if 0 %}{% elif undefined_thing.x %}{% endif %}", "{% for x in undefined_thing.x %}{% endfor %}",
		"{% for x in l if undefined_thing.x %}{% endfor %}", "{% for x in l %}{{ undefined_thing.x }}{% endfor %}", "{% set x = undefined_thing.x %}",
		"{% set x %}{{ undefined_thing.x }}{% endset %}", "{% set undefined_thing.x.y = 1 %}", "{% macro m(a=undefined_thing.x) %}{% endmacro %}{{ m() }}",
		"{% macro m() %}{{ undefined_thing.x }}{% endmacro %}{{ m() }}", "{% filter upper %}{{ undefined_thing.x }}{% endfilter %}",
		"{% filter unknown %}x{% endfilter %}", "{{ l | sort(reverse=undefined_thing.x) }}", "{{ l | map('unknown') }}",
		"{{ [none] | map(attribute='x') | list }}", "{{ [none] | selectattr('x') | list }}", "{{ [none] | join(',', attribute='x') }}",
		"{{ 1 | first }}", "{{ 1 | join }}", "{{ 1 | list }}", "{{ 1 | unique }}", "{{ 1 | reverse }}", "{{ 1 | sort }}", "{{ 1 | map('string') }}",
		"{{ 1 | select }}",
	} {
		tpl, err := Parse(src)
		if err != nil {
			t.Errorf("Parse(%q): %v", src, err)
			continue
		}
		if out, err := tpl.Render(vars, Options{}); !errors.Is(err, ErrTemplate) {
			t.Errorf("Render(%q) = %v, %v", src, out, err)
		}
	}
	if _, err := Parse("{% if true %}{% endif %}"); err != nil {
		t.Fatal(err)
	}
	tpl, _ := Parse("x")
	for _, v := range []any{struct{}{}, []any{struct{}{}}, Object{{"a", struct{}{}}}, map[string]any{"a": struct{}{}}, json.RawMessage("{")} {
		if _, err := tpl.Render(map[string]any{"v": v}, Options{}); !errors.Is(err, ErrTemplate) {
			t.Errorf("Render with %T: %v", v, err)
		}
	}
}

func TestValues(t *testing.T) {
	for f, want := range map[float64]string{math.Inf(1): "inf", math.Inf(-1): "-inf", math.NaN(): "nan", 1e16: "1e+16", 1.5e-7: "1.5e-07", -0.25: "-0.25", 100: "100.0"} {
		if got := pyFloat(f); got != want {
			t.Errorf("pyFloat(%v) = %q, want %q", f, got, want)
		}
	}
	var b strings.Builder
	for _, f := range []float64{math.Inf(1), math.Inf(-1), math.NaN()} {
		b.Reset()
		if err := toJSON(f, "", false, 0, &b); err != nil {
			t.Fatal(err)
		}
	}
	if err := toJSON(&namespace{newDict()}, "", false, 0, &b); err != nil {
		t.Fatal(err)
	}
	if err := toJSON(&list{[]value{callable(nil)}}, "", false, 0, &b); err == nil {
		t.Error("JSON of a function")
	}
	if err := toJSON(&list{[]value{callable(nil)}}, "  ", false, 0, &b); err == nil {
		t.Error("JSON of a function")
	}
	d := newDict()
	d.set("a", callable(nil))
	if err := toJSON(d, "", false, 0, &b); err == nil {
		t.Error("JSON of a function")
	}
	for v, want := range map[value]string{nil: "None", true: "bool", 1: "int", 1.5: "float", callable(nil) == nil: "bool"} {
		_ = want
		_ = typeName(v)
	}
	for _, v := range []value{nil, true, 1, 1.5, literal("a"), &list{}, newDict(), &namespace{newDict()}, undefined{}, callable(nil), struct{}{}} {
		if typeName(v) == "" {
			t.Errorf("no name for %T", v)
		}
		_ = repr(v, true)
		_ = truth(v)
	}
	// equality across types
	cases := []struct {
		a, b value
		want bool
	}{
		{nil, nil, true}, {nil, 0, false}, {undefined{}, undefined{}, true}, {undefined{}, nil, false}, {true, 1, true}, {true, 1.0, true},
		{true, literal("a"), false}, {1, true, true}, {1, literal("1"), false}, {1.0, 1, true}, {1.0, true, true}, {1.5, literal("x"), false},
		{literal("a"), foreign("a"), true}, {&list{[]value{1}}, &list{[]value{1}}, true}, {&list{}, 1, false},
		{dictOf("a", 1), dictOf("a", 1), true}, {dictOf("a", 1), dictOf("a", 2), false}, {dictOf("a", 1), dictOf("b", 1), false},
		{dictOf("a", 1), newDict(), false}, {&namespace{}, &namespace{}, false},
	}
	for _, c := range cases {
		if got := equal(c.a, c.b); got != c.want {
			t.Errorf("equal(%s, %s) = %v", repr(c.a, true), repr(c.b, true), got)
		}
	}
	if c, err := compare(&list{[]value{1}}, &list{[]value{literal("a")}}); err == nil {
		t.Errorf("compare = %d", c)
	}
	if hasForeign(&namespace{dictOf("a", foreign("x"))}) != true || hasForeign(dictOf("a", literal("x"))) {
		t.Error("hasForeign")
	}
	if got := (text{}).trim(" ").String(); got != "" {
		t.Error(got)
	}
	if got := (text{{"  ", true}, {" a ", false}, {"  ", true}}).trim(" "); len(got) != 1 || got[0] != (seg{"a", false}) {
		t.Errorf("%+v", got)
	}
	if strings.Count(pyQuote("it's \"q\" \x01"), `\`) != 2 || pyQuote("it's") != `"it's"` {
		t.Error(pyQuote("it's \"q\" \x01"))
	}
	if got := strftime(time.Date(2026, 1, 2, 15, 4, 5, 0, time.UTC), "%I %-H %"); got != "03 15 %" {
		t.Error(got)
	}
	if got := pyslice(5, [3]*int{nil, nil, ptr(0)}); len(got) != 5 {
		t.Error(got)
	}
	if got, err := contains(&namespace{dictOf("a", 1)}, literal("a")); !got || err != nil {
		t.Error(got, err)
	}
	if got, err := contains(dictOf("a", 1), 1); got || err != nil {
		t.Error(got, err)
	}
	if got, _ := attribute(1, "x"); got != (undefined{"x"}) {
		t.Error(got)
	}
	if got, _ := index(&namespace{dictOf("a", 1)}, literal("a")); got != 1 {
		t.Error(got)
	}
	if got, _ := index(dictOf("1", 2), 1); got != 2 {
		t.Error(got)
	}
	if got, err := index(1, literal("x")); got != (undefined{"x"}) || err != nil {
		t.Error(got, err)
	}
	if asText(undefined{}).String() != "" {
		t.Error("asText")
	}
	if v, err := length(1); err == nil {
		t.Error(v)
	}
	if v, err := arithmetic("+", literal("a"), &list{}); err == nil {
		t.Error(v)
	}
	if v, err := (&renderer{}).eval(struct{}{}, &scope{}); err == nil {
		t.Error(v)
	}
	r := &renderer{steps: maxSteps}
	if err := r.step(); err == nil {
		t.Error("no limit")
	}
}

func dictOf(k string, v value) *dict {
	d := newDict()
	d.set(k, v)
	return d
}

func ptr(n int) *int { return &n }

func TestBreakOutside(t *testing.T) {
	for _, src := range []string{"{% continue %}", "{% if true %}{% break %}{% endif %}"} {
		tpl, err := Parse(src)
		if err != nil {
			t.Fatal(err)
		}
		if _, err := tpl.Render(nil, Options{}); !errors.Is(err, ErrTemplate) {
			t.Errorf("%s: %v", src, err)
		}
	}
}
