package jinja

import (
	"encoding/json"
	"errors"
	"testing"
)

func TestMore(t *testing.T) {
	vars := map[string]any{"l": []any{1, 2}, "s": "a=b", "d": Object{{"k", "v"}}}
	for _, c := range []struct{ src, want string }{
		{`{% set x = 'a=b' if 1 == 1 else "c\"=" %}{{ x }}|{% set y = (1 != 2) %}{{ y }}|{% set z = {'a': [1, 2]}['a'] %}{{ z }}|{% set w = 1 <= 2 %}{{ w }}`, "a=b|True|[1, 2]|True"},
		{`{% for x in ['in', "a\"in"] if 'in' in x %}{{ x }}{% endfor %}|{% for x in l if x in [1] %}{{ x }}{% endfor %}`, `ina"in|1`},
		{"{% if true +%}\nx{% endif %}|{{ 'a' }}b", "\nx|ab"},
		{`{{ '\v\a\0' | length }}|{{ "\z" }}|{{ 1.5 == 1.5 }}{{ 1.5 == true }}|{{ 2 > 1 }}{{ [2] > [1] }}{{ 1 is eq(1) }}`, `3|\z|TrueFalse|TrueTrueTrue`},
		{`{{ '{} {}'.format('a', s) }}|{{ 2.5 | int }}|{{ l | join(',') | string }}|{{ l.pop(-1) }}{{ l }}|{{ [1, 2, 3].pop(-3) }}`, "a a=b|2|1,2|2[1]|1"},
		{`{{ 'a,b,c'.rsplit(',', 5) }}|{{ 'abc'.rsplit('x', 1) }}|{{ d.update(d) }}|{{ d }}|{{ ['x'] }}|{{ [s] }}|{{ 'x'.count('y') }}`, "['a', 'b', 'c']|['abc']|None|{'k': 'v'}|['x']|['a=b']|0"},
		{`{{ dict(a=1, b=2) }}{{ namespace(b=1, a=2).a }}|{{ ('a', ) }}|{{ x.y if false }}|{{ (1) }}|{{ [1, 2,] }}|{{ {'a': 1,} }}|{{ f(1,) if false }}`, "{'a': 1, 'b': 2}2|['a']||1|[1, 2]|{'a': 1}|"},
		{`{{ l | map('default', 'x') | join }}|{{ 'ab' | first }}|{{ s | wordcount }}|{{ s.split('=', maxsplit=0) }}|{{ 1 if true else 2 if true else 3 }}`, "12|a|1|['a=b']|1"},
		{"{{ x }}\n", ""},
		{`{{ 3 | int }}|{{ 'a'.nope }}{{ [1].nope }}|a{b`, "3||a{b"},
	} {
		got, _ := renderString(t, c.src, vars)
		if got != c.want {
			t.Errorf("%s\ngot  %q\nwant %q", c.src, got, c.want)
		}
	}
	for _, src := range []string{
		"{{ x | f(1 }}", "{{ x is f(1 }}", "{{ x is 1 }}", "{{ x[1 }}", "{{ x[1:2 }}", "{{ x[:) }}", "{{ x[::) }}",
		"{{ x.1a }}", "{{ f(a=) }}", "{{ f(a=1, 2 }}", "{{ f(**x) }}", "{{ [1, }}", "{{ {1: } }}", "{{ {) }}", "{{ (1, }}", "{{ (1, ) + }}",
		"{{ 1 if }}", "{{ 1 if 2 else }}", "{{ 1 if 2 else ) }}", "{{ not }}", "{{ 1 < }}", "{{ 1 in }}", "{{ 1 not in }}", "{{ - }}",
		"{{ 1 ~ }}", "{{ 1 * }}", "{{ 1 ** }}", "{{ 1 and }}", "{{ 1 or }}", "{{ x | y(1) | }}",
		"{% set x = ( %}", "{% set (a = 1 %}", "{% set x.y = %}", "{% for x in l if ( %}{% endfor %}",
		"{% for a, in l %}{% endfor %}", "{% macro m(a=( ) %}{% endmacro %}", "{% macro m(a %}{% endmacro %}",
		"{% if 1 %}{% for x in l %}{% endif %}", "{% filter f( %}{% endfilter %}", "{% if ( %}{% endif %}", "{{ x }}{{",
		"{% for x in l %}{% break 1 %}{% endfor %}", "{% for x in l %}{% continue x %}{% endfor %}", "{% set %}", "{% if x %}{% else x %}{% endif %}",
		"{% endset %}", "{{ 1, 2 + }}", "{{ x is eq y[ }}", "{{ 'a' '\\xZZ' }}", "{% macro a.b() %}{% endmacro %}", "{% for a-b in l %}{% endfor %}", "{% if 1 %}{% endif x %}", "{% for x in l %}{% endfor x %}", "{% set x %}{% endfor %}", "{% for x in l %}{% else %}{% else %}{% endfor %}",
	} {
		if _, err := Parse(src); !errors.Is(err, ErrTemplate) {
			t.Errorf("Parse(%q): %v", src, err)
		}
	}
	for _, src := range []string{
		"{{ l | join(undefined.x) }}", "{{ l | join(attribute=undefined.x) }}", "{{ [1, 2] | sort(attribute='x') }}", "{{ 1 is defined(undefined.x) }}",
		"{% set x %}{% break %}{% endset %}", "{% filter upper %}{% break %}{% endfilter %}", "{% macro m() %}{% break %}{% endmacro %}{{ m() }}",
		"{{ [1] | map(attribute=undefined.x) }}", "{{ l[undefined.x:1] }}", "{{ l[1:undefined.x] }}", "{{ l[::undefined.x] }}", "{{ l[::'a'] }}",
		"{% for x in l %}{% for y in l %}{{ undefined.x }}{% endfor %}{% endfor %}", "{% set a, b = undefined.x %}", "{{ f(undefined.x) }}",
		"{{ dict(a=undefined.x) }}", "{{ 4 is divisibleby }}", "{{ 1 is lt }}", "{{ (1/0).x }}", "{{ (1/0)[1:] }}", "{{ x | f.g }}",
		"{% for a in range(1100) %}{% for b in range(1000) %}{% endfor %}{% endfor %}",
		"{% macro m(n) %}{% if n > 0 %}{{ m(n - 1) }}{{ m(n - 1) }}{% endif %}{% endmacro %}{{ m(30) }}", "{% set x.y.z = 1 %}", "{{ {'a': 1}[undefined.x] }}",
	} {
		tpl, err := Parse(src)
		if err != nil {
			t.Errorf("Parse(%q): %v", src, err)
			continue
		}
		if out, err := tpl.Render(map[string]any{"l": []any{1, 2}}, Options{}); !errors.Is(err, ErrTemplate) {
			t.Errorf("Render(%q) = %+v, %v", src, out, err)
		}
	}
	tpl, _ := Parse("x")
	for _, raw := range []string{`[1,`, `{"a":`, `{"a" 1}`, `[}`} {
		if _, err := tpl.Render(map[string]any{"v": json.RawMessage(raw)}, Options{}); !errors.Is(err, ErrTemplate) {
			t.Errorf("%s: %v", raw, err)
		}
	}
	if _, err := parseExpr("'a"); err == nil {
		t.Error("string without end")
	}
	if boolNum(false) != 0 || boolNum(true) != 1 || cmpInt(2, 1) != 1 || cmpInt(1, 1) != 0 || repr(literal("a"), false) != "a" {
		t.Error("helpers")
	}
	if !equal(1.0, 1.0) || equal(1.0, literal("1")) || !equal(literal("a"), literal("a")) {
		t.Error("equal")
	}
	if pyQuote("\t\r") != `'\t\r'` {
		t.Error(pyQuote("\t\r"))
	}
	if got := rsplit("a.b", ".", 3); len(got) != 2 {
		t.Error(got)
	}
	if len(constExprs([]value{1})) != 1 {
		t.Error("constExprs")
	}
	n := 0
	for range mapKeys(map[string]value{"a": 1, "b": 2}) {
		n++
		break
	}
	if n != 1 {
		t.Error(n)
	}
}
