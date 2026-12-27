package jinja

import (
	"errors"
	"strings"
	"testing"
	"time"
)

// A template of a model file may try to fill the memory or keep the processor busy. Each of
// these must end with ErrTemplate within a short time.
func TestLimits(t *testing.T) {
	for _, src := range []string{
		"{% macro f(x) %}{{ f(x) }}{% endmacro %}{{ f(1) }}",
		"{% for i in range(100000000) %}{% endfor %}",
		"{% for i in range(1000) %}{% for j in range(1000) %}{% for k in range(1000) %}x{% endfor %}{% endfor %}{% endfor %}",
		"{{ 'a' * 100000000 }}",
		"{% set ns = namespace(s='a') %}{% for i in range(40) %}{% set ns.s = ns.s ~ ns.s %}{% endfor %}{{ ns.s | length }}",
		"{% set ns = namespace(s='') %}{% for i in range(1000000) %}{% set ns.s = ns.s ~ 'x' %}{% endfor %}{{ ns.s | length }}",
		"{% set ns = namespace(l=[1]) %}{% for i in range(40) %}{% set ns.l = ns.l + ns.l %}{% endfor %}{{ ns.l | length }}",
		"{% set ns = namespace(s='aaaaaaaaaa') %}{% for i in range(40) %}{% set ns.s = ns.s.replace('a', 'aaaaaaaaaa') %}{% endfor %}",
		"{% set ns = namespace(s='aaaaaaaaaa') %}{% for i in range(40) %}{% set ns.s = ns.s | replace('a', 'aaaaaaaaaa') %}{% endfor %}",
		"{% set ns = namespace(s='a') %}{% for i in range(40) %}{% set ns.s = [ns.s, ns.s] | join('') %}{% endfor %}",
		"{% set ns = namespace(s='a') %}{% for i in range(40) %}{% set ns.s = ''.join([ns.s, ns.s]) %}{% endfor %}",
		"{% set ns = namespace(s='a') %}{% for i in range(40) %}{% set ns.s = '{}{}'.format(ns.s, ns.s) %}{% endfor %}",
		"{% set ns = namespace(s='a') %}{% for i in range(40) %}{% set ns.s = ns.s * 2 %}{% endfor %}",
		"{% set ns = namespace(l=[1]) %}{% for i in range(40) %}{% set ns.l = ns.l * 2 %}{% endfor %}",
		"{{ [1, 2] | tojson(indent=100000000) }}",
		"{{ 'x' | indent(100000000) }}",
		"{% set ns = namespace(s='ab') %}{% for i in range(30) %}{% set ns.s = ns.s | tojson %}{% endfor %}",
		"{% set ns = namespace(s='a') %}{% for i in range(40) %}{% set ns.s = ns.s + ns.s %}{% endfor %}",
		"{% set ns = namespace(d={}) %}{% for i in range(2000000) %}{% set _ = ns.d.update({i|string: i}) %}{% endfor %}",
		"{{ ('a' * 2000000) | list | length }}",
		"{% macro m() %}{% for i in range(100000) %}xxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxxx{% endfor %}{% endmacro %}{% for i in range(100) %}{{ m() }}{% endfor %}",
	} {
		tpl, err := Parse(src)
		if err != nil {
			t.Fatalf("%s: %v", src, err)
		}
		start := time.Now()
		if _, err := tpl.Render(nil, Options{}); !errors.Is(err, ErrTemplate) {
			t.Errorf("%.60s: %v", src, err)
		}
		if d := time.Since(start); d > 30*time.Second && !testing.Short() { // emulated processors are slower
			t.Errorf("%.60s: took %v", src, d)
		}
	}
}

// A text from outside that is larger than the limit is not written.
func TestLargeInput(t *testing.T) {
	tpl, err := Parse("{{ x }}")
	if err != nil {
		t.Fatal(err)
	}
	if _, err := tpl.Render(map[string]any{"x": strings.Repeat("a", maxText+1)}, Options{}); !errors.Is(err, ErrTemplate) {
		t.Errorf("got %v", err)
	}
}

// Writing much is allowed up to the limit, and takes linear time: 1.1 s with a quadratic
// join of the output it took two minutes. The limit leaves room for the race detector.
func TestLongOutput(t *testing.T) {
	tpl, err := Parse("{% for i in range(1000000) %}{{ i }}{% endfor %}")
	if err != nil {
		t.Fatal(err)
	}
	start := time.Now()
	pieces, err := tpl.Render(nil, Options{})
	if err != nil || len(pieces) != 1 || len(pieces[0].Text) != 5888890 {
		t.Fatalf("got %d pieces, %v", len(pieces), err)
	}
	if d := time.Since(start); d > 30*time.Second && !testing.Short() { // emulated processors are slower
		t.Errorf("took %v", d)
	}
}
