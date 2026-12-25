package jinja

import (
	"testing"
	"time"
)

// FuzzTemplate runs any template, as a model file may hold one: it must return an error or
// a result, never crash or run forever.
func FuzzTemplate(f *testing.F) {
	for _, seed := range []string{
		"{{ bos_token }}{% for m in messages %}{{ m.role }}: {{ m.content | trim }}\n{% endfor %}",
		"{% set ns = namespace(n=0) %}{% for m in messages %}{% set ns.n = ns.n + 1 %}{% endfor %}{{ ns.n }}",
		"{% macro f(x) %}{{ f(x) }}{% endmacro %}{{ f(1) }}",
		"{% for i in range(1000) %}{{ i }}{% endfor %}",
		"{{ messages[0]['content'][::-1] | tojson }}{{ raise_exception('no') }}",
		"{%- if x is defined and x | length > 2 -%}{{ x | selectattr('a') | list }}{%- endif %}",
		"{% raw %}{{ x }}{% endraw %}{# comment #}{{ 'a' ~ 1 ~ none }}",
		"{{ strftime_now('%d %b %Y') }}{{ (messages | map(attribute='role') | join(', ')).upper() }}",
		"{% generation %}x{% endgeneration %}{{ {'a': [1, 2.5, true]}.items() | list }}",
	} {
		f.Add(seed)
	}
	vars := func() map[string]any {
		return map[string]any{
			"messages":              []any{Object{{Key: "role", Value: "user"}, {Key: "content", Value: " hi "}}},
			"add_generation_prompt": true,
			"bos_token":             Trusted("<s>"),
		}
	}
	now := Options{Now: func() time.Time { return time.Unix(0, 0) }}
	f.Fuzz(func(t *testing.T, src string) {
		tpl, err := Parse(src)
		if err != nil {
			return
		}
		_, _ = tpl.Render(vars(), now)
	})
}
