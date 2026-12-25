package jinja

import (
	"encoding/json"
	"os"
	"path/filepath"
	"strings"
	"testing"
	"time"
)

// TestCompare renders the conversations of testdata/compare/cases.json with every template
// that testdata/compare/prepare.py wrote to $JINJA_COMPARE/t and writes the results to
// $JINJA_COMPARE/go.json, for compare.py to set them against those of Python's Jinja2 that
// reference.py renders as transformers does. CHECKS.md says how to run it.
func TestCompare(t *testing.T) {
	dir := os.Getenv("JINJA_COMPARE")
	if dir == "" {
		t.Skip("JINJA_COMPARE is not set")
	}
	var cases []map[string]json.RawMessage
	b, err := os.ReadFile(filepath.Join("testdata", "compare", "cases.json"))
	if err != nil {
		t.Fatal(err)
	}
	if err := json.Unmarshal(b, &cases); err != nil {
		t.Fatal(err)
	}
	files, _ := filepath.Glob(filepath.Join(dir, "t", "*.tpl"))
	if len(files) == 0 {
		t.Fatal("no templates in", filepath.Join(dir, "t"))
	}
	res := map[string]map[string]string{}
	for _, f := range files {
		src, _ := os.ReadFile(f)
		var tok map[string]string
		tb, _ := os.ReadFile(strings.TrimSuffix(f, ".tpl") + ".tok")
		_ = json.Unmarshal(tb, &tok)
		tpl, err := Parse(string(src))
		for _, c := range cases {
			var name string
			_ = json.Unmarshal(c["name"], &name)
			key := filepath.Base(f) + "/" + name
			if err != nil {
				res[key] = map[string]string{"err": "parse: " + err.Error()}
				continue
			}
			vars := map[string]any{"bos_token": Trusted(tok["bos_token"]), "eos_token": Trusted(tok["eos_token"])}
			for k, v := range c {
				if k == "name" {
					continue
				}
				if k == "add_generation_prompt" {
					var g bool
					_ = json.Unmarshal(v, &g)
					vars[k] = g
					continue
				}
				vars[k] = v
			}
			pieces, err := tpl.Render(vars, Options{Now: func() time.Time { return time.Date(2026, 7, 4, 12, 0, 0, 0, time.UTC) }})
			if err != nil {
				res[key] = map[string]string{"err": err.Error()}
				continue
			}
			var sb strings.Builder
			for _, p := range pieces {
				sb.WriteString(p.Text)
			}
			res[key] = map[string]string{"ok": sb.String()}
		}
	}
	out, _ := json.MarshalIndent(res, "", " ")
	if err := os.WriteFile(filepath.Join(dir, "go.json"), out, 0o600); err != nil {
		t.Fatal(err)
	}
}
