package language

import (
	"encoding/json"
	"errors"
	"fmt"
	"strings"
	"testing"
)

func TestSchemaValid(t *testing.T) {
	alts := make([]string, 70)
	for i := range alts {
		alts[i] = `{"type":"integer"}`
	}
	many := `{"anyOf":[` + strings.Join(alts, ",") + `]}`
	person := `{"type":"object","properties":{"name":{"type":"string","maxLength":5},"age":{"type":"integer"},"tags":{"type":"array","items":{"enum":["a","b"]},"maxItems":2}},"required":["name"]}`
	for _, c := range []struct {
		schema, text string
		want         bool
	}{
		{person, `{"name":"Ann"}`, true},
		{person, "{\n  \"name\": \"Ann\",\n  \"tags\": [\n    \"a\",\n\t\"b\"\n  ]\n}", true},
		{person, "{\"name\": \"Ann\"" + strings.Repeat(" ", 2) + "}", false},
		{person, "{\"name\":\n\n\"Ann\"}", false},
		{person, "{\"name\": \n\"Ann\"}", false},
		{person, "{\n" + strings.Repeat(" ", 20) + "\"name\":\"Ann\"}", true},
		{person, "{\n" + strings.Repeat(" ", 21) + "\"name\":\"Ann\"}", false},
		{person, "{\"name\":\"Ann\"\r\n}", false},
		{person, `{ "age" : 31 , "name" : "Ann" }`, true},
		{person, `{"age":31}`, false},
		{person, `{"name":"Annabel"}`, false},
		{person, `{"name":"A\u00e4\n"}`, true},
		{person, `{"name":"Ann","age":3.5}`, false},
		{person, `{"name":"Ann","age":-0}`, true},
		{person, `{"name":"Ann","age":01}`, false},
		{person, `{"name":"Ann","tags":["a","b"]}`, true},
		{person, `{"name":"Ann","tags":["a","b","a"]}`, false},
		{person, `{"name":"Ann","tags":["c"]}`, false},
		{person, `{"name":"Ann","other":1}`, false},
		{person, `{"name":"Ann","name":"Bo"}`, false},
		{person, `{"name":"Ann",}`, false},
		{person, `{"name":"Ann"} x`, false},
		{`{"type":"object"}`, `{"x":[1,{"y":null}],"z":true,"w":"q"}`, true},
		{`{"type":"object","properties":{"a":{"type":"number"}},"additionalProperties":{"type":"boolean"}}`, `{"a":1.5e-3,"b":false}`, true},
		{`{"type":"object","properties":{"a":{"type":"number"}},"additionalProperties":{"type":"boolean"}}`, `{"a":1,"b":2}`, false},
		{`{"type":"object","properties":{"a":{"type":"number"}},"additionalProperties":{"type":"boolean"}}`, `{"a":1,"a":true}`, false},
		{`{"anyOf":[{"type":"integer"},{"type":"string"}]}`, `12`, true},
		{`{"anyOf":[{"type":"integer"},{"type":"string"}]}`, `"x"`, true},
		{`{"anyOf":[{"type":"integer"},{"type":"string"}]}`, `true`, false},
		{`{"type":["number","null"]}`, `null`, true},
		{`{"type":"number","nullable":true}`, `-1.25E+2`, true},
		{`{"enum":[1,12,"x"]}`, `12`, true},
		{`{"enum":[1,12,"x"]}`, `13`, false},
		{`{"const":{"a":1}}`, `{"a":1}`, true},
		{`{"items":{"type":"boolean"},"minItems":1}`, `[]`, false},
		{`{"items":{"type":"boolean"},"minItems":1}`, `[true , false]`, true},
		{`{"type":"array","maxItems":0}`, `[]`, true},
		{`{"type":"array","maxItems":0}`, `[1]`, false},
		{`{"type":"string","minLength":2}`, `"a"`, false},
		{`{"type":"string"}`, "\"a\tb\"", false},
		{`{"type":"string"}`, `"\x"`, false},
		{`{"type":"string"}`, `"\uZZZZ"`, false},
		{`{"$defs":{"node":{"type":"object","properties":{"next":{"anyOf":[{"$ref":"#/$defs/node"},{"type":"null"}]}},"required":["next"]}},"$ref":"#/$defs/node"}`, `{"next":{"next":null}}`, true},
		{`{"allOf":[{"type":"boolean"}]}`, `false`, true},
		{`true`, `[1,"2",{}]`, true},
		{`{"type":"integer"}`, strings.Repeat("9", 40), false},
		{many, `7`, true},
		{`{"type":"object","properties":{"c":{"anyOf":[{"$ref":"#"},{"type":"null"}]}}}`, `{"c":{"c":null}}`, true},
		{`{"properties":{"a":true},"additionalProperties":true}`, `{"b":{"c":1},"a":2}`, true},
		{`{"type":"string"}`, "\"\xc3\xa4\xe2\x82\xac\xf0\x9f\x98\x80\"", true},
		{`{"type":"string"}`, "\"\xc3\"", false},
		{`{"type":"string"}`, "\"\xe0\x80\x80\"", false},
		{`{"type":"string"}`, "\"\xff\"", false},
		{`{"type":"string","maxLength":1}`, "\"\xc3\xa4\"", true},
		{`{"type":"string","maxLength":1}`, "\"a\xc3\xa4\"", false},
		{`{"type":"string","maxLength":1}`, `"a\n"`, false},
	} {
		s, err := NewSchema([]byte(c.schema))
		if err != nil {
			t.Fatalf("%s: %v", c.schema, err)
		}
		if got := s.valid([]byte(c.text)); got != c.want {
			t.Errorf("%s with %s: %v, want %v", c.schema, c.text, got, c.want)
		}
	}
}

func TestSchemaWrong(t *testing.T) {
	props := map[string]any{}
	for i := range 65 {
		props[fmt.Sprint(i)] = true
	}
	b, _ := json.Marshal(map[string]any{"properties": props})
	wide := string(b)
	for _, schema := range []string{
		`{`, `false`, `3`, `{"anyOf":[]}`, `{"allOf":[true,true]}`, `{"enum":[]}`, `{"type":"thing"}`, `{"type":[1]}`, `{"type":3}`,
		`{"maxItems":-1}`, `{"minLength":1.5}`, `{"minItems":3,"maxItems":2}`, `{"properties":{"a":true},"required":["b"]}`,
		`{"$ref":"#/$defs/none"}`, `{"properties":{"a":false}}`, `{"additionalProperties":false,"items":false}`,
		`{"anyOf":[false]}`, `{"additionalProperties":3}`, `{"$defs":{"a":false},"$ref":"#/$defs/a"}`, wide,
	} {
		if _, err := NewSchema([]byte(schema)); !errors.Is(err, ErrSchema) {
			t.Errorf("%s: %v", schema, err)
		}
	}
}

func TestMustSchema(t *testing.T) {
	for _, v := range []any{func() {}, map[string]any{"type": "thing"}} {
		func() {
			defer func() {
				if recover() == nil {
					t.Errorf("%v does not panic", v)
				}
			}()
			mustSchema(v)
		}()
	}
}
