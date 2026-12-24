package main

import (
	"strings"
	"testing"
)

func TestCheck(t *testing.T) {
	const profile = `mode: set
m/a/x.go:1.1,2.2 3 0
m/a/x.go:1.1,2.2 3 1
m/a/x.go:3.1,4.2 1 0
m/b/y.go:1.1,2.2 5 1
m/examples/c/main.go:1.1,2.2 9 0
`
	var out strings.Builder
	low, err := check(&out, strings.NewReader(profile), 80)
	if want := " 75.0 %  m/a  too low\n100.0 %  m/b\n"; low != 1 || err != nil || out.String() != want {
		t.Errorf("%d %v\n%s", low, err, out.String())
	}
	for _, bad := range []string{"nonsense", "a.go:1 x 1"} {
		if _, err := check(&out, strings.NewReader(bad), 80); err == nil {
			t.Errorf("no error for %q", bad)
		}
	}
}
