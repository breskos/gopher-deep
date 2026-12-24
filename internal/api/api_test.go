// Package api guards the public API: a test fails if an exported name is
// added, changed or removed without updating testdata/api.txt.
package api

import (
	"flag"
	"go/ast"
	"go/parser"
	"go/printer"
	"go/token"
	"os"
	"path/filepath"
	"slices"
	"strings"
	"testing"
)

var update = flag.Bool("update", false, "accept the current API")

const file = "testdata/api.txt"

func TestAPI(t *testing.T) {
	var got []string
	files, err := filepath.Glob("../../*/*.go")
	if err != nil {
		t.Fatal(err)
	}
	last := ""
	for _, f := range files {
		if pkg := filepath.Base(filepath.Dir(f)); pkg != last {
			got = append(got, declarations(t, pkg)...)
			last = pkg
		}
	}
	if *update {
		if err := os.WriteFile(file, []byte(strings.Join(got, "\n")+"\n"), 0o600); err != nil {
			t.Fatal(err)
		}
	}
	b, err := os.ReadFile(file)
	if err != nil {
		t.Fatal(err)
	}
	want := strings.Split(strings.TrimSpace(strings.ReplaceAll(string(b), "\r\n", "\n")), "\n")
	for _, l := range want {
		if !slices.Contains(got, l) {
			t.Errorf("removed or changed, which breaks programs: %s", l)
		}
	}
	for _, l := range got {
		if !slices.Contains(want, l) {
			t.Errorf("new: %s", l)
		}
	}
	if t.Failed() {
		t.Log("If this is intended, run: go test ./internal/api -update")
	}
}

// declarations returns every exported declaration of a package as one line.
func declarations(t *testing.T, pkg string) []string {
	t.Helper()
	files, err := filepath.Glob(filepath.Join("..", "..", pkg, "*.go"))
	if err != nil || len(files) == 0 {
		t.Fatalf("%s: no files, %v", pkg, err)
	}
	var out []string
	for _, name := range files {
		if strings.HasSuffix(name, "_test.go") {
			continue
		}
		fset := token.NewFileSet()
		f, err := parser.ParseFile(fset, name, nil, 0)
		if err != nil {
			t.Fatal(err)
		}
		if !ast.FileExports(f) {
			continue
		}
		for _, d := range f.Decls {
			switch d := d.(type) {
			case *ast.FuncDecl:
				if d.Recv != nil && !exportedReceiver(d.Recv.List[0].Type) {
					continue
				}
				d.Body = nil
				out = append(out, line(t, fset, pkg, d))
			case *ast.GenDecl:
				for _, s := range d.Specs {
					if d.Tok != token.IMPORT {
						out = append(out, line(t, fset, pkg+": "+d.Tok.String(), s))
					}
				}
			}
		}
	}
	slices.Sort(out)
	return out
}

// exportedReceiver tells if programs can name the type of a method.
func exportedReceiver(e ast.Expr) bool {
	switch e := e.(type) {
	case *ast.StarExpr:
		return exportedReceiver(e.X)
	case *ast.IndexExpr:
		return exportedReceiver(e.X)
	case *ast.Ident:
		return e.IsExported()
	}
	return true
}

func line(t *testing.T, fset *token.FileSet, prefix string, node any) string {
	t.Helper()
	var b strings.Builder
	if err := printer.Fprint(&b, fset, node); err != nil {
		t.Fatal(err)
	}
	// Fields are separated by semicolons instead of lines.
	var parts []string
	for _, l := range strings.Split(b.String(), "\n") {
		if l = strings.Join(strings.Fields(l), " "); l != "" {
			parts = append(parts, l)
		}
	}
	return prefix + ": " + strings.Join(parts, "; ")
}
