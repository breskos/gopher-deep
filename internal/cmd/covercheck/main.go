// Command covercheck prints the test coverage of every package and fails if one is
// below the minimum. Every package counts on its own, so that a well tested one
// cannot hide another, but all tests count for it: many kernels are tested through
// the packages that use them.
//
//	go test -coverpkg=./... -coverprofile=coverage.out ./...
//	go run ./internal/cmd/covercheck -min 95 coverage.out
package main

import (
	"bufio"
	"flag"
	"fmt"
	"io"
	"maps"
	"os"
	"path"
	"slices"
	"strconv"
	"strings"
)

func main() {
	least := flag.Float64("min", 95, "smallest coverage of a package in percent")
	flag.Parse()
	f, err := os.Open(flag.Arg(0))
	if err == nil {
		var low int
		if low, err = check(os.Stdout, f, *least); err == nil && low > 0 {
			err = fmt.Errorf("%d packages below %g %%", low, *least)
		}
	}
	if err != nil {
		fmt.Fprintln(os.Stderr, "covercheck:", err)
		os.Exit(1)
	}
}

// skipped are packages without tests of their own on purpose.
func skipped(pkg string) bool {
	return strings.Contains(pkg, "/examples/") || strings.Contains(pkg, "/internal/cmd/") || strings.HasSuffix(pkg, "/internal/usecases")
}

// check writes the coverage of every package in a profile and returns how many are
// below least.
func check(w io.Writer, profile io.Reader, least float64) (low int, err error) {
	type block struct {
		statements int
		run        bool
	}
	blocks := map[string]block{} // several test programs report the same block
	s := bufio.NewScanner(profile)
	for s.Scan() {
		fields := strings.Fields(s.Text())
		if len(fields) == 2 && fields[0] == "mode:" {
			continue
		}
		if len(fields) != 3 {
			return 0, fmt.Errorf("unexpected line %q", s.Text())
		}
		n, err := strconv.Atoi(fields[1])
		if err != nil {
			return 0, err
		}
		blocks[fields[0]] = block{n, blocks[fields[0]].run || fields[2] != "0"}
	}
	if err := s.Err(); err != nil {
		return 0, err
	}
	all, run := map[string]int{}, map[string]int{}
	for at, b := range blocks {
		file, _, _ := strings.Cut(at, ":")
		pkg := path.Dir(file)
		if skipped(pkg) {
			continue
		}
		all[pkg] += b.statements
		if b.run {
			run[pkg] += b.statements
		}
	}
	for _, pkg := range slices.Sorted(maps.Keys(all)) {
		share, mark := 100*float64(run[pkg])/float64(max(all[pkg], 1)), ""
		if share < least {
			low++
			mark = "  too low"
		}
		if _, err := fmt.Fprintf(w, "%5.1f %%  %s%s\n", share, pkg, mark); err != nil {
			return low, err
		}
	}
	return low, nil
}
