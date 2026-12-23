// Command usecases trains and tests networks on the data sets of
// gopher-deep-data and prints a table:
//
//	go run ./internal/cmd/usecases -data ../gopher-deep-data [name...]
//
// images/cifar10 trains for about half an hour and only runs if it is named.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"slices"
	"time"

	"github.com/breskos/gopher-deep/internal/usecases"
)

func main() {
	root := flag.String("data", "../gopher-deep-data", "checkout of gopher-deep-data")
	flag.Parse()
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, *root, flag.Args()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, root string, names []string) error {
	fmt.Println("| Use case | Metric | gopher-deep | Simple method | Samples | Parameters | Training | Prediction |")
	fmt.Println("| --- | --- | ---: | --- | ---: | ---: | ---: | ---: |")
	var notes []string
	for _, c := range usecases.All() {
		if len(names) > 0 && !slices.Contains(names, c.Name) || len(names) == 0 && c.Slow {
			continue
		}
		r, err := c.Run(ctx, root)
		if errors.Is(err, usecases.ErrNoData) {
			notes = append(notes, "skipped: "+err.Error())
			continue
		}
		if err != nil {
			return err
		}
		score := func(v float64) string {
			if c.Lower {
				return fmt.Sprintf("%.1f", v)
			}
			return fmt.Sprintf("%.1f %%", 100*v)
		}
		fmt.Printf("| %s | %s | %s | %s, %s | %d | %d | %.1f s | %v |\n", c.Name, c.Metric, score(r.Score), score(r.Baseline), r.Simple,
			r.Samples, r.Params, r.Train.Seconds(), r.Predict.Round(time.Microsecond))
		if r.Note != "" {
			notes = append(notes, c.Name+": "+r.Note)
		}
	}
	fmt.Println()
	for _, n := range notes {
		fmt.Println(n)
	}
	return nil
}
