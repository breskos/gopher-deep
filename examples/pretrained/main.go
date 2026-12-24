// Command pretrained says what is on photos, with a network that others have trained. It
// downloads the network once and works without a connection afterwards.
//
//	go run ./examples/pretrained -model efficientnet cat.jpg street.png
package main

import (
	"cmp"
	"context"
	"flag"
	"fmt"
	"log"
	"os"
	"os/signal"
	"slices"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/hub"
)

func main() {
	model := flag.String("model", "mobilenet", "name of the network")
	dir := flag.String("dir", "", "folder for the files, by default that of the system")
	flag.Usage = func() {
		_, _ = fmt.Fprintln(flag.CommandLine.Output(), "pretrained [options] photo...\n\nNetworks:")
		for _, m := range hub.Models() {
			_, _ = fmt.Fprintf(flag.CommandLine.Output(), "  %-13s %6.0f MB  %-13s %s\n", m.Name, float64(m.Size())/1e6, m.License, m.About)
		}
		flag.PrintDefaults()
	}
	flag.Parse()
	if flag.NArg() == 0 {
		flag.Usage()
		os.Exit(2)
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, *model, *dir, flag.Args()); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, model, dir string, photos []string) error {
	net, err := hub.Photos(ctx, model, hub.PhotoConfig{Config: hub.Config{Dir: dir, Progress: os.Stderr}})
	if err != nil {
		return err
	}
	for _, path := range photos {
		x, err := data.ReadImage(path, hub.PhotoSize())
		if err != nil {
			return err
		}
		scores, err := net.Scores(x)
		if err != nil {
			return err
		}
		names := net.Labels()
		slices.SortFunc(names, func(a, b string) int { return cmp.Compare(scores[b], scores[a]) })
		fmt.Printf("%s:", path)
		for _, name := range names[:3] {
			fmt.Printf("  %s %.0f %%", name, 100*scores[name])
		}
		fmt.Println()
	}
	return nil
}
