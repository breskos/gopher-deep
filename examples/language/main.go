// This example runs a language model on your computer. It needs a file with a model in the
// format GGUF, or a folder of Hugging Face; docs/language.md tells where to find them.
//
//	go run ./examples/language chat model.gguf [draft.gguf]
//	go run ./examples/language serve model.gguf [draft.gguf]
//	go run ./examples/language classify model.gguf reviews.csv
//
// chat talks in the terminal, serve answers over HTTP on localhost:8080 for four users at a
// time, and classify reads a table with the columns label and text, asks the model for the
// label of every text and counts how often it is right, all without training. A small draft
// model of the same family, such as Qwen2.5-0.5B for Qwen2.5-7B, makes chat and serve
// faster.
package main

import (
	"bufio"
	"context"
	"encoding/csv"
	"errors"
	"fmt"
	"log"
	"math"
	"net/http"
	"os"
	"os/signal"
	"slices"
	"strings"
	"time"

	"github.com/breskos/gopher-deep/language"
)

func main() {
	log.SetFlags(0)
	if err := run(os.Args[1:]); err != nil {
		log.Fatal(err)
	}
}

func run(args []string) error {
	if len(args) < 2 {
		return errors.New("usage: language chat|serve model.gguf [draft.gguf], or language classify model.gguf table.csv")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	m, err := language.Open(args[1], language.Config{})
	if err != nil {
		return err
	}
	fmt.Println(m)
	var o language.Options
	if len(args) == 3 && args[0] != "classify" {
		if o.Draft, err = language.Open(args[2], language.Config{}); err != nil {
			return err
		}
		fmt.Println("draft:", o.Draft)
	}
	switch {
	case args[0] == "chat":
		return chat(ctx, m, o)
	case args[0] == "serve":
		return serve(ctx, m, o)
	case args[0] == "classify" && len(args) == 3:
		return classify(ctx, m, args[2])
	}
	return fmt.Errorf("unknown command %q", args)
}

func chat(ctx context.Context, m *language.Model, o language.Options) error {
	s := m.NewSession("You are a helpful assistant. Answer briefly.")
	fmt.Print("Ask something, or end with Ctrl+D.\n> ")
	for lines := bufio.NewScanner(os.Stdin); lines.Scan(); fmt.Print("\n> ") {
		if strings.TrimSpace(lines.Text()) == "" {
			continue
		}
		start := time.Now()
		o.OnText = func(text string) bool { fmt.Print(text); return true }
		a, err := s.Ask(ctx, lines.Text(), o)
		if err != nil {
			return err
		}
		fmt.Printf("\n(%d tokens, %.1f per second)\n", a.Tokens, float64(a.Tokens)/time.Since(start).Seconds())
	}
	return nil
}

func serve(ctx context.Context, m *language.Model, o language.Options) error {
	h, err := language.NewHandler(m, language.ServerConfig{Sessions: 4, Options: o})
	if err != nil {
		return err
	}
	server := &http.Server{Addr: "localhost:8080", Handler: h, ReadHeaderTimeout: 10 * time.Second}
	go func() {
		<-ctx.Done()
		_ = server.Close()
	}()
	fmt.Println(`Try: curl localhost:8080/v1/chat/completions -d '{"messages": [{"role": "user", "content": "Hello!"}]}'`)
	if err := server.ListenAndServe(); !errors.Is(err, http.ErrServerClosed) {
		return err
	}
	return nil
}

func classify(ctx context.Context, m *language.Model, path string) error {
	f, err := os.Open(path)
	if err != nil {
		return err
	}
	defer func() { _ = f.Close() }()
	rows, err := csv.NewReader(f).ReadAll()
	if err != nil {
		return err
	}
	label, text, part := slices.Index(rows[0], "label"), slices.Index(rows[0], "text"), slices.Index(rows[0], "part")
	if label < 0 || text < 0 {
		return errors.New("the table needs the columns label and text")
	}
	rows = slices.DeleteFunc(rows[1:], func(r []string) bool { return part >= 0 && r[part] != "test" })
	var labels []string
	for _, r := range rows {
		if !slices.Contains(labels, r[label]) {
			labels = append(labels, r[label])
		}
	}
	slices.Sort(labels)
	system := language.Message{Role: "system", Text: "You classify texts. Answer only with one of these labels: " + strings.Join(labels, ", ") + "."}

	s, right, start := m.NewSession(), 0, time.Now()
	for i, r := range rows {
		p, err := s.Choose(ctx, []language.Message{system, {Role: "user", Text: r[text]}}, labels)
		if err != nil {
			return err
		}
		best := 0
		for k := range p {
			if p[k] > p[best] {
				best = k
			}
		}
		if labels[best] == r[label] {
			right++
		}
		if n := i + 1; n%50 == 0 || n == len(rows) {
			share := float64(right) / float64(n)
			fmt.Printf("%d texts: %.1f %% right (± %.1f), %v per text\n", n, 100*share, 196*math.Sqrt(share*(1-share)/float64(n)), (time.Since(start) / time.Duration(n)).Round(time.Millisecond))
		}
	}
	return nil
}
