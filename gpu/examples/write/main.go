// Command write lets a language model answer on the processor and on the graphics card and
// tells how long each one takes.
//
//	go run ./examples/write model.gguf "What is the capital of France?"
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"time"

	"github.com/breskos/gopher-deep/gpu"
	"github.com/breskos/gopher-deep/language"
)

func main() {
	tokens := flag.Int("tokens", 128, "the most tokens of an answer")
	flag.Parse()
	if flag.NArg() != 2 {
		log.Fatal("usage: write [-tokens n] model.gguf question")
	}
	path, question := flag.Arg(0), flag.Arg(1)
	card, err := gpu.Open()
	if errors.Is(err, gpu.ErrNoCard) {
		log.Print("no graphics card, only the processor writes")
	} else if err != nil {
		log.Fatal(err)
	} else {
		defer card.Close()
	}
	for _, where := range []string{"processor", "card"} {
		cfg := language.Config{}
		if where == "card" {
			if card == nil {
				break
			}
			cfg.Device = card
		}
		m, err := language.Open(path, cfg)
		if err != nil {
			log.Fatal(err)
		}
		o := language.Options{Tokens: *tokens, Greedy: true}
		// The first answer copies the weights to the card.
		if _, err := m.NewSession().Ask(context.Background(), "Hi", language.Options{Tokens: 1}); err != nil {
			log.Fatal(err)
		}
		start := time.Now()
		a, err := m.NewSession().Ask(context.Background(), question, o)
		if err != nil {
			log.Fatal(err)
		}
		took := time.Since(start).Seconds()
		fmt.Printf("%s: read %d tokens and wrote %d in %.1f s\n%s\n\n", where, a.Read, a.Tokens, took, a.Text)
	}
}
