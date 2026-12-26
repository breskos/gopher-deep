// This example writes down what is said in a WAV file with a pretrained Whisper model. It
// needs a Hugging Face model folder with the model, such as openai/whisper-base; docs/speech.md
// tells which files.
//
//	go run ./examples/whisper model-folder talk.wav
//	go run ./examples/whisper model-folder talk.wav de
//	go run ./examples/whisper model-folder talk.wav translate
//
// Without a language, the model recognizes it. translate writes the English translation.
package main

import (
	"context"
	"errors"
	"fmt"
	"log"
	"os"
	"os/signal"
	"time"

	"github.com/breskos/gopher-deep/sound"
	"github.com/breskos/gopher-deep/speech"
)

func main() {
	log.SetFlags(0)
	if err := run(os.Args[1:]); err != nil {
		log.Fatal(err)
	}
}

func run(args []string) error {
	if len(args) < 2 {
		return errors.New("usage: whisper model-folder recording.wav [language|translate]")
	}
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	m, err := speech.Load(args[0], speech.Config{})
	if err != nil {
		return err
	}
	fmt.Println(m)
	clip, err := sound.Load(args[1])
	if err != nil {
		return err
	}
	var o speech.Options
	if len(args) > 2 {
		if args[2] == "translate" {
			o.Translate = true
		} else {
			o.Language = args[2]
		}
	}
	start := time.Now()
	t, err := m.Transcribe(ctx, clip, o)
	if err != nil {
		return err
	}
	for _, s := range t.Segments {
		fmt.Printf("[%v - %v] %s\n", s.Start, s.End, s.Text)
	}
	fmt.Printf("language %s, %v of sound in %v\n", t.Language, clip.Duration().Round(time.Second), time.Since(start).Round(time.Millisecond))
	return nil
}
