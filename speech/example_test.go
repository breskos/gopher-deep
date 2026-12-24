package speech_test

import (
	"context"
	"fmt"
	"log"

	"github.com/breskos/gopher-deep/sound"
	"github.com/breskos/gopher-deep/speech"
)

func ExampleModel_Transcribe() {
	m, err := speech.Load("whisper-base", speech.Config{})
	if err != nil {
		log.Fatal(err)
	}
	clip, err := sound.Load("talk.wav")
	if err != nil {
		log.Fatal(err)
	}
	t, err := m.Transcribe(context.Background(), clip, speech.Options{})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(t.Language, t.Text)
}

func ExampleModel_Language() {
	m, err := speech.Load("whisper-base", speech.Config{})
	if err != nil {
		log.Fatal(err)
	}
	clip, err := sound.Load("talk.wav")
	if err != nil {
		log.Fatal(err)
	}
	shares, err := m.Language(context.Background(), clip)
	if err != nil {
		log.Fatal(err)
	}
	fmt.Printf("German: %.2f\n", shares["de"])
}
