package language_test

import (
	"context"
	"fmt"
	"log"

	"github.com/breskos/gopher-deep/language"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/serve"
)

func ExampleModel_Chat() {
	m, err := language.Load("SmolLM2-135M-Instruct-Q8_0.gguf", language.Config{})
	if err != nil {
		log.Fatal(err)
	}
	question := []language.Message{{Role: "user", Text: "Why is the sky blue?"}}
	answer, err := m.Chat(context.Background(), question, language.Options{Tokens: 100})
	if err != nil {
		log.Fatal(err)
	}
	fmt.Println(answer.Text)
}

func ExampleModel_Choose() {
	m, err := language.Load("model.gguf", language.Config{})
	if err != nil {
		log.Fatal(err)
	}
	classes := []string{"complaint", "question", "praise"}
	p, err := m.Choose(context.Background(), []language.Message{
		{Role: "system", Text: "You sort mails. Answer only with complaint, question or praise."},
		{Role: "user", Text: "When do you open on Sunday?"},
	}, classes)
	if err != nil {
		log.Fatal(err)
	}
	for i, class := range classes {
		fmt.Printf("%s: %.2f\n", class, p[i])
	}
}

func ExampleModel_Adapt() {
	m, err := language.Load("model.gguf", language.Config{})
	if err != nil {
		log.Fatal(err)
	}
	set, err := m.Conversations([][]language.Message{
		{{Role: "user", Text: "two lamps, one broken"}, {Role: "assistant", Text: "broken"}},
		{{Role: "user", Text: "wrong color"}, {Role: "assistant", Text: "exchange"}},
	}, 128)
	if err != nil {
		log.Fatal(err)
	}
	a, err := m.Adapt(language.AdaptConfig{Steps: 128})
	if err != nil {
		log.Fatal(err)
	}
	if _, err := a.Fit(context.Background(), set, nil, nn.FitConfig{}); err != nil {
		log.Fatal(err)
	}
	if err := a.Save("orders.safetensors"); err != nil {
		log.Fatal(err)
	}
}

func ExampleNewHandler() {
	m, err := language.Load("model.gguf", language.Config{})
	if err != nil {
		log.Fatal(err)
	}
	h, err := language.NewHandler(m, language.ServerConfig{Sessions: 2})
	if err != nil {
		log.Fatal(err)
	}
	// serve.ListenAndServe sets timeouts and stops in order when the context ends.
	if err := serve.ListenAndServe(context.Background(), "localhost:8080", h); err != nil {
		log.Fatal(err)
	}
}
