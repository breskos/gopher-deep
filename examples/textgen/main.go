// Command textgen trains a small language model on characters and lets it
// write. Without arguments it learns from the source code of Go's own standard
// library, which every Go installation contains.
package main

import (
	"context"
	"errors"
	"flag"
	"fmt"
	"log"
	"math/rand/v2"
	"os"
	"os/exec"
	"os/signal"
	"path/filepath"
	"strings"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
)

func main() {
	file := flag.String("text", "", "text file to learn from; empty uses Go source code")
	prompt := flag.String("prompt", "// ", "start of the generated text")
	epochs := flag.Int("epochs", 10, "passes over the text")
	length := flag.Int("length", 600, "characters to write")
	flag.Parse()
	// Ctrl-C ends the training; the network writes with what it has learned.
	ctx, stop := signal.NotifyContext(context.Background(), os.Interrupt)
	defer stop()
	if err := run(ctx, *file, *prompt, *epochs, *length); err != nil {
		log.Fatal(err)
	}
}

func run(ctx context.Context, file, prompt string, epochs, length int) error {
	const steps = 64 // characters that the network sees
	text, err := load(file)
	if err != nil {
		return err
	}
	v, err := data.NewVocabulary(data.Characters, []string{text}, 100)
	if err != nil {
		return err
	}
	all, err := data.NextTokens(v.Encode(text), steps, steps)
	if err != nil {
		return err
	}
	train, val, err := data.Cut(all, 0.1)
	if err != nil {
		return err
	}
	rng := rand.New(rand.NewPCG(1, 2))
	net, err := nn.New(nn.Config{Input: []int{steps}, Layers: models.LanguageModel(v.Len(), models.TransformerConfig{}), Rand: rng})
	if err != nil {
		return err
	}
	fmt.Printf("%d characters, %d parameters\n", len(text), net.NumParams())
	_, err = nn.Fit(ctx, net, train, val, nn.FitConfig{
		Epochs:       epochs,
		BatchSize:    16,
		LearningRate: 0.003,
		WarmupSteps:  200,
		ClipNorm:     1,
		WeightDecay:  0.01,
		Schedule:     nn.CosineDecay(epochs),
		Rand:         rng,
		OnEpoch: func(s nn.EpochStats) bool {
			fmt.Printf("epoch %d  loss %.3f  validation %.3f  next character right %.1f %%  %v\n",
				s.Epoch, s.TrainLoss, s.ValLoss, 100*s.ValAccuracy, s.Duration.Round(time.Second/10))
			return true
		},
	})
	if err != nil && !errors.Is(err, context.Canceled) {
		return err
	}
	fmt.Printf("\n%s", prompt)
	_, err = models.Generate(context.Background(), net, v.Encode(prompt), models.GenerateConfig{
		Tokens:      length,
		Temperature: 0.6,
		Rand:        rng,
		OnToken:     func(token int) bool { fmt.Print(v.Decode([]int{token})); return true },
	})
	fmt.Println()
	return err
}

// load reads the training text.
func load(file string) (string, error) {
	if file != "" {
		b, err := os.ReadFile(file)
		return string(b), err
	}
	root, err := exec.Command("go", "env", "GOROOT").Output()
	if err != nil {
		return "", fmt.Errorf("cannot find the Go source code, use -text: %w", err)
	}
	var text strings.Builder
	for _, pkg := range []string{"strings", "bytes", "sort", "bufio", "errors", "io"} {
		files, err := filepath.Glob(filepath.Join(strings.TrimSpace(string(root)), "src", pkg, "*.go"))
		if err != nil {
			return "", err
		}
		for _, f := range files {
			if strings.HasSuffix(f, "_test.go") {
				continue
			}
			b, err := os.ReadFile(f)
			if err != nil {
				return "", err
			}
			text.Write(b)
		}
	}
	return text.String(), nil
}
