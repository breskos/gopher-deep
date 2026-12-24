package usecases

import (
	"context"
	"math"
	"os"
	"strings"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
)

// reviews tells positive from negative sentences.
func reviews(ctx context.Context, dir string) (Result, error) {
	rows, err := table(dir + "/reviews.csv")
	if err != nil {
		return Result{}, err
	}
	var texts, ttexts []string
	var classes, tclasses []int
	for _, r := range rows {
		c := 0
		if r["label"] == "positive" {
			c = 1
		}
		if r["part"] == "test" {
			ttexts, tclasses = append(ttexts, r["text"]), append(tclasses, c)
		} else {
			texts, classes = append(texts, r["text"]), append(classes, c)
		}
	}
	const steps, epochs = 32, 8
	v, err := data.NewVocabulary(data.Words, texts, 3000)
	if err != nil {
		return Result{}, err
	}
	training, err := v.Texts(texts, classes, steps)
	if err != nil {
		return Result{}, err
	}
	test, err := v.Texts(ttexts, tclasses, steps)
	if err != nil {
		return Result{}, err
	}
	n, r, err := train(ctx, []nn.Layer{
		nn.Embedding(v.Len(), 32), nn.Dropout(0.3), nn.Conv1D(64, 3), nn.ReLU(), nn.MaxSteps(), nn.Dropout(0.5), nn.Dense(2),
	}, []int{steps}, training, nn.FitConfig{Epochs: epochs, LearningRate: 0.002, WeightDecay: 0.05})
	if err != nil {
		return r, err
	}
	r.Baseline, r.Simple = naiveBayes(v, texts, ttexts, classes, tclasses), "counting words (naive Bayes)"
	r.Score, err = accuracy(ctx, n, test)
	return r, err
}

// naiveBayes returns the accuracy of a classifier that only counts words.
func naiveBayes(v *data.Vocabulary, texts, ttexts []string, classes, tclasses []int) float64 {
	count := [2][]float64{make([]float64, v.Len()), make([]float64, v.Len())}
	var total [2]float64
	for i, t := range texts {
		for _, w := range v.Encode(t) {
			count[classes[i]][w]++
			total[classes[i]]++
		}
	}
	right := 0
	for i, t := range ttexts {
		var score float64
		for _, w := range v.Encode(t) {
			score += math.Log((count[1][w]+1)/(total[1]+float64(v.Len()))) - math.Log((count[0][w]+1)/(total[0]+float64(v.Len())))
		}
		if (score > 0) == (tclasses[i] == 1) {
			right++
		}
	}
	return float64(right) / float64(len(ttexts))
}

// fairyTales predicts the next character of a text.
func fairyTales(ctx context.Context, dir string) (Result, error) {
	b, err := os.ReadFile(dir + "/grimm.txt")
	if err != nil {
		return Result{}, err
	}
	text := string(b)
	const steps, epochs = 64, 6
	v, err := data.NewVocabulary(data.Characters, []string{text}, 0)
	if err != nil {
		return Result{}, err
	}
	tokens := v.Encode(text)
	split := len(tokens) * 9 / 10
	training, err := data.NextTokens(tokens[:split], steps, steps)
	if err != nil {
		return Result{}, err
	}
	test, err := data.NextTokens(tokens[split:], steps, steps)
	if err != nil {
		return Result{}, err
	}
	n, r, err := train(ctx, models.LanguageModel(v.Len(), models.TransformerConfig{Dropout: -1}), []int{steps}, training,
		nn.FitConfig{Epochs: epochs, BatchSize: 16, LearningRate: 0.003, WarmupSteps: 200, ClipNorm: 1, WeightDecay: 0.01, Schedule: nn.CosineDecay(epochs)})
	if err != nil {
		return r, err
	}
	r.Baseline, r.Simple = previous(tokens[:split], tokens[split:]), "counting what follows the last 7 characters"
	if r.Score, err = accuracy(ctx, n, test); err != nil {
		return r, err
	}
	written, err := models.Generate(context.Background(), n, v.Encode("Once upon a time "), models.GenerateConfig{Tokens: 160, Temperature: 0.5, Rand: random(5)})
	r.Note = strings.Join(strings.Fields("Once upon a time "+v.Decode(written)), " ")
	return r, err
}

// previous returns the accuracy of choosing the token that has followed the
// last tokens most often. It looks at up to seven tokens and takes the longest
// context that the training text contains at least twice.
func previous(training, test []int) float64 {
	const most = 7
	type next struct{ total, best, times int }
	contexts := map[string]next{}
	counts := map[string]int{}
	key := func(tokens []int) string {
		b := make([]rune, len(tokens))
		for i, t := range tokens {
			b[i] = rune(t)
		}
		return string(b)
	}
	for i := range training {
		for n := range min(i, most) + 1 {
			k, full := key(training[i-n:i]), key(training[i-n:i+1])
			counts[full]++
			c := contexts[k]
			if c.total++; counts[full] > c.times {
				c.best, c.times = training[i], counts[full]
			}
			contexts[k] = c
		}
	}
	right := 0
	for i := range test {
		for n := min(i, most); n >= 0; n-- {
			if c := contexts[key(test[i-n:i])]; c.total >= 2 || n == 0 {
				if c.best == test[i] {
					right++
				}
				break
			}
		}
	}
	return float64(right) / float64(len(test))
}
