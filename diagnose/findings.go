package diagnose

import (
	"cmp"
	"fmt"
	"slices"

	"github.com/breskos/gopher-deep/nn"
)

// Severity tells how much a finding matters.
type Severity string

// The levels of Severity.
const (
	Note    Severity = "note"
	Warning Severity = "warning"
	Problem Severity = "problem"
)

// Finding is something worth knowing about a training run, with a suggestion.
type Finding struct {
	Severity Severity `json:"severity"`
	// Kind is a short name that does not change, such as "overfitting".
	Kind string `json:"kind"`
	// Text describes what was seen, Advice what usually helps.
	Text   string `json:"text"`
	Advice string `json:"advice"`
}

// String returns the finding as one line.
func (f Finding) String() string { return fmt.Sprintf("%s: %s %s", f.Severity, f.Text, f.Advice) }

// Explain looks for known problems in the course of a training and, if last is
// not nil, in the statistics of the layers. The rules are rough: a finding is
// a hint where to look, and none is no proof that all is well. Epochs in the
// texts count from 1.
func Explain(h *nn.History, last *Inspection) []Finding {
	var out []Finding
	add := func(s Severity, kind, text, advice string) { out = append(out, Finding{s, kind, text, advice}) }
	if h != nil && len(h.Epochs) > 0 {
		explainHistory(h, add)
	}
	if last != nil {
		explainLayers(last, add)
	}
	order := []Severity{Problem, Warning, Note}
	slices.SortStableFunc(out, func(a, b Finding) int {
		return slices.Index(order, a.Severity) - slices.Index(order, b.Severity)
	})
	return out
}

func explainHistory(h *nn.History, add func(s Severity, kind, text, advice string)) {
	epochs := h.Epochs
	first, last := epochs[0], epochs[len(epochs)-1]
	skipped, rises, steps := 0, 0, 0
	for i, e := range epochs {
		skipped += e.Skipped
		if i > 0 && e.LearningRate > 0 {
			steps++
			if e.TrainLoss > epochs[i-1].TrainLoss {
				rises++
			}
		}
	}
	switch {
	case h.Stop == nn.StopDiverged:
		add(Problem, "diverged", fmt.Sprintf("The loss became NaN or infinite in epoch %d.", last.Epoch+1),
			"Lower the learning rate, set ClipNorm to 1 and check the data for NaN and very large values.")
		return
	case skipped > 0:
		add(Warning, "skipped steps", fmt.Sprintf("%d steps were skipped because of NaN or infinite values.", skipped),
			"Lower the learning rate, set ClipNorm to 1 and check the data for NaN and very large values.")
	}
	if steps >= 6 && rises*5 >= steps*2 && last.TrainLoss > 0.5*first.TrainLoss {
		add(Warning, "unstable", fmt.Sprintf("The training loss rose in %d of %d epochs.", rises, steps),
			"Lower the learning rate or use larger batches.")
	} else if len(epochs) >= 5 && last.TrainLoss > 0.95*first.TrainLoss {
		add(Warning, "not learning", "The training loss hardly changed.",
			"Try a higher learning rate (see nn.FindLearningRate), scale the inputs to about mean 0 and deviation 1, and check that the targets belong to the inputs.")
	}
	if !last.HasVal || h.BestEpoch >= len(epochs) {
		return
	}
	best := epochs[h.BestEpoch]
	lowest := best
	for _, e := range epochs {
		if e.ValLoss < lowest.ValLoss {
			lowest = e
		}
	}
	switch {
	case last.ValLoss > 1.1*lowest.ValLoss && last.TrainLoss < lowest.TrainLoss:
		add(Warning, "overfitting", fmt.Sprintf("After epoch %d, the network learned the training data by heart: the validation loss rose from %.3g to %.3g while the training loss fell.",
			lowest.Epoch+1, lowest.ValLoss, last.ValLoss),
			"What helps: more or augmented data, WeightDecay, Dropout, a smaller network, and Patience to stop earlier. The network has the weights of the best epoch.")
	case best.ValLoss > 2*best.TrainLoss && best.ValLoss-best.TrainLoss > 0.05:
		add(Note, "gap", fmt.Sprintf("In the best epoch, the validation loss (%.3g) is much higher than the training loss (%.3g).", best.ValLoss, best.TrainLoss),
			"The network does better on data it has seen. More data, augmentation or WeightDecay can help; also check that both parts come from the same source.")
	}
	if h.Stop == nn.StopEpochs && len(epochs) >= 3 && h.BestEpoch == len(epochs)-1 {
		if before := epochs[len(epochs)-3]; last.ValLoss < 0.98*before.ValLoss {
			add(Note, "still improving", "The validation loss was still falling at the end.", "Train for more epochs, together with Patience.")
		}
	}
}

func explainLayers(r *Inspection, add func(s Severity, kind, text, advice string)) {
	if b := r.Bad(); b != nil {
		add(Problem, "not finite", fmt.Sprintf("The first NaN or infinite values are in layer %s (%s).", b.Name, b.Type),
			"Check its inputs and weights, lower the learning rate and set ClipNorm to 1.")
		return
	}
	for i, l := range r.Layers {
		if l.Type == "relu" && l.Units > 1 && 2*l.Dead >= l.Units {
			severity := Warning
			if l.Dead == l.Units {
				severity = Problem
			}
			add(severity, "dead units", fmt.Sprintf("%d of %d units of layer %s (%s) are zero for every sample.", l.Dead, l.Units, l.Name, l.Type),
				"They no longer learn. Lower the learning rate, add BatchNorm before the activation, or use LeakyReLU or GELU.")
		}
		if i < len(r.Layers)-1 && l.Units > 1 && l.Deviation == 0 {
			add(Problem, "constant output", fmt.Sprintf("Layer %s (%s) returns the same value for everything.", l.Name, l.Type),
				"No information passes through it. Check the layers before it and the scale of the inputs.")
		}
	}
	explainGradients(r, add)
}

// explainGradients compares the gradients of the layers with each other.
func explainGradients(r *Inspection, add func(s Severity, kind, text, advice string)) {
	var trained []Layer
	for _, l := range r.Layers {
		if l.Gradient > 0 {
			trained = append(trained, l)
		}
	}
	if len(trained) < 3 {
		return
	}
	slices.SortStableFunc(trained, func(a, b Layer) int { return cmp.Compare(a.Gradient, b.Gradient) })
	small, middle, large := trained[0], trained[len(trained)/2], trained[len(trained)-1]
	switch {
	case large.Gradient > 1e3*middle.Gradient && large.Gradient > 1:
		add(Warning, "exploding gradients", fmt.Sprintf("The gradients of layer %s (%s) are %.0f times larger than usual in this network.",
			large.Name, large.Type, large.Gradient/middle.Gradient),
			"Set ClipNorm to 1, lower the learning rate or add BatchNorm or LayerNorm.")
	case small.Gradient < 1e-4*large.Gradient:
		add(Warning, "vanishing gradients", fmt.Sprintf("The gradients of layer %s (%s) are %.0f times smaller than those of layer %s (%s).",
			small.Name, small.Type, large.Gradient/small.Gradient, large.Name, large.Type),
			"The layer hardly learns. Use Residual blocks, BatchNorm or LayerNorm, and ReLU or GELU instead of Sigmoid or Tanh.")
	}
}
