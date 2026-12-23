package nn

import (
	"fmt"
	"io"
	"os"
	"strings"
	"time"
)

// progress writes the course of the training for people.
type progress struct {
	w       io.Writer
	cfg     FitConfig
	live    bool // w is a terminal, where a line can be replaced
	started time.Time
	shown   time.Time
	width   int
}

func newProgress(cfg FitConfig) *progress {
	p := &progress{w: cfg.Progress, cfg: cfg}
	if f, ok := cfg.Progress.(*os.File); ok {
		info, err := f.Stat()
		p.live = err == nil && info.Mode()&os.ModeCharDevice != 0
	}
	return p
}

// step shows the current epoch, at most five times per second. Problems with
// writing do not stop the training.
func (p *progress) step(s StepStats, loss float64) {
	if p.w == nil || !p.live {
		return
	}
	now := time.Now()
	if s.Step == 0 {
		p.started, p.shown = now, now
	}
	if now.Sub(p.shown) < 200*time.Millisecond {
		return
	}
	p.shown = now
	done := float64(s.Step+1) / float64(s.Steps)
	left := time.Duration(float64(now.Sub(p.started)) * (1 - done) / done)
	bar := strings.Repeat("=", int(20*done)) + strings.Repeat(" ", 20-int(20*done))
	p.line(fmt.Sprintf("epoch %d/%d [%s] loss %.4f, %s left", s.Epoch+1, p.cfg.Epochs, bar, loss, left.Round(time.Second)), "")
}

// line replaces the current line of the terminal.
func (p *progress) line(text, end string) {
	pad := ""
	if p.live {
		pad = strings.Repeat(" ", max(p.width-len(text), 0))
		p.width = len(text)
		text = "\r" + text
	}
	_, _ = fmt.Fprint(p.w, text, pad, end)
}

func (p *progress) epoch(s EpochStats, better bool) {
	if p.w == nil {
		return
	}
	var b strings.Builder
	fmt.Fprintf(&b, "epoch %d/%d  loss %.4f", s.Epoch+1, p.cfg.Epochs, s.TrainLoss)
	if s.HasVal {
		fmt.Fprintf(&b, "  val loss %.4f", s.ValLoss)
		if s.ValAccuracy > 0 {
			fmt.Fprintf(&b, "  accuracy %.1f %%", 100*s.ValAccuracy)
		}
		for _, m := range p.cfg.Metrics {
			if v, ok := s.Metrics[m.Name]; ok {
				fmt.Fprintf(&b, "  %s %.4f", m.Name, v)
			}
		}
	}
	fmt.Fprintf(&b, "  %s", s.Duration.Round(time.Millisecond))
	if s.Skipped > 0 {
		fmt.Fprintf(&b, "  %d steps skipped", s.Skipped)
	}
	if better {
		b.WriteString("  best")
	}
	p.line(b.String(), "\n")
}
