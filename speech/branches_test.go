package speech

import (
	"context"
	"testing"

	"github.com/breskos/gopher-deep/tensor"
)

func TestBrokenWeights(t *testing.T) {
	ctx := context.Background()
	wrong, _ := tensor.New(3, 5)
	load := func() *Model {
		m, err := Load(newTiny(false).write(t, nil), Config{})
		if err != nil {
			t.Fatal(err)
		}
		return m
	}
	// The encoder fails.
	m := load()
	m.encoderNorm.gain = wrong
	if _, err := m.Transcribe(ctx, noise(1), Options{Language: "de", Tokens: 2}); err == nil {
		t.Error("Transcribe with a broken encoder")
	}
	if _, err := m.Language(ctx, noise(1)); err == nil {
		t.Error("Language with a broken encoder")
	}
	// The decoder fails.
	m = load()
	m.decoderNorm.gain = wrong
	for name, o := range map[string]Options{"detected": {Tokens: 2}, "given": {Language: "de", Tokens: 2}} {
		if _, err := m.Transcribe(ctx, noise(1), o); err == nil {
			t.Errorf("Transcribe with a broken decoder, language %s", name)
		}
	}
	if _, err := m.Language(ctx, noise(1)); err == nil {
		t.Error("Language with a broken decoder")
	}
}

func TestNothingToWrite(t *testing.T) {
	m, err := Load(newTiny(false).write(t, nil), Config{})
	if err != nil {
		t.Fatal(err)
	}
	// With every ordinary token banned, the end comes first.
	m.suppress = nil
	for id := range m.end {
		m.suppress = append(m.suppress, id)
	}
	tr, err := m.Transcribe(context.Background(), noise(1), Options{Language: "de", Tokens: 3})
	if err != nil || tr.Text != "" || len(tr.Segments) != 1 || tr.Segments[0].Text != "" {
		t.Errorf("%+v, %v", tr, err)
	}
}
