package language

import (
	"context"
	"runtime"
	"strings"
	"testing"
)

// TestBorrow checks that the methods of Model reuse the memory of their sessions and start
// each call as with a new session.
func TestBorrow(t *testing.T) {
	m, other := tinyModel(t), tinyModel(t)
	ctx := context.Background()
	options := []string{"x", "xy", "z"}

	s := m.borrow()
	s.Messages = conversation("a")
	if _, err := s.Choose(ctx, conversation("th th"), options); err != nil {
		t.Fatal(err)
	}
	draft := m.NewSession()
	if _, err := draft.read(ctx, []int{1, 2}, nil); err != nil {
		t.Fatal(err)
	}
	s.draft = draft
	m.giveBack(s)
	if len(s.tokens) != 0 || s.Messages != nil || len(draft.tokens) != 0 {
		t.Error("not emptied", len(s.tokens), s.Messages, len(draft.tokens))
	}

	// A session of another model is never lent.
	other.spare.Put(m.NewSession())
	if got := other.borrow(); got.m != other {
		t.Error("session of another model")
	}

	// The same answers as with a new session, whatever the calls before.
	want, err := m.NewSession().Choose(ctx, conversation("th"), options)
	if err != nil {
		t.Fatal(err)
	}
	for i := range 3 {
		if _, err := m.Choose(ctx, conversation(strings.Repeat("th ", 1+10*i)), options); err != nil {
			t.Fatal(err)
		}
	}
	if got, err := m.Choose(ctx, conversation("th"), options); err != nil || !equalFloats(got, want) {
		t.Error(got, want, err)
	}

	if raceDetector {
		return
	}
	// Much less memory per call than a new session.
	measure := func(call func()) uint64 {
		var a, b runtime.MemStats
		call()
		runtime.ReadMemStats(&a)
		for range 20 {
			call()
		}
		runtime.ReadMemStats(&b)
		return (b.TotalAlloc - a.TotalAlloc) / 20
	}
	text := conversation(strings.Repeat("th ", 40))
	fresh := measure(func() { _, _ = m.NewSession().Choose(ctx, text, options) })
	pooled := measure(func() { _, _ = m.Choose(ctx, text, options) })
	if pooled > fresh/2 {
		t.Errorf("%d bytes per call, %d with a new session", pooled, fresh)
	}
}

func equalFloats(a, b []float64) bool {
	if len(a) != len(b) {
		return false
	}
	for i := range a {
		if a[i] != b[i] {
			return false
		}
	}
	return true
}
