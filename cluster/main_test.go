package cluster

import (
	"os"
	"testing"
)

// TestMain lowers the rounds of the key derivation: with 200,000 of them, every identity
// takes seconds under the race detector, which leaves too little time in tests that wait
// for computers within a few seconds.
func TestMain(m *testing.M) {
	rounds = 1000
	os.Exit(m.Run())
}
