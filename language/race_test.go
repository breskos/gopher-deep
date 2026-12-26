//go:build race

package language

// raceDetector tells that sync.Pool drops sessions on purpose, so memory is not measured.
const raceDetector = true
