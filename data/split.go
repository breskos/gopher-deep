package data

import (
	"strings"
	"unicode"
)

// The patterns with which large language models divide texts into words, as they stand in
// their tokenizer.json. Go's package regexp cannot look ahead, so they are written as code.
const (
	llamaPattern = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
	qwenPattern  = `(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+`
)

var splits = map[string]func(string) []string{
	llamaPattern: func(text string) []string { return modernPieces(text, 3) },
	qwenPattern:  func(text string) []string { return modernPieces(text, 1) },
}

// singleDigits is pieces with every digit on its own.
func singleDigits(text string) []string {
	var out []string
	from := 0
	for i, r := range text {
		if !unicode.IsNumber(r) {
			continue
		}
		if i > from {
			out = append(out, pieces(text[from:i])...)
		}
		from = i + len(string(r))
		out = append(out, text[i:from])
	}
	return append(out, pieces(text[from:])...)
}

// modernPieces divides a text like Llama 3 and Qwen. digits is the number of digits that stay
// together.
func modernPieces(text string, digits int) []string {
	var out []string
	rs := []rune(text)
	for i := 0; i < len(rs); {
		j := i + modernPiece(rs[i:], digits)
		out = append(out, string(rs[i:j]))
		i = j
	}
	return out
}

func isNewline(r rune) bool { return r == '\r' || r == '\n' }

// length returns how many characters at the start of rs belong to a class.
func length(rs []rune, class func(rune) bool) int {
	for i, r := range rs {
		if !class(r) {
			return i
		}
	}
	return len(rs)
}

// modernPiece returns the length of the first piece.
func modernPiece(rs []rune, digits int) int {
	if rs[0] == '\'' {
		for _, s := range []string{"'s", "'t", "'re", "'ve", "'m", "'ll", "'d"} {
			if len(rs) >= len(s) && strings.EqualFold(string(rs[:len(s)]), s) {
				return len(s)
			}
		}
	}
	// Letters, with any one character before them.
	if n := length(rs, unicode.IsLetter); n > 0 {
		return n
	}
	if unicode.IsNumber(rs[0]) {
		return min(length(rs, unicode.IsNumber), digits)
	}
	if !isNewline(rs[0]) {
		if n := length(rs[1:], unicode.IsLetter); n > 0 {
			return 1 + n
		}
	}
	// Punctuation, with a space before it and the ends of lines after it.
	space := 0
	if rs[0] == ' ' {
		space = 1
	}
	if n := space + length(rs[space:], isOther); n > space {
		return n + length(rs[n:], isNewline)
	}
	// White space up to the last end of a line, or else without the last one, which belongs
	// to the next word.
	n := length(rs, unicode.IsSpace)
	for i := n; i > 0; i-- {
		if isNewline(rs[i-1]) {
			return i
		}
	}
	if n < len(rs) && n > 1 {
		n--
	}
	return n
}
