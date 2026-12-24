package models

import "github.com/breskos/gopher-deep/nn"

// Recommender returns a network that learns which items suit which users from
// what they have bought, read or clicked. The input is the number of a user and
// the number of an item, as data.Classification takes them:
//
//	// User 0 bought the items 17 and 4, user 1 item 17.
//	x, err := tensor.FromSlice([]float32{0, 17, 0, 4, 1, 17}, 3, 2)
//	set, err := data.Classification(x, []int{17, 4, 17}) // the item as class
//
// Train it with nn.MatchPairs. For ratings, add nn.Dot() at the end and train
// with values as targets instead. size is the number of values that describe a
// user or an item, typically 16 to 128.
//
// Network.Tower(0) then turns users into rows, Tower(1) items, and explain.Index
// finds the best items for a user. To use more than the number, such as the age
// or the price, build the two towers yourself with nn.Towers.
func Recommender(users, items, size int) []nn.Layer {
	tower := func(entries int) nn.Input {
		return nn.Input{Shape: []int{1}, Layers: []nn.Layer{nn.Embedding(entries, size), nn.Flatten()}}
	}
	return []nn.Layer{nn.Towers(tower(users), tower(items))}
}
