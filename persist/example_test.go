package persist_test

import (
	"bytes"
	"fmt"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/persist"
)

// WriteNetwork and ReadNetwork work with any storage, for example a database.
func ExampleWriteNetwork() {
	net, err := nn.New(nn.Config{Input: []int{4}, Layers: []nn.Layer{nn.Dense(8), nn.ReLU(), nn.Dense(2)}})
	if err != nil {
		panic(err)
	}
	var b bytes.Buffer
	if err := persist.WriteNetwork(&b, net); err != nil {
		panic(err)
	}
	loaded, err := persist.ReadNetwork(bytes.NewReader(b.Bytes()), int64(b.Len()))
	if err != nil {
		panic(err)
	}
	fmt.Println(loaded.Input(), loaded.Output(), loaded.NumParams())
	// Output: [4] [2] 58
}
