package diagnose_test

import (
	"context"
	"fmt"

	"github.com/breskos/gopher-deep/diagnose"
	"github.com/breskos/gopher-deep/models"
	"github.com/breskos/gopher-deep/nn"
)

// The second convolution of this network does most of the work.
func ExampleProfile() {
	net, err := nn.New(nn.Config{Input: []int{1, 28, 28}, Layers: models.CNN(10)})
	if err != nil {
		panic(err)
	}
	costs, err := diagnose.Profile(context.Background(), net, 1)
	if err != nil {
		panic(err)
	}
	for _, l := range costs.Layers {
		if l.Work > 0 {
			fmt.Println(l.Type, l.Work)
		}
	}
	// Output:
	// conv 56448
	// conv 225792
	// dense 50176
	// dense 640
}
