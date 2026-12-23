package serve_test

import (
	"fmt"
	"log/slog"
	"net/http"
	"net/http/httptest"
	"strings"

	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/serve"
)

// Asks a server for a prediction. A real program passes the handler to
// http.ListenAndServe.
func ExampleNewHandler() {
	net, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.ReLU()}, Labels: []string{"left", "right"}})
	if err != nil {
		panic(err)
	}
	handler, err := serve.NewHandler(net, serve.Config{})
	if err != nil {
		panic(err)
	}
	defer handler.Close()

	r := httptest.NewRequest(http.MethodPost, "/predict", strings.NewReader(`{"input": [0, 0]}`))
	w := httptest.NewRecorder()
	handler.ServeHTTP(w, r)
	fmt.Println(w.Code, w.Body)
	// Output: 200 {"output":[0,0],"label":"left","scores":{"left":0.5,"right":0.5}}
}

// Replaces a network while the server runs, and goes back.
func ExampleHandler_Swap() {
	network := func() *nn.Network {
		net, err := nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(2)}, Labels: []string{"left", "right"}})
		if err != nil {
			panic(err)
		}
		return net
	}
	handler, err := serve.NewHandler(network(), serve.Config{Version: "v1", Logger: slog.New(slog.DiscardHandler)})
	if err != nil {
		panic(err)
	}
	defer handler.Close()

	if err := handler.Swap(serve.Model{Network: network(), Version: "v2"}); err != nil {
		panic(err)
	}
	fmt.Println(handler.Version())
	if err := handler.Rollback(); err != nil {
		panic(err)
	}
	fmt.Println(handler.Version())
	// Output:
	// v2
	// v1
}
