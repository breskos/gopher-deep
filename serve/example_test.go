package serve_test

import (
	"fmt"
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
