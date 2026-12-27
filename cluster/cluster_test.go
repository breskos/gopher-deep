package cluster

import (
	"context"
	"errors"
	"fmt"
	"math"
	"math/rand/v2"
	"net"
	"runtime"
	"slices"
	"strings"
	"sync"
	"testing"
	"time"

	"github.com/breskos/gopher-deep/data"
	"github.com/breskos/gopher-deep/nn"
	"github.com/breskos/gopher-deep/tensor"
)

const secret = "a secret for the tests"

var _ nn.Team = (*Team)(nil)

// connect returns a team whose members all live in this program.
func connect(t *testing.T, cfgs ...Config) []*Team {
	t.Helper()
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	l, err := listen(ctx, "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := l.Addr().String()
	id, err := newIdentity(secret)
	if err != nil {
		t.Fatal(err)
	}
	teams, errs := make([]*Team, len(cfgs)), make([]error, len(cfgs))
	var wg sync.WaitGroup
	for i, cfg := range cfgs {
		cfg.Secret = secret
		wg.Add(1)
		go func() {
			defer wg.Done()
			if i == 0 {
				power, _ := cfg.power()
				teams[0], errs[0] = lead(ctx, l, len(cfgs), power, cfg.Compress, id)
				return
			}
			var team *Team
			if team, errs[i] = Join(ctx, address, cfg); errs[i] == nil {
				teams[team.Rank()] = team
			}
		}()
	}
	wg.Wait()
	if err := errors.Join(errs...); err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() {
		for _, team := range teams {
			_ = team.Close()
		}
	})
	return teams
}

// together calls f for every member at the same time and returns the errors.
func together(teams []*Team, f func(team *Team) error) []error {
	errs := make([]error, len(teams))
	var wg sync.WaitGroup
	for i, team := range teams {
		wg.Add(1)
		go func() { defer wg.Done(); errs[i] = f(team) }()
	}
	wg.Wait()
	return errs
}

func TestSum(t *testing.T) {
	for _, size := range []int{1, 2, 3, 5} {
		for _, compressed := range []bool{false, true} {
			for _, n := range []int{0, 1, 4, 100_003} {
				t.Run(fmt.Sprint(size, compressed, n), func(t *testing.T) {
					teams := connect(t, make([]Config, size)...)
					want := make([]float64, n)
					parts := make([][]float32, size)
					rng := rand.New(rand.NewPCG(1, 2))
					for r := range parts {
						parts[r] = make([]float32, n)
						for i := range parts[r] {
							parts[r][i] = float32(rng.NormFloat64())
							want[i] += float64(parts[r][i])
						}
					}
					exact := make([][]float64, size)
					for _, err := range together(teams, func(m *Team) error {
						m.compress = compressed
						exact[m.Rank()] = []float64{1, float64(m.Rank()), 0.1}
						return m.Sum(context.Background(), parts[m.Rank()], exact[m.Rank()])
					}) {
						if err != nil {
							t.Fatal(err)
						}
					}
					limit := 1e-5
					if compressed && size > 1 {
						limit = 0.12
					}
					for r := range parts {
						for i, v := range parts[r] {
							if math.Abs(float64(v)-want[i]) > limit || v != parts[0][i] {
								t.Fatalf("computer %d has %v at %d, the first %v, want %v", r, v, i, parts[0][i], want[i])
							}
						}
						if e := exact[r]; e[0] != float64(size) || e[1] != float64(size*(size-1)/2) || e[2] != exact[0][2] {
							t.Errorf("exact sums %v", e)
						}
					}
				})
			}
		}
	}
}

func TestShare(t *testing.T) {
	message := []byte(strings.Repeat("weights ", 50_000))
	for _, size := range []int{1, 2, 4} {
		teams := connect(t, make([]Config, size)...)
		for _, err := range together(teams, func(m *Team) error {
			for _, want := range [][]byte{message, nil} {
				var b []byte
				if m.Rank() == 0 {
					b = want
				}
				got, err := m.Share(context.Background(), b)
				if err == nil && string(got) != string(want) {
					err = fmt.Errorf("computer %d of %d got %d bytes", m.Rank(), m.Size(), len(got))
				}
				if err != nil {
					return err
				}
			}
			return nil
		}) {
			if err != nil {
				t.Error(err)
			}
		}
	}
}

func TestPart(t *testing.T) {
	teams := connect(t, Config{Power: 2}, Config{}, Config{Power: 0.5})
	for _, n := range []int{0, 1, 7, 32, 1_000_003} {
		next := 0
		for _, m := range teams {
			lo, hi := m.Part(n)
			if lo != next || hi < lo {
				t.Errorf("computer %d of %d samples: %d to %d, want from %d", m.Rank(), n, lo, hi, next)
			}
			next = hi
		}
		if next != n {
			t.Errorf("%d of %d samples", next, n)
		}
	}
	if lo, hi := teams[0].Part(35); hi-lo != 20 {
		t.Errorf("the leader has %d samples, want 20", hi-lo)
	}
}

// Whatever goes wrong on one computer, nobody waits forever.
func TestFailures(t *testing.T) {
	ctx := context.Background()
	x := func() []float32 { return make([]float32, 300_000) }
	for name, f := range map[string]func(m *Team) error{
		"one leaves": func(m *Team) error {
			if m.Rank() == 1 {
				return m.Close()
			}
			return m.Sum(ctx, x(), nil)
		},
		"one gives up": func(m *Team) error {
			if m.Rank() == 1 {
				short, cancel := context.WithTimeout(ctx, 20*time.Millisecond)
				defer cancel()
				<-short.Done()
				if err := m.Sum(short, x(), nil); !errors.Is(err, context.DeadlineExceeded) {
					return fmt.Errorf("after the time: %w", err)
				}
				return nil
			}
			return m.Sum(ctx, x(), nil)
		},
		"another length": func(m *Team) error {
			err := m.Sum(ctx, x()[:300_000-m.Rank()], nil)
			if m.Rank() == 1 && err != nil {
				return nil
			}
			return err
		},
		"something else": func(m *Team) error {
			if m.Rank() == 1 {
				if _, err := m.Share(ctx, nil); !errors.Is(err, ErrMismatch) {
					return fmt.Errorf("want ErrMismatch, got %w", err)
				}
				return nil
			}
			return m.Sum(ctx, x(), []float64{1})
		},
	} {
		for _, size := range []int{2, 3} {
			teams := connect(t, make([]Config, size)...)
			start := time.Now()
			for i, err := range together(teams, f) {
				if (err == nil) != (i == 1) {
					t.Errorf("%s, computer %d of %d: %v", name, i, size, err)
				}
			}
			if d := time.Since(start); d > 10*time.Second {
				t.Errorf("%s: took %v", name, d)
			}
			if err := teams[0].Sum(ctx, nil, nil); err == nil {
				t.Errorf("%s: the team goes on", name)
			}
		}
	}
	teams := connect(t, Config{}, Config{})
	waiting, cancel := context.WithCancel(ctx)
	time.AfterFunc(50*time.Millisecond, cancel)
	if err := teams[1].Sum(waiting, x(), nil); !errors.Is(err, context.Canceled) {
		t.Errorf("cancelled while waiting: %v", err)
	}
	if _, err := teams[1].Share(ctx, nil); !errors.Is(err, context.Canceled) {
		t.Errorf("after that: %v", err)
	}
	_ = teams[0].Close()
	if err := teams[0].Sum(ctx, nil, nil); !errors.Is(err, ErrClosed) {
		t.Errorf("after Close: %v", err)
	}
}

func TestJoinErrors(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	short, stop := context.WithTimeout(ctx, 400*time.Millisecond)
	defer stop()
	good := Config{Secret: secret}
	for name, f := range map[string]func() (*Team, error){
		"no secret":          func() (*Team, error) { return Lead(ctx, "127.0.0.1:0", 2, Config{}) },
		"no secret, joining": func() (*Team, error) { return Join(ctx, "127.0.0.1:1", Config{Secret: "short"}) },
		"size":               func() (*Team, error) { return Lead(ctx, "127.0.0.1:0", 0, good) },
		"power":              func() (*Team, error) { return Lead(ctx, "127.0.0.1:0", 2, Config{Secret: secret, Power: -1}) },
		"power, joining":     func() (*Team, error) { return Join(ctx, "127.0.0.1:1", Config{Secret: secret, Power: math.NaN()}) },
		"address":            func() (*Team, error) { return Lead(ctx, "no address", 2, good) },
		"address, joining":   func() (*Team, error) { return Join(ctx, "no port", good) },
		"nobody comes":       func() (*Team, error) { return Lead(short, "127.0.0.1:0", 2, good) },
		"nobody leads":       func() (*Team, error) { return Join(short, "127.0.0.1:1", good) },
	} {
		if team, err := f(); err == nil || team != nil {
			t.Errorf("%s: no error", name)
		}
	}
	if team, err := Lead(ctx, "127.0.0.1:0", 1, good); err != nil || team.Size() != 1 {
		t.Errorf("alone: %v", err)
	}
}

// A joining computer that cannot wait at its address gives up after it reached the leader.
func TestJoinListen(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	l, err := listen(ctx, "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	id, err := newIdentity(secret)
	if err != nil {
		t.Fatal(err)
	}
	led := make(chan struct{})
	go func() {
		defer close(led)
		_, _ = lead(ctx, l, 2, 1, false, id)
	}()
	if team, err := Join(ctx, l.Addr().String(), Config{Secret: secret, Listen: "no address"}); err == nil || team != nil {
		t.Error("no error")
	}
	cancel()
	<-led
}

// Strangers do not disturb a team that is about to form, and neither does someone who left.
func TestStrangers(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	l, err := listen(ctx, "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := l.Addr().String()
	id, _ := newIdentity(secret)
	done := make(chan error, 1)
	var leader *Team
	go func() {
		var err error
		leader, err = lead(ctx, l, 2, 1000, false, id)
		done <- err
	}()

	raw, err := net.Dial("tcp", address)
	if err != nil {
		t.Fatal(err)
	}
	_, _ = raw.Write([]byte("GET / HTTP/1.1\r\n\r\n"))
	defer func() { _ = raw.Close() }()
	if _, err := Join(ctx, address, Config{Secret: "another secret entirely"}); !errors.Is(err, ErrSecret) {
		t.Errorf("another secret: %v", err)
	}
	greet := func(message any) net.Conn {
		conn, err := dial(ctx, address, id)
		if err != nil {
			t.Fatal(err)
		}
		if err := send(conn, message); err != nil {
			t.Fatal(err)
		}
		return conn
	}
	var w welcome
	if err := receive(greet(hello{Version: 99, Power: 1000}), &w); err != nil || w.Error == "" {
		t.Errorf("another version: %v, %q", err, w.Error)
	}
	if err := receive(greet("no object"), &w); err == nil {
		t.Error("a strange greeting gets an answer")
	}
	left := greet(hello{Version: version, Power: 1000, Port: 1})
	_ = left.Close()
	time.Sleep(50 * time.Millisecond)

	team, err := Join(ctx, address, Config{Secret: secret})
	if err != nil {
		t.Fatal(err)
	}
	if err := <-done; err != nil {
		t.Fatal(err)
	}
	for _, err := range together([]*Team{leader, team}, func(m *Team) error { return m.Sum(ctx, []float32{1}, nil) }) {
		if err != nil {
			t.Error(err)
		}
	}
	_ = leader.Close()
	_ = team.Close()
}

// A leader that answers nonsense gives an error.
func TestWelcome(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	id, _ := newIdentity(secret)
	for name, answer := range map[string]any{
		"refused":  welcome{Error: "no"},
		"rank":     welcome{Rank: 3, Powers: []int64{1, 1}},
		"neighbor": welcome{Rank: 1, Powers: []int64{1, 1}, Next: "127.0.0.1:1"},
		"strange":  "text",
		"too long": strings.Repeat("x", maxMessage),
		"stranger": welcome{Rank: 1, Powers: []int64{1, 1, 1}, Next: "no port"},
		"nothing":  nil,
	} {
		l, err := listen(ctx, "127.0.0.1:0")
		if err != nil {
			t.Fatal(err)
		}
		accept(ctx, l, id, func(conn net.Conn) error {
			var h hello
			if err := receive(conn, &h); err != nil || answer == nil {
				return errors.Join(err, ErrClosed)
			}
			return send(conn, answer)
		})
		if _, err := Join(ctx, l.Addr().String(), Config{Secret: secret}); err == nil {
			t.Errorf("%s: no error", name)
		}
	}
	// The other neighbor never comes.
	short, stop := context.WithTimeout(ctx, 500*time.Millisecond)
	defer stop()
	l, _ := listen(ctx, "127.0.0.1:0")
	accept(ctx, l, id, func(conn net.Conn) error { return send(conn, welcome{Rank: 2, Powers: []int64{1, 1, 1}}) })
	if _, err := Join(short, l.Addr().String(), Config{Secret: secret}); !errors.Is(err, context.DeadlineExceeded) {
		t.Errorf("no neighbor: %v", err)
	}
}

// A program may join before the leader has started, and the leader may give up.
func TestWaiting(t *testing.T) {
	if runtime.GOOS == "js" {
		t.Skip("WebAssembly only simulates a network, and a program that dials too early does not try again there")
	}
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	free, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	address := free.Addr().String()
	_ = free.Close()
	joined := make(chan error, 1)
	go func() {
		team, err := Join(ctx, address, Config{Secret: secret})
		if err == nil {
			err = team.Close()
		}
		joined <- err
	}()
	time.Sleep(100 * time.Millisecond)
	// The window is long enough for the handshake under the race detector on a busy machine.
	short, stop := context.WithTimeout(ctx, 5*time.Second)
	defer stop()
	if _, err := Lead(short, address, 3, Config{Secret: secret}); err == nil || !strings.Contains(err.Error(), "2 of 3") {
		t.Errorf("one is missing: %v", err)
	}
	if err := <-joined; err == nil {
		t.Error("the leader has given up, and joining gives no error")
	}
}

// Three computers train a network together, over real connections.
func TestFit(t *testing.T) {
	const samples = 600
	rng := rand.New(rand.NewPCG(1, 2))
	x, classes := make([]float32, 0, 2*samples), make([]int, samples)
	for i := range classes {
		classes[i] = i % 3
		angle := float64(classes[i])*2 + rng.NormFloat64()/4
		x = append(x, float32(math.Cos(angle)), float32(math.Sin(angle)))
	}
	points, err := tensor.FromSlice(x, samples, 2)
	if err != nil {
		t.Fatal(err)
	}
	set, err := data.Classification(points, classes)
	if err != nil {
		t.Fatal(err)
	}
	for _, compressed := range []bool{false, true} {
		teams := connect(t, Config{Compress: compressed, Power: 2}, Config{}, Config{Power: 0.5})
		nets := make([]*nn.Network, len(teams))
		for _, err := range together(teams, func(m *Team) (err error) {
			nets[m.Rank()], err = nn.New(nn.Config{Input: []int{2}, Layers: []nn.Layer{nn.Dense(16), nn.BatchNorm(), nn.ReLU(), nn.Dense(3)}})
			if err != nil {
				return err
			}
			h, err := nn.Fit(context.Background(), nets[m.Rank()], set, set, nn.FitConfig{Epochs: 8, LearningRate: 0.01, Team: m})
			if err == nil && h.Epochs[h.BestEpoch].ValAccuracy < 0.97 {
				err = fmt.Errorf("computer %d: only %v right", m.Rank(), h.Epochs[h.BestEpoch].ValAccuracy)
			}
			return err
		}) {
			if err != nil {
				t.Error(err)
			}
		}
		for i, p := range nets[0].Params() {
			for _, n := range nets[1:] {
				if !slices.Equal(p.Value.Data(), n.Params()[i].Value.Data()) {
					t.Errorf("%s differs", p.Name)
				}
			}
		}
	}
}

// Only the neighbor of this team is let in, not one from an earlier attempt.
func TestNeighbor(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 20*time.Second)
	defer cancel()
	id, _ := newIdentity(secret)
	l, err := listen(ctx, "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	accept(ctx, l, id, func(conn net.Conn) error {
		var h hello
		if err := receive(conn, &h); err != nil {
			return err
		}
		if err := send(conn, welcome{Rank: 2, Powers: []int64{1, 1, 1}, Session: "today"}); err != nil {
			return err
		}
		for _, message := range []any{"no object", hello{Session: "yesterday"}, hello{Session: "today"}} {
			neighbor, err := dial(ctx, net.JoinHostPort("127.0.0.1", fmt.Sprint(h.Port)), id)
			if err != nil {
				return err
			}
			if err := send(neighbor, message); err != nil {
				return err
			}
			time.Sleep(20 * time.Millisecond)
		}
		return nil
	})
	team, err := Join(ctx, l.Addr().String(), Config{Secret: secret})
	if err != nil {
		t.Fatal(err)
	}
	if team.Rank() != 2 || team.left == team.right {
		t.Errorf("rank %d, or the wrong neighbor", team.Rank())
	}
	_ = team.Close()
}

// Share also ends when a computer is gone.
func TestShareFailures(t *testing.T) {
	ctx := context.Background()
	for gone := range 3 {
		teams := connect(t, Config{}, Config{}, Config{})
		_ = teams[gone].Close()
		for i, err := range together(teams, func(m *Team) error {
			for range 50 { // what is on its way does not fail at once
				if _, err := m.Share(ctx, make([]byte, 1<<20)); err != nil {
					return err
				}
			}
			return nil
		}) {
			if err == nil {
				t.Errorf("computer %d does not notice that %d is gone", i, gone)
			}
		}
	}
}

func TestCompress(t *testing.T) {
	for _, f := range []float32{0, 1, -1, 0.1, -3.7e-30, 1e30, float32(math.Inf(1)), float32(math.Inf(-1))} {
		got := expand(compress(f))
		if got != f && math.Abs(float64(got-f)) > math.Abs(float64(f))/256 {
			t.Errorf("%v becomes %v", f, got)
		}
	}
	if v := expand(compress(float32(math.NaN()))); v == v {
		t.Errorf("NaN becomes %v", v)
	}
	if v := expand(compress(math.Float32frombits(0xffffffff))); v == v {
		t.Errorf("NaN becomes %v", v)
	}
}

func BenchmarkSum(b *testing.B) {
	id, _ := newIdentity(secret)
	ctx := context.Background()
	l, err := listen(ctx, "127.0.0.1:0")
	if err != nil {
		b.Fatal(err)
	}
	joined := make(chan *Team)
	go func() {
		team, err := Join(ctx, l.Addr().String(), Config{Secret: secret})
		if err != nil {
			b.Error(err)
		}
		joined <- team
	}()
	leader, err := lead(ctx, l, 2, 1000, false, id)
	if err != nil {
		b.Fatal(err)
	}
	other := <-joined
	x, y := make([]float32, 1<<22), make([]float32, 1<<22)
	b.SetBytes(4 << 22)
	for b.Loop() {
		for _, err := range together([]*Team{leader, other}, func(m *Team) error {
			if m.Rank() == 0 {
				return m.Sum(ctx, x, nil)
			}
			return m.Sum(ctx, y, nil)
		}) {
			if err != nil {
				b.Fatal(err)
			}
		}
	}
}
