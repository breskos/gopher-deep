package cluster

import (
	"bytes"
	"context"
	"errors"
	"fmt"
	"io"
	"net"
	"sync"
	"sync/atomic"
	"testing"
	"time"
)

// odd is a listener whose connections have no port in their address, and may break.
type odd struct {
	net.Listener
	hiccup atomic.Bool // the next Accept fails once
	broken atomic.Bool // writes fail
}

func newOdd(t *testing.T) *odd {
	t.Helper()
	l, err := net.Listen("tcp", "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	return &odd{Listener: l}
}

// oddConn has no port and fails all writes once broken is set.
type oddConn struct {
	net.Conn
	broken *atomic.Bool
}

func (c oddConn) Write(p []byte) (int, error) {
	if c.broken.Load() {
		return 0, errors.New("cable cut")
	}
	return c.Conn.Write(p)
}

func (c oddConn) RemoteAddr() net.Addr { return pipeAddr{} }

type pipeAddr struct{}

func (pipeAddr) Network() string { return "pipe" }
func (pipeAddr) String() string  { return "pipe" }

func (o *odd) Accept() (net.Conn, error) {
	if o.hiccup.CompareAndSwap(true, false) {
		return nil, errors.New("too many open files")
	}
	c, err := o.Listener.Accept()
	if err != nil {
		return nil, err
	}
	return oddConn{c, &o.broken}, nil
}

// guest connects to the listener and says hello.
func (o *odd) guest(t *testing.T, ctx context.Context, id *identity) net.Conn {
	t.Helper()
	conn, err := o.try(t, ctx, id)
	if err != nil {
		t.Fatal(err)
	}
	return conn
}

// try joins like guest, but returns the error of a leader that sent the guest away.
func (o *odd) try(t *testing.T, ctx context.Context, id *identity) (net.Conn, error) {
	t.Helper()
	raw, err := net.Dial("tcp", o.Addr().String())
	if err != nil {
		t.Fatal(err)
	}
	t.Cleanup(func() { _ = raw.Close() })
	conn, err := id.client(ctx, raw)
	if err != nil {
		return nil, err
	}
	return conn, send(conn, hello{Version: version, Power: 1000, Port: 1})
}

func testIdentity(t *testing.T) *identity {
	t.Helper()
	id, err := newIdentity(secret)
	if err != nil {
		t.Fatal(err)
	}
	return id
}

// The leader cannot tell the address of a computer, or cannot write to it.
func TestLeadFailures(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	id := testIdentity(t)

	p := newOdd(t)
	p.hiccup.Store(true)
	done := make(chan error, 1)
	go func() { _, err := lead(ctx, p, 3, 1000, false, id); done <- err }()
	p.guest(t, ctx, id)
	p.guest(t, ctx, id)
	if err := <-done; err == nil {
		t.Error("an address without a port: no error")
	}

	p = newOdd(t)
	go func() { _, err := lead(ctx, p, 2, 1000, false, id); done <- err }()
	p.guest(t, ctx, id)
	p.broken.Store(true)
	if err := <-done; err == nil {
		t.Error("a welcome that cannot be sent: no error")
	}
}

// One more computer than needed waits in vain and is sent away.
func TestOneTooMany(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	id := testIdentity(t)
	p := newOdd(t)
	type result struct {
		team *Team
		err  error
	}
	done := make(chan result, 1)
	go func() { team, err := lead(ctx, p, 2, 1000, false, id); done <- result{team, err} }()
	first := p.guest(t, ctx, id)
	answers := make(chan error, 2)
	// On a slow machine the leader may have its team before the second one has said
	// hello; then the second is sent away while it speaks.
	if second, err := p.try(t, ctx, id); err != nil {
		answers <- err
		go func() { var w welcome; answers <- receive(first, &w) }()
	} else {
		time.Sleep(30 * time.Millisecond) // both wait for the leader
		for _, c := range []net.Conn{first, second} {
			go func() { var w welcome; answers <- receive(c, &w) }()
		}
	}
	r := <-done
	if r.err != nil {
		t.Fatal(r.err)
	}
	if a, b := <-answers, <-answers; (a == nil) == (b == nil) {
		t.Errorf("answers %v and %v", a, b)
	}
	_ = r.team.Close()
}

// Neighbors that are not needed wait in vain and are sent away.
func TestNeighborsTooMany(t *testing.T) {
	ctx, cancel := context.WithTimeout(context.Background(), 10*time.Second)
	defer cancel()
	id := testIdentity(t)
	l, err := listen(ctx, "127.0.0.1:0")
	if err != nil {
		t.Fatal(err)
	}
	var neighbors []net.Conn
	var mu sync.Mutex
	accept(ctx, l, id, func(conn net.Conn) error {
		var h hello
		if err := receive(conn, &h); err != nil {
			return err
		}
		for range 2 {
			n, err := dial(ctx, net.JoinHostPort("127.0.0.1", fmt.Sprint(h.Port)), id)
			if err != nil {
				return err
			}
			mu.Lock()
			neighbors = append(neighbors, n)
			mu.Unlock()
			if err := send(n, hello{Version: version, Session: "x"}); err != nil {
				return err
			}
		}
		time.Sleep(30 * time.Millisecond)
		return send(conn, welcome{Rank: 1, Powers: []int64{1, 1}})
	})
	team, err := Join(ctx, l.Addr().String(), Config{Secret: secret})
	if err != nil {
		t.Fatal(err)
	}
	_ = team.Close()
	time.Sleep(20 * time.Millisecond)
	mu.Lock()
	defer mu.Unlock()
	for _, n := range neighbors {
		_ = n.Close()
	}
}

func TestMessages(t *testing.T) {
	if err := send(io.Discard, make(chan int)); err == nil {
		t.Error("a message that is no JSON")
	}
	var w welcome
	if err := receive(bytes.NewReader([]byte{5, 0, 0, 0, '{'}), &w); err == nil {
		t.Error("a message that is cut off")
	}
}

// pair returns a team member whose neighbors are the far ends of pipes.
func pair(rank, size int) (t *Team, left, right net.Conn) {
	t = &Team{rank: rank, powers: make([]int64, size)}
	for i := range t.powers {
		t.powers[i] = 1
	}
	t.left, left = net.Pipe()
	t.right, right = net.Pipe()
	return t, left, right
}

func TestRingFailures(t *testing.T) {
	ctx := context.Background()
	// The neighbor leaves after the first round of a sum.
	m, left, right := pair(0, 2)
	go func(left, right net.Conn) {
		got := make([]byte, 8)
		_, _ = io.ReadFull(right, got)
		_, _ = left.Write(make([]byte, 8))
		_, _ = left.Close(), right.Close()
	}(left, right)
	if err := m.sum(make([]float32, 4)); err == nil {
		t.Error("sum: no error")
	}

	// Writing fails while reading works.
	m, left, right = pair(0, 2)
	if err := m.both(func() error { return io.ErrClosedPipe }, func() error { return nil }); err == nil {
		t.Error("both: no error")
	}
	_, _ = left.Close(), right.Close()

	// The leader cannot pass on what it shares.
	m, left, right = pair(0, 2)
	_ = right.Close()
	if _, err := m.Share(ctx, []byte("x")); err == nil {
		t.Error("share: no error")
	}
	_ = left.Close()

	header := func(size int) []byte {
		h := (&Team{}).header(opShare, 0, size)
		return h[:]
	}
	// The one in the middle cannot pass it on.
	m, left, right = pair(1, 3)
	_ = right.Close()
	go func(left net.Conn) { _, _ = left.Write(header(1)) }(left)
	if _, err := m.Share(ctx, nil); err == nil {
		t.Error("relay: no error")
	}
	_ = left.Close()

	// The message ends early.
	m, left, right = pair(2, 3)
	go func(left net.Conn) {
		_, _ = left.Write(append(header(10), 1, 2, 3))
		_ = left.Close()
	}(left)
	if _, err := m.Share(ctx, nil); err == nil {
		t.Error("short share: no error")
	}
	_ = right.Close()
}
