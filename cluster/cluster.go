// Package cluster connects several computers, so that they train a network together. Every
// one computes the gradients for its part of each batch, and all of them add up the results.
//
// One computer leads, and the others join it. After that, all call nn.Fit with the same
// network, data and configuration:
//
//	team, err := cluster.Lead(ctx, ":7070", 3, cluster.Config{Secret: secret})     // the first
//	team, err := cluster.Join(ctx, "192.168.1.10:7070", cluster.Config{Secret: secret}) // the others
//	defer team.Close()
//	history, err := nn.Fit(ctx, net, train, val, nn.FitConfig{Team: team})
//
// The connections are encrypted, and only programs that know the secret can take part.
package cluster

import (
	"context"
	"crypto/rand"
	"encoding/binary"
	"encoding/json"
	"errors"
	"fmt"
	"io"
	"math"
	"net"
	"slices"
	"sync"
	"time"
)

var (
	// ErrSecret is returned if the other computer uses another secret.
	ErrSecret = errors.New("cluster: the other computer does not know the secret")
	// ErrClosed is returned after Team.Close.
	ErrClosed = errors.New("cluster: the team is closed")
	// ErrMismatch is returned if the computers do not do the same thing at the same time.
	ErrMismatch = errors.New("cluster: the computers do different things; all must run the same program with the same settings")
)

// Config holds the settings of one computer.
type Config struct {
	// Secret keeps others out. All computers need the same, with at least 16 characters that
	// nobody can guess, for example from "openssl rand -hex 16".
	Secret string
	// Power is the share of the work compared with the other computers: one with 2 computes
	// twice as many samples as one with 1. Default 1. The result depends a little on it.
	Power float64
	// Compress sends gradients with 16 instead of 32 bits, which halves the traffic in slow
	// networks and makes them a little less precise. The setting of the leader counts.
	Compress bool
	// Listen is the address where a joining computer waits for one of the others, if there are
	// more than two. The default is a free port on the address with which it reaches the leader.
	// Set it if a firewall allows only certain ports.
	Listen string
}

const (
	version   = 1
	maxSize   = 1 << 10
	greetTime = 10 * time.Second // for the greeting of a connected computer
)

// hello is what a computer says when it joins or when it connects to its neighbor.
type hello struct {
	Version int    `json:"version"`
	Power   int64  `json:"power,omitempty"` // in thousandths
	Port    int    `json:"port,omitempty"`
	Session string `json:"session,omitempty"` // for a neighbor
}

// welcome is the answer of the leader.
type welcome struct {
	Error    string  `json:"error,omitempty"`
	Rank     int     `json:"rank"`
	Powers   []int64 `json:"powers"`
	Compress bool    `json:"compress"`
	Session  string  `json:"session"`
	Next     string  `json:"next,omitempty"` // the address of the neighbor
}

func (c Config) power() (int64, error) {
	if c.Power == 0 {
		return 1000, nil
	}
	if !(c.Power >= 0.001 && c.Power <= 1e6) {
		return 0, fmt.Errorf("cluster: Power must be between 0.001 and 1,000,000, got %v", c.Power)
	}
	return int64(math.Round(c.Power * 1000)), nil
}

// Lead waits at an address such as ":7070" until the others have joined. size is the number
// of all computers, including this one. Cancel ctx to stop waiting.
func Lead(ctx context.Context, address string, size int, cfg Config) (*Team, error) {
	if size < 1 || size > maxSize {
		return nil, fmt.Errorf("cluster: a team has 1 to %d computers, got %d", maxSize, size)
	}
	power, err := cfg.power()
	if err != nil {
		return nil, err
	}
	id, err := newIdentity(cfg.Secret)
	if err != nil {
		return nil, err
	}
	l, err := listen(ctx, address)
	if err != nil {
		return nil, err
	}
	return lead(ctx, l, size, power, cfg.Compress, id)
}

type guest struct {
	conn net.Conn
	hello
}

func lead(ctx context.Context, l net.Listener, size int, power int64, compress bool, id *identity) (_ *Team, err error) {
	guests := make(chan guest)
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	accept(ctx, l, id, func(conn net.Conn) error {
		var h hello
		if err := receive(conn, &h); err != nil {
			return err
		}
		if h.Version != version || h.Power < 1 {
			_ = send(conn, welcome{Error: "the computers use different versions of gopher-deep"})
			return ErrMismatch
		}
		select {
		case guests <- guest{conn, h}:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	})
	w := welcome{Powers: []int64{power}, Compress: compress, Session: rand.Text()}
	var team []guest
	defer func() {
		if err != nil {
			for _, g := range team {
				_ = g.conn.Close()
			}
		}
	}()
	for len(team) < size-1 {
		select {
		case g := <-guests:
			team = append(team, g)
			if len(team) == size-1 { // some may have given up in the meantime
				team = slices.DeleteFunc(team, func(g guest) bool { return gone(g.conn) })
			}
		case <-ctx.Done():
			return nil, fmt.Errorf("cluster: %d of %d computers were there: %w", len(team)+1, size, ctx.Err())
		}
	}
	for _, g := range team {
		w.Powers = append(w.Powers, g.Power)
	}
	// Everyone connects to the next one. The first and the last already know the leader.
	for i, g := range team {
		w.Rank, w.Next = i+1, ""
		if i+1 < len(team) {
			host, _, err := net.SplitHostPort(team[i+1].conn.RemoteAddr().String())
			if err != nil {
				return nil, fmt.Errorf("cluster: %w", err)
			}
			w.Next = net.JoinHostPort(host, fmt.Sprint(team[i+1].Port))
		}
		if err := send(g.conn, w); err != nil {
			return nil, fmt.Errorf("cluster: computer %d left: %w", i+1, err)
		}
	}
	t := newTeam(w, 0)
	if len(team) > 0 {
		t.right, t.left = team[0].conn, team[len(team)-1].conn
		for _, g := range team[1:max(len(team)-1, 1)] {
			t.others = append(t.others, g.conn)
		}
	}
	return t, nil
}

// gone tells whether a computer that waits for its welcome has closed the connection.
func gone(conn net.Conn) bool {
	_ = conn.SetReadDeadline(time.Now().Add(20 * time.Millisecond))
	_, err := conn.Read(make([]byte, 1))
	_ = conn.SetReadDeadline(time.Time{})
	var timeout net.Error
	if errors.As(err, &timeout) && timeout.Timeout() {
		return false
	}
	_ = conn.Close()
	return true
}

// Join connects to the computer that leads, which may start later: Join tries again until ctx
// ends. It returns when all computers are there.
func Join(ctx context.Context, address string, cfg Config) (*Team, error) {
	power, err := cfg.power()
	if err != nil {
		return nil, err
	}
	id, err := newIdentity(cfg.Secret)
	if err != nil {
		return nil, err
	}
	ctx, cancel := context.WithCancel(ctx)
	defer cancel()
	leader, err := dial(ctx, address, id)
	if err != nil {
		return nil, err
	}
	// By default it waits on the address with which it reached the leader, which the leader
	// gives to the others. On all addresses, another program could take the same port on one
	// of them, and the others would reach that program instead.
	at := cfg.Listen
	if at == "" {
		at = net.JoinHostPort(leader.LocalAddr().(*net.TCPAddr).IP.String(), "0")
	}
	l, err := listen(ctx, at)
	if err != nil {
		_ = leader.Close()
		return nil, err
	}
	neighbors := make(chan guest, 1)
	accept(ctx, l, id, func(conn net.Conn) error {
		var h hello
		if err := receive(conn, &h); err != nil {
			return err
		}
		select {
		case neighbors <- guest{conn, h}:
			return nil
		case <-ctx.Done():
			return ctx.Err()
		}
	})
	conns := []net.Conn{leader}
	give := func(err error) (*Team, error) {
		for _, c := range conns {
			_ = c.Close()
		}
		if ctx.Err() != nil {
			err = ctx.Err()
		}
		return nil, fmt.Errorf("cluster: joining: %w", err)
	}
	stop := context.AfterFunc(ctx, func() { _ = leader.Close() })
	defer stop()
	var w welcome
	err = send(leader, hello{Version: version, Power: power, Port: l.Addr().(*net.TCPAddr).Port})
	if err == nil {
		err = receive(leader, &w)
	}
	if err != nil {
		return give(err)
	}
	if w.Error != "" {
		return give(errors.New(w.Error))
	}
	if w.Rank < 1 || w.Rank >= len(w.Powers) || (w.Next == "") != (w.Rank == len(w.Powers)-1) {
		return give(ErrMismatch)
	}
	t := newTeam(w, w.Rank)
	t.left, t.right = leader, leader
	if w.Next != "" {
		if t.right, err = dial(ctx, w.Next, id); err == nil {
			conns = append(conns, t.right)
			err = send(t.right, hello{Version: version, Session: w.Session})
		}
		if err != nil {
			return give(err)
		}
	}
	for w.Rank > 1 {
		select {
		case g := <-neighbors:
			if g.Session != w.Session {
				_ = g.conn.Close() // from an earlier attempt
				continue
			}
			t.left = g.conn
			conns = append(conns, t.left)
		case <-ctx.Done():
			return give(ctx.Err())
		}
		break
	}
	if t.left != leader && t.right != leader {
		t.others = append(t.others, leader)
	}
	if !stop() { // ctx has ended in the meantime and closes the connection to the leader
		return give(context.Cause(ctx))
	}
	return t, nil
}

func listen(ctx context.Context, address string) (net.Listener, error) {
	l, err := (&net.ListenConfig{KeepAliveConfig: alive}).Listen(ctx, "tcp", address)
	if err != nil {
		return nil, fmt.Errorf("cluster: %w", err)
	}
	return l, nil
}

// alive notices within about a minute that a computer has gone without a word.
var alive = net.KeepAliveConfig{Enable: true, Idle: 15 * time.Second, Interval: 10 * time.Second, Count: 4}

// accept greets everyone who connects until ctx ends. Whoever does not know the secret or
// says nothing is sent away without disturbing the others.
func accept(ctx context.Context, l net.Listener, id *identity, greet func(net.Conn) error) {
	context.AfterFunc(ctx, func() { _ = l.Close() })
	go func() {
		for {
			raw, err := l.Accept()
			if errors.Is(err, net.ErrClosed) {
				return
			}
			if err != nil {
				time.Sleep(50 * time.Millisecond) // such as too many open files
				continue
			}
			go func() {
				conn, err := id.server(ctx, raw)
				if err == nil {
					err = greet(conn)
				}
				if err != nil {
					_ = raw.Close()
				}
			}()
		}
	}()
}

// dial connects, and tries again as long as nobody answers.
func dial(ctx context.Context, address string, id *identity) (net.Conn, error) {
	d := net.Dialer{Timeout: greetTime, KeepAliveConfig: alive}
	for {
		raw, err := d.DialContext(ctx, "tcp", address)
		if err == nil {
			conn, err := id.client(ctx, raw)
			if err != nil {
				_ = raw.Close()
				return nil, fmt.Errorf("cluster: %s: %w", address, err)
			}
			return conn, nil
		}
		var wrong *net.AddrError
		if errors.As(err, &wrong) {
			return nil, fmt.Errorf("cluster: %w", err)
		}
		select {
		case <-ctx.Done():
			return nil, fmt.Errorf("cluster: %w (%w)", err, ctx.Err())
		case <-time.After(300 * time.Millisecond):
		}
	}
}

const maxMessage = 1 << 16

// send writes a short message with its length.
func send(w io.Writer, message any) error {
	b, err := json.Marshal(message)
	if err != nil {
		return err
	}
	_, err = w.Write(append(binary.LittleEndian.AppendUint32(nil, uint32(len(b))), b...))
	return err
}

func receive(r io.Reader, message any) error {
	var size [4]byte
	if _, err := io.ReadFull(r, size[:]); err != nil {
		return err
	}
	n := binary.LittleEndian.Uint32(size[:])
	if n > maxMessage {
		return ErrMismatch
	}
	b := make([]byte, n)
	if _, err := io.ReadFull(r, b); err != nil {
		return err
	}
	return json.Unmarshal(b, message)
}

// Team is a group of computers that train together. Give it to nn.FitConfig. Its methods are
// for training loops of your own; every computer must call the same ones in the same order.
// A Team must not be used by several goroutines at the same time, except for Close.
//
// After an error, for example because one computer was switched off, the team has ended.
// Connect again and continue from a checkpoint.
type Team struct {
	rank        int
	powers      []int64
	compress    bool
	left, right net.Conn // the same one if there are two computers
	others      []net.Conn

	out, in []byte

	mu  sync.Mutex
	err error
}

func newTeam(w welcome, rank int) *Team {
	return &Team{rank: rank, powers: w.Powers, compress: w.Compress}
}

// Rank is the number of this computer, from 0 to Size()-1. The one that leads has 0.
func (t *Team) Rank() int { return t.rank }

// Size is the number of computers.
func (t *Team) Size() int { return len(t.powers) }

// Part tells which of n samples this computer computes: those from lo to hi-1.
func (t *Team) Part(n int) (lo, hi int) {
	var before, all int64
	for i, p := range t.powers {
		if i < t.rank {
			before += p
		}
		all += p
	}
	return int(int64(n) * before / all), int(int64(n) * (before + t.powers[t.rank]) / all)
}

// Close ends the connections. The other computers notice it.
func (t *Team) Close() error {
	_ = t.fail(ErrClosed)
	return nil
}

// fail ends the team and returns the first error.
func (t *Team) fail(err error) error {
	t.mu.Lock()
	defer t.mu.Unlock()
	if t.err == nil {
		t.err = err
		for _, c := range append(t.others, t.left, t.right) {
			if c != nil {
				_ = c.Close()
			}
		}
	}
	return t.err
}

func (t *Team) state() error {
	t.mu.Lock()
	defer t.mu.Unlock()
	return t.err
}
