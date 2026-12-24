package cluster

import (
	"bytes"
	"context"
	"encoding/binary"
	"errors"
	"fmt"
	"io"
	"math"
)

const (
	opSum = 1 + iota
	opShare
)

const (
	headerSize = 4 * 8
	bufferSize = 1 << 16
)

// do runs an operation that ends when ctx does. Any error ends the team, because nobody
// knows then what the others have received.
func (t *Team) do(ctx context.Context, f func() error) error {
	if err := t.state(); err != nil {
		return err
	}
	if err := ctx.Err(); err != nil {
		return t.fail(err)
	}
	stop := context.AfterFunc(ctx, func() { _ = t.fail(ctx.Err()) })
	defer stop()
	if err := f(); err != nil {
		if !errors.Is(err, ErrMismatch) {
			err = fmt.Errorf("cluster: a connection to computer %d or %d ended, so one of the computers has stopped: %w",
				(t.rank+t.Size()-1)%t.Size(), (t.rank+1)%t.Size(), err)
		}
		return t.fail(err)
	}
	return nil
}

// Sum replaces values and exact by the sums over all computers. All get the same results, bit
// for bit. Only values are affected by Config.Compress. Every computer needs slices with the
// same lengths.
func (t *Team) Sum(ctx context.Context, values []float32, exact []float64) error {
	return t.do(ctx, func() error {
		if t.Size() == 1 {
			return nil
		}
		if err := t.sumExact(exact, len(values)); err != nil {
			return err
		}
		return t.sum(values)
	})
}

// sum passes the values around the ring in as many pieces as there are computers. After the
// first round, every computer has the sum of one piece, after the second all of them. So each
// one sends less than twice the values, no matter how many take part.
func (t *Team) sum(x []float32) error {
	n := t.Size()
	piece := func(i int) []float32 {
		i = (i%n + n) % n
		return x[len(x)*i/n : len(x)*(i+1)/n]
	}
	for s := range n - 1 {
		if err := t.exchange(piece(t.rank-s), piece(t.rank-s-1), true); err != nil {
			return err
		}
	}
	if t.compress { // the others will only see these
		for own, i := piece(t.rank+1), 0; i < len(own); i++ {
			own[i] = expand(compress(own[i]))
		}
	}
	for s := range n - 1 {
		if err := t.exchange(piece(t.rank+1-s), piece(t.rank-s), false); err != nil {
			return err
		}
	}
	return nil
}

// exchange sends values to the right while others arrive from the left.
func (t *Team) exchange(send, receive []float32, add bool) error {
	return t.both(func() error { return t.write(send) }, func() error { return t.read(receive, add) })
}

func (t *Team) both(write, read func() error) error {
	done := make(chan error, 1)
	go func() {
		err := write()
		if err != nil {
			_ = t.left.Close() // nobody will answer
		}
		done <- err
	}()
	err := read()
	if err != nil {
		_ = t.right.Close()
	}
	if other := <-done; other != nil && err == nil {
		err = other
	}
	return err
}

func (t *Team) width() int {
	if t.compress {
		return 2
	}
	return 4
}

func (t *Team) write(x []float32) error {
	t.out = buffer(t.out)
	width := t.width()
	for len(x) > 0 {
		n := min(len(x), bufferSize/width)
		b := t.out[:n*width]
		if t.compress {
			for i, v := range x[:n] {
				binary.LittleEndian.PutUint16(b[2*i:], compress(v))
			}
		} else {
			for i, v := range x[:n] {
				binary.LittleEndian.PutUint32(b[4*i:], math.Float32bits(v))
			}
		}
		if _, err := t.right.Write(b); err != nil {
			return err
		}
		x = x[n:]
	}
	return nil
}

func (t *Team) read(x []float32, add bool) error {
	t.in = buffer(t.in)
	width := t.width()
	for len(x) > 0 {
		n := min(len(x), bufferSize/width)
		b := t.in[:n*width]
		if _, err := io.ReadFull(t.left, b); err != nil {
			return err
		}
		for i := range x[:n] {
			var v float32
			if t.compress {
				v = expand(binary.LittleEndian.Uint16(b[2*i:]))
			} else {
				v = math.Float32frombits(binary.LittleEndian.Uint32(b[4*i:]))
			}
			if add {
				v += x[i]
			}
			x[i] = v
		}
		x = x[n:]
	}
	return nil
}

func buffer(b []byte) []byte {
	if b == nil {
		b = make([]byte, bufferSize)
	}
	return b
}

// compress rounds to 16 bits: the same range as float32 with fewer digits.
func compress(f float32) uint16 {
	b := math.Float32bits(f)
	if b&0x7fffffff > 0x7f800000 {
		return 0x7fc0 // not a number
	}
	return uint16((b + 0x7fff + b>>16&1) >> 16)
}

func expand(h uint16) float32 { return math.Float32frombits(uint32(h) << 16) }

// sumExact sends the values of every computer to all others and adds them up in the same
// order everywhere. The first message also tells what is being done.
func (t *Team) sumExact(x []float64, values int) error {
	n, size := t.Size(), len(x)*8
	all := make([]byte, headerSize+n*size)
	header := t.header(opSum, values, len(x))
	of := func(rank int) []byte {
		rank = (rank%n + n) % n
		return all[headerSize+rank*size:][:size]
	}
	for i, v := range x {
		binary.LittleEndian.PutUint64(of(t.rank)[8*i:], math.Float64bits(v))
	}
	for s := range n - 1 {
		err := t.both(func() error {
			b := of(t.rank - s)
			if s == 0 {
				b = append(header[:], b...)
			}
			_, err := t.right.Write(b)
			return err
		}, func() error {
			if s == 0 {
				var h [headerSize]byte
				if _, err := io.ReadFull(t.left, h[:]); err != nil {
					return err
				}
				if h != header {
					return ErrMismatch
				}
			}
			_, err := io.ReadFull(t.left, of(t.rank-s-1))
			return err
		})
		if err != nil {
			return err
		}
	}
	for i := range x {
		x[i] = 0
		for rank := range n {
			x[i] += math.Float64frombits(binary.LittleEndian.Uint64(of(rank)[8*i:]))
		}
	}
	return nil
}

func (t *Team) header(op, a, b int) (h [headerSize]byte) {
	for i, v := range []int{version, op, a, b} {
		binary.LittleEndian.PutUint64(h[8*i:], uint64(v))
	}
	return h
}

// Share returns on every computer what the one that leads has passed. The others can pass nil.
func (t *Team) Share(ctx context.Context, b []byte) ([]byte, error) {
	err := t.do(ctx, func() error {
		if t.Size() == 1 {
			return nil
		}
		if t.rank == 0 {
			header := t.header(opShare, 0, len(b))
			if _, err := t.right.Write(header[:]); err != nil {
				return err
			}
			_, err := t.right.Write(b)
			return err
		}
		var h [headerSize]byte
		if _, err := io.ReadFull(t.left, h[:]); err != nil {
			return err
		}
		size := binary.LittleEndian.Uint64(h[24:])
		if size > math.MaxInt64 || h != t.header(opShare, 0, int(size)) {
			return ErrMismatch
		}
		var from io.Reader = t.left
		if t.rank < t.Size()-1 {
			if _, err := t.right.Write(h[:]); err != nil {
				return err
			}
			from = io.TeeReader(from, t.right)
		}
		var got bytes.Buffer
		if _, err := io.CopyN(&got, from, int64(size)); err != nil {
			return err
		}
		b = got.Bytes()
		return nil
	})
	if err != nil {
		return nil, err
	}
	return b, nil
}
