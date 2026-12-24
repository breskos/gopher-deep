package kernels

import "math"

// tile is the number of queries and of keys in one tile of TiledForward and TiledBackward.
const tile = 256

// TiledScratch returns the size of the memory that TiledForward and TiledBackward need, and
// the number of values they keep per sample instead of the weights: one per head and query.
func (a Attention) TiledScratch() (forward, grad, kept int) {
	d := a.Size / a.Heads
	forward = (a.Steps+2*a.Keys)*d + tile*tile + 2*tile + tile*d
	grad = 3*a.Steps*d + 4*a.Keys*d + 3*tile*tile + a.Steps
	return forward, grad, a.Heads * a.Steps
}

// expRow computes y = exp(x - top) for every value.
func expRow[T Float](y, x []T, top T) {
	for i, v := range x {
		y[i] = v - top
	}
	if y32, ok := any(y).([]float32); ok {
		exps(y32, y32)
		return
	}
	for i, v := range y {
		y[i] = T(math.Exp(float64(v)))
	}
}

// keyTiles returns the first and the end of the keys that the queries from to to may look at.
func (a Attention) keyTiles(from, to int) (first, seen int) {
	first, _ = a.span(from)
	_, seen = a.span(to - 1)
	return first, seen
}

// scores computes s = qh·khᵀ for a tile of queries and keys, with minus infinity where a query
// may not look. qh is scaled already.
func (a Attention) scores(s []float32, qh, kh []float32, from, to, kf, kt, d int) {
	rows, cols := to-from, kt-kf
	s = s[:rows*cols]
	clear(s)
	shapedMatMulT(s, qh[from*d:to*d], kh[kf*d:kt*d], rows, cols, d)
	inf := float32(math.Inf(-1))
	for i := range rows {
		row := s[i*cols : (i+1)*cols]
		first, seen := a.span(from + i)
		for j := range cols {
			if key := kf + j; key < first || key >= seen || a.Ignore != nil && a.Ignore[key] {
				row[j] = inf
			}
		}
	}
}

// TiledForward computes the same y as AttentionForward, but a tile of queries and keys at a
// time with a running softmax, so the weights are never kept. kept receives one value for
// every head and query that TiledBackward needs. It is float32 only.
func TiledForward(a Attention, y, q, k, v, kept, scratch []float32) {
	clear(y)
	for h := range a.Heads {
		tiledHead(a, h, y, q, k, v, kept, scratch)
	}
}

// TiledHeads is TiledForward with the heads divided among workers. scratch holds Heads times
// the forward scratch of TiledScratch. The result is the same, bit for bit.
func TiledHeads(run Workers, a Attention, y, q, k, v, kept, scratch []float32) {
	forward, _, _ := a.TiledScratch()
	clear(y)
	run.Do(a.Heads, a.Work()/a.Heads, func(lo, hi int) {
		for h := lo; h < hi; h++ {
			tiledHead(a, h, y, q, k, v, kept, scratch[h*forward:(h+1)*forward])
		}
	})
}

// tiledHead adds the result of head h to y. Heads write to different columns of y.
func tiledHead(a Attention, h int, y, q, k, v, kept, scratch []float32) {
	d := a.Size / a.Heads
	qh, kh, vh := cut(&scratch, a.Steps*d), cut(&scratch, a.Keys*d), cut(&scratch, a.Keys*d)
	s, tops, sums, acc := cut(&scratch, tile*tile), cut(&scratch, tile), cut(&scratch, tile), cut(&scratch, tile*d)
	scale := float32(a.scale(d))
	inf := float32(math.Inf(-1))
	{
		head(qh, q, h, d, a.Size)
		for i := range qh {
			qh[i] *= scale
		}
		keyHead, keySize := a.share(h)
		head(kh, k, keyHead, d, keySize)
		head(vh, v, keyHead, d, keySize)
		for from := 0; from < a.Steps; from += tile {
			to := min(from+tile, a.Steps)
			rows := to - from
			for i := range rows {
				tops[i], sums[i] = inf, 0
			}
			clear(acc[:rows*d])
			first, seen := a.keyTiles(from, to)
			for kf := first; kf < seen; kf += tile {
				kt := min(kf+tile, seen)
				cols := kt - kf
				a.scores(s, qh, kh, from, to, kf, kt, d)
				for i := range rows {
					row := s[i*cols : (i+1)*cols]
					top := tops[i]
					for _, x := range row {
						top = max(top, x)
					}
					if top == inf { // nothing seen yet
						clear(row)
						continue
					}
					if top > tops[i] {
						if tops[i] != inf {
							f := float32(math.Exp(float64(tops[i] - top)))
							sums[i] *= f
							for x := range acc[i*d : (i+1)*d] {
								acc[i*d+x] *= f
							}
						}
						tops[i] = top
					}
					expRow(row, row, top)
					sums[i] += float32(Sum(row))
				}
				shapedMatMul(acc[:rows*d], s[:rows*cols], vh[kf*d:kt*d], rows, cols, d)
			}
			for i := range rows {
				out := kept[h*a.Steps+from+i:]
				if sums[i] == 0 { // no key to look at
					out[0] = float32(math.Inf(1))
					continue
				}
				out[0] = tops[i] + float32(math.Log(float64(sums[i])))
				inv := 1 / sums[i]
				dst := y[(from+i)*a.Size+h*d:][:d]
				for x, v := range acc[i*d : (i+1)*d] {
					dst[x] += v * inv
				}
			}
		}
	}
}

// TiledBackward adds the gradients of TiledForward, whose result was y. gq, gk and gv may be
// nil.
func TiledBackward(a Attention, gq, gk, gv, gy, q, k, v, y, kept, scratch []float32) {
	d := a.Size / a.Heads
	qh, gyh, gqh := cut(&scratch, a.Steps*d), cut(&scratch, a.Steps*d), cut(&scratch, a.Steps*d)
	kh, vh := cut(&scratch, a.Keys*d), cut(&scratch, a.Keys*d)
	gkh, gvh := cut(&scratch, a.Keys*d), cut(&scratch, a.Keys*d)
	p, dp, pT := cut(&scratch, tile*tile), cut(&scratch, tile*tile), cut(&scratch, tile*tile)
	dots := cut(&scratch, a.Steps)
	scale := float32(a.scale(d))
	for h := range a.Heads {
		head(qh, q, h, d, a.Size)
		for i := range qh {
			qh[i] *= scale
		}
		head(gyh, gy, h, d, a.Size)
		keyHead, keySize := a.share(h)
		head(kh, k, keyHead, d, keySize)
		head(vh, v, keyHead, d, keySize)
		clear(gqh)
		clear(gkh)
		clear(gvh)
		// The gradient of the softmax needs the sum of gy·y of every query.
		for i := range a.Steps {
			dots[i] = dot(gyh[i*d:(i+1)*d], y[i*a.Size+h*d:][:d])
		}
		lse := kept[h*a.Steps : (h+1)*a.Steps]
		for from := 0; from < a.Steps; from += tile {
			to := min(from+tile, a.Steps)
			rows := to - from
			first, seen := a.keyTiles(from, to)
			for kf := first; kf < seen; kf += tile {
				kt := min(kf+tile, seen)
				cols := kt - kf
				a.scores(p, qh, kh, from, to, kf, kt, d)
				// The weights again, from the scores and the kept sums.
				for i := range rows {
					expRow(p[i*cols:(i+1)*cols], p[i*cols:(i+1)*cols], lse[from+i])
				}
				if gv != nil { // gv += pᵀ·gy
					MatMulTA(gvh[kf*d:kt*d], p[:rows*cols], gyh[from*d:to*d], pT, cols, rows, d)
				}
				if gq == nil && gk == nil {
					continue
				}
				// The gradient of the scores: p·(gy·vᵀ - dots), times the scale.
				clear(dp[:rows*cols])
				MatMulT(dp[:rows*cols], gyh[from*d:to*d], vh[kf*d:kt*d], rows, cols, d)
				for i := range rows {
					row, w := dp[i*cols:(i+1)*cols], p[i*cols:(i+1)*cols]
					for j := range row {
						row[j] = w[j] * (row[j] - dots[from+i]) * scale
					}
				}
				if gq != nil { // gq += ds·k
					MatMul(gqh[from*d:to*d], dp[:rows*cols], kh[kf*d:kt*d], rows, cols, d)
				}
				if gk != nil { // gk += dsᵀ·q, with q unscaled
					MatMulTA(gkh[kf*d:kt*d], dp[:rows*cols], qh[from*d:to*d], pT, cols, rows, d)
				}
			}
		}
		if gv != nil {
			addHead(gv, gvh, keyHead, d, keySize)
		}
		if gq != nil {
			addHead(gq, gqh, h, d, a.Size)
		}
		if gk != nil {
			for i := range gkh {
				gkh[i] /= scale
			}
			addHead(gk, gkh, keyHead, d, keySize)
		}
	}
}
