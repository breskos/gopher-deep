package gpu

import (
	"fmt"
	"strings"
)

// Kernels for language models: products with packed weights of 4 or 8 bits, and attention
// over the keys and values that a cache keeps on the card.

// linearBlocks computes 16 outputs of one row in a workgroup. A block of weights holds 16
// scales and 16 smallest values as float16 (16 words), then one or two planes of 64 words:
// word 8q + o of a plane holds the numbers of the inputs 4q to 4q+3, one byte each, of output
// o in the lower half of every byte and of output o+8 in the upper one. So invocation l reads
// word l of every block, all of them together one piece of memory, and adds up the outputs
// l%8 and l%8+8 for four inputs; the 8 invocations of an output are added at the end.
var linearBlocks = program{"y:w x:r w:ru BIAS", "256", `
var<workgroup> part: array<f32, 512>;

fn nibbles(word: u32, shift: u32) -> vec4<f32> {
	return vec4<f32>(f32((word >> shift) & 15u), f32((word >> (shift + 8u)) & 15u),
		f32((word >> (shift + 16u)) & 15u), f32((word >> (shift + 24u)) & 15u));
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) all: u32) {
	let l = all % 64u;
	let group = i32(all / 64u);
	let panel = i32(g.x);
	let r = i32(g.y);
	let inputs = $1;
	let outputs = $2;
	let planes = $3 / 4;
	let blocks = (inputs + 31) / 32;
	let size = 16 + planes * 64;
	let q = i32(l) / 8;
	let o = i32(l) % 8;
	let half = u32(o % 2);
	var at = (panel * blocks + group) * size;
	let row = r * inputs;
	var low_sum = 0.0;
	var high_sum = 0.0;
	for (var b = group; b < blocks; b += 4) {
		let j = b * 32 + 4 * q;
		var xs: vec4<f32>;
		if (j + 3 < inputs) {
			xs = vec4<f32>(x[row + j], x[row + j + 1], x[row + j + 2], x[row + j + 3]);
		} else {
			for (var c = 0; c < 4; c++) {
				xs[c] = select(0.0, x[row + min(j + c, inputs - 1)], j + c < inputs);
			}
		}
		let word = w[at + 16 + i32(l)];
		var low = nibbles(word, 0u);
		var high = nibbles(word, 4u);
		if (planes == 2) {
			let second = w[at + 80 + i32(l)];
			low = low * 16.0 + nibbles(second, 0u);
			high = high * 16.0 + nibbles(second, 4u);
		}
		let sx = xs.x + xs.y + xs.z + xs.w;
		let h = o / 2;
		low_sum += unpack2x16float(w[at + h])[half] * dot(low, xs) + unpack2x16float(w[at + 8 + h])[half] * sx;
		high_sum += unpack2x16float(w[at + 4 + h])[half] * dot(high, xs) + unpack2x16float(w[at + 12 + h])[half] * sx;
		at += 4 * size;
	}
	part[2 * all] = low_sum;
	part[2 * all + 1] = high_sum;
	workgroupBarrier();
	if (all < 16u) {
		let first = 2 * (i32(all) % 8) + select(0, 1, all >= 8u);
		var sum = 0.0;
		for (var k = 0; k < 32; k++) { sum += part[first + 16 * k]; }
		let out = panel * 16 + i32(all);
		if (out < outputs) { y[r * outputs + out] = sum * #0 ADDBIAS; }
	}
}
`}

// linearRows is linearBlocks for four rows at once, which read the weights once for all.
var linearRows = program{"y:w x:r w:ru BIAS", "256", `
var<workgroup> part: array<f32, 512>;

fn nibbles(word: u32, shift: u32) -> vec4<f32> {
	return vec4<f32>(f32((word >> shift) & 15u), f32((word >> (shift + 8u)) & 15u),
		f32((word >> (shift + 16u)) & 15u), f32((word >> (shift + 24u)) & 15u));
}

fn input(row: i32, j: i32, inputs: i32) -> vec4<f32> {
	if (j + 3 < inputs) {
		return vec4<f32>(x[row + j], x[row + j + 1], x[row + j + 2], x[row + j + 3]);
	}
	var xs: vec4<f32>;
	for (var c = 0; c < 4; c++) {
		xs[c] = select(0.0, x[row + min(j + c, inputs - 1)], j + c < inputs);
	}
	return xs;
}

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) all: u32) {
	let l = all % 64u;
	let group = i32(all / 64u);
	let panel = i32(g.x);
	let first = i32(g.y) * 4;
	let rows = min($0 - first, 4);
	let inputs = $1;
	let outputs = $2;
	let planes = $3 / 4;
	let blocks = (inputs + 31) / 32;
	let size = 16 + planes * 64;
	let q = i32(l) / 8;
	let o = i32(l) % 8;
	let half = u32(o % 2);
	let h = o / 2;
	// The rows past the last one read the last one again and are not written.
	let r0 = first * inputs;
	let r1 = (first + min(1, rows - 1)) * inputs;
	let r2 = (first + min(2, rows - 1)) * inputs;
	let r3 = (first + min(3, rows - 1)) * inputs;
	var at = (panel * blocks + group) * size;
	var low = vec4<f32>(0.0);
	var high = vec4<f32>(0.0);
	for (var b = group; b < blocks; b += 4) {
		let word = w[at + 16 + i32(l)];
		var wl = nibbles(word, 0u);
		var wh = nibbles(word, 4u);
		if (planes == 2) {
			let second = w[at + 80 + i32(l)];
			wl = wl * 16.0 + nibbles(second, 0u);
			wh = wh * 16.0 + nibbles(second, 4u);
		}
		let sl = unpack2x16float(w[at + h])[half];
		let ll = unpack2x16float(w[at + 8 + h])[half];
		let sh = unpack2x16float(w[at + 4 + h])[half];
		let lh = unpack2x16float(w[at + 12 + h])[half];
		let j = b * 32 + 4 * q;
		let x0 = input(r0, j, inputs);
		let x1 = input(r1, j, inputs);
		let x2 = input(r2, j, inputs);
		let x3 = input(r3, j, inputs);
		let sums = vec4<f32>(dot(x0, vec4<f32>(1.0)), dot(x1, vec4<f32>(1.0)), dot(x2, vec4<f32>(1.0)), dot(x3, vec4<f32>(1.0)));
		low += sl * vec4<f32>(dot(wl, x0), dot(wl, x1), dot(wl, x2), dot(wl, x3)) + ll * sums;
		high += sh * vec4<f32>(dot(wh, x0), dot(wh, x1), dot(wh, x2), dot(wh, x3)) + lh * sums;
		at += 4 * size;
	}
	for (var r = 0; r < 4; r++) {
		if (r < rows) {
			part[2u * all] = low[r];
			part[2u * all + 1u] = high[r];
		}
		workgroupBarrier();
		if (r < rows && all < 16u) {
			let at_part = 2 * (i32(all) % 8) + select(0, 1, all >= 8u);
			var sum = 0.0;
			for (var k = 0; k < 32; k++) { sum += part[at_part + 16 * k]; }
			let out = panel * 16 + i32(all);
			if (out < outputs) { y[(first + r) * outputs + out] = sum * #0 ADDBIAS; }
		}
		workgroupBarrier();
	}
}
`}

// attend computes one head of one query in a workgroup: the scores of all keys it sees, their
// softmax, and the sum of the values with them.
var attend = program{"y:w q:r k:r v:r s:w", "64", `
var<workgroup> red: array<f32, 64>;

@compute @workgroup_size(64)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
	let h = i32(g.x);
	let step = i32(g.y);
	let steps = $0;
	let heads = $1;
	let keyHeads = $2;
	let d = $3;
	let past = $4;
	let total = past + steps;
	let kh = h / (heads / keyHeads);
	var first = 0;
	var seen = total;
	if ($5 == 1) {
		seen = past + step + 1;
		if ($6 > 0) { first = max(seen - $6, 0); }
	}
	let qo = (step * heads + h) * d;
	let stride = keyHeads * d;
	let row = (h * steps + step) * total;
	var top = -3.4e38;
	for (var j = first + i32(l); j < seen; j += 64) {
		var sum = 0.0;
		let ko = j * stride + kh * d;
		for (var i = 0; i < d; i++) { sum += q[qo + i] * k[ko + i]; }
		sum *= #0;
		s[row + j] = sum;
		top = max(top, sum);
	}
	red[l] = top;
	workgroupBarrier();
	for (var half = 32u; half > 0u; half >>= 1u) {
		if (l < half) { red[l] = max(red[l], red[l + half]); }
		workgroupBarrier();
	}
	let most = red[0];
	workgroupBarrier();
	var total_ = 0.0;
	for (var j = first + i32(l); j < seen; j += 64) {
		let e = exp(s[row + j] - most);
		s[row + j] = e;
		total_ += e;
	}
	red[l] = total_;
	workgroupBarrier();
	for (var half = 32u; half > 0u; half >>= 1u) {
		if (l < half) { red[l] += red[l + half]; }
		workgroupBarrier();
	}
	let all = red[0];
	storageBarrier();
	workgroupBarrier();
	for (var i = i32(l); i < d; i += 64) {
		var acc = 0.0;
		for (var j = first; j < seen; j++) { acc += s[row + j] * v[j * stride + kh * d + i]; }
		y[qo + i] = acc / all;
	}
}
`}

// rmsNorm normalizes one row in a workgroup.
var rmsNorm = program{"y:w x:r gain:r", "256", `
var<workgroup> red: array<f32, 256>;

@compute @workgroup_size(256)
fn main(@builtin(workgroup_id) g: vec3<u32>, @builtin(local_invocation_index) l: u32) {
	let n = $1;
	let row = i32(g.x) * n;
	var s = 0.0;
	for (var i = i32(l); i < n; i += 256) {
		let v = x[row + i];
		s += v * v;
	}
	red[l] = s;
	workgroupBarrier();
	for (var half = 128u; half > 0u; half >>= 1u) {
		if (l < half) { red[l] += red[l + half]; }
		workgroupBarrier();
	}
	let scale = inverseSqrt(red[0] / f32(n) + #0);
	for (var i = i32(l); i < n; i += 256) {
		y[row + i] = x[row + i] * scale * gain[i];
	}
}
`}

// norm runs RMSNorm: memories y, x, gain; ints rows, n.
func (c *Card) norm(m []*memory, n []int, f []float32) error {
	if n[0] > maxGroups {
		return fmt.Errorf("gpu: RMSNorm with %d rows, more than %d", n[0], maxGroups)
	}
	return run{c: c, name: "rmsNorm", p: rmsNorm, m: m[:3], ints: n[:2], floats: f}.dispatch(n[0], 1, 1)
}

// packed runs LinearBlocks: memories y, x, w and maybe b; ints m, in, out, bits.
func (c *Card) packed(m []*memory, n []int, f []float32) error {
	p, name, mem, rows := linearBlocks, "linearBlocks", m[:3], 1
	if n[0] > 1 {
		p, name, rows = linearRows, "linearRows", 4
	}
	if m[3] != nil {
		p.memories = strings.Replace(p.memories, "BIAS", "b:r", 1)
		p.code = strings.Replace(p.code, "ADDBIAS", "+ b[out]", 1)
		name, mem = name+"+bias", m[:4]
	} else {
		p.memories = strings.Replace(p.memories, " BIAS", "", 1)
		p.code = strings.Replace(p.code, "ADDBIAS", "", 1)
	}
	if up(n[0], rows) > maxGroups {
		return fmt.Errorf("gpu: LinearBlocks with %d rows, more than %d", n[0], 4*maxGroups)
	}
	return run{c: c, name: name, p: p, m: mem, ints: n[:4], floats: f}.dispatch(up(n[2], 16), up(n[0], rows), 1)
}

// attention runs Attend: memories y, q, k, v, s; ints steps, heads, keyHeads, d, past,
// causal, window.
func (c *Card) attention(m []*memory, n []int, f []float32) error {
	if n[0] > maxGroups || n[1] > maxGroups {
		return fmt.Errorf("gpu: Attend with %d steps and %d heads", n[0], n[1])
	}
	return run{c: c, name: "attend", p: attend, m: m[:5], ints: n, floats: f}.dispatch(n[1], n[0], 1)
}
