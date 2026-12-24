package gpu

import (
	"fmt"
	"regexp"
	"strconv"
	"strings"
)

// The kernels are written in WGSL with a few shortcuts: $3 is the whole number 3
// of the settings, #1 the other number 1, and PUT(a, b) stores b in a or adds it.
// Every shader starts with a list of its memories, which are readable (r) or
// writable (w) and hold f32, vec4<f32> (4) or i32 (i).

// maxInts is the number of whole numbers in the settings.
const maxInts = 28

// wide is the setting that holds the number of invocations per row, if there are
// too many for one dimension.
const wide = maxInts - 1

type program struct {
	memories string // for example "y:w a:r4 b:r4"
	size     string // of a workgroup
	code     string
}

var (
	ints   = regexp.MustCompile(`\$(\d+)`)
	floats = regexp.MustCompile(`#(\d)`)
	puts   = regexp.MustCompile(`PUT\((.+?), (.+)\);`)
)

// access returns the kinds of memory for Card.layout.
func (p program) access() string {
	var s strings.Builder
	for _, m := range strings.Fields(p.memories) {
		_, kind, _ := strings.Cut(m, ":")
		s.WriteByte(kind[0])
	}
	return s.String()
}

// source returns the WGSL code.
func (p program) source(add bool, replace ...string) string {
	var s strings.Builder
	s.WriteString("struct Settings { i: array<vec4<i32>, 7>, f: vec4<f32> }\n")
	fields := strings.Fields(p.memories)
	for i, m := range fields {
		name, kind, _ := strings.Cut(m, ":")
		access, of := "read", "f32"
		if kind[0] == 'w' {
			access = "read_write"
		}
		switch kind[1:] {
		case "4":
			of = "vec4<f32>"
		case "i":
			of = "i32"
		case "u":
			of = "u32"
		}
		fmt.Fprintf(&s, "@group(0) @binding(%d) var<storage, %s> %s: array<%s>;\n", i, access, name, of)
	}
	fmt.Fprintf(&s, "@group(0) @binding(%d) var<uniform> settings: Settings;\n", len(fields))
	code := strings.NewReplacer(replace...).Replace(p.code)
	if !strings.Contains(code, "fn main") {
		code = "@compute @workgroup_size(" + p.size + ")\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n" + code + "}\n"
	}
	code = strings.ReplaceAll(code, "INDEX", fmt.Sprintf("i32(id.x) + i32(id.y) * $%d", wide))
	if add {
		code = puts.ReplaceAllString(code, "$1 = $1 + ($2);")
	} else {
		code = puts.ReplaceAllString(code, "$1 = $2;")
	}
	code = ints.ReplaceAllStringFunc(code, func(m string) string {
		k, _ := strconv.Atoi(m[1:])
		return fmt.Sprintf("settings.i[%d].%c", k/4, "xyzw"[k%4])
	})
	code = floats.ReplaceAllStringFunc(code, func(m string) string { return "settings.f." + string("xyzw"[m[1]-'0']) })
	s.WriteString(code)
	return s.String()
}

// pack copies matrices [$0, $1, $2] to vectors of four values and fills up with
// zeros to $3 rows of $4 vectors. With TURN, they are stored as [$2, $1].
var pack = program{"y:w4 x:r", "64", `
	let i = INDEX;
	let block = i / ($3 * $4);
	let r = i / $4 % $3;
	let c = i % $4 * 4;
	if (block >= $0) { return; }
	var v = vec4<f32>();
	if (r < $1) {
		let o = block * $1 * $2;
		for (var k = 0; k < 4; k++) {
			if (c + k < $2) { v[k] = x[o + TURN]; }
		}
	}
	y[i] = v;
`}

// The matrix products compute blocks of rows and columns, so that every value that
// is loaded counts several times. Larger blocks need more registers than a card
// has and are slower.
// Settings: batch, m, k, n, vectors between two matrices of b, rows of a.

// matrixProduct returns a shader for blocks of rows and vectors of four columns. It calls
// add with the number of a row and of a vector for the code of the innermost loop.
func matrixProduct(rows, vectors int, before, load string, add func(row, vector int) string) program {
	var sums, adds, stores strings.Builder
	for r := range rows {
		for v := range vectors {
			fmt.Fprintf(&sums, "	var s%d%d = vec4<f32>();\n", r, v)
			fmt.Fprintf(&adds, "		s%d%d += %s;\n", r, v, add(r, v))
			fmt.Fprintf(&stores, "		if (row + %d < $1 && col + %d < $3) { PUT(y[o + %d * $3 + %d], s%d%d[c]); }\n", r, 4*v, r, 4*v, r, v)
		}
	}
	return program{"y:w a:r4 b:r4", "8, 8", fmt.Sprintf(`
	let first = i32(id.x) * %d;
	let row = i32(id.y) * %d;
	let z = i32(id.z);
	if (first >= $3 || row >= $1 || z >= $0) { return; }
`, 4*vectors, rows) + sums.String() + before + `
	for (var i = 0; i < steps; i++) {
` + load + adds.String() + `
	}
	for (var c = 0; c < 4; c++) {
		let col = first + c;
		let o = (z * $1 + row) * $3 + col;
` + stores.String() + `
	}
`}
}

var matMul = matrixProduct(4, 1, `
	let steps = ($2 + 3) / 4;
	let ns = ($3 + 3) / 4;
	let oa = (z * $5 + row) * steps;
	let ob = z * $4 + first / 4;
`, `
		let o = ob + i * 4 * ns;
		let m = mat4x4<f32>(b[o], b[o + ns], b[o + 2 * ns], b[o + 3 * ns]);
`, func(row, _ int) string { return fmt.Sprintf("m * a[oa + %d * steps + i]", row) })

// matMulTurnB has the rows of b in place of its columns.
var matMulTurnB = matrixProduct(4, 1, `
	let steps = $2 / 4;
	let oa = (z * $5 + row) * steps;
	let ob = z * $4 + first * steps;
`, `
		let m = mat4x4<f32>(b[ob + i], b[ob + steps + i], b[ob + 2 * steps + i], b[ob + 3 * steps + i]);
`, func(row, _ int) string { return fmt.Sprintf("a[oa + %d * steps + i] * m", row) })

// matMulTurnA has the columns of a in place of its rows.
var matMulTurnA = matrixProduct(8, 2, `
	let steps = $2;
	let ms = $1 / 4;
	let ns = $3 / 4;
	let oa = z * $2 * ms + row / 4;
	let ob = z * $4 + first / 4;
`, `
		let a0 = a[oa + i * ms];
		let a1 = a[oa + i * ms + 1];
		let b0 = b[ob + i * ns];
		let b1 = b[ob + i * ns + 1];
`, func(row, vector int) string { return fmt.Sprintf("a%d.%c * b%d", row/4, "xyzw"[row%4], vector) })

// The settings of all convolutions: n, in, h, w, out, size, stride, pad, groups,
// add, oh, ow, blocks of four in, blocks of four out.

// packImages turns [n, c, h, w] with $0 to $3 to [n, h, w, blocks of four].
var packImages = program{"y:w4 x:r", "64", `
	let i = INDEX;
	let cs = ($1 + 3) / 4;
	let c = i % cs * 4;
	let at = i / cs % ($2 * $3);
	let n = i / (cs * $2 * $3);
	if (n >= $0) { return; }
	var v = vec4<f32>();
	for (var k = 0; k < 4; k++) {
		if (c + k < $1) { v[k] = x[(n * $1 + c + k) * $2 * $3 + at]; }
	}
	y[i] = v;
`}

// packFilters orders filters as [blocks of the result, size², blocks of the
// input, 4] vectors, each with four channels of the result.
var packFilters = program{"y:w4 w:r", "64", `
	let i = INDEX;
	let ss = $5 * $5;
	let from = i % (FROM4 * 4);
	let at = i / (FROM4 * 4) % ss;
	let to = i / (FROM4 * 4 * ss) * 4;
	if (to >= TO) { return; }
	var v = vec4<f32>();
	if (from < FROM) {
		for (var k = 0; k < 4; k++) {
			if (to + k < TO) { v[k] = w[(ORDER) * ss + at]; }
		}
	}
	y[i] = v;
`}

// The innermost part of a convolution: it adds the products of four pixels q with
// one position of the filters. Those outside of the image have a zero in ok.
const convInner = `
			for (var c = 0; c < FROM4; c++) {
				let m = mat4x4<f32>(w[f + c * 4], w[f + c * 4 + 1], w[f + c * 4 + 2], w[f + c * 4 + 3]);
				s0 += m * (ok.x * x[(line + q.x) * FROM4 + c]);
				s1 += m * (ok.y * x[(line + q.y) * FROM4 + c]);
				s2 += m * (ok.z * x[(line + q.z) * FROM4 + c]);
				s3 += m * (ok.w * x[(line + q.w) * FROM4 + c]);
			}
`

var conv = program{"y:w x:r4 w:r4 b:r", "4, 4, 4", `
	let ox = i32(id.x) * 4;
	let oy = i32(id.y);
	let n = i32(id.z) / $13;
	let out = i32(id.z) % $13;
	if (ox >= $11 || oy >= $10 || n >= $0) { return; }
	var s0 = vec4<f32>(); var s1 = vec4<f32>(); var s2 = vec4<f32>(); var s3 = vec4<f32>();
	for (var ky = 0; ky < $5; ky++) {
		let h = oy * $6 - $7 + ky;
		if (h < 0 || h >= $2) { continue; }
		let line = (n * $2 + h) * $3;
		for (var kx = 0; kx < $5; kx++) {
			let at = vec4<i32>(ox, ox + 1, ox + 2, ox + 3) * $6 - $7 + kx;
			let ok = select(vec4<f32>(), vec4<f32>(1.0), at >= vec4<i32>() & at < vec4<i32>($3));
			let q = clamp(at, vec4<i32>(), vec4<i32>($3 - 1));
			let f = ((out * $5 + ky) * $5 + kx) * $12 * 4;
` + convInner + `
		}
	}
	for (var c = 0; c < 4; c++) {
		let ch = out * 4 + c;
		if (ch >= $4) { break; }
		let o = ((n * $4 + ch) * $10 + oy) * $11 + ox;
		let shift = SHIFT;
		PUT(y[o], s0[c] + shift);
		if (ox + 1 < $11) { PUT(y[o + 1], s1[c] + shift); }
		if (ox + 2 < $11) { PUT(y[o + 2], s2[c] + shift); }
		if (ox + 3 < $11) { PUT(y[o + 3], s3[c] + shift); }
	}
`}

// convBack computes four pixels at a distance of the stride, which see the same
// weights.
var convBack = program{"y:w x:r4 w:r4", "4, 4, 4", `
	let px = i32(id.x) / $6 * 4 * $6 + i32(id.x) % $6;
	let py = i32(id.y);
	let n = i32(id.z) / $12;
	let out = i32(id.z) % $12;
	if (px >= $3 || py >= $2 || n >= $0) { return; }
	var s0 = vec4<f32>(); var s1 = vec4<f32>(); var s2 = vec4<f32>(); var s3 = vec4<f32>();
	for (var ky = (py + $7) % $6; ky < $5; ky += $6) {
		if (py + $7 < ky) { break; }
		let h = (py + $7 - ky) / $6;
		if (h >= $10) { continue; }
		let line = (n * $10 + h) * $11;
		for (var kx = (px + $7) % $6; kx < $5; kx += $6) {
			let first = (px + $7 - kx) / $6;
			let at = vec4<i32>(first, first + 1, first + 2, first + 3);
			let ok = select(vec4<f32>(), vec4<f32>(1.0), at >= vec4<i32>() & at < vec4<i32>($11));
			let q = clamp(at, vec4<i32>(), vec4<i32>($11 - 1));
			let f = ((out * $5 + ky) * $5 + kx) * $13 * 4;
` + convInner + `
		}
	}
	for (var c = 0; c < 4; c++) {
		let ch = out * 4 + c;
		if (ch >= $1) { break; }
		let o = ((n * $1 + ch) * $2 + py) * $3 + px;
		PUT(y[o], s0[c]);
		if (px + $6 < $3) { PUT(y[o + $6], s1[c]); }
		if (px + 2 * $6 < $3) { PUT(y[o + 2 * $6], s2[c]); }
		if (px + 3 * $6 < $3) { PUT(y[o + 3 * $6], s3[c]); }
	}
`}

// convWeights computes eight by eight channels for one position of the filters
// and a part of the rows of all images. $14 is the number of parts.
var convWeights = func() program {
	var sums, adds, stores strings.Builder
	for o := range 8 {
		for c := range 2 {
			fmt.Fprintf(&sums, "	var s%d%d = vec4<f32>();\n", o, c)
			fmt.Fprintf(&adds, "			s%d%d += g%d.%c * x%d;\n", o, c, o/4, "xyzw"[o%4], c)
			fmt.Fprintf(&stores, "	for (var c = 0; c < 4; c++) { if (out + %d < $4 && in + %d + c < $1) { PUT(y[(((part * $4 + out + %d) * $1 + in + %d + c) * $5 + ky) * $5 + kx], s%d%d[c]); } }\n", o, 4*c, o, 4*c, o, c)
		}
	}
	return program{"y:w g:r4 x:r4", "64", `
	let i = INDEX;
	let ky = i / $5 % $5;
	let kx = i % $5;
	let outs = ($4 + 7) / 8;
	let blocks = outs * (($1 + 7) / 8);
	let block = i / ($5 * $5) % blocks;
	let out = block % outs * 8;
	let in = block / outs * 8;
	let part = i / ($5 * $5 * blocks);
	if (part >= $14) { return; }
	let c0 = in / 4; let c1 = min(c0 + 1, $12 - 1);
	let o0 = out / 4; let o1 = min(o0 + 1, $13 - 1);
` + sums.String() + `
	let from = max(0, ($7 - kx + $6 - 1) / $6);
	let to = min($11, ($3 - 1 + $7 - kx + $6) / $6);
	for (var r = part * ($0 * $10) / $14; r < (part + 1) * ($0 * $10) / $14; r++) {
		let h = r % $10 * $6 - $7 + ky;
		if (h < 0 || h >= $2) { continue; }
		let line = (r / $10 * $2 + h) * $3 - $7 + kx;
		for (var ox = from; ox < to; ox++) {
			let g0 = g[(r * $11 + ox) * $13 + o0];
			let g1 = g[(r * $11 + ox) * $13 + o1];
			let x0 = x[(line + ox * $6) * $12 + c0];
			let x1 = x[(line + ox * $6) * $12 + c1];
` + adds.String() + `
		}
	}
` + stores.String()}
}()

// Convolutions whose filters see a single channel each.

var convSingle = program{"y:w x:r w:r b:r", "64", `
	let i = INDEX;
	if (i >= $0 * $1 * $10 * $11) { return; }
	let ox = i % $11;
	let oy = i / $11 % $10;
	let plane = i / ($11 * $10);
	let c = plane % $1;
	var s = SHIFT;
	for (var ky = 0; ky < $5; ky++) {
		let h = oy * $6 - $7 + ky;
		if (h < 0 || h >= $2) { continue; }
		for (var kx = 0; kx < $5; kx++) {
			let v = ox * $6 - $7 + kx;
			if (v < 0 || v >= $3) { continue; }
			s += x[(plane * $2 + h) * $3 + v] * w[(c * $5 + ky) * $5 + kx];
		}
	}
	PUT(y[i], s);
`}

var convSingleBack = program{"y:w g:r w:r", "64", `
	let i = INDEX;
	if (i >= $0 * $1 * $2 * $3) { return; }
	let px = i % $3;
	let py = i / $3 % $2;
	let plane = i / ($3 * $2);
	let c = plane % $1;
	var s = 0.0;
	for (var ky = (py + $7) % $6; ky < $5; ky += $6) {
		if (py + $7 < ky) { break; }
		let h = (py + $7 - ky) / $6;
		if (h >= $10) { continue; }
		for (var kx = (px + $7) % $6; kx < $5; kx += $6) {
			if (px + $7 < kx) { break; }
			let v = (px + $7 - kx) / $6;
			if (v >= $11) { continue; }
			s += g[(plane * $10 + h) * $11 + v] * w[(c * $5 + ky) * $5 + kx];
		}
	}
	PUT(y[i], s);
`}

var convSingleWeights = program{"y:w g:r x:r", "64", `
	let i = INDEX;
	let part = i / ($1 * $5 * $5);
	if (part >= $14) { return; }
	let kx = i % $5;
	let ky = i / $5 % $5;
	let c = i / ($5 * $5) % $1;
	let from = max(0, ($7 - kx + $6 - 1) / $6);
	let to = min($11, ($3 - 1 + $7 - kx + $6) / $6);
	var s = 0.0;
	for (var r = part * ($0 * $10) / $14; r < (part + 1) * ($0 * $10) / $14; r++) {
		let h = r % $10 * $6 - $7 + ky;
		if (h < 0 || h >= $2) { continue; }
		let plane = r / $10 * $1 + c;
		let line = (plane * $2 + h) * $3 - $7 + kx;
		let row = (plane * $10 + r % $10) * $11;
		for (var ox = from; ox < to; ox++) { s += g[row + ox] * x[line + ox * $6]; }
	}
	PUT(y[i], s);
`}

// normalFunctions computes the distribution and the density of the normal
// distribution. The polynomial for erfc is from Numerical Recipes and has a
// relative error of 1.2e-7.
const normalFunctions = `
fn density(x: f32) -> f32 { return exp(-0.5 * x * x) * 0.3989422804; }
fn normal(x: f32) -> f32 {
	let z = min(abs(x) * 0.7071067812, 9.0);
	let t = 1.0 / (1.0 + 0.5 * z);
	let r = 0.5 * t * exp(-z * z - 1.26551223 + t * (1.00002368 + t * (0.37409196 + t * (0.09678418 + t * (-0.18628806 +
		t * (0.27886807 + t * (-1.13520398 + t * (1.48851587 + t * (-0.82215223 + t * 0.17087277)))))))));
	return select(r, 1.0 - r, x > 0.0);
}
fn sigmoid(x: f32) -> f32 { return 1.0 / (1.0 + exp(-clamp(x, -87.0, 87.0))); }
`

const mainFunction = "@compute @workgroup_size(64)\nfn main(@builtin(global_invocation_id) id: vec3<u32>) {\n"

// The functions in the order of package device, and their slopes at x with the
// result y.
var functions = [][2]string{
	{"max(x, 0.0)", "select(0.0, 1.0, x > 0.0)"},
	{"sigmoid(x)", "y * (1.0 - y)"},
	{"tanh(clamp(x, -20.0, 20.0))", "1.0 - y * y"},
	{"exp(x)", "y"},
	{"log(x)", "1.0 / x"},
	{"sqrt(x)", "0.5 / y"},
	{"abs(x)", "sign(x)"},
	{"x * sigmoid(x)", "sigmoid(x) * (1.0 + x * (1.0 - sigmoid(x)))"},
	{"x * normal(x)", "normal(x) + x * density(x)"},
	{"select(x, x * #0, x < 0.0)", "select(#0, 1.0, x > 0.0)"},
	{"x * #0 + #1", "#0"},
	{"clamp(x, #0, #1)", "select(0.0, 1.0, x >= #0 && x <= #1)"},
	{"max(x, 0.0) + log(1.0 + exp(-abs(x)))", "sigmoid(x)"},
	{"x * tanh(min(max(x, 0.0) + log(1.0 + exp(-abs(x))), 20.0))",
		"tanh(min(max(x, 0.0) + log(1.0 + exp(-abs(x))), 20.0)) + x * sigmoid(x) * (1.0 - pow(tanh(min(max(x, 0.0) + log(1.0 + exp(-abs(x))), 20.0)), 2.0))"},
	{"x * (clamp(x, -3.0, 3.0) + 3.0) / 6.0", "select(select(0.0, (2.0 * x + 3.0) / 6.0, x > -3.0), 1.0, x >= 3.0)"},
}

var unary = program{"out:w in:r", "64", normalFunctions + mainFunction + `
	let i = INDEX;
	if (i >= $0) { return; }
	let x = in[i];
	PUT(out[i], FUNCTION);
}`}

var unaryBack = program{"out:w g:r in:r result:r", "64", normalFunctions + mainFunction + `
	let i = INDEX;
	if (i >= $0) { return; }
	let x = in[i];
	let y = result[i];
	PUT(out[i], g[i] * (FUNCTION));
}`}

var combinations = []string{"a + b", "a - b", "a * b", "a / b", "-a / b"}

var binary = program{"y:w first:r second:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	let a = first[i];
	let b = second[i / $1 % $2];
	PUT(y[i], (FUNCTION) * #0);
`}

var sumOuter = program{"y:w x:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	var s = 0.0;
	for (var k = i; k < $1; k += $0) { s += x[k]; }
	PUT(y[i], s * #0);
`}

// sumRows adds up the rows of x in $2 parts, so that more invocations have work.
var sumRows = program{"y:w x:r", "64", `
	let i = INDEX;
	if (i >= $0 * $2) { return; }
	let part = i / $0;
	var s = 0.0;
	for (var r = part * $1 / $2; r < (part + 1) * $1 / $2; r++) { s += x[r * $0 + i % $0]; }
	y[i] = s;
`}

var sumInner = program{"y:w x:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	var s = 0.0;
	for (var k = i * $1; k < (i + 1) * $1; k++) { s += x[k]; }
	PUT(y[i], s * #0);
`}

var spread = program{"y:w x:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	PUT(y[i], x[i / $1] * #0);
`}

// copyValues has the number of values in $0, the first indices in $1 and $2 and
// the dimensions behind.
var copyValues = program{"y:w x:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	var rest = i;
	var to = $1;
	var from = $2;
DIMENSIONS
	PUT(y[to], x[from]);
`}

// The softmax functions compute one row each. Settings: values per row, steps,
// past, rows, rows per row of hide.

var softmax = program{"y:w x:r hide:r", "16", `
	let r = INDEX;
	if (r >= $3) { return; }
	let o = r * $0;
	var seen = $0;
	if ($1 > 0) { seen = min($2 + r % $1 + 1, $0); }
	var top = 0.0;
	var any = false;
	for (var i = 0; i < seen; i++) {
		if (HIDDEN) { continue; }
		top = select(max(top, x[o + i]), x[o + i], !any);
		any = true;
	}
	var sum = 0.0;
	for (var i = 0; i < seen; i++) {
		if (HIDDEN) { continue; }
		sum += exp(x[o + i] - top);
	}
	let rest = log(sum);
	for (var i = 0; i < $0; i++) {
		if (i >= seen || HIDDEN) { y[o + i] = 0.0; continue; }
		y[o + i] = RESULT;
	}
`}

var softmaxBack = program{"gx:w gy:r y:r", "16", `
	let r = INDEX;
	if (r >= $3) { return; }
	let o = r * $0;
	var sum = 0.0;
	for (var i = 0; i < $0; i++) { sum += SHARE; }
	for (var i = 0; i < $0; i++) { PUT(gx[o + i], RESULT); }
`}

const crossHead = `
	let r = INDEX;
	if (r >= $3) { return; }
	let o = r * $0;
	let class = i32(classes[r]);
	var top = x[o];
	for (var i = 1; i < $0; i++) { top = max(top, x[o + i]); }
	var sum = 0.0;
	for (var i = 0; i < $0; i++) { sum += exp(x[o + i] - top); }
`

var crossEntropy = program{"y:w x:r classes:r", "16", crossHead + `
	if (class < 0) { y[r] = 0.0; return; }
	y[r] = log(sum) + top - x[o + class];
`}

var crossEntropyBack = program{"gx:w x:r classes:r", "16", crossHead + `
	let scale = select(#0, 0.0, class < 0);
	for (var i = 0; i < $0; i++) { PUT(gx[o + i], scale * (exp(x[o + i] - top) / sum - select(0.0, 1.0, i == class))); }
`}

// moments adds up neighbors first, which keeps the rounding errors small.
var moments = program{"y:w x:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	let o = i * $1;
	var mean = 0.0;
	for (var k = 0; k < $1; k += 64) {
		var part = 0.0;
		for (var j = k; j < min(k + 64, $1); j++) { part += x[o + j]; }
		mean += part;
	}
	mean = mean / f32($1);
	var squares = 0.0;
	for (var k = 0; k < $1; k += 64) {
		var part = 0.0;
		for (var j = k; j < min(k + 64, $1); j++) { let d = x[o + j] - mean; part += d * d; }
		squares += part;
	}
	y[2 * i] = mean;
	y[2 * i + 1] = squares / f32($1);
`}

var joinMoments = program{"y:w x:r", "64", `
	let c = INDEX;
	if (c >= $0) { return; }
	var mean = 0.0;
	for (var s = 0; s < $1; s++) { mean += x[2 * (s * $0 + c)]; }
	mean = mean / f32($1);
	var variance = 0.0;
	for (var s = 0; s < $1; s++) {
		let d = x[2 * (s * $0 + c)] - mean;
		variance += x[2 * (s * $0 + c) + 1] + d * d;
	}
	y[2 * c] = mean;
	y[2 * c + 1] = variance / f32($1);
`}

var norm = program{"y:w x:r moments:r gain:r shift:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	let m = i / $1 % $2;
	let k = i / $3 % $4;
	y[i] = (x[i] - moments[2 * m]) * inverseSqrt(moments[2 * m + 1] + #0) * gain[k] + shift[k];
`}

var normOnly = program{"y:w x:r moments:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	let m = i / $1 % $2;
	y[i] = (x[i] - moments[2 * m]) * inverseSqrt(moments[2 * m + 1] + #0);
`}

// normSums has its blocks in $0, their size in $1, the values per entry of the
// moments and their number in $2 and $3, those of gain in $4 and $5.
var normSums = program{"y:w gy:r x:r moments:r gain:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	var sum = 0.0;
	var dot = 0.0;
	for (var k = i * $1; k < (i + 1) * $1; k += 64) {
		var s = 0.0;
		var d = 0.0;
		for (var j = k; j < min(k + 64, (i + 1) * $1); j++) {
			let g = gy[j]GAIN;
			s += g;
			d += g * (x[j] - moments[2 * (j / $2 % $3)]);
		}
		sum += s;
		// A block lies within the values of one mean.
		dot += d;
	}
	y[2 * i] = sum;
	y[2 * i + 1] = dot * inverseSqrt(moments[2 * (i * $1 / $2 % $3) + 1] + #0);
`}

var normBack = program{"gx:w gy:r x:r moments:r gain:r sums:r", "64", `
	let i = INDEX;
	if (i >= $0) { return; }
	let m = i / $1 % $2;
	let by = gain[i / $3 % $4];
	let inv = inverseSqrt(moments[2 * m + 1] + #0);
	let z = (x[i] - moments[2 * m]) * inv;
	PUT(gx[i], (gy[i] * by - (sums[2 * m] + z * sums[2 * m + 1])SHARE * #1) * inv);
`}

// The settings of the pools: images, h, w, size, stride, pad, oh, ow.

const poolHead = `
	let i = INDEX;
	if (i >= $0 * $6 * $7) { return; }
	let plane = i / ($6 * $7) * $1;
	let top = i / $7 % $6 * $4 - $5;
	let left = i % $7 * $4 - $5;
`

var maxPool = program{"y:w x:r from:wi", "64", poolHead + `
	var best = (plane + max(top, 0)) * $2 + max(left, 0);
	var value = x[best];
	for (var h = max(top, 0); h < min(top + $3, $1); h++) {
		for (var w = max(left, 0); w < min(left + $3, $2); w++) {
			let v = x[(plane + h) * $2 + w];
			if (v > value) { value = v; best = (plane + h) * $2 + w; }
		}
	}
	y[i] = value;
	KEEP
`}

var avgPool = program{"y:w x:r", "64", poolHead + `
	var sum = 0.0;
	for (var h = max(top, 0); h < min(top + $3, $1); h++) {
		for (var w = max(left, 0); w < min(left + $3, $2); w++) { sum += x[(plane + h) * $2 + w]; }
	}
	y[i] = sum / f32($3 * $3);
`}

// poolBack visits all windows that contain a pixel.
const poolBack = `
	let i = INDEX;
	if (i >= $0 * $1 * $2) { return; }
	let plane = i / ($1 * $2) * $6;
	let h = i / $2 % $1 + $5;
	let w = i % $2 + $5;
	var sum = 0.0;
	for (var oy = max(0, h - $3 + $4) / $4; oy <= min(h / $4, $6 - 1); oy++) {
		for (var ox = max(0, w - $3 + $4) / $4; ox <= min(w / $4, $7 - 1); ox++) {
			let o = (plane + oy) * $7 + ox;
			ADD
		}
	}
`

var maxPoolBack = program{"gx:w gy:r from:ri", "64", strings.Replace(poolBack, "ADD", "if (from[o] == i) { sum += gy[o]; }", 1) + `
	PUT(gx[i], sum);
`}

var avgPoolBack = program{"gx:w gy:r", "64", strings.Replace(poolBack, "ADD", "sum += gy[o];", 1) + `
	PUT(gx[i], sum / f32($3 * $3));
`}

var rotate = program{"y:w x:r angles:r", "64", `
	let i = (INDEX) * 2;
	if (i >= $0) { return; }
	let c = angles[i % $1];
	let s = SIGN angles[i % $1 + 1];
	let a = x[i];
	let b = x[i + 1];
	PUT(y[i], a * c - b * s);
	PUT(y[i + 1], a * s + b * c);
`}
