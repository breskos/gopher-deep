//go:build !purego

#include "textflag.h"

// Products of 7-bit and 8-bit integers, see int8.go. Go's assembler does not know all of
// these instructions, so some are given as numbers.

// func dot4x16(c *int32, a *uint8, as int, b *int8, k int)
//
// 4 rows of a times 16 columns of b with the instruction SDOT.
TEXT ·dot4x16(SB), NOSPLIT, $0-40
	MOVD c+0(FP), R0
	MOVD a+8(FP), R4
	MOVD as+16(FP), R2
	MOVD b+24(FP), R3
	MOVD k+32(FP), R9
	ADD  R2, R4, R5
	ADD  R2, R5, R6
	ADD  R2, R6, R7
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

loop:
	VLD1.P 64(R3), [V16.B16, V17.B16, V18.B16, V19.B16]
	VLD1R.P 4(R4), [V20.S4]
	VLD1R.P 4(R5), [V21.S4]
	VLD1R.P 4(R6), [V22.S4]
	VLD1R.P 4(R7), [V23.S4]
	WORD $0x4e949600 // sdot v0.4s, v16.16b, v20.16b
	WORD $0x4e949621 // sdot v1.4s, v17.16b, v20.16b
	WORD $0x4e949642 // sdot v2.4s, v18.16b, v20.16b
	WORD $0x4e949663 // sdot v3.4s, v19.16b, v20.16b
	WORD $0x4e959604 // sdot v4.4s, v16.16b, v21.16b
	WORD $0x4e959625 // sdot v5.4s, v17.16b, v21.16b
	WORD $0x4e959646 // sdot v6.4s, v18.16b, v21.16b
	WORD $0x4e959667 // sdot v7.4s, v19.16b, v21.16b
	WORD $0x4e969608 // sdot v8.4s, v16.16b, v22.16b
	WORD $0x4e969629 // sdot v9.4s, v17.16b, v22.16b
	WORD $0x4e96964a // sdot v10.4s, v18.16b, v22.16b
	WORD $0x4e96966b // sdot v11.4s, v19.16b, v22.16b
	WORD $0x4e97960c // sdot v12.4s, v16.16b, v23.16b
	WORD $0x4e97962d // sdot v13.4s, v17.16b, v23.16b
	WORD $0x4e97964e // sdot v14.4s, v18.16b, v23.16b
	WORD $0x4e97966f // sdot v15.4s, v19.16b, v23.16b
	SUBS $1, R9
	BNE  loop

	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	VST1.P [V12.S4, V13.S4, V14.S4, V15.S4], 64(R0)
	RET

// func dot1x16(c *int32, a *uint8, as int, b *int8, k int)
//
// 1 rows of a times 16 columns of b with the instruction SDOT.
TEXT ·dot1x16(SB), NOSPLIT, $0-40
	MOVD c+0(FP), R0
	MOVD a+8(FP), R4
	MOVD as+16(FP), R2
	MOVD b+24(FP), R3
	MOVD k+32(FP), R9
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

loop:
	VLD1.P 64(R3), [V16.B16, V17.B16, V18.B16, V19.B16]
	VLD1R.P 4(R4), [V20.S4]
	WORD $0x4e949600 // sdot v0.4s, v16.16b, v20.16b
	WORD $0x4e949621 // sdot v1.4s, v17.16b, v20.16b
	WORD $0x4e949642 // sdot v2.4s, v18.16b, v20.16b
	WORD $0x4e949663 // sdot v3.4s, v19.16b, v20.16b
	SUBS $1, R9
	BNE  loop

	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	RET

// func wide4x16(c *int32, a *uint8, as int, b *int8, k int)
//
// 4 rows of a times 16 columns of b for processors without SDOT. The sum of two
// products always fits in 16 bits.
TEXT ·wide4x16(SB), NOSPLIT, $0-40
	MOVD c+0(FP), R0
	MOVD a+8(FP), R4
	MOVD as+16(FP), R2
	MOVD b+24(FP), R3
	MOVD k+32(FP), R9
	ADD  R2, R4, R5
	ADD  R2, R5, R6
	ADD  R2, R6, R7
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16
	VEOR V9.B16, V9.B16, V9.B16
	VEOR V10.B16, V10.B16, V10.B16
	VEOR V11.B16, V11.B16, V11.B16
	VEOR V12.B16, V12.B16, V12.B16
	VEOR V13.B16, V13.B16, V13.B16
	VEOR V14.B16, V14.B16, V14.B16
	VEOR V15.B16, V15.B16, V15.B16

loop:
	VLD1.P 64(R3), [V16.B16, V17.B16, V18.B16, V19.B16]
	VLD1R.P 4(R4), [V20.S4]
	VLD1R.P 4(R5), [V21.S4]
	VLD1R.P 4(R6), [V22.S4]
	VLD1R.P 4(R7), [V23.S4]
	WORD $0x0e34c218 // smull v24.8h, v16.8b, v20.8b
	WORD $0x4e34c219 // smull2 v25.8h, v16.16b, v20.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b00 // sadalp v0.4s, v24.8h
	WORD $0x0e34c238 // smull v24.8h, v17.8b, v20.8b
	WORD $0x4e34c239 // smull2 v25.8h, v17.16b, v20.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b01 // sadalp v1.4s, v24.8h
	WORD $0x0e34c258 // smull v24.8h, v18.8b, v20.8b
	WORD $0x4e34c259 // smull2 v25.8h, v18.16b, v20.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b02 // sadalp v2.4s, v24.8h
	WORD $0x0e34c278 // smull v24.8h, v19.8b, v20.8b
	WORD $0x4e34c279 // smull2 v25.8h, v19.16b, v20.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b03 // sadalp v3.4s, v24.8h
	WORD $0x0e35c218 // smull v24.8h, v16.8b, v21.8b
	WORD $0x4e35c219 // smull2 v25.8h, v16.16b, v21.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b04 // sadalp v4.4s, v24.8h
	WORD $0x0e35c238 // smull v24.8h, v17.8b, v21.8b
	WORD $0x4e35c239 // smull2 v25.8h, v17.16b, v21.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b05 // sadalp v5.4s, v24.8h
	WORD $0x0e35c258 // smull v24.8h, v18.8b, v21.8b
	WORD $0x4e35c259 // smull2 v25.8h, v18.16b, v21.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b06 // sadalp v6.4s, v24.8h
	WORD $0x0e35c278 // smull v24.8h, v19.8b, v21.8b
	WORD $0x4e35c279 // smull2 v25.8h, v19.16b, v21.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b07 // sadalp v7.4s, v24.8h
	WORD $0x0e36c218 // smull v24.8h, v16.8b, v22.8b
	WORD $0x4e36c219 // smull2 v25.8h, v16.16b, v22.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b08 // sadalp v8.4s, v24.8h
	WORD $0x0e36c238 // smull v24.8h, v17.8b, v22.8b
	WORD $0x4e36c239 // smull2 v25.8h, v17.16b, v22.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b09 // sadalp v9.4s, v24.8h
	WORD $0x0e36c258 // smull v24.8h, v18.8b, v22.8b
	WORD $0x4e36c259 // smull2 v25.8h, v18.16b, v22.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b0a // sadalp v10.4s, v24.8h
	WORD $0x0e36c278 // smull v24.8h, v19.8b, v22.8b
	WORD $0x4e36c279 // smull2 v25.8h, v19.16b, v22.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b0b // sadalp v11.4s, v24.8h
	WORD $0x0e37c218 // smull v24.8h, v16.8b, v23.8b
	WORD $0x4e37c219 // smull2 v25.8h, v16.16b, v23.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b0c // sadalp v12.4s, v24.8h
	WORD $0x0e37c238 // smull v24.8h, v17.8b, v23.8b
	WORD $0x4e37c239 // smull2 v25.8h, v17.16b, v23.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b0d // sadalp v13.4s, v24.8h
	WORD $0x0e37c258 // smull v24.8h, v18.8b, v23.8b
	WORD $0x4e37c259 // smull2 v25.8h, v18.16b, v23.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b0e // sadalp v14.4s, v24.8h
	WORD $0x0e37c278 // smull v24.8h, v19.8b, v23.8b
	WORD $0x4e37c279 // smull2 v25.8h, v19.16b, v23.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b0f // sadalp v15.4s, v24.8h
	SUBS $1, R9
	BNE  loop

	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	VST1.P [V4.S4, V5.S4, V6.S4, V7.S4], 64(R0)
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	VST1.P [V12.S4, V13.S4, V14.S4, V15.S4], 64(R0)
	RET

// func wide1x16(c *int32, a *uint8, as int, b *int8, k int)
//
// 1 rows of a times 16 columns of b for processors without SDOT. The sum of two
// products always fits in 16 bits.
TEXT ·wide1x16(SB), NOSPLIT, $0-40
	MOVD c+0(FP), R0
	MOVD a+8(FP), R4
	MOVD as+16(FP), R2
	MOVD b+24(FP), R3
	MOVD k+32(FP), R9
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16

loop:
	VLD1.P 64(R3), [V16.B16, V17.B16, V18.B16, V19.B16]
	VLD1R.P 4(R4), [V20.S4]
	WORD $0x0e34c218 // smull v24.8h, v16.8b, v20.8b
	WORD $0x4e34c219 // smull2 v25.8h, v16.16b, v20.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b00 // sadalp v0.4s, v24.8h
	WORD $0x0e34c238 // smull v24.8h, v17.8b, v20.8b
	WORD $0x4e34c239 // smull2 v25.8h, v17.16b, v20.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b01 // sadalp v1.4s, v24.8h
	WORD $0x0e34c258 // smull v24.8h, v18.8b, v20.8b
	WORD $0x4e34c259 // smull2 v25.8h, v18.16b, v20.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b02 // sadalp v2.4s, v24.8h
	WORD $0x0e34c278 // smull v24.8h, v19.8b, v20.8b
	WORD $0x4e34c279 // smull2 v25.8h, v19.16b, v20.16b
	WORD $0x4e79bf18 // addp v24.8h, v24.8h, v25.8h
	WORD $0x4e606b03 // sadalp v3.4s, v24.8h
	SUBS $1, R9
	BNE  loop

	VST1.P [V0.S4, V1.S4, V2.S4, V3.S4], 64(R0)
	RET

// func measure16(x *float32, n int) (low, high float32, odd uint32)
//
// The smallest and largest of 0 and n values, n > 0 a multiple of 16. odd is not 0 if a
// value is not finite.
TEXT ·measure16(SB), NOSPLIT, $0-28
	MOVD x+0(FP), R0
	MOVD n+8(FP), R1
	VEOR V0.B16, V0.B16, V0.B16
	VEOR V1.B16, V1.B16, V1.B16
	VEOR V2.B16, V2.B16, V2.B16
	VEOR V3.B16, V3.B16, V3.B16
	VEOR V4.B16, V4.B16, V4.B16
	VEOR V5.B16, V5.B16, V5.B16
	VEOR V6.B16, V6.B16, V6.B16
	VEOR V7.B16, V7.B16, V7.B16
	VEOR V8.B16, V8.B16, V8.B16

loop:
	VLD1.P 64(R0), [V16.S4, V17.S4, V18.S4, V19.S4]
	WORD $0x4eb0f400 // fmin v0.4s, v0.4s, v16.4s
	WORD $0x4eb1f421 // fmin v1.4s, v1.4s, v17.4s
	WORD $0x4eb2f442 // fmin v2.4s, v2.4s, v18.4s
	WORD $0x4eb3f463 // fmin v3.4s, v3.4s, v19.4s
	WORD $0x4e30f484 // fmax v4.4s, v4.4s, v16.4s
	WORD $0x4e31f4a5 // fmax v5.4s, v5.4s, v17.4s
	WORD $0x4e32f4c6 // fmax v6.4s, v6.4s, v18.4s
	WORD $0x4e33f4e7 // fmax v7.4s, v7.4s, v19.4s
	WORD $0x4eb0d610 // fsub v16.4s, v16.4s, v16.4s
	WORD $0x4eb1d631 // fsub v17.4s, v17.4s, v17.4s
	WORD $0x4eb2d652 // fsub v18.4s, v18.4s, v18.4s
	WORD $0x4eb3d673 // fsub v19.4s, v19.4s, v19.4s
	WORD $0x4eb01d08 // orr v8.16b, v8.16b, v16.16b
	WORD $0x4eb11d08 // orr v8.16b, v8.16b, v17.16b
	WORD $0x4eb21d08 // orr v8.16b, v8.16b, v18.16b
	WORD $0x4eb31d08 // orr v8.16b, v8.16b, v19.16b
	SUBS $16, R1
	BNE  loop

	WORD $0x4ea1f400 // fmin v0.4s, v0.4s, v1.4s
	WORD $0x4ea3f442 // fmin v2.4s, v2.4s, v3.4s
	WORD $0x4ea2f400 // fmin v0.4s, v0.4s, v2.4s
	WORD $0x6eb0f800 // fminv s0, v0.4s
	WORD $0x4e25f484 // fmax v4.4s, v4.4s, v5.4s
	WORD $0x4e27f4c6 // fmax v6.4s, v6.4s, v7.4s
	WORD $0x4e26f484 // fmax v4.4s, v4.4s, v6.4s
	WORD $0x6e30f884 // fmaxv s4, v4.4s
	WORD $0x6eb0a908 // umaxv s8, v8.4s
	FMOVS F0, low+16(FP)
	FMOVS F4, high+20(FP)
	FMOVS F8, odd+24(FP)
	RET

// func round16(dst *uint8, x *float32, n int, inverse, zero float32)
//
// x·inverse + zero without the fraction, from 0 to 127, for n > 0 values, a multiple of 16.
TEXT ·round16(SB), NOSPLIT, $0-32
	MOVD  dst+0(FP), R0
	MOVD  x+8(FP), R1
	MOVD  n+16(FP), R2
	FMOVS inverse+24(FP), F0
	FMOVS zero+28(FP), F1
	VDUP  V0.S[0], V0.S4
	VDUP  V1.S[0], V1.S4
	VMOVI $127, V2.B16

loop:
	VLD1.P 64(R1), [V16.S4, V17.S4, V18.S4, V19.S4]
	WORD $0x6e20de10 // fmul v16.4s, v16.4s, v0.4s
	WORD $0x6e20de31 // fmul v17.4s, v17.4s, v0.4s
	WORD $0x6e20de52 // fmul v18.4s, v18.4s, v0.4s
	WORD $0x6e20de73 // fmul v19.4s, v19.4s, v0.4s
	WORD $0x4e21d610 // fadd v16.4s, v16.4s, v1.4s
	WORD $0x4e21d631 // fadd v17.4s, v17.4s, v1.4s
	WORD $0x4e21d652 // fadd v18.4s, v18.4s, v1.4s
	WORD $0x4e21d673 // fadd v19.4s, v19.4s, v1.4s
	WORD $0x4ea1ba10 // fcvtzs v16.4s, v16.4s
	WORD $0x4ea1ba31 // fcvtzs v17.4s, v17.4s
	WORD $0x4ea1ba52 // fcvtzs v18.4s, v18.4s
	WORD $0x4ea1ba73 // fcvtzs v19.4s, v19.4s
	WORD $0x0e614a10 // sqxtn v16.4h, v16.4s
	WORD $0x4e614a30 // sqxtn2 v16.8h, v17.4s
	WORD $0x0e614a52 // sqxtn v18.4h, v18.4s
	WORD $0x4e614a72 // sqxtn2 v18.8h, v19.4s
	WORD $0x2e212a10 // sqxtun v16.8b, v16.8h
	WORD $0x6e212a50 // sqxtun2 v16.16b, v18.8h
	WORD $0x6e226e10 // umin v16.16b, v16.16b, v2.16b
	VST1.P [V16.B16], 16(R0)
	SUBS   $16, R2
	BNE    loop
	RET

// func finish16(y *float32, c, sums *int32, scales, add *float32, zero int32, size float32)
//
// (c - zero·sums)·(size·scales) + add for 16 values.
TEXT ·finish16(SB), NOSPLIT, $0-48
	MOVD  y+0(FP), R0
	MOVD  c+8(FP), R1
	MOVD  sums+16(FP), R2
	MOVD  scales+24(FP), R3
	MOVD  add+32(FP), R4
	MOVW  zero+40(FP), R5
	FMOVS size+44(FP), F1
	VDUP  R5, V0.S4
	VDUP  V1.S[0], V1.S4
	VLD1  (R1), [V16.S4, V17.S4, V18.S4, V19.S4]
	VLD1  (R2), [V20.S4, V21.S4, V22.S4, V23.S4]
	VLD1  (R3), [V24.S4, V25.S4, V26.S4, V27.S4]
	VLD1  (R4), [V28.S4, V29.S4, V30.S4, V31.S4]
	WORD $0x6ea09690 // mls v16.4s, v20.4s, v0.4s
	WORD $0x6e21df18 // fmul v24.4s, v24.4s, v1.4s
	WORD $0x6ea096b1 // mls v17.4s, v21.4s, v0.4s
	WORD $0x6e21df39 // fmul v25.4s, v25.4s, v1.4s
	WORD $0x6ea096d2 // mls v18.4s, v22.4s, v0.4s
	WORD $0x6e21df5a // fmul v26.4s, v26.4s, v1.4s
	WORD $0x6ea096f3 // mls v19.4s, v23.4s, v0.4s
	WORD $0x6e21df7b // fmul v27.4s, v27.4s, v1.4s
	WORD $0x4e21da10 // scvtf v16.4s, v16.4s
	WORD $0x4e21da31 // scvtf v17.4s, v17.4s
	WORD $0x4e21da52 // scvtf v18.4s, v18.4s
	WORD $0x4e21da73 // scvtf v19.4s, v19.4s
	WORD $0x6e38de10 // fmul v16.4s, v16.4s, v24.4s
	WORD $0x6e39de31 // fmul v17.4s, v17.4s, v25.4s
	WORD $0x6e3ade52 // fmul v18.4s, v18.4s, v26.4s
	WORD $0x6e3bde73 // fmul v19.4s, v19.4s, v27.4s
	WORD $0x4e3cd610 // fadd v16.4s, v16.4s, v28.4s
	WORD $0x4e3dd631 // fadd v17.4s, v17.4s, v29.4s
	WORD $0x4e3ed652 // fadd v18.4s, v18.4s, v30.4s
	WORD $0x4e3fd673 // fadd v19.4s, v19.4s, v31.4s
	VST1 [V16.S4, V17.S4, V18.S4, V19.S4], (R0)
	RET
