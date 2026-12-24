//go:build !purego

#include "textflag.h"

// The numbers that exp16 needs, each of them once.
DATA exps<>+0(SB)/4, $0xc2d00000 // low
DATA exps<>+4(SB)/4, $0x42b20000 // high
DATA exps<>+8(SB)/4, $0x3fb8aa3b // 1/log(2)
DATA exps<>+12(SB)/4, $0x3f318000 // log(2), first bits
DATA exps<>+16(SB)/4, $0xb95e8083 // log(2), rest
DATA exps<>+20(SB)/4, $0x39506967 // the polynomial, highest power first
DATA exps<>+24(SB)/4, $0x3ab743ce
DATA exps<>+28(SB)/4, $0x3c088908
DATA exps<>+32(SB)/4, $0x3d2aa9c1
DATA exps<>+36(SB)/4, $0x3e2aaaaa
DATA exps<>+40(SB)/4, $0x3f000000
DATA exps<>+44(SB)/4, $0x3f800000 // 1
DATA exps<>+48(SB)/4, $0x0000007f // 127, the middle of the exponents
GLOBL exps<>(SB), RODATA|NOPTR, $52

// func exp16(y, x *float32, blocks int)
//
// e to the power of 16·blocks values. x = n·log(2) + r with a whole number n, so the result
// is 2ⁿ·exp(r), with a polynomial for exp(r). 2ⁿ is two factors, because n reaches from -150
// to 128.
TEXT ·exp16(SB), NOSPLIT, $0-24
	MOVD y+0(FP), R0
	MOVD x+8(FP), R1
	MOVD blocks+16(FP), R2
	MOVD $exps<>(SB), R3
	VLD1R.P 4(R3), [V16.S4]
	VLD1R.P 4(R3), [V17.S4]
	VLD1R.P 4(R3), [V18.S4]
	VLD1R.P 4(R3), [V19.S4]
	VLD1R.P 4(R3), [V20.S4]
	VLD1R.P 4(R3), [V21.S4]
	VLD1R.P 4(R3), [V22.S4]
	VLD1R.P 4(R3), [V23.S4]
	VLD1R.P 4(R3), [V24.S4]
	VLD1R.P 4(R3), [V25.S4]
	VLD1R.P 4(R3), [V26.S4]
	VLD1R.P 4(R3), [V27.S4]
	VLD1R.P 4(R3), [V28.S4]

block:
	VLD1.P 64(R1), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4eb1f400 // fmin v0.4s, v0.4s, v17.4s
	WORD $0x4eb1f421 // fmin v1.4s, v1.4s, v17.4s
	WORD $0x4eb1f442 // fmin v2.4s, v2.4s, v17.4s
	WORD $0x4eb1f463 // fmin v3.4s, v3.4s, v17.4s
	WORD $0x4e30f400 // fmax v0.4s, v0.4s, v16.4s
	WORD $0x4e30f421 // fmax v1.4s, v1.4s, v16.4s
	WORD $0x4e30f442 // fmax v2.4s, v2.4s, v16.4s
	WORD $0x4e30f463 // fmax v3.4s, v3.4s, v16.4s
	WORD $0x6e32dc04 // fmul v4.4s, v0.4s, v18.4s
	WORD $0x6e32dc25 // fmul v5.4s, v1.4s, v18.4s
	WORD $0x6e32dc46 // fmul v6.4s, v2.4s, v18.4s
	WORD $0x6e32dc67 // fmul v7.4s, v3.4s, v18.4s
	WORD $0x4e218884 // frintn v4.4s, v4.4s
	WORD $0x4e2188a5 // frintn v5.4s, v5.4s
	WORD $0x4e2188c6 // frintn v6.4s, v6.4s
	WORD $0x4e2188e7 // frintn v7.4s, v7.4s
	WORD $0x4eb3cc80 // fmls v0.4s, v4.4s, v19.4s
	WORD $0x4eb3cca1 // fmls v1.4s, v5.4s, v19.4s
	WORD $0x4eb3ccc2 // fmls v2.4s, v6.4s, v19.4s
	WORD $0x4eb3cce3 // fmls v3.4s, v7.4s, v19.4s
	WORD $0x4eb4cc80 // fmls v0.4s, v4.4s, v20.4s
	WORD $0x4eb4cca1 // fmls v1.4s, v5.4s, v20.4s
	WORD $0x4eb4ccc2 // fmls v2.4s, v6.4s, v20.4s
	WORD $0x4eb4cce3 // fmls v3.4s, v7.4s, v20.4s
	WORD $0x4e21a884 // fcvtns v4.4s, v4.4s
	WORD $0x4e21a8a5 // fcvtns v5.4s, v5.4s
	WORD $0x4e21a8c6 // fcvtns v6.4s, v6.4s
	WORD $0x4e21a8e7 // fcvtns v7.4s, v7.4s
	WORD $0x4eb61ec8 // mov v8.16b, v22.16b
	WORD $0x4eb61ec9 // mov v9.16b, v22.16b
	WORD $0x4eb61eca // mov v10.16b, v22.16b
	WORD $0x4eb61ecb // mov v11.16b, v22.16b
	WORD $0x4e20cea8 // fmla v8.4s, v21.4s, v0.4s
	WORD $0x4e21cea9 // fmla v9.4s, v21.4s, v1.4s
	WORD $0x4e22ceaa // fmla v10.4s, v21.4s, v2.4s
	WORD $0x4e23ceab // fmla v11.4s, v21.4s, v3.4s
	WORD $0x4eb71eec // mov v12.16b, v23.16b
	WORD $0x4eb71eed // mov v13.16b, v23.16b
	WORD $0x4eb71eee // mov v14.16b, v23.16b
	WORD $0x4eb71eef // mov v15.16b, v23.16b
	WORD $0x4e20cd0c // fmla v12.4s, v8.4s, v0.4s
	WORD $0x4e21cd2d // fmla v13.4s, v9.4s, v1.4s
	WORD $0x4e22cd4e // fmla v14.4s, v10.4s, v2.4s
	WORD $0x4e23cd6f // fmla v15.4s, v11.4s, v3.4s
	WORD $0x4eb81f08 // mov v8.16b, v24.16b
	WORD $0x4eb81f09 // mov v9.16b, v24.16b
	WORD $0x4eb81f0a // mov v10.16b, v24.16b
	WORD $0x4eb81f0b // mov v11.16b, v24.16b
	WORD $0x4e20cd88 // fmla v8.4s, v12.4s, v0.4s
	WORD $0x4e21cda9 // fmla v9.4s, v13.4s, v1.4s
	WORD $0x4e22cdca // fmla v10.4s, v14.4s, v2.4s
	WORD $0x4e23cdeb // fmla v11.4s, v15.4s, v3.4s
	WORD $0x4eb91f2c // mov v12.16b, v25.16b
	WORD $0x4eb91f2d // mov v13.16b, v25.16b
	WORD $0x4eb91f2e // mov v14.16b, v25.16b
	WORD $0x4eb91f2f // mov v15.16b, v25.16b
	WORD $0x4e20cd0c // fmla v12.4s, v8.4s, v0.4s
	WORD $0x4e21cd2d // fmla v13.4s, v9.4s, v1.4s
	WORD $0x4e22cd4e // fmla v14.4s, v10.4s, v2.4s
	WORD $0x4e23cd6f // fmla v15.4s, v11.4s, v3.4s
	WORD $0x4eba1f48 // mov v8.16b, v26.16b
	WORD $0x4eba1f49 // mov v9.16b, v26.16b
	WORD $0x4eba1f4a // mov v10.16b, v26.16b
	WORD $0x4eba1f4b // mov v11.16b, v26.16b
	WORD $0x4e20cd88 // fmla v8.4s, v12.4s, v0.4s
	WORD $0x4e21cda9 // fmla v9.4s, v13.4s, v1.4s
	WORD $0x4e22cdca // fmla v10.4s, v14.4s, v2.4s
	WORD $0x4e23cdeb // fmla v11.4s, v15.4s, v3.4s
	WORD $0x4ebb1f6c // mov v12.16b, v27.16b
	WORD $0x4ebb1f6d // mov v13.16b, v27.16b
	WORD $0x4ebb1f6e // mov v14.16b, v27.16b
	WORD $0x4ebb1f6f // mov v15.16b, v27.16b
	WORD $0x4e20cd0c // fmla v12.4s, v8.4s, v0.4s
	WORD $0x4e21cd2d // fmla v13.4s, v9.4s, v1.4s
	WORD $0x4e22cd4e // fmla v14.4s, v10.4s, v2.4s
	WORD $0x4e23cd6f // fmla v15.4s, v11.4s, v3.4s
	WORD $0x4ebb1f68 // mov v8.16b, v27.16b
	WORD $0x4ebb1f69 // mov v9.16b, v27.16b
	WORD $0x4ebb1f6a // mov v10.16b, v27.16b
	WORD $0x4ebb1f6b // mov v11.16b, v27.16b
	WORD $0x4e20cd88 // fmla v8.4s, v12.4s, v0.4s
	WORD $0x4e21cda9 // fmla v9.4s, v13.4s, v1.4s
	WORD $0x4e22cdca // fmla v10.4s, v14.4s, v2.4s
	WORD $0x4e23cdeb // fmla v11.4s, v15.4s, v3.4s
	WORD $0x4f3f048c // sshr v12.4s, v4.4s, #1
	WORD $0x4f3f04ad // sshr v13.4s, v5.4s, #1
	WORD $0x4f3f04ce // sshr v14.4s, v6.4s, #1
	WORD $0x4f3f04ef // sshr v15.4s, v7.4s, #1
	WORD $0x6eac8484 // sub v4.4s, v4.4s, v12.4s
	WORD $0x6ead84a5 // sub v5.4s, v5.4s, v13.4s
	WORD $0x6eae84c6 // sub v6.4s, v6.4s, v14.4s
	WORD $0x6eaf84e7 // sub v7.4s, v7.4s, v15.4s
	WORD $0x4ebc858c // add v12.4s, v12.4s, v28.4s
	WORD $0x4ebc85ad // add v13.4s, v13.4s, v28.4s
	WORD $0x4ebc85ce // add v14.4s, v14.4s, v28.4s
	WORD $0x4ebc85ef // add v15.4s, v15.4s, v28.4s
	WORD $0x4ebc8484 // add v4.4s, v4.4s, v28.4s
	WORD $0x4ebc84a5 // add v5.4s, v5.4s, v28.4s
	WORD $0x4ebc84c6 // add v6.4s, v6.4s, v28.4s
	WORD $0x4ebc84e7 // add v7.4s, v7.4s, v28.4s
	WORD $0x4f37558c // shl v12.4s, v12.4s, #23
	WORD $0x4f3755ad // shl v13.4s, v13.4s, #23
	WORD $0x4f3755ce // shl v14.4s, v14.4s, #23
	WORD $0x4f3755ef // shl v15.4s, v15.4s, #23
	WORD $0x4f375484 // shl v4.4s, v4.4s, #23
	WORD $0x4f3754a5 // shl v5.4s, v5.4s, #23
	WORD $0x4f3754c6 // shl v6.4s, v6.4s, #23
	WORD $0x4f3754e7 // shl v7.4s, v7.4s, #23
	WORD $0x6e2cdd08 // fmul v8.4s, v8.4s, v12.4s
	WORD $0x6e2ddd29 // fmul v9.4s, v9.4s, v13.4s
	WORD $0x6e2edd4a // fmul v10.4s, v10.4s, v14.4s
	WORD $0x6e2fdd6b // fmul v11.4s, v11.4s, v15.4s
	WORD $0x6e24dd08 // fmul v8.4s, v8.4s, v4.4s
	WORD $0x6e25dd29 // fmul v9.4s, v9.4s, v5.4s
	WORD $0x6e26dd4a // fmul v10.4s, v10.4s, v6.4s
	WORD $0x6e27dd6b // fmul v11.4s, v11.4s, v7.4s
	VST1.P [V8.S4, V9.S4, V10.S4, V11.S4], 64(R0)
	SUBS $1, R2
	BNE  block
	RET
