//go:build !purego

#include "textflag.h"

// Products of weights with 4 bits and inputs with 8 bits, see blocks.go. Go's assembler does
// not know all of these instructions, so some are given as numbers.

// func sdotBlock4x16(y *float32, a *int8, f *float32, w *byte, blocks, planes int)
//
// 4 rows of a times 16 outputs.
TEXT ·sdotBlock4x16(SB), NOSPLIT, $0-48
	MOVD y+0(FP), R0
	MOVD a+8(FP), R1
	MOVD f+16(FP), R2
	MOVD w+24(FP), R3
	MOVD blocks+32(FP), R4
	MOVD planes+40(FP), R5
	VMOVI $15, V8.B16

block:
	ADD $64, R3, R6 // the planes
	MOVD R5, R7
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16
	VEOR V24.B16, V24.B16, V24.B16
	VEOR V25.B16, V25.B16, V25.B16
	VEOR V26.B16, V26.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16
	VEOR V30.B16, V30.B16, V30.B16
	VEOR V31.B16, V31.B16, V31.B16

plane:
	FMOVQ 0(R1), F0
	FMOVQ 32(R1), F1
	FMOVQ 64(R1), F2
	FMOVQ 96(R1), F3
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4f80e090 // sdot v16.4s, v4.16b, v0.4b[0]
	WORD $0x4f80e0b1 // sdot v17.4s, v5.16b, v0.4b[0]
	WORD $0x4f80e0d2 // sdot v18.4s, v6.16b, v0.4b[0]
	WORD $0x4f80e0f3 // sdot v19.4s, v7.16b, v0.4b[0]
	WORD $0x4f81e094 // sdot v20.4s, v4.16b, v1.4b[0]
	WORD $0x4f81e0b5 // sdot v21.4s, v5.16b, v1.4b[0]
	WORD $0x4f81e0d6 // sdot v22.4s, v6.16b, v1.4b[0]
	WORD $0x4f81e0f7 // sdot v23.4s, v7.16b, v1.4b[0]
	WORD $0x4f82e098 // sdot v24.4s, v4.16b, v2.4b[0]
	WORD $0x4f82e0b9 // sdot v25.4s, v5.16b, v2.4b[0]
	WORD $0x4f82e0da // sdot v26.4s, v6.16b, v2.4b[0]
	WORD $0x4f82e0fb // sdot v27.4s, v7.16b, v2.4b[0]
	WORD $0x4f83e09c // sdot v28.4s, v4.16b, v3.4b[0]
	WORD $0x4f83e0bd // sdot v29.4s, v5.16b, v3.4b[0]
	WORD $0x4f83e0de // sdot v30.4s, v6.16b, v3.4b[0]
	WORD $0x4f83e0ff // sdot v31.4s, v7.16b, v3.4b[0]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4fa0e090 // sdot v16.4s, v4.16b, v0.4b[1]
	WORD $0x4fa0e0b1 // sdot v17.4s, v5.16b, v0.4b[1]
	WORD $0x4fa0e0d2 // sdot v18.4s, v6.16b, v0.4b[1]
	WORD $0x4fa0e0f3 // sdot v19.4s, v7.16b, v0.4b[1]
	WORD $0x4fa1e094 // sdot v20.4s, v4.16b, v1.4b[1]
	WORD $0x4fa1e0b5 // sdot v21.4s, v5.16b, v1.4b[1]
	WORD $0x4fa1e0d6 // sdot v22.4s, v6.16b, v1.4b[1]
	WORD $0x4fa1e0f7 // sdot v23.4s, v7.16b, v1.4b[1]
	WORD $0x4fa2e098 // sdot v24.4s, v4.16b, v2.4b[1]
	WORD $0x4fa2e0b9 // sdot v25.4s, v5.16b, v2.4b[1]
	WORD $0x4fa2e0da // sdot v26.4s, v6.16b, v2.4b[1]
	WORD $0x4fa2e0fb // sdot v27.4s, v7.16b, v2.4b[1]
	WORD $0x4fa3e09c // sdot v28.4s, v4.16b, v3.4b[1]
	WORD $0x4fa3e0bd // sdot v29.4s, v5.16b, v3.4b[1]
	WORD $0x4fa3e0de // sdot v30.4s, v6.16b, v3.4b[1]
	WORD $0x4fa3e0ff // sdot v31.4s, v7.16b, v3.4b[1]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4f80e890 // sdot v16.4s, v4.16b, v0.4b[2]
	WORD $0x4f80e8b1 // sdot v17.4s, v5.16b, v0.4b[2]
	WORD $0x4f80e8d2 // sdot v18.4s, v6.16b, v0.4b[2]
	WORD $0x4f80e8f3 // sdot v19.4s, v7.16b, v0.4b[2]
	WORD $0x4f81e894 // sdot v20.4s, v4.16b, v1.4b[2]
	WORD $0x4f81e8b5 // sdot v21.4s, v5.16b, v1.4b[2]
	WORD $0x4f81e8d6 // sdot v22.4s, v6.16b, v1.4b[2]
	WORD $0x4f81e8f7 // sdot v23.4s, v7.16b, v1.4b[2]
	WORD $0x4f82e898 // sdot v24.4s, v4.16b, v2.4b[2]
	WORD $0x4f82e8b9 // sdot v25.4s, v5.16b, v2.4b[2]
	WORD $0x4f82e8da // sdot v26.4s, v6.16b, v2.4b[2]
	WORD $0x4f82e8fb // sdot v27.4s, v7.16b, v2.4b[2]
	WORD $0x4f83e89c // sdot v28.4s, v4.16b, v3.4b[2]
	WORD $0x4f83e8bd // sdot v29.4s, v5.16b, v3.4b[2]
	WORD $0x4f83e8de // sdot v30.4s, v6.16b, v3.4b[2]
	WORD $0x4f83e8ff // sdot v31.4s, v7.16b, v3.4b[2]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4fa0e890 // sdot v16.4s, v4.16b, v0.4b[3]
	WORD $0x4fa0e8b1 // sdot v17.4s, v5.16b, v0.4b[3]
	WORD $0x4fa0e8d2 // sdot v18.4s, v6.16b, v0.4b[3]
	WORD $0x4fa0e8f3 // sdot v19.4s, v7.16b, v0.4b[3]
	WORD $0x4fa1e894 // sdot v20.4s, v4.16b, v1.4b[3]
	WORD $0x4fa1e8b5 // sdot v21.4s, v5.16b, v1.4b[3]
	WORD $0x4fa1e8d6 // sdot v22.4s, v6.16b, v1.4b[3]
	WORD $0x4fa1e8f7 // sdot v23.4s, v7.16b, v1.4b[3]
	WORD $0x4fa2e898 // sdot v24.4s, v4.16b, v2.4b[3]
	WORD $0x4fa2e8b9 // sdot v25.4s, v5.16b, v2.4b[3]
	WORD $0x4fa2e8da // sdot v26.4s, v6.16b, v2.4b[3]
	WORD $0x4fa2e8fb // sdot v27.4s, v7.16b, v2.4b[3]
	WORD $0x4fa3e89c // sdot v28.4s, v4.16b, v3.4b[3]
	WORD $0x4fa3e8bd // sdot v29.4s, v5.16b, v3.4b[3]
	WORD $0x4fa3e8de // sdot v30.4s, v6.16b, v3.4b[3]
	WORD $0x4fa3e8ff // sdot v31.4s, v7.16b, v3.4b[3]
	FMOVQ 16(R1), F0
	FMOVQ 48(R1), F1
	FMOVQ 80(R1), F2
	FMOVQ 112(R1), F3
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4f80e090 // sdot v16.4s, v4.16b, v0.4b[0]
	WORD $0x4f80e0b1 // sdot v17.4s, v5.16b, v0.4b[0]
	WORD $0x4f80e0d2 // sdot v18.4s, v6.16b, v0.4b[0]
	WORD $0x4f80e0f3 // sdot v19.4s, v7.16b, v0.4b[0]
	WORD $0x4f81e094 // sdot v20.4s, v4.16b, v1.4b[0]
	WORD $0x4f81e0b5 // sdot v21.4s, v5.16b, v1.4b[0]
	WORD $0x4f81e0d6 // sdot v22.4s, v6.16b, v1.4b[0]
	WORD $0x4f81e0f7 // sdot v23.4s, v7.16b, v1.4b[0]
	WORD $0x4f82e098 // sdot v24.4s, v4.16b, v2.4b[0]
	WORD $0x4f82e0b9 // sdot v25.4s, v5.16b, v2.4b[0]
	WORD $0x4f82e0da // sdot v26.4s, v6.16b, v2.4b[0]
	WORD $0x4f82e0fb // sdot v27.4s, v7.16b, v2.4b[0]
	WORD $0x4f83e09c // sdot v28.4s, v4.16b, v3.4b[0]
	WORD $0x4f83e0bd // sdot v29.4s, v5.16b, v3.4b[0]
	WORD $0x4f83e0de // sdot v30.4s, v6.16b, v3.4b[0]
	WORD $0x4f83e0ff // sdot v31.4s, v7.16b, v3.4b[0]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4fa0e090 // sdot v16.4s, v4.16b, v0.4b[1]
	WORD $0x4fa0e0b1 // sdot v17.4s, v5.16b, v0.4b[1]
	WORD $0x4fa0e0d2 // sdot v18.4s, v6.16b, v0.4b[1]
	WORD $0x4fa0e0f3 // sdot v19.4s, v7.16b, v0.4b[1]
	WORD $0x4fa1e094 // sdot v20.4s, v4.16b, v1.4b[1]
	WORD $0x4fa1e0b5 // sdot v21.4s, v5.16b, v1.4b[1]
	WORD $0x4fa1e0d6 // sdot v22.4s, v6.16b, v1.4b[1]
	WORD $0x4fa1e0f7 // sdot v23.4s, v7.16b, v1.4b[1]
	WORD $0x4fa2e098 // sdot v24.4s, v4.16b, v2.4b[1]
	WORD $0x4fa2e0b9 // sdot v25.4s, v5.16b, v2.4b[1]
	WORD $0x4fa2e0da // sdot v26.4s, v6.16b, v2.4b[1]
	WORD $0x4fa2e0fb // sdot v27.4s, v7.16b, v2.4b[1]
	WORD $0x4fa3e09c // sdot v28.4s, v4.16b, v3.4b[1]
	WORD $0x4fa3e0bd // sdot v29.4s, v5.16b, v3.4b[1]
	WORD $0x4fa3e0de // sdot v30.4s, v6.16b, v3.4b[1]
	WORD $0x4fa3e0ff // sdot v31.4s, v7.16b, v3.4b[1]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4f80e890 // sdot v16.4s, v4.16b, v0.4b[2]
	WORD $0x4f80e8b1 // sdot v17.4s, v5.16b, v0.4b[2]
	WORD $0x4f80e8d2 // sdot v18.4s, v6.16b, v0.4b[2]
	WORD $0x4f80e8f3 // sdot v19.4s, v7.16b, v0.4b[2]
	WORD $0x4f81e894 // sdot v20.4s, v4.16b, v1.4b[2]
	WORD $0x4f81e8b5 // sdot v21.4s, v5.16b, v1.4b[2]
	WORD $0x4f81e8d6 // sdot v22.4s, v6.16b, v1.4b[2]
	WORD $0x4f81e8f7 // sdot v23.4s, v7.16b, v1.4b[2]
	WORD $0x4f82e898 // sdot v24.4s, v4.16b, v2.4b[2]
	WORD $0x4f82e8b9 // sdot v25.4s, v5.16b, v2.4b[2]
	WORD $0x4f82e8da // sdot v26.4s, v6.16b, v2.4b[2]
	WORD $0x4f82e8fb // sdot v27.4s, v7.16b, v2.4b[2]
	WORD $0x4f83e89c // sdot v28.4s, v4.16b, v3.4b[2]
	WORD $0x4f83e8bd // sdot v29.4s, v5.16b, v3.4b[2]
	WORD $0x4f83e8de // sdot v30.4s, v6.16b, v3.4b[2]
	WORD $0x4f83e8ff // sdot v31.4s, v7.16b, v3.4b[2]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4fa0e890 // sdot v16.4s, v4.16b, v0.4b[3]
	WORD $0x4fa0e8b1 // sdot v17.4s, v5.16b, v0.4b[3]
	WORD $0x4fa0e8d2 // sdot v18.4s, v6.16b, v0.4b[3]
	WORD $0x4fa0e8f3 // sdot v19.4s, v7.16b, v0.4b[3]
	WORD $0x4fa1e894 // sdot v20.4s, v4.16b, v1.4b[3]
	WORD $0x4fa1e8b5 // sdot v21.4s, v5.16b, v1.4b[3]
	WORD $0x4fa1e8d6 // sdot v22.4s, v6.16b, v1.4b[3]
	WORD $0x4fa1e8f7 // sdot v23.4s, v7.16b, v1.4b[3]
	WORD $0x4fa2e898 // sdot v24.4s, v4.16b, v2.4b[3]
	WORD $0x4fa2e8b9 // sdot v25.4s, v5.16b, v2.4b[3]
	WORD $0x4fa2e8da // sdot v26.4s, v6.16b, v2.4b[3]
	WORD $0x4fa2e8fb // sdot v27.4s, v7.16b, v2.4b[3]
	WORD $0x4fa3e89c // sdot v28.4s, v4.16b, v3.4b[3]
	WORD $0x4fa3e8bd // sdot v29.4s, v5.16b, v3.4b[3]
	WORD $0x4fa3e8de // sdot v30.4s, v6.16b, v3.4b[3]
	WORD $0x4fa3e8ff // sdot v31.4s, v7.16b, v3.4b[3]
	SUBS $1, R7
	BEQ  done
	VSHL $4, V16.S4, V16.S4
	VSHL $4, V17.S4, V17.S4
	VSHL $4, V18.S4, V18.S4
	VSHL $4, V19.S4, V19.S4
	VSHL $4, V20.S4, V20.S4
	VSHL $4, V21.S4, V21.S4
	VSHL $4, V22.S4, V22.S4
	VSHL $4, V23.S4, V23.S4
	VSHL $4, V24.S4, V24.S4
	VSHL $4, V25.S4, V25.S4
	VSHL $4, V26.S4, V26.S4
	VSHL $4, V27.S4, V27.S4
	VSHL $4, V28.S4, V28.S4
	VSHL $4, V29.S4, V29.S4
	VSHL $4, V30.S4, V30.S4
	VSHL $4, V31.S4, V31.S4
	B    plane

done:
	VLD1 (R3), [V9.B16, V10.B16, V11.B16, V12.B16] // scales and smallest values
	WORD $0x0e217924 // fcvtl v4.4s, v9.4h
	WORD $0x4e217925 // fcvtl2 v5.4s, v9.8h
	WORD $0x0e217946 // fcvtl v6.4s, v10.4h
	WORD $0x4e217947 // fcvtl2 v7.4s, v10.8h
	WORD $0x0e217969 // fcvtl v9.4s, v11.4h
	WORD $0x4e21796a // fcvtl2 v10.4s, v11.8h
	WORD $0x0e21798b // fcvtl v11.4s, v12.4h
	WORD $0x4e21798c // fcvtl2 v12.4s, v12.8h
	FMOVD 0(R2), F13
	ADD  $0, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21da10 // scvtf v16.4s, v16.4s
	WORD $0x6e24de10 // fmul v16.4s, v16.4s, v4.4s
	WORD $0x4f8d1200 // fmla v0.4s, v16.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21da31 // scvtf v17.4s, v17.4s
	WORD $0x6e25de31 // fmul v17.4s, v17.4s, v5.4s
	WORD $0x4f8d1221 // fmla v1.4s, v17.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21da52 // scvtf v18.4s, v18.4s
	WORD $0x6e26de52 // fmul v18.4s, v18.4s, v6.4s
	WORD $0x4f8d1242 // fmla v2.4s, v18.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21da73 // scvtf v19.4s, v19.4s
	WORD $0x6e27de73 // fmul v19.4s, v19.4s, v7.4s
	WORD $0x4f8d1263 // fmla v3.4s, v19.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	FMOVD 8(R2), F13
	ADD  $64, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21da94 // scvtf v20.4s, v20.4s
	WORD $0x6e24de94 // fmul v20.4s, v20.4s, v4.4s
	WORD $0x4f8d1280 // fmla v0.4s, v20.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21dab5 // scvtf v21.4s, v21.4s
	WORD $0x6e25deb5 // fmul v21.4s, v21.4s, v5.4s
	WORD $0x4f8d12a1 // fmla v1.4s, v21.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21dad6 // scvtf v22.4s, v22.4s
	WORD $0x6e26ded6 // fmul v22.4s, v22.4s, v6.4s
	WORD $0x4f8d12c2 // fmla v2.4s, v22.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21daf7 // scvtf v23.4s, v23.4s
	WORD $0x6e27def7 // fmul v23.4s, v23.4s, v7.4s
	WORD $0x4f8d12e3 // fmla v3.4s, v23.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	FMOVD 16(R2), F13
	ADD  $128, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21db18 // scvtf v24.4s, v24.4s
	WORD $0x6e24df18 // fmul v24.4s, v24.4s, v4.4s
	WORD $0x4f8d1300 // fmla v0.4s, v24.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21db39 // scvtf v25.4s, v25.4s
	WORD $0x6e25df39 // fmul v25.4s, v25.4s, v5.4s
	WORD $0x4f8d1321 // fmla v1.4s, v25.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21db5a // scvtf v26.4s, v26.4s
	WORD $0x6e26df5a // fmul v26.4s, v26.4s, v6.4s
	WORD $0x4f8d1342 // fmla v2.4s, v26.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21db7b // scvtf v27.4s, v27.4s
	WORD $0x6e27df7b // fmul v27.4s, v27.4s, v7.4s
	WORD $0x4f8d1363 // fmla v3.4s, v27.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	FMOVD 24(R2), F13
	ADD  $192, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21db9c // scvtf v28.4s, v28.4s
	WORD $0x6e24df9c // fmul v28.4s, v28.4s, v4.4s
	WORD $0x4f8d1380 // fmla v0.4s, v28.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21dbbd // scvtf v29.4s, v29.4s
	WORD $0x6e25dfbd // fmul v29.4s, v29.4s, v5.4s
	WORD $0x4f8d13a1 // fmla v1.4s, v29.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21dbde // scvtf v30.4s, v30.4s
	WORD $0x6e26dfde // fmul v30.4s, v30.4s, v6.4s
	WORD $0x4f8d13c2 // fmla v2.4s, v30.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21dbff // scvtf v31.4s, v31.4s
	WORD $0x6e27dfff // fmul v31.4s, v31.4s, v7.4s
	WORD $0x4f8d13e3 // fmla v3.4s, v31.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	ADD  $128, R1
	ADD  $32, R2
	MOVD R6, R3
	SUBS $1, R4
	BNE  block
	RET

// func sdotBlock1x16(y *float32, a *int8, f *float32, w *byte, blocks, planes, apart int)
//
// 1 row of a times 16 outputs.
TEXT ·sdotBlock1x16(SB), NOSPLIT, $0-56
	MOVD y+0(FP), R0
	MOVD a+8(FP), R1
	MOVD f+16(FP), R2
	MOVD w+24(FP), R3
	MOVD blocks+32(FP), R4
	MOVD planes+40(FP), R5
	MOVD apart+48(FP), R8
	LSL  $3, R8, R9 // bytes between two blocks of f
	LSL  $5, R8, R8 // and of a
	VMOVI $15, V8.B16

block:
	ADD $64, R3, R6 // the planes
	MOVD R5, R7
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

plane:
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16
	VEOR V24.B16, V24.B16, V24.B16
	VEOR V25.B16, V25.B16, V25.B16
	VEOR V26.B16, V26.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16
	VEOR V30.B16, V30.B16, V30.B16
	VEOR V31.B16, V31.B16, V31.B16
	FMOVQ 0(R1), F0
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4f80e090 // sdot v16.4s, v4.16b, v0.4b[0]
	WORD $0x4f80e0b1 // sdot v17.4s, v5.16b, v0.4b[0]
	WORD $0x4f80e0d2 // sdot v18.4s, v6.16b, v0.4b[0]
	WORD $0x4f80e0f3 // sdot v19.4s, v7.16b, v0.4b[0]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4fa0e094 // sdot v20.4s, v4.16b, v0.4b[1]
	WORD $0x4fa0e0b5 // sdot v21.4s, v5.16b, v0.4b[1]
	WORD $0x4fa0e0d6 // sdot v22.4s, v6.16b, v0.4b[1]
	WORD $0x4fa0e0f7 // sdot v23.4s, v7.16b, v0.4b[1]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4f80e898 // sdot v24.4s, v4.16b, v0.4b[2]
	WORD $0x4f80e8b9 // sdot v25.4s, v5.16b, v0.4b[2]
	WORD $0x4f80e8da // sdot v26.4s, v6.16b, v0.4b[2]
	WORD $0x4f80e8fb // sdot v27.4s, v7.16b, v0.4b[2]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4fa0e89c // sdot v28.4s, v4.16b, v0.4b[3]
	WORD $0x4fa0e8bd // sdot v29.4s, v5.16b, v0.4b[3]
	WORD $0x4fa0e8de // sdot v30.4s, v6.16b, v0.4b[3]
	WORD $0x4fa0e8ff // sdot v31.4s, v7.16b, v0.4b[3]
	FMOVQ 16(R1), F0
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4f80e090 // sdot v16.4s, v4.16b, v0.4b[0]
	WORD $0x4f80e0b1 // sdot v17.4s, v5.16b, v0.4b[0]
	WORD $0x4f80e0d2 // sdot v18.4s, v6.16b, v0.4b[0]
	WORD $0x4f80e0f3 // sdot v19.4s, v7.16b, v0.4b[0]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4fa0e094 // sdot v20.4s, v4.16b, v0.4b[1]
	WORD $0x4fa0e0b5 // sdot v21.4s, v5.16b, v0.4b[1]
	WORD $0x4fa0e0d6 // sdot v22.4s, v6.16b, v0.4b[1]
	WORD $0x4fa0e0f7 // sdot v23.4s, v7.16b, v0.4b[1]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4f80e898 // sdot v24.4s, v4.16b, v0.4b[2]
	WORD $0x4f80e8b9 // sdot v25.4s, v5.16b, v0.4b[2]
	WORD $0x4f80e8da // sdot v26.4s, v6.16b, v0.4b[2]
	WORD $0x4f80e8fb // sdot v27.4s, v7.16b, v0.4b[2]
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4fa0e89c // sdot v28.4s, v4.16b, v0.4b[3]
	WORD $0x4fa0e8bd // sdot v29.4s, v5.16b, v0.4b[3]
	WORD $0x4fa0e8de // sdot v30.4s, v6.16b, v0.4b[3]
	WORD $0x4fa0e8ff // sdot v31.4s, v7.16b, v0.4b[3]
	VADD V20.S4, V16.S4, V16.S4
	VADD V28.S4, V24.S4, V24.S4
	VADD V24.S4, V16.S4, V16.S4
	VADD V21.S4, V17.S4, V17.S4
	VADD V29.S4, V25.S4, V25.S4
	VADD V25.S4, V17.S4, V17.S4
	VADD V22.S4, V18.S4, V18.S4
	VADD V30.S4, V26.S4, V26.S4
	VADD V26.S4, V18.S4, V18.S4
	VADD V23.S4, V19.S4, V19.S4
	VADD V31.S4, V27.S4, V27.S4
	VADD V27.S4, V19.S4, V19.S4
	SUBS $1, R7
	BEQ  done
	VSHL $4, V16.S4, V16.S4
	VSHL $4, V17.S4, V17.S4
	VSHL $4, V18.S4, V18.S4
	VSHL $4, V19.S4, V19.S4
	B    plane

done:
	VLD1 (R3), [V9.B16, V10.B16, V11.B16, V12.B16] // scales and smallest values
	WORD $0x0e217924 // fcvtl v4.4s, v9.4h
	WORD $0x4e217925 // fcvtl2 v5.4s, v9.8h
	WORD $0x0e217946 // fcvtl v6.4s, v10.4h
	WORD $0x4e217947 // fcvtl2 v7.4s, v10.8h
	WORD $0x0e217969 // fcvtl v9.4s, v11.4h
	WORD $0x4e21796a // fcvtl2 v10.4s, v11.8h
	WORD $0x0e21798b // fcvtl v11.4s, v12.4h
	WORD $0x4e21798c // fcvtl2 v12.4s, v12.8h
	FMOVD 0(R2), F13
	ADD  $0, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21da10 // scvtf v16.4s, v16.4s
	WORD $0x6e24de10 // fmul v16.4s, v16.4s, v4.4s
	WORD $0x4f8d1200 // fmla v0.4s, v16.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21da31 // scvtf v17.4s, v17.4s
	WORD $0x6e25de31 // fmul v17.4s, v17.4s, v5.4s
	WORD $0x4f8d1221 // fmla v1.4s, v17.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21da52 // scvtf v18.4s, v18.4s
	WORD $0x6e26de52 // fmul v18.4s, v18.4s, v6.4s
	WORD $0x4f8d1242 // fmla v2.4s, v18.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21da73 // scvtf v19.4s, v19.4s
	WORD $0x6e27de73 // fmul v19.4s, v19.4s, v7.4s
	WORD $0x4f8d1263 // fmla v3.4s, v19.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	ADD  R8, R1
	ADD  R9, R2
	MOVD R6, R3
	SUBS $1, R4
	BNE  block
	RET

// func wideBlock4x16(y *float32, a *int8, f *float32, w *byte, blocks, planes int)
//
// 4 rows of a times 16 outputs for processors without SDOT.
TEXT ·wideBlock4x16(SB), NOSPLIT, $0-48
	MOVD y+0(FP), R0
	MOVD a+8(FP), R1
	MOVD f+16(FP), R2
	MOVD w+24(FP), R3
	MOVD blocks+32(FP), R4
	MOVD planes+40(FP), R5
	VMOVI $15, V8.B16

block:
	ADD $64, R3, R6 // the planes
	MOVD R5, R7
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16
	VEOR V20.B16, V20.B16, V20.B16
	VEOR V21.B16, V21.B16, V21.B16
	VEOR V22.B16, V22.B16, V22.B16
	VEOR V23.B16, V23.B16, V23.B16
	VEOR V24.B16, V24.B16, V24.B16
	VEOR V25.B16, V25.B16, V25.B16
	VEOR V26.B16, V26.B16, V26.B16
	VEOR V27.B16, V27.B16, V27.B16
	VEOR V28.B16, V28.B16, V28.B16
	VEOR V29.B16, V29.B16, V29.B16
	VEOR V30.B16, V30.B16, V30.B16
	VEOR V31.B16, V31.B16, V31.B16

plane:
	FMOVQ 0(R1), F0
	FMOVQ 32(R1), F1
	FMOVQ 64(R1), F2
	FMOVQ 96(R1), F3
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e040409 // dup v9.4s, v0.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	WORD $0x4e040429 // dup v9.4s, v1.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606954 // sadalp v20.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606955 // sadalp v21.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606956 // sadalp v22.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606957 // sadalp v23.4s, v10.8h
	WORD $0x4e040449 // dup v9.4s, v2.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606958 // sadalp v24.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606959 // sadalp v25.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695a // sadalp v26.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695b // sadalp v27.4s, v10.8h
	WORD $0x4e040469 // dup v9.4s, v3.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695c // sadalp v28.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695d // sadalp v29.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695e // sadalp v30.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695f // sadalp v31.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e0c0409 // dup v9.4s, v0.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	WORD $0x4e0c0429 // dup v9.4s, v1.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606954 // sadalp v20.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606955 // sadalp v21.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606956 // sadalp v22.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606957 // sadalp v23.4s, v10.8h
	WORD $0x4e0c0449 // dup v9.4s, v2.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606958 // sadalp v24.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606959 // sadalp v25.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695a // sadalp v26.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695b // sadalp v27.4s, v10.8h
	WORD $0x4e0c0469 // dup v9.4s, v3.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695c // sadalp v28.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695d // sadalp v29.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695e // sadalp v30.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695f // sadalp v31.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e140409 // dup v9.4s, v0.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	WORD $0x4e140429 // dup v9.4s, v1.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606954 // sadalp v20.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606955 // sadalp v21.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606956 // sadalp v22.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606957 // sadalp v23.4s, v10.8h
	WORD $0x4e140449 // dup v9.4s, v2.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606958 // sadalp v24.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606959 // sadalp v25.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695a // sadalp v26.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695b // sadalp v27.4s, v10.8h
	WORD $0x4e140469 // dup v9.4s, v3.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695c // sadalp v28.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695d // sadalp v29.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695e // sadalp v30.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695f // sadalp v31.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e1c0409 // dup v9.4s, v0.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	WORD $0x4e1c0429 // dup v9.4s, v1.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606954 // sadalp v20.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606955 // sadalp v21.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606956 // sadalp v22.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606957 // sadalp v23.4s, v10.8h
	WORD $0x4e1c0449 // dup v9.4s, v2.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606958 // sadalp v24.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606959 // sadalp v25.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695a // sadalp v26.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695b // sadalp v27.4s, v10.8h
	WORD $0x4e1c0469 // dup v9.4s, v3.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695c // sadalp v28.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695d // sadalp v29.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695e // sadalp v30.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695f // sadalp v31.4s, v10.8h
	FMOVQ 16(R1), F0
	FMOVQ 48(R1), F1
	FMOVQ 80(R1), F2
	FMOVQ 112(R1), F3
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e040409 // dup v9.4s, v0.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	WORD $0x4e040429 // dup v9.4s, v1.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606954 // sadalp v20.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606955 // sadalp v21.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606956 // sadalp v22.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606957 // sadalp v23.4s, v10.8h
	WORD $0x4e040449 // dup v9.4s, v2.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606958 // sadalp v24.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606959 // sadalp v25.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695a // sadalp v26.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695b // sadalp v27.4s, v10.8h
	WORD $0x4e040469 // dup v9.4s, v3.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695c // sadalp v28.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695d // sadalp v29.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695e // sadalp v30.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695f // sadalp v31.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e0c0409 // dup v9.4s, v0.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	WORD $0x4e0c0429 // dup v9.4s, v1.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606954 // sadalp v20.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606955 // sadalp v21.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606956 // sadalp v22.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606957 // sadalp v23.4s, v10.8h
	WORD $0x4e0c0449 // dup v9.4s, v2.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606958 // sadalp v24.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606959 // sadalp v25.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695a // sadalp v26.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695b // sadalp v27.4s, v10.8h
	WORD $0x4e0c0469 // dup v9.4s, v3.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695c // sadalp v28.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695d // sadalp v29.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695e // sadalp v30.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695f // sadalp v31.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e140409 // dup v9.4s, v0.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	WORD $0x4e140429 // dup v9.4s, v1.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606954 // sadalp v20.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606955 // sadalp v21.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606956 // sadalp v22.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606957 // sadalp v23.4s, v10.8h
	WORD $0x4e140449 // dup v9.4s, v2.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606958 // sadalp v24.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606959 // sadalp v25.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695a // sadalp v26.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695b // sadalp v27.4s, v10.8h
	WORD $0x4e140469 // dup v9.4s, v3.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695c // sadalp v28.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695d // sadalp v29.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695e // sadalp v30.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695f // sadalp v31.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e1c0409 // dup v9.4s, v0.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	WORD $0x4e1c0429 // dup v9.4s, v1.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606954 // sadalp v20.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606955 // sadalp v21.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606956 // sadalp v22.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606957 // sadalp v23.4s, v10.8h
	WORD $0x4e1c0449 // dup v9.4s, v2.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606958 // sadalp v24.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606959 // sadalp v25.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695a // sadalp v26.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695b // sadalp v27.4s, v10.8h
	WORD $0x4e1c0469 // dup v9.4s, v3.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695c // sadalp v28.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695d // sadalp v29.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695e // sadalp v30.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e60695f // sadalp v31.4s, v10.8h
	SUBS $1, R7
	BEQ  done
	VSHL $4, V16.S4, V16.S4
	VSHL $4, V17.S4, V17.S4
	VSHL $4, V18.S4, V18.S4
	VSHL $4, V19.S4, V19.S4
	VSHL $4, V20.S4, V20.S4
	VSHL $4, V21.S4, V21.S4
	VSHL $4, V22.S4, V22.S4
	VSHL $4, V23.S4, V23.S4
	VSHL $4, V24.S4, V24.S4
	VSHL $4, V25.S4, V25.S4
	VSHL $4, V26.S4, V26.S4
	VSHL $4, V27.S4, V27.S4
	VSHL $4, V28.S4, V28.S4
	VSHL $4, V29.S4, V29.S4
	VSHL $4, V30.S4, V30.S4
	VSHL $4, V31.S4, V31.S4
	B    plane

done:
	VLD1 (R3), [V9.B16, V10.B16, V11.B16, V12.B16] // scales and smallest values
	WORD $0x0e217924 // fcvtl v4.4s, v9.4h
	WORD $0x4e217925 // fcvtl2 v5.4s, v9.8h
	WORD $0x0e217946 // fcvtl v6.4s, v10.4h
	WORD $0x4e217947 // fcvtl2 v7.4s, v10.8h
	WORD $0x0e217969 // fcvtl v9.4s, v11.4h
	WORD $0x4e21796a // fcvtl2 v10.4s, v11.8h
	WORD $0x0e21798b // fcvtl v11.4s, v12.4h
	WORD $0x4e21798c // fcvtl2 v12.4s, v12.8h
	FMOVD 0(R2), F13
	ADD  $0, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21da10 // scvtf v16.4s, v16.4s
	WORD $0x6e24de10 // fmul v16.4s, v16.4s, v4.4s
	WORD $0x4f8d1200 // fmla v0.4s, v16.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21da31 // scvtf v17.4s, v17.4s
	WORD $0x6e25de31 // fmul v17.4s, v17.4s, v5.4s
	WORD $0x4f8d1221 // fmla v1.4s, v17.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21da52 // scvtf v18.4s, v18.4s
	WORD $0x6e26de52 // fmul v18.4s, v18.4s, v6.4s
	WORD $0x4f8d1242 // fmla v2.4s, v18.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21da73 // scvtf v19.4s, v19.4s
	WORD $0x6e27de73 // fmul v19.4s, v19.4s, v7.4s
	WORD $0x4f8d1263 // fmla v3.4s, v19.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	FMOVD 8(R2), F13
	ADD  $64, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21da94 // scvtf v20.4s, v20.4s
	WORD $0x6e24de94 // fmul v20.4s, v20.4s, v4.4s
	WORD $0x4f8d1280 // fmla v0.4s, v20.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21dab5 // scvtf v21.4s, v21.4s
	WORD $0x6e25deb5 // fmul v21.4s, v21.4s, v5.4s
	WORD $0x4f8d12a1 // fmla v1.4s, v21.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21dad6 // scvtf v22.4s, v22.4s
	WORD $0x6e26ded6 // fmul v22.4s, v22.4s, v6.4s
	WORD $0x4f8d12c2 // fmla v2.4s, v22.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21daf7 // scvtf v23.4s, v23.4s
	WORD $0x6e27def7 // fmul v23.4s, v23.4s, v7.4s
	WORD $0x4f8d12e3 // fmla v3.4s, v23.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	FMOVD 16(R2), F13
	ADD  $128, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21db18 // scvtf v24.4s, v24.4s
	WORD $0x6e24df18 // fmul v24.4s, v24.4s, v4.4s
	WORD $0x4f8d1300 // fmla v0.4s, v24.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21db39 // scvtf v25.4s, v25.4s
	WORD $0x6e25df39 // fmul v25.4s, v25.4s, v5.4s
	WORD $0x4f8d1321 // fmla v1.4s, v25.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21db5a // scvtf v26.4s, v26.4s
	WORD $0x6e26df5a // fmul v26.4s, v26.4s, v6.4s
	WORD $0x4f8d1342 // fmla v2.4s, v26.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21db7b // scvtf v27.4s, v27.4s
	WORD $0x6e27df7b // fmul v27.4s, v27.4s, v7.4s
	WORD $0x4f8d1363 // fmla v3.4s, v27.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	FMOVD 24(R2), F13
	ADD  $192, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21db9c // scvtf v28.4s, v28.4s
	WORD $0x6e24df9c // fmul v28.4s, v28.4s, v4.4s
	WORD $0x4f8d1380 // fmla v0.4s, v28.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21dbbd // scvtf v29.4s, v29.4s
	WORD $0x6e25dfbd // fmul v29.4s, v29.4s, v5.4s
	WORD $0x4f8d13a1 // fmla v1.4s, v29.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21dbde // scvtf v30.4s, v30.4s
	WORD $0x6e26dfde // fmul v30.4s, v30.4s, v6.4s
	WORD $0x4f8d13c2 // fmla v2.4s, v30.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21dbff // scvtf v31.4s, v31.4s
	WORD $0x6e27dfff // fmul v31.4s, v31.4s, v7.4s
	WORD $0x4f8d13e3 // fmla v3.4s, v31.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	ADD  $128, R1
	ADD  $32, R2
	MOVD R6, R3
	SUBS $1, R4
	BNE  block
	RET

// func wideBlock1x16(y *float32, a *int8, f *float32, w *byte, blocks, planes, apart int)
//
// 1 row of a times 16 outputs for processors without SDOT.
TEXT ·wideBlock1x16(SB), NOSPLIT, $0-56
	MOVD y+0(FP), R0
	MOVD a+8(FP), R1
	MOVD f+16(FP), R2
	MOVD w+24(FP), R3
	MOVD blocks+32(FP), R4
	MOVD planes+40(FP), R5
	MOVD apart+48(FP), R8
	LSL  $3, R8, R9 // bytes between two blocks of f
	LSL  $5, R8, R8 // and of a
	VMOVI $15, V8.B16

block:
	ADD $64, R3, R6 // the planes
	MOVD R5, R7
	VEOR V16.B16, V16.B16, V16.B16
	VEOR V17.B16, V17.B16, V17.B16
	VEOR V18.B16, V18.B16, V18.B16
	VEOR V19.B16, V19.B16, V19.B16

plane:
	FMOVQ 0(R1), F0
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e040409 // dup v9.4s, v0.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e0c0409 // dup v9.4s, v0.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e140409 // dup v9.4s, v0.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e1c0409 // dup v9.4s, v0.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	FMOVQ 16(R1), F0
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e040409 // dup v9.4s, v0.s[0]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e0c0409 // dup v9.4s, v0.s[1]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e140409 // dup v9.4s, v0.s[2]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	VLD1.P 32(R6), [V6.B16, V7.B16]
	VAND V8.B16, V6.B16, V4.B16
	VAND V8.B16, V7.B16, V5.B16
	VUSHR $4, V6.B16, V6.B16
	VUSHR $4, V7.B16, V7.B16
	WORD $0x4e1c0409 // dup v9.4s, v0.s[3]
	WORD $0x0e29c08a // smull v10.8h, v4.8b, v9.8b
	WORD $0x4e29c08b // smull2 v11.8h, v4.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606950 // sadalp v16.4s, v10.8h
	WORD $0x0e29c0aa // smull v10.8h, v5.8b, v9.8b
	WORD $0x4e29c0ab // smull2 v11.8h, v5.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606951 // sadalp v17.4s, v10.8h
	WORD $0x0e29c0ca // smull v10.8h, v6.8b, v9.8b
	WORD $0x4e29c0cb // smull2 v11.8h, v6.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606952 // sadalp v18.4s, v10.8h
	WORD $0x0e29c0ea // smull v10.8h, v7.8b, v9.8b
	WORD $0x4e29c0eb // smull2 v11.8h, v7.16b, v9.16b
	WORD $0x4e6bbd4a // addp v10.8h, v10.8h, v11.8h
	WORD $0x4e606953 // sadalp v19.4s, v10.8h
	SUBS $1, R7
	BEQ  done
	VSHL $4, V16.S4, V16.S4
	VSHL $4, V17.S4, V17.S4
	VSHL $4, V18.S4, V18.S4
	VSHL $4, V19.S4, V19.S4
	B    plane

done:
	VLD1 (R3), [V9.B16, V10.B16, V11.B16, V12.B16] // scales and smallest values
	WORD $0x0e217924 // fcvtl v4.4s, v9.4h
	WORD $0x4e217925 // fcvtl2 v5.4s, v9.8h
	WORD $0x0e217946 // fcvtl v6.4s, v10.4h
	WORD $0x4e217947 // fcvtl2 v7.4s, v10.8h
	WORD $0x0e217969 // fcvtl v9.4s, v11.4h
	WORD $0x4e21796a // fcvtl2 v10.4s, v11.8h
	WORD $0x0e21798b // fcvtl v11.4s, v12.4h
	WORD $0x4e21798c // fcvtl2 v12.4s, v12.8h
	FMOVD 0(R2), F13
	ADD  $0, R0, R10
	VLD1 (R10), [V0.S4, V1.S4, V2.S4, V3.S4]
	WORD $0x4e21da10 // scvtf v16.4s, v16.4s
	WORD $0x6e24de10 // fmul v16.4s, v16.4s, v4.4s
	WORD $0x4f8d1200 // fmla v0.4s, v16.4s, v13.s[0]
	WORD $0x4fad1120 // fmla v0.4s, v9.4s, v13.s[1]
	WORD $0x4e21da31 // scvtf v17.4s, v17.4s
	WORD $0x6e25de31 // fmul v17.4s, v17.4s, v5.4s
	WORD $0x4f8d1221 // fmla v1.4s, v17.4s, v13.s[0]
	WORD $0x4fad1141 // fmla v1.4s, v10.4s, v13.s[1]
	WORD $0x4e21da52 // scvtf v18.4s, v18.4s
	WORD $0x6e26de52 // fmul v18.4s, v18.4s, v6.4s
	WORD $0x4f8d1242 // fmla v2.4s, v18.4s, v13.s[0]
	WORD $0x4fad1162 // fmla v2.4s, v11.4s, v13.s[1]
	WORD $0x4e21da73 // scvtf v19.4s, v19.4s
	WORD $0x6e27de73 // fmul v19.4s, v19.4s, v7.4s
	WORD $0x4f8d1263 // fmla v3.4s, v19.4s, v13.s[0]
	WORD $0x4fad1183 // fmla v3.4s, v12.4s, v13.s[1]
	VST1 [V0.S4, V1.S4, V2.S4, V3.S4], (R10)
	ADD  R8, R1
	ADD  R9, R2
	MOVD R6, R3
	SUBS $1, R4
	BNE  block
	RET

// func round32(a *int8, f, x *float32, blocks, apart int, unit float32)
//
// Rounds blocks of 32 values, see roundBlock. The results are apart blocks away from each
// other.
TEXT ·round32(SB), NOSPLIT, $0-44
	MOVD  a+0(FP), R0
	MOVD  f+8(FP), R1
	MOVD  x+16(FP), R2
	MOVD  blocks+24(FP), R3
	MOVD  apart+32(FP), R4
	FMOVS unit+40(FP), F28
	LSL   $5, R4, R5
	LSL   $3, R4, R6
	FMOVS $127.0, F29
	FMOVS $1.0, F30
	MOVW  $0x0da24260, R7 // 1e-30
	FMOVS R7, F31

loop:
	VLD1.P 64(R2), [V0.S4, V1.S4, V2.S4, V3.S4]
	VLD1.P 64(R2), [V4.S4, V5.S4, V6.S4, V7.S4]
	WORD $0x4ea0f810 // fabs v16.4s, v0.4s
	WORD $0x4ea0f831 // fabs v17.4s, v1.4s
	WORD $0x4ea0f852 // fabs v18.4s, v2.4s
	WORD $0x4ea0f873 // fabs v19.4s, v3.4s
	WORD $0x4ea0f894 // fabs v20.4s, v4.4s
	WORD $0x4ea0f8b5 // fabs v21.4s, v5.4s
	WORD $0x4ea0f8d6 // fabs v22.4s, v6.4s
	WORD $0x4ea0f8f7 // fabs v23.4s, v7.4s
	WORD $0x4e34f610 // fmax v16.4s, v16.4s, v20.4s
	WORD $0x4e35f631 // fmax v17.4s, v17.4s, v21.4s
	WORD $0x4e36f652 // fmax v18.4s, v18.4s, v22.4s
	WORD $0x4e37f673 // fmax v19.4s, v19.4s, v23.4s
	WORD $0x4e31f610 // fmax v16.4s, v16.4s, v17.4s
	WORD $0x4e33f652 // fmax v18.4s, v18.4s, v19.4s
	WORD $0x4e32f610 // fmax v16.4s, v16.4s, v18.4s
	WORD $0x6e30fa10 // fmaxv s16, v16.4s
	WORD $0x4ea0d411 // fsub v17.4s, v0.4s, v0.4s
	WORD $0x4ea1d432 // fsub v18.4s, v1.4s, v1.4s
	WORD $0x4ea2d453 // fsub v19.4s, v2.4s, v2.4s
	WORD $0x4ea3d474 // fsub v20.4s, v3.4s, v3.4s
	WORD $0x4ea4d495 // fsub v21.4s, v4.4s, v4.4s
	WORD $0x4ea5d4b6 // fsub v22.4s, v5.4s, v5.4s
	WORD $0x4ea6d4d7 // fsub v23.4s, v6.4s, v6.4s
	WORD $0x4ea7d4f8 // fsub v24.4s, v7.4s, v7.4s
	WORD $0x4e32d631 // fadd v17.4s, v17.4s, v18.4s
	WORD $0x4e34d673 // fadd v19.4s, v19.4s, v20.4s
	WORD $0x4e36d6b5 // fadd v21.4s, v21.4s, v22.4s
	WORD $0x4e38d6f7 // fadd v23.4s, v23.4s, v24.4s
	WORD $0x4e33d631 // fadd v17.4s, v17.4s, v19.4s
	WORD $0x4e37d6b5 // fadd v21.4s, v21.4s, v23.4s
	WORD $0x4e35d631 // fadd v17.4s, v17.4s, v21.4s
	WORD $0x6e31d631 // faddp v17.4s, v17.4s, v17.4s
	WORD $0x6e31d631 // faddp v17.4s, v17.4s, v17.4s
	FCMPS F31, F16
	BLT   zeros
	FDIVS F29, F16, F18 // the scale
	FDIVS F18, F30, F19
	WORD $0x4f939000 // fmul v0.4s, v0.4s, v19.s[0]
	WORD $0x4f939021 // fmul v1.4s, v1.4s, v19.s[0]
	WORD $0x4f939042 // fmul v2.4s, v2.4s, v19.s[0]
	WORD $0x4f939063 // fmul v3.4s, v3.4s, v19.s[0]
	WORD $0x4f939084 // fmul v4.4s, v4.4s, v19.s[0]
	WORD $0x4f9390a5 // fmul v5.4s, v5.4s, v19.s[0]
	WORD $0x4f9390c6 // fmul v6.4s, v6.4s, v19.s[0]
	WORD $0x4f9390e7 // fmul v7.4s, v7.4s, v19.s[0]
	WORD $0x4e21a800 // fcvtns v0.4s, v0.4s
	WORD $0x4e21a821 // fcvtns v1.4s, v1.4s
	WORD $0x4e21a842 // fcvtns v2.4s, v2.4s
	WORD $0x4e21a863 // fcvtns v3.4s, v3.4s
	WORD $0x4e21a884 // fcvtns v4.4s, v4.4s
	WORD $0x4e21a8a5 // fcvtns v5.4s, v5.4s
	WORD $0x4e21a8c6 // fcvtns v6.4s, v6.4s
	WORD $0x4e21a8e7 // fcvtns v7.4s, v7.4s
	WORD $0x0e614800 // sqxtn v0.4h, v0.4s
	WORD $0x4e614820 // sqxtn2 v0.8h, v1.4s
	WORD $0x0e614842 // sqxtn v2.4h, v2.4s
	WORD $0x4e614862 // sqxtn2 v2.8h, v3.4s
	WORD $0x0e614884 // sqxtn v4.4h, v4.4s
	WORD $0x4e6148a4 // sqxtn2 v4.8h, v5.4s
	WORD $0x0e6148c6 // sqxtn v6.4h, v6.4s
	WORD $0x4e6148e6 // sqxtn2 v6.8h, v7.4s
	WORD $0x0e214800 // sqxtn v0.8b, v0.8h
	WORD $0x4e214840 // sqxtn2 v0.16b, v2.8h
	WORD $0x0e214884 // sqxtn v4.8b, v4.8h
	WORD $0x4e2148c4 // sqxtn2 v4.16b, v6.8h
	WORD $0x4e303801 // saddlv h1, v0.16b
	WORD $0x4e303885 // saddlv h5, v4.16b
	VMOV  V1.H[0], R8
	VMOV  V5.H[0], R9
	ADD   R9, R8
	SXTH  R8, R8
	SCVTFWS R8, F5
	FMULS F28, F18, F18
	B     store

zeros:
	VEOR  V0.B16, V0.B16, V0.B16
	VEOR  V4.B16, V4.B16, V4.B16
	VEOR  V5.B16, V5.B16, V5.B16
	VEOR  V18.B16, V18.B16, V18.B16

store:
	FMOVQ F0, (R0)
	FMOVQ F4, 16(R0)
	FADDS F17, F18, F18
	FMULS F18, F5, F5
	FMOVS F18, (R1)
	FMOVS F5, 4(R1)
	ADD   R5, R0
	ADD   R6, R1
	SUBS  $1, R3
	BNE   loop
	RET
