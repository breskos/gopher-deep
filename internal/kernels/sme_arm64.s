//go:build !purego

#include "textflag.h"

// Instructions of the Scalable Matrix Extension, which the Go assembler does not know.
#define SMSTART WORD $0xd503477f
#define SMSTOP WORD $0xd503467f
#define ZERO_ZA WORD $0xc00800ff
#define PTRUE_P0_S WORD $0x2598e3e0
// whilelt pD.s, xN, xM
#define WHILELT(d, n, m) WORD $(0x25a01400 | ((m)<<16) | ((n)<<5) | (d))
// ld1w {zT.s}, pG/z, [xN, #I, mul vl] and st1w
#define LD1W(t, g, n, i) WORD $(0xa540a000 | ((i)<<16) | ((g)<<10) | ((n)<<5) | (t))
#define ST1W(t, g, n, i) WORD $(0xe540e000 | ((i)<<16) | ((g)<<10) | ((n)<<5) | (t))
// fmopa zaT.s, p0/m, p0/m, zN.s, zM.s
#define FMOPA(t, n, m) WORD $(0x80800000 | ((m)<<16) | ((n)<<5) | (t))
// mov zD.s, p0/m, zaTh.s[w12, 0]
#define MOVA(d, t) WORD $(0xc0820000 | ((t)<<7) | (d))
// fadd zD.s, zN.s, zM.s
#define FADD(d, n, m) WORD $(0x65800000 | ((m)<<16) | ((n)<<5) | (d))

// func smeTile(c *float32, cs int, a *float32, b *float32, bs int, k, rows, cols int)
//
// c[rows×cols] += aᵀ·b for up to 16 rows and 64 columns, where a holds k columns of 16
// values one after the other and b has k rows with the stride bs. The products are added
// up from zero with one rounding each, in the order of k, and the sum is then added to c,
// exactly like tile4x16. Columns of b beyond cols are not read.
TEXT ·smeTile(SB), NOSPLIT, $0-64
	MOVD c+0(FP), R0
	MOVD cs+8(FP), R1
	MOVD a+16(FP), R4
	MOVD b+24(FP), R3
	MOVD bs+32(FP), R8
	MOVD k+40(FP), R9
	MOVD rows+48(FP), R2
	MOVD cols+56(FP), R6
	LSL  $2, R1
	LSL  $2, R8
	SMSTART
	PTRUE_P0_S
	MOVD $0, R5
	WHILELT(1, 5, 6)
	MOVD $16, R5
	WHILELT(2, 5, 6)
	MOVD $32, R5
	WHILELT(3, 5, 6)
	MOVD $48, R5
	WHILELT(4, 5, 6)
	ZERO_ZA

	// Four steps of k at a time, so that loads and products overlap. R3, R11, R14 and
	// R15 point to four rows of b.
	ADD R8, R3, R11
	ADD R8, R11, R14
	ADD R8, R14, R15
	LSL $2, R8, R13
	CMP $4, R9
	BLT one

four:
	LD1W(16, 0, 4, 0)
	LD1W(17, 0, 4, 1)
	LD1W(18, 0, 4, 2)
	LD1W(19, 0, 4, 3)
	LD1W(0, 1, 3, 0)
	LD1W(1, 2, 3, 1)
	LD1W(2, 3, 3, 2)
	LD1W(3, 4, 3, 3)
	LD1W(4, 1, 11, 0)
	LD1W(5, 2, 11, 1)
	LD1W(6, 3, 11, 2)
	LD1W(7, 4, 11, 3)
	LD1W(8, 1, 14, 0)
	LD1W(9, 2, 14, 1)
	LD1W(10, 3, 14, 2)
	LD1W(11, 4, 14, 3)
	LD1W(12, 1, 15, 0)
	LD1W(13, 2, 15, 1)
	LD1W(14, 3, 15, 2)
	LD1W(15, 4, 15, 3)
	FMOPA(0, 16, 0)
	FMOPA(1, 16, 1)
	FMOPA(2, 16, 2)
	FMOPA(3, 16, 3)
	FMOPA(0, 17, 4)
	FMOPA(1, 17, 5)
	FMOPA(2, 17, 6)
	FMOPA(3, 17, 7)
	FMOPA(0, 18, 8)
	FMOPA(1, 18, 9)
	FMOPA(2, 18, 10)
	FMOPA(3, 18, 11)
	FMOPA(0, 19, 12)
	FMOPA(1, 19, 13)
	FMOPA(2, 19, 14)
	FMOPA(3, 19, 15)
	ADD $256, R4
	ADD R13, R3
	ADD R13, R11
	ADD R13, R14
	ADD R13, R15
	SUB $4, R9
	CMP $4, R9
	BGE four

one:
	CBZ R9, add
	LD1W(16, 0, 4, 0)
	LD1W(0, 1, 3, 0)
	LD1W(1, 2, 3, 1)
	LD1W(2, 3, 3, 2)
	LD1W(3, 4, 3, 3)
	FMOPA(0, 16, 0)
	FMOPA(1, 16, 1)
	FMOPA(2, 16, 2)
	FMOPA(3, 16, 3)
	ADD $64, R4
	ADD R8, R3
	SUB $1, R9
	B   one

	// c += the sums, row by row.
add:
	MOVD R0, R10
	MOVD $0, R12

row:
	CMP  R2, R12
	BGE  done
	MOVA(0, 0)
	LD1W(1, 1, 10, 0)
	FADD(0, 0, 1)
	ST1W(0, 1, 10, 0)
	MOVA(0, 1)
	LD1W(1, 2, 10, 1)
	FADD(0, 0, 1)
	ST1W(0, 2, 10, 1)
	MOVA(0, 2)
	LD1W(1, 3, 10, 2)
	FADD(0, 0, 1)
	ST1W(0, 3, 10, 2)
	MOVA(0, 3)
	LD1W(1, 4, 10, 3)
	FADD(0, 0, 1)
	ST1W(0, 4, 10, 3)
	ADD  R1, R10
	ADD  $1, R12
	B    row

done:
	SMSTOP
	RET
