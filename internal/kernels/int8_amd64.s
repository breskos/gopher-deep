//go:build !purego

#include "textflag.h"

// Products of 7-bit and 8-bit integers with AVX2, see int8.go.

// func dot4x16(c *int32, a *uint8, as int, b *int8, k int)
//
// 4 rows of a times 16 columns of b. The sum of two products always fits in 16 bits.
TEXT ·dot4x16(SB), NOSPLIT, $0-40
	MOVQ c+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ as+16(FP), DX
	MOVQ b+24(FP), BX
	MOVQ k+32(FP), CX
	LEAQ (SI)(DX*1), R8
	LEAQ (R8)(DX*1), R9
	LEAQ (R9)(DX*1), R10
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPXOR Y2, Y2, Y2
	VPXOR Y3, Y3, Y3
	VPXOR Y4, Y4, Y4
	VPXOR Y5, Y5, Y5
	VPXOR Y6, Y6, Y6
	VPXOR Y7, Y7, Y7
	VPCMPEQW Y15, Y15, Y15
	VPSRLW $15, Y15, Y15 // 1 in all 16-bit values
	XORQ DX, DX

loop:
	VMOVDQU (BX), Y8
	VMOVDQU 32(BX), Y9
	VPBROADCASTD (SI)(DX*4), Y10
	VPMADDUBSW Y8, Y10, Y11
	VPMADDUBSW Y9, Y10, Y12
	VPMADDWD Y15, Y11, Y11
	VPMADDWD Y15, Y12, Y12
	VPADDD Y11, Y0, Y0
	VPADDD Y12, Y1, Y1
	VPBROADCASTD (R8)(DX*4), Y10
	VPMADDUBSW Y8, Y10, Y11
	VPMADDUBSW Y9, Y10, Y12
	VPMADDWD Y15, Y11, Y11
	VPMADDWD Y15, Y12, Y12
	VPADDD Y11, Y2, Y2
	VPADDD Y12, Y3, Y3
	VPBROADCASTD (R9)(DX*4), Y10
	VPMADDUBSW Y8, Y10, Y11
	VPMADDUBSW Y9, Y10, Y12
	VPMADDWD Y15, Y11, Y11
	VPMADDWD Y15, Y12, Y12
	VPADDD Y11, Y4, Y4
	VPADDD Y12, Y5, Y5
	VPBROADCASTD (R10)(DX*4), Y10
	VPMADDUBSW Y8, Y10, Y11
	VPMADDUBSW Y9, Y10, Y12
	VPMADDWD Y15, Y11, Y11
	VPMADDWD Y15, Y12, Y12
	VPADDD Y11, Y6, Y6
	VPADDD Y12, Y7, Y7
	ADDQ $64, BX
	INCQ DX
	CMPQ DX, CX
	JLT  loop

	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VMOVDQU Y2, 64(DI)
	VMOVDQU Y3, 96(DI)
	VMOVDQU Y4, 128(DI)
	VMOVDQU Y5, 160(DI)
	VMOVDQU Y6, 192(DI)
	VMOVDQU Y7, 224(DI)
	VZEROUPPER
	RET

// func dot1x16(c *int32, a *uint8, as int, b *int8, k int)
//
// 1 rows of a times 16 columns of b. The sum of two products always fits in 16 bits.
TEXT ·dot1x16(SB), NOSPLIT, $0-40
	MOVQ c+0(FP), DI
	MOVQ a+8(FP), SI
	MOVQ as+16(FP), DX
	MOVQ b+24(FP), BX
	MOVQ k+32(FP), CX
	VPXOR Y0, Y0, Y0
	VPXOR Y1, Y1, Y1
	VPCMPEQW Y15, Y15, Y15
	VPSRLW $15, Y15, Y15 // 1 in all 16-bit values
	XORQ DX, DX

loop:
	VMOVDQU (BX), Y8
	VMOVDQU 32(BX), Y9
	VPBROADCASTD (SI)(DX*4), Y10
	VPMADDUBSW Y8, Y10, Y11
	VPMADDUBSW Y9, Y10, Y12
	VPMADDWD Y15, Y11, Y11
	VPMADDWD Y15, Y12, Y12
	VPADDD Y11, Y0, Y0
	VPADDD Y12, Y1, Y1
	ADDQ $64, BX
	INCQ DX
	CMPQ DX, CX
	JLT  loop

	VMOVDQU Y0, 0(DI)
	VMOVDQU Y1, 32(DI)
	VZEROUPPER
	RET

// The order in which VPACKSSDW and VPACKUSWB leave groups of four bytes.
DATA order<>+0(SB)/4, $0
DATA order<>+4(SB)/4, $4
DATA order<>+8(SB)/4, $1
DATA order<>+12(SB)/4, $5
DATA order<>+16(SB)/4, $2
DATA order<>+20(SB)/4, $6
DATA order<>+24(SB)/4, $3
DATA order<>+28(SB)/4, $7
GLOBL order<>(SB), RODATA|NOPTR, $32

// func measure16(x *float32, n int) (low, high float32, odd uint32)
//
// The smallest and largest of 0 and n values, n > 0 a multiple of 16. odd is not 0 if a
// value is not finite.
TEXT ·measure16(SB), NOSPLIT, $0-28
	MOVQ   x+0(FP), SI
	MOVQ   n+8(FP), CX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4

loop:
	VMOVUPS (SI), Y5
	VMOVUPS 32(SI), Y6
	VMINPS  Y5, Y0, Y0
	VMINPS  Y6, Y1, Y1
	VMAXPS  Y5, Y2, Y2
	VMAXPS  Y6, Y3, Y3
	VSUBPS  Y5, Y5, Y5
	VSUBPS  Y6, Y6, Y6
	VORPS   Y5, Y4, Y4
	VORPS   Y6, Y4, Y4
	ADDQ    $64, SI
	SUBQ    $16, CX
	JNE     loop

	VMINPS       Y1, Y0, Y0
	VMAXPS       Y3, Y2, Y2
	VEXTRACTF128 $1, Y0, X1
	VEXTRACTF128 $1, Y2, X3
	VMINPS       X1, X0, X0
	VMAXPS       X3, X2, X2
	VPERMILPS    $0x4e, X0, X1
	VPERMILPS    $0x4e, X2, X3
	VMINPS       X1, X0, X0
	VMAXPS       X3, X2, X2
	VPERMILPS    $1, X0, X1
	VPERMILPS    $1, X2, X3
	VMINPS       X1, X0, X0
	VMAXPS       X3, X2, X2
	VMOVSS       X0, low+16(FP)
	VMOVSS       X2, high+20(FP)
	XORL         AX, AX
	VPTEST       Y4, Y4
	SETNE        AL
	MOVL         AX, odd+24(FP)
	VZEROUPPER
	RET

// func round16(dst *uint8, x *float32, n int, inverse, zero float32)
//
// x·inverse + zero without the fraction, from 0 to 127, for n > 0 values, a multiple of 16.
TEXT ·round16(SB), NOSPLIT, $0-32
	MOVQ         dst+0(FP), DI
	MOVQ         x+8(FP), SI
	MOVQ         n+16(FP), CX
	VBROADCASTSS inverse+24(FP), Y0
	VBROADCASTSS zero+28(FP), Y1
	VMOVDQU      order<>(SB), Y7
	MOVL         $0x7f7f7f7f, AX
	VMOVD        AX, X6
	VPBROADCASTD X6, X6

loop:
	VMULPS     (SI), Y0, Y2
	VMULPS     32(SI), Y0, Y3
	VADDPS     Y1, Y2, Y2
	VADDPS     Y1, Y3, Y3
	VCVTTPS2DQ Y2, Y2
	VCVTTPS2DQ Y3, Y3
	VPACKSSDW  Y3, Y2, Y2
	VPACKUSWB  Y2, Y2, Y2
	VPERMD     Y2, Y7, Y2
	VPMINUB    X6, X2, X2
	VMOVDQU    X2, (DI)
	ADDQ       $64, SI
	ADDQ       $16, DI
	SUBQ       $16, CX
	JNE        loop
	VZEROUPPER
	RET

// func finish16(y *float32, c, sums *int32, scales, add *float32, zero int32, size float32)
//
// (c - zero·sums)·(size·scales) + add for 16 values.
TEXT ·finish16(SB), NOSPLIT, $0-48
	MOVQ         y+0(FP), DI
	MOVQ         c+8(FP), SI
	MOVQ         sums+16(FP), BX
	MOVQ         scales+24(FP), DX
	MOVQ         add+32(FP), R8
	MOVL         zero+40(FP), AX
	VMOVD        AX, X0
	VPBROADCASTD X0, Y0
	VBROADCASTSS size+44(FP), Y1
	VPMULLD      (BX), Y0, Y2
	VPMULLD      32(BX), Y0, Y3
	VMOVDQU      (SI), Y4
	VMOVDQU      32(SI), Y5
	VPSUBD       Y2, Y4, Y4
	VPSUBD       Y3, Y5, Y5
	VCVTDQ2PS    Y4, Y4
	VCVTDQ2PS    Y5, Y5
	VMULPS       (DX), Y1, Y2
	VMULPS       32(DX), Y1, Y3
	VMULPS       Y2, Y4, Y4
	VMULPS       Y3, Y5, Y5
	VADDPS       (R8), Y4, Y4
	VADDPS       32(R8), Y5, Y5
	VMOVUPS      Y4, (DI)
	VMOVUPS      Y5, 32(DI)
	VZEROUPPER
	RET
