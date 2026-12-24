//go:build !purego

#include "textflag.h"

// Vector instructions of 256 bits: AVX2 and FMA, see hasAVX2. All sums start at
// zero and are added to c at the end, so a value of c does not depend on the
// other rows that are computed with it.

// func tile4x16(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)
//
// Four rows of a times 16 columns of b.
TEXT ·tile4x16(SB), NOSPLIT, $0-56
	MOVQ c+0(FP), DI
	MOVQ cs+8(FP), AX
	MOVQ a+16(FP), SI
	MOVQ as+24(FP), DX
	MOVQ b+32(FP), BX
	MOVQ bs+40(FP), R11
	MOVQ k+48(FP), CX
	SHLQ $2, AX
	SHLQ $2, DX
	SHLQ $2, R11
	LEAQ (SI)(DX*1), R8
	LEAQ (R8)(DX*1), R9
	LEAQ (R9)(DX*1), R10
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	XORQ DX, DX

loop:
	VMOVUPS (BX), Y8
	VMOVUPS 32(BX), Y9
	VBROADCASTSS (SI)(DX*4), Y10
	VFMADD231PS Y8, Y10, Y0
	VFMADD231PS Y9, Y10, Y1
	VBROADCASTSS (R8)(DX*4), Y10
	VFMADD231PS Y8, Y10, Y2
	VFMADD231PS Y9, Y10, Y3
	VBROADCASTSS (R9)(DX*4), Y10
	VFMADD231PS Y8, Y10, Y4
	VFMADD231PS Y9, Y10, Y5
	VBROADCASTSS (R10)(DX*4), Y10
	VFMADD231PS Y8, Y10, Y6
	VFMADD231PS Y9, Y10, Y7
	ADDQ R11, BX
	INCQ DX
	CMPQ DX, CX
	JLT  loop

	VADDPS (DI), Y0, Y0
	VMOVUPS Y0, (DI)
	VADDPS 32(DI), Y1, Y1
	VMOVUPS Y1, 32(DI)
	ADDQ AX, DI
	VADDPS (DI), Y2, Y2
	VMOVUPS Y2, (DI)
	VADDPS 32(DI), Y3, Y3
	VMOVUPS Y3, 32(DI)
	ADDQ AX, DI
	VADDPS (DI), Y4, Y4
	VMOVUPS Y4, (DI)
	VADDPS 32(DI), Y5, Y5
	VMOVUPS Y5, 32(DI)
	ADDQ AX, DI
	VADDPS (DI), Y6, Y6
	VMOVUPS Y6, (DI)
	VADDPS 32(DI), Y7, Y7
	VMOVUPS Y7, 32(DI)
	VZEROUPPER
	RET

// func tile1x16(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)
//
// One row of a times 16 columns of b.
TEXT ·tile1x16(SB), NOSPLIT, $0-56
	MOVQ c+0(FP), DI
	MOVQ cs+8(FP), AX
	MOVQ a+16(FP), SI
	MOVQ as+24(FP), DX
	MOVQ b+32(FP), BX
	MOVQ bs+40(FP), R11
	MOVQ k+48(FP), CX
	SHLQ $2, AX
	SHLQ $2, DX
	SHLQ $2, R11
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	XORQ DX, DX

loop:
	VMOVUPS (BX), Y8
	VMOVUPS 32(BX), Y9
	VBROADCASTSS (SI)(DX*4), Y10
	VFMADD231PS Y8, Y10, Y0
	VFMADD231PS Y9, Y10, Y1
	ADDQ R11, BX
	INCQ DX
	CMPQ DX, CX
	JLT  loop

	VADDPS (DI), Y0, Y0
	VMOVUPS Y0, (DI)
	VADDPS 32(DI), Y1, Y1
	VMOVUPS Y1, 32(DI)
	VZEROUPPER
	RET

// func dots2x4(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)
//
// The dot products of two rows of a with four rows of b. Every sum has eight parts;
// values that do not fill a vector are added to the first part.
TEXT ·dots2x4(SB), NOSPLIT, $0-56
	MOVQ c+0(FP), DI
	MOVQ cs+8(FP), AX
	MOVQ a+16(FP), SI
	MOVQ as+24(FP), DX
	MOVQ b+32(FP), BX
	MOVQ bs+40(FP), R11
	MOVQ k+48(FP), CX
	SHLQ $2, AX
	SHLQ $2, DX
	SHLQ $2, R11
	LEAQ (SI)(DX*1), R8
	LEAQ (BX)(R11*1), R12
	LEAQ (R12)(R11*1), R13
	LEAQ (R13)(R11*1), DX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	VXORPS Y4, Y4, Y4
	VXORPS Y5, Y5, Y5
	VXORPS Y6, Y6, Y6
	VXORPS Y7, Y7, Y7
	XORQ R11, R11
	SUBQ $8, CX
	JLT  rest

loop:
	VMOVUPS (SI)(R11*4), Y8
	VMOVUPS (R8)(R11*4), Y9
	VFMADD231PS (BX)(R11*4), Y8, Y0
	VFMADD231PS (BX)(R11*4), Y9, Y4
	VFMADD231PS (R12)(R11*4), Y8, Y1
	VFMADD231PS (R12)(R11*4), Y9, Y5
	VFMADD231PS (R13)(R11*4), Y8, Y2
	VFMADD231PS (R13)(R11*4), Y9, Y6
	VFMADD231PS (DX)(R11*4), Y8, Y3
	VFMADD231PS (DX)(R11*4), Y9, Y7
	ADDQ $8, R11
	SUBQ $8, CX
	JGE  loop

rest:
	ADDQ $8, CX
	JEQ  done

single:
	VMOVSS (SI)(R11*4), X8
	VMOVSS (R8)(R11*4), X9
	VMOVSS (BX)(R11*4), X10
	VFMADD231PS Y10, Y8, Y0
	VFMADD231PS Y10, Y9, Y4
	VMOVSS (R12)(R11*4), X10
	VFMADD231PS Y10, Y8, Y1
	VFMADD231PS Y10, Y9, Y5
	VMOVSS (R13)(R11*4), X10
	VFMADD231PS Y10, Y8, Y2
	VFMADD231PS Y10, Y9, Y6
	VMOVSS (DX)(R11*4), X10
	VFMADD231PS Y10, Y8, Y3
	VFMADD231PS Y10, Y9, Y7
	INCQ R11
	DECQ CX
	JNE  single

done:
	VHADDPS Y1, Y0, Y0
	VHADDPS Y3, Y2, Y2
	VHADDPS Y2, Y0, Y0
	VEXTRACTF128 $1, Y0, X10
	VADDPS X10, X0, X0
	VADDPS (DI), X0, X0
	VMOVUPS X0, (DI)
	ADDQ AX, DI
	VHADDPS Y5, Y4, Y4
	VHADDPS Y7, Y6, Y6
	VHADDPS Y6, Y4, Y4
	VEXTRACTF128 $1, Y4, X10
	VADDPS X10, X4, X4
	VADDPS (DI), X4, X4
	VMOVUPS X4, (DI)
	VZEROUPPER
	RET

// func dots1x4(c *float32, cs int, a *float32, as int, b *float32, bs int, k int)
//
// The dot products of one row of a with four rows of b. Every sum has eight parts;
// values that do not fill a vector are added to the first part.
TEXT ·dots1x4(SB), NOSPLIT, $0-56
	MOVQ c+0(FP), DI
	MOVQ cs+8(FP), AX
	MOVQ a+16(FP), SI
	MOVQ as+24(FP), DX
	MOVQ b+32(FP), BX
	MOVQ bs+40(FP), R11
	MOVQ k+48(FP), CX
	SHLQ $2, AX
	SHLQ $2, DX
	SHLQ $2, R11
	LEAQ (BX)(R11*1), R12
	LEAQ (R12)(R11*1), R13
	LEAQ (R13)(R11*1), DX
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	VXORPS Y2, Y2, Y2
	VXORPS Y3, Y3, Y3
	XORQ R11, R11
	SUBQ $8, CX
	JLT  rest

loop:
	VMOVUPS (SI)(R11*4), Y8
	VFMADD231PS (BX)(R11*4), Y8, Y0
	VFMADD231PS (R12)(R11*4), Y8, Y1
	VFMADD231PS (R13)(R11*4), Y8, Y2
	VFMADD231PS (DX)(R11*4), Y8, Y3
	ADDQ $8, R11
	SUBQ $8, CX
	JGE  loop

rest:
	ADDQ $8, CX
	JEQ  done

single:
	VMOVSS (SI)(R11*4), X8
	VMOVSS (BX)(R11*4), X10
	VFMADD231PS Y10, Y8, Y0
	VMOVSS (R12)(R11*4), X10
	VFMADD231PS Y10, Y8, Y1
	VMOVSS (R13)(R11*4), X10
	VFMADD231PS Y10, Y8, Y2
	VMOVSS (DX)(R11*4), X10
	VFMADD231PS Y10, Y8, Y3
	INCQ R11
	DECQ CX
	JNE  single

done:
	VHADDPS Y1, Y0, Y0
	VHADDPS Y3, Y2, Y2
	VHADDPS Y2, Y0, Y0
	VEXTRACTF128 $1, Y0, X10
	VADDPS X10, X0, X0
	VADDPS (DI), X0, X0
	VMOVUPS X0, (DI)
	VZEROUPPER
	RET

// func cpuid(leaf, sub uint32) (a, b, c, d uint32)
TEXT ·cpuid(SB), NOSPLIT, $0-24
	MOVL leaf+0(FP), AX
	MOVL sub+4(FP), CX
	CPUID
	MOVL AX, a+8(FP)
	MOVL BX, b+12(FP)
	MOVL CX, c+16(FP)
	MOVL DX, d+20(FP)
	RET

// func xgetbv() uint32
TEXT ·xgetbv(SB), NOSPLIT, $0-4
	XORL CX, CX
	XGETBV
	MOVL AX, ret+0(FP)
	RET

// func axpy(alpha float32, x, y *float32, n int)
//
// y += alpha·x, rounded once per value.
TEXT ·axpy(SB), NOSPLIT, $0-32
	VBROADCASTSS alpha+0(FP), Y0
	MOVQ         x+8(FP), SI
	MOVQ         y+16(FP), DI
	MOVQ         n+24(FP), CX
	XORQ         AX, AX
	SUBQ         $16, CX
	JLT          rest

loop:
	VMOVUPS     (DI)(AX*4), Y1
	VMOVUPS     32(DI)(AX*4), Y2
	VFMADD231PS (SI)(AX*4), Y0, Y1
	VFMADD231PS 32(SI)(AX*4), Y0, Y2
	VMOVUPS     Y1, (DI)(AX*4)
	VMOVUPS     Y2, 32(DI)(AX*4)
	ADDQ        $16, AX
	SUBQ        $16, CX
	JGE         loop

rest:
	ADDQ $16, CX
	JEQ  done

single:
	VMOVSS      (DI)(AX*4), X1
	VFMADD231SS (SI)(AX*4), X0, X1
	VMOVSS      X1, (DI)(AX*4)
	INCQ        AX
	DECQ        CX
	JNE         single

done:
	VZEROUPPER
	RET

// func window16(y, x *float32, xs int, w *float32, size, blocks int)
//
// A filter w of size×size values slides over an image with xs values per row. Adds the
// results for 16·blocks neighboring positions to y.
TEXT ·window16(SB), NOSPLIT, $0-48
	MOVQ y+0(FP), DI
	MOVQ x+8(FP), SI
	MOVQ xs+16(FP), DX
	MOVQ w+24(FP), BX
	MOVQ size+32(FP), CX
	MOVQ blocks+40(FP), AX
	SHLQ $2, DX

block:
	VXORPS Y0, Y0, Y0
	VXORPS Y1, Y1, Y1
	MOVQ   SI, R8
	MOVQ   BX, R9
	MOVQ   CX, R10

row:
	XORQ R11, R11

column:
	VBROADCASTSS (R9), Y2
	VFMADD231PS  (R8)(R11*4), Y2, Y0
	VFMADD231PS  32(R8)(R11*4), Y2, Y1
	ADDQ         $4, R9
	INCQ         R11
	CMPQ         R11, CX
	JLT          column
	ADDQ         DX, R8
	DECQ         R10
	JNE          row

	VADDPS  (DI), Y0, Y0
	VADDPS  32(DI), Y1, Y1
	VMOVUPS Y0, (DI)
	VMOVUPS Y1, 32(DI)
	ADDQ    $64, DI
	ADDQ    $64, SI
	DECQ    AX
	JNE     block
	VZEROUPPER
	RET
