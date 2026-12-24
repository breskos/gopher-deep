//go:build !purego

#include "textflag.h"

// The numbers that exp16 needs, each of them eight times.
// low
DATA exps<>+0(SB)/8, $0xc2d00000c2d00000
DATA exps<>+8(SB)/8, $0xc2d00000c2d00000
DATA exps<>+16(SB)/8, $0xc2d00000c2d00000
DATA exps<>+24(SB)/8, $0xc2d00000c2d00000
// high
DATA exps<>+32(SB)/8, $0x42b2000042b20000
DATA exps<>+40(SB)/8, $0x42b2000042b20000
DATA exps<>+48(SB)/8, $0x42b2000042b20000
DATA exps<>+56(SB)/8, $0x42b2000042b20000
// 1/log(2)
DATA exps<>+64(SB)/8, $0x3fb8aa3b3fb8aa3b
DATA exps<>+72(SB)/8, $0x3fb8aa3b3fb8aa3b
DATA exps<>+80(SB)/8, $0x3fb8aa3b3fb8aa3b
DATA exps<>+88(SB)/8, $0x3fb8aa3b3fb8aa3b
// log(2), first bits
DATA exps<>+96(SB)/8, $0x3f3180003f318000
DATA exps<>+104(SB)/8, $0x3f3180003f318000
DATA exps<>+112(SB)/8, $0x3f3180003f318000
DATA exps<>+120(SB)/8, $0x3f3180003f318000
// log(2), rest
DATA exps<>+128(SB)/8, $0xb95e8083b95e8083
DATA exps<>+136(SB)/8, $0xb95e8083b95e8083
DATA exps<>+144(SB)/8, $0xb95e8083b95e8083
DATA exps<>+152(SB)/8, $0xb95e8083b95e8083
// the polynomial, highest power first
DATA exps<>+160(SB)/8, $0x3950696739506967
DATA exps<>+168(SB)/8, $0x3950696739506967
DATA exps<>+176(SB)/8, $0x3950696739506967
DATA exps<>+184(SB)/8, $0x3950696739506967
DATA exps<>+192(SB)/8, $0x3ab743ce3ab743ce
DATA exps<>+200(SB)/8, $0x3ab743ce3ab743ce
DATA exps<>+208(SB)/8, $0x3ab743ce3ab743ce
DATA exps<>+216(SB)/8, $0x3ab743ce3ab743ce
DATA exps<>+224(SB)/8, $0x3c0889083c088908
DATA exps<>+232(SB)/8, $0x3c0889083c088908
DATA exps<>+240(SB)/8, $0x3c0889083c088908
DATA exps<>+248(SB)/8, $0x3c0889083c088908
DATA exps<>+256(SB)/8, $0x3d2aa9c13d2aa9c1
DATA exps<>+264(SB)/8, $0x3d2aa9c13d2aa9c1
DATA exps<>+272(SB)/8, $0x3d2aa9c13d2aa9c1
DATA exps<>+280(SB)/8, $0x3d2aa9c13d2aa9c1
DATA exps<>+288(SB)/8, $0x3e2aaaaa3e2aaaaa
DATA exps<>+296(SB)/8, $0x3e2aaaaa3e2aaaaa
DATA exps<>+304(SB)/8, $0x3e2aaaaa3e2aaaaa
DATA exps<>+312(SB)/8, $0x3e2aaaaa3e2aaaaa
DATA exps<>+320(SB)/8, $0x3f0000003f000000
DATA exps<>+328(SB)/8, $0x3f0000003f000000
DATA exps<>+336(SB)/8, $0x3f0000003f000000
DATA exps<>+344(SB)/8, $0x3f0000003f000000
// 1
DATA exps<>+352(SB)/8, $0x3f8000003f800000
DATA exps<>+360(SB)/8, $0x3f8000003f800000
DATA exps<>+368(SB)/8, $0x3f8000003f800000
DATA exps<>+376(SB)/8, $0x3f8000003f800000
// 127, the middle of the exponents
DATA exps<>+384(SB)/8, $0x0000007f0000007f
DATA exps<>+392(SB)/8, $0x0000007f0000007f
DATA exps<>+400(SB)/8, $0x0000007f0000007f
DATA exps<>+408(SB)/8, $0x0000007f0000007f
GLOBL exps<>(SB), RODATA|NOPTR, $416

// func exp16(y, x *float32, blocks int)
//
// e to the power of 16·blocks values. x = n·log(2) + r with a whole number n, so the result
// is 2ⁿ·exp(r), with a polynomial for exp(r). 2ⁿ is two factors, because n reaches from -150
// to 128.
TEXT ·exp16(SB), NOSPLIT, $0-24
	MOVQ    y+0(FP), DI
	MOVQ    x+8(FP), SI
	MOVQ    blocks+16(FP), CX
	VMOVUPS exps<>+0(SB), Y14
	VMOVUPS exps<>+32(SB), Y15

block:
	VMOVUPS (SI), Y0
	VMOVUPS 32(SI), Y1
	VMINPS Y0, Y15, Y0
	VMINPS Y1, Y15, Y1
	VMAXPS Y0, Y14, Y0
	VMAXPS Y1, Y14, Y1
	VMULPS exps<>+64(SB), Y0, Y2
	VMULPS exps<>+64(SB), Y1, Y3
	VROUNDPS $0, Y2, Y2
	VROUNDPS $0, Y3, Y3
	VFNMADD231PS exps<>+96(SB), Y2, Y0
	VFNMADD231PS exps<>+96(SB), Y3, Y1
	VFNMADD231PS exps<>+128(SB), Y2, Y0
	VFNMADD231PS exps<>+128(SB), Y3, Y1
	VCVTPS2DQ Y2, Y2
	VCVTPS2DQ Y3, Y3
	VMOVUPS exps<>+160(SB), Y4
	VMOVUPS exps<>+160(SB), Y5
	VFMADD213PS exps<>+192(SB), Y0, Y4
	VFMADD213PS exps<>+192(SB), Y1, Y5
	VFMADD213PS exps<>+224(SB), Y0, Y4
	VFMADD213PS exps<>+224(SB), Y1, Y5
	VFMADD213PS exps<>+256(SB), Y0, Y4
	VFMADD213PS exps<>+256(SB), Y1, Y5
	VFMADD213PS exps<>+288(SB), Y0, Y4
	VFMADD213PS exps<>+288(SB), Y1, Y5
	VFMADD213PS exps<>+320(SB), Y0, Y4
	VFMADD213PS exps<>+320(SB), Y1, Y5
	VFMADD213PS exps<>+352(SB), Y0, Y4
	VFMADD213PS exps<>+352(SB), Y1, Y5
	VFMADD213PS exps<>+352(SB), Y0, Y4
	VFMADD213PS exps<>+352(SB), Y1, Y5
	VPSRAD $1, Y2, Y6
	VPSRAD $1, Y3, Y7
	VPSUBD Y6, Y2, Y2
	VPSUBD Y7, Y3, Y3
	VPADDD exps<>+384(SB), Y6, Y6
	VPADDD exps<>+384(SB), Y7, Y7
	VPADDD exps<>+384(SB), Y2, Y2
	VPADDD exps<>+384(SB), Y3, Y3
	VPSLLD $23, Y6, Y6
	VPSLLD $23, Y7, Y7
	VPSLLD $23, Y2, Y2
	VPSLLD $23, Y3, Y3
	VMULPS Y6, Y4, Y4
	VMULPS Y7, Y5, Y5
	VMULPS Y2, Y4, Y4
	VMULPS Y3, Y5, Y5
	VMOVUPS Y4, (DI)
	VMOVUPS Y5, 32(DI)
	ADDQ    $64, SI
	ADDQ    $64, DI
	DECQ    CX
	JNE     block
	VZEROUPPER
	RET
