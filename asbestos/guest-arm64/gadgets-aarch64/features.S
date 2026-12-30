/*
 * Guest CPU features beyond ARMv8.0: DotProd, I8MM, RDM, FCMA, FP16 fast paths,
 * and SB. Cold FlagM/DIT instructions and FP16/BF16/JSCVT/FRINTTS software
 * fallbacks live in `crates/asbestos/features/src/slow.rs`.
 *
 * The **host** these run on is an iPhone from the iOS 13 floor, an A9:
 * ARMv8.0-A, AdvSIMD and crypto, and none of LSE, RDM, dotprod, FP16, JSCVT,
 * LRCPC, FCMA, FlagM, I8MM or BF16. Every gadget here is therefore built out of
 * ARMv8.0 instructions, and the directive below makes the assembler refuse
 * anything newer, so that a sequence that only works on the machine it was
 * written on is a build error instead of a SIGILL on a phone.
 *
 * Calling convention: never clobber callee-saved FP registers v8-v15.
 */

.arch armv8-a+crypto

#include "gadgets.h"

.text

/*
 * Vector register helpers matching `vector.h`'s operand-word layout
 * (`slot::ops(slot::vector(rn), slot::vector(rm) / 2, slot::vector(rd) / 2, imm)`):
 *   - `feat_kept` matches `loads_vkept` in `crates/asbestos/gen/src/lib.rs`,
 *     so back-to-back accumulators into the same Vd skip the prologue load.
 *   - `feat_begin` matches `loads_vfirst`, so back-to-back producers/consumers
 *     skip loading Vn.
 *   - `feat_end` recomputes x12 (required whenever `feat_kept` was skipped) and
 *     schedules `step` ahead of `str q0, [x12]` to hide fetch latency.
 */
.macro feat_kept
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    ldr  q0, [x12]
.endm

.macro feat_begin
    add  x11, _cpu, w22, uxtw
    ldr  q0, [x11]
.endm

.macro feat_end
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    step
    str  q0, [x12]
    jump x9
.endm

/* Load &Vd (x17), &Vn (x10), &Vm (x11) from raw 32-bit `insn` in w8. */
.macro insn_load_vd_vn_vm
    and  w17, w8, #0x1f
    ubfx w10, w8, #5, #5
    ubfx w11, w8, #16, #5
    add  x12, _cpu, #CPU_fp
    add  x17, x12, x17, lsl #4
    add  x10, x12, x10, lsl #4
    add  x11, x12, x11, lsl #4
.endm

/*
 * DotProd: SDOT and UDOT, vector and by element (Q=1 `.4s` and Q=0 `.2s`).
 *
 * Code stream: [gadget][slot::ops(v(rn), v(rm)/2, v(rd)/2, elem_byte_off)]
 */
.macro dot_reduce mul, mul2, padd
    \mul  v3.8h, v1.8b, v2.8b
    \mul2 v4.8h, v1.16b, v2.16b
    \padd v3.4s, v3.8h
    \padd v4.4s, v4.8h
    addp  v3.4s, v3.4s, v4.4s
    add   v0.4s, v0.4s, v3.4s
.endm

.macro dot_vec_q name, mul, mul2, padd
.gadget \name
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  q1, [x10]
    ldr  q2, [x11]
    dot_reduce \mul, \mul2, \padd
    feat_end
.endm

.macro dot_vec_d name, mul, mul2, padd
.gadget \name
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    ldr  d0, [x12]
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  d1, [x10]
    ldr  d2, [x11]
    dot_reduce \mul, \mul2, \padd
    step
    str  q0, [x12]
    jump x9
.endm

.macro dot_elem_q name, mul, mul2, padd
.gadget \name
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    lsr  x13, _ops, #48
    add  x11, x11, x13
    ldr  q1, [x10]
    ld1r {v2.4s}, [x11]
    dot_reduce \mul, \mul2, \padd
    feat_end
.endm

.macro dot_elem_d name, mul, mul2, padd
.gadget \name
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    ldr  d0, [x12]
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    lsr  x13, _ops, #48
    add  x11, x11, x13
    ldr  d1, [x10]
    ld1r {v2.4s}, [x11]
    dot_reduce \mul, \mul2, \padd
    step
    str  q0, [x12]
    jump x9
.endm

dot_vec_q  sdot_vec_q,  smull, smull2, saddlp
dot_vec_d  sdot_vec_d,  smull, smull2, saddlp
dot_vec_q  udot_vec_q,  umull, umull2, uaddlp
dot_vec_d  udot_vec_d,  umull, umull2, uaddlp
dot_elem_q sdot_elem_q, smull, smull2, saddlp
dot_elem_d sdot_elem_d, smull, smull2, saddlp
dot_elem_q udot_elem_q, umull, umull2, uaddlp
dot_elem_d udot_elem_d, umull, umull2, uaddlp

/*
 * RDM: SQRDMLAH and SQRDMLSH, vector, scalar and by element, on 16- and 32-bit
 * elements.
 *
 * The hot 128-bit vector forms (`Q=1`) have dedicated branch-free gadgets with
 * `q0` accumulator forwarding; 64-bit, by-element, and scalar forms share the
 * compact `rdm_h_misc` / `rdm_s_misc` gadgets.
 */
.macro rdm_vec_q name, esz, sub
.gadget \name
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  q1, [x10]
    ldr  q2, [x11]
  .if \esz == 16
    smull  v3.4s, v1.4h, v2.4h
    smull2 v4.4s, v1.8h, v2.8h
    .if \sub
    neg    v3.4s, v3.4s
    neg    v4.4s, v4.4s
    .endif
    srshr  v3.4s, v3.4s, #15
    srshr  v4.4s, v4.4s, #15
    saddw  v3.4s, v3.4s, v0.4h
    saddw2 v4.4s, v4.4s, v0.8h
    sqxtn  v0.4h, v3.4s
    sqxtn2 v0.8h, v4.4s
  .else
    smull  v3.2d, v1.2s, v2.2s
    smull2 v4.2d, v1.4s, v2.4s
    .if \sub
    neg    v3.2d, v3.2d
    neg    v4.2d, v4.2d
    .endif
    srshr  v3.2d, v3.2d, #31
    srshr  v4.2d, v4.2d, #31
    saddw  v3.2d, v3.2d, v0.2s
    saddw2 v4.2d, v4.2d, v0.4s
    sqxtn  v0.2s, v3.2d
    sqxtn2 v0.4s, v4.2d
  .endif
    feat_end
.endm

rdm_vec_q rdm_h_q_add, 16, 0
rdm_vec_q rdm_h_q_sub, 16, 1
rdm_vec_q rdm_s_q_add, 32, 0
rdm_vec_q rdm_s_q_sub, 32, 1

/*
 * Compact RDM gadget for `.4h`, `.2s`, by-element, and scalar forms.
 * Code stream: [gadget][insn | mode << 32]
 * mode: bit 0 subtract, bit 1 by element, bit 2 scalar.
 */
.macro rdm_misc_gadget name, esz
.gadget \name
    mov  x8, _ops
    lsr  x13, x8, #32
    insn_load_vd_vn_vm
    tbnz w13, #2, 10f
    tbz  w8, #30, 11f
    ldr  q0, [x10]
    ldr  q1, [x11]
    ldr  q2, [x17]
    b    12f
11: ldr  d0, [x10]
    ldr  d1, [x11]
    ldr  d2, [x17]
    b    12f
10:
  .if \esz == 16
    ldr  h0, [x10]
    ldr  h1, [x11]
    ldr  h2, [x17]
  .else
    ldr  s0, [x10]
    ldr  s1, [x11]
    ldr  s2, [x17]
  .endif
12: tbz  w13, #1, 13f
  .if \esz == 16
    ubfx w11, w8, #16, #4
    add  x11, x12, x11, lsl #4
    ubfx w14, w8, #20, #1
    ubfx w15, w8, #21, #1
    orr  w14, w14, w15, lsl #1
    ubfx w15, w8, #11, #1
    orr  w14, w14, w15, lsl #2
    add  x11, x11, x14, lsl #1
    ld1r {v1.8h}, [x11]
  .else
    ubfx w14, w8, #21, #1
    ubfx w15, w8, #11, #1
    orr  w14, w14, w15, lsl #1
    add  x11, x11, x14, lsl #2
    ld1r {v1.4s}, [x11]
  .endif
13:
  .if \esz == 16
    smull  v3.4s, v0.4h, v1.4h
    smull2 v4.4s, v0.8h, v1.8h
    tbz  w13, #0, 14f
    neg  v3.4s, v3.4s
    neg  v4.4s, v4.4s
14: srshr  v3.4s, v3.4s, #15
    srshr  v4.4s, v4.4s, #15
    saddw  v3.4s, v3.4s, v2.4h
    saddw2 v4.4s, v4.4s, v2.8h
    sqxtn  v5.4h, v3.4s
    sqxtn2 v5.8h, v4.4s
  .else
    smull  v3.2d, v0.2s, v1.2s
    smull2 v4.2d, v0.4s, v1.4s
    tbz  w13, #0, 14f
    neg  v3.2d, v3.2d
    neg  v4.2d, v4.2d
14: srshr  v3.2d, v3.2d, #31
    srshr  v4.2d, v4.2d, #31
    saddw  v3.2d, v3.2d, v2.2s
    saddw2 v4.2d, v4.2d, v2.4s
    sqxtn  v5.2s, v3.2d
    sqxtn2 v5.4s, v4.2d
  .endif
    step
    str  q5, [x17]
    jump x9
.endm

rdm_misc_gadget rdm_h_misc, 16
rdm_misc_gadget rdm_s_misc, 32

/*
 * FCMA: FCMLA (vector and by element) and FCADD on single and double
 * precision complex numbers, specialized by rotation so there are no runtime
 * branches on rotation or sign-mask construction.
 *
 * Sign-flip masks for odd rotations use 2-instruction shifts:
 *   rot 90  (s): movi v6.4s, #0x80, lsl #24; ushr v6.2d, v6.2d, #32  -> [-re, +im]
 *   rot 270 (s): movi v6.4s, #0x80, lsl #24; shl  v6.2d, v6.2d, #32  -> [+re, -im]
 *   rot 90  (d): movz x15, #0x8000, lsl #48; fmov d6, x15            -> [-re, +im]
 *   rot 270 (d): movz x15, #0x8000, lsl #48; movi v6.2d, #0; mov v6.d[1], x15
 */
.macro fcmla_s_body rot
  .if \rot == 0
    trn1  v3.4s, v1.4s, v1.4s
  .elseif \rot == 1
    trn2  v3.4s, v1.4s, v1.4s
    rev64 v2.4s, v2.4s
    movi  v6.4s, #0x80, lsl #24
    ushr  v6.2d, v6.2d, #32
    eor   v2.16b, v2.16b, v6.16b
  .elseif \rot == 2
    trn1  v3.4s, v1.4s, v1.4s
    fneg  v2.4s, v2.4s
  .else
    trn2  v3.4s, v1.4s, v1.4s
    rev64 v2.4s, v2.4s
    movi  v6.4s, #0x80, lsl #24
    shl   v6.2d, v6.2d, #32
    eor   v2.16b, v2.16b, v6.16b
  .endif
    fmla  v0.4s, v3.4s, v2.4s
.endm

.macro fcmla_s_q_gadget name, rot
.gadget \name
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  q1, [x10]
    ldr  q2, [x11]
    fcmla_s_body \rot
    feat_end
.endm

.macro fcmla_s_d_gadget name, rot
.gadget \name
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    ldr  d0, [x12]
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  d1, [x10]
    ldr  d2, [x11]
    fcmla_s_body \rot
    // Clear upper 64 bits: round-toward-minus-infinity `0 + -0` yields -0.
    fmov d0, d0
    step
    str  q0, [x12]
    jump x9
.endm

.macro fcmla_s_elem_gadget name, rot
.gadget \name
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    lsr  x13, _ops, #48
    add  x11, x11, x13
    ldr  q1, [x10]
    ld1r {v2.2d}, [x11]
    fcmla_s_body \rot
    feat_end
.endm

fcmla_s_q_gadget    fcmla_s_q_0,    0
fcmla_s_q_gadget    fcmla_s_q_90,   1
fcmla_s_q_gadget    fcmla_s_q_180,  2
fcmla_s_q_gadget    fcmla_s_q_270,  3
fcmla_s_d_gadget    fcmla_s_d_0,    0
fcmla_s_d_gadget    fcmla_s_d_90,   1
fcmla_s_d_gadget    fcmla_s_d_180,  2
fcmla_s_d_gadget    fcmla_s_d_270,  3
fcmla_s_elem_gadget fcmla_s_elem_0,   0
fcmla_s_elem_gadget fcmla_s_elem_90,  1
fcmla_s_elem_gadget fcmla_s_elem_180, 2
fcmla_s_elem_gadget fcmla_s_elem_270, 3

.macro fcmla_d_gadget name, rot
.gadget \name
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  q1, [x10]
    ldr  q2, [x11]
  .if \rot == 0
    trn1 v3.2d, v1.2d, v1.2d
  .elseif \rot == 1
    trn2 v3.2d, v1.2d, v1.2d
    ext  v2.16b, v2.16b, v2.16b, #8
    movz x15, #0x8000, lsl #48
    fmov d6, x15
    eor  v2.16b, v2.16b, v6.16b
  .elseif \rot == 2
    trn1 v3.2d, v1.2d, v1.2d
    fneg v2.2d, v2.2d
  .else
    trn2 v3.2d, v1.2d, v1.2d
    ext  v2.16b, v2.16b, v2.16b, #8
    movz x15, #0x8000, lsl #48
    movi v6.2d, #0
    mov  v6.d[1], x15
    eor  v2.16b, v2.16b, v6.16b
  .endif
    fmla v0.2d, v3.2d, v2.2d
    feat_end
.endm

fcmla_d_gadget fcmla_d_0,   0
fcmla_d_gadget fcmla_d_90,  1
fcmla_d_gadget fcmla_d_180, 2
fcmla_d_gadget fcmla_d_270, 3

// Align to 64 bytes so the 15-instruction (60-byte) gadget fits in one L1I line.
.macro fcadd_s_q_gadget name, rot270
.p2align 6
.gadget \name
    feat_begin
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    ldr  q1, [x11]
    step
    rev64 v1.4s, v1.4s
    movi  v6.4s, #0x80, lsl #24
  .if \rot270
    shl   v6.2d, v6.2d, #32
  .else
    ushr  v6.2d, v6.2d, #32
  .endif
    eor   v1.16b, v1.16b, v6.16b
    fadd  v0.4s, v0.4s, v1.4s
    str   q0, [x12]
    jump  x9
.endm

.macro fcadd_s_d_gadget name, rot270
.gadget \name
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    ldr  d0, [x10]
    ldr  d1, [x11]
    step
    rev64 v1.4s, v1.4s
    movi  v6.4s, #0x80, lsl #24
  .if \rot270
    shl   v6.2d, v6.2d, #32
  .else
    ushr  v6.2d, v6.2d, #32
  .endif
    eor   v1.16b, v1.16b, v6.16b
    fadd  v0.4s, v0.4s, v1.4s
    fmov  d0, d0
    str   q0, [x12]
    jump  x9
.endm

// Align to 64 bytes so the 15/16-instruction gadget stays in one L1I line.
.macro fcadd_d_gadget name, rot270
.p2align 6
.gadget \name
    feat_begin
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    ldr  q1, [x11]
    step
    ext  v1.16b, v1.16b, v1.16b, #8
    movz x15, #0x8000, lsl #48
  .if \rot270
    movi v6.2d, #0
    mov  v6.d[1], x15
  .else
    fmov d6, x15
  .endif
    eor  v1.16b, v1.16b, v6.16b
    fadd v0.2d, v0.2d, v1.2d
    str  q0, [x12]
    jump x9
.endm

fcadd_s_q_gadget fcadd_s_q_90,  0
fcadd_s_q_gadget fcadd_s_q_270, 1
fcadd_s_d_gadget fcadd_s_d_90,  0
fcadd_s_d_gadget fcadd_s_d_270, 1
fcadd_d_gadget   fcadd_d_90,    0
fcadd_d_gadget   fcadd_d_270,   1

/*
 * I8MM: USDOT and SUDOT (mixed-sign dot products) and SMMLA, UMMLA, USMMLA
 * (2x2 integer matrix multiply-accumulate).
 */
.macro mixed_dot_body next, mext
    \next\()xtl  v3.8h, v1.8b
    \mext\()xtl  v4.8h, v2.8b
    mul    v3.8h, v3.8h, v4.8h
    \next\()xtl2 v5.8h, v1.16b
    \mext\()xtl2 v6.8h, v2.16b
    mul    v5.8h, v5.8h, v6.8h
    saddlp v3.4s, v3.8h
    saddlp v5.4s, v5.8h
    addp   v3.4s, v3.4s, v5.4s
    add    v0.4s, v0.4s, v3.4s
.endm

.macro mixed_dot_vec_q name, next, mext
.gadget \name
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  q1, [x10]
    ldr  q2, [x11]
    mixed_dot_body \next, \mext
    feat_end
.endm

.macro mixed_dot_vec_d name, next, mext
.gadget \name
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    ldr  d0, [x12]
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  d1, [x10]
    ldr  d2, [x11]
    mixed_dot_body \next, \mext
    step
    str  q0, [x12]
    jump x9
.endm

.macro mixed_dot_elem_q name, next, mext
.gadget \name
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    lsr  x13, _ops, #48
    add  x11, x11, x13
    ldr  q1, [x10]
    ld1r {v2.4s}, [x11]
    mixed_dot_body \next, \mext
    feat_end
.endm

.macro mixed_dot_elem_d name, next, mext
.gadget \name
    ubfx x12, _ops, #40, #8
    add  x12, _cpu, x12, lsl #4
    ldr  d0, [x12]
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    lsr  x13, _ops, #48
    add  x11, x11, x13
    ldr  d1, [x10]
    ld1r {v2.4s}, [x11]
    mixed_dot_body \next, \mext
    step
    str  q0, [x12]
    jump x9
.endm

mixed_dot_vec_q  usdot_vec_q,  u, s
mixed_dot_vec_d  usdot_vec_d,  u, s
mixed_dot_elem_q usdot_elem_q, u, s
mixed_dot_elem_d usdot_elem_d, u, s
mixed_dot_elem_q sudot_elem_q, s, u
mixed_dot_elem_d sudot_elem_d, s, u

/* Reduce four 16x8 product vectors (v3=n0.m0, v4=n0.m1, v5=n1.m0, v6=n1.m1) into v0. */
.macro mmla_reduce padd
    \padd v3.4s, v3.8h
    \padd v4.4s, v4.8h
    \padd v5.4s, v5.8h
    \padd v6.4s, v6.8h
    addp  v3.4s, v3.4s, v4.4s
    addp  v5.4s, v5.4s, v6.4s
    addp  v3.4s, v3.4s, v5.4s
    add   v0.4s, v0.4s, v3.4s
.endm

.macro mmla_gadget name, mul, mul2, padd
.gadget \name
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  q1, [x10]
    ldr  q2, [x11]
    ext  v7.16b, v2.16b, v2.16b, #8     // Vm's rows swapped
    \mul  v3.8h, v1.8b, v2.8b
    \mul  v4.8h, v1.8b, v7.8b
    \mul2 v5.8h, v1.16b, v7.16b
    \mul2 v6.8h, v1.16b, v2.16b
    mmla_reduce \padd
    feat_end
.endm

mmla_gadget smmla, smull, smull2, saddlp
mmla_gadget ummla, umull, umull2, uaddlp

.gadget usmmla
    feat_kept
    add  x10, _cpu, w22, uxtw
    ubfx x11, _ops, #32, #8
    add  x11, _cpu, x11, lsl #4
    ldr  q1, [x10]
    ldr  q2, [x11]
    uxtl  v16.8h, v1.8b
    uxtl2 v17.8h, v1.16b
    sxtl  v18.8h, v2.8b
    sxtl2 v19.8h, v2.16b
    mul   v3.8h, v16.8h, v18.8h         // n0.m0
    mul   v4.8h, v16.8h, v19.8h         // n0.m1
    mul   v5.8h, v17.8h, v18.8h         // n1.m0
    mul   v6.8h, v17.8h, v19.8h         // n1.m1
    mmla_reduce saddlp
    feat_end

/*
 * FEAT_FP16 fast paths using baseline ARMv8.0-A FP16<->FP32/FP64 conversions.
 *
 * Correctness:
 *   - Guard `FPCR & (FZ16 | FZ | AHP) == 0` (bits 19, 24, 26) and check that
 *     no input lane is NaN (`(lane & 0x7fff) > 0x7c00`), falling back to
 *     `slow_fp16` otherwise so sNaN/qNaN payload priority, FZ16, and AHP stay
 *     bit-exact.
 *   - Binary `fadd`/`fsub`/`fmul`/`fmax`/`fmin`/`fmaxnm`/`fminnm` computed in
 *     FP32 (`p=24 >= 2*11+2`) and narrowed with `fcvtn` produce identical
 *     results and FPSR flags to native FP16 across all 4 rounding modes.
 *   - FMA (`fmla`/`fmls`, scalar `fmadd`/`fmsub`/`fnmadd`/`fnmsub`) computed
 *     in FP64 and narrowed via round-to-odd `fcvtxn` -> `fcvtn` (or scalar
 *     `fcvt h, d`) has zero double-rounding across all 4 rounding modes.
 *   - `fabs` and `fneg` are pure bit operations independent of FPCR/FPSR/NaNs.
 *
 * Code stream (guarded ops): [gadget][insn]
 */
fp16_slow_fallback:
    leave_gadgets
    mov  x0, _cpu
    sub  x1, _tlb, #TLB_entries
    mov  x2, #0
    mov  w3, w22
    bl   NAME(slow_fp16)
    enter_gadgets
    gret

/* Bail to `slow_fp16` if FPCR.FZ16 (19), FZ (24), or AHP (26) is set. */
.macro fp16_check_fpcr
    ldr  w14, [_cpu, #CPU_fpcr]
    tbnz w14, #19, fp16_slow_fallback
    tbnz w14, #24, fp16_slow_fallback
    tbnz w14, #26, fp16_slow_fallback
.endm

/* Bail to `slow_fp16` if any halfword lane in v0 or v1 is NaN. */
.macro fp16_check_nan2
    movi  v6.8h, #0x80, lsl #8
    bic   v7.16b, v0.16b, v6.16b
    bic   v16.16b, v1.16b, v6.16b
    umax  v7.8h, v7.8h, v16.8h
    umaxv h7, v7.8h
    fmov  w13, s7
    add   w13, w13, #0x3ff
    tbnz  w13, #15, fp16_slow_fallback
.endm

/* Bail to `slow_fp16` if any halfword lane in v0, v1, or v2 is NaN. */
.macro fp16_check_nan3
    movi  v6.8h, #0x80, lsl #8
    bic   v7.16b, v0.16b, v6.16b
    bic   v16.16b, v1.16b, v6.16b
    bic   v17.16b, v2.16b, v6.16b
    umax  v7.8h, v7.8h, v16.8h
    umax  v7.8h, v7.8h, v17.8h
    umaxv h7, v7.8h
    fmov  w13, s7
    add   w13, w13, #0x3ff
    tbnz  w13, #15, fp16_slow_fallback
.endm

/* Load by-element FP16 broadcast into v1 (`Rm = insn[19:16]`, `idx = H:L:M`). */
.macro fp16_load_elem_broadcast
    ubfx w11, w8, #16, #4
    add  x11, x12, x11, lsl #4
    ubfx w14, w8, #20, #1
    ubfx w15, w8, #21, #1
    orr  w14, w14, w15, lsl #1
    ubfx w15, w8, #11, #1
    orr  w14, w14, w15, lsl #2
    add  x11, x11, x14, lsl #1
    ld1r {v1.8h}, [x11]
.endm

.macro fp16_vec_bin name, op, is_q, is_elem
.gadget \name
    fp16_check_fpcr
    mov  w8, w22
    insn_load_vd_vn_vm
  .if \is_q
    ldr  q0, [x10]
  .else
    ldr  d0, [x10]
  .endif
  .if \is_elem
    fp16_load_elem_broadcast
  .elseif \is_q
    ldr  q1, [x11]
  .else
    ldr  d1, [x11]
  .endif
    fp16_check_nan2
    fcvtl  v2.4s, v0.4h
    fcvtl  v3.4s, v1.4h
    \op    v2.4s, v2.4s, v3.4s
    fcvtn  v4.4h, v2.4s
  .if \is_q
    fcvtl2 v2.4s, v0.8h
    fcvtl2 v3.4s, v1.8h
    \op    v2.4s, v2.4s, v3.4s
    fcvtn2 v4.8h, v2.4s
  .endif
    step
    str  q4, [x17]
    jump x9
.endm

fp16_vec_bin fp16_fadd_q,   fadd,   1, 0
fp16_vec_bin fp16_fadd_d,   fadd,   0, 0
fp16_vec_bin fp16_fsub_q,   fsub,   1, 0
fp16_vec_bin fp16_fsub_d,   fsub,   0, 0
fp16_vec_bin fp16_fmul_q,   fmul,   1, 0
fp16_vec_bin fp16_fmul_d,   fmul,   0, 0
fp16_vec_bin fp16_fmul_eq,  fmul,   1, 1
fp16_vec_bin fp16_fmul_ed,  fmul,   0, 1
fp16_vec_bin fp16_fmax_q,   fmax,   1, 0
fp16_vec_bin fp16_fmax_d,   fmax,   0, 0
fp16_vec_bin fp16_fmin_q,   fmin,   1, 0
fp16_vec_bin fp16_fmin_d,   fmin,   0, 0
fp16_vec_bin fp16_fmaxnm_q, fmaxnm, 1, 0
fp16_vec_bin fp16_fmaxnm_d, fmaxnm, 0, 0
fp16_vec_bin fp16_fminnm_q, fminnm, 1, 0
fp16_vec_bin fp16_fminnm_d, fminnm, 0, 0

.macro fp16_vec_fma name, op, is_q, is_elem
.gadget \name
    fp16_check_fpcr
    mov  w8, w22
    insn_load_vd_vn_vm
  .if \is_q
    ldr  q0, [x10]
    ldr  q2, [x17]
  .else
    ldr  d0, [x10]
    ldr  d2, [x17]
  .endif
  .if \is_elem
    fp16_load_elem_broadcast
  .elseif \is_q
    ldr  q1, [x11]
  .else
    ldr  d1, [x11]
  .endif
    fp16_check_nan3
    // Low 4 half lanes via exact FP64 FMA + round-to-odd narrow.
    fcvtl  v18.4s, v0.4h
    fcvtl  v19.4s, v1.4h
    fcvtl  v20.4s, v2.4h
    fcvtl  v3.2d,  v18.2s
    fcvtl2 v4.2d,  v18.4s
    fcvtl  v5.2d,  v19.2s
    fcvtl2 v6.2d,  v19.4s
    fcvtl  v7.2d,  v20.2s
    fcvtl2 v16.2d, v20.4s
    \op    v7.2d,  v3.2d, v5.2d
    \op    v16.2d, v4.2d, v6.2d
    fcvtxn  v20.2s, v7.2d
    fcvtxn2 v20.4s, v16.2d
    fcvtn   v21.4h, v20.4s
  .if \is_q
    // High 4 half lanes.
    fcvtl2 v18.4s, v0.8h
    fcvtl2 v19.4s, v1.8h
    fcvtl2 v20.4s, v2.8h
    fcvtl  v3.2d,  v18.2s
    fcvtl2 v4.2d,  v18.4s
    fcvtl  v5.2d,  v19.2s
    fcvtl2 v6.2d,  v19.4s
    fcvtl  v7.2d,  v20.2s
    fcvtl2 v16.2d, v20.4s
    \op    v7.2d,  v3.2d, v5.2d
    \op    v16.2d, v4.2d, v6.2d
    fcvtxn  v20.2s, v7.2d
    fcvtxn2 v20.4s, v16.2d
    fcvtn2  v21.8h, v20.4s
  .endif
    step
    str  q21, [x17]
    jump x9
.endm

fp16_vec_fma fp16_fmla_q,  fmla, 1, 0
fp16_vec_fma fp16_fmla_d,  fmla, 0, 0
fp16_vec_fma fp16_fmls_q,  fmls, 1, 0
fp16_vec_fma fp16_fmls_d,  fmls, 0, 0
fp16_vec_fma fp16_fmla_eq, fmla, 1, 1
fp16_vec_fma fp16_fmla_ed, fmla, 0, 1
fp16_vec_fma fp16_fmls_eq, fmls, 1, 1
fp16_vec_fma fp16_fmls_ed, fmls, 0, 1

/* Scalar FP16 binary ops: fadd, fsub, fmul, fmax, fmin, fmaxnm, fminnm. */
.macro fp16_scalar_bin name, op
.gadget \name
    fp16_check_fpcr
    mov  w8, w22
    insn_load_vd_vn_vm
    ldr  h0, [x10]
    ldr  h1, [x11]
    fmov w13, s0
    fmov w14, s1
    and  w13, w13, #0x7fff
    and  w14, w14, #0x7fff
    add  w13, w13, #0x3ff
    add  w14, w14, #0x3ff
    orr  w13, w13, w14
    tbnz w13, #15, fp16_slow_fallback
    fcvt s0, h0
    fcvt s1, h1
    \op  s0, s0, s1
    fcvt h0, s0
    step
    str  q0, [x17]
    jump x9
.endm

fp16_scalar_bin fp16_fadd_h,   fadd
fp16_scalar_bin fp16_fsub_h,   fsub
fp16_scalar_bin fp16_fmul_h,   fmul
fp16_scalar_bin fp16_fmax_h,   fmax
fp16_scalar_bin fp16_fmin_h,   fmin
fp16_scalar_bin fp16_fmaxnm_h, fmaxnm
fp16_scalar_bin fp16_fminnm_h, fminnm

/* Scalar FP16 3-source FMA: fmadd, fmsub, fnmadd, fnmsub. */
.macro fp16_scalar_fma3 name, op
.gadget \name
    fp16_check_fpcr
    mov  w8, w22
    insn_load_vd_vn_vm
    ubfx w13, w8, #10, #5
    add  x13, x12, x13, lsl #4
    ldr  h0, [x10]
    ldr  h1, [x11]
    ldr  h2, [x13]
    fmov w13, s0
    fmov w14, s1
    fmov w15, s2
    and  w13, w13, #0x7fff
    and  w14, w14, #0x7fff
    and  w15, w15, #0x7fff
    add  w13, w13, #0x3ff
    add  w14, w14, #0x3ff
    add  w15, w15, #0x3ff
    orr  w13, w13, w14
    orr  w13, w13, w15
    tbnz w13, #15, fp16_slow_fallback
    fcvt d0, h0
    fcvt d1, h1
    fcvt d2, h2
    \op  d0, d0, d1, d2
    fcvt h0, d0
    step
    str  q0, [x17]
    jump x9
.endm

fp16_scalar_fma3 fp16_fmadd_h,  fmadd
fp16_scalar_fma3 fp16_fmsub_h,  fmsub
fp16_scalar_fma3 fp16_fnmadd_h, fnmadd
fp16_scalar_fma3 fp16_fnmsub_h, fnmsub

/* Pure bitwise FP16 FABS / FNEG (independent of FPCR, FPSR, and NaNs). */
.gadget fp16_fabs_q
    feat_begin
    movi v6.8h, #0x80, lsl #8
    bic  v0.16b, v0.16b, v6.16b
    feat_end

.gadget fp16_fabs_d
    add  x10, _cpu, w22, uxtw
    ldr  d0, [x10]
    movi v6.4h, #0x80, lsl #8
    bic  v0.8b, v0.8b, v6.8b
    feat_end

.gadget fp16_fabs_h
    add  x10, _cpu, w22, uxtw
    ldr  h0, [x10]
    fmov w13, s0
    bic  w13, w13, #0x8000
    fmov s0, w13
    feat_end

.gadget fp16_fneg_q
    feat_begin
    movi v6.8h, #0x80, lsl #8
    eor  v0.16b, v0.16b, v6.16b
    feat_end

.gadget fp16_fneg_d
    add  x10, _cpu, w22, uxtw
    ldr  d0, [x10]
    movi v6.4h, #0x80, lsl #8
    eor  v0.8b, v0.8b, v6.8b
    feat_end

.gadget fp16_fneg_h
    add  x10, _cpu, w22, uxtw
    ldr  h0, [x10]
    fmov w13, s0
    eor  w13, w13, #0x8000
    fmov s0, w13
    feat_end

/*
 * SB: the speculation barrier. The host is ARMv8.0 and has no `sb`, and the
 * architecture defines `dsb` then `isb` as its equivalent: nothing after the
 * `isb` executes, speculatively or not, until everything before the `dsb` has
 * completed. It is what a guest asks for when it uses SB to bound a
 * Spectre-style speculation window, and the host's own speculation is what
 * matters here, since the guest's instructions are data to the gadgets.
 */
.gadget sb
    dsb sy
    isb
    gret
