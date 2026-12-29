/*
 * The gadgets around the vector instructions, which crates/asbestos/vector lists and
 * the build script writes vector.S from: a macro for each `Shape`, which is what the
 * instruction reads and writes. The instruction is on v0 to v3, and x10.
 *
 * The operand word is the one at the top of control.S. A vector register's place is
 * in sixteens in it, and the third source is where an immediate is.
 */

#include "gadgets.h"

/*
 * Around the gadgets of a shape. They are found by counting, so they are all of a
 * size, and `gen` divides to know it.
 */
.macro gadgets_from name
    .global NAME(\name)
    .p2align 4
    NAME(\name) :
.endm
.macro gadgets_to name
    .global NAME(\name\()_end)
    NAME(\name\()_end) :
.endm

/*
 * Base-only `[Xn]` addressing for every 128-bit `ldr q`/`str q` on `_cpu`:
 * Apple Silicon only hits fast 128-bit store-to-load forwarding on base-only
 * loads and stores; register-offset forms (`[_cpu, w22, uxtw]` or
 * `[_cpu, x12, lsl #4]`) suffer a full ~10-cycle store-forwarding stall on
 * back-to-back vector register dependencies.
 *
 * Non-accumulator shapes load their first source into `q0` (`vector_begin`) and
 * write their result from `q0` (`vector_end`), so `Gen::start_at` can enter at
 * `+8` to skip `vector_begin` when the previous gadget left that register live
 * in `q0`. Accumulator shapes (`one_kept`, `two_kept`, `usra`/`ssra`) begin
 * with `vector_kept` (12 bytes loading `q0`) so `Gen::start_at` can enter at
 * `+12` when the accumulator register is already live in `q0`.
 */
.macro vector_begin
    add x11, _cpu, w22, uxtw
    ldr q0, [x11]
.endm
.macro vector_begin_v1
    add x11, _cpu, w22, uxtw
    ldr q1, [x11]
.endm
.macro vector_second
    ubfx x11, _ops, #32, #8
    add x11, _cpu, x11, lsl #4
    ldr q2, [x11]
.endm
.macro vector_third
    lsr x13, _ops, #48
    add x13, _cpu, x13, lsl #4
    ldr q3, [x13]
.endm
/* Where v0 goes, and what is there if it is an operand too. */
.macro vector_kept
    ubfx x12, _ops, #40, #8
    add x12, _cpu, x12, lsl #4
    ldr q0, [x12]
.endm
.macro vector_end_kept
    step
    str q0, [x12]
    jump x9
    .p2align 4
.endm
.macro vector_end
    ubfx x12, _ops, #40, #8
    add x12, _cpu, x12, lsl #4
    vector_end_kept
.endm

.macro one op:vararg
    vector_begin
    \op
    vector_end
.endm
.macro one_kept op:vararg
    vector_kept
    vector_begin_v1
    \op
    vector_end
.endm
.macro two op:vararg
    vector_begin
    vector_second
    \op
    vector_end
.endm
.macro two_kept op:vararg
    vector_kept
    vector_begin_v1
    vector_second
    \op
    vector_end
.endm
.macro three op:vararg
    vector_begin
    vector_second
    vector_third
    \op
    vector_end
.endm
.macro to_general op:vararg
    vector_begin
    \op
    result
    .p2align 4
.endm
.macro from_general op:vararg
    first
    \op
    vector_end
.endm
.macro compare op:vararg
    vector_begin
    vector_second
    \op
    store_flags
    gret
    .p2align 4
.endm
.macro compare_zero op:vararg
    vector_begin
    \op
    store_flags
    gret
    .p2align 4
.endm
.macro by_amount op:vararg
    vector_begin
    lsr x11, _ops, #48
    dup v2.16b, w11
    \op
    vector_end
.endm

/*
 * And what is not one instruction.
 */
.text

/*
 * Part of a vector register, or of a general one, into a whole one: the scalar moves,
 * MOV of a vector, and DUP of an element into a scalar. The rest of it is cleared.
 */
.macro make_vector_move bits, r
.gadget vector_move_\bits
    add x11, _cpu, w22, uxtw
    ldr \r\()0, [x11]
    vector_end
.endm
make_vector_move 8, b
make_vector_move 16, h
make_vector_move 32, s
make_vector_move 64, d
make_vector_move 128, q

/*
 * An element, to where the immediate says, and nothing else: INS. From an element or
 * a general register, which are both a place that starts with it.
 */
.macro make_insert bits, load, store, r
.gadget vector_insert_\bits
    \load \r, [_cpu, w22, uxtw]
    lsr x12, _ops, #48
    \store \r, [_cpu, x12]
    gret
.endm
make_insert 8, ldrb, strb, w10
make_insert 16, ldrh, strh, w10
make_insert 32, ldr, str, w10
make_insert 64, ldr, str, x10

/* An element into all of them: DUP, and the second operand of an instruction by element. */
.macro make_replicate arrangement
.gadget vector_replicate_\arrangement
    add x11, _cpu, w22, uxtw
    ld1r {v0.\arrangement}, [x11]
    vector_end
.endm
.irp arrangement, 8b, 16b, 4h, 8h, 2s, 4s, 2d
    make_replicate \arrangement
.endr

/* MOVI, FMOV. Code stream: [gadget][where][the lower half][the upper half] */
.gadget vector_constant
    ldp x8, x11, [_pc], #16
    add x12, _cpu, _ops
    stp x8, x11, [x12]
    gret

/*
 * SLI and SRI: shifted, and put in without the bits that were shifted in.
 * Code stream: [gadget][ops, with the amount][the bits of a lane that are taken]
 */
.macro make_shift_insert arrangement, bytes
.gadget vector_shift_insert_\arrangement
    ldr x13, [_pc], #8
    vector_begin_v1
    lsr x11, _ops, #48
    dup v2.16b, w11
    ushl v1.\arrangement, v1.\arrangement, v2.\arrangement
    dup v2.2d, x13
    vector_kept
    bit v0.\bytes, v1.\bytes, v2.\bytes
    vector_end_kept
.endm
make_shift_insert 8b, 8b
make_shift_insert 16b, 16b
make_shift_insert 4h, 8b
make_shift_insert 8h, 16b
make_shift_insert 2s, 8b
make_shift_insert 4s, 16b
make_shift_insert 2d, 16b
.gadget vector_shift_insert_1d
    ldr x13, [_pc], #8
    vector_begin_v1
    lsr x11, _ops, #48
    dup v2.16b, w11
    ushl d1, d1, d2
    fmov d2, x13
    vector_kept
    bit v0.8b, v1.8b, v2.8b
    vector_end_kept

/*
 * USRA, SSRA, URSRA and SRSRA: shift right and accumulate into Vd in one gadget.
 * Code stream: [gadget][ops, with negative shift amount in bits 48..63]
 */
.macro make_shift_add name, shift, arrangement
.gadget vector_\name\()_\arrangement
    vector_kept
    vector_begin_v1
    lsr x11, _ops, #48
    dup v2.16b, w11
    \shift v1.\arrangement, v1.\arrangement, v2.\arrangement
    add v0.\arrangement, v0.\arrangement, v1.\arrangement
    vector_end
.endm
.macro make_shift_add_group name, shift
    make_shift_add \name, \shift, 8b
    make_shift_add \name, \shift, 16b
    make_shift_add \name, \shift, 4h
    make_shift_add \name, \shift, 8h
    make_shift_add \name, \shift, 2s
    make_shift_add \name, \shift, 4s
    make_shift_add \name, \shift, 2d
.gadget vector_\name\()_1d
    vector_kept
    vector_begin_v1
    lsr x11, _ops, #48
    dup v2.16b, w11
    \shift d1, d1, d2
    add d0, d0, d1
    vector_end
.endm
make_shift_add_group ssra,  sshl
make_shift_add_group usra,  ushl
make_shift_add_group srsra, srshl
make_shift_add_group ursra, urshl

/*
 * Fused NEON lane rotate: SHL + SRI, SHL + USRA, or USHR + SLI with
 * complementary shifts on the same source (Vd != Vn).
 * Code stream: [gadget][ops: imm[7:0] = +k (left), imm[15:8] = -(bits - k) (right)]
 */
.macro make_rotl arrangement, bytes
.gadget vector_rotl_\arrangement
    vector_begin
    ubfx x11, _ops, #48, #8
    lsr x13, _ops, #56
    dup v2.16b, w11
    dup v3.16b, w13
    ushl v1.\arrangement, v0.\arrangement, v3.\arrangement
    ushl v0.\arrangement, v0.\arrangement, v2.\arrangement
    orr v0.\bytes, v0.\bytes, v1.\bytes
    vector_end
.endm
make_rotl 8b,  8b
make_rotl 16b, 16b
make_rotl 4h,  8b
make_rotl 8h,  16b
make_rotl 2s,  8b
make_rotl 4s,  16b
make_rotl 2d,  16b
.gadget vector_rotl_1d
    vector_begin
    ubfx x11, _ops, #48, #8
    lsr x13, _ops, #56
    dup v2.16b, w11
    dup v3.16b, w13
    ushl d1, d0, d3
    ushl d0, d0, d2
    orr v0.8b, v0.8b, v1.8b
    vector_end

/*
 * Inline ARMv8.0-A SHA-3 (FEAT_SHA3): EOR3, BCAX, RAX1 and XAR built purely
 * from baseline AdvSIMD instructions (preserving the Apple A9 ISA floor).
 * Code stream:
 *   EOR3/BCAX: [gadget][ops: Vn, Vm/2, Vd/2, Va/16]
 *   RAX1:      [gadget][ops: Vn, Vm/2, Vd/2, 0]
 *   XAR (r>0): [gadget][ops: Vn, Vm/2, Vd/2, (-r) | ((64 - r) << 8)]
 */
.gadget vector_eor3
    vector_begin
    vector_second
    vector_third
    eor v0.16b, v0.16b, v2.16b
    eor v0.16b, v0.16b, v3.16b
    vector_end

.gadget vector_bcax
    vector_begin
    vector_second
    vector_third
    bic v1.16b, v2.16b, v3.16b
    eor v0.16b, v0.16b, v1.16b
    vector_end

.gadget vector_rax1
    vector_begin
    vector_second
    shl v1.2d, v2.2d, #1
    usra v1.2d, v2.2d, #63
    eor v0.16b, v0.16b, v1.16b
    vector_end

.gadget vector_xar
    vector_begin
    vector_second
    eor v0.16b, v0.16b, v2.16b
    ubfx x11, _ops, #48, #8
    lsr x13, _ops, #56
    dup v2.16b, w11
    dup v3.16b, w13
    ushl v1.2d, v0.2d, v3.2d
    ushl v0.2d, v0.2d, v2.2d
    orr v0.16b, v0.16b, v1.16b
    vector_end

/*
 * TBL and TBX with a table of two to four registers that are next to each other in
 * the frame. One that goes on at v0 is a `slow_call`.
 */
.macro make_table registers, list:vararg
.irp op, tbl, tbx
.irp arrangement, 8b, 16b
    make_table_op \op, \registers, \arrangement, \list
.endr
.endr
.endm
.macro make_table_op op, registers, arrangement, list:vararg
.gadget vector_\op\()_\registers\()_\arrangement
    add x8, _cpu, w22, uxtw
    ld1 {\list}, [x8]
    vector_second
    vector_kept
    \op v0.\arrangement, {\list}, v2.\arrangement
    vector_end_kept
.endm
make_table 2, v4.16b, v5.16b
make_table 3, v4.16b, v5.16b, v6.16b
make_table 4, v4.16b, v5.16b, v6.16b, v7.16b

/* FCSEL: a gadget a condition, as for CSEL. */
.irp cond, eq, ne, cs, cc, mi, pl, vs, vc, hi, ls, ge, lt, gt, le
.gadget fcsel_s_\cond
    vector_begin
    vector_second
    load_flags
    fcsel s0, s0, s2, \cond
    vector_end
.gadget fcsel_d_\cond
    vector_begin
    vector_second
    load_flags
    fcsel d0, d0, d2, \cond
    vector_end
.endr

/*
 * FCCMP is the comparison if the condition holds, and otherwise the flags it is given
 * and past the comparison, which is the next gadget and one operand word.
 * Code stream: [gadget][flags]
 */
.irp cond, eq, ne, cs, cc, mi, pl, vs, vc, hi, ls, ge, lt, gt, le
.gadget unless_\cond
    load_flags
    b.\cond 1f
    str w22, [_cpu, #CPU_nzcv]
    add _pc, _pc, #16
1:  gret
.endr
