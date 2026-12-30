//! The instructions beyond ARMv8.0 that a guest may use once it is told the CPU
//! has them.
//!
//! # Why a module of its own, and why it is asked first
//!
//! Each of these is an encoding one of the class decoders either refuses or does
//! not know, and `step.rs` offers every instruction here before them. A feature
//! is the whole set of its encodings, and the rule for advertising one
//! (`asbestos_features::caps`) is that **all** of them execute, so keeping them
//! in one place is what makes that checkable.
//!
//! The hot vector/FP16 gadgets are `asbestos/guest-arm64/gadgets-aarch64/features.S`,
//! assembled with `.arch armv8-a+crypto`: the host is an iPhone from the iOS 13
//! floor and has none of these features natively. Cold instructions (FlagM, DIT,
//! JSCVT, FRINTTS, BF16, and uncommon FP16 ops) run as `slow_call`s into
//! `asbestos_features::slow`.

use crate::gadgets::*;
use crate::{DECODED, Gadget, Gen, slot};
use std::ffi::c_int;

gadgets! {
    gadget_fcadd_d_90,
    gadget_fcadd_d_270,
    gadget_fcadd_s_d_90,
    gadget_fcadd_s_d_270,
    gadget_fcadd_s_q_90,
    gadget_fcadd_s_q_270,
    gadget_fcmla_d_0,
    gadget_fcmla_d_90,
    gadget_fcmla_d_180,
    gadget_fcmla_d_270,
    gadget_fcmla_s_d_0,
    gadget_fcmla_s_d_90,
    gadget_fcmla_s_d_180,
    gadget_fcmla_s_d_270,
    gadget_fcmla_s_elem_0,
    gadget_fcmla_s_elem_90,
    gadget_fcmla_s_elem_180,
    gadget_fcmla_s_elem_270,
    gadget_fcmla_s_q_0,
    gadget_fcmla_s_q_90,
    gadget_fcmla_s_q_180,
    gadget_fcmla_s_q_270,
    gadget_fp16_fabs_d,
    gadget_fp16_fabs_h,
    gadget_fp16_fabs_q,
    gadget_fp16_fadd_d,
    gadget_fp16_fadd_h,
    gadget_fp16_fadd_q,
    gadget_fp16_fmadd_h,
    gadget_fp16_fmax_d,
    gadget_fp16_fmax_h,
    gadget_fp16_fmax_q,
    gadget_fp16_fmaxnm_d,
    gadget_fp16_fmaxnm_h,
    gadget_fp16_fmaxnm_q,
    gadget_fp16_fmin_d,
    gadget_fp16_fmin_h,
    gadget_fp16_fmin_q,
    gadget_fp16_fminnm_d,
    gadget_fp16_fminnm_h,
    gadget_fp16_fminnm_q,
    gadget_fp16_fmla_d,
    gadget_fp16_fmla_ed,
    gadget_fp16_fmla_eq,
    gadget_fp16_fmla_q,
    gadget_fp16_fmls_d,
    gadget_fp16_fmls_ed,
    gadget_fp16_fmls_eq,
    gadget_fp16_fmls_q,
    gadget_fp16_fmsub_h,
    gadget_fp16_fmul_d,
    gadget_fp16_fmul_ed,
    gadget_fp16_fmul_eq,
    gadget_fp16_fmul_h,
    gadget_fp16_fmul_q,
    gadget_fp16_fneg_d,
    gadget_fp16_fneg_h,
    gadget_fp16_fneg_q,
    gadget_fp16_fnmadd_h,
    gadget_fp16_fnmsub_h,
    gadget_fp16_fsub_d,
    gadget_fp16_fsub_h,
    gadget_fp16_fsub_q,
    gadget_rdm_h_misc,
    gadget_rdm_h_q_add,
    gadget_rdm_h_q_sub,
    gadget_rdm_s_misc,
    gadget_rdm_s_q_add,
    gadget_rdm_s_q_sub,
    gadget_sb,
    gadget_sdot_elem_d,
    gadget_sdot_elem_q,
    gadget_sdot_vec_d,
    gadget_sdot_vec_q,
    gadget_smmla,
    gadget_sudot_elem_d,
    gadget_sudot_elem_q,
    gadget_udot_elem_d,
    gadget_udot_elem_q,
    gadget_udot_vec_d,
    gadget_udot_vec_q,
    gadget_ummla,
    gadget_usdot_elem_d,
    gadget_usdot_elem_q,
    gadget_usdot_vec_d,
    gadget_usdot_vec_q,
    gadget_usmmla,
}

/// Emit a vector feature gadget using `vector.h`'s operand-word layout and
/// record `rd` as live in `q0` so subsequent vector ops can forward it.
#[inline]
fn emit_vop(g: &mut Gen, gadget: Gadget, rn: u32, rm: u32, rd: u32, imm: u16) {
    let dest = slot::vector(rd);
    g.start(gadget, slot::ops(slot::vector(rn), slot::vector(rm) / 2, dest / 2, imm));
    g.left_in_vvalue(Some(dest));
}

/// Decode one instruction of a feature, or `None` if it is not one.
#[cfg(test)]
pub(crate) fn decode(g: &mut Gen, insn: u32) -> Option<c_int> {
    match (insn >> 25) & 0xf {
        0b0100 | 0b0110 | 0b1100 | 0b1110 => lrcpc(g, insn),
        0b0111 | 0b1111 => simd_fp(g, insn),
        0b0101 | 0b1101 => flagm_reg(g, insn),
        0b1010 | 0b1011 => system(g, insn),
        _ => None,
    }
}

// ---------------------------------------------------------------------------
// LRCPC and LRCPC2
// ---------------------------------------------------------------------------

/// `LDAPR`, `LDAPUR*` and `STLUR*`.
///
/// Not every host has them, so `LDAPR` and `LDAPUR` are `LDAR`, which is the stronger of
/// the two orderings, and `STLUR` is `STLR` (`atomics.rs`). The sign-extending forms
/// load through `LDAR` too (keeping single-copy atomicity and 16-byte granule checks)
/// and then sign-extend the destination register in place.
///
/// A fault goes through the same load and store gadgets as any other access, so
/// `fault_code_pc` is recorded by the shared exit.
pub(crate) fn lrcpc(g: &mut Gen, insn: u32) -> Option<c_int> {
    let size = insn >> 30;
    let rn = (insn >> 5) & 0x1f;
    let rt = insn & 0x1f;

    // LDAPR Wt/Xt, [Xn]: `size 111000 1 0 1 11111 1 100 00 Rn Rt`.
    if insn & 0x3fff_fc00 == 0x38bf_c000 {
        g.load_acquire(size, rn, rt, 0);
        return Some(DECODED);
    }

    // LDAPUR/STLUR: `size 011001 opc 0 imm9 00 Rn Rt`.
    if insn & 0x3f20_0c00 == 0x1900_0000 {
        let opc = (insn >> 22) & 3;
        let offset = (((insn >> 12) & 0x1ff) as i16) << 7 >> 7;
        // Which (size, opc) are allocated: the sign-extending loads exist for
        // bytes and halfwords to either width and for a word to 64 only, and a
        // doubleword has just the store and the load.
        if size == 3 && opc > 1 || size == 2 && opc == 3 {
            return None;
        }
        match opc {
            0 => g.store_release(size, rn, rt, offset),
            1 => g.load_acquire(size, rn, rt, offset),
            // The sign-extending loads to 64 (`opc == 2`) and to 32 (`opc == 3`) bits.
            _ => {
                g.load_acquire(size, rn, rt, offset);
                if rt != 31 {
                    let ext = match (size, opc) {
                        (0, 2) => gadget_move_sxtb_64,
                        (0, 3) => gadget_move_sxtb_32,
                        (1, 2) => gadget_move_sxth_64,
                        (1, 3) => gadget_move_sxth_32,
                        (2, 2) => gadget_move_sxtw,
                        _ => unreachable!("checked above"),
                    };
                    let reg = slot::dest(rt);
                    // `ext` begins with a sign-extending load (`ldrsb`/`ldrsh`/`ldrsw`)
                    // rather than `first`, so it must never skip its first instruction.
                    g.left_in_value(None);
                    g.op(ext, reg, 0, reg, 0);
                }
            }
        }
        return Some(DECODED);
    }
    None
}

// ---------------------------------------------------------------------------
// SIMD and floating point
// ---------------------------------------------------------------------------

pub(crate) fn simd_fp(g: &mut Gen, insn: u32) -> Option<c_int> {
    // FJCVTZS Wd, Dn (FEAT_JSCVT): `0 0 0 11110 01 1 11 110 000000 Rn Rd`.
    if insn & 0xffff_fc00 == 0x1e7e_0000 {
        g.slow_call(asbestos_features::slow::slow_fjcvtzs, insn as u64);
        return Some(DECODED);
    }
    // SDOT and UDOT (FEAT_DotProd), vector: `0 Q U 01110 10 0 Rm 100101 Rn Rd`,
    // and by element: `0 Q U 01111 10 L M Rm 1110 H 0 Rn Rd`. U picks unsigned.
    if insn & 0x9fe0_fc00 == 0x0e80_9400 {
        let rd = insn & 0x1f;
        let rn = (insn >> 5) & 0x1f;
        let rm = (insn >> 16) & 0x1f;
        let gadget: Gadget = match (insn >> 29 & 1 != 0, insn >> 30 & 1 != 0) {
            (false, true) => gadget_sdot_vec_q,
            (false, false) => gadget_sdot_vec_d,
            (true, true) => gadget_udot_vec_q,
            (true, false) => gadget_udot_vec_d,
        };
        emit_vop(g, gadget, rn, rm, rd, 0);
        return Some(DECODED);
    }
    if insn & 0x9fc0_f400 == 0x0f80_e000 {
        let rd = insn & 0x1f;
        let rn = (insn >> 5) & 0x1f;
        let rm = (insn >> 16) & 0x1f;
        let idx = ((insn >> 11) & 1) << 1 | ((insn >> 21) & 1);
        let gadget: Gadget = match (insn >> 29 & 1 != 0, insn >> 30 & 1 != 0) {
            (false, true) => gadget_sdot_elem_q,
            (false, false) => gadget_sdot_elem_d,
            (true, true) => gadget_udot_elem_q,
            (true, false) => gadget_udot_elem_d,
        };
        emit_vop(g, gadget, rn, rm, rd, (idx * 4) as u16);
        return Some(DECODED);
    }
    // Half-precision arithmetic (FEAT_FP16), before FCMA's `size = 01` refusal.
    match asbestos_features::fp16::decode(insn) {
        asbestos_features::fp16::Decoded::Mine(inst) => {
            emit_fp16(g, &inst, insn);
            return Some(DECODED);
        }
        asbestos_features::fp16::Decoded::Undefined => return Some(g.undefined()),
        asbestos_features::fp16::Decoded::NotMine => {}
    }
    // BF16: BFDOT, BFMMLA, BFMLALB/T, BFCVT, BFCVTN(2).
    if let Some(word) = asbestos_features::bf16::pack(insn) {
        g.slow_call(asbestos_features::slow::slow_bf16, word);
        return Some(DECODED);
    }
    if let Some(r) = i8mm(g, insn) {
        return Some(r);
    }
    if let Some(r) = fcma(g, insn) {
        return Some(r);
    }
    if let Some(r) = frintts(g, insn) {
        return Some(r);
    }
    rdm(g, insn)
}

/// Dispatch FEAT_FP16 instructions: hot arithmetic ops use ARMv8.0-A widened
/// hardware gadgets in `features.S` (falling back to `slow_fp16` on FZ16/FZ/AHP
/// or NaN inputs), pure bitwise `FABS`/`FNEG` run unconditionally in hardware,
/// and remaining ops run via `slow_call(slow_fp16)`.
fn emit_fp16(g: &mut Gen, inst: &asbestos_features::fp16::Inst, insn: u32) {
    use asbestos_features::fp16::{Bin, Op, Shape, Un};
    match (inst.op, inst.shape, inst.elem) {
        (Op::Un(Un::Abs), Shape::V8, false) => {
            emit_vop(g, gadget_fp16_fabs_q, inst.rn as u32, 0, inst.rd as u32, 0);
            return;
        }
        (Op::Un(Un::Abs), Shape::V4, false) => {
            emit_vop(g, gadget_fp16_fabs_d, inst.rn as u32, 0, inst.rd as u32, 0);
            return;
        }
        (Op::Un(Un::Abs), Shape::Scalar, false) => {
            emit_vop(g, gadget_fp16_fabs_h, inst.rn as u32, 0, inst.rd as u32, 0);
            return;
        }
        (Op::Un(Un::Neg), Shape::V8, false) => {
            emit_vop(g, gadget_fp16_fneg_q, inst.rn as u32, 0, inst.rd as u32, 0);
            return;
        }
        (Op::Un(Un::Neg), Shape::V4, false) => {
            emit_vop(g, gadget_fp16_fneg_d, inst.rn as u32, 0, inst.rd as u32, 0);
            return;
        }
        (Op::Un(Un::Neg), Shape::Scalar, false) => {
            emit_vop(g, gadget_fp16_fneg_h, inst.rn as u32, 0, inst.rd as u32, 0);
            return;
        }
        _ => {}
    }

    let fast: Option<Gadget> = match (inst.op, inst.shape, inst.elem) {
        (Op::Bin(Bin::Add), Shape::V8, false) => Some(gadget_fp16_fadd_q),
        (Op::Bin(Bin::Add), Shape::V4, false) => Some(gadget_fp16_fadd_d),
        (Op::Bin(Bin::Add), Shape::Scalar, false) => Some(gadget_fp16_fadd_h),
        (Op::Bin(Bin::Sub), Shape::V8, false) => Some(gadget_fp16_fsub_q),
        (Op::Bin(Bin::Sub), Shape::V4, false) => Some(gadget_fp16_fsub_d),
        (Op::Bin(Bin::Sub), Shape::Scalar, false) => Some(gadget_fp16_fsub_h),
        (Op::Bin(Bin::Mul), Shape::V8, false) => Some(gadget_fp16_fmul_q),
        (Op::Bin(Bin::Mul), Shape::V4, false) => Some(gadget_fp16_fmul_d),
        (Op::Bin(Bin::Mul), Shape::V8, true) => Some(gadget_fp16_fmul_eq),
        (Op::Bin(Bin::Mul), Shape::V4, true) => Some(gadget_fp16_fmul_ed),
        (Op::Bin(Bin::Mul), Shape::Scalar, false) => Some(gadget_fp16_fmul_h),
        (Op::Bin(Bin::Max), Shape::V8, false) => Some(gadget_fp16_fmax_q),
        (Op::Bin(Bin::Max), Shape::V4, false) => Some(gadget_fp16_fmax_d),
        (Op::Bin(Bin::Max), Shape::Scalar, false) => Some(gadget_fp16_fmax_h),
        (Op::Bin(Bin::Min), Shape::V8, false) => Some(gadget_fp16_fmin_q),
        (Op::Bin(Bin::Min), Shape::V4, false) => Some(gadget_fp16_fmin_d),
        (Op::Bin(Bin::Min), Shape::Scalar, false) => Some(gadget_fp16_fmin_h),
        (Op::Bin(Bin::MaxNm), Shape::V8, false) => Some(gadget_fp16_fmaxnm_q),
        (Op::Bin(Bin::MaxNm), Shape::V4, false) => Some(gadget_fp16_fmaxnm_d),
        (Op::Bin(Bin::MaxNm), Shape::Scalar, false) => Some(gadget_fp16_fmaxnm_h),
        (Op::Bin(Bin::MinNm), Shape::V8, false) => Some(gadget_fp16_fminnm_q),
        (Op::Bin(Bin::MinNm), Shape::V4, false) => Some(gadget_fp16_fminnm_d),
        (Op::Bin(Bin::MinNm), Shape::Scalar, false) => Some(gadget_fp16_fminnm_h),
        (Op::Mla(false), Shape::V8, false) => Some(gadget_fp16_fmla_q),
        (Op::Mla(false), Shape::V4, false) => Some(gadget_fp16_fmla_d),
        (Op::Mla(false), Shape::V8, true) => Some(gadget_fp16_fmla_eq),
        (Op::Mla(false), Shape::V4, true) => Some(gadget_fp16_fmla_ed),
        (Op::Mla(true), Shape::V8, false) => Some(gadget_fp16_fmls_q),
        (Op::Mla(true), Shape::V4, false) => Some(gadget_fp16_fmls_d),
        (Op::Mla(true), Shape::V8, true) => Some(gadget_fp16_fmls_eq),
        (Op::Mla(true), Shape::V4, true) => Some(gadget_fp16_fmls_ed),
        (Op::Fma3(false, false), Shape::Scalar, false) => Some(gadget_fp16_fmadd_h),
        (Op::Fma3(false, true), Shape::Scalar, false) => Some(gadget_fp16_fmsub_h),
        (Op::Fma3(true, false), Shape::Scalar, false) => Some(gadget_fp16_fnmsub_h),
        (Op::Fma3(true, true), Shape::Scalar, false) => Some(gadget_fp16_fnmadd_h),
        _ => None,
    };

    if let Some(gadget) = fast {
        g.start(gadget, insn as u64);
    } else {
        g.slow_call(asbestos_features::slow::slow_fp16, insn as u64);
    }
}

/// FRINT32Z/X and FRINT64Z/X (FEAT_FRINTTS), scalar single and double
/// (`0 0 0 11110 0 sz 1 0100 op(2) 10000 Rn Rd`) and vector
/// (`0 Q U 01110 0 sz 1 00001 1111 x 10 Rn Rd`: U picks X, bit 12 picks 64).
///
/// The mode word is `crates/asbestos/features::frint::frintts`'s:
/// bits 1:0 the operation, bit 2 double, bit 3 a 128-bit vector, bit 4 scalar.
fn frintts(g: &mut Gen, insn: u32) -> Option<c_int> {
    let mode = if insn & 0xffbe_7c00 == 0x1e28_4000 {
        let op = (insn >> 15) & 3;
        let double = (insn >> 22) & 1;
        op | double << 2 | 16
    } else if insn & 0x9fbf_ec00 == 0x0e21_e800 {
        let op = (insn >> 29) & 1 | ((insn >> 12) & 1) << 1;
        let double = (insn >> 22) & 1;
        let q = (insn >> 30) & 1;
        // `.1d` is reserved.
        if double == 1 && q == 0 {
            return Some(g.undefined());
        }
        op | double << 2 | q << 3
    } else {
        return None;
    };
    g.slow_call(asbestos_features::slow::slow_frintts, insn as u64 | (mode as u64) << 32);
    Some(DECODED)
}

/// I8MM (FEAT_I8MM): `USDOT` vector (`0 Q 0 01110 10 0 Rm 100111 Rn Rd`) and by
/// element (`0 Q 0 01111 10 L M Rm 1111 H 0 Rn Rd`), `SUDOT` by element (the
/// same with `size` 00), and `SMMLA`/`UMMLA`/`USMMLA`
/// (`0 1 U 01110 10 0 Rm 1010 x 1 Rn Rd`, `x` set for the mixed-sign one).
fn i8mm(g: &mut Gen, insn: u32) -> Option<c_int> {
    let rd = insn & 0x1f;
    let rn = (insn >> 5) & 0x1f;
    let rm = (insn >> 16) & 0x1f;
    let q = insn >> 30 & 1 != 0;
    let idx_off = ((((insn >> 11) & 1) << 1 | ((insn >> 21) & 1)) * 4) as u16;
    let (gadget, imm): (Gadget, u16) = if insn & 0xbfe0_fc00 == 0x0e80_9c00 {
        (if q { gadget_usdot_vec_q } else { gadget_usdot_vec_d }, 0)
    } else if insn & 0xbfc0_f400 == 0x0f80_f000 {
        (if q { gadget_usdot_elem_q } else { gadget_usdot_elem_d }, idx_off)
    } else if insn & 0xbfc0_f400 == 0x0f00_f000 {
        (if q { gadget_sudot_elem_q } else { gadget_sudot_elem_d }, idx_off)
    } else if insn & 0xffe0_fc00 == 0x4e80_a400 {
        (gadget_smmla, 0)
    } else if insn & 0xffe0_fc00 == 0x6e80_a400 {
        (gadget_ummla, 0)
    } else if insn & 0xffe0_fc00 == 0x4e80_ac00 {
        (gadget_usmmla, 0)
    } else {
        return None;
    };
    emit_vop(g, gadget, rn, rm, rd, imm);
    Some(DECODED)
}

/// FCMLA and FCADD (FEAT_FCMA), single and double precision.
///
/// FCMLA vector `0 Q 1 01110 size 0 Rm 1 1 0 rot(2) 1 Rn Rd` (rotation at
/// 12:11), FCADD `... 1 1 1 rot 0 1 ...` (rotation at 12) and FCMLA by element
/// `0 Q 1 01111 size L M Rm 0 rot(2) 1 H 0 Rn Rd` (rotation at 14:13).
fn fcma(g: &mut Gen, insn: u32) -> Option<c_int> {
    let size = (insn >> 22) & 3;
    let q = (insn >> 30) & 1;
    let l = (insn >> 21) & 1;
    let rd = insn & 0x1f;
    let rn = (insn >> 5) & 0x1f;
    let rm = (insn >> 16) & 0x1f;

    if insn & 0xbf20_e400 == 0x2e00_c400 {
        let rot = (insn >> 11) & 3;
        let gadget: Gadget = match (size, q, rot) {
            (2, 1, 0) => gadget_fcmla_s_q_0,
            (2, 1, 1) => gadget_fcmla_s_q_90,
            (2, 1, 2) => gadget_fcmla_s_q_180,
            (2, 1, 3) => gadget_fcmla_s_q_270,
            (2, 0, 0) => gadget_fcmla_s_d_0,
            (2, 0, 1) => gadget_fcmla_s_d_90,
            (2, 0, 2) => gadget_fcmla_s_d_180,
            (2, 0, 3) => gadget_fcmla_s_d_270,
            (3, 1, 0) => gadget_fcmla_d_0,
            (3, 1, 1) => gadget_fcmla_d_90,
            (3, 1, 2) => gadget_fcmla_d_180,
            (3, 1, 3) => gadget_fcmla_d_270,
            _ => return Some(g.undefined()),
        };
        emit_vop(g, gadget, rn, rm, rd, 0);
        return Some(DECODED);
    }
    if insn & 0xbf20_ec00 == 0x2e00_e400 {
        let rot270 = (insn >> 12) & 1 != 0;
        let gadget: Gadget = match (size, q, rot270) {
            (2, 1, false) => gadget_fcadd_s_q_90,
            (2, 1, true) => gadget_fcadd_s_q_270,
            (2, 0, false) => gadget_fcadd_s_d_90,
            (2, 0, true) => gadget_fcadd_s_d_270,
            (3, 1, false) => gadget_fcadd_d_90,
            (3, 1, true) => gadget_fcadd_d_270,
            _ => return Some(g.undefined()),
        };
        emit_vop(g, gadget, rn, rm, rd, 0);
        return Some(DECODED);
    }
    if insn & 0xbf00_9400 == 0x2f00_1000 {
        // Only one pair of singles is selectable by H, and only in a 128-bit
        // register: L must be 0 and Q 1.
        if size != 2 || l != 0 || q != 1 {
            return Some(g.undefined());
        }
        let rot = (insn >> 13) & 3;
        let pair_off = (((insn >> 11) & 1) * 8) as u16;
        let gadget: Gadget = match rot {
            0 => gadget_fcmla_s_elem_0,
            1 => gadget_fcmla_s_elem_90,
            2 => gadget_fcmla_s_elem_180,
            _ => gadget_fcmla_s_elem_270,
        };
        emit_vop(g, gadget, rn, rm, rd, pair_off);
        return Some(DECODED);
    }
    None
}

/// SQRDMLAH and SQRDMLSH (FEAT_RDM). All four forms are U=1 and 16- or 32-bit
/// elements; the other sizes are unallocated.
///
/// vector `0 Q 1 01110 size 0 Rm 1000 s 1 Rn Rd`, scalar the same with
/// `01 1 11110`, by element `0 Q 1 01111 size L M Rm 1 1 s 1 1 H 0 Rn Rd` and
/// scalar by element `01 1 11111`; `s` is the subtract bit.
fn rdm(g: &mut Gen, insn: u32) -> Option<c_int> {
    let size = (insn >> 22) & 3;
    // (mode bits: 1 subtract, 2 by element, 4 scalar)
    let mode = if insn & 0xbf20_f400 == 0x2e00_8400 {
        // The subtract bit is the low bit of the opcode, at 11.
        (insn >> 11) & 1
    } else if insn & 0xff20_f400 == 0x7e00_8400 {
        4 | (insn >> 11) & 1
    } else if insn & 0xbf00_d400 == 0x2f00_d000 {
        // By element: opcode 1101 add, 1111 subtract; bit 11 is H there, so
        // the subtract bit is 13.
        2 | (insn >> 13) & 1
    } else if insn & 0xff00_d400 == 0x7f00_d000 {
        6 | (insn >> 13) & 1
    } else {
        return None;
    };
    if size != 1 && size != 2 {
        return Some(g.undefined());
    }
    // Fast branch-free path for 128-bit vector forms (`Q == 1`, not elem/scalar).
    if mode <= 1 && (insn >> 30) & 1 != 0 {
        let rd = insn & 0x1f;
        let rn = (insn >> 5) & 0x1f;
        let rm = (insn >> 16) & 0x1f;
        let gadget: Gadget = match (size, mode) {
            (1, 0) => gadget_rdm_h_q_add,
            (1, _) => gadget_rdm_h_q_sub,
            (_, 0) => gadget_rdm_s_q_add,
            _ => gadget_rdm_s_q_sub,
        };
        emit_vop(g, gadget, rn, rm, rd, 0);
        return Some(DECODED);
    }
    g.start(
        if size == 1 { gadget_rdm_h_misc } else { gadget_rdm_s_misc },
        insn as u64 | (mode as u64) << 32,
    );
    Some(DECODED)
}

// ---------------------------------------------------------------------------
// FlagM, FlagM2, and DIT
// ---------------------------------------------------------------------------

/// The system-class encodings: `CFINV`, `XAFLAG` and `AXFLAG` (`MSR
/// (immediate)` with `op1` 0, `CRm` 0 and `Rt` 31, told apart by `op2`), the DIT
/// moves, and the persistent-memory cache operations.
pub(crate) fn system(g: &mut Gen, insn: u32) -> Option<c_int> {
    let rt = (insn & 0x1f) as u64;
    match insn {
        0xd500_401f => {
            g.slow_call(asbestos_features::slow::slow_flagm_cfinv, 0);
            return Some(DECODED);
        }
        0xd500_403f => {
            g.slow_call(asbestos_features::slow::slow_flagm_xaflag, 0);
            return Some(DECODED);
        }
        0xd500_405f => {
            g.slow_call(asbestos_features::slow::slow_flagm_axflag, 0);
            return Some(DECODED);
        }
        // SB (FEAT_SB): `system.rs` makes it a memory barrier for the guests
        // that run without the feature; here it is the speculation barrier.
        0xd503_30ff => {
            g.start(gadget_sb, 0);
            return Some(DECODED);
        }
        _ => {}
    }
    // MSR DIT, #imm (`CRm` 0 or 1).
    if insn & 0xffff_feff == 0xd503_405f {
        g.slow_call(asbestos_features::slow::slow_dit_set, ((insn >> 8) & 1) as u64);
        return Some(DECODED);
    }
    // MSR DIT, Xt and MRS Xt, DIT: S3_3_C4_C2_5.
    if insn & 0xffff_ffe0 == 0xd51b_42a0 {
        g.slow_call(asbestos_features::slow::slow_dit_msr, rt);
        return Some(DECODED);
    }
    if insn & 0xffff_ffe0 == 0xd53b_42a0 {
        g.slow_call(asbestos_features::slow::slow_dit_mrs, rt);
        return Some(DECODED);
    }
    // DC CVAP and DC CVADP (FEAT_DPB, FEAT_DPB2): clean to the point
    // of persistence. Host memory is coherent and nothing here is
    // persistent, so they are what DC CVAC and DC CVAU already are in
    // `system.rs`: a no-op, whichever register they name.
    if insn & 0xffff_fee0 == 0xd50b_7c20 {
        return Some(DECODED);
    }
    None
}

/// `SETF8`/`SETF16` (`0 0 1 11010000 000000 0 sz 0 0 10 Rn 0 1101`) and `RMIF`
/// (`1 0 1 11010000 imm6 00001 Rn 0 mask`).
pub(crate) fn flagm_reg(g: &mut Gen, insn: u32) -> Option<c_int> {
    let rn = ((insn >> 5) & 0x1f) as u64;
    if insn & 0xffff_bc1f == 0x3a00_080d {
        g.slow_call(
            asbestos_features::slow::slow_flagm_setf,
            rn | (((insn >> 14) & 1) as u64) << 8,
        );
        return Some(DECODED);
    }
    if insn & 0xffe0_7c10 == 0xba00_0400 {
        let shift = ((insn >> 15) & 0x3f) as u64;
        let mask = (insn & 0xf) as u64;
        g.slow_call(
            asbestos_features::slow::slow_flagm_rmif,
            rn | shift << 8 | mask << 16,
        );
        return Some(DECODED);
    }
    None
}
