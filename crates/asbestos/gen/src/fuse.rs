//! Peepholes: two or three guest instructions compiled into one gadget.
//!
//! Each of these ends the block, because the second instruction is a branch —
//! so a fusion is not just fewer gadgets but one fewer dispatch through the
//! interpreter's loop, which is where the saving is.

use crate::gadgets::{self, *};
use crate::{Gadget, Gen, decode, slot};

/// The `B.cond` encoding, and the condition it carries.
///
/// `None` unless the word really is one: the top byte is fixed and bit 4 must
/// be clear, which is what separates `B.cond` from `BC.cond`.
pub fn bcond(insn: u32) -> Option<u32> {
    if insn & 0xff00_0010 != 0x5400_0000 {
        return None;
    }
    let cond = insn & 0xf;
    // `AL` and `NV` are not conditions, and have no gadget here.
    (cond < 14).then_some(cond)
}

/// End the block on the `B.cond` at `at`, if there is one: `None` if that is
/// something else, or a condition `gadgets` has nothing for, and the caller
/// compiles the instructions one by one.
///
/// `at` is where the branch is, and everything up to it is what `operands` say.
fn branch(g: &mut Gen, at: u64, gadgets: impl Fn(usize) -> Option<Gadget>, operands: &[u64]) -> Option<i32> {
    let insn = g.peek_at(at)?;
    let cond = bcond(insn)?;
    let taken = at.wrapping_add(decode::branch_imm19(insn) as u64);
    let end = g.on_condition(gadgets, cond, operands, taken, at + 4)?;
    g.consume((at + 4 - g.ip()) / 4);
    Some(end)
}

/// `SUBS` with an immediate, or `ADDS` with a negative one, or either with no
/// result (`CMP`, `CMN`), followed by `B.cond`.
///
/// The immediate is what is subtracted, and `None` if it is too large for the
/// operand word.
pub(crate) fn subs_imm_bcond(g: &mut Gen, sf: u32, rd: u32, rn: u32, imm: i64) -> Option<i32> {
    let imm = i16::try_from(imm).ok()? as u16;
    let table = match (sf != 0, rd != 31) {
        (true, false) => &FUSED_CMP_BCOND,
        (true, true) => &FUSED_SUBS_BCOND,
        (false, false) => &FUSED_CMP32_BCOND,
        (false, true) => &FUSED_SUBS32_BCOND,
    };
    branch(g, g.ip(), |i| Some(table[i]), &[slot::ops(slot::base(rn), 0, slot::dest(rd), imm)])
}

/// `CMP`/`SUBS` of two places, followed by `B.cond`.
pub(crate) fn subs_reg_bcond(g: &mut Gen, wide: bool, first: u64, second: u64, dest: u64) -> Option<i32> {
    // Without a result there is one for the second register being in `_value`.
    let turned = g.is_in_value(second) && !g.is_in_value(first) && dest == slot::dest(31);
    let (first, second) = if turned { (second, first) } else { (first, second) };
    let table = match (wide, dest != slot::dest(31)) {
        (true, false) if turned => &FUSED_CMP_GER_BCOND,
        (true, false) => &FUSED_CMP_REG_BCOND,
        (true, true) => &FUSED_SUBS_REG_BCOND,
        (false, false) if turned => &FUSED_CMP32_GER_BCOND,
        (false, false) => &FUSED_CMP32_REG_BCOND,
        (false, true) => &FUSED_SUBS32_REG_BCOND,
    };
    branch(g, g.ip(), |i| Some(table[i]), &[slot::ops(first, second, dest, 0)])
}

/// `AND Wd, Wn, #mask` then `CMP Wd, #imm12` then `B.cond`, three guest
/// instructions in one gadget.
///
/// The commonest triple there is: the C measured it at about 4.5% of all
/// dispatches under CPython, which is `if (Py_TYPE(o)->tp_flags & FLAG)`.
///
/// Every condition of the shape has to hold or the caller falls back:
/// 32-bit, a real destination and source, the follow-up must be `CMP Wd, #imm`
/// with no shift comparing *that* register, and the condition must be one the
/// table has.
pub(crate) fn and_cmp32_bcond(g: &mut Gen, rd: u32, rn: u32, mask: u64) -> Option<i32> {
    let cmp = g.peek()?;
    // `CMP Wn, #imm12` is `SUBS WZR, Wn, #imm12`: sf=0, op=1, S=1.
    if cmp & 0xff80_0000 != 0x7100_0000 {
        return None;
    }
    let cmp_sh = (cmp >> 22) & 1;
    let cmp_rd = cmp & 0x1f;
    let cmp_rn = (cmp >> 5) & 0x1f;
    let cmp_imm = (cmp >> 10) & 0xfff;
    // It has to compare the register the AND just wrote, and discard its own
    // result — anything else is a different program.
    if cmp_sh != 0 || cmp_rd != 31 || cmp_rn != rd {
        return None;
    }

    branch(
        g,
        g.ip() + 4,
        |i| gadgets::FUSED_AND_CMP32_BCOND[i],
        &[slot::ops(slot::source(rn), 0, slot::dest(rd), cmp_imm as u16), mask & 0xffff_ffff],
    )
}

/// `TST Xn/Wn, #mask` (`ANDS XZR/WZR, Xn/Wn, #mask`) followed by `B.{eq,ne,mi,pl}`.
pub(crate) fn tst_imm_bcond(g: &mut Gen, wide: bool, rn: u32, mask: u64) -> Option<i32> {
    let table = if wide { &FUSED_TST_IMM_64_BCOND } else { &FUSED_TST_IMM_32_BCOND };
    branch(g, g.ip(), |i| table[i], &[slot::ops(slot::source(rn), 0, 0, 0), mask])
}

/// `TST Xn/Wn, Xm/Wm` (`ANDS XZR/WZR, Xn/Wn, Xm/Wm`) followed by `B.{eq,ne,mi,pl}`.
pub(crate) fn tst_reg_bcond(g: &mut Gen, wide: bool, first: u64, second: u64) -> Option<i32> {
    let (first, second) = g.either_first(first, second);
    let table = if wide { &FUSED_TST_REG_64_BCOND } else { &FUSED_TST_REG_32_BCOND };
    branch(g, g.ip(), |i| table[i], &[slot::ops(first, second, 0, 0)])
}

/// Decode `CSET Rd, <cond>` (`CSINC Rd, XZR, XZR, inv(cond)`), returning
/// `(rd, cset_cond)` where `cset_cond < 14` and `rd != 31`.
fn decode_cset(insn: u32) -> Option<(u32, u32)> {
    if insn & 0x7fff_0fe0 != 0x1a9f_07e0 {
        return None;
    }
    let cond = (insn >> 12) & 0xf;
    let rd = insn & 0x1f;
    (cond < 14 && rd != 31).then_some((rd, cond ^ 1))
}

/// `CMP Xn/Wn, #imm` (or `CMN` with non-zero immediate) followed by `CSET Rd, <cond>`.
pub(crate) fn cmp_imm_cset(g: &mut Gen, wide: bool, rn: u32, imm: i64) -> bool {
    let Ok(imm) = i16::try_from(imm) else {
        return false;
    };
    let Some((rd, cset_cond)) = g.peek().and_then(decode_cset) else {
        return false;
    };
    let table = if wide { &FUSED_CMP_IMM_CSET } else { &FUSED_CMP32_IMM_CSET };
    g.op(table[cset_cond as usize], slot::base(rn), 0, slot::dest(rd), imm as u16);
    g.consume(1);
    true
}

/// `CMP Xn/Wn, Xm/Wm` followed by `CSET Rd, <cond>`.
pub(crate) fn cmp_reg_cset(g: &mut Gen, wide: bool, first: u64, second: u64) -> bool {
    let Some((rd, cset_cond)) = g.peek().and_then(decode_cset) else {
        return false;
    };
    let table = if wide { &FUSED_CMP_REG_CSET } else { &FUSED_CMP32_REG_CSET };
    g.op(table[cset_cond as usize], first, second, slot::dest(rd), 0);
    g.consume(1);
    true
}

/// `ADD`/`SUB Xd/Wd, Xn/Wn, #imm` (`S=0`, `Rd != 31`) followed by `CBZ`/`CBNZ Xd/Wd`.
pub(crate) fn add_imm_cbz(g: &mut Gen, wide: bool, rd: u32, rn: u32, imm: i64) -> Option<i32> {
    let imm = i16::try_from(imm).ok()? as u16;
    let at = g.ip();
    let next = g.peek()?;
    // `CBZ`/`CBNZ`: `sf 011010 op imm19 Rt`.
    if next & 0x7e00_0000 != 0x3400_0000 {
        return None;
    }
    if ((next >> 31) != 0) != wide || (next & 0x1f) != rd {
        return None;
    }
    let is_cbnz = (next >> 24) & 1 != 0;
    let taken = at.wrapping_add(decode::branch_imm19(next) as u64);
    let fallthrough = at + 4;
    let (if_zero, if_nonzero) = if is_cbnz { (fallthrough, taken) } else { (taken, fallthrough) };
    let gadget = if wide { gadget_fused_add_imm_cbz_64 } else { gadget_fused_add_imm_cbz_32 };
    g.start(gadget, slot::ops(slot::base(rn), 0, slot::dest(rd), imm));
    g.jump_slot(if_zero);
    g.jump_slot(if_nonzero);
    g.consume(1);
    Some(crate::BLOCK_ENDS)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `B.cond` test, which is what stops a fusion firing on something
    /// that merely looks like one.
    #[test]
    fn only_a_real_conditional_branch_fuses() {
        // B.eq +0
        assert_eq!(bcond(0x5400_0000), Some(0));
        // B.le
        assert_eq!(bcond(0x5400_000d), Some(13));
        // B.al and B.nv are refused: nothing to gain, and it is what keeps the
        // condition inside a fourteen-entry table.
        assert_eq!(bcond(0x5400_000e), None);
        assert_eq!(bcond(0x5400_000f), None);
        // Bit 4 set is `BC.cond`, a different instruction.
        assert_eq!(bcond(0x5400_0010), None);
        // An unconditional `b`.
        assert_eq!(bcond(0x1400_0000), None);
        // A `cbz`, which is also a branch and is not this one.
        assert_eq!(bcond(0x3400_0000), None);
    }

    /// The `CMP` half of the three-instruction peephole, checked without a
    /// block: the shape is what decides whether it fires.
    #[test]
    fn the_and_cmp_peephole_needs_the_exact_shape() {
        // `cmp w3, #7` is `subs wzr, w3, #7`.
        let cmp = |rn: u32, imm: u32, sh: u32, rd: u32| {
            0x7100_0000 | (sh << 22) | (imm << 10) | (rn << 5) | rd
        };
        let is_cmp_of = |insn: u32, of: u32| {
            insn & 0xff80_0000 == 0x7100_0000
                && (insn >> 22) & 1 == 0
                && insn & 0x1f == 31
                && (insn >> 5) & 0x1f == of
        };
        assert!(is_cmp_of(cmp(3, 7, 0, 31), 3));
        assert!(
            !is_cmp_of(cmp(3, 7, 1, 31), 3),
            "a shifted immediate is not this form"
        );
        assert!(
            !is_cmp_of(cmp(3, 7, 0, 4), 3),
            "a SUBS with a destination is not a CMP"
        );
        assert!(
            !is_cmp_of(cmp(4, 7, 0, 31), 3),
            "it must compare the register AND wrote"
        );
        // The 64-bit CMP is a different opcode and must not match.
        assert!(!is_cmp_of(0xf100_0000 | (7 << 10) | (3 << 5) | 31, 3));
    }

    /// What `insns` compile to: the gadget the block ends in and its operands, or
    /// `None` if the first is a gadget of its own.
    fn fused(insns: &[u32]) -> Option<(u64, Vec<u64>)> {
        let page = crate::harness::page(0x1000, insns);
        let mut b = crate::Builder::start(0x1000, &page);
        let ended = crate::step::gen_step(&mut b) == crate::BLOCK_ENDS;
        ended.then(|| {
            assert_eq!(b.ip(), 0x1000 + 4 * insns.len() as u64, "all of them, and no more");
            (b.code()[0], b.code()[1..b.code().len() - 2].to_vec())
        })
    }

    /// `CMN` is a comparison with the negative, and says so in the flags -- but
    /// for zero, whose negative is itself: `CMN Xn, #0` never carries and
    /// `CMP Xn, #0` always does.
    #[test]
    fn an_addition_is_fused_as_the_subtraction_of_the_negative() {
        const B_CS: u32 = 0x5400_0042;
        let word = |insn: u32| fused(&[insn, B_CS]).map(|(g, w)| (g, w[0] >> 48));
        let (cmp, cmn) = (|imm: u32| 0xf100_001f | imm << 10, |imm: u32| 0xb100_001f | imm << 10);
        let (gadget, one) = word(cmp(1)).unwrap();
        assert_eq!(one, 1);
        assert_eq!(word(cmn(1)), Some((gadget, 0xffff)));
        assert_eq!(word(cmn(4095)), Some((gadget, (-4095i16) as u16 as u64)));
        assert_eq!(word(cmp(0)), Some((gadget, 0)));
        assert_eq!(word(cmn(0)), None, "it does not carry");
        // `LSL #12`: what fits in the word, and what does not.
        assert_eq!(word(cmp(7) | 1 << 22), Some((gadget, 7 << 12)));
        assert_eq!(word(cmp(8) | 1 << 22), None);
    }

    /// The conditions the three-way fusion refuses: the masked test and the
    /// comparison are then two gadgets.
    #[test]
    fn the_three_way_fusion_refuses_the_signed_conditions() {
        // and w0, w1, #0xff; cmp w0, #3; b.<cond>
        for cond in 0..14 {
            let whole = fused(&[0x1200_1c20, 0x7100_0c1f, 0x5400_0040 | cond]).is_some();
            assert_eq!(whole, !(4..8).contains(&cond), "cond {cond}");
        }
    }

    #[test]
    fn tst_imm_and_reg_fuse_with_eq_ne_mi_pl() {
        // tst x1, #0xff (ands xzr, x1, #0xff); b.<cond>
        let tst_imm = 0xf240_1c3f;
        // tst w1, w2 (ands wzr, w1, w2); b.<cond>
        let tst_reg = 0x6a02_003f;
        for (insn, name) in [(tst_imm, "imm"), (tst_reg, "reg")] {
            for cond in 0..14 {
                let want = matches!(cond, 0 | 1 | 4 | 5);
                let got = fused(&[insn, 0x5400_0040 | cond]).is_some();
                assert_eq!(got, want, "{name} cond {cond}");
            }
        }
    }

    #[test]
    fn add_sub_imm_fuses_with_cbz_cbnz() {
        // sub x1, x1, #1 (0xd100_0421); cbnz x1, -4 (0xb5ff_ffe1)
        let (g, _) = fused(&[0xd100_0421, 0xb5ff_ffe1]).expect("sub x1,#1 + cbnz x1");
        assert_eq!(g, gadget_fused_add_imm_cbz_64 as *const () as usize as u64);
        // add w2, w3, #5 (0x1100_1462); cbz w2, +8 (0x3400_0042)
        let (g, _) = fused(&[0x1100_1462, 0x3400_0042]).expect("add w2,w3,#5 + cbz w2");
        assert_eq!(g, gadget_fused_add_imm_cbz_32 as *const () as usize as u64);
        // Width mismatch or register mismatch must NOT fuse.
        assert!(fused(&[0xd100_0421, 0x35ff_ffe1]).is_none(), "64-bit sub + 32-bit cbnz");
        assert!(fused(&[0xd100_0421, 0xb5ff_ffe2]).is_none(), "x1 vs x2");
        // SP destination (`rd == 31`) must NOT fuse with `cbz xzr`.
        assert!(fused(&[0xd100_043f, 0xb400_005f]).is_none(), "sub sp + cbz xzr");
    }

    #[test]
    fn shl_sri_and_ushr_sli_fuse_to_rotl() {
        let decode_two = |insns: &[u32]| {
            let page = crate::harness::page(0x1000, insns);
            let mut b = crate::Builder::start(0x1000, &page);
            assert_eq!(crate::step::gen_step(&mut b), crate::DECODED);
            (b.ip(), b.code().to_vec())
        };
        // shl v0.4s, v1.4s, #12 (0x4f2c_5420) + sri v0.4s, v1.4s, #20 (0x6f2c_4420)
        let (ip, code) = decode_two(&[0x4f2c_5420, 0x6f2c_4420]);
        assert_eq!(ip, 0x1008);
        assert_eq!(code[0], gadget_vector_rotl_4s as *const () as usize as u64);
        // Same dest and source (vd == vn) must NOT fuse.
        let (ip, _) = decode_two(&[0x4f2c_5400, 0x6f2c_4400]);
        assert_eq!(ip, 0x1004);
        // Non-complementary shifts (#12 + #19 != 32) must NOT fuse.
        let (ip, _) = decode_two(&[0x4f2c_5420, 0x6f2d_4420]);
        assert_eq!(ip, 0x1004);
    }

    #[test]
    fn cmp_imm_and_reg_fuse_with_cset() {
        let decode_step = |insns: &[u32]| {
            let page = crate::harness::page(0x1000, insns);
            let mut b = crate::Builder::start(0x1000, &page);
            assert_eq!(crate::step::gen_step(&mut b), crate::DECODED);
            (b.ip(), b.code().to_vec())
        };
        // cmp x1, #5 (0xf100_143f) + cset w0, eq (csinc w0, wzr, wzr, ne = 0x1a9f_17e0)
        let (ip, code) = decode_step(&[0xf100_143f, 0x1a9f_17e0]);
        assert_eq!(ip, 0x1008);
        assert_eq!(code[0], gadget_fused_cmp_imm_cset_eq as *const () as usize as u64);

        // cmp w1, w2 (0x6b02_003f) + cset x3, lt (csinc x3, xzr, xzr, ge = 0x9a9f_a7e3)
        let (ip, code) = decode_step(&[0x6b02_003f, 0x9a9f_a7e3]);
        assert_eq!(ip, 0x1008);
        assert_eq!(code[0], gadget_fused_cmp32_reg_cset_lt as *const () as usize as u64);

        // cmn x1, #0 (0xb100_003f) must NOT fuse.
        let (ip, _) = decode_step(&[0xb100_003f, 0x1a9f_17e0]);
        assert_eq!(ip, 0x1004);

        // subs x4, x1, #5 (rd != 31) must NOT fuse.
        let (ip, _) = decode_step(&[0xf100_1424, 0x1a9f_17e0]);
        assert_eq!(ip, 0x1004);
    }
}
