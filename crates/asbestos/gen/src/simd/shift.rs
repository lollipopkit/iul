//! `0 Q U 011110 immh:immb opcode 1 Rn Rd` and `01 U 111110 ...`: shifts by an
//! immediate, but for those the table has, which are `SHRN`, `SQSHLU`, the lengthening
//! by nothing and the fixed-point conversions.
//!
//! # A shift by an immediate is one by a register
//!
//! The width and the amount are seven bits between them, so an instruction each would
//! be a gadget for every amount. But `USHL` takes its amount from a register, a signed
//! byte in every lane, and to the right if it is negative. So the gadgets are those,
//! with the immediate put in every byte, and the rest is made of them: an accumulation
//! is a shift and an addition, and a narrowing one is a shift and a narrowing.
//!
//! # The width and the amount share a field
//!
//! `immh:immb` holds both, and which way round is what the instruction is about: for a
//! left shift it is the width *plus* the amount, and for every other form it is
//! twice the width *minus* the amount. Reading one as the other gives a plausible
//! shift by the wrong distance. The width is the top set bit of `immh`, and `immh` of
//! zero is a different instruction, `MOVI` and its kind.

use super::{SHIFT_INSERT, VECTORS, sized};
use crate::gadgets::*;
use crate::{DECODED, Gadget, Gen, slot};
use std::ffi::c_int;

/// `SSRA`, `USRA`, `SRSRA`, `URSRA` by arrangement (`8b, 16b, 4h, 8h, 2s, 4s, 1d, 2d`).
static SHIFT_ADD: [[Gadget; 8]; 4] = [
    [
        gadget_vector_ssra_8b,
        gadget_vector_ssra_16b,
        gadget_vector_ssra_4h,
        gadget_vector_ssra_8h,
        gadget_vector_ssra_2s,
        gadget_vector_ssra_4s,
        gadget_vector_ssra_1d,
        gadget_vector_ssra_2d,
    ],
    [
        gadget_vector_usra_8b,
        gadget_vector_usra_16b,
        gadget_vector_usra_4h,
        gadget_vector_usra_8h,
        gadget_vector_usra_2s,
        gadget_vector_usra_4s,
        gadget_vector_usra_1d,
        gadget_vector_usra_2d,
    ],
    [
        gadget_vector_srsra_8b,
        gadget_vector_srsra_16b,
        gadget_vector_srsra_4h,
        gadget_vector_srsra_8h,
        gadget_vector_srsra_2s,
        gadget_vector_srsra_4s,
        gadget_vector_srsra_1d,
        gadget_vector_srsra_2d,
    ],
    [
        gadget_vector_ursra_8b,
        gadget_vector_ursra_16b,
        gadget_vector_ursra_4h,
        gadget_vector_ursra_8h,
        gadget_vector_ursra_2s,
        gadget_vector_ursra_4s,
        gadget_vector_ursra_1d,
        gadget_vector_ursra_2d,
    ],
];

/// Fused lane rotate (`SHL` + `SRI`/`USRA`, or `USHR` + `SLI`) by arrangement.
static ROTL: [Gadget; 8] = [
    gadget_vector_rotl_8b,
    gadget_vector_rotl_16b,
    gadget_vector_rotl_4h,
    gadget_vector_rotl_8h,
    gadget_vector_rotl_2s,
    gadget_vector_rotl_4s,
    gadget_vector_rotl_1d,
    gadget_vector_rotl_2d,
];

/// What becomes of the shifted value.
#[derive(Clone, Copy, PartialEq)]
enum Then {
    Done,
    /// It is added to the destination (index into [`SHIFT_ADD`]).
    Added(usize),
    /// It is put into the destination, whose other bits stay.
    Inserted,
    /// It is narrowed, by the instruction that is this word, or this one as a scalar.
    Narrowed(u32, Option<u32>),
    /// It was lengthened first.
    Lengthened,
}

const SSHL: u32 = 0x0e20_4400;
const USHL: u32 = 0x2e20_4400;
const SQSHL: u32 = 0x0e20_4c00;
const UQSHL: u32 = 0x2e20_4c00;
const SRSHL: u32 = 0x0e20_5400;
const URSHL: u32 = 0x2e20_5400;
const XTN: u32 = 0x0e21_2800;
const SQXTUN: Then = Then::Narrowed(0x2e21_2800, Some(0x7e21_2800));
const SQXTN: Then = Then::Narrowed(0x0e21_4800, Some(0x5e21_4800));
const UQXTN: Then = Then::Narrowed(0x2e21_4800, Some(0x7e21_4800));

/// By `U` and the opcode: the register shift it is, to the left or not, and then.
static SHIFTS: &[(u32, u32, u32, bool, Then)] = &[
    (0, 0x00, SSHL, false, Then::Done),      // SSHR
    (1, 0x00, USHL, false, Then::Done),      // USHR
    (0, 0x02, SSHL, false, Then::Added(0)),  // SSRA
    (1, 0x02, USHL, false, Then::Added(1)),  // USRA
    (0, 0x04, SRSHL, false, Then::Done),     // SRSHR
    (1, 0x04, URSHL, false, Then::Done),     // URSHR
    (0, 0x06, SRSHL, false, Then::Added(2)), // SRSRA
    (1, 0x06, URSHL, false, Then::Added(3)), // URSRA
    (1, 0x08, USHL, false, Then::Inserted),  // SRI
    (0, 0x0a, USHL, true, Then::Done),       // SHL
    (1, 0x0a, USHL, true, Then::Inserted),   // SLI
    (0, 0x0e, SQSHL, true, Then::Done),      // SQSHL
    (1, 0x0e, UQSHL, true, Then::Done),      // UQSHL
    (0, 0x11, URSHL, false, Then::Narrowed(XTN, None)), // RSHRN
    (1, 0x10, SSHL, false, SQXTUN),          // SQSHRUN
    (1, 0x11, SRSHL, false, SQXTUN),         // SQRSHRUN
    (0, 0x12, SSHL, false, SQXTN),           // SQSHRN
    (1, 0x12, USHL, false, UQXTN),           // UQSHRN
    (0, 0x13, SRSHL, false, SQXTN),          // SQRSHRN
    (1, 0x13, URSHL, false, UQXTN),          // UQRSHRN
    (0, 0x14, USHL, true, Then::Lengthened), // SSHLL
    (1, 0x14, USHL, true, Then::Lengthened), // USHLL
];

/// Try fusing `SHL Vd, Vn, #k` + (`SRI`/`USRA`) `Vd, Vn, #(bits-k)` or
/// `USHR Vd, Vn, #r` + `SLI Vd, Vn, #(bits-r)` (with `Vd != Vn`) into a
/// single `vector_rotl_*` gadget.
#[allow(clippy::too_many_arguments)]
fn try_fuse_rotate(
    g: &mut Gen,
    scalar: bool,
    q: u32,
    u: u32,
    opcode: u32,
    size: u32,
    bits: u32,
    amount: u32,
    vd: u32,
    vn: u32,
) -> bool {
    if vd == vn || amount == 0 || amount >= bits {
        return false;
    }
    if !scalar && size == 3 && q == 0 {
        return false;
    }
    let is_shl = u == 0 && opcode == 0x0a;
    let is_ushr = u == 1 && opcode == 0x00;
    if !is_shl && !is_ushr {
        return false;
    }
    let Some(next) = g.peek() else {
        return false;
    };
    let next_scalar = next & 0xdf80_0400 == 0x5f00_0400;
    if next_scalar != scalar || (!scalar && next & 0x9f80_0400 != 0x0f00_0400) {
        return false;
    }
    if !scalar && ((next >> 30) & 1) != q {
        return false;
    }
    if (next & 0x1f) != vd || ((next >> 5) & 0x1f) != vn {
        return false;
    }
    let next_immh = (next >> 19) & 0xf;
    if next_immh == 0 || next_immh.ilog2() != size {
        return false;
    }
    let next_u = (next >> 29) & 1;
    let next_op = (next >> 11) & 0x1f;
    let next_field = (next >> 16) & 0x7f;
    let left_k = if is_shl {
        // Follow-up must be SRI (u=1, op=0x08) or USRA (u=1, op=0x02).
        if next_u != 1 || (next_op != 0x08 && next_op != 0x02) {
            return false;
        }
        let next_right = 2 * bits - next_field;
        if amount + next_right != bits {
            return false;
        }
        amount
    } else {
        // Follow-up must be SLI (u=1, op=0x0a).
        if next_u != 1 || next_op != 0x0a {
            return false;
        }
        let next_left = next_field - bits;
        if amount + next_left != bits {
            return false;
        }
        next_left
    };
    // Exact half-width lane rotates are single baseline ARMv8.0-A byte/half/word
    // reverse instructions (`rev16`/`rev32`/`rev64`), avoiding both cross-domain
    // `dup`s and dual shifts.
    let rev_word = match (size, left_k) {
        (1, 8) => Some(0x0e20_1800 | (q << 30)),
        (2, 16) => Some(0x2e60_0800 | (q << 30)),
        (3, 32) => Some(0x0ea0_0800 | if scalar { 0 } else { q << 30 }),
        _ => None,
    };
    if let Some(word) = rev_word
        && let Some(gadget) = VECTORS.index.find(word)
    {
        g.consume(1);
        VECTORS.run(g, gadget, slot::vector(vn), 0, slot::vector(vd), 0);
        return true;
    }

    let right_shift = -((bits - left_k) as i8);
    let imm = u16::from_le_bytes([left_k as u8, right_shift as u8]);
    let arr = if scalar { 6 } else { (2 * size + q) as usize };
    g.consume(1);
    let dest = slot::vector(vd);
    g.start(ROTL[arr], slot::ops(slot::vector(vn), 0, dest / 2, imm));
    g.left_in_vvalue(Some(dest));
    true
}

pub fn decode(g: &mut Gen, insn: u32) -> Option<c_int> {
    let scalar = insn & 0xdf80_0400 == 0x5f00_0400;
    if !scalar && insn & 0x9f80_0400 != 0x0f00_0400 {
        return None;
    }
    let immh = (insn >> 19) & 0xf;
    if immh == 0 {
        return None;
    }
    let q = (insn >> 30) & 1;
    let u = (insn >> 29) & 1;
    let opcode = (insn >> 11) & 0x1f;
    let &(_, _, shift, left, then) = SHIFTS.iter().find(|s| (s.0, s.1) == (u, opcode))?;

    let size = immh.ilog2();
    let bits = 8 << size;
    let field = (insn >> 16) & 0x7f;
    let amount = if left { field - bits } else { 2 * bits - field };
    let by = if left { amount as i16 } else { -(amount as i16) };
    let (vd, vn) = (insn & 0x1f, (insn >> 5) & 0x1f);
    let (d, n) = (slot::vector(vd), slot::vector(vn));

    // The shift, on lanes of `size` in the whole register or half of it, or on one.
    let shifted = |g: &mut Gen, size: u32, q: u32, scalar: bool, from: u64, to: u64| {
        let word = if scalar { shift & 0x2fff_ffff | 0x5000_0000 | size << 22 } else { sized(shift, size, q) };
        let gadget = VECTORS.index.by_amount(word)?;
        VECTORS.run(g, gadget, from, 0, to, by as u16);
        Some(())
    };

    match then {
        Then::Narrowed(narrow, one) => {
            // The amount is of lanes twice as wide, of which there is a whole register.
            let narrow = if scalar { one? } else { sized(narrow, size, q) };
            let gadget = VECTORS.index.find(if scalar { narrow | size << 22 } else { narrow })?;
            shifted(g, size + 1, 1, false, n, slot::VECTOR_TEMP)?;
            VECTORS.run(g, gadget, slot::VECTOR_TEMP, 0, d, 0);
        }
        Then::Lengthened => {
            if scalar || size == 3 {
                return None;
            }
            let long = VECTORS.index.find(0x0f00_a400 | u << 29 | q << 30 | bits << 16)?;
            let step = VECTORS.index.by_amount(sized(shift, size + 1, 1))?;
            VECTORS.run(g, long, n, 0, slot::VECTOR_TEMP, 0);
            VECTORS.run(g, step, slot::VECTOR_TEMP, 0, d, by as u16);
        }
        // A scalar is a doubleword, but for the saturating ones.
        _ if scalar && size != 3 && !matches!(shift, SQSHL | UQSHL) => return None,
        Then::Done => {
            if try_fuse_rotate(g, scalar, q, u, opcode, size, bits, amount, vd, vn) {
                return Some(DECODED);
            }
            shifted(g, size, q, scalar, n, d)?;
        }
        Then::Added(kind) => {
            if !scalar && size == 3 && q == 0 {
                return None;
            }
            let arr = if scalar { 6 } else { (2 * size + q) as usize };
            g.start(SHIFT_ADD[kind][arr], slot::ops(n, 0, d / 2, by as u16));
            g.left_in_vvalue(Some(d));
        }
        Then::Inserted => {
            if !scalar && size == 3 && q == 0 {
                return None;
            }
            let lane = u64::MAX >> (64 - bits);
            let taken = if left { lane << amount & lane } else { lane.checked_shr(amount).unwrap_or(0) };
            g.start(SHIFT_INSERT[if scalar { 6 } else { 2 * size + q } as usize], slot::ops(n, 0, d / 2, by as u16));
            g.emit((0..64 / bits).fold(0, |v, i| v | taken << (i * bits)));
            g.left_in_vvalue(Some(d));
        }
    }
    Some(DECODED)
}
