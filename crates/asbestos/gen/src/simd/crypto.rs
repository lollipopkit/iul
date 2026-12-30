//! The cryptographic extensions beyond the oldest host's, and table lookup over several
//! registers.
//!
//! # What is implemented, and why that decides `AT_HWCAP`
//!
//! AES, PMULL, SHA-1 and SHA-256 are the host's own instructions, in
//! `crates/asbestos/vector`; SHA-512, the four SHA-3 instructions and some of SM3 and
//! SM4 are here. Every crypto library branches on `AT_HWCAP`
//! before using any of them, so an extension that is decoded and *not*
//! advertised is one that never runs — which is how four of these went
//! untested for as long as they existed. See `crates/kernel/initstack`.

use super::VECTORS;
use crate::gadgets::*;
use crate::{DECODED, Gadget, Gen, slot};
use asbestos_crypto::slow;
use emu_tlb::access::SlowFn;
use std::ffi::c_int;

/// Fixed-pattern crypto instructions run in Rust through `slow_call` (see
/// `asbestos_crypto::slow`): `SM3PARTW1` and `SM4E`.
static SLOW_OPS: &[(u32, u32, SlowFn)] = &[
    (0xffe0_fc00, 0xce60_c000, slow::slow_sm3partw1),
    (0xffff_fc00, 0xcec0_8400, slow::slow_sm4e),
];

/// Inline ARMv8.0-A SHA-512 instructions (`SHA512H`, `SHA512H2`, `SHA512SU1`,
/// `SHA512SU0`), preserving the Apple A9 host ISA floor without `slow_call`.
static SHA512_OPS: &[(u32, u32, Gadget, bool)] = &[
    (0xffe0_fc00, 0xce60_8000, gadget_vector_sha512h, true),
    (0xffe0_fc00, 0xce60_8400, gadget_vector_sha512h2, true),
    (0xffe0_fc00, 0xce60_8800, gadget_vector_sha512su1, true),
    (0xffff_fc00, 0xcec0_8000, gadget_vector_sha512su0, false),
];

/// Emit inline ARMv8.0-A `XAR` (`ror64(Vn ^ Vm, imm & 63)`). Shared by the
/// Advanced SIMD and SVE encodings.
pub(crate) fn emit_xar(g: &mut Gen, rd: u32, rn: u32, rm: u32, imm: u32) {
    let r = imm & 63;
    if r == 0 {
        let eor = VECTORS.index.find(0x6e20_1c00).expect("eor v.16b");
        VECTORS.run(g, eor, slot::vector(rn), slot::vector(rm), slot::vector(rd), 0);
        return;
    }
    let packed = u16::from_le_bytes([(-(r as i8)) as u8, (64 - r) as u8]);
    let (first, second) = g.either_vfirst(slot::vector(rn), slot::vector(rm));
    let dest = slot::vector(rd);
    g.start(
        gadget_vector_xar,
        slot::ops(first, second / 2, dest / 2, packed),
    );
    g.left_in_vvalue(Some(dest));
}

/// `TBL` and `TBX` over two to four registers: by which, how many and `Q`.
static TABLE: [[[Gadget; 2]; 3]; 2] = [
    [
        [gadget_vector_tbl_2_8b, gadget_vector_tbl_2_16b],
        [gadget_vector_tbl_3_8b, gadget_vector_tbl_3_16b],
        [gadget_vector_tbl_4_8b, gadget_vector_tbl_4_16b],
    ],
    [
        [gadget_vector_tbx_2_8b, gadget_vector_tbx_2_16b],
        [gadget_vector_tbx_3_8b, gadget_vector_tbx_3_16b],
        [gadget_vector_tbx_4_8b, gadget_vector_tbx_4_16b],
    ],
];

pub fn decode(g: &mut Gen, insn: u32) -> Option<c_int> {
    let rd = insn & 0x1f;
    let rn = (insn >> 5) & 0x1f;
    let rm = (insn >> 16) & 0x1f;
    let q = (insn >> 30) & 1;

    // `0 Q 001110000 Rm 0 len op 00 Rn Rd`: a table lookup over one to four
    // registers, with `op` choosing whether an out-of-range index gives zero
    // (`TBL`) or leaves the destination byte alone (`TBX`). A table of one is on the
    // list, and one that goes on at v0 is not in one piece in the frame.
    if insn & 0xbfe0_8c00 == 0x0e00_0000 {
        let op = (insn >> 12) & 1;
        let len = (insn >> 13) & 3;
        if len == 0 {
            return None;
        }
        if rn + len > 31 {
            let f: SlowFn = if op != 0 { slow::slow_tbx } else { slow::slow_tbl };
            g.slow_call(
                f,
                rd as u64 | ((rn as u64) << 8) | ((rm as u64) << 16) | ((len as u64) << 24) | ((q as u64) << 28),
            );
            return Some(DECODED);
        }
        let gadget = TABLE[op as usize][len as usize - 1][q as usize];
        let dest = slot::vector(rd);
        g.start(gadget, slot::ops(slot::vector(rn), slot::vector(rm) / 2, dest / 2, 0));
        g.left_in_vvalue(Some(dest));
        return Some(DECODED);
    }

    // Inline ARMv8.0-A SHA-3: RAX1.
    if insn & 0xffe0_fc00 == 0xce60_8c00 {
        let dest = slot::vector(rd);
        g.start(
            gadget_vector_rax1,
            slot::ops(slot::vector(rn), slot::vector(rm) / 2, dest / 2, 0),
        );
        g.left_in_vvalue(Some(dest));
        return Some(DECODED);
    }

    if let Some(&(_, _, gadget, has_rm)) = SHA512_OPS.iter().find(|(mask, v, _, _)| *v == insn & *mask) {
        let m = if has_rm { slot::vector(rm) / 2 } else { 0 };
        g.start(gadget, slot::ops(slot::vector(rn), m, slot::vector(rd) / 2, 0));
        return Some(DECODED);
    }

    if let Some(&(_, _, f)) = SLOW_OPS.iter().find(|(mask, v, _)| *v == insn & *mask) {
        g.slow_call(f, rd as u64 | ((rn as u64) << 8) | ((rm as u64) << 16));
        return Some(DECODED);
    }

    // XAR: exclusive-or two vectors and rotate the result, inline in ARMv8.0-A.
    if insn & 0xffe0_0000 == 0xce80_0000 {
        let imm = (insn >> 10) & 0x3f;
        emit_xar(g, rd, rn, rm, imm);
        return Some(DECODED);
    }

    // EOR3 and BCAX, the two four-register SHA-3 instructions, inline in ARMv8.0-A.
    if insn & 0xffe0_8000 == 0xce00_0000 {
        let ra = (insn >> 10) & 0x1f;
        let (first, second) = g.either_vfirst(slot::vector(rn), slot::vector(rm));
        let dest = slot::vector(rd);
        g.start(
            gadget_vector_eor3,
            slot::ops(first, second / 2, dest / 2, (slot::vector(ra) / 16) as u16),
        );
        g.left_in_vvalue(Some(dest));
        return Some(DECODED);
    }
    if insn & 0xffe0_8000 == 0xce20_0000 {
        let ra = (insn >> 10) & 0x1f;
        let dest = slot::vector(rd);
        g.start(
            gadget_vector_bcax,
            slot::ops(slot::vector(rn), slot::vector(rm) / 2, dest / 2, (slot::vector(ra) / 16) as u16),
        );
        g.left_in_vvalue(Some(dest));
        return Some(DECODED);
    }

    None
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::harness::Decoder;

    /// `EXT Vd.8B, Vn.8B, Vm.8B, #imm4` with imm4 >= 8 is unallocated. It was
    /// decoded, and its gadget spun forever in a jump table (`0x2e125a66`,
    /// imm4 = 11). This cannot be a guest test: the guest never returns.
    #[test]
    fn a_64_bit_ext_needs_an_index_below_eight() {
        let mut d = Decoder::new();
        let ext = |q: u32, imm4: u32| 0x2e00_0000 | (q << 30) | (imm4 << 11) | (2 << 16) | (3 << 5);
        for imm4 in 0..8 {
            assert!(d.decodes(crate::simd::decode, ext(0, imm4)), "ext .8b #{imm4}");
        }
        for imm4 in 8..16 {
            assert!(!d.decodes(crate::simd::decode, ext(0, imm4)), "ext .8b #{imm4}");
        }
        assert!(d.decodes(crate::simd::decode, ext(1, 15)), "ext .16b #15");
        assert!(!d.decodes(crate::simd::decode, 0x2e12_5a66), "the reported word");
    }

    /// Every exact-match entry has to survive its own mask.
    #[test]
    fn every_entry_survives_its_own_mask() {
        for (mask, v, _) in SLOW_OPS {
            assert_eq!(v & mask, *v, "{v:#010x}");
        }
        for (mask, v, _, _) in SHA512_OPS {
            assert_eq!(v & mask, *v, "{v:#010x}");
        }
    }

    /// `RAX1` shares its eleven top bits with the three SHA-512 instructions
    /// and SM3PARTW1, which is why none of them can be matched on those alone.
    #[test]
    fn rax1_and_the_sha512_group_need_the_low_bits() {
        let mut group: Vec<u32> = SLOW_OPS
            .iter()
            .map(|(_, v, _)| *v)
            .chain(SHA512_OPS.iter().map(|(_, v, _, _)| *v))
            .filter(|v| v & 0xffe0_0000 == 0xce60_0000)
            .collect();
        group.push(0xce60_8c00); // RAX1 (inline gadget)
        assert_eq!(group.len(), 5, "four SHA-512/RAX1 and SM3PARTW1");
        // Under the eleven-bit mask they are one value.
        for v in &group {
            assert_eq!(v & 0xffe0_0000, 0xce60_0000);
        }
        // Under the full one they are five.
        let mut full: Vec<u32> = group.iter().map(|v| v & 0xffe0_fc00).collect();
        full.sort_unstable();
        full.dedup();
        assert_eq!(full.len(), 5);
    }

    /// `EOR3` and `BCAX` are matched on the top eleven bits *and* bit 15,
    /// because `Ra` sits at 14:10 and would otherwise be part of the compare.
    #[test]
    fn the_four_register_forms_leave_room_for_ra() {
        let eor3 = 0xce00_0000u32 | (0x1f << 10);
        assert_eq!(eor3 & 0xffe0_8000, 0xce00_0000);
        let bcax = 0xce20_0000u32 | (0x1f << 10);
        assert_eq!(bcax & 0xffe0_8000, 0xce20_0000);
        // And they are not each other.
        assert_ne!(eor3 & 0xffe0_8000, bcax & 0xffe0_8000);
    }
}
