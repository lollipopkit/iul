//! One guest instruction: read it, classify it, and hand it to its class.
//!
//! # What is not here
//!
//! Two peepholes that fused CPython's inlined `Py_INCREF`/`Py_DECREF` were in
//! the C, both behind `#define DISABLE_..._FUSION 1` with a comment saying the
//! gadgets they emit "are still a work in progress and are NOT yet committed".
//! They were not: `gadget_incref` and `gadget_decref` are in no `.S` in this
//! tree, so the code could not have linked, and no build ever compiled a line
//! of it. Deleted rather than moved, the way `cpu_single_step` was.

use crate::classify::{Class, classify};
use crate::{DECODED, slot};
use std::ffi::c_int;

/// Compile one instruction into the block.
///
/// Answers 1 to keep going and 0 to end the block, which is what `gen_step`'s
/// caller in `asbestos/asbestos.c` treats as `continue` and `stop`.
///
/// Not `#[unsafe(no_mangle)]` since 2026-09-06, for the reason
/// `tools/dead-exports.py` now reports: no C source or assembly names it,
/// no `ffi::` reaches it, and no header the embedder example compiles
/// against declares it. An export nobody can reach is an optimisation
/// barrier, and this one is on the block-compile path.
pub fn gen_step(b: &mut crate::Builder) -> c_int {
    let mut g = b.decoder();
    g.begin();

    let Some(insn) = g.peek() else {
        // Past the end of the page, where another block begins.
        let next = g.ip();
        return g.go_on(next);
    };
    g.consume(1);
    g.set_last_insn(insn);

    match classify(insn) {
        Class::DpImm => crate::dpimm::decode(&mut g, insn),
        Class::Branch | Class::Exception | Class::System => crate::branch::decode(&mut g, insn),
        Class::LdSt => crate::ldst::decode(&mut g, insn),
        Class::DpReg => crate::dpreg::decode(&mut g, insn),
        Class::SimdFp => crate::simd::decode(&mut g, insn),
        Class::Unknown => {
            // Two SVE instructions, modelled as the 128-bit vectors this emulator has.
            // `classify` puts the SVE encoding space in `Class::Unknown`.
            let rd = insn & 0x1f;
            let rm = (insn >> 16) & 0x1f;
            if insn & 0xffe0_fc00 == 0x04a0_3000 {
                let rn = (insn >> 5) & 0x1f;
                let eor = crate::simd::VECTORS.index.find(0x6e20_1c00).expect("eor v.16b");
                crate::simd::VECTORS.run(&mut g, eor, slot::vector(rn), slot::vector(rm), slot::vector(rd), 0);
                return DECODED;
            }
            if insn & 0xffe0_fc00 == 0x04e0_3400 || insn & 0xffe0_fc00 == 0x04a0_3400 {
                let zm = (insn >> 5) & 0x1f;
                let low = match (32 - rm) & 0x1f {
                    0 => 32,
                    n => n,
                };
                let imm = low + if (insn >> 22) & 1 != 0 { 0 } else { 32 };
                crate::simd::crypto::emit_xar(&mut g, rd, rd, zm, imm);
                return DECODED;
            }
            g.undefined()
        }
    }
}
