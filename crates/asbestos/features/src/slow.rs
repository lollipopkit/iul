//! The instructions here that run as `slow_call`s.
//!
//! Until 2026-10-17 each was a gadget in `features.S` that read the host FPCR,
//! called an `extern "C"` helper with pointers into the register file, and ORed
//! the flags it returned into the host FPSR. FPCR is `cpu_state`'s now -- the
//! host's is kept equal to it (`kernel/taskview`'s `fp_sync_to_host`), and the
//! stored copy is the one with the guest's FZ16 -- and the flags are raised
//! here.

use emu_abi::{SLOW_OK, cpu_state, tlb};
use std::ffi::c_int;

/// OR `flags` into the host FPSR, which is the guest's while it runs.
fn raise(flags: u8) {
    if flags != 0 {
        // SAFETY: FPSR is this thread's floating-point status; writing it
        // touches no memory.
        unsafe {
            core::arch::asm!(
                "mrs {t}, fpsr", "orr {t}, {t}, {f}", "msr fpsr, {t}",
                t = out(reg) _, f = in(reg) u64::from(flags), options(nomem, nostack),
            )
        };
    }
}

/// The register file as these modules take it.
///
/// # Safety
/// `cpu` is live and nothing else holds a reference to its vector registers.
unsafe fn fp<'a>(cpu: *mut cpu_state) -> &'a mut [[u64; 2]; 32] {
    // SAFETY: the caller's contract; a vector register is sixteen bytes.
    unsafe { &mut *(&raw mut (*cpu).fp).cast() }
}

macro_rules! slow {
    ($($(#[$m:meta])* fn $name:ident($cpu:ident, $arg:ident) $body:block)*) => {$(
        $(#[$m])*
        ///
        /// # Safety
        /// The `slow_call` gadget's: `cpu` is the running frame's, and nothing
        /// else holds a reference into it.
        pub unsafe extern "C" fn $name($cpu: *mut cpu_state, _tlb: *mut tlb, _addr: u64, $arg: u64) -> c_int {
            $body
            SLOW_OK
        }
    )*};
}

slow! {
    /// `FJCVTZS Wd, Dn`: operand the instruction word.
    fn slow_fjcvtzs(cpu, arg) {
        let (rd, rn) = (arg as usize & 0x1f, (arg >> 5) as usize & 0x1f);
        // SAFETY: the caller's contract; each field is borrowed alone.
        let (fp, x, nzcv, fpcr) = unsafe { (fp(cpu), &mut (*cpu).regs, &mut (*cpu).nzcv, (*cpu).fpcr) };
        let c = crate::jscvt::fjcvtzs(fp[rn][0], u64::from(fpcr));
        if rd != 31 {
            x[rd] = u64::from(c.result);
        }
        // Z from the conversion; N, C and V clear.
        *nzcv = u32::from(c.z) << 30;
        raise(c.flags);
    }

    /// `FRINT32Z/X`, `FRINT64Z/X`: operand `insn | mode << 32`, the mode
    /// [`crate::frint::frintts`]'s.
    fn slow_frintts(cpu, arg) {
        let (rd, rn) = (arg as usize & 0x1f, (arg >> 5) as usize & 0x1f);
        // SAFETY: the caller's contract.
        let (fp, fpcr) = unsafe { (fp(cpu), (*cpu).fpcr) };
        let (out, flags) = crate::frint::frintts(fp[rn], u64::from(fpcr), arg >> 32);
        fp[rd] = out;
        raise(flags);
    }

    /// The BF16 group: operand [`crate::bf16::pack`]'s.
    fn slow_bf16(cpu, arg) {
        let Some(op) = crate::bf16::OPS.get((arg >> 32) as usize).copied() else {
            return SLOW_OK;
        };
        // SAFETY: the caller's contract.
        let (fp, fpcr) = unsafe { (fp(cpu), (*cpu).fpcr) };
        raise(crate::bf16::execute(op, arg as u32, fp, u64::from(fpcr)));
    }

    /// `CFINV` (FEAT_FlagM): invert the carry flag (bit 29 of `nzcv`).
    fn slow_flagm_cfinv(cpu, _arg) {
        // SAFETY: the caller's contract.
        unsafe { (*cpu).nzcv ^= 1 << 29 };
    }

    /// `AXFLAG` (FEAT_FlagM2): Arm float-compare NZCV -> external NZCV.
    /// Z' = Z | V, C' = C & ~V, N' = V' = 0.
    fn slow_flagm_axflag(cpu, _arg) {
        // SAFETY: the caller's contract.
        let nzcv = unsafe { &mut (*cpu).nzcv };
        let z = (*nzcv >> 30) & 1;
        let c = (*nzcv >> 29) & 1;
        let v = (*nzcv >> 28) & 1;
        *nzcv = ((z | v) << 30) | ((c & !v) << 29);
    }

    /// `XAFLAG` (FEAT_FlagM2): external NZCV -> Arm float-compare NZCV.
    /// N' = ~C & ~Z, Z' = Z & C, C' = C | Z, V' = ~C & Z.
    fn slow_flagm_xaflag(cpu, _arg) {
        // SAFETY: the caller's contract.
        let nzcv = unsafe { &mut (*cpu).nzcv };
        let z = (*nzcv >> 30) & 1;
        let c = (*nzcv >> 29) & 1;
        let n_out = (z ^ 1) & (c ^ 1);
        let z_out = z & c;
        let c_out = c | z;
        let v_out = z & (c ^ 1);
        *nzcv = (n_out << 31) | (z_out << 30) | (c_out << 29) | (v_out << 28);
    }

    /// `SETF8` / `SETF16` Wn (FEAT_FlagM): operand `rn | (is_16 << 8)`.
    fn slow_flagm_setf(cpu, arg) {
        let rn = (arg & 0x1f) as usize;
        let is_16 = (arg >> 8) & 1 != 0;
        // SAFETY: the caller's contract.
        let val = if rn == 31 { 0u32 } else { unsafe { (*cpu).regs[rn] as u32 } };
        let (n, prev, z) = if is_16 {
            ((val >> 15) & 1, (val >> 16) & 1, u32::from((val & 0xffff) == 0))
        } else {
            ((val >> 7) & 1, (val >> 8) & 1, u32::from((val & 0xff) == 0))
        };
        let v = prev ^ n;
        // SAFETY: the caller's contract.
        let nzcv = unsafe { &mut (*cpu).nzcv };
        let c_keep = *nzcv & (1 << 29);
        *nzcv = c_keep | (n << 31) | (z << 30) | (v << 28);
    }

    /// `RMIF` Xn, #shift, #mask (FEAT_FlagM): operand `rn | shift << 8 | mask << 16`.
    fn slow_flagm_rmif(cpu, arg) {
        let rn = (arg & 0x1f) as usize;
        let shift = ((arg >> 8) & 0x3f) as u32;
        let mask = ((arg >> 16) & 0xf) as u32;
        // SAFETY: the caller's contract.
        let val = if rn == 31 { 0u64 } else { unsafe { (*cpu).regs[rn] } };
        let bits = ((val.rotate_right(shift) as u32) & 0xf) << 28;
        let mask_bits = mask << 28;
        // SAFETY: the caller's contract.
        let nzcv = unsafe { &mut (*cpu).nzcv };
        *nzcv = (*nzcv & !mask_bits) | (bits & mask_bits);
    }

    /// `MSR DIT, #imm` (FEAT_DIT): operand `imm & 1`.
    fn slow_dit_set(cpu, arg) {
        // SAFETY: the caller's contract.
        unsafe { (*cpu).dit = (arg & 1) != 0 };
    }

    /// `MSR DIT, Xt` (FEAT_DIT): operand `rt`.
    fn slow_dit_msr(cpu, arg) {
        let rt = (arg & 0x1f) as usize;
        // SAFETY: the caller's contract.
        let val = if rt == 31 { 0 } else { unsafe { (*cpu).regs[rt] } };
        unsafe { (*cpu).dit = ((val >> 24) & 1) != 0 };
    }

    /// `MRS Xt, DIT` (FEAT_DIT): operand `rt`.
    fn slow_dit_mrs(cpu, arg) {
        let rt = (arg & 0x1f) as usize;
        if rt != 31 {
            // SAFETY: the caller's contract.
            let bit = u64::from(unsafe { (*cpu).dit }) << 24;
            unsafe { (*cpu).regs[rt] = bit };
        }
    }
}

/// Half-precision arithmetic: operand the instruction word.
///
/// Exported without mangling so the inline ARMv8.0 FP16 fast-path gadgets in
/// `features.S` can fall back here directly on `FZ16`/`FZ`/`AHP` or NaN inputs.
///
/// # Safety
/// The `slow_call` gadget's: `cpu` is the running frame's, and nothing
/// else holds a reference into it.
#[unsafe(no_mangle)]
pub unsafe extern "C" fn slow_fp16(
    cpu: *mut cpu_state,
    _tlb: *mut tlb,
    _addr: u64,
    arg: u64,
) -> c_int {
    use crate::fp16::{Decoded, Regs, decode, execute};
    let Decoded::Mine(i) = decode(arg as u32) else {
        return SLOW_OK;
    };
    // SAFETY: the caller's contract; each field is borrowed alone.
    let (fp, x, nzcv, fpcr) = unsafe { (fp(cpu), &mut (*cpu).regs, &mut (*cpu).nzcv, (*cpu).fpcr) };
    raise(execute(&i, &mut Regs { fp, x, nzcv }, u64::from(fpcr)));
    SLOW_OK
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ptr::null_mut;

    #[test]
    fn flagm_and_dit_slow_handlers_match_architecture() {
        let mut cpu = cpu_state::default();
        let p = &raw mut cpu;

        // CFINV flips C (bit 29) alone.
        cpu.nzcv = 0xa000_0000;
        unsafe { slow_flagm_cfinv(p, null_mut(), 0, 0) };
        assert_eq!(cpu.nzcv, 0x8000_0000);

        // AXFLAG / XAFLAG round-trip on the 4 IEEE compare encodings.
        for (arm, ext) in [
            (0x6000_0000u32, 0x6000_0000u32), // EQ (Z=1,C=1) -> Z=1,C=1
            (0x8000_0000, 0x0000_0000),       // LT (N=1) -> Z=0,C=0
            (0x2000_0000, 0x2000_0000),       // GT (C=1) -> Z=0,C=1
            (0x3000_0000, 0x4000_0000),       // UN (C=1,V=1) -> Z=1,C=0
        ] {
            cpu.nzcv = arm;
            unsafe { slow_flagm_axflag(p, null_mut(), 0, 0) };
            assert_eq!(cpu.nzcv, ext, "axflag({arm:#x})");
            unsafe { slow_flagm_xaflag(p, null_mut(), 0, 0) };
            assert_eq!(cpu.nzcv, arm, "xaflag({ext:#x})");
        }

        // SETF8 preserves C, sets N/Z/V from low 8 bits and bit 8.
        cpu.nzcv = 0x2000_0000; // C=1
        cpu.regs[3] = 0x0000_0080; // bit7=1, bit8=0 -> N=1, Z=0, V=1, C=1
        unsafe { slow_flagm_setf(p, null_mut(), 0, 3) };
        assert_eq!(cpu.nzcv, 0xb000_0000);
        // SETF16 on XZR (rn=31): val=0 -> N=0, Z=1, V=0, C preserved (1).
        unsafe { slow_flagm_setf(p, null_mut(), 0, 31 | (1 << 8)) };
        assert_eq!(cpu.nzcv, 0x6000_0000);

        // RMIF X2, #4, #0b1010 updates N and C only.
        cpu.regs[2] = 0x50; // ror 4 -> 0x5 (0b0101): bit3=0, bit1=0
        cpu.nzcv = 0xf000_0000;
        unsafe { slow_flagm_rmif(p, null_mut(), 0, 2 | (4 << 8) | (0b1010 << 16)) };
        assert_eq!(cpu.nzcv, 0x5000_0000);

        // DIT immediate, MSR, MRS.
        unsafe { slow_dit_set(p, null_mut(), 0, 1) };
        assert!(cpu.dit);
        unsafe { slow_dit_mrs(p, null_mut(), 0, 5) };
        assert_eq!(cpu.regs[5], 1 << 24);
        cpu.regs[6] = 0;
        unsafe { slow_dit_msr(p, null_mut(), 0, 6) };
        assert!(!cpu.dit);
        unsafe { slow_dit_mrs(p, null_mut(), 0, 5) };
        assert_eq!(cpu.regs[5], 0);
    }
}
