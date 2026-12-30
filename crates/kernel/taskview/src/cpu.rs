//! The two places the *hardware* has to be told what `struct cpu_state` says.
//!
//! # Why a view crate has two instructions in it
//!
//! This crate is otherwise field reads, and deliberately: it exists so that a
//! syscall family can see `struct task` without an accessor per field. These
//! two are here because they are the same thing one step further — a field of
//! `cpu_state` is not only read, it is *pushed to the register the guest
//! believes it set* — and because the alternative was three copies of four
//! lines each.
//!
//! There were three. `emu/arch/arm64/cpu.h`'s `cpu_fp_sync_to_host` and
//! `arm64_set_nzcv` are `static inline`, so a crate could not link to either;
//! `kernel/task.c` wrapped the first in `cpu_sync_fp_for_rs` and
//! `cpu_reset_fp_for_rs` for its two Rust callers, and
//! `crates/kernel/signaldeliver` and `crates/kernel/ptrace` each wrote the
//! second out again. Nothing compared them.
//!
//! `docs/remaining-c.md` named the pair as one of `kernel/task.c`'s "different
//! kinds of cannot" — *`task_set_current` and the two fp syncs are `static
//! inline`*. That was true of the C helper and not of the operation: two `msr`
//! instructions are two lines of `core::arch::asm!`, which
//! `crates/kernel/signaldeliver` had already written by 2026-09-05.

use crate::ffi;

/// Set the condition flags from a PSTATE word, masked to bits 31:28.
///
/// Only the four condition flags are modelled, so everything else in PSTATE
/// reads back as zero.
///
/// # Safety
/// `cpu` is live and not running.
#[inline]
pub unsafe fn set_nzcv(cpu: *mut ffi::cpu_state, pstate: u32) {
    unsafe {
        (*cpu).nzcv = pstate & 0xf000_0000;
    }
}

/// `PSTATE.DIT`, bit 24 of the pstate word.
pub const PSTATE_DIT: u64 = 1 << 24;

/// The PSTATE word a signal frame or `PTRACE_GETREGSET` reports: the condition
/// flags and DIT, the only two bits modelled.
///
/// A `&cpu_state` since 2026-10-16, when `_poked` -- the one byte another
/// thread writes -- became atomic and such a reference became sound.
#[inline]
pub fn pstate(cpu: &ffi::cpu_state) -> u64 {
    cpu.nzcv as u64 | if cpu.dit { PSTATE_DIT } else { 0 }
}

/// The inverse of [`pstate`]: the flags in both places (see [`set_nzcv`]) and
/// DIT. Every other bit is dropped, as it always was.
///
/// # Safety
/// `cpu` is live and not running.
#[inline]
pub unsafe fn set_pstate(cpu: *mut ffi::cpu_state, pstate: u64) {
    unsafe {
        set_nzcv(cpu, pstate as u32);
        (*cpu).dit = pstate & PSTATE_DIT != 0;
    }
}

/// The guest's `FPCR`, from a signal frame or a tracer: the bits it can set and
/// no others, as `gadget_msr_fpcr` keeps for an `MSR`.
///
/// [`fp_sync_to_host`] puts the word in the host's register, where a bit of a
/// feature the guest is not told about is not always ignored. See
/// [`ffi::FPCR_GUEST_BITS`].
///
/// # Safety
/// `cpu` is live and not running.
#[inline]
pub unsafe fn set_fpcr(cpu: *mut ffi::cpu_state, fpcr: u32) {
    unsafe { (*cpu).fpcr = fpcr & ffi::FPCR_GUEST_BITS };
}

/// Tell the host's floating-point control and status registers what the
/// guest's say.
///
/// The gadgets keep the two in step while guest code runs — `msr fpcr` writes
/// both — but a `sigreturn`, an `execve` and the start of a cloned thread all
/// change `cpu_state`'s copy from outside them, and the host has to be told:
/// the handler may have changed the rounding mode, and what the frame holds is
/// what the interrupted code was using.
///
/// The host registers were not written at all before this existed, so a guest's
/// `fesetround` was recorded, read back correctly by `fegetround`, and ignored
/// by every arithmetic instruction after it.
///
/// # The host runs with the guest's FPCR and FPSR
///
/// `fiber_enter` and `fiber_exit` do not switch them, so the engine's own code
/// runs under the guest's rounding mode, and any flag a host floating-point
/// operation raised would land in the guest's FPSR. That is a design premise,
/// not an oversight, and it holds because the engine does next to no floating
/// point on the syscall paths. Checked on 2026-09-30: with FPSR cleared,
/// `getpid`, `nanosleep`, reads of `/proc/uptime`, `/proc/loadavg` and
/// `/proc/stat`, a file write and a `readdir`, on realfs and fakefs, all left
/// it 0 as a real kernel does, and FPCR=RZ was unchanged across them. A
/// syscall path that starts doing float arithmetic has to save and restore
/// these, or it will leak flags into the guest.
///
/// Call it on the host thread that runs `cpu`: the registers written are the
/// calling thread's. That decides which guest is affected and touches no
/// memory, so it is not a safety condition.
#[inline]
pub fn fp_sync_to_host(cpu: &ffi::cpu_state) {
    let (fpcr, fpsr) = (cpu.fpcr as u64, cpu.fpsr as u64);
    // SAFETY: FPCR and FPSR are this thread's floating-point control and
    // status; writing them touches no memory.
    unsafe {
        core::arch::asm!("msr fpcr, {}", in(reg) fpcr, options(nomem, nostack));
        core::arch::asm!("msr fpsr, {}", in(reg) fpsr, options(nomem, nostack));
    }
}

/// Sync `cpu`'s masked `fpcr`/`fpsr` to the host registers and read `fpcr` back
/// into `cpu.fpcr`, matching `gadget_msr_fpcr`: bits the host does not support
/// are cleared, while software-emulated `FZ16` (`0x80000`) is preserved.
///
/// # Safety
/// `cpu` is live and belongs to the calling host thread.
#[inline]
pub unsafe fn fp_sync_and_readback(cpu: *mut ffi::cpu_state) {
    // SAFETY: caller guarantees `cpu` is live on this thread.
    unsafe {
        let masked = ((*cpu).fpcr & ffi::FPCR_GUEST_BITS) as u64;
        let fpsr = (*cpu).fpsr as u64;
        let readback: u64;
        core::arch::asm!(
            "msr fpcr, {fpcr}",
            "mrs {out}, fpcr",
            "msr fpsr, {fpsr}",
            fpcr = in(reg) masked,
            out = out(reg) readback,
            fpsr = in(reg) fpsr,
            options(nomem, nostack),
        );
        (*cpu).fpcr = (readback as u32 & ffi::FPCR_GUEST_BITS) | ((masked as u32) & 0x80000);
    }
}

/// Read the host hardware `FPSR` back into `cpu.fpsr`.
///
/// Hardware FP gadgets and software FP helpers accumulate exception flags
/// directly in the host `FPSR` register without writing `cpu.fpsr` on every
/// instruction. Call on the thread that runs `cpu` before snapshotting
/// registers for a signal frame, `fork`/`clone`, or a ptrace stop.
///
/// # Safety
/// `cpu` is live and belongs to the calling host thread.
#[inline]
pub unsafe fn fp_sync_from_host(cpu: *mut ffi::cpu_state) {
    let fpsr: u64;
    // SAFETY: reading this thread's FPSR touches no memory; caller guarantees
    // `cpu` is live and owned by this thread.
    unsafe {
        core::arch::asm!("mrs {}, fpsr", out(reg) fpsr, options(nomem, nostack));
        (*cpu).fpsr = fpsr as u32;
    }
}

/// What an `execve` does: the default rounding mode, in `cpu_state` *and* in
/// the hardware.
///
/// One function because it is one rule. It was `cpu_reset_fp_for_rs` in
/// `kernel/task.c`, whose whole content was these three lines.
///
/// # Safety
/// `cpu` is live and belongs to the calling host thread, between guest
/// instructions (no gadget running).
pub unsafe fn fp_reset(cpu: *mut ffi::cpu_state) {
    unsafe {
        (*cpu).fpcr = 0;
        (*cpu).fpsr = 0;
        fp_sync_to_host(&*cpu);
    }
}

/// Reset CPU architectural state for a new `execve` image, matching Linux's
/// `start_thread`, `fpsimd_flush_thread`, and `tls_thread_flush`.
///
/// Clears general-purpose registers, condition flags, DIT, SIMD/FP registers,
/// `TPIDR_EL0`, and the exclusive monitor so no prior image state leaks across
/// `execve`.
///
/// # Safety
/// `cpu` is live and belongs to the calling host thread, between guest
/// instructions (no gadget running).
pub unsafe fn reset_for_exec(cpu: *mut ffi::cpu_state, sp: u64, pc: u64) {
    unsafe {
        (*cpu).sp = sp;
        (*cpu).pc = pc;
        (*cpu).regs = [0; 31];
        (*cpu).nzcv = 0;
        (*cpu).dit = false;
        (*cpu).fp = [Default::default(); 32];
        (*cpu).tls_ptr = 0;
        (*cpu).excl_addr = u64::MAX;
        (*cpu).excl_val = 0;
        (*cpu).excl_val2 = 0;
        fp_reset(cpu);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The mask, which is the whole content of `set_nzcv` and was written out
    /// three times before this crate had it once.
    #[test]
    fn only_the_four_condition_flags_survive_a_pstate_word() {
        let mut cpu = ffi::cpu_state::default();
        // Every bit set: the four flags and everything this kernel does not
        // model.
        unsafe { set_nzcv(&raw mut cpu, 0xffff_ffff) };
        assert_eq!(cpu.nzcv, 0xf000_0000, "only 31:28 are kept");

        unsafe { set_nzcv(&raw mut cpu, 0x4000_0000) };
        assert_eq!(cpu.nzcv, 0x4000_0000);
    }

    #[test]
    fn reset_for_exec_clears_fp_tls_and_exclusive_monitor() {
        let mut cpu = ffi::cpu_state::default();
        cpu.regs.fill(0xdead_beef);
        cpu.nzcv = 0xf000_0000;
        cpu.dit = true;
        cpu.fp[0].d = [0x1111, 0x2222];
        cpu.fp[31].d = [0x3333, 0x4444];
        cpu.tls_ptr = 0x7fff_0000;
        cpu.excl_addr = 0x1000;
        cpu.excl_val = 42;
        cpu.excl_val2 = 99;
        cpu.fpcr = 0x0040_0000;
        cpu.fpsr = 0x1f;

        unsafe { reset_for_exec(&raw mut cpu, 0xabcd_0000, 0x40_1000) };
        assert_eq!(cpu.sp, 0xabcd_0000);
        assert_eq!(cpu.pc, 0x40_1000);
        assert!(cpu.regs.iter().all(|&r| r == 0));
        assert_eq!(cpu.nzcv, 0);
        assert!(!cpu.dit);
        assert!(cpu.fp.iter().all(|v| v.d == [0, 0]));
        assert_eq!(cpu.tls_ptr, 0);
        assert_eq!(cpu.excl_addr, u64::MAX);
        assert_eq!(cpu.excl_val, 0);
        assert_eq!(cpu.excl_val2, 0);
        assert_eq!(cpu.fpcr, 0);
        assert_eq!(cpu.fpsr, 0);
    }

    /// `FIZ`, `AH`, `NEP` and `EBF` are features the guest is not told about,
    /// and a rounding mode and flush-to-zero are what it may ask for.
    #[test]
    fn an_fpcr_from_outside_keeps_the_guests_bits_only() {
        let mut cpu = ffi::cpu_state::default();
        unsafe { set_fpcr(&raw mut cpu, u32::MAX) };
        assert_eq!(cpu.fpcr, ffi::FPCR_GUEST_BITS);
        assert_eq!(cpu.fpcr & 0x2007, 0);
        unsafe { set_fpcr(&raw mut cpu, 0x01c0_2007) };
        assert_eq!(cpu.fpcr, 0x01c0_0000);
    }
}
