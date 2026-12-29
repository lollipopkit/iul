//! The guest's `siginfo_t` and `sigval`: a wire format, 128 bytes.
//!
//! **A crate of its own since 2026-09-29**, for the reason
//! `crates/util/identity` is one. It was `crates/kernel/abi`'s
//! `signal_types.rs`, and `crates/kernel/sigqueue` depended on that whole
//! crate for this one type. That edge is what kept three of `struct fd`'s state
//! pointers opaque: `kernel-eventfd`, `fs-pipe` and `fs-tty` each run their
//! tests against the real `wait_for`, which reaches `kernel-sigqueue`, so
//! `kernel-abi` naming any of them would have been a cycle through a
//! dev-dependency. `kernel-abi` re-exports everything here, so no caller moved.

#![allow(non_camel_case_types)]

use emu_abi::{addr_t, dword_t, int_t, sdword_t, sqword_t};

/// `pid_t`, as `crates/kernel/abi` spells it. The same `i32`.
type pid_t_ = sdword_t;
/// `uid_t`, as `crates/kernel/abi` spells it. The same `u32`.
type uid_t_ = dword_t;

/* `sighand` and `sigqueue_state` were field-less `#[repr(C)]` placeholders
 * here until 2026-09-11. They are `kernel_sighand::SigHand` and
 * `kernel_sigqueue::Signals`, re-exported under those names by
 * `crates/kernel/taskview`'s `task_types.rs` — which is *above* this crate,
 * because both owning crates depend on it for `siginfo_`. So neither
 * placeholder could be replaced by a re-export in place; each had to be deleted
 * here in the same commit that added the one there, or `taskview::ffi`'s two
 * glob re-exports would make the name ambiguous rather than shadowed. */
#[repr(C)]
#[derive(Copy, Clone)]
pub union sigval_ {
    pub sv_int: int_t,
    pub sv_ptr: addr_t,
}
const _: () = {
    assert!(std::mem::size_of::<sigval_>() == 8, "Size of sigval_");
    assert!(std::mem::align_of::<sigval_>() == 8, "Alignment of sigval_");
    assert!(
        std::mem::offset_of!(sigval_, sv_int) == 0,
        "Offset of field: sigval_::sv_int"
    );
    assert!(
        std::mem::offset_of!(sigval_, sv_ptr) == 0,
        "Offset of field: sigval_::sv_ptr"
    );
};
impl Default for sigval_ {
    fn default() -> Self {
        Self { sv_ptr: 0 }
    }
}
#[repr(C)]
#[derive(Default, Copy, Clone)]
pub struct siginfo_ {
    pub sig: int_t,
    pub sig_errno: int_t,
    pub code: int_t,
    /// Bytes 12..16, which a guest reads as zero.
    ///
    /// The union is 8-aligned, so these four bytes were **padding** until
    /// 2026-09-30, and padding is not part of a value: `SigInfo { code, ..
    /// SigInfo::default() }` zeroed the fields and left these four bytes
    /// whatever the stack held, and every move of a `siginfo_` is free to do
    /// the same. `as_bytes` then handed them to the guest -- `sigtimedwait`,
    /// `waitid` and the signal frame copy all 128 bytes -- so a guest read four
    /// bytes of host stack where Linux's `clear_siginfo` gives it zeros, and
    /// reading them at all was undefined behaviour. A field is part of the
    /// value, so every construction and every move carries it.
    pub _pad0: int_t,
    /// Private so every `siginfo_` value is constructed via `Default` or
    /// `from_le_bytes` (initializing all 128 bytes) and mutated only through
    /// the padding-free setters below.
    fields: SigInfoFields,
}
impl siginfo_ {
    /// A zeroed `siginfo_` with `si_signo` and `si_code` set and all 112
    /// payload bytes explicitly initialised to zero.
    #[inline]
    pub const fn new(sig: int_t, code: int_t) -> Self {
        Self {
            sig,
            sig_errno: 0,
            code,
            _pad0: 0,
            fields: SigInfoFields { _pad: [0; 112] },
        }
    }

    /// The guest's 128 bytes, as the struct -- the header's four words and
    /// the union as its padding member, which every other member overlays.
    ///
    /// Safe, and a copy. It was the buffer's address cast to
    /// `*const siginfo_` and read through, which needed the buffer to be
    /// 8-aligned and a wrapper type to say so; decoding field by field needs
    /// neither.
    pub fn from_le_bytes(bytes: &[u8; 128]) -> siginfo_ {
        let word = |at: usize| int_t::from_le_bytes(bytes[at..at + 4].try_into().unwrap());
        let mut pad = [0 as std::ffi::c_char; 112];
        for (to, from) in pad.iter_mut().zip(&bytes[16..]) {
            *to = *from as std::ffi::c_char;
        }
        siginfo_ {
            sig: word(0),
            sig_errno: word(4),
            code: word(8),
            _pad0: word(12),
            fields: SigInfoFields { _pad: pad },
        }
    }

    /// Populate the `_kill` payload (`si_pid`, `si_uid`).
    #[inline]
    pub fn set_kill(&mut self, pid: pid_t_, uid: uid_t_) {
        self.fields.kill = SigInfoKill { pid, uid };
    }

    /// Populate the `_sigchld` payload (`si_pid`, `si_uid`, `si_status`, `si_utime`, `si_stime`).
    #[inline]
    pub fn set_child(
        &mut self,
        pid: pid_t_,
        uid: uid_t_,
        status: int_t,
        utime: sqword_t,
        stime: sqword_t,
    ) {
        self.fields.child = SigInfoChild {
            pid,
            uid,
            status,
            _pad: 0,
            utime,
            stime,
        };
    }

    /// Populate the `_sigfault` payload (`si_addr`).
    #[inline]
    pub fn set_fault_addr(&mut self, addr: addr_t) {
        self.fields.fault = SigInfoFault { addr };
    }

    /// Populate the `_timer` payload (`si_tid`, `si_overrun`, `si_value`).
    #[inline]
    pub fn set_timer(&mut self, timer: int_t, overrun: int_t, value: addr_t) {
        self.fields.timer = SigInfoTimer {
            timer,
            overrun,
            value: sigval_ { sv_ptr: value },
            _private: 0,
            _pad: 0,
        };
    }

    /// Update `si_overrun` in the `_timer` payload.
    #[inline]
    pub fn set_timer_overrun(&mut self, overrun: int_t) {
        self.fields.timer.overrun = overrun;
    }

    /// Read `si_tid` from the `_timer` payload.
    #[inline]
    pub fn timer_id(&self) -> int_t {
        // SAFETY: `fields` is private and every constructor/setter keeps all
        // 128 bytes initialised with no implicit padding.
        unsafe { self.fields.timer.timer }
    }

    /// Read `si_value.sival_ptr` (offset 24, shared by `_timer` and `_rt`).
    #[inline]
    pub fn timer_value_ptr(&self) -> addr_t {
        // SAFETY: as [`Self::timer_id`].
        unsafe { self.fields.timer.value.sv_ptr }
    }
}

#[repr(C)]
#[derive(Copy, Clone)]
pub union SigInfoFields {
    pub kill: SigInfoKill,
    pub child: SigInfoChild,
    pub fault: SigInfoFault,
    pub sigsys: SigInfoSys,
    pub timer: SigInfoTimer,
    pub _pad: [std::ffi::c_char; 112usize],
}
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct SigInfoKill {
    pub pid: pid_t_,
    pub uid: uid_t_,
}
const _: () = {
    assert!(std::mem::size_of::<SigInfoKill>() == 8, "Size of SigInfoKill");
    assert!(std::mem::align_of::<SigInfoKill>() == 4, "Alignment of SigInfoKill");
    assert!(std::mem::offset_of!(SigInfoKill, pid) == 0, "Offset of SigInfoKill::pid");
    assert!(std::mem::offset_of!(SigInfoKill, uid) == 4, "Offset of SigInfoKill::uid");
};
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct SigInfoChild {
    pub pid: pid_t_,
    pub uid: uid_t_,
    pub status: int_t,
    pub _pad: int_t,
    pub utime: sqword_t,
    pub stime: sqword_t,
}
const _: () = {
    assert!(std::mem::size_of::<SigInfoChild>() == 32, "Size of SigInfoChild");
    assert!(std::mem::align_of::<SigInfoChild>() == 8, "Alignment of SigInfoChild");
    assert!(std::mem::offset_of!(SigInfoChild, pid) == 0, "Offset of SigInfoChild::pid");
    assert!(std::mem::offset_of!(SigInfoChild, uid) == 4, "Offset of SigInfoChild::uid");
    assert!(std::mem::offset_of!(SigInfoChild, status) == 8, "Offset of SigInfoChild::status");
    assert!(std::mem::offset_of!(SigInfoChild, _pad) == 12, "Offset of SigInfoChild::_pad");
    assert!(std::mem::offset_of!(SigInfoChild, utime) == 16, "Offset of SigInfoChild::utime");
    assert!(std::mem::offset_of!(SigInfoChild, stime) == 24, "Offset of SigInfoChild::stime");
    assert!(
        std::mem::size_of::<SigInfoChild>()
            == std::mem::size_of::<pid_t_>()
                + std::mem::size_of::<uid_t_>()
                + 2 * std::mem::size_of::<int_t>()
                + 2 * std::mem::size_of::<sqword_t>(),
        "SigInfoChild has implicit padding"
    );
};
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct SigInfoFault {
    pub addr: addr_t,
}
const _: () = {
    assert!(std::mem::size_of::<SigInfoFault>() == 8, "Size of SigInfoFault");
    assert!(std::mem::align_of::<SigInfoFault>() == 8, "Alignment of SigInfoFault");
    assert!(std::mem::offset_of!(SigInfoFault, addr) == 0, "Offset of SigInfoFault::addr");
};
#[repr(C)]
#[derive(Debug, Default, Copy, Clone)]
pub struct SigInfoSys {
    pub addr: addr_t,
    pub syscall: int_t,
    pub _pad: int_t,
}
const _: () = {
    assert!(std::mem::size_of::<SigInfoSys>() == 16, "Size of SigInfoSys");
    assert!(std::mem::align_of::<SigInfoSys>() == 8, "Alignment of SigInfoSys");
    assert!(std::mem::offset_of!(SigInfoSys, addr) == 0, "Offset of SigInfoSys::addr");
    assert!(std::mem::offset_of!(SigInfoSys, syscall) == 8, "Offset of SigInfoSys::syscall");
    assert!(std::mem::offset_of!(SigInfoSys, _pad) == 12, "Offset of SigInfoSys::_pad");
    assert!(
        std::mem::size_of::<SigInfoSys>()
            == std::mem::size_of::<addr_t>() + 2 * std::mem::size_of::<int_t>(),
        "SigInfoSys has implicit padding"
    );
};
#[repr(C)]
#[derive(Default, Copy, Clone)]
pub struct SigInfoTimer {
    pub timer: int_t,
    pub overrun: int_t,
    pub value: sigval_,
    pub _private: int_t,
    pub _pad: int_t,
}
const _: () = {
    assert!(std::mem::size_of::<SigInfoTimer>() == 24, "Size of SigInfoTimer");
    assert!(std::mem::align_of::<SigInfoTimer>() == 8, "Alignment of SigInfoTimer");
    assert!(std::mem::offset_of!(SigInfoTimer, timer) == 0, "Offset of SigInfoTimer::timer");
    assert!(std::mem::offset_of!(SigInfoTimer, overrun) == 4, "Offset of SigInfoTimer::overrun");
    assert!(std::mem::offset_of!(SigInfoTimer, value) == 8, "Offset of SigInfoTimer::value");
    assert!(std::mem::offset_of!(SigInfoTimer, _private) == 16, "Offset of SigInfoTimer::_private");
    assert!(std::mem::offset_of!(SigInfoTimer, _pad) == 20, "Offset of SigInfoTimer::_pad");
    assert!(
        std::mem::size_of::<SigInfoTimer>()
            == 4 * std::mem::size_of::<int_t>() + std::mem::size_of::<sigval_>(),
        "SigInfoTimer has implicit padding"
    );
};
const _: () = {
    assert!(std::mem::size_of::<SigInfoFields>() == 112, "Size of SigInfoFields");
    assert!(std::mem::align_of::<SigInfoFields>() == 8, "Alignment of SigInfoFields");
    assert!(std::mem::offset_of!(SigInfoFields, kill) == 0, "Offset of SigInfoFields::kill");
    assert!(std::mem::offset_of!(SigInfoFields, child) == 0, "Offset of SigInfoFields::child");
    assert!(std::mem::offset_of!(SigInfoFields, fault) == 0, "Offset of SigInfoFields::fault");
    assert!(std::mem::offset_of!(SigInfoFields, sigsys) == 0, "Offset of SigInfoFields::sigsys");
    assert!(std::mem::offset_of!(SigInfoFields, timer) == 0, "Offset of SigInfoFields::timer");
    assert!(std::mem::offset_of!(SigInfoFields, _pad) == 0, "Offset of SigInfoFields::_pad");
};
impl Default for SigInfoFields {
    fn default() -> Self {
        Self { _pad: [0; 112] }
    }
}
const _: () = {
    assert!(std::mem::size_of::<siginfo_>() == 128, "Size of siginfo_");
    assert!(std::mem::align_of::<siginfo_>() == 8, "Alignment of siginfo_");
    assert!(std::mem::offset_of!(siginfo_, sig) == 0, "Offset of siginfo_::sig");
    assert!(std::mem::offset_of!(siginfo_, sig_errno) == 4, "Offset of siginfo_::sig_errno");
    assert!(std::mem::offset_of!(siginfo_, code) == 8, "Offset of siginfo_::code");
    assert!(std::mem::offset_of!(siginfo_, _pad0) == 12, "Offset of siginfo_::_pad0");
    assert!(std::mem::offset_of!(siginfo_, fields) == 16, "Offset of siginfo_::fields");
    // Every byte is a field's: the sum of the parts is the whole, so there is
    // no padding for a move to leave uninitialised.
    assert!(
        std::mem::size_of::<siginfo_>()
            == 4 * std::mem::size_of::<int_t>() + std::mem::size_of::<SigInfoFields>(),
        "siginfo_ has padding"
    );
};

#[cfg(test)]
mod tests {
    use super::*;

    fn to_bytes(info: &siginfo_) -> [u8; 128] {
        // SAFETY: `siginfo_` is 128 bytes with no implicit padding (asserted above)
        // and all constructors/setters initialise every byte.
        unsafe { std::mem::transmute_copy(info) }
    }

    #[test]
    fn new_and_from_le_bytes_round_trip_header_and_payload() {
        let mut raw = [0u8; 128];
        raw[0..4].copy_from_slice(&17i32.to_le_bytes()); // SIGCHLD
        raw[4..8].copy_from_slice(&0i32.to_le_bytes());
        raw[8..12].copy_from_slice(&1i32.to_le_bytes()); // CLD_EXITED
        raw[16..20].copy_from_slice(&1234i32.to_le_bytes());
        raw[20..24].copy_from_slice(&1000u32.to_le_bytes());
        raw[24..28].copy_from_slice(&42i32.to_le_bytes());
        raw[32..40].copy_from_slice(&500i64.to_le_bytes());
        raw[40..48].copy_from_slice(&600i64.to_le_bytes());

        let parsed = siginfo_::from_le_bytes(&raw);
        assert_eq!(parsed.sig, 17);
        assert_eq!(parsed.code, 1);
        assert_eq!(parsed._pad0, 0);
        assert_eq!(to_bytes(&parsed), raw);

        let mut built = siginfo_::new(17, 1);
        built.set_child(1234, 1000, 42, 500, 600);
        assert_eq!(to_bytes(&built), raw);
    }

    #[test]
    fn fault_kill_and_timer_setters_match_arm64_wire_offsets() {
        let mut fault = siginfo_::new(11, 1);
        fault.set_fault_addr(0xdead_beef_cafe_0000);
        let b = to_bytes(&fault);
        assert_eq!(u64::from_le_bytes(b[16..24].try_into().unwrap()), 0xdead_beef_cafe_0000);
        assert!(b[24..].iter().all(|&x| x == 0));

        let mut kill = siginfo_::new(15, 0);
        kill.set_kill(77, 1001);
        let b = to_bytes(&kill);
        assert_eq!(i32::from_le_bytes(b[16..20].try_into().unwrap()), 77);
        assert_eq!(u32::from_le_bytes(b[20..24].try_into().unwrap()), 1001);

        let mut timer = siginfo_::new(14, -2);
        timer.set_timer(9, 3, 0x1234_5678_9abc_def0);
        assert_eq!(timer.timer_id(), 9);
        assert_eq!(timer.timer_value_ptr(), 0x1234_5678_9abc_def0);
        timer.set_timer_overrun(12);
        let b = to_bytes(&timer);
        assert_eq!(i32::from_le_bytes(b[16..20].try_into().unwrap()), 9);
        assert_eq!(i32::from_le_bytes(b[20..24].try_into().unwrap()), 12);
        assert_eq!(u64::from_le_bytes(b[24..32].try_into().unwrap()), 0x1234_5678_9abc_def0);
        assert_eq!(i32::from_le_bytes(b[32..36].try_into().unwrap()), 0);
        assert_eq!(i32::from_le_bytes(b[36..40].try_into().unwrap()), 0);
    }
}
