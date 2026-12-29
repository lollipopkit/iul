//! Compile-time syscall number table and reporting metadata.

use super::*;
use kernel_syscallrestart::nr::*;

/// One number, or an inclusive range of them, pointing at one implementation.
///
/// The duplicate check is the reason this is a macro rather than an array
/// literal: a positional array would make a *missing* entry shift every number
/// after it, and a designated initialiser in C makes a *duplicate* silent. This
/// has neither failure.
///
/// It also records **whether the dispatcher names the number**, from the name
/// of the implementation, which is the only place that fact exists. See
/// `Table::reported`.
///
/// The three targets are stubs that read no argument, and the shim declares the
/// six registers the dispatcher passes so that the entry is a *coercion* rather
/// than a transmute. See [`at_res!`] for why that matters; the stubs themselves
/// are plain Rust functions now, with no calling convention of their own.
macro_rules! at {
    ($t:ident, $lo:literal ..= $hi:literal, $f:ident) => {{
        fn shim(_: u64, _: u64, _: u64, _: u64, _: u64, _: u64) -> i64 {
            $crate::SyscallValue::into_syscall_value($f())
        }
        let mut i = $lo;
        while i <= $hi {
            if $t.fns[i].is_some() {
                panic!("two implementations at one syscall number");
            }
            $t.fns[i] = Some(shim as $crate::Syscall);
            $t.reported[i] = is_reported(stringify!($f));
            i += 1;
        }
    }};
    ($t:ident, $n:ident, $f:ident) => {{
        const IDX: usize = $n as usize;
        fn shim(_: u64, _: u64, _: u64, _: u64, _: u64, _: u64) -> i64 {
            $crate::SyscallValue::into_syscall_value($f())
        }
        if $t.fns[IDX].is_some() {
            panic!("two implementations at one syscall number");
        }
        $t.fns[IDX] = Some(shim as $crate::Syscall);
        $t.reported[IDX] = is_reported(stringify!($f));
    }};
}

/// The same, for an implementation that answers `Result<T, Errno>`.
///
/// The trailing number is the implementation's **arity**, and the shim this
/// builds passes exactly that many of its arguments on. It is not a second
/// statement of something already written down: get it wrong and `$f` is called
/// with the wrong number of arguments, which does not compile.
///
/// # The shim declares six registers, and that is what makes the entry checked
///
/// Every macro here used to end in
/// `transmute::<*const (), Syscall>(shim as *const ())`, because a shim of
/// arity *n* is not a [`Syscall`] and the `*const ()` in the middle erases the
/// difference. What made that sound was **AAPCS64** — a callee reads the
/// argument registers it declares and ignores the rest — which is a property of
/// the target rather than anything the Rust ABI promises, and it was one of the
/// three contracts in this tree that the compiler could not check
/// (`docs/changelog/2026-09-11-three-abi-contracts-the-compiler-does-not-check.md`).
///
/// Declaring the padding registers costs nothing and removes the erasure: the
/// shim *is* a `Syscall`, `shim as Syscall` is a coercion `rustc` checks, and a
/// shim whose shape drifted would no longer compile rather than being called
/// through a pointer that says nothing. A `transmute` between two function
/// pointers is the one place a signature mismatch is completely silent, which
/// is why 450 of them were worth the six extra `_` per entry.
///
/// `tools/syscall-aliases.py` still has to exist: it asks whether one
/// implementation is registered at two *numbers*, which is a question about
/// Linux's argument lists and not about the calling convention.
macro_rules! at_res {
    ($t:ident, $n:ident, $f:ident, 0) => { at_res!(@build $t, $n, $f, (), (_, _, _, _, _, _)) };
    ($t:ident, $n:ident, $f:ident, 1) => { at_res!(@build $t, $n, $f, (a0), (_, _, _, _, _)) };
    ($t:ident, $n:ident, $f:ident, 2) => { at_res!(@build $t, $n, $f, (a0, a1), (_, _, _, _)) };
    ($t:ident, $n:ident, $f:ident, 3) => {
        at_res!(@build $t, $n, $f, (a0, a1, a2), (_, _, _))
    };
    ($t:ident, $n:ident, $f:ident, 4) => {
        at_res!(@build $t, $n, $f, (a0, a1, a2, a3), (_, _))
    };
    ($t:ident, $n:ident, $f:ident, 5) => {
        at_res!(@build $t, $n, $f, (a0, a1, a2, a3, a4), (_))
    };
    ($t:ident, $n:ident, $f:ident, 6) => {
        at_res!(@build $t, $n, $f, (a0, a1, a2, a3, a4, a5), ())
    };
    (@build $t:ident, $n:ident, $f:ident, ($($a:ident),*), ($($pad:tt),*)) => {{
        // A nested item, so each entry gets its own `shim` and the name cannot
        // collide with the next one's. The `$pad` list brings the declared
        // arity to six whatever the implementation's is; a wrong length is a
        // type error at the `as $crate::Syscall` below.
        //
        // `as _` and not `as u64`: the target is the implementation's own
        // declared parameter type, and that is the table's one narrowing
        // channel -- `tools/syscall-abi.py`'s rule 1 is the check on it. The
        // padding registers are never cast.
        //
        // **No `#[allow(clippy::unnecessary_cast)]` here.** There was one, and
        // it suppressed nothing at any of this macro's expansions: the lint
        // does not fire on a cast whose target is inferred, because `as _` can
        // be load-bearing for inference and clippy has no resolved type to
        // compare against. Measured by making it `#[expect]`, which reported
        // "this lint expectation is unfulfilled" once per entry. A suppression
        // with nothing under it is not free -- it waits, and covers whatever
        // lands on the same site next.
        fn shim($($a: u64,)* $($pad: u64,)*) -> i64 {
            $crate::answer($f($($a as _,)*))
        }
        const IDX: usize = $n as usize;
        if $t.fns[IDX].is_some() {
            panic!("two implementations at one syscall number");
        }
        $t.fns[IDX] = Some(shim as $crate::Syscall);
        $t.reported[IDX] = false;
    }};
}

/// The same again, for an implementation that **cannot fail**.
///
/// `getpid` has no error path and never will. Wrapping its answer in `Ok` to
/// reach [`at_res!`] would put a conversion layer where there is no contract to
/// convert, and would make the table say that a caller has an errno to handle.
/// This gets the same arity check and the same widening, and the table itself
/// records which syscalls those are — which is the one place that fact is
/// written down.
macro_rules! at_val {
    ($t:ident, $n:ident, $f:ident, 0) => { at_val!(@build $t, $n, $f, (), (_, _, _, _, _, _)) };
    ($t:ident, $n:ident, $f:ident, 1) => { at_val!(@build $t, $n, $f, (a0), (_, _, _, _, _)) };
    ($t:ident, $n:ident, $f:ident, 2) => { at_val!(@build $t, $n, $f, (a0, a1), (_, _, _, _)) };
    ($t:ident, $n:ident, $f:ident, 3) => {
        at_val!(@build $t, $n, $f, (a0, a1, a2), (_, _, _))
    };
    ($t:ident, $n:ident, $f:ident, 4) => {
        at_val!(@build $t, $n, $f, (a0, a1, a2, a3), (_, _))
    };
    ($t:ident, $n:ident, $f:ident, 5) => {
        at_val!(@build $t, $n, $f, (a0, a1, a2, a3, a4), (_))
    };
    ($t:ident, $n:ident, $f:ident, 6) => {
        at_val!(@build $t, $n, $f, (a0, a1, a2, a3, a4, a5), ())
    };
    (@build $t:ident, $n:ident, $f:ident, ($($a:ident),*), ($($pad:tt),*)) => {{
        // See [`at_res!`] for the `$pad` list, and for why there is no
        // `#[allow(clippy::unnecessary_cast)]` on this shim either.
        fn shim($($a: u64,)* $($pad: u64,)*) -> i64 {
            $crate::SyscallValue::into_syscall_value($f($($a as _,)*))
        }
        const IDX: usize = $n as usize;
        if $t.fns[IDX].is_some() {
            panic!("two implementations at one syscall number");
        }
        $t.fns[IDX] = Some(shim as $crate::Syscall);
        $t.reported[IDX] = false;
    }};
}

/// Whether an implementation's *name* is the stub the dispatcher names once.
///
/// A `const fn` over `stringify!`, because the answer has to be settled while
/// the table is built.
pub(super) const fn is_reported(name: &str) -> bool {
    let a = name.as_bytes();
    let b = b"syscall_stub";
    if a.len() != b.len() {
        return false;
    }
    let mut i = 0;
    while i < b.len() {
        if a[i] != b[i] {
            return false;
        }
        i += 1;
    }
    true
}

/// The highest number the table answers for, plus one.
///
/// 471 is `rseq_slice_yield`, the last one Linux 7.0 assigns
/// (`scripts/syscall.tbl` at v7.0). A number past the end is `ENOSYS`, which is
/// the dispatcher's business.
pub const SYSCALL_TABLE_SIZE: usize = 472;

/// `None` where Linux has assigned no number — 244 to 259 are the one gap — and
/// where this kernel has not been told about one.
pub static SYSCALL_TABLE: [Option<Syscall>; SYSCALL_TABLE_SIZE] = BUILT.fns;

/// Which numbers the dispatcher names once, on stderr, as unimplemented.
///
/// **A fact about the number, not about the function it points at.** It used to
/// be the second: the dispatcher compared the entry against `syscall_stub` with
/// `fn_addr_eq`, and `syscall_silent_stub` existed as a separate function with
/// the same body so that the comparison would answer no for a number a libc
/// probes and falls back from. A release link folds two functions with
/// identical bodies into one address, so it answered **yes for all 132 of
/// them** — `rseq`, which every glibc program calls at startup, was the visible
/// one. Being a `#[unsafe(no_mangle)] extern "C"` symbol does not prevent it;
/// two symbols can name one copy.
pub static REPORTED_STUB: [bool; SYSCALL_TABLE_SIZE] = BUILT.reported;

/// The table and the flags, built together so the `at!` macro states each
/// number once.
struct Table {
    fns: [Option<Syscall>; SYSCALL_TABLE_SIZE],
    reported: [bool; SYSCALL_TABLE_SIZE],
}

/// Evaluated at compile time; the two `static`s above are its halves, so
/// neither costs an indirection on the dispatch path.
const BUILT: Table = build();

const fn build() -> Table {
    let mut t = Table {
        fns: [None; SYSCALL_TABLE_SIZE],
        reported: [false; SYSCALL_TABLE_SIZE],
    };
    // I/O syscalls
    at_res!(t, NR_IO_SETUP, sys_io_setup, 2);
    at_res!(t, NR_IO_DESTROY, sys_io_destroy, 1);
    at_res!(t, NR_IO_SUBMIT, sys_io_submit, 3);
    at_res!(t, NR_IO_CANCEL, sys_io_cancel, 3);
    at_res!(t, NR_IO_GETEVENTS, sys_io_getevents, 5);
    // The twelve: four verbs crossed with three ways of naming the target. One
    // stub answering ENOTSUP until 2026-09-07 -- see crates/kernel/fdattr's
    // xattr module for why that was a true statement about the wrong thing.
    at_res!(t, NR_SETXATTR, sys_setxattr, 5);
    at_res!(t, NR_LSETXATTR, sys_lsetxattr, 5);
    at_res!(t, NR_FSETXATTR, sys_fsetxattr, 5);
    at_res!(t, NR_GETXATTR, sys_getxattr, 4);
    at_res!(t, NR_LGETXATTR, sys_lgetxattr, 4);
    at_res!(t, NR_FGETXATTR, sys_fgetxattr, 4);
    at_res!(t, NR_LISTXATTR, sys_listxattr, 3);
    at_res!(t, NR_LLISTXATTR, sys_llistxattr, 3);
    at_res!(t, NR_FLISTXATTR, sys_flistxattr, 3);
    at_res!(t, NR_REMOVEXATTR, sys_removexattr, 2);
    at_res!(t, NR_LREMOVEXATTR, sys_lremovexattr, 2);
    at_res!(t, NR_FREMOVEXATTR, sys_fremovexattr, 2);
    at_res!(t, NR_GETCWD, sys_getcwd, 2);
    // Retired with oprofile's dcookies: the number points at sys_ni_syscall,
    // and the arm64 reference answers ENOSYS (rarecalls_probe).
    at!(t, NR_LOOKUP_DCOOKIE, not_configured); // lookup_dcookie
    at_res!(t, NR_EVENTFD2, sys_eventfd2, 2);
    at_res!(t, NR_EPOLL_CREATE, sys_epoll_create, 1);
    at_res!(t, NR_EPOLL_CTL, sys_epoll_ctl, 4);
    at_res!(t, NR_EPOLL_PWAIT, sys_epoll_pwait, 6);
    at_res!(t, NR_DUP, sys_dup, 1);
    at_res!(t, NR_DUP3, sys_dup3, 3);
    at_res!(t, NR_FCNTL, sys_fcntl, 3);
    at_res!(t, NR_INOTIFY_INIT1, sys_inotify_init1, 1);
    at_res!(t, NR_INOTIFY_ADD_WATCH, sys_inotify_add_watch, 3);
    at_res!(t, NR_INOTIFY_RM_WATCH, sys_inotify_rm_watch, 2);
    at_res!(t, NR_IOCTL, sys_ioctl, 3);
    at_res!(t, NR_IOPRIO_SET, sys_ioprio_set, 3);
    at_res!(t, NR_IOPRIO_GET, sys_ioprio_get, 2);
    at_res!(t, NR_FLOCK, sys_flock, 2);
    at_res!(t, NR_MKNODAT, sys_mknodat, 4);
    at_res!(t, NR_MKDIRAT, sys_mkdirat, 3);
    at_res!(t, NR_UNLINKAT, sys_unlinkat, 3);
    at_res!(t, NR_SYMLINKAT, sys_symlinkat, 3);
    at_res!(t, NR_LINKAT, sys_linkat, 5);
    at_res!(t, NR_RENAMEAT, sys_renameat, 4);
    at_res!(t, NR_UMOUNT2, sys_umount2, 2);
    at_res!(t, NR_MOUNT, sys_mount, 5);
    // pivot_root: not implemented. The mount table (crates/fs/mounttable) is
    // one global list keyed by mount-point strings, with no mount namespace
    // and no notion of which task's root sits on which mount, so moving the
    // root mount under put_old means rewriting every point and every task's
    // root and working directory. The reference answers the error paths
    // (ENOENT, ENOTDIR, EINVAL for a non-mount, EFAULT) and succeeds for a
    // real pivot; an ENOSYS is the honest answer until the move exists.
    at!(t, NR_PIVOT_ROOT, syscall_stub); // pivot_root
    // Retired in Linux 3.1 with knfsd's syscall interface: ENOSYS everywhere.
    at!(t, NR_NFSSERVCTL, not_configured); // nfsservctl
    at_res!(t, NR_STATFS_ARM64, sys_statfs_arm64, 2);
    at_res!(t, NR_FSTATFS_ARM64, sys_fstatfs_arm64, 2);
    at_res!(t, NR_TRUNCATE64, sys_truncate64, 2);
    at_res!(t, NR_FTRUNCATE64, sys_ftruncate64, 2);
    at_res!(t, NR_FALLOCATE, sys_fallocate, 4);
    at_res!(t, NR_FACCESSAT3, sys_faccessat3, 3); // three arguments; 439 is the four-argument form
    at_res!(t, NR_CHDIR, sys_chdir, 1);
    at_res!(t, NR_FCHDIR, sys_fchdir, 1);
    at_res!(t, NR_CHROOT, sys_chroot, 1);
    at_res!(t, NR_FCHMOD, sys_fchmod, 2);
    at_res!(t, NR_FCHMODAT, sys_fchmodat, 3);
    at_res!(t, NR_FCHOWNAT, sys_fchownat, 5);
    at_res!(t, NR_FCHOWN32, sys_fchown32, 3);
    at_res!(t, NR_OPENAT, sys_openat, 4);
    at_res!(t, NR_CLOSE, sys_close, 1);
    at_res!(t, NR_VHANGUP, sys_vhangup, 0);
    at_res!(t, NR_PIPE2, sys_pipe2, 2);
    at_res!(t, NR_QUOTACTL, sys_quotactl, 4);
    at_res!(t, NR_GETDENTS64, sys_getdents64, 3);
    at_res!(t, NR_LSEEK64, sys_lseek64, 3);
    at_res!(t, NR_READ, sys_read, 3);
    at_res!(t, NR_WRITE, sys_write, 3);
    at_res!(t, NR_READV, sys_readv, 3);
    at_res!(t, NR_WRITEV, sys_writev, 3);
    at_res!(t, NR_PREAD, sys_pread, 4);
    at_res!(t, NR_PWRITE, sys_pwrite, 4);
    at_res!(t, NR_PREADV, sys_preadv, 5);
    at_res!(t, NR_PWRITEV, sys_pwritev, 5);
    at_res!(t, NR_SENDFILE64, sys_sendfile64, 4);
    at_res!(t, NR_PSELECT, sys_pselect, 6);
    at_res!(t, NR_PPOLL, sys_ppoll, 5);
    at_res!(t, NR_SIGNALFD4, sys_signalfd4, 4);
    at_res!(t, NR_VMSPLICE, sys_vmsplice, 4);
    at_res!(t, NR_SPLICE, sys_splice, 6);
    at_res!(t, NR_TEE, sys_tee, 4);
    at_res!(t, NR_READLINKAT, sys_readlinkat, 4);
    at_res!(t, NR_FSTATAT64, sys_fstatat64, 4);
    at_res!(t, NR_FSTAT64, sys_fstat64, 2);
    /* sync(2). A no-op that answers 0, and the only syscall_success_stub in
     * this table.
     *
     * Left as one deliberately, and the reason is worth writing down because
     * "answers success without doing the work" is otherwise exactly the shape
     * to fix. Linux's sync() writes back **every** filesystem on the machine,
     * and the host here has other tenants: a guest running `sync` in a loop
     * would schedule host-wide writeback, which is a cost an embedder never
     * agreed to. syncfs(fd) and fsync(fd) both do the real thing for what the
     * caller actually names, and those are what a program that cares about its
     * own data uses.
     *
     * What is lost is durability across a *host* crash for a guest that called
     * sync() and nothing else. That cannot be reproduced from a test, which is
     * why this is a note rather than a change. */
    at!(t, NR_SYNC, syscall_success_stub); // sync
    at_res!(t, NR_FSYNC, sys_fsync, 1);
    at_res!(t, NR_FDATASYNC, sys_fsync, 1); // fdatasync
    at_res!(t, NR_SYNC_FILE_RANGE, sys_sync_file_range, 4);
    at_res!(t, NR_TIMERFD_CREATE, sys_timerfd_create, 2);
    at_res!(t, NR_TIMERFD_SETTIME, sys_timerfd_settime, 4);
    at_res!(t, NR_TIMERFD_GETTIME, sys_timerfd_gettime, 2);
    at_res!(t, NR_UTIMENSAT, sys_utimensat, 4);
    // acct: CONFIG_BSD_PROCESS_ACCT=n. The reference has it (acct(file) is 0
    // as root, rarecalls_probe), and switching it on means writing an
    // acct_v3 record per exiting process, which nothing here produces;
    // accepting the file and writing nothing would be a success for
    // something that does not happen.
    at!(t, NR_ACCT, not_configured); // acct
    at_res!(t, NR_CAPGET, sys_capget, 2);
    at_res!(t, NR_CAPSET, sys_capset, 2);
    at_res!(t, NR_PERSONALITY, sys_personality, 1);
    at_val!(t, NR_EXIT, sys_exit, 1);
    at_val!(t, NR_EXIT_GROUP, sys_exit_group, 1);
    at_res!(t, NR_WAITID, sys_waitid, 5);
    at_val!(t, NR_SET_TID_ADDRESS, sys_set_tid_address, 1);
    at_res!(t, NR_UNSHARE, sys_unshare, 1);
    at_res!(t, NR_FUTEX, sys_futex, 6);
    at_res!(t, NR_SET_ROBUST_LIST, sys_set_robust_list, 2);
    at_res!(t, NR_GET_ROBUST_LIST, sys_get_robust_list, 3);
    at_res!(t, NR_NANOSLEEP, sys_nanosleep, 2);
    at_res!(t, NR_GETITIMER, sys_getitimer, 2);
    at_res!(t, NR_SETITIMER, sys_setitimer, 3);
    // CONFIG_KEXEC=n, which is the arm64 reference's answer too (ENOSYS for
    // every argument, rarecalls_probe), and for kexec_file_load at 294.
    at!(t, NR_KEXEC_LOAD, not_configured); // kexec_load
    // CONFIG_MODULES=n: there is no loader, and no module can be built against
    // this kernel. The reference has modules (ENOEXEC for a bad image, ENOENT
    // to unload a name that is not loaded); `probe_diff.sh` carries the
    // difference as `modules-not-configured`. 273 is finit_module.
    at!(t, NR_INIT_MODULE, not_configured); // init_module
    at!(t, NR_DELETE_MODULE, not_configured); // delete_module
    at_res!(t, NR_TIMER_CREATE, sys_timer_create, 3);
    at_res!(t, NR_TIMER_GETTIME, sys_timer_gettime, 2);
    at_res!(t, NR_TIMER_GETOVERRUN, sys_timer_getoverrun, 1);
    at_res!(t, NR_TIMER_SETTIME, sys_timer_settime, 4);
    at_res!(t, NR_TIMER_DELETE, sys_timer_delete, 1);
    at_res!(t, NR_CLOCK_SETTIME, sys_clock_settime, 2);
    at_res!(t, NR_CLOCK_GETTIME, sys_clock_gettime, 2);
    at_res!(t, NR_CLOCK_GETRES, sys_clock_getres, 2);
    at_res!(t, NR_CLOCK_NANOSLEEP, sys_clock_nanosleep, 4);
    at_res!(t, NR_SYSLOG, sys_syslog, 3);
    at_res!(t, NR_PTRACE, sys_ptrace, 4);
    at_res!(t, NR_SCHED_SETPARAM, sys_sched_setparam, 2);
    at_res!(t, NR_SCHED_SETSCHEDULER, sys_sched_setscheduler, 3);
    at_res!(t, NR_SCHED_GETSCHEDULER, sys_sched_getscheduler, 1);
    at_res!(t, NR_SCHED_GETPARAM, sys_sched_getparam, 2);
    at_res!(t, NR_SCHED_SETAFFINITY, sys_sched_setaffinity, 3);
    at_res!(t, NR_SCHED_GETAFFINITY, sys_sched_getaffinity, 3);
    at_val!(t, NR_SCHED_YIELD, sys_sched_yield, 0);
    at_res!(t, NR_SCHED_GET_PRIORITY_MAX, sys_sched_get_priority_max, 1);
    at_res!(t, NR_SCHED_GET_PRIORITY_MIN, sys_sched_get_priority_min, 1);
    at_res!(t, NR_SCHED_RR_GET_INTERVAL, sys_sched_rr_get_interval, 2);
    at_res!(t, NR_RESTART_SYSCALL, sys_restart_syscall, 0);
    at_res!(t, NR_KILL, sys_kill, 2);
    at_res!(t, NR_TKILL, sys_tkill, 2);
    at_res!(t, NR_TGKILL, sys_tgkill, 3);
    at_res!(t, NR_SIGALTSTACK, sys_sigaltstack, 2);
    at_res!(t, NR_RT_SIGSUSPEND, sys_rt_sigsuspend, 2);
    at_res!(t, NR_RT_SIGACTION, sys_rt_sigaction, 4);
    at_res!(t, NR_RT_SIGPROCMASK, sys_rt_sigprocmask, 4);
    at_res!(t, NR_RT_SIGPENDING, sys_rt_sigpending, 2);
    at_res!(t, NR_RT_SIGTIMEDWAIT, sys_rt_sigtimedwait, 4);
    at_res!(t, NR_RT_SIGQUEUEINFO, sys_rt_sigqueueinfo, 3);
    at_res!(t, NR_RT_SIGRETURN, sys_rt_sigreturn, 0);
    at_res!(t, NR_SETPRIORITY, sys_setpriority, 3);
    at_res!(t, NR_GETPRIORITY, sys_getpriority, 2);
    at_res!(t, NR_REBOOT, sys_reboot, 3);
    at_res!(t, NR_SETREGID, sys_setregid, 2);
    at_res!(t, NR_SETGID, sys_setgid, 1);
    at_res!(t, NR_SETREUID, sys_setreuid, 2);
    at_res!(t, NR_SETUID, sys_setuid, 1);
    at_res!(t, NR_SETRESUID, sys_setresuid, 3);
    at_res!(t, NR_GETRESUID, sys_getresuid, 3);
    at_res!(t, NR_SETRESGID, sys_setresgid, 3);
    at_res!(t, NR_GETRESGID, sys_getresgid, 3);
    at_val!(t, NR_SETFSUID, sys_setfsuid, 1);
    at_val!(t, NR_SETFSGID, sys_setfsgid, 1);
    at_res!(t, NR_TIMES, sys_times, 1);
    at_res!(t, NR_SETPGID, sys_setpgid, 2);
    at_res!(t, NR_GETPGID, sys_getpgid, 1);
    at_res!(t, NR_GETSID, sys_getsid, 1);
    at_res!(t, NR_SETSID, sys_setsid, 0);
    at_res!(t, NR_GETGROUPS, sys_getgroups, 2);
    at_res!(t, NR_SETGROUPS, sys_setgroups, 2);
    at_res!(t, NR_UNAME, sys_uname, 1);
    at_res!(t, NR_SETHOSTNAME, sys_sethostname, 2);
    at_res!(t, NR_SETDOMAINNAME, sys_setdomainname, 2);
    at_res!(t, NR_GETRLIMIT64, sys_getrlimit64, 2);
    at_res!(t, NR_SETRLIMIT64, sys_setrlimit64, 2);
    at_res!(t, NR_GETRUSAGE, sys_getrusage, 2);
    at_val!(t, NR_UMASK, sys_umask, 1);
    at_res!(t, NR_PRCTL, sys_prctl, 5);
    at_res!(t, NR_GETCPU, sys_getcpu, 3);
    at_res!(t, NR_GETTIMEOFDAY, sys_gettimeofday, 2);
    at_res!(t, NR_SETTIMEOFDAY, sys_settimeofday, 2);
    at_res!(t, NR_ADJTIMEX, sys_adjtimex, 1);
    at_val!(t, NR_GETPID, sys_getpid, 0);
    at_val!(t, NR_GETPPID, sys_getppid, 0);
    at_val!(t, NR_GETUID32, sys_getuid32, 0);
    at_val!(t, NR_GETEUID32, sys_geteuid32, 0);
    at_val!(t, NR_GETGID32, sys_getgid32, 0);
    at_val!(t, NR_GETEGID32, sys_getegid32, 0);
    at_val!(t, NR_GETTID, sys_gettid, 0);
    at_res!(t, NR_SYSINFO, sys_sysinfo, 1);
    at_res!(t, NR_MQ_OPEN, sys_mq_open, 4); // mq_open
    at_res!(t, NR_MQ_UNLINK, sys_mq_unlink, 1); // mq_unlink
    at_res!(t, NR_MQ_TIMEDSEND, sys_mq_timedsend, 5); // mq_timedsend
    at_res!(t, NR_MQ_TIMEDRECEIVE, sys_mq_timedreceive, 5); // mq_timedreceive
    at_res!(t, NR_MQ_NOTIFY, sys_mq_notify, 2); // mq_notify
    at_res!(t, NR_MQ_GETSETATTR, sys_mq_getsetattr, 3); // mq_getsetattr
    at_res!(t, NR_MSGGET, sys_msgget, 2);
    at_res!(t, NR_MSGCTL, sys_msgctl, 3);
    at_res!(t, NR_MSGRCV, sys_msgrcv, 5);
    at_res!(t, NR_MSGSND, sys_msgsnd, 4);
    at_res!(t, NR_SEMGET, sys_semget, 3);
    at_res!(t, NR_SEMCTL, sys_semctl, 4);
    at_res!(t, NR_SEMTIMEDOP, sys_semtimedop, 4);
    at_res!(t, NR_SEMOP, sys_semop, 3);
    at_res!(t, NR_SHMGET, sys_shmget, 3);
    at_res!(t, NR_SHMCTL, sys_shmctl, 3);
    at_res!(t, NR_SHMAT, sys_shmat, 3);
    at_res!(t, NR_SHMDT, sys_shmdt, 1);
    // Socket syscalls (no multiplexer on arm64)
    at_res!(t, NR_SOCKET, sys_socket, 3);
    at_res!(t, NR_SOCKETPAIR, sys_socketpair, 4);
    at_res!(t, NR_BIND, sys_bind, 3);
    at_res!(t, NR_LISTEN, sys_listen, 2);
    at_res!(t, NR_ACCEPT, sys_accept, 3);
    at_res!(t, NR_CONNECT, sys_connect, 3);
    at_res!(t, NR_GETSOCKNAME, sys_getsockname, 3);
    at_res!(t, NR_GETPEERNAME, sys_getpeername, 3);
    at_res!(t, NR_SENDTO, sys_sendto, 6);
    at_res!(t, NR_RECVFROM, sys_recvfrom, 6);
    at_res!(t, NR_SETSOCKOPT, sys_setsockopt, 5);
    at_res!(t, NR_GETSOCKOPT, sys_getsockopt, 5);
    at_res!(t, NR_SHUTDOWN, sys_shutdown, 2);
    at_res!(t, NR_SENDMSG, sys_sendmsg, 3);
    at_res!(t, NR_RECVMSG, sys_recvmsg, 3);
    at_res!(t, NR_READAHEAD, sys_readahead, 3);
    at_val!(t, NR_BRK, sys_brk, 1);
    at_res!(t, NR_MUNMAP, sys_munmap, 2);
    at_res!(t, NR_MREMAP, sys_mremap, 5);
    // The keyring calls: CONFIG_KEYS=n. A keyring is a kernel-held secret
    // store with per-session, per-user and per-thread scopes, quotas and
    // expiry, and what reads it (krb5, ecryptfs, iwd, systemd's credential
    // code) takes ENOSYS as "no keyring here" and keeps its secrets itself.
    // A store that accepted keys without the scoping would hand one
    // process's secret to another.
    at!(t, NR_ADD_KEY, not_configured); // add_key
    at!(t, NR_REQUEST_KEY, not_configured); // request_key
    at!(t, NR_KEYCTL, not_configured); // keyctl
    at_res!(t, NR_CLONE, sys_clone, 5);
    at_res!(t, NR_EXECVE, sys_execve, 3);
    at_res!(t, NR_MMAP64, sys_mmap64, 6);
    at_res!(t, NR_FADVISE64, sys_fadvise64, 4); // fadvise64
    // No swap area, and no filesystem here that could hold one: see
    // crates/kernel/pathcalls' swapquota.
    at_res!(t, NR_SWAPON, sys_swapon, 2);
    at_res!(t, NR_SWAPOFF, sys_swapoff, 1);
    at_res!(t, NR_MPROTECT, sys_mprotect, 3);
    at_res!(t, NR_MSYNC, sys_msync, 3);
    at_res!(t, NR_MLOCK, sys_mlock, 2);
    at_res!(t, NR_MUNLOCK, sys_munlock, 2);
    at_res!(t, NR_MLOCKALL, sys_mlockall, 1);
    at_res!(t, NR_MUNLOCKALL, sys_munlockall, 0);
    at_res!(t, NR_MINCORE, sys_mincore, 3); // mincore
    at_res!(t, NR_MADVISE, sys_madvise, 3);
    at_res!(t, NR_REMAP_FILE_PAGES, sys_remap_file_pages, 5);
    // The NUMA policy family, answered as a CONFIG_NUMA=n kernel answers: every
    // one of them ENOSYS, which is what the arm64 reference kernel gives (see
    // tests/guest/src/bin/mm_modern_probe.rs). `mbind` answered 0 for any
    // argument until 2026-11-11, which made this kernel claim one call of a
    // family whose other five it refused; libnuma's `numa_available()` asks
    // `get_mempolicy` and falls back on ENOSYS, so one answer for all six is
    // the consistent one.
    at!(t, NR_MBIND, not_configured); // mbind
    at!(t, NR_GET_MEMPOLICY, not_configured); // get_mempolicy
    at!(t, NR_SET_MEMPOLICY, not_configured); // set_mempolicy
    at!(t, NR_MIGRATE_PAGES, not_configured); // migrate_pages
    at!(t, NR_MOVE_PAGES, not_configured); // move_pages
    at_res!(t, NR_RT_TGSIGQUEUEINFO, sys_rt_tgsigqueueinfo, 4);
    // perf_event_open: CONFIG_PERF_EVENTS=n. There are no hardware counters
    // to hand a guest, and a software one (task-clock, page faults) would be a
    // number this kernel cannot keep -- the guest's CPU time is sampled from
    // the host on demand, not accumulated; see `itimer-no-cpu-clocks` in
    // tests/integration/probe_diff.sh. `perf` and profilers report "not
    // supported" for ENOSYS.
    at!(t, NR_PERF_EVENT_OPEN, not_configured); // perf_event_open
    at_res!(t, NR_ACCEPT4, sys_accept4, 4);
    at_res!(t, NR_RECVMMSG, sys_recvmmsg, 5);
    at_res!(t, NR_WAIT4, sys_wait4, 4);
    at_res!(t, NR_PRLIMIT64, sys_prlimit64, 4);
    at!(t, NR_FANOTIFY_INIT, syscall_stub); // fanotify_init
    at!(t, NR_FANOTIFY_MARK, syscall_stub); // fanotify_mark
    at_res!(t, NR_NAME_TO_HANDLE_AT, sys_name_to_handle_at, 5);
    at_res!(t, NR_OPEN_BY_HANDLE_AT, sys_open_by_handle_at, 3);
    at_res!(t, NR_CLOCK_ADJTIME, sys_clock_adjtime, 2);
    at_res!(t, NR_SYNCFS, sys_syncfs, 1);
    at_res!(t, NR_SETNS, sys_setns, 2);
    at_res!(t, NR_SENDMMSG, sys_sendmmsg, 4);
    at_res!(t, NR_PROCESS_VM_READV, sys_process_vm_readv, 6);
    at_res!(t, NR_PROCESS_VM_WRITEV, sys_process_vm_writev, 6);
    at_res!(t, NR_KCMP, sys_kcmp, 5);
    at!(t, NR_FINIT_MODULE, not_configured); // finit_module: CONFIG_MODULES=n, see 105
    at_res!(t, NR_SCHED_SETATTR, sys_sched_setattr, 3);
    at_res!(t, NR_SCHED_GETATTR, sys_sched_getattr, 4);
    at_res!(t, NR_RENAMEAT2, sys_renameat2, 5);
    at_res!(t, NR_SECCOMP, sys_seccomp, 3);
    at_res!(t, NR_GETRANDOM, sys_getrandom, 3);
    at_res!(t, NR_MEMFD_CREATE, sys_memfd_create, 2);
    // bpf: CONFIG_BPF_SYSCALL=n. Every BPF program type attaches to a kernel
    // hook -- a socket, a tracepoint, a cgroup -- that this kernel does not
    // have, so a verifier with nothing to attach to would accept programs that
    // never run. Seccomp's classic BPF is a different thing and is not this.
    at!(t, NR_BPF, not_configured); // bpf
    at_res!(t, NR_EXECVEAT, sys_execveat, 5);
    // userfaultfd: CONFIG_USERFAULTFD=n. Its whole contract is that a fault on
    // a registered range parks the faulting thread until another thread
    // resolves it, and a guest fault here is taken inside a gadget with no
    // way to park; registering a range that then faulted normally would break
    // the one promise the call makes. /dev/userfaultfd is absent too, as it is
    // on such a kernel.
    at!(t, NR_USERFAULTFD, not_configured); // userfaultfd
    at_res!(t, NR_MEMBARRIER, sys_membarrier, 3); // membarrier
    at_res!(t, NR_MLOCK2, sys_mlock2, 3);
    at_res!(t, NR_COPY_FILE_RANGE, sys_copy_file_range, 6);
    at_res!(t, NR_PREADV2, sys_preadv2, 6);
    at_res!(t, NR_PWRITEV2, sys_pwritev2, 6);
    // Protection keys need FEAT_S1POE, which this kernel does not emulate and
    // AT_HWCAP2 does not advertise. A kernel without CONFIG_ARCH_HAS_PKEYS has
    // no pkey syscalls at all, and the arm64 reference answers ENOSYS to all
    // three -- including `pkey_mprotect(..., -1)`, which on x86 is plain
    // mprotect.
    at!(t, NR_PKEY_MPROTECT, not_configured); // pkey_mprotect
    at!(t, NR_PKEY_ALLOC, not_configured); // pkey_alloc
    at!(t, NR_PKEY_FREE, not_configured); // pkey_free
    at_res!(t, NR_STATX, sys_statx, 5);

    // Linux 5.x+ syscalls. Most are stubbed and let glibc/musl/Node fall back
    // to the older ABI; the few that we actually implement unblock specific
    // CLIs that hit hard-error paths instead of falling back.
    at_res!(t, NR_IO_PGETEVENTS, sys_io_pgetevents, 6);
    // rseq. `ENOSYS` on purpose, which is what a kernel without CONFIG_RSEQ
    // answers, and glibc (`__rseq_size = 0`, `sched_getcpu` through getcpu)
    // and tcmalloc (no per-CPU caches) fall back on it.
    //
    // A registration obliges the kernel to keep `cpu_id`/`mm_cid` current and
    // to restart a critical section at its abort handler whenever the thread
    // is preempted or migrated or takes a signal inside it. Guest threads are
    // host threads here and the host's preemption is not observable, so two
    // threads reporting the same `cpu_id` can run at once on two host CPUs and
    // both commit -- the per-CPU data a critical section exists to protect
    // would be torn, silently. Unique ids per thread are no way out either:
    // `cpu_id` has to stay below the CPU count, which threads outnumber. A
    // registration that never aborts is worse than none, so there is none.
    // Silent because glibc issues it at every thread start.
    at!(t, NR_RSEQ, syscall_silent_stub); // rseq
    // 294 is kexec_file_load; the rest are numbers 64-bit arm64 never assigned
    // (403-423 are the 32-bit time64 calls).
    at!(t, 294..=423, syscall_silent_stub);
    at_res!(t, NR_PIDFD_SEND_SIGNAL, sys_pidfd_send_signal, 4);
    // io_uring: `ENOSYS` from all three, which is a kernel built without
    // CONFIG_IO_URING. The other way to be a 7.x kernel without io_uring is
    // `kernel.io_uring_disabled=2`, measured on 2026-11-11 against a 7.2
    // arm64 kernel with `tests/guest/src/bin/uring_probe.rs`: `EPERM` from
    // io_uring_setup, while io_uring_enter and io_uring_register still check
    // their descriptor (`EBADF`, and `EINVAL` for a blind register). Docker's
    // default seccomp profile answers `EPERM` to all three.
    //
    // `ENOSYS` is chosen because it is the answer every consumer reads as
    // "this kernel has none": libuv (Node) and liburing fall back on any
    // error, tokio-uring reports it, and some (systemd, QEMU) read `EPERM` as
    // a policy refusal and say so. A full implementation is out of scope for
    // this pass; silent, because libuv asks at every loop start.
    at!(t, NR_IO_URING_SETUP, syscall_silent_stub); // io_uring_setup
    at!(t, NR_IO_URING_ENTER, syscall_silent_stub); // io_uring_enter
    at!(t, NR_IO_URING_REGISTER, syscall_silent_stub); // io_uring_register
    at!(t, NR_OPEN_TREE, syscall_stub); // open_tree
    at!(t, NR_MOVE_MOUNT, syscall_stub); // move_mount
    at!(t, NR_FSOPEN, syscall_stub); // fsopen
    at!(t, NR_FSCONFIG, syscall_stub); // fsconfig
    at!(t, NR_FSMOUNT, syscall_stub); // fsmount
    at!(t, NR_FSPICK, syscall_stub); // fspick
    at_res!(t, NR_PIDFD_OPEN, sys_pidfd_open, 2); // pidfd_open
    at_res!(t, NR_CLONE3, sys_clone3, 2); // clone3 (bun/JSC uses it directly)
    at_res!(t, NR_CLOSE_RANGE, sys_close_range, 3); // *** unblocks Anthropic claude-cli ***
    // openat2. `ENOSYS` until 2026-11-11, on purpose: its `resolve` field is
    // what a caller asks for *containment* with -- `RESOLVE_BENEATH` and
    // `RESOLVE_NO_SYMLINKS` are how Go's `os.Root` and every container runtime
    // keep a path walk inside a subtree -- so a version that returned a
    // descriptor without enforcing them would hand back a file the caller
    // believes cannot be outside its root. The flags are enforced by the walk
    // in `crates/fs/path` (`Scope`), not merely accepted by the syscall.
    at_res!(t, NR_OPENAT2, sys_openat2, 4);
    at_res!(t, NR_PIDFD_GETFD, sys_pidfd_getfd, 3);
    at_res!(t, NR_FACCESSAT, sys_faccessat, 4); // faccessat2: the same call with a flags argument
    at_res!(t, NR_PROCESS_MADVISE, sys_process_madvise, 5);
    at_res!(t, NR_EPOLL_PWAIT2, sys_epoll_pwait2, 6);
    at!(t, NR_MOUNT_SETATTR, syscall_stub); // mount_setattr
    at_res!(t, NR_QUOTACTL_FD, sys_quotactl_fd, 4);
    // Landlock: CONFIG_SECURITY_LANDLOCK=n, and not in lsm_list_modules. A
    // ruleset is a sandbox, so a version that accepted rules without
    // enforcing them on every path walk would tell a program it is confined
    // when it is not -- the reason openat2 is ENOSYS above. Every Landlock
    // user (Go's landlock package, Rust's `landlock` crate, sandboxing tools)
    // probes with LANDLOCK_CREATE_RULESET_VERSION and runs unconfined, or
    // refuses to run, on ENOSYS -- the choice is theirs, as it should be.
    at!(t, NR_LANDLOCK_CREATE_RULESET, not_configured); // landlock_create_ruleset
    at!(t, NR_LANDLOCK_ADD_RULE, not_configured); // landlock_add_rule
    at!(t, NR_LANDLOCK_RESTRICT_SELF, not_configured); // landlock_restrict_self
    // memfd_secret: ENOSYS, which is what a 7.x kernel booted with
    // `secretmem.enable=0` or built without CONFIG_SECRETMEM answers. The
    // reference kernel has it, and its contract is that the *kernel* cannot
    // read the memory -- process_vm_readv of it is EFAULT there (measured by
    // mm_modern_probe) -- while the process can; a descriptor that handed out ordinary
    // shared memory would claim a protection it does not give.
    at!(t, NR_MEMFD_SECRET, not_configured); // memfd_secret
    at_res!(t, NR_PROCESS_MRELEASE, sys_process_mrelease, 2);
    at_res!(t, NR_FUTEX_WAITV, sys_futex_waitv, 5);
    // Linux 6.x and 7.0.
    at!(t, NR_SET_MEMPOLICY_HOME_NODE, not_configured); // set_mempolicy_home_node: CONFIG_NUMA=n, see 235
    at_res!(t, NR_CACHESTAT, sys_cachestat, 4);
    at_res!(t, NR_FCHMODAT2, sys_fchmodat2, 4);
    // No FEAT_GCS here, and a kernel without CONFIG_ARM64_GCS answers ENOSYS,
    // as the arm64 reference does.
    at!(t, NR_MAP_SHADOW_STACK, not_configured); // map_shadow_stack
    at_res!(t, NR_FUTEX_WAKE, sys_futex_wake, 4);
    at_res!(t, NR_FUTEX_WAIT, sys_futex_wait, 6);
    at_res!(t, NR_FUTEX_REQUEUE, sys_futex_requeue, 4);
    at_res!(t, NR_STATMOUNT, sys_statmount, 4);
    at_res!(t, NR_LISTMOUNT, sys_listmount, 4);
    at_res!(t, NR_LSM_GET_SELF_ATTR, sys_lsm_get_self_attr, 4);
    at_res!(t, NR_LSM_SET_SELF_ATTR, sys_lsm_set_self_attr, 4);
    at_res!(t, NR_LSM_LIST_MODULES, sys_lsm_list_modules, 3);
    at_res!(t, NR_MSEAL, sys_mseal, 3);
    at_res!(t, NR_SETXATTRAT, sys_setxattrat, 6);
    at_res!(t, NR_GETXATTRAT, sys_getxattrat, 6);
    at_res!(t, NR_LISTXATTRAT, sys_listxattrat, 5);
    at_res!(t, NR_REMOVEXATTRAT, sys_removexattrat, 4);
    at!(t, NR_OPEN_TREE_ATTR, syscall_stub); // open_tree_attr
    at_res!(t, NR_FILE_GETATTR, sys_file_getattr, 5);
    at_res!(t, NR_FILE_SETATTR, sys_file_setattr, 5);
    // listns (6.19): it lists namespace ids, which are what nsfs gives a
    // namespace -- and there are no namespaces here and no nsfs, so no id
    // that `ioctl(NS_GET_ID)` on a /proc/<pid>/ns file could be compared
    // with. ENOSYS is what every kernel before 6.19 answers, and lsns-style
    // callers fall back to /proc/<pid>/ns, which is absent here as well.
    at!(t, NR_LISTNS, not_configured); // listns
    // rseq_slice_yield yields the time-slice extension an rseq registration
    // asked for, and with no rseq (see 293) there is none to yield. `ENOSYS`,
    // which is also what the 7.2 arm64 reference answers (no
    // CONFIG_RSEQ_SLICE_EXTENSION there).
    at!(t, NR_RSEQ_SLICE_YIELD, syscall_stub); // rseq_slice_yield
    t
}
