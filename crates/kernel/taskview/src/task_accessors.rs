//! Accessors for individual task and thread-group objects.

use std::sync::atomic::Ordering;
use crate::ffi;

// `pid_of`, `tgid_of`, `is_zombie`, `group_of`, `creds_of`, `ptrace_of` and
// `comm_of` were raw-pointer accessors here; callers now read the fields on
// `task` directly or use `kernel_pids::Task`.

/// The calling thread's name, for a log line; empty before there is a task.
///
/// Takes the attribute lock, so not from inside [`with_current_attr`].
pub fn current_comm() -> String {
    with_current_attr(|a| String::from_utf8_lossy(a.name()).into_owned()).unwrap_or_default()
}

/// The calling thread's per-thread attributes — its name, its pdeath signal —
/// lent for `f` under their lock; `None` before there is a task. The rules are
/// `crates/kernel/procattr`'s; this is where they are kept.
pub fn with_current_attr<R>(f: impl FnOnce(&mut kernel_procattr::ThreadAttr) -> R) -> Option<R> {
    crate::with_current_task(|t| f(&mut locks::locked!(&t.attr)))
}

/// Where this thread's tid is cleared when it exits: `clear_child_tid`, set by
/// `CLONE_CHILD_CLEARTID` and `set_tid_address`. `PR_GET_TID_ADDRESS` reports
/// it. Only ever written by the thread itself, so reading it from the thread
/// needs no lock.
#[inline]
pub fn current_clear_tid() -> u64 {
    crate::with_current_task(|t| t.clear_tid.load(Ordering::Relaxed)).unwrap_or(0)
}

/// Mark this thread as parked, for `/proc`'s `S` and for the futex-stall
/// diagnostic that prints every thread's state.
///
/// `blocking` is the one field `tools/unread-fields.py` deliberately does not
/// report as unread, because that diagnostic is how a futex hang gets named.
#[inline]
pub fn set_blocking(blocking: bool) {
    crate::with_current_task(|t| t.blocking.store(blocking, Ordering::Relaxed));
}

/// `capable(cap)`: whether the calling task's effective set holds `cap`.
///
/// The one question every permission check asks of the caller, filesystem
/// ones included -- `setfsuid` takes the filesystem capabilities out of the
/// effective set, so there is no second, fsuid-based answer to keep in step.
/// It replaced `superuser()`, an effective uid of 0, on 2026-11-13: a root
/// process that dropped a capability kept every one of them.
#[inline]
pub fn capable(cap: u32) -> bool {
    crate::with_current_creds(|c| c.capable(cap)).unwrap_or(false)
}

/// The ids a filesystem stamps on a node the caller creates.
///
/// The **fs** ids, not the effective ones. They are the same until a guest
/// calls `setfsuid`, which is what makes this look like a rename — but a file
/// server that sets its fsuid to a caller's expects the file it then creates to
/// be stamped with that one.
#[inline]
pub fn current_fsids() -> (u32, u32) {
    crate::with_current_creds(|c| (c.fsuid(), c.fsgid())).unwrap_or((0, 0))
}

/// The filesystem context this thread group runs in — an embedder's token,
/// which a bind mount's translation hook is given so that it can answer
/// differently per process. 0 when there is no group.
#[inline]
pub fn current_fs_context() -> u64 {
    crate::with_current_group(|g| g.fs_context.load(std::sync::atomic::Ordering::Relaxed)).unwrap_or(0)
}

/// Run `f` with the accumulators this thread group's exited threads and reaped
/// children add to; `None` for a thread with no task or no group, which is
/// what a host thread that is not running a guest has, and what a task on its
/// way out has.
///
/// Safe for the reason [`crate::with_current_group`] is.
#[inline]
pub fn with_current_group_times<R>(f: impl FnOnce(&ffi::group_rusage) -> R) -> Option<R> {
    crate::with_current_group(|g| f(&g.times))
}
