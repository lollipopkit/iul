//! File locking, for every filesystem at once.
//!
//! Locks belong to the inode, not to the filesystem holding it, which is why
//! this is one crate and not a `flock` entry in each `fs_ops`. The C treated
//! the two kinds of lock differently for no reason that survives inspection:
//! POSIX record locks were implemented here, generically, on `inode_data`,
//! while `flock(2)` was dispatched through `fs_ops` — so it worked only on the
//! mounts backed by a host file and answered `EBADF` everywhere else.
//!
//! realfs and fakefs still take `flock` themselves, and should: their files
//! are host files, possibly shared with a host process, and the host's lock is
//! then the one that matters. Everything else lands here.
//!
//! ## What holds what
//!
//! The set of locks hangs off `inode_data.locks` and is only ever touched
//! under `inode_data.lock`. A request that cannot be granted waits on
//! `inode_data.lock_released` through the kernel's `wait_for`, which is the
//! only interruptible wait there is — it records the sleeping task's condition
//! and lock so that delivering a signal can wake it. A Rust `Condvar` would
//! not be interruptible, and a guest blocked on a lock would then ignore
//! Ctrl-C for ever.

use std::os::raw::c_int;

mod bsd;
mod posix;

mod fcntl;
pub(crate) use fcntl::inode_of;

mod flock;
pub use fcntl::*;
pub use flock::*;

/// Public since 2026-09-06 so that `crates/kernel/fdcalls` can import
/// `flock_` from here instead of generating a second one. The two met over a C
/// ABI call that reinterpreted and checked nothing; rustc says they are
/// different types the moment the call is Rust. Not in
/// `crates/kernel/taskview` because only two crates want it and the shared set
/// costs every consumer a rebuild when its defining header changes.
// The shared Rust types and constants are re-exported by kernel-taskview.
pub use taskview::ffi;

// Guest errnos, negated as everywhere else in the tree.
use guest_errno::c_int_::{EAGAIN, EBADF, EDEADLK, EINTR, EINVAL, EOVERFLOW};
use util_guestlock::{GuestGuard, Woke};

/// Deadlock detection for blocking requests: Linux's `posix_locks_deadlock`.
///
/// A request that would wait for a lock whose owner is itself waiting --
/// directly or through others -- for a lock the requester holds can never be
/// granted, and Linux refuses it with `EDEADLK` instead of parking it for
/// ever. The table is process-wide and keyed by owner, because a cycle can run
/// through two files: A holds file 1 and waits for file 2, B holds file 2 and
/// waits for file 1. Open-file-description locks are exempt, as they are on
/// Linux, whose comment says why: their owner is a description, which can be
/// shared by processes that are not waiting on each other at all.
///
/// Until 2026-09-04 nothing here detected anything: `lock_probe` closed a
/// cycle between a parent and its child, and the request that closed it waited
/// until an alarm interrupted it.
/// Who a lock belongs to.
///
/// **Two kinds of address, and there were two `Owner` aliases.** A POSIX
/// record lock belongs to the descriptor *table*, so threads sharing one do
/// not lock each other out and a forked child does; a BSD `flock` and an
/// open-file-description lock (`F_OFD_SETLK`) belong to the *description*
/// instead.
///
/// Until 2026-09-16 that was `posix::Owner = usize` — documented as "an owner
/// is a `struct fdtable *`", which is true of one of the two things it carried
/// — and `bsd::Owner = usize` beside it. Two aliases of one underlying type in
/// one crate, for three meanings, so `bsd.release(posix_owner)` type-checked
/// as readily as the right call and `crates/fs/locks/src/flock.rs` passed
/// `fd as usize` to both.
///
/// No defect followed: a `struct fd` and a `struct fdtable` are different
/// allocations, so the kinds could never compare equal by accident. What it
/// cost is that the types said one thing and carried two.
///
/// **Compared, never dereferenced** — which is why the address inside is a
/// plain `usize` and why the pure-logic tests in [`posix`] and [`bsd`] can name
/// owners as `1` and `2`. That is the same trade `crates/kernel/epoll`'s
/// `SetId` and `FileId` make, and it is stated where they are defined too.
#[derive(Copy, Clone, Debug, PartialEq, Eq, PartialOrd, Ord)]
pub enum Owner {
    /// A `struct fdtable *`: every descriptor in one table shares this owner.
    Table(usize),
    /// A `struct fd *`: one open file description, shared by `dup` and `fork`
    /// and released when the description goes.
    Description(usize),
}

impl Owner {
    /// The description this descriptor is, as an owner — what a BSD lock and
    /// an `F_OFD_*` record lock both use.
    fn of_description(fd: &ffi::fd) -> Owner {
        Owner::Description(std::ptr::from_ref(fd) as usize)
    }
}

mod deadlock {
    use crate::Owner;
    use std::collections::{BTreeMap, BTreeSet, VecDeque};
    use std::sync::atomic::{AtomicU64, Ordering};
    use std::sync::{Mutex, MutexGuard};

    /// How far a chain is followed. Linux's `MAX_DEADLK_ITERATIONS`: a chain
    /// longer than this is not called a deadlock, and the request waits.
    const MAX_DEPTH: usize = 10;

    type WaitMap = BTreeMap<Owner, Vec<(u64, Vec<Owner>)>>;

    /// Who is waiting on whom, by owner and per-waiter token so multiple
    /// threads sharing one `Owner::Table` do not overwrite or erase each
    /// other's wait edges, and a write lock blocked on several readers records
    /// every blocker.
    static WAITS: Mutex<WaitMap> = Mutex::new(BTreeMap::new());
    static NEXT_WAITER_ID: AtomicU64 = AtomicU64::new(1);

    fn table() -> MutexGuard<'static, WaitMap> {
        WAITS.lock().unwrap_or_else(|e| e.into_inner())
    }

    /// Bounded BFS up to `MAX_DEPTH` edges from `blockers` looking for `requester`.
    fn walk(waits: &WaitMap, blockers: &[Owner], requester: Owner) -> bool {
        let mut visited: BTreeSet<Owner> = BTreeSet::new();
        let mut queue: VecDeque<(Owner, usize)> = VecDeque::new();
        for &b in blockers {
            if b == requester {
                return true;
            }
            if visited.insert(b) {
                queue.push_back((b, 0));
            }
        }
        while let Some((at, depth)) = queue.pop_front() {
            if depth >= MAX_DEPTH {
                continue;
            }
            if let Some(entries) = waits.get(&at) {
                for (_, nexts) in entries {
                    for &next in nexts {
                        if next == requester {
                            return true;
                        }
                        if visited.insert(next) {
                            queue.push_back((next, depth + 1));
                        }
                    }
                }
            }
        }
        false
    }

    /// An owner parked on one or more blockers, for as long as this exists.
    pub struct Waiting {
        id: u64,
        owner: Owner,
    }

    impl Waiting {
        /// Atomically check whether `owner` waiting on `blockers` would close a
        /// deadlock cycle and, if not, register the wait edge under the same lock.
        pub fn try_enter(owner: Owner, blockers: Vec<Owner>) -> Option<Waiting> {
            let mut waits = table();
            if walk(&waits, &blockers, owner) {
                return None;
            }
            let id = NEXT_WAITER_ID.fetch_add(1, Ordering::Relaxed);
            waits.entry(owner).or_default().push((id, blockers));
            Some(Waiting { id, owner })
        }
    }

    impl Drop for Waiting {
        fn drop(&mut self) {
            let mut waits = table();
            if let Some(entries) = waits.get_mut(&self.owner) {
                if let Some(pos) = entries.iter().position(|(id, _)| *id == self.id) {
                    entries.swap_remove(pos);
                }
                if entries.is_empty() {
                    waits.remove(&self.owner);
                }
            }
        }
    }

    #[cfg(test)]
    mod tests {
        use super::*;

        /// Owners by number, as this module's tests have always named them:
        /// the graph compares them and never reads through one, which is the
        /// same reason [`Owner`]'s address is a plain `usize`.
        fn o(n: usize) -> Owner {
            Owner::Table(n)
        }

        fn insert_edge(waits: &mut WaitMap, waiter: Owner, blockers: Vec<Owner>) {
            let id = NEXT_WAITER_ID.fetch_add(1, Ordering::Relaxed);
            waits.entry(waiter).or_default().push((id, blockers));
        }

        #[test]
        fn a_direct_cycle_is_refused_and_an_open_chain_is_not() {
            let mut waits = WaitMap::new();
            // B is waiting on A. A asking to wait on B closes the cycle.
            insert_edge(&mut waits, o(2), vec![o(1)]);
            assert!(walk(&waits, &[o(2)], o(1)));
            // A third party asking to wait on B is a chain, not a cycle.
            assert!(!walk(&waits, &[o(2)], o(3)));
            // And nobody waiting on the blocker at all.
            assert!(!walk(&WaitMap::new(), &[o(2)], o(1)));
        }

        #[test]
        fn a_cycle_through_others_is_found() {
            let mut waits = WaitMap::new();
            insert_edge(&mut waits, o(3), vec![o(2)]); // C waits on B
            insert_edge(&mut waits, o(2), vec![o(1)]); // B waits on A
            assert!(
                walk(&waits, &[o(3)], o(1)),
                "A waiting on C closes A -> C -> B -> A"
            );
            assert!(!walk(&waits, &[o(3)], o(9)));
        }

        #[test]
        fn a_chain_longer_than_linux_follows_is_not_called_a_deadlock() {
            let mut waits = WaitMap::new();
            for i in 2..=(MAX_DEPTH + 3) {
                insert_edge(&mut waits, o(i), vec![o(i - 1)]);
            }
            // The cycle would close at 1, which is MAX_DEPTH + 2 hops away.
            assert!(!walk(&waits, &[o(MAX_DEPTH + 3)], o(1)));
            // A cycle within the bound is found.
            assert!(walk(&waits, &[o(MAX_DEPTH + 1)], o(1)));
        }

        #[test]
        fn a_wait_is_recorded_only_while_it_lasts_and_multi_thread_waits_coexist() {
            let owner = o(0xdead_0001);
            let b1 = o(0xdead_0002);
            let b2 = o(0xdead_0003);
            let w1 = Waiting::try_enter(owner, vec![b1]).expect("first thread wait");
            let w2 = Waiting::try_enter(owner, vec![b2]).expect("second thread wait on same table");
            // Both blockers see a cycle back to `owner`.
            assert!(Waiting::try_enter(b1, vec![owner]).is_none());
            assert!(Waiting::try_enter(b2, vec![owner]).is_none());
            // Dropping thread 2's wait must NOT erase thread 1's wait.
            drop(w2);
            assert!(Waiting::try_enter(b1, vec![owner]).is_none());
            assert!(Waiting::try_enter(b2, vec![owner]).is_some());
            drop(w1);
            assert!(Waiting::try_enter(b1, vec![owner]).is_some());
        }

        #[test]
        fn write_lock_blocked_on_multiple_readers_detects_cycle_via_any_holder() {
            let a = o(0xbeef_0001);
            let b = o(0xbeef_0002);
            let c = o(0xbeef_0003);
            // B is waiting on C; A is not waiting on anyone.
            let _wb = Waiting::try_enter(b, vec![c]).expect("B waits on C");
            // C requests a write lock blocked by BOTH A and B -> must detect C -> B -> C.
            assert!(Waiting::try_enter(c, vec![a, b]).is_none());
        }

        /// **A table owner and a description owner are not the same owner**,
        /// even at one address.
        #[test]
        fn the_two_kinds_of_owner_are_distinct() {
            let mut waits = WaitMap::new();
            insert_edge(&mut waits, Owner::Description(1), vec![Owner::Description(2)]);
            assert!(walk(&waits, &[Owner::Description(1)], Owner::Description(2)));
            assert!(
                !walk(&waits, &[Owner::Table(1)], Owner::Description(2)),
                "a table owner is not the description owner at the same address"
            );
        }
    }
}

/// Both kinds of lock on one inode.
///
/// One allocation per inode that has ever been locked, made on demand and
/// freed when the inode goes away — or as soon as the last lock on it is
/// dropped; see [`InodeGuard`].
#[derive(Default)]
struct Locks {
    posix: posix::Set,
    bsd: bsd::Set,
}

impl Locks {
    fn is_empty(&self) -> bool {
        self.posix.is_empty() && self.bsd.is_empty()
    }
}

/// Tell `crates/fs/fdobj` what to do about a lock when a descriptor dies.
///
/// `flock_release` and `file_lock_remove_owned_by` were `extern "C"`
/// declarations under a `keep-c-abi` marker until 2026-09-09. The marker's
/// reason was right and has not changed — a file lock is owned by a descriptor,
/// so this crate depends on `fdobj` and a call the other way is a cycle. What
/// changed is that the edge no longer needs a symbol. `fs/inode`'s
/// `file_locks_destroy` was a third hook until 2026-10-01; the set is dropped
/// with the inode now.
///
/// Idempotent: after the first, each `OnceLock::set` is an acquire load that
/// fails.
fn install_hooks() {
    fs_fdobj::set_fd_locks_hook(&Hooks);
}

/// The descriptor half, as one object because the two always arrive together.
struct Hooks;

// Both methods are the free functions below.
impl fs_fdobj::FdLocks for Hooks {
    fn flock_release(&self, fd: &ffi::fd) {
        flock_release(fd);
    }
    fn remove_owned_by(&self, fd: &ffi::fd, owner: *mut ffi::fdtable) {
        file_lock_remove_owned_by(fd, owner);
    }
    fn held_by(&self, fd: &ffi::fd, table: *const ffi::fdtable) -> Vec<fs_fdobj::HeldLock> {
        held_by(fd, table)
    }
}

// ---------------------------------------------------------------------------
// The inode's lock and condition
// ---------------------------------------------------------------------------

/// Holds `inode_data.state` for as long as it exists, and drops the lock set
/// on the way out if nothing is left in it -- so a program locking and
/// unlocking in a loop does not leave a growing pile of empty sets behind it.
///
/// It held a raw `*mut inode_data` and took the embedded `lock_t` by hand
/// until 2026-10-01, and the set was a `*mut c_void` boxed and unboxed in four
/// `unsafe fn`s; the `GuestLock` owns the set now.
struct InodeGuard<'a>(GuestGuard<'a, ffi::InodeState>);

impl<'a> InodeGuard<'a> {
    fn new(inode: &'a ffi::inode_data) -> InodeGuard<'a> {
        InodeGuard(inode.state.lock())
    }

    /// The lock set, made if this inode has none yet.
    fn locks(&mut self) -> &mut Locks {
        self.0
            .locks
            .get_or_insert_with(|| {
                // The first lock set in the process, so the earliest moment
                // either hook can have anything to do: before this, every
                // inode's set is `None` and a closing descriptor releases
                // nothing. Installing here rather than at boot is the rule
                // CLAUDE.md states, and the condition it asks for holds
                // exactly.
                install_hooks();
                Box::<Locks>::default()
            })
            .downcast_mut()
            .expect("crates/fs/locks is the only writer of inode_data.state.locks")
    }

    /// Whether this inode has a lock set at all. A close asks before taking
    /// anything further.
    fn has_locks(&self) -> bool {
        self.0.locks.is_some()
    }

    /// Wake everything waiting for a lock on this inode to be released.
    fn notify(&self) {
        self.0.owner().notify(ffi::INODE_LOCK_RELEASED);
    }

    /// Release the inode lock, wait for someone to drop a lock, and take it
    /// again. `EINTR` if a signal arrived instead.
    fn wait(&mut self) -> Result<(), c_int> {
        match self.0.wait(ffi::INODE_LOCK_RELEASED, None) {
            Woke::Interrupted => Err(EINTR),
            Woke::Notified | Woke::TimedOut => Ok(()),
        }
    }
}

impl Drop for InodeGuard<'_> {
    fn drop(&mut self) {
        let empty = self
            .0
            .locks
            .as_deref()
            .and_then(|l| l.downcast_ref::<Locks>())
            .is_some_and(Locks::is_empty);
        if empty {
            self.0.locks = None;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exactly one of the three operations, with `LOCK_NB` optional.
    ///
    /// The C tested each bit separately, so `LOCK_SH|LOCK_EX` asked the host for
    /// both; and `sys_flock` used to look the descriptor up before applying any
    /// of this, so `flock(-1, 0)` answered `EBADF` — naming the argument that
    /// was fine.
    #[test]
    fn an_operation_is_one_of_three() {
        let sh = ffi::LOCK_SH_ as c_int;
        let ex = ffi::LOCK_EX_ as c_int;
        let un = ffi::LOCK_UN_ as c_int;
        let nb = ffi::LOCK_NB_ as c_int;

        assert_eq!(decode_flock(sh), Ok((Flock::Shared, true)));
        assert_eq!(decode_flock(ex), Ok((Flock::Exclusive, true)));
        assert_eq!(decode_flock(un), Ok((Flock::Unlock, true)));
        assert_eq!(decode_flock(ex | nb), Ok((Flock::Exclusive, false)));

        assert_eq!(decode_flock(0), Err(EINVAL), "no operation at all");
        assert_eq!(decode_flock(sh | ex), Err(EINVAL), "two at once");
        assert_eq!(
            decode_flock(nb),
            Err(EINVAL),
            "a modifier and nothing to modify"
        );
        assert_eq!(decode_flock(0x40), Err(EINVAL), "a bit that means nothing");
    }

    /// Making the first lock set installs the hook, and nothing else can
    /// catch it if it stops: with no hook a closing descriptor releases
    /// nothing, and with it a descriptor that holds no lock does nothing
    /// either. A missing install shows only in a running guest, as a record
    /// lock outliving the process that took it.
    ///
    /// Through [`InodeGuard::locks`] since 2026-10-01, which is the call site
    /// under test: an `inode_data` can be built without a filesystem now.
    #[test]
    fn the_first_lock_set_installs_what_frees_it() {
        let inode = ffi::inode_data::new(1, None);
        InodeGuard::new(&inode).locks();
        assert!(fs_fdobj::fd_locks_hook_installed());
    }

    /// What `/proc/<pid>/fdinfo` lists for a description: its own BSD and
    /// OFD locks, and a POSIX lock only through the description it was taken
    /// on and for the table that owns it. Linux's `__show_fd_locks` filters on
    /// both, measured by `fdinfo_probe`: a second description of the same file
    /// and a forked child sharing the first list none.
    #[test]
    fn a_description_lists_the_locks_it_holds_and_no_others() {
        use fs_fdobj::{HeldLock, LockClass};
        let mut a = ffi::fd::default();
        let mut b = ffi::fd::default();
        let inode = std::sync::Arc::new(ffi::inode_data::new(1, None));
        a.inode = Some(inode.clone());
        b.inode = Some(inode.clone());
        let (table, other) = (0x1000usize, 0x2000usize);
        let record = |fd: &ffi::fd, owner, kind, start, end| posix::Record {
            start,
            end,
            kind,
            owner,
            pid: 7,
            file: std::ptr::from_ref(fd) as usize,
        };
        {
            let mut guard = InodeGuard::new(&inode);
            let locks = guard.locks();
            let w = record(&a, Owner::Table(table), posix::Kind::Write, 0, 49);
            assert_eq!(locks.posix.apply(&w, Some(posix::Kind::Write)), posix::Applied::Granted { released: false });
            let r = record(&b, Owner::Description(std::ptr::from_ref(&b) as usize), posix::Kind::Read, 100, 109);
            assert_eq!(locks.posix.apply(&r, Some(posix::Kind::Read)), posix::Applied::Granted { released: false });
            locks.bsd.acquire(Owner::of_description(&b), bsd::Mode::Shared, 7);
        }
        let posix = HeldLock { class: LockClass::Posix, write: true, pid: 7, start: 0, end: Some(49) };
        assert_eq!(held_by(&a, table as *const _), [posix]);
        assert_eq!(held_by(&a, other as *const _), [], "another table owns none of them");
        assert_eq!(
            held_by(&b, table as *const _),
            [
                HeldLock { class: LockClass::Flock, write: false, pid: 7, start: 0, end: None },
                HeldLock { class: LockClass::Ofd, write: false, pid: 7, start: 100, end: Some(109) },
            ],
            "the flock first, then the record locks; a's POSIX lock is not b's"
        );
    }

    /// The set goes as soon as it is empty, and stays while it holds a lock.
    #[test]
    fn an_empty_lock_set_is_dropped_with_the_guard() {
        let inode = ffi::inode_data::new(1, None);
        InodeGuard::new(&inode).locks();
        assert!(inode.state.lock().locks.is_none(), "an empty set outlived its guard");

        let owner = Owner::Description(1);
        InodeGuard::new(&inode).locks().bsd.acquire(owner, bsd::Mode::Shared, 0);
        assert!(inode.state.lock().locks.is_some(), "a held lock was dropped");

        assert!(InodeGuard::new(&inode).locks().bsd.release(owner));
        assert!(inode.state.lock().locks.is_none());
    }
}
