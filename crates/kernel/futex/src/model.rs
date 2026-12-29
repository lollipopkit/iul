//! Futex identity and sharded wait queue model.
//!
//! # 256 sharded buckets
//!
//! Independent futex words hash into 256 buckets, each guarded by its own
//! [`GuestLock<Queue>`]. Operations touching two buckets (`requeue`,
//! `cmp_requeue_pi`) or multiple buckets (`futex_waitv`) acquire bucket locks
//! strictly in ascending bucket-index order so concurrent cross-bucket
//! operations can never deadlock.
//!
//! # One queue per bucket, three kinds of waiter
//!
//! - a **plain** waiter is `FUTEX_WAIT`, `futex_wait` or `futex_waitv`, parked
//!   on one or more [`Entry`]s and woken by whichever matches first;
//! - a **PI** waiter is `FUTEX_LOCK_PI`, parked behind an owner it named, and
//!   handed the lock by the owner's `FUTEX_UNLOCK_PI` rather than woken to race
//!   for it;
//! - a **requeue-PI** waiter is `FUTEX_WAIT_REQUEUE_PI`: plain on the condition
//!   word until `FUTEX_CMP_REQUEUE_PI` either locks the mutex on its behalf or
//!   turns it into a PI waiter on the mutex.
//!
//! Linux refuses to mix them on one word -- a `FUTEX_WAKE` that reaches a PI or
//! requeue-PI waiter answers `EINVAL` -- and so does this.
//!
//! # How a waiter learns what happened to it
//!
//! A waker never removes a waiter. It writes an [`Outcome`] into it, under the
//! lock, and notifies the condition variable that waiter is parked on, which is
//! that thread's own; the waiter reads its outcome and leaves. So "wake one"
//! means one -- a second waker skips a waiter that already has an outcome --
//! and `futex_waitv` learns *which* of its words woke it, which removal could
//! not tell it.
//!
//! # Priority inheritance is the handoff, not the priority
//!
//! This kernel has no priorities to inherit: every guest thread is a host
//! thread at the same priority. What a PI futex promises a caller that *is*
//! observable is ownership: the word holds the owner's tid, `FUTEX_UNLOCK_PI`
//! hands the lock to the oldest waiter by writing that waiter's tid (with
//! `FUTEX_WAITERS`) rather than releasing it, and a waiter whose owner died is
//! given the lock. That is what is implemented. Linux orders PI waiters by
//! priority and then FIFO; at one priority that is FIFO.
//!
//! # The owner dying
//!
//! A PI waiter sleeps until somebody hands it the lock, and the only somebody
//! is the owner. So an owner that exits holding the lock has to say so, which
//! is [`Table::owner_exited`]: it wakes every PI waiter behind it with
//! [`Outcome::OwnerGone`], and the winner takes the lock over in its own
//! address space -- the dying thread may not have the waiter's, for a shared
//! futex.
//!
//! The race is the waiter that looked the owner up, found it alive, and
//! enqueues after the owner's notice went past. The lookup cannot be done under
//! a bucket lock (it takes `pids_lock`, which the stall diagnostic holds while
//! asking this table how many are parked), so the notice bumps `Table::exits`
//! atomically, and a waiter that saw a different epoch before its lookup looks
//! again.

use std::ffi::c_int;
use std::sync::Arc;
use std::sync::atomic::{AtomicU64, AtomicUsize, Ordering};
use std::time::Instant;

use util_guestlock::{GuestGuard, GuestLock, Woke};
use util_synctypes::cond_t;

use crate::{EAGAIN, EDEADLK, EFAULT, EINTR, EINVAL, ENOMEM, EPERM, ESRCH, ETIMEDOUT};

const NUM_BUCKETS: usize = 256;

/// One address in one address space.
///
/// The address space is part of it because two processes can have the same
/// guest address mapped to different memory.
///
/// A **shared** futex — one without `FUTEX_PRIVATE_FLAG` — is not that. A
/// `MAP_SHARED` page survives `fork` uncopied, so one word is seen by two
/// processes with two different `struct mem`, and keying on the pair makes it
/// two futexes that cannot wake each other. Every `PTHREAD_PROCESS_SHARED`
/// mutex and every `sem_t` in shared memory is that shape, and a
/// `FUTEX_WAKE` from the other process was lost until 2026-08-31 —
/// `tests/guest/src/bin/futex_shared.rs` is what says so, and a real kernel
/// answers it.
///
/// So a shared futex is keyed on what the page is a page of, which is Linux's
/// identity too: the inode and offset for a file, and for shared anonymous
/// memory -- which has one mapping, handed on by `fork` -- the host address.
/// Never used to *read* the word: the caller closes over the guest address for
/// that.
#[derive(Clone, Copy, PartialEq, Eq, Hash, Debug)]
pub enum Key {
    Private { space: usize, addr: u64 },
    Host(u64),
    File { dev: u64, ino: u64, offset: u64 },
}

impl Key {
    /// The address space of a private futex and 0 for a shared one, for the
    /// watch's log line.
    pub(crate) fn space(self) -> usize {
        match self {
            Key::Private { space, .. } => space,
            Key::Host(_) | Key::File { .. } => 0,
        }
    }
}

fn mix64(mut x: u64) -> u64 {
    x ^= x >> 30;
    x = x.wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x ^= x >> 27;
    x = x.wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^ (x >> 31)
}

pub(crate) fn bucket_index(key: Key) -> usize {
    let h = match key {
        Key::Private { space, addr } => {
            mix64((addr >> 2) ^ (space as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15))
        }
        Key::Host(addr) => mix64(addr >> 2),
        Key::File { dev, ino, offset } => {
            mix64((offset >> 2) ^ ino.rotate_left(17) ^ dev.rotate_left(37))
        }
    };
    (h as usize) & (NUM_BUCKETS - 1)
}

/// One word a waiter is parked on, and the bits it will be woken for.
///
/// `bitset` is `FUTEX_WAIT_BITSET`'s mask and futex2's `mask`; `!0` for a
/// plain wait, which is what Linux calls `FUTEX_BITSET_MATCH_ANY`.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub struct Entry {
    pub key: Key,
    pub bitset: u32,
}

/// The PI futex word's three fields, as Linux's `futex.h` spells them.
pub const FUTEX_WAITERS: u32 = 0x8000_0000;
pub const FUTEX_OWNER_DIED: u32 = 0x4000_0000;
pub const FUTEX_TID_MASK: u32 = 0x3fff_ffff;

/// The PI futex word, as the caller reaches it. Called **with the bucket
/// locked**, for the reason [`Table::wait_any`]'s `check` is.
pub trait PiWord {
    /// The word, or `None` when the address is not mapped.
    fn read(&self) -> Option<u32>;
    /// Compare-and-swap. `None` when the address is not mapped for writing,
    /// `Some(Err(actual))` when the word was not `old`.
    fn cmpxchg(&self, old: u32, new: u32) -> Option<Result<(), u32>>;
}

/// What a waker decided about a waiter.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Outcome {
    /// Woken on this entry: `futex_waitv`'s answer.
    Woken(u32),
    /// The PI lock is this waiter's now; the word already says so.
    Handoff,
    /// The owner it was parked behind exited with the lock: take it over.
    OwnerGone(u32),
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
enum Kind {
    Plain,
    /// Parked behind `owner`, a tid, which [`Table::owner_exited`] matches.
    Pi { owner: u32 },
    /// `FUTEX_WAIT_REQUEUE_PI`, still on the condition word, bound for
    /// `target`.
    RequeuePi { target: Key },
}

/// One entry stored inside a bucket's queue, preserving its original index in
/// a `futex_waitv` wait vector (always `0` for single-entry waits).
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
struct WaitEntry {
    key: Key,
    bitset: u32,
    index: u32,
}

/// One entry, or a bucket-local subset of a `futex_waitv`'s entries.
///
/// An enum so that the overwhelmingly common single wait allocates nothing.
/// Multi-entry `futex_waitv` waiters store only the entries that currently
/// hash into *that* bucket, so a cross-bucket `requeue` never leaves stale
/// copies behind in other buckets.
#[derive(Clone)]
enum Entries {
    One(WaitEntry),
    Many(Vec<WaitEntry>),
}

impl Entries {
    fn as_slice(&self) -> &[WaitEntry] {
        match self {
            Entries::One(e) => std::slice::from_ref(e),
            Entries::Many(v) => v,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [WaitEntry] {
        match self {
            Entries::One(e) => std::slice::from_mut(e),
            Entries::Many(v) => v,
        }
    }

    /// The original wait-vector index of the first entry on `key` whose bits
    /// overlap.
    fn matching(&self, key: Key, bitset: u32) -> Option<u32> {
        self.as_slice()
            .iter()
            .find(|e| e.key == key && e.bitset & bitset != 0)
            .map(|e| e.index)
    }

    fn on(&self, key: Key) -> bool {
        self.as_slice().iter().any(|e| e.key == key)
    }
}

/// Per-thread condition variable and current bucket tracker.
///
/// A thread is in at most one futex wait at a time, so it keeps one `ThreadSlot`
/// from call to call. `bucket` tracks where a single-bucket waiter currently
/// lives if a cross-bucket `requeue` or `cmp_requeue_pi` moves it while asleep.
struct ThreadSlot {
    cond: cond_t,
    bucket: AtomicUsize,
}

thread_local! {
    static OWN: Arc<ThreadSlot> = Arc::new(ThreadSlot {
        cond: cond_t::new(),
        bucket: AtomicUsize::new(0),
    });
}

/// Shared coordination state for a `futex_waitv` whose entries may span
/// multiple buckets.
struct SharedWaitv {
    /// `0` while pending; `entry_index + 1` once a waker claims this waiter;
    /// `CANCELLED` once the waiting thread cancels on timeout or interruption.
    woken: AtomicU64,
    /// The lowest bucket index, where the waiting thread sleeps in `wait_on`.
    park_bucket: usize,
    /// 256-bit bitmap of every bucket this waiter has been placed in (including
    /// any target bucket reached via cross-bucket `requeue`), so teardown
    /// removes every copy cleanly without allocation or extra locks.
    touched: [AtomicU64; 4],
}

impl SharedWaitv {
    const CANCELLED: u64 = u64::MAX;

    fn new(park_bucket: usize) -> Arc<SharedWaitv> {
        Arc::new(SharedWaitv {
            woken: AtomicU64::new(0),
            park_bucket,
            touched: [const { AtomicU64::new(0) }; 4],
        })
    }

    fn mark_bucket(&self, bucket: usize) {
        self.touched[bucket >> 6].fetch_or(1u64 << (bucket & 63), Ordering::Release);
    }

    fn clear_bucket(&self, bucket: usize) {
        self.touched[bucket >> 6].fetch_and(!(1u64 << (bucket & 63)), Ordering::Release);
    }

    fn is_pending(&self) -> bool {
        self.woken.load(Ordering::Acquire) == 0
    }

    fn try_claim(&self, entry_idx: u32) -> bool {
        self.woken
            .compare_exchange(0, entry_idx as u64 + 1, Ordering::AcqRel, Ordering::Acquire)
            .is_ok()
    }

    /// Atomically transition from pending to `CANCELLED` on timeout or signal.
    /// Returns `Err(entry_idx)` if a waker already claimed this waiter first,
    /// preserving the wakeup token.
    fn try_cancel(&self) -> Result<(), usize> {
        match self.woken.compare_exchange(
            0,
            Self::CANCELLED,
            Ordering::AcqRel,
            Ordering::Acquire,
        ) {
            Ok(_) => Ok(()),
            Err(v) => {
                debug_assert!(v != 0 && v != Self::CANCELLED);
                Err((v - 1) as usize)
            }
        }
    }

    fn outcome_index(&self) -> Option<usize> {
        let v = self.woken.load(Ordering::Acquire);
        (v != 0 && v != Self::CANCELLED).then(|| (v - 1) as usize)
    }
}

/// A parked thread.
struct Waiter {
    id: u64,
    /// The guest tid, which a PI handoff writes into the word. 0 for a plain
    /// waiter, which never needs it.
    tid: u32,
    /// What the thread is parked on, and nobody else is.
    slot: Arc<ThreadSlot>,
    /// Changed by a requeue while this thread is asleep.
    entries: Entries,
    kind: Kind,
    /// Set by a waker under the bucket lock (for single-bucket waiters).
    outcome: Option<Outcome>,
    /// Non-`None` only for a multi-bucket `futex_waitv` waiter.
    shared: Option<Arc<SharedWaitv>>,
}

impl Waiter {
    /// The calling thread, about to park in `bucket`.
    fn new(
        id: u64,
        tid: u32,
        slot: Arc<ThreadSlot>,
        entries: Entries,
        kind: Kind,
        shared: Option<Arc<SharedWaitv>>,
    ) -> Waiter {
        Waiter { id, tid, slot, entries, kind, outcome: None, shared }
    }

    fn pending(&self) -> bool {
        match &self.shared {
            Some(s) => s.is_pending(),
            None => self.outcome.is_none(),
        }
    }

    /// Give a single-bucket waiter an outcome and schedule its wakeup.
    fn decide(&mut self, outcome: Outcome, wakes: &mut Wakes<'_>) {
        debug_assert!(self.shared.is_none());
        self.outcome = Some(outcome);
        wakes.add(&self.slot, None);
    }
}

struct WakeItem {
    slot: Arc<ThreadSlot>,
    /// If `Some(pb)`, a multi-bucket `futex_waitv` waiter was woken from a
    /// bucket other than its `park_bucket`. Briefly lock `pb` before signalling
    /// `slot.cond` so the notification cannot race the waiter's entry into
    /// `wait_on` on `pb`.
    sync_bucket: Option<usize>,
}

/// The waiters a call gave an outcome, to be run when this is dropped.
///
/// **Declared before any bucket guard**, so it drops after all bucket locks are
/// released: a thread woken while its bucket is still locked only runs into the
/// lock, and a cross-bucket `sync_bucket` acquisition never nests inside another
/// bucket lock.
struct Wakes<'a> {
    table: &'a Table,
    /// Nearly every wake is of one thread, and allocates nothing.
    first: Option<WakeItem>,
    rest: Vec<WakeItem>,
}

impl<'a> Wakes<'a> {
    fn new(table: &'a Table) -> Self {
        Self { table, first: None, rest: Vec::new() }
    }

    /// Ensure room for one more deferred `WakeItem` before claiming a waiter.
    fn reserve_one(&mut self) -> bool {
        self.first.is_none() || self.rest.try_reserve(1).is_ok()
    }

    fn add(&mut self, slot: &Arc<ThreadSlot>, sync_bucket: Option<usize>) {
        let item = WakeItem { slot: Arc::clone(slot), sync_bucket };
        if self.first.is_none() {
            self.first = Some(item);
        } else if self.rest.try_reserve(1).is_ok() {
            self.rest.push(item);
        } else {
            // Only reachable for non-cross-bucket wakes (cross-bucket callers
            // pre-reserve via `reserve_one` before claiming).
            debug_assert!(sync_bucket.is_none());
            waitfor::notify_all(&item.slot.cond);
        }
    }
}

impl Drop for Wakes<'_> {
    fn drop(&mut self) {
        for item in self.first.iter().chain(&self.rest) {
            if let Some(pb) = item.sync_bucket {
                let _guard = self.table.buckets[pb].queue.lock();
                waitfor::notify_all(&item.slot.cond);
            } else {
                waitfor::notify_all(&item.slot.cond);
            }
        }
    }
}

/// RAII guard for the pre-enqueue window of a bucket's lock-free waiter count.
/// Increments `waiters` and issues a `SeqCst` fence before the caller reads the
/// guest futex word (classic store-buffering barrier pairing with [`Table::wake`]).
/// If dropped before [`Self::disarm`] (on value mismatch, fault, or OOM), it
/// decrements the count back.
struct PendingWaiter<'a>(&'a AtomicUsize, bool);

impl<'a> PendingWaiter<'a> {
    fn enter(counter: &'a AtomicUsize) -> Self {
        counter.fetch_add(1, Ordering::Relaxed);
        std::sync::atomic::fence(Ordering::SeqCst);
        Self(counter, true)
    }

    fn disarm(mut self) {
        self.1 = false;
    }
}

impl Drop for PendingWaiter<'_> {
    fn drop(&mut self) {
        if self.1 {
            self.0.fetch_sub(1, Ordering::Release);
        }
    }
}

/// One sharded wait bucket and its lock-free pending-waiter counter.
#[repr(align(64))]
struct Bucket {
    queue: GuestLock<Queue>,
    /// Waiters queued in `queue` plus waiters inside the pre-enqueue check window.
    waiters: AtomicUsize,
}

impl Bucket {
    fn new() -> Self {
        Self {
            queue: GuestLock::new(Queue::default(), 0),
            waiters: AtomicUsize::new(0),
        }
    }
}

#[derive(Default)]
struct Queue {
    /// Oldest first, which is the order `FUTEX_WAKE` takes them in: Linux wakes
    /// the longest-waiting first, and handing a lock to the newest arrival
    /// starves everything behind it.
    waiters: Vec<Waiter>,
}

impl Queue {
    /// Give up to `max` pending waiters on `key` whose bits overlap an outcome.
    ///
    /// `Err` with the number already woken when a PI or requeue-PI waiter is
    /// on the word, which is Linux's `futex_wake`: the check is made per
    /// matching waiter, so those before it stay woken.
    fn take(
        &mut self,
        bucket: usize,
        key: Key,
        max: u32,
        bitset: u32,
        wakes: &mut Wakes<'_>,
    ) -> (u32, Option<c_int>) {
        let mut n = 0;
        for w in self.waiters.iter_mut() {
            if n >= max {
                break;
            }
            if !w.pending() || !w.entries.on(key) {
                continue;
            }
            if w.kind != Kind::Plain {
                return (n, Some(EINVAL));
            }
            if let Some(i) = w.entries.matching(key, bitset) {
                if let Some(shared) = &w.shared {
                    let sync = (shared.park_bucket != bucket).then_some(shared.park_bucket);
                    if sync.is_some() && !wakes.reserve_one() {
                        // Cannot store the cross-bucket wake item on OOM: stop
                        // before claiming so the waiter stays pending and is
                        // never lost.
                        break;
                    }
                    if shared.try_claim(i) {
                        wakes.add(&w.slot, sync);
                        n += 1;
                    }
                } else {
                    w.decide(Outcome::Woken(i), wakes);
                    n += 1;
                }
            }
        }
        (n, None)
    }

    /// Move up to `max` pending plain waiters from `from` to `to` within the
    /// same bucket, without waking them.
    fn move_same_bucket(&mut self, from: Key, to: Key, max: u32) -> Result<u32, c_int> {
        let mut n = 0;
        for w in self.waiters.iter_mut().filter(|w| w.pending()) {
            if n >= max {
                break;
            }
            if !w.entries.on(from) {
                continue;
            }
            if w.kind != Kind::Plain {
                return Err(EINVAL);
            }
            for e in w.entries.as_mut_slice().iter_mut().filter(|e| e.key == from) {
                e.key = to;
            }
            n += 1;
        }
        Ok(n)
    }

    fn count(&self, key: Key) -> usize {
        self.waiters
            .iter()
            .filter(|w| w.pending() && w.entries.on(key))
            .count()
    }

    /// The oldest pending PI waiter on `key`.
    fn first_pi(&mut self, key: Key) -> Option<&mut Waiter> {
        self.waiters
            .iter_mut()
            .find(|w| w.pending() && matches!(w.kind, Kind::Pi { .. }) && w.entries.on(key))
    }

    /// A PI waiter on `key` still parked behind `owner`, or told it died and
    /// not yet gone to take the lock over.
    fn has_pi_behind(&self, key: Key, owner: u32) -> bool {
        self.waiters.iter().any(|w| {
            w.entries.on(key)
                && match (w.kind, w.outcome) {
                    (Kind::Pi { owner: o }, None) => o == owner,
                    (Kind::Pi { .. }, Some(Outcome::OwnerGone(t))) => t == owner,
                    _ => false,
                }
        })
    }

    fn has_pi(&self, key: Key) -> bool {
        self.waiters
            .iter()
            .any(|w| w.pending() && matches!(w.kind, Kind::Pi { .. }) && w.entries.on(key))
    }

    /// Everybody parked behind the lock at `key` is parked behind `owner` now.
    fn set_pi_owner(&mut self, key: Key, owner: u32) {
        for w in self.waiters.iter_mut().filter(|w| w.pending() && w.entries.on(key)) {
            if let Kind::Pi { owner: o } = &mut w.kind {
                *o = owner;
            }
        }
    }

    fn position(&self, id: u64) -> usize {
        self.waiters
            .iter()
            .position(|w| w.id == id)
            .expect("a parked waiter is in the queue until it leaves")
    }

    fn remove(&mut self, id: u64) -> Waiter {
        let at = self.position(id);
        self.waiters.remove(at)
    }

    fn remove_if_present(&mut self, id: u64) -> bool {
        if let Some(at) = self.waiters.iter().position(|w| w.id == id) {
            self.waiters.remove(at);
            true
        } else {
            false
        }
    }
}

/// Move up to `max` pending plain waiters from `from_q` (bucket `from_b`) to
/// `to_q` (bucket `to_b`), where `from_b != to_b`.
#[allow(clippy::too_many_arguments)]
fn move_across_buckets(
    from_q: &mut Queue,
    to_q: &mut Queue,
    from_waiters: &AtomicUsize,
    to_waiters: &AtomicUsize,
    _from_b: usize,
    to_b: usize,
    from: Key,
    to: Key,
    max: u32,
) -> Result<u32, c_int> {
    if max == 0 {
        return Ok(0);
    }
    let mut n = 0;
    let mut i = 0;
    while i < from_q.waiters.len() && n < max {
        if !from_q.waiters[i].pending() || !from_q.waiters[i].entries.on(from) {
            i += 1;
            continue;
        }
        if from_q.waiters[i].kind != Kind::Plain {
            return Err(EINVAL);
        }
        if let Some(shared) = from_q.waiters[i].shared.clone() {
            // Multi-entry `futex_waitv` waiter: each bucket stores only its own
            // bucket-local subset of `(key, bitset, orig_index)`. Extract the
            // entries matching `from`, rewrite them to `to`, and merge into
            // `to_q`'s waiter (or insert a new waiter there). Reserve all
            // memory before mutating either queue so `ENOMEM` is atomic.
            let id = from_q.waiters[i].id;
            let moved_count = from_q.waiters[i]
                .entries
                .as_slice()
                .iter()
                .filter(|e| e.key == from)
                .count();
            let dest_pos = to_q.waiters.iter().position(|w| w.id == id);
            let mut new_vec = Vec::new();
            if let Some(dp) = dest_pos {
                if let Entries::Many(dest_entries) = &mut to_q.waiters[dp].entries {
                    if dest_entries.try_reserve(moved_count).is_err() {
                        return Err(ENOMEM);
                    }
                } else {
                    unreachable!("shared futex_waitv waiter always uses Entries::Many");
                }
            } else {
                if to_q.waiters.try_reserve(1).is_err()
                    || new_vec.try_reserve_exact(moved_count).is_err()
                {
                    return Err(ENOMEM);
                }
            }

            // Record `to_b` while holding both bucket locks so concurrent
            // teardown of `from_b` is guaranteed to observe `to_b`.
            shared.mark_bucket(to_b);

            let mut moved_into_existing = false;
            if let Some(dp) = dest_pos {
                let Entries::Many(dest_entries) = &mut to_q.waiters[dp].entries else {
                    unreachable!("shared futex_waitv waiter always uses Entries::Many");
                };
                if let Entries::Many(src_entries) = &mut from_q.waiters[i].entries {
                    let mut j = 0;
                    while j < src_entries.len() {
                        if src_entries[j].key == from {
                            let mut e = src_entries.remove(j);
                            e.key = to;
                            dest_entries.push(e);
                        } else {
                            j += 1;
                        }
                    }
                } else {
                    unreachable!("shared futex_waitv waiter always uses Entries::Many");
                }
                moved_into_existing = true;
            } else if let Entries::Many(src_entries) = &mut from_q.waiters[i].entries {
                let mut j = 0;
                while j < src_entries.len() {
                    if src_entries[j].key == from {
                        let mut e = src_entries.remove(j);
                        e.key = to;
                        new_vec.push(e);
                    } else {
                        j += 1;
                    }
                }
            } else {
                unreachable!("shared futex_waitv waiter always uses Entries::Many");
            }

            let empty_in_from = from_q.waiters[i].entries.as_slice().is_empty();
            if empty_in_from {
                let mut w = from_q.waiters.remove(i);
                if !moved_into_existing {
                    to_waiters.fetch_add(1, Ordering::SeqCst);
                    w.entries = Entries::Many(new_vec);
                    to_q.waiters.push(w);
                }
                from_waiters.fetch_sub(1, Ordering::Release);
            } else {
                if !moved_into_existing {
                    to_waiters.fetch_add(1, Ordering::SeqCst);
                    let w = &from_q.waiters[i];
                    to_q.waiters.push(Waiter::new(
                        w.id,
                        w.tid,
                        Arc::clone(&w.slot),
                        Entries::Many(new_vec),
                        w.kind,
                        Some(shared),
                    ));
                }
                i += 1;
            }
        } else {
            if to_q.waiters.try_reserve(1).is_err() {
                return Err(ENOMEM);
            }
            to_waiters.fetch_add(1, Ordering::SeqCst);
            let mut w = from_q.waiters.remove(i);
            for e in w.entries.as_mut_slice().iter_mut().filter(|e| e.key == from) {
                e.key = to;
            }
            w.slot.bucket.store(to_b, Ordering::Release);
            to_q.waiters.push(w);
            from_waiters.fetch_sub(1, Ordering::Release);
        }
        n += 1;
    }
    Ok(n)
}

/// Guards for either one bucket (`from_b == to_b`) or two buckets locked in
/// strictly ascending bucket-index order.
enum PairGuard<'a> {
    Same(GuestGuard<'a, Queue>),
    Both {
        first: GuestGuard<'a, Queue>,
        second: GuestGuard<'a, Queue>,
        from_is_first: bool,
    },
}

impl<'a> PairGuard<'a> {
    fn src_mut(&mut self) -> &mut Queue {
        match self {
            PairGuard::Same(q) => q,
            PairGuard::Both { first, second, from_is_first } => {
                if *from_is_first { first } else { second }
            }
        }
    }

    fn dst_mut(&mut self) -> &mut Queue {
        match self {
            PairGuard::Same(q) => q,
            PairGuard::Both { first, second, from_is_first } => {
                if *from_is_first { second } else { first }
            }
        }
    }
}

/// How a park ended.
enum Parked {
    Done(Outcome),
    /// `ETIMEDOUT` or `EINTR`, and what the waiter was when it gave up -- a
    /// requeue-PI waiter answers differently once it has been requeued.
    Failed(c_int, Kind),
}

/// Whether a tid names a live thread, asked **without** any bucket lock.
///
/// Remembered per iteration of the PI loops, so a retry that finds the same
/// owner under the same epoch does not ask again.
struct Liveness<'a> {
    alive: &'a dyn Fn(u32) -> bool,
    known: Option<(u32, u64, bool)>,
}

impl Liveness<'_> {
    /// `Some(answer)` if it is known for `owner` at `epoch`; `None` if the
    /// caller has to drop the lock and call [`Self::ask`].
    fn cached(&self, owner: u32, epoch: u64) -> Option<bool> {
        match self.known {
            Some((o, e, live)) if o == owner && e == epoch => Some(live),
            _ => None,
        }
    }

    fn ask(&mut self, owner: u32, epoch: u64) {
        self.known = Some((owner, epoch, (self.alive)(owner)));
    }
}

pub struct Table {
    buckets: Box<[Bucket; NUM_BUCKETS]>,
    next_id: AtomicU64,
    /// Bumped by every [`Table::owner_exited`]; see the module comment.
    exits: AtomicU64,
    /// Total live `Kind::Pi` waiters across all buckets.
    pi_waiters: AtomicUsize,
}

impl Default for Table {
    fn default() -> Table {
        Table::new()
    }
}

impl Table {
    pub fn new() -> Table {
        let buckets: Vec<Bucket> = (0..NUM_BUCKETS).map(|_| Bucket::new()).collect();
        let buckets: Box<[Bucket; NUM_BUCKETS]> = buckets
            .into_boxed_slice()
            .try_into()
            .ok()
            .expect("NUM_BUCKETS elements");
        Table {
            buckets,
            next_id: AtomicU64::new(1),
            exits: AtomicU64::new(0),
            pi_waiters: AtomicUsize::new(0),
        }
    }

    fn lock_pair(&self, from_b: usize, to_b: usize) -> PairGuard<'_> {
        if from_b == to_b {
            return PairGuard::Same(self.buckets[from_b].queue.lock());
        }
        let (lo, hi, from_is_first) = if from_b < to_b {
            (from_b, to_b, true)
        } else {
            (to_b, from_b, false)
        };
        let first = self.buckets[lo].queue.lock();
        let second = self.buckets[hi].queue.lock();
        PairGuard::Both { first, second, from_is_first }
    }

    fn enqueue(q: &mut Queue, w: Waiter) -> Result<(), c_int> {
        if q.waiters.try_reserve(1).is_err() {
            return Err(ENOMEM);
        }
        q.waiters.push(w);
        Ok(())
    }

    fn new_id(&self) -> u64 {
        self.next_id.fetch_add(1, Ordering::Relaxed)
    }

    fn own_slot() -> Arc<ThreadSlot> {
        OWN.with(Arc::clone)
    }

    fn account_leave(&self, kind: Kind) {
        if matches!(kind, Kind::Pi { .. }) {
            self.pi_waiters.fetch_sub(1, Ordering::SeqCst);
        }
    }

    /// Sleep until a waker gives `id` an outcome, `deadline` passes, or a
    /// signal. The waiter leaves its bucket either way, following any
    /// cross-bucket requeue that moved it while parked.
    fn park_single<'a>(
        &'a self,
        mut cur_b: usize,
        mut q: GuestGuard<'a, Queue>,
        slot: &Arc<ThreadSlot>,
        id: u64,
        deadline: Option<Instant>,
    ) -> Parked {
        let err = loop {
            // Re-sync bucket lock if a cross-bucket requeue moved us while asleep.
            loop {
                let actual = slot.bucket.load(Ordering::Acquire);
                if actual == cur_b {
                    break;
                }
                drop(q);
                cur_b = actual;
                q = self.buckets[cur_b].queue.lock();
            }

            let at = q.position(id);
            if let Some(o) = q.waiters[at].outcome {
                let w = q.waiters.remove(at);
                self.buckets[cur_b].waiters.fetch_sub(1, Ordering::Release);
                self.account_leave(w.kind);
                return Parked::Done(o);
            }

            let remaining = match deadline {
                Some(d) => match d.checked_duration_since(Instant::now()) {
                    Some(left) if !left.is_zero() => Some(left),
                    _ => break ETIMEDOUT,
                },
                None => None,
            };
            let woke = q.wait_on(&slot.cond, remaining);

            // Follow any cross-bucket requeue before inspecting outcome or giving up.
            loop {
                let actual = slot.bucket.load(Ordering::Acquire);
                if actual == cur_b {
                    break;
                }
                drop(q);
                cur_b = actual;
                q = self.buckets[cur_b].queue.lock();
            }

            // The outcome is checked **first**, whatever the wait said: a wake
            // that raced the deadline or a signal is still a wake.
            let at = q.position(id);
            if let Some(o) = q.waiters[at].outcome {
                let w = q.waiters.remove(at);
                self.buckets[cur_b].waiters.fetch_sub(1, Ordering::Release);
                self.account_leave(w.kind);
                return Parked::Done(o);
            }
            match woke {
                Woke::Notified => {}
                Woke::TimedOut => break ETIMEDOUT,
                Woke::Interrupted => break EINTR,
            }
        };
        let w = q.remove(id);
        self.buckets[cur_b].waiters.fetch_sub(1, Ordering::Release);
        self.account_leave(w.kind);
        Parked::Failed(err, w.kind)
    }

    /// `FUTEX_WAIT` on one word. 0 when woken, or a negative errno.
    ///
    /// `read` is called **with the bucket locked**, closing the window between
    /// value comparison and enqueue.
    pub fn wait(
        &self,
        key: Key,
        val: u32,
        bitset: u32,
        deadline: Option<Instant>,
        read: &dyn Fn() -> Option<u32>,
    ) -> c_int {
        let check = || match read() {
            None => Err(EFAULT),
            Some(seen) if seen != val => Err(EAGAIN),
            Some(_) => Ok(()),
        };
        match self.wait_any(&[Entry { key, bitset }], &check, deadline) {
            Ok(_) => 0,
            Err(e) => e,
        }
    }

    /// `futex_waitv`, and every wait: park on all of `entries` until one of
    /// them is woken. The index of that one, or a negative errno.
    ///
    /// `check` reads and compares every word, **with every involved bucket
    /// locked**, for the reason [`Self::wait`] gives; its error is the answer.
    pub fn wait_any(
        &self,
        entries: &[Entry],
        check: &dyn Fn() -> Result<(), c_int>,
        deadline: Option<Instant>,
    ) -> Result<usize, c_int> {
        if entries.iter().any(|e| e.bitset == 0) {
            return Err(EINVAL);
        }
        if entries.is_empty() {
            return Err(EINVAL);
        }

        // Fast path: single entry (all `FUTEX_WAIT` / `FUTEX_WAIT_BITSET` calls).
        if let [one] = entries {
            let b = bucket_index(one.key);
            let id = self.new_id();
            let slot = Self::own_slot();
            slot.bucket.store(b, Ordering::Relaxed);
            let mut q = self.buckets[b].queue.lock();
            let pending = PendingWaiter::enter(&self.buckets[b].waiters);
            check()?;
            Self::enqueue(
                &mut q,
                Waiter::new(
                    id,
                    0,
                    Arc::clone(&slot),
                    Entries::One(WaitEntry { key: one.key, bitset: one.bitset, index: 0 }),
                    Kind::Plain,
                    None,
                ),
            )?;
            pending.disarm();
            return match self.park_single(b, q, &slot, id, deadline) {
                Parked::Done(Outcome::Woken(i)) => Ok(i as usize),
                Parked::Done(_) => Ok(0),
                Parked::Failed(e, _) => Err(e),
            };
        }

        // Collect unique buckets in ascending order.
        let mut bucket_ids: Vec<usize> = Vec::new();
        bucket_ids.try_reserve_exact(entries.len()).map_err(|_| ENOMEM)?;
        for e in entries {
            bucket_ids.push(bucket_index(e.key));
        }
        bucket_ids.sort_unstable();
        bucket_ids.dedup();

        // Build each bucket's disjoint subset of entries, keeping the original
        // wait-vector index on each entry so a wake reports the exact index and
        // cross-bucket requeues never leave stale entries in other buckets.
        let mut per_bucket: Vec<Vec<WaitEntry>> = Vec::new();
        per_bucket.try_reserve_exact(bucket_ids.len()).map_err(|_| ENOMEM)?;
        for &b in &bucket_ids {
            let count = entries.iter().filter(|e| bucket_index(e.key) == b).count();
            let mut local = Vec::new();
            local.try_reserve_exact(count).map_err(|_| ENOMEM)?;
            for (idx, e) in entries.iter().enumerate() {
                if bucket_index(e.key) == b {
                    local.push(WaitEntry { key: e.key, bitset: e.bitset, index: idx as u32 });
                }
            }
            per_bucket.push(local);
        }

        // Multi-entry `futex_waitv` (even when all entries currently hash to
        // one bucket, because a later `requeue` could move one entry to a
        // different bucket): lock all involved buckets in ascending order,
        // verify values, enqueue bucket-local copies, release non-park buckets,
        // and park on `bucket_ids[0]`.
        let id = self.new_id();
        let slot = Self::own_slot();
        let park_bucket = bucket_ids[0];
        let shared = SharedWaitv::new(park_bucket);
        let mut guards: Vec<GuestGuard<'_, Queue>> = Vec::new();
        guards.try_reserve_exact(bucket_ids.len()).map_err(|_| ENOMEM)?;
        for &b in &bucket_ids {
            guards.push(self.buckets[b].queue.lock());
        }
        let mut pending_buckets: Vec<PendingWaiter<'_>> = Vec::new();
        pending_buckets.try_reserve_exact(bucket_ids.len()).map_err(|_| ENOMEM)?;
        for &b in &bucket_ids {
            self.buckets[b].waiters.fetch_add(1, Ordering::Relaxed);
            pending_buckets.push(PendingWaiter(&self.buckets[b].waiters, true));
        }
        std::sync::atomic::fence(Ordering::SeqCst);
        check()?;
        for g in &mut guards {
            if g.waiters.try_reserve(1).is_err() {
                return Err(ENOMEM);
            }
        }
        for p in pending_buckets {
            p.disarm();
        }
        for ((&b, g), local) in bucket_ids.iter().zip(guards.iter_mut()).zip(per_bucket) {
            shared.mark_bucket(b);
            g.waiters.push(Waiter::new(
                id,
                0,
                Arc::clone(&slot),
                Entries::Many(local),
                Kind::Plain,
                Some(Arc::clone(&shared)),
            ));
        }

        // Keep only `park_bucket`'s guard while sleeping.
        let mut park_guard = guards.drain(..1).next().expect("non-empty guards");
        drop(guards);

        let result = loop {
            // Check `shared.woken` under `park_bucket` before sleeping so a
            // cross-bucket waker that locks `park_bucket` to notify cannot race
            // ahead of `wait_on`.
            if let Some(idx) = shared.outcome_index() {
                break Ok(idx);
            }
            let remaining = match deadline {
                Some(d) => match d.checked_duration_since(Instant::now()) {
                    Some(left) if !left.is_zero() => Some(left),
                    _ => match shared.try_cancel() {
                        Ok(()) => break Err(ETIMEDOUT),
                        Err(idx) => break Ok(idx),
                    },
                },
                None => None,
            };
            let woke = park_guard.wait_on(&slot.cond, remaining);
            if let Some(idx) = shared.outcome_index() {
                break Ok(idx);
            }
            match woke {
                Woke::Notified => {}
                Woke::TimedOut => match shared.try_cancel() {
                    Ok(()) => break Err(ETIMEDOUT),
                    Err(idx) => break Ok(idx),
                },
                Woke::Interrupted => match shared.try_cancel() {
                    Ok(()) => break Err(EINTR),
                    Err(idx) => break Ok(idx),
                },
            }
        };

        // `shared.woken` is now terminal (either claimed or `CANCELLED`), so no
        // future wake or requeue can treat any linked copy as pending. Remove
        // from `park_bucket` and clear its bit under `park_guard`, then drain
        // `shared.touched` in a swap loop until empty so any in-flight requeue
        // that had already passed `pending()` before cancellation is cleaned up
        // (including one that moved an entry back into `park_bucket`).
        if park_guard.remove_if_present(id) {
            self.buckets[park_bucket].waiters.fetch_sub(1, Ordering::Release);
        }
        shared.clear_bucket(park_bucket);
        drop(park_guard);
        loop {
            let mut any = false;
            for (word_idx, word) in shared.touched.iter().enumerate() {
                let mut bits = word.swap(0, Ordering::AcqRel);
                if bits != 0 {
                    any = true;
                }
                while bits != 0 {
                    let tz = bits.trailing_zeros() as usize;
                    bits &= bits - 1;
                    let b = (word_idx << 6) | tz;
                    if self.buckets[b].queue.lock().remove_if_present(id) {
                        self.buckets[b].waiters.fetch_sub(1, Ordering::Release);
                    }
                }
            }
            if !any {
                break;
            }
        }
        result
    }

    /// `FUTEX_WAKE`: up to `max` waiters on `key` whose bitset overlaps. How
    /// many, or `EINVAL` for a PI waiter on the word -- after waking those
    /// before it, which is Linux's order.
    pub fn wake(&self, key: Key, max: u32, bitset: u32) -> Result<u32, c_int> {
        let b = bucket_index(key);
        // Store-buffering barrier pairing with `PendingWaiter::enter`: the
        // guest's store to the futex word happened before this syscall, so
        // seeing `waiters == 0` here guarantees no waiter is queued or checking
        // the old word in this bucket.
        std::sync::atomic::fence(Ordering::SeqCst);
        if self.buckets[b].waiters.load(Ordering::Relaxed) == 0 {
            return Ok(0);
        }
        self.wake_inner(key, max, bitset, || {})
    }

    /// The body, with a hook that runs **with the bucket locked** before the
    /// take. Production passes nothing; the test uses it to hold the lock past
    /// a waiter's deadline, which is the one interleaving that cannot be raced
    /// for reliably.
    fn wake_inner(
        &self,
        key: Key,
        max: u32,
        bitset: u32,
        before_take: impl FnOnce(),
    ) -> Result<u32, c_int> {
        let b = bucket_index(key);
        let mut wakes = Wakes::new(self);
        let mut q = self.buckets[b].queue.lock();
        before_take();
        let (n, err) = q.take(b, key, max, bitset, &mut wakes);
        match err {
            Some(e) => Err(e),
            None => Ok(n),
        }
    }

    /// [`Self::wake`], holding the bucket lock for `hold` first.
    #[cfg(test)]
    pub fn wake_after_holding(&self, key: Key, max: u32, hold: std::time::Duration) -> u32 {
        self.wake_inner(key, max, !0, || std::thread::sleep(hold)).unwrap()
    }

    /// Run every parked thread without deciding anything about it, as a notify
    /// that comes late does.
    #[cfg(test)]
    pub fn run_for_nothing(&self) {
        for bucket in self.buckets.iter() {
            for w in &bucket.queue.lock().waiters {
                waitfor::notify_all(&w.slot.cond);
            }
        }
    }

    /// Sum of every bucket's lock-free waiter counter, for invariant tests.
    #[cfg(test)]
    pub(crate) fn total_waiters_counter(&self) -> usize {
        self.buckets
            .iter()
            .map(|b| b.waiters.load(Ordering::Acquire))
            .sum()
    }

    /// `FUTEX_REQUEUE` / `FUTEX_CMP_REQUEUE` / `futex_requeue`: wake up to
    /// `wake_max` on `from`, then move up to `requeue_max` of the rest to `to`.
    ///
    /// `check`, when given, compares the first word **under the bucket locks**:
    /// done before taking them, a waiter could arrive with the new value between
    /// the comparison and the move and be moved onto a mutex it was never
    /// meant to wait on.
    pub fn requeue(
        &self,
        from: Key,
        to: Key,
        wake_max: u32,
        requeue_max: u32,
        check: Option<&dyn Fn() -> Result<(), c_int>>,
    ) -> Result<u32, c_int> {
        let from_b = bucket_index(from);
        let to_b = bucket_index(to);
        let mut wakes = Wakes::new(self);
        // Publish a pending waiter on a distinct destination bucket before
        // taking the locks so a concurrent lock-free `wake(to)` serializes on
        // `to_b`'s lock instead of returning 0 before moved waiters land.
        let _pending_dst = (from_b != to_b && requeue_max > 0)
            .then(|| PendingWaiter::enter(&self.buckets[to_b].waiters));
        let mut pair = self.lock_pair(from_b, to_b);
        if let Some(check) = check {
            check()?;
        }
        let (woken, err) = pair.src_mut().take(from_b, from, wake_max, !0, &mut wakes);
        if let Some(e) = err {
            return Err(e);
        }
        let moved = match &mut pair {
            PairGuard::Same(q) => q.move_same_bucket(from, to, requeue_max)?,
            PairGuard::Both { first, second, from_is_first } => {
                let (from_q, to_q) = if *from_is_first {
                    (&mut **first, &mut **second)
                } else {
                    (&mut **second, &mut **first)
                };
                move_across_buckets(
                    from_q,
                    to_q,
                    &self.buckets[from_b].waiters,
                    &self.buckets[to_b].waiters,
                    from_b,
                    to_b,
                    from,
                    to,
                    requeue_max,
                )?
            }
        };
        Ok(woken + moved)
    }

    /// How many are parked on `key`.
    pub fn waiters_on(&self, key: Key) -> usize {
        let b = bucket_index(key);
        if self.buckets[b].waiters.load(Ordering::Acquire) == 0 {
            return 0;
        }
        self.buckets[b].queue.lock().count(key)
    }

    // -------------------------------------------------------------- PI

    /// `FUTEX_LOCK_PI`, `FUTEX_LOCK_PI2` and (`try_only`) `FUTEX_TRYLOCK_PI`.
    /// 0 with the lock held, or a negative errno.
    ///
    /// `alive` answers whether a tid names a live thread; it is called with
    /// the bucket **unlocked**, see the module comment.
    pub fn lock_pi(
        &self,
        key: Key,
        tid: u32,
        word: &dyn PiWord,
        alive: &dyn Fn(u32) -> bool,
        deadline: Option<Instant>,
        try_only: bool,
    ) -> c_int {
        self.acquire_pi(key, tid, word, &mut Liveness { alive, known: None }, deadline, try_only, None)
    }

    #[allow(clippy::too_many_arguments)]
    fn acquire_pi(
        &self,
        key: Key,
        tid: u32,
        word: &dyn PiWord,
        live: &mut Liveness<'_>,
        deadline: Option<Instant>,
        try_only: bool,
        mut dead: Option<u32>,
    ) -> c_int {
        let b = bucket_index(key);
        loop {
            let mut q = self.buckets[b].queue.lock();
            let Some(v) = word.read() else { return EFAULT };
            let owner = v & FUTEX_TID_MASK;
            // Free, or held by the owner this thread was told has died.
            if owner == 0 || Some(owner) == dead {
                let waiters = if owner != 0 || q.has_pi(key) { FUTEX_WAITERS } else { 0 };
                match word.cmpxchg(v, tid | (v & FUTEX_OWNER_DIED) | waiters) {
                    None => return EFAULT,
                    Some(Err(_)) => continue,
                    Some(Ok(())) => {
                        q.set_pi_owner(key, tid);
                        return 0;
                    }
                }
            }
            if owner == tid {
                return EDEADLK;
            }
            let epoch = self.exits.load(Ordering::SeqCst);
            let Some(owner_alive) = live.cached(owner, epoch) else {
                drop(q);
                live.ask(owner, epoch);
                continue;
            };
            // Linux sets the bit before it looks the owner up, a trylock
            // included, so a dead owner and a refused trylock both leave it
            // set -- `futex2_probe` reads the word after each.
            if v & FUTEX_WAITERS == 0 {
                match word.cmpxchg(v, v | FUTEX_WAITERS) {
                    None => return EFAULT,
                    Some(Err(_)) => continue,
                    Some(Ok(())) => {}
                }
            }
            if try_only {
                return if owner_alive { EAGAIN } else { ESRCH };
            }
            // A dead owner with threads already parked behind it is a lock
            // that is being handed on: Linux attaches to the existing PI state
            // and queues. Only a dead owner nobody waits behind is `ESRCH`.
            if !owner_alive && !q.has_pi_behind(key, owner) {
                return ESRCH;
            }
            // Publish `pi_waiters += 1` (SeqCst) and recheck `exits` (SeqCst)
            // before parking so an `owner_exited` on another core cannot both
            // miss `pi_waiters` and precede our `exits` observation (Dekker).
            self.pi_waiters.fetch_add(1, Ordering::SeqCst);
            if self.exits.load(Ordering::SeqCst) != epoch {
                self.pi_waiters.fetch_sub(1, Ordering::SeqCst);
                continue;
            }
            let id = self.new_id();
            let slot = Self::own_slot();
            slot.bucket.store(b, Ordering::Relaxed);
            let parked = Waiter::new(
                id,
                tid,
                Arc::clone(&slot),
                Entries::One(WaitEntry { key, bitset: !0, index: 0 }),
                Kind::Pi { owner },
                None,
            );
            let pending = PendingWaiter::enter(&self.buckets[b].waiters);
            if let Err(e) = Self::enqueue(&mut q, parked) {
                self.pi_waiters.fetch_sub(1, Ordering::SeqCst);
                return e;
            }
            pending.disarm();
            match self.park_single(b, q, &slot, id, deadline) {
                Parked::Done(Outcome::Handoff) => return 0,
                Parked::Done(Outcome::OwnerGone(t)) => dead = Some(t),
                Parked::Done(Outcome::Woken(_)) => {}
                Parked::Failed(e, _) => return e,
            }
        }
    }

    /// `FUTEX_UNLOCK_PI`: hand the lock to the oldest waiter, or release it.
    pub fn unlock_pi(&self, key: Key, tid: u32, word: &dyn PiWord) -> c_int {
        let b = bucket_index(key);
        let mut wakes = Wakes::new(self);
        loop {
            let mut q = self.buckets[b].queue.lock();
            let Some(v) = word.read() else { return EFAULT };
            if v & FUTEX_TID_MASK != tid {
                return EPERM;
            }
            let next = q.first_pi(key).map(|w| w.tid);
            // Linux always leaves `FUTEX_WAITERS` on a handoff, and drops
            // `FUTEX_OWNER_DIED`: the new owner did not inherit a dead one.
            let new = next.map_or(0, |t| t | FUTEX_WAITERS);
            match word.cmpxchg(v, new) {
                None => return EFAULT,
                Some(Err(_)) => continue,
                Some(Ok(())) => {}
            }
            if let Some(t) = next {
                q.first_pi(key)
                    .expect("still first")
                    .decide(Outcome::Handoff, &mut wakes);
                q.set_pi_owner(key, t);
            }
            return 0;
        }
    }

    /// `FUTEX_WAIT_REQUEUE_PI`: wait on `key` for `val`, to be handed the PI
    /// lock at `target` by a `FUTEX_CMP_REQUEUE_PI`.
    #[allow(clippy::too_many_arguments)]
    pub fn wait_requeue_pi(
        &self,
        key: Key,
        val: u32,
        target: Key,
        tid: u32,
        read: &dyn Fn() -> Option<u32>,
        word: &dyn PiWord,
        alive: &dyn Fn(u32) -> bool,
        deadline: Option<Instant>,
    ) -> c_int {
        let b = bucket_index(key);
        let id = self.new_id();
        let slot = Self::own_slot();
        slot.bucket.store(b, Ordering::Relaxed);
        let mut q = self.buckets[b].queue.lock();
        let pending = PendingWaiter::enter(&self.buckets[b].waiters);
        match read() {
            None => return EFAULT,
            Some(seen) if seen != val => return EAGAIN,
            Some(_) => {}
        }
        let parked = Waiter::new(
            id,
            tid,
            Arc::clone(&slot),
            Entries::One(WaitEntry { key, bitset: !0, index: 0 }),
            Kind::RequeuePi { target },
            None,
        );
        if let Err(e) = Self::enqueue(&mut q, parked) {
            return e;
        }
        pending.disarm();
        match self.park_single(b, q, &slot, id, deadline) {
            Parked::Done(Outcome::Handoff) => 0,
            Parked::Done(Outcome::OwnerGone(t)) => {
                let mut live = Liveness { alive, known: None };
                self.acquire_pi(target, tid, word, &mut live, deadline, false, Some(t))
            }
            // A plain wake cannot reach it: `take` answers EINVAL instead.
            Parked::Done(Outcome::Woken(_)) => EAGAIN,
            // Linux: interrupted once requeued is `EWOULDBLOCK`, because a
            // restart would find the condition word changed anyway.
            Parked::Failed(EINTR, Kind::Pi { .. }) => EAGAIN,
            Parked::Failed(e, _) => e,
        }
    }

    /// `FUTEX_CMP_REQUEUE_PI`: lock `to` on behalf of the oldest waiter on
    /// `from` if it is free, and move the rest behind it. Woken plus requeued,
    /// or a negative errno.
    ///
    /// The bound is on the **total**, `1 + requeue_max` (`nr_wake` is always
    /// 1 here): a top waiter that could not be given the lock is requeued
    /// within the one it would have been woken under. Linux counts it so --
    /// three waiters behind a held mutex with `nr_requeue` 2 answer 3, which
    /// `futex2_abi` measured.
    pub fn cmp_requeue_pi(
        &self,
        from: Key,
        to: Key,
        requeue_max: u32,
        check: &dyn Fn() -> Result<(), c_int>,
        word: &dyn PiWord,
        alive: &dyn Fn(u32) -> bool,
    ) -> Result<u32, c_int> {
        let from_b = bucket_index(from);
        let to_b = bucket_index(to);
        let mut live = Liveness { alive, known: None };
        let mut wakes = Wakes::new(self);
        let _pending_dst = (from_b != to_b).then(|| PendingWaiter::enter(&self.buckets[to_b].waiters));
        loop {
            let mut pair = self.lock_pair(from_b, to_b);
            check()?;
            let top = match pair.src_mut().waiters.iter().find(|w| w.pending() && w.entries.on(from)) {
                None => return Ok(0),
                Some(w) => match w.kind {
                    Kind::RequeuePi { target } if target == to => (w.id, w.tid),
                    _ => return Err(EINVAL),
                },
            };
            let v = word.read().ok_or(EFAULT)?;
            let mut owner = v & FUTEX_TID_MASK;
            let mut woken = 0;
            let mut owner_dead = false;
            if owner == 0 {
                match word.cmpxchg(v, top.1 | (v & FUTEX_OWNER_DIED) | FUTEX_WAITERS) {
                    None => return Err(EFAULT),
                    Some(Err(_)) => continue,
                    Some(Ok(())) => {}
                }
                let at = pair.src_mut().position(top.0);
                pair.src_mut().waiters[at].decide(Outcome::Handoff, &mut wakes);
                pair.dst_mut().set_pi_owner(to, top.1);
                owner = top.1;
                woken = 1;
            } else if owner == top.1 {
                return Err(EDEADLK);
            } else {
                let epoch = self.exits.load(Ordering::SeqCst);
                let Some(owner_alive) = live.cached(owner, epoch) else {
                    drop(pair);
                    live.ask(owner, epoch);
                    continue;
                };
                if !owner_alive {
                    if !pair.dst_mut().has_pi_behind(to, owner) {
                        return Err(ESRCH);
                    }
                    owner_dead = true;
                }
                // The top waiter at least is moved behind the owner (the bound
                // below is one more than `requeue_max`), so the owner's unlock
                // has to come to the kernel.
                if v & FUTEX_WAITERS == 0 {
                    match word.cmpxchg(v, v | FUTEX_WAITERS) {
                        None => return Err(EFAULT),
                        Some(Err(_)) => continue,
                        Some(Ok(())) => {}
                    }
                }
                // Publish a temporary `pi_waiters` guard and recheck `exits` so
                // an exiting owner cannot slip past before the waiters move.
                self.pi_waiters.fetch_add(1, Ordering::SeqCst);
                if self.exits.load(Ordering::SeqCst) != epoch {
                    self.pi_waiters.fetch_sub(1, Ordering::SeqCst);
                    continue;
                }
            }
            let guarded_pi = woken == 0;
            let limit = requeue_max.saturating_add(1) - woken;
            let mut moved = 0;
            let mut refused = false;
            match &mut pair {
                PairGuard::Same(q) => {
                    for w in q.waiters.iter_mut().filter(|w| w.pending() && w.entries.on(from)) {
                        if moved >= limit {
                            break;
                        }
                        match w.kind {
                            Kind::RequeuePi { target } if target == to => {}
                            _ => {
                                refused = true;
                                break;
                            }
                        }
                        w.kind = Kind::Pi { owner };
                        for e in w.entries.as_mut_slice().iter_mut().filter(|e| e.key == from) {
                            e.key = to;
                        }
                        self.pi_waiters.fetch_add(1, Ordering::SeqCst);
                        if owner_dead {
                            w.decide(Outcome::OwnerGone(owner), &mut wakes);
                        }
                        moved += 1;
                    }
                }
                PairGuard::Both { first, second, from_is_first } => {
                    let (from_q, to_q) = if *from_is_first {
                        (&mut **first, &mut **second)
                    } else {
                        (&mut **second, &mut **first)
                    };
                    let mut i = 0;
                    while i < from_q.waiters.len() && moved < limit {
                        if !from_q.waiters[i].pending() || !from_q.waiters[i].entries.on(from) {
                            i += 1;
                            continue;
                        }
                        match from_q.waiters[i].kind {
                            Kind::RequeuePi { target } if target == to => {}
                            _ => {
                                refused = true;
                                break;
                            }
                        }
                        if to_q.waiters.try_reserve(1).is_err() {
                            if guarded_pi {
                                self.pi_waiters.fetch_sub(1, Ordering::SeqCst);
                            }
                            return Err(ENOMEM);
                        }
                        self.buckets[to_b].waiters.fetch_add(1, Ordering::SeqCst);
                        let mut w = from_q.waiters.remove(i);
                        w.kind = Kind::Pi { owner };
                        for e in w.entries.as_mut_slice().iter_mut().filter(|e| e.key == from) {
                            e.key = to;
                        }
                        w.slot.bucket.store(to_b, Ordering::Release);
                        if owner_dead {
                            w.decide(Outcome::OwnerGone(owner), &mut wakes);
                        }
                        to_q.waiters.push(w);
                        self.buckets[from_b].waiters.fetch_sub(1, Ordering::Release);
                        self.pi_waiters.fetch_add(1, Ordering::SeqCst);
                        moved += 1;
                    }
                }
            }
            if guarded_pi {
                self.pi_waiters.fetch_sub(1, Ordering::SeqCst);
            }
            return if refused { Err(EINVAL) } else { Ok(woken + moved) };
        }
    }

    /// A thread is exiting: whoever is parked behind it on a PI lock has to
    /// be told, or will sleep for ever. See the module comment.
    pub fn owner_exited(&self, tid: u32) {
        self.exits.fetch_add(1, Ordering::SeqCst);
        // Fast path: 99.99% of thread exits have no PI waiters anywhere.
        if self.pi_waiters.load(Ordering::SeqCst) == 0 {
            return;
        }
        let mut wakes = Wakes::new(self);
        for bucket in self.buckets.iter() {
            let mut q = bucket.queue.lock();
            // **Every** waiter behind it, not the oldest: one that fails to
            // take the lock over (its mapping gone, say) would otherwise leave
            // the rest parked behind a tid nobody will ever report again.
            for w in q.waiters.iter_mut().filter(|w| w.pending()) {
                if w.kind == (Kind::Pi { owner: tid }) {
                    w.decide(Outcome::OwnerGone(tid), &mut wakes);
                }
            }
        }
    }
}
