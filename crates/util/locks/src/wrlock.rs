//! The address-space reader-writer lock: taking it, and the fairness rule.
//!
//! # Why this is a crate and not four `static inline`s
//!
//! `util/sync.h` had `read_wrlock`, `read_wrunlock` and `__write_wrlock`, and
//! `kernel/memory.c` had four wrappers over them for `struct mem`'s lock. The
//! blocker was:
//!
//! > `read_wrlock` and its siblings carry the writer-preference spin, the bound
//! > on how long a reader stands aside for a waiting writer, and the
//! > `LOCK_DEBUG` bookkeeping. Reimplementing them in Rust would opt this lock
//! > out of the tree's deadlock diagnostics and put a **second copy of the
//! > fairness rule** in the tree.
//!
//! The second copy is the real half — and it is an argument for moving *all*
//! the callers, not for keeping the C. There are two locks in this shape,
//! `struct mem`'s and `struct asbestos`'s jetsam lock, and both are here, so
//! this is the only copy.
//!
//! The bookkeeping is not `LOCK_DEBUG`'s: `wrlock_t` carries `file`, `line` and
//! `pid` unconditionally, and `file!()`/`line!()` are what `__FILE__` and
//! `__LINE__` were — the macro that passed them is the only reason
//! `write_wrlock` was a macro over `__write_wrlock`.

use std::cell::Cell;
use std::sync::atomic::{AtomicUsize, Ordering, fence};

pub use crate::ffi::{
    WRLOCK_MODE_PROMOTING, WRLOCK_MODE_SHARDED, WRLOCK_MODE_UNSHARDED, WRLOCK_READY_SHIFT,
    WRLOCK_SHARDED_BIT, WRLOCK_STRIPES, WRLOCK_USED_BITS, WRLOCK_WRITER_BIT, wrlock_t,
};

const _: () = assert!(WRLOCK_STRIPES.is_power_of_two() && WRLOCK_STRIPES <= 16);

thread_local! {
    /// Stable monotonic per-thread ID assigned once per thread, used both for
    /// stripe selection (`id & (WRLOCK_STRIPES - 1)`) and as a 1..=128 owner
    /// tag in `wrlock_t::mode` to distinguish single-thread nested reads from
    /// multi-thread overlap.
    static MY_ID: Cell<usize> = const { Cell::new(usize::MAX) };
}

#[inline]
fn thread_tag() -> usize {
    MY_ID.with(|slot| {
        let id = slot.get();
        if id != usize::MAX {
            id
        } else {
            static NEXT: AtomicUsize = AtomicUsize::new(0);
            let assigned = NEXT.fetch_add(1, Ordering::Relaxed);
            slot.set(assigned);
            assigned
        }
    })
}

#[inline]
fn stripe_index() -> usize {
    thread_tag() & (WRLOCK_STRIPES - 1)
}

#[inline]
fn owner_tag() -> u32 {
    ((thread_tag() & 127) as u32) + 1
}

/// How long a reader stands aside for a spinning writer, in total. 20 ms.
///
/// **Why a reader defers at all.** This lock prefers writers: a read lock
/// blocks while any writer is waiting. Without the deferral the writer starves
/// — `__write_wrlock` may not block (the deadlock its own comment explains is
/// real), so it spins on `trywrlock`, and a reader that never defers means the
/// trylock never finds the lock free. **One compute-bound guest thread was
/// enough to stall a `pthread_create` for three minutes and counting**, because
/// every JIT quantum re-takes the read lock with no gap.
///
/// **Why it is bounded.** Long enough for every reader already inside to finish
/// its quantum and leave — microseconds — with a wide margin for a slow core.
/// Short enough that a reader always makes progress, which is what keeps the
/// deadlock in `write()`'s comment from coming back: a reader that defers for
/// ever is a reader that never reaches the GC safepoint the writer is waiting
/// for.
///
/// `util/sync.h`'s `WRLOCK_READER_DEFER_NS` until 2026-09-08.
const READER_DEFER_NS: i64 = 20_000_000;

// `init` and `destroy` were here until 2026-10-16, and two byte-identical
// copies of `init` in `crates/asbestos/blockcache` and `crates/kernel/pagetable`
// before 2026-09-16. `wrlock_t::new` is a ready lock and its `Drop` is the
// checked destroy; see `crates/util/synctypes`.

/// A sleep of `ns`; `std` resumes one a signal interrupts, and every caller is in a loop
/// that rechecks its own condition.
fn nap(ns: i64) {
    std::thread::sleep(std::time::Duration::from_nanos(ns.max(0) as u64));
}

// `wrlock_t::val` and `writers_waiting` used to be reached from here through
// `AtomicI32::from_ptr`, at five sites between them. They are real `AtomicI32`
// fields now, so this module asks for them by name.
//
// The lock itself is `val` since 2026-11-13, a pthread rwlock before; see
// `wrlock_t` in `crates/util/synctypes` for the Darwin defect that ended it.

/// Take it for reading.
///
/// **Stand aside for a writer that is spinning, for a bounded time.**
///
/// The writer cannot block (see [`write_lock`]) and so cannot make readers
/// queue behind it. Left alone, that means it never gets in: the JIT re-takes
/// this lock at every quantum boundary with no gap, so a single compute-bound
/// guest thread starves every `mmap`, `munmap` and CoW in its address space —
/// which is what `pthread_create` needs to allocate a stack.
///
/// Deferring here is the other half. It is bounded, so a reader is never held
/// off indefinitely and the writer-preference deadlock cannot return; and it is
/// checked **before** acquiring rather than while holding, so a reader that
/// defers is holding nothing.
///
/// A reader waits only while a writer **holds** the lock, parked on the
/// lock's condition variable; a writer that is merely waiting never blocks it
/// past the deferral above.
///
/// **Safe since 2026-10-01**, for [`crate::mutex::lock_at`]'s reason: the
/// borrow says `l` is live. Taking it twice on one thread is not a deadlock:
/// no writer can get in while this thread holds the first.
#[cold]
#[inline(never)]
fn defer_for_writer(l: &wrlock_t) {
    let waiting = l.writers_waiting();
    let mut waited: i64 = 0;
    let mut ns: i64 = 20_000; // 20us, doubling
    while waited < READER_DEFER_NS && waiting.load(Ordering::Acquire) != 0 {
        nap(ns);
        waited += ns;
        if ns < 1_000_000 {
            ns *= 2;
        }
    }
}

/// Try to flip `l` from `PROMOTING` to `SHARDED` while zero readers and zero
/// writers hold `val`. Holding `WRLOCK_WRITER_BIT` during the flip guarantees
/// no reader can remain in `val` after `mode` becomes `WRLOCK_MODE_SHARDED`.
#[cold]
#[inline(never)]
fn try_promote_to_sharded(l: &wrlock_t) -> bool {
    if l.mode().load(Ordering::Acquire) == WRLOCK_MODE_SHARDED {
        return true;
    }
    if l.val()
        .compare_exchange(
            0,
            WRLOCK_WRITER_BIT | WRLOCK_SHARDED_BIT,
            Ordering::SeqCst,
            Ordering::Relaxed,
        )
        .is_err()
    {
        return l.mode().load(Ordering::Acquire) == WRLOCK_MODE_SHARDED;
    }
    l.mode().store(WRLOCK_MODE_SHARDED, Ordering::SeqCst);
    l.val().fetch_and(!WRLOCK_WRITER_BIT, Ordering::SeqCst);
    wake_sleepers(l);
    true
}

#[cold]
#[inline(never)]
fn park_while_val_written(l: &wrlock_t) {
    let (park, wake) = l.parking();
    let mut held = park.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    l.sleepers().fetch_add(1, Ordering::SeqCst);
    while l.val().load(Ordering::SeqCst) & WRLOCK_WRITER_BIT != 0 {
        held = wake.wait(held).unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    l.sleepers().fetch_sub(1, Ordering::SeqCst);
}

#[cold]
#[inline(never)]
fn register_stripe(l: &wrlock_t, idx: usize) {
    let used_bit = 1u32 << idx;
    let ready_bit = 1u32 << (idx + WRLOCK_READY_SHIFT as usize);
    // Publish `used_bit` before checking `val & WRLOCK_WRITER_BIT` (both
    // SeqCst), pairing with `try_take`'s `val(SHARDED -> SHARDED|WRITER, SeqCst)`
    // followed by `used_mask.load(SeqCst)`. Only once `WRLOCK_WRITER_BIT` is
    // observed clear AFTER `used_bit` is published can no active or future
    // writer hold an older `used_mask` snapshot missing `idx`; only then do we
    // publish `ready_bit` so other threads sharing `idx` may use the fast path.
    l.used_mask().fetch_or(used_bit, Ordering::SeqCst);
    while l.val().load(Ordering::SeqCst) & WRLOCK_WRITER_BIT != 0 {
        park_while_val_written(l);
    }
    l.used_mask().fetch_or(ready_bit, Ordering::Release);
}

#[cold]
#[inline(never)]
fn read_lock_sharded_slow(l: &wrlock_t, idx: usize) {
    let stripe = l.stripe(idx);
    stripe.fetch_sub(1, Ordering::Relaxed);
    loop {
        park_while_stripe_written(l, idx);
        let prev = stripe.fetch_add(1, Ordering::Acquire);
        if prev & WRLOCK_WRITER_BIT == 0 {
            return;
        }
        stripe.fetch_sub(1, Ordering::Relaxed);
    }
}

#[inline]
fn read_lock_sharded(l: &wrlock_t) {
    let idx = stripe_index();
    let ready_bit = 1u32 << (idx + WRLOCK_READY_SHIFT as usize);
    if l.used_mask().load(Ordering::Acquire) & ready_bit == 0 {
        register_stripe(l, idx);
    }
    let prev = l.stripe(idx).fetch_add(1, Ordering::Acquire);
    if prev & WRLOCK_WRITER_BIT != 0 {
        read_lock_sharded_slow(l, idx);
    }
}

#[cold]
#[inline(never)]
fn read_lock_unsharded_non_zero(l: &wrlock_t, prev: u32, observed_mode: u32) {
    if prev & (WRLOCK_WRITER_BIT | WRLOCK_SHARDED_BIT) == 0 {
        // Another reader is concurrently inside (or this thread nested
        // `read_lock`). `observed_mode` holds the initial reader's tag
        // (1..=128), so the very first overlapping read from a distinct thread
        // requests promotion while single-threaded nested reads stay unsharded.
        if observed_mode != owner_tag() {
            let _ = l.mode().compare_exchange(
                observed_mode,
                WRLOCK_MODE_PROMOTING,
                Ordering::Release,
                Ordering::Relaxed,
            );
        }
        return;
    }
    // Hit a writer holding `val`, or a concurrent promotion set `WRLOCK_SHARDED_BIT`:
    // undo our speculative +1 and either switch to sharded mode or park.
    l.val().fetch_sub(1, Ordering::Relaxed);
    if prev & WRLOCK_SHARDED_BIT != 0 {
        if prev & WRLOCK_WRITER_BIT != 0 {
            park_while_val_written(l);
        }
        read_lock_sharded(l);
        return;
    }
    loop {
        park_while_val_written(l);
        if l.mode().load(Ordering::Acquire) == WRLOCK_MODE_SHARDED {
            read_lock_sharded(l);
            return;
        }
        let p = l.val().fetch_add(1, Ordering::Acquire);
        if p & (WRLOCK_WRITER_BIT | WRLOCK_SHARDED_BIT) == 0 {
            return;
        }
        l.val().fetch_sub(1, Ordering::Relaxed);
        if p & WRLOCK_SHARDED_BIT != 0 {
            if p & WRLOCK_WRITER_BIT != 0 {
                park_while_val_written(l);
            }
            read_lock_sharded(l);
            return;
        }
    }
}

#[cold]
#[inline(never)]
fn read_lock_non_unsharded(l: &wrlock_t) {
    if l.writers_waiting().load(Ordering::Relaxed) != 0 {
        defer_for_writer(l);
    }
    let mut mode = l.mode().load(Ordering::Acquire);
    if mode == WRLOCK_MODE_SHARDED {
        read_lock_sharded(l);
        return;
    }
    if mode == WRLOCK_MODE_UNSHARDED {
        // Record the initial reader's owner tag once so the very first
        // overlapping read from a distinct thread triggers promotion.
        let tag = owner_tag();
        match l.mode().compare_exchange(
            WRLOCK_MODE_UNSHARDED,
            tag,
            Ordering::Release,
            Ordering::Acquire,
        ) {
            Ok(_) => mode = tag,
            Err(cur) => {
                mode = cur;
                if mode == WRLOCK_MODE_SHARDED {
                    read_lock_sharded(l);
                    return;
                }
            }
        }
    }
    if mode == WRLOCK_MODE_PROMOTING {
        // Briefly give in-flight unsharded readers a chance to drain `val` to 0
        // so promotion completes immediately under multi-thread read storms.
        // Bounded so a thread performing a nested `read_lock` never deadlocks.
        for _ in 0..32 {
            if try_promote_to_sharded(l) {
                read_lock_sharded(l);
                return;
            }
            std::hint::spin_loop();
        }
        mode = l.mode().load(Ordering::Acquire);
        if mode == WRLOCK_MODE_SHARDED {
            read_lock_sharded(l);
            return;
        }
    }
    let prev = l.val().fetch_add(1, Ordering::Acquire);
    if prev != 0 {
        read_lock_unsharded_non_zero(l, prev, mode);
    }
}

#[inline]
pub fn read_lock(l: &wrlock_t) {
    let mode = l.mode().load(Ordering::Relaxed);
    if mode == WRLOCK_MODE_SHARDED {
        if l.writers_waiting().load(Ordering::Relaxed) != 0 {
            defer_for_writer(l);
        }
        read_lock_sharded(l);
    } else if mode != WRLOCK_MODE_UNSHARDED
        && mode < WRLOCK_MODE_PROMOTING
        && l.writers_waiting().load(Ordering::Relaxed) == 0
    {
        let prev = l.val().fetch_add(1, Ordering::Acquire);
        if prev != 0 {
            read_lock_unsharded_non_zero(l, prev, mode);
        }
    } else {
        read_lock_non_unsharded(l);
    }
    #[cfg(iul_lock_debug)]
    read_held::push(l);
}

/// Sleep until no writer holds stripe `idx` of `l`.
fn park_while_stripe_written(l: &wrlock_t, idx: usize) {
    let (park, wake) = l.parking();
    let mut held = park.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
    l.sleepers().fetch_add(1, Ordering::SeqCst);
    while l.stripe(idx).load(Ordering::SeqCst) & WRLOCK_WRITER_BIT != 0 {
        held = wake.wait(held).unwrap_or_else(std::sync::PoisonError::into_inner);
    }
    l.sleepers().fetch_sub(1, Ordering::SeqCst);
}

#[inline]
fn read_unlock_sharded(l: &wrlock_t) {
    let was = l.stripe(stripe_index()).fetch_sub(1, Ordering::Release);
    debug_assert!(
        was & WRLOCK_WRITER_BIT == 0 && was > 0,
        "a read unlock of a lock nobody reads"
    );
}

/// Give the read side back.
///
/// # Safety
/// This thread holds `l` for reading.
#[inline]
pub unsafe fn read_unlock(l: &wrlock_t) {
    #[cfg(iul_lock_debug)]
    read_held::pop(l);
    let mode = l.mode().load(Ordering::Relaxed);
    if mode == WRLOCK_MODE_SHARDED {
        read_unlock_sharded(l);
        return;
    }
    let was = l.val().fetch_sub(1, Ordering::Release);
    debug_assert!(
        was & WRLOCK_WRITER_BIT == 0 && was > 0,
        "a read unlock of a lock nobody reads"
    );
    if was == 1 && l.mode().load(Ordering::Relaxed) == WRLOCK_MODE_PROMOTING {
        try_promote_to_sharded(l);
    }
}

/// `-DLOCK_DEBUG=1`: the read sides this thread holds, and a report when the
/// thread ends with one still held.
///
/// A reader is counted but not named, so a read side left behind by a thread
/// that is gone looks like a writer spinning on a lock nobody holds. A guest thread leaves through `pthread_exit` without
/// unwinding (see `crates/kernel/taskcalls`' `run.rs`), so a `ReadGuard` on
/// its stack is never dropped. The report is printed from this thread-local's
/// destructor, which `pthread_exit` runs **on the exiting stack**: the frames
/// it abandoned are still below, so the backtrace names the guard's holder.
#[cfg(iul_lock_debug)]
mod read_held {
    use super::wrlock_t;
    use std::cell::RefCell;

    struct Held(Vec<usize>);

    impl Drop for Held {
        fn drop(&mut self) {
            if !self.0.is_empty() {
                eprintln!(
                    "[lockdebug] pid={} thread ended holding the read side of wrlock {:#x?}\n{}",
                    currentpid::current_pid(),
                    self.0,
                    std::backtrace::Backtrace::force_capture(),
                );
            }
        }
    }

    thread_local! {
        static HELD: RefCell<Held> = const { RefCell::new(Held(Vec::new())) };
    }

    pub(super) fn push(l: &wrlock_t) {
        let _ = HELD.try_with(|h| h.borrow_mut().0.push(std::ptr::from_ref(l) as usize));
    }

    pub(super) fn pop(l: &wrlock_t) {
        let at = std::ptr::from_ref(l) as usize;
        let _ = HELD.try_with(|h| {
            let mut h = h.borrow_mut();
            if let Some(i) = h.0.iter().rposition(|&p| p == at) {
                h.0.swap_remove(i);
            }
        });
    }
}

/// Record who holds it, for a hang report.
///
/// `file` is the **caller's**, NUL-terminated, exactly as [`crate::mutex`]
/// takes it -- see [`write_lock_at`] for what it used to be instead.
fn note_holder(l: &wrlock_t, file: &'static core::ffi::CStr, line: u32) {
    l.set_writer(Some((
        file.as_ptr(),
        line as _,
        currentpid::current_pid(),
    )));
}

/// The holder, as a line for a report. "nobody" if the record is clear.
///
/// This is the **only reader** `wrlock_t`'s `file`, `line` and `pid` have ever
/// had: they were written on every write acquisition and read nowhere, so the
/// wrong filename below went unnoticed for as long as it was there.
///
/// Not behind `#[cfg(iul_lock_slow_trace)]`, though that is its only caller in
/// the product. A field with one reader inside a `cfg` nobody builds by default
/// is a field with no reader, which is how this got here; `pub` and testable is
/// the difference between the record being checked and being believed.
pub fn holder(l: &wrlock_t) -> String {
    let Some((file, line, pid)) = l.writer() else {
        return "nobody".to_string();
    };
    // SAFETY: the only writer is `note_holder`, and every caller reaches it
    // through `write_wrlock!`/`write_trywrlock!`, whose `concat!(file!(), "\0")`
    // is a NUL-terminated string literal with static storage. See the note on
    // `wrlock_t::writer` for why the three words may not agree with each other.
    let file = unsafe { std::ffi::CStr::from_ptr(file) };
    format!("pid={pid} at {}:{line}", file.to_string_lossy())
}

/// Take it for writing.
///
/// Acquire it **without letting a waiting writer freeze out readers**, which is
/// what macOS's writer-preferring `pthread_rwlock` did while this was one. This
/// spins on a try instead of queueing: while merely retrying, concurrent
/// readers can still take the lock.
///
/// This is load-bearing for the JIT. `task_run_current` holds `mem->lock` as a
/// **reader** for the duration of each JIT quantum and re-acquires it every
/// ~1024 blocks. Under a blocking writer-preferring `wrlock`, one thread
/// requesting the write lock (`mmap`/`munmap`/CoW, e.g. JSC's GC sweep) freezes
/// *every* other JIT thread at its next read lock — and if the writer is itself
/// waiting on those threads to reach a GC safepoint, the whole VM deadlocks.
/// Observed intermittently in claude-cli startup.
///
/// **Never make a waiting writer block readers.** A blocking
/// `pthread_rwlock_wrlock` did: writer-preferring on macOS and iOS, so the
/// moment this thread queued as a waiter, every subsequent reader blocked until
/// it ran. It reproduces far more
/// easily on-device, where slower cores mean JIT readers hold the lock across a
/// longer quantum, so any bounded spin budget is more likely to be exhausted
/// and hit the blocking fallback.
///
/// The original concern with an unbounded trylock-spin was burning a full core
/// while readers are continuously present. That is avoided **without ever
/// blocking**: the backoff grows to a steady sleep, so the spinning writer
/// yields the CPU each iteration rather than busy-spinning, and readers keep
/// making progress and releasing until the writer wins a trylock.
///
/// Announced **first**, so readers arriving from here on stand aside for a
/// bounded time. Spinning alone never won against a JIT that re-takes the read
/// lock every quantum.
///
/// # The call site, which this recorded wrongly until 2026-09-16
///
/// `wrlock_t` carries `file`, `line` and `pid` so that a hang report can name
/// the thread holding the lock, and `util/sync.h`'s `write_wrlock` was a macro
/// over `__write_wrlock` for **only** that reason -- the module comment above
/// says so. The Rust port dropped the macro and passed a constant:
///
/// ```text
/// note_holder(l, c"crates/util/wrlock/src/lib.rs", line!());
/// ```
///
/// Two things wrong with it, and a third that hid both. The path names a crate
/// that does not exist -- this module is `crates/util/locks/src/wrlock.rs`, and
/// `crates/util/wrlock` was folded into it. `line!()` there is *this* file's
/// line, so the record always named one of two lines inside the lock itself,
/// which is what the reader already knows. And **nothing read the three
/// fields**, so neither could be noticed.
///
/// [`write_wrlock!`](crate::write_wrlock) passes the caller's, and
/// [`holder`] is the reader.
///
/// Safe for [`read_lock`]'s reason.
pub fn write_lock_at(l: &wrlock_t, file: &'static core::ffi::CStr, line: u32) {
    // Fast uncontended path: avoid touching `writers_waiting`, keeping that
    // cache line read-shared across reader cores.
    if try_take(l) {
        note_holder(l, file, line);
        return;
    }
    write_lock_contended(l, file, line);
}

#[cold]
#[inline(never)]
fn write_lock_contended(l: &wrlock_t, file: &'static core::ffi::CStr, line: u32) {
    let waiting = l.writers_waiting();
    waiting.fetch_add(1, Ordering::Release);
    // Brief spin before sleeping so a short reader section does not pay a
    // host nanosleep, while keeping multi-writer contention low.
    for _ in 0..8 {
        if try_take(l) {
            waiting.fetch_sub(1, Ordering::Release);
            note_holder(l, file, line);
            return;
        }
        std::hint::spin_loop();
    }
    let mut ns: i64 = 1_000; // 1us, growing to a 100us steady sleep
    #[cfg(iul_lock_slow_trace)]
    let start = std::time::Instant::now();
    #[cfg(iul_lock_slow_trace)]
    let mut reported = false;
    while !try_take(l) {
        nap(ns);
        if ns < 100_000 {
            ns *= 2;
        }
        // The report this lock had the fields for and no reader of. It is the
        // one whose starvation is written out at length above -- a
        // compute-bound guest thread holding the read side across every JIT
        // quantum -- and that was found by reading rather than by any
        // diagnostic saying so.
        #[cfg(iul_lock_slow_trace)]
        if !reported && crate::slow_trace_on() && start.elapsed().as_millis() > 3000 {
            reported = true;
            eprintln!(
                "[lockslow] pid={} waiting >3s at {}:{line} for wrlock={:p}, held by {}, {} readers",
                currentpid::current_pid(),
                file.to_string_lossy(),
                std::ptr::from_ref(l),
                holder(l),
                l.reader_count(),
            );
        }
    }
    waiting.fetch_sub(1, Ordering::Release);
    note_holder(l, file, line);
}

#[inline]
fn notify_sleepers(l: &wrlock_t) {
    if l.sleepers().load(Ordering::SeqCst) != 0 {
        let (park, wake) = l.parking();
        let _held = park.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        wake.notify_all();
    }
}

fn wake_sleepers(l: &wrlock_t) {
    // Full fence ensures cleared writer bits are visible before checking
    // `sleepers`, pairing with `park_while_*`.
    fence(Ordering::SeqCst);
    notify_sleepers(l);
}

/// Slow sharded stripe acquisition after `val` already holds `WRLOCK_WRITER_BIT`.
#[cold]
#[inline(never)]
fn try_take_sharded_stripes(l: &wrlock_t) -> bool {
    let stripes = l.stripes();
    let mask = l.used_mask().load(Ordering::SeqCst) & WRLOCK_USED_BITS;
    let mut rem = mask;
    let mut claimed = 0u32;
    while rem != 0 {
        let i = rem.trailing_zeros() as usize;
        let bit = 1u32 << i;
        rem &= rem - 1;
        if stripes[i]
            .count
            .compare_exchange(0, WRLOCK_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            let mut undo = claimed;
            while undo != 0 {
                let j = undo.trailing_zeros() as usize;
                undo &= undo - 1;
                stripes[j].count.fetch_and(!WRLOCK_WRITER_BIT, Ordering::Release);
            }
            l.val().fetch_and(!WRLOCK_WRITER_BIT, Ordering::SeqCst);
            wake_sleepers(l);
            return false;
        }
        claimed |= bit;
    }
    l.locked_mask().store(mask, Ordering::Relaxed);
    true
}

/// Free to held-by-a-writer, or nothing. In unsharded mode this is a single
/// CAS on `val` (zero extra atomics vs the original lock); in sharded mode it
/// locks only stripes registered in `used_mask` and rolls back immediately on
/// failure so a retrying writer never blocks readers.
#[inline]
fn try_take(l: &wrlock_t) -> bool {
    let sharded = l.mode().load(Ordering::Relaxed) == WRLOCK_MODE_SHARDED;
    if sharded {
        // Read-only pre-check so a contended writer doesn't dirty `val`.
        if l.val().load(Ordering::Relaxed) != WRLOCK_SHARDED_BIT {
            return false;
        }
        let stripes = l.stripes();
        let mut pre = l.used_mask().load(Ordering::Relaxed) & WRLOCK_USED_BITS;
        while pre != 0 {
            let i = pre.trailing_zeros() as usize;
            pre &= pre - 1;
            if stripes[i].count.load(Ordering::Relaxed) != 0 {
                return false;
            }
        }
        if l.val()
            .compare_exchange(
                WRLOCK_SHARDED_BIT,
                WRLOCK_SHARDED_BIT | WRLOCK_WRITER_BIT,
                Ordering::SeqCst,
                Ordering::Relaxed,
            )
            .is_err()
        {
            return false;
        }
        return try_take_sharded_stripes(l);
    }
    l.val()
        .compare_exchange(0, WRLOCK_WRITER_BIT, Ordering::Acquire, Ordering::Relaxed)
        .is_ok()
}

/// Take it for writing if it is free. False if it is not.
///
/// Safe for [`read_lock`]'s reason.
pub fn write_trylock_at(l: &wrlock_t, file: &'static core::ffi::CStr, line: u32) -> bool {
    if !try_take(l) {
        return false;
    }
    note_holder(l, file, line);
    true
}

#[cold]
#[inline(never)]
fn unlock_sharded_stripes(l: &wrlock_t, mut mask: u32) {
    let stripes = l.stripes();
    while mask != 0 {
        let i = mask.trailing_zeros() as usize;
        mask &= mask - 1;
        stripes[i].count.fetch_and(!WRLOCK_WRITER_BIT, Ordering::Release);
    }
    l.locked_mask().store(0, Ordering::Relaxed);
    // Order all cleared stripe writer bits before `write_unlock`'s SeqCst load
    // of `sleepers`, pairing with `park_while_stripe_written`.
    fence(Ordering::SeqCst);
}

/// Give the write side back.
///
/// # Safety
/// This thread holds `l` for writing.
#[inline]
pub unsafe fn write_unlock(l: &wrlock_t) {
    l.set_writer(None);
    let mask = l.locked_mask().load(Ordering::Relaxed);
    if mask != 0 {
        unlock_sharded_stripes(l, mask);
    } else if l.mode().load(Ordering::Relaxed) == WRLOCK_MODE_PROMOTING {
        // Complete pending promotion while zero readers hold `val`, setting
        // `WRLOCK_SHARDED_BIT` in `val` before releasing `WRLOCK_WRITER_BIT`.
        l.val().fetch_or(WRLOCK_SHARDED_BIT, Ordering::Relaxed);
        l.mode().store(WRLOCK_MODE_SHARDED, Ordering::SeqCst);
    }
    let was = l.val().fetch_and(!WRLOCK_WRITER_BIT, Ordering::SeqCst);
    debug_assert!(was & WRLOCK_WRITER_BIT != 0, "a write unlock of a lock no writer holds");
    notify_sleepers(l);
}

/// `write_wrlock!(l)` — take `l` for writing, recording this call site.
///
/// `util/sync.h`'s macro of the same name, restored on 2026-09-16 for the
/// reason it was one: a function cannot see its caller's `__FILE__` and
/// `__LINE__`, and `file!()`/`line!()` are what those were. See
/// [`wrlock::write_lock_at`](crate::wrlock::write_lock_at) for what stood in
/// for it in between.
///
/// The `\0` is what makes the recorded name readable as a C string, as in
/// [`lock!`](crate::lock).
#[macro_export]
macro_rules! write_wrlock {
    ($l:expr) => {
        $crate::wrlock::write_lock_at($l, const { $crate::file_cstr(concat!(file!(), "\0")) }, line!())
    };
}

/// The write side, held for a scope; built by [`write_tryguard!`]. `!Send`
/// for [`crate::mutex::Guard`]'s reason.
#[must_use = "dropping it releases the lock"]
pub struct WriteGuard<'a>(&'a wrlock_t, core::marker::PhantomData<*const ()>);

impl<'a> WriteGuard<'a> {
    /// See [`write_tryguard!`]. An `if`, for the reason `mutex::Guard`'s is.
    pub fn try_take_at(l: &'a wrlock_t, file: &'static core::ffi::CStr, line: u32) -> Option<WriteGuard<'a>> {
        if write_trylock_at(l, file, line) {
            Some(WriteGuard(l, core::marker::PhantomData))
        } else {
            None
        }
    }
}

impl Drop for WriteGuard<'_> {
    fn drop(&mut self) {
        // SAFETY: a `WriteGuard` exists only while this thread holds the write
        // side.
        unsafe { write_unlock(self.0) };
    }
}

/// `write_tryguard!(l)` -- the write side of `l` for a scope if it is free.
#[macro_export]
macro_rules! write_tryguard {
    ($l:expr) => {
        $crate::wrlock::WriteGuard::try_take_at($l, const { $crate::file_cstr(concat!(file!(), "\0")) }, line!())
    };
}

/// `write_trywrlock!(l)` — take `l` for writing if it is free, recording this
/// call site.
#[macro_export]
macro_rules! write_trywrlock {
    ($l:expr) => {
        $crate::wrlock::write_trylock_at($l, const { $crate::file_cstr(concat!(file!(), "\0")) }, line!())
    };
}
