//! Guest poll and ppoll handling.

use super::*;

// ---------------------------------------------------------------------------
// poll
// ---------------------------------------------------------------------------

/// The guest's `struct pollfd`: a descriptor and two 16-bit event words, eight
/// bytes. `kernel/calls.h` asserts the offsets.
#[repr(C)]
#[derive(Clone, Copy, Default)]
struct PollFd {
    fd: i32,
    events: u16,
    revents: u16,
}

const POLLFD_SIZE: usize = 8;
const STACK_FDS: usize = 64;
const TLS_RETAIN_CAP: usize = 4096;

fn pollfds_as_bytes(polls: &[PollFd]) -> &[u8] {
    const {
        assert!(cfg!(target_endian = "little"));
        assert!(std::mem::size_of::<PollFd>() == POLLFD_SIZE);
        assert!(std::mem::offset_of!(PollFd, fd) == 0);
        assert!(std::mem::offset_of!(PollFd, events) == 4);
        assert!(std::mem::offset_of!(PollFd, revents) == 6);
    }
    // SAFETY: `PollFd` is `#[repr(C)]` with no padding bytes and matches the
    // little-endian aarch64 guest `struct pollfd` layout.
    unsafe { std::slice::from_raw_parts(polls.as_ptr().cast::<u8>(), std::mem::size_of_val(polls)) }
}

fn pollfds_as_bytes_mut(polls: &mut [PollFd]) -> &mut [u8] {
    const {
        assert!(cfg!(target_endian = "little"));
        assert!(std::mem::size_of::<PollFd>() == POLLFD_SIZE);
        assert!(std::mem::offset_of!(PollFd, fd) == 0);
        assert!(std::mem::offset_of!(PollFd, events) == 4);
        assert!(std::mem::offset_of!(PollFd, revents) == 6);
    }
    // SAFETY: `PollFd` is `#[repr(C)]` with no padding bytes; any bit pattern
    // is valid for `i32`/`u16`.
    unsafe {
        std::slice::from_raw_parts_mut(polls.as_mut_ptr().cast::<u8>(), std::mem::size_of_val(polls))
    }
}

/// Reported whether or not the caller asked for them, as Linux does.
///
/// `POLL_RDHUP` is deliberately **not** here: Linux reports it only to a caller
/// that asked, because a program that does not know about half-closes must not
/// start seeing a bit it will not recognise.
pub(super) const POLL_ALWAYS_LISTENING: c_int = POLL_ERR | POLL_HUP | POLL_NVAL;

thread_local! {
    static POLL_SCRATCH: std::cell::Cell<Vec<PollFd>> = const { std::cell::Cell::new(Vec::new()) };
    static OWNED_SCRATCH: std::cell::Cell<Vec<Option<fs_fdobj::Owned>>> =
        const { std::cell::Cell::new(Vec::new()) };
}

// Inline-first stack storage for small `nfds`; boxing would defeat the fast path.
#[allow(clippy::large_enum_variant)]
enum PollBuf {
    Stack { buf: [PollFd; STACK_FDS], len: usize },
    Heap(Vec<PollFd>),
}

impl PollBuf {
    fn new(nfds: usize) -> Result<Self, i64> {
        if nfds <= STACK_FDS {
            Ok(PollBuf::Stack {
                buf: [PollFd::default(); STACK_FDS],
                len: nfds,
            })
        } else {
            let mut v = POLL_SCRATCH.with(|c| c.take());
            v.clear();
            if v.try_reserve(nfds).is_err() {
                return Err(ENOMEM);
            }
            v.resize(nfds, PollFd::default());
            Ok(PollBuf::Heap(v))
        }
    }

    fn as_mut_slice(&mut self) -> &mut [PollFd] {
        match self {
            PollBuf::Stack { buf, len } => &mut buf[..*len],
            PollBuf::Heap(v) => v,
        }
    }
}

impl Drop for PollBuf {
    fn drop(&mut self) {
        if let PollBuf::Heap(v) = self {
            let mut v = std::mem::take(v);
            if v.capacity() <= TLS_RETAIN_CAP {
                v.clear();
                POLL_SCRATCH.with(|c| c.set(v));
            }
        }
    }
}

// Inline-first stack storage for small `nfds`; boxing would defeat the fast path.
#[allow(clippy::large_enum_variant)]
enum OwnedBuf {
    Stack { buf: [Option<fs_fdobj::Owned>; STACK_FDS], len: usize },
    Heap(Vec<Option<fs_fdobj::Owned>>),
}

impl OwnedBuf {
    fn new(nfds: usize) -> Result<Self, i64> {
        if nfds <= STACK_FDS {
            Ok(OwnedBuf::Stack {
                buf: [const { None }; STACK_FDS],
                len: nfds,
            })
        } else {
            let mut v = OWNED_SCRATCH.with(|c| c.take());
            v.clear();
            if v.try_reserve(nfds).is_err() {
                return Err(ENOMEM);
            }
            Ok(OwnedBuf::Heap(v))
        }
    }

    fn as_slice(&self) -> &[Option<fs_fdobj::Owned>] {
        match self {
            OwnedBuf::Stack { buf, len } => &buf[..*len],
            OwnedBuf::Heap(v) => v,
        }
    }

    fn as_mut_slice(&mut self) -> &mut [Option<fs_fdobj::Owned>] {
        match self {
            OwnedBuf::Stack { buf, len } => &mut buf[..*len],
            OwnedBuf::Heap(v) => v,
        }
    }
}

impl Drop for OwnedBuf {
    fn drop(&mut self) {
        if let OwnedBuf::Heap(v) = self {
            let mut v = std::mem::take(v);
            // Always drop every `Owned` before returning the backing buffer to
            // TLS so no open file description outlives the syscall.
            v.clear();
            if v.capacity() <= TLS_RETAIN_CAP {
                OWNED_SCRATCH.with(|c| c.set(v));
            }
        }
    }
}

fn poll_callback(polls: &mut [PollFd], next_same: &[usize], types: c_int, first: u64) -> c_int {
    let mut res = 0;
    let mut i = first as usize;
    while i != usize::MAX {
        let want = polls[i].events as c_int | POLL_ALWAYS_LISTENING;
        polls[i].revents = (types & want) as u16;
        if polls[i].revents != 0 {
            res += 1;
        }
        i = next_same[i];
    }
    res
}

/// `poll`, which aarch64 does not have as a syscall — `ppoll` is the only one
/// in the table, and it does the signal-mask handling and then comes here.
///
/// Not `extern "C"` for that reason: it was exported and declared in
/// `kernel/calls.h` while no syscall table could reach it, the same shape
/// `sys_select` above had.
fn sys_poll(fds: u64, nfds: c_uint, timeout: c_int) -> i64 {
    strace!("poll({fds:#x}, {nfds}, {timeout})");
    // See the module comment: a poll naming more descriptors than the process
    // may have open is a poll that cannot be answered.
    if nfds as u64 > rescalls::rlimit(RLIMIT_NOFILE) {
        return EINVAL;
    }
    let nfds = nfds as usize;

    // Fast path for `poll(NULL, 0, 0)` — nothing to read, wait for, or write.
    if nfds == 0 && timeout == 0 {
        return if taskview::current_signal_pending() { EINTR } else { 0 };
    }

    let mut poll_buf = match PollBuf::new(nfds) {
        Ok(b) => b,
        Err(e) => return e,
    };
    let polls = poll_buf.as_mut_slice();
    if nfds > 0 {
        if GuestMem.read(fds, pollfds_as_bytes_mut(polls)) != 0 {
            return EFAULT;
        }
        for p in polls.iter_mut() {
            // Cleared: what comes back is what became ready.
            p.revents = 0;
        }
    }

    let mut owned_buf = match OwnedBuf::new(nfds) {
        Ok(b) => b,
        Err(e) => return e,
    };
    if nfds > 0 {
        match &mut owned_buf {
            OwnedBuf::Stack { buf, .. } => {
                let mut idx = 0;
                fs_fdobj::f_get_many_owned(polls.iter().map(|p| p.fd), |entry| {
                    buf[idx] = entry;
                    idx += 1;
                });
            }
            OwnedBuf::Heap(v) => {
                fs_fdobj::f_get_many_owned(polls.iter().map(|p| p.fd), |entry| {
                    v.push(entry);
                });
            }
        }
    }

    // Immediate probe without allocating a `PollSet` / `Waiter` or touching
    // any description's `Watchers` mutex (mirrors Linux `do_poll`'s first pass).
    // For small blocking polls (`timeout != 0 && nfds <= 4`), skip issuing a
    // pre-probe host `poll_now` on host-backed descriptors: if the descriptor
    // is not ready, `poll_wait` will immediately issue `set.scan()` anyway, and
    // registering 1-4 watchers on a recycled `PollSet` is much cheaper than a
    // redundant host `poll(2)` syscall.
    let mut ready = 0i64;
    let mut nval = 0i64;
    let probe_host = timeout == 0 || nfds > 4;
    let deferred_host;
    {
        let owned = owned_buf.as_slice();
        for i in 0..nfds {
            if polls[i].fd >= 0 && owned[i].is_none() {
                // A descriptor that is not open is POLLNVAL, reported without
                // blocking.
                polls[i].revents = POLL_NVAL as u16;
                nval += 1;
            }
        }
        deferred_host = fs_poll::poll_probe_fast(
            owned,
            polls,
            probe_host || nval > 0,
            |p| p.events as c_int | POLL_ALWAYS_LISTENING,
            |p, types| {
                let revents = (types & (p.events as c_int | POLL_ALWAYS_LISTENING)) as u16;
                if revents != 0 {
                    p.revents = revents;
                    ready += 1;
                }
            },
        );
    }
    ready += nval;

    // If a virtual descriptor became ready while host descriptors were deferred
    // (mixed small blocking poll), probe the deferred host descriptors too so
    // their current revents are reported before returning.
    if ready > 0 && deferred_host {
        let owned = owned_buf.as_slice();
        fs_poll::poll_probe_fast(
            owned,
            polls,
            true,
            |p| p.events as c_int | POLL_ALWAYS_LISTENING,
            |p, types| {
                if p.revents == 0 {
                    let revents = (types & (p.events as c_int | POLL_ALWAYS_LISTENING)) as u16;
                    if revents != 0 {
                        p.revents = revents;
                        ready += 1;
                    }
                }
            },
        );
    }

    if ready > 0 || (timeout == 0 && !deferred_host) {
        drop(owned_buf);
        if ready == 0 && taskview::current_signal_pending() {
            return EINTR;
        }
        if nfds > 0 && GuestMem.write(fds, pollfds_as_bytes(polls)) != 0 {
            return EFAULT;
        }
        return ready;
    }

    // Blocking slow path: nothing is ready yet and `timeout != 0`.
    let mut set = fs_poll::poll_create_transient();
    let wait_for = if timeout < 0 {
        None
    } else {
        Some(libc::timespec {
            tv_sec: (timeout as i64 / 1000) as _,
            tv_nsec: ((timeout as i64 % 1000) * 1_000_000) as _,
        })
    };

    let waited = if nfds == 1 {
        // Common single-fd blocking poll: no duplicate merging needed.
        if let Some(file) = owned_buf.as_mut_slice()[0].take() {
            fs_poll::poll_add_fd(&mut set, file, polls[0].events as c_int | POLL_ALWAYS_LISTENING, 0);
        }
        drop(owned_buf);
        fs_poll::poll_wait(
            &mut set,
            &mut |types, _| {
                let want = polls[0].events as c_int | POLL_ALWAYS_LISTENING;
                polls[0].revents = (types & want) as u16;
                c_int::from(polls[0].revents != 0)
            },
            wait_for.as_ref(),
        )
    } else {
        // Build a transient `PollSet`, merge duplicate descriptions in one
        // pass, and link duplicates via `next_same` so `poll_callback` is
        // O(duplicates).
        let mut merge = pollindex::Merge::new();
        let mut stack_merged = [0i32; STACK_FDS];
        let mut stack_head = [usize::MAX; STACK_FDS];
        let mut stack_next = [usize::MAX; STACK_FDS];
        let mut heap_merged;
        let mut heap_head;
        let mut heap_next;
        let (merged, head_of, next_same): (&mut [i32], &mut [usize], &mut [usize]) =
            if nfds <= STACK_FDS {
                (&mut stack_merged[..nfds], &mut stack_head[..nfds], &mut stack_next[..nfds])
            } else {
                heap_merged = Vec::new();
                heap_head = Vec::new();
                heap_next = Vec::new();
                if heap_merged.try_reserve_exact(nfds).is_err()
                    || heap_head.try_reserve_exact(nfds).is_err()
                    || heap_next.try_reserve_exact(nfds).is_err()
                {
                    return ENOMEM;
                }
                heap_merged.resize(nfds, 0);
                heap_head.resize(nfds, usize::MAX);
                heap_next.resize(nfds, usize::MAX);
                (&mut heap_merged, &mut heap_head, &mut heap_next)
            };
        {
            let owned = owned_buf.as_slice();
            for i in 0..nfds {
                let Some(file) = owned[i].as_ref() else {
                    continue;
                };
                let key = std::ptr::from_ref(&**file).addr();
                match merge.find_or_insert(key, i) {
                    Some(first) => {
                        merged[first] |= polls[i].events as i32;
                        next_same[i] = next_same[first];
                        next_same[first] = i;
                    }
                    None => {
                        merged[i] = polls[i].events as i32;
                        head_of[i] = i;
                    }
                }
            }
        }
        {
            let owned = owned_buf.as_mut_slice();
            for i in 0..nfds {
                if head_of[i] != i {
                    continue;
                }
                if let Some(file) = owned[i].take() {
                    fs_poll::poll_add_fd(&mut set, file, merged[i] | POLL_ALWAYS_LISTENING, i as u64);
                }
            }
        }
        // Drop any duplicate references left in `owned_buf` before parking; the
        // set owns one strong reference per unique description for the wait.
        drop(owned_buf);
        fs_poll::poll_wait(
            &mut set,
            &mut |types, info| poll_callback(polls, next_same, types, info),
            wait_for.as_ref(),
        )
    };
    drop(set);
    let res = match waited {
        fs_poll::Waited::Done(n) => n,
        fs_poll::Waited::GiveUp => unsafe { exitcalls::do_exit_group(0) },
    };
    if res < 0 {
        return res as i64;
    }

    if nfds > 0 && GuestMem.write(fds, pollfds_as_bytes(polls)) != 0 {
        return EFAULT;
    }
    res as i64
}

pub fn sys_ppoll(
    fds: u64,
    nfds: c_uint,
    timeout_addr: u64,
    sigmask_addr: u64,
    sigsetsize: u64,
) -> Result<i64, Errno> {
    let mut timeout = -1i32;
    let mut remaining = None;
    if timeout_addr != 0 {
        let mut b = [0u8; 16];
        if GuestMem.read(timeout_addr, &mut b) != 0 {
            return Err(Errno::EFAULT);
        }
        let sec = i64::from_le_bytes(b[..8].try_into().unwrap());
        let nsec = i64::from_le_bytes(b[8..].try_into().unwrap());
        // This was `sec * 1000 + nsec / 1000000` on unchecked input, which got
        // two things wrong. `{-1, 0}` came out as -1000, and a negative timeout
        // means *wait for ever* to poll -- so a guest asking for a negative
        // timeout got a hang. And a sub-millisecond wait truncated to zero, so
        // `ppoll(fds, n, {0, 500000})` -- half a millisecond, which every event
        // loop asks for -- became a poll that returns at once.
        match timeabi::timespec_to_poll_ms(sec, nsec) {
            Some(ms) if ms >= 0 => timeout = ms,
            _ => return Err(Errno::EINVAL),
        }
        remaining = Remaining::start(timeout_addr, sec, nsec);
    }

    if sigmask_addr != 0 {
        let mut mask = 0u64;
        let err = signaldeliver::user_get_sigset(sigmask_addr, sigsetsize, &mut mask);
        if err != 0 {
            return Err(Errno::from_negative_or_eio(err));
        }
        signaldeliver::sigmask_set_temp(mask);
    }
    // As `pselect`: the count of ready descriptors, or an errno.
    let res = Errno::split(sys_poll(fds, nfds, timeout));
    signaldeliver::sigmask_restore_temp(&res);
    if let Some(r) = remaining {
        r.finish();
    }
    res
}
