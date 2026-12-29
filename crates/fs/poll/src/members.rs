//! Descriptor member adapters for transient poll sets and epoll.

use super::*;

// -------------------------------------------------------- the member vtable
//
// What `crates/fs/pollset` needs to know about a member descriptor. It holds
// member handles through the typed trait and asks through here.

fn member_poll(fd: &ffi::fd, wanted: c_int) -> c_int {
    with_urgent(fd, wanted, fd_poll_types(fd))
}

/// `types`, and `POLLPRI` if it is wanted and there is an urgent byte, which is
/// not among what a socket says of itself: see [`ffi::FdOps::urgent`].
fn with_urgent(fd: &ffi::fd, wanted: c_int, types: c_int) -> c_int {
    let urgent = wanted & bits::PRI != 0 && types >= 0 && fd.ops.is_some_and(|ops| ops.urgent(fd));
    if urgent { types | bits::PRI } else { types }
}

fn member_host_fd(fd: &ffi::fd) -> c_int {
    if is_realfs(fd) {
        fd.host().map_or(-1, |h| std::os::fd::AsRawFd::as_raw_fd(&h))
    } else {
        EPOLL_FD.get().map_or(-1, |e| (e.backend)(fd))
    }
}

fn member_host_events(fd: &ffi::fd) -> c_short {
    if is_realfs(fd) {
        realfs::map::realfs_poll_events(fd) as c_short
    } else {
        // The only other host-backed member is an epoll set, whose backend
        // becomes readable when the set does.
        libc::POLLIN
    }
}

/// `POLLRDHUP` asks for nothing of its own. It is a hangup to the host, and a
/// wait listens for those whatever it wants. It was asked for as input until
/// 2026-12-25, so a `poll` for it alone, on a connection with input nobody had
/// read, was answered at once, by the input, for as long as it waited.
fn host_wanted(types: c_int) -> c_short {
    let any = |of: c_int, host: c_short| if types & of != 0 { host } else { 0 };
    any(bits::READ | bits::RDNORM, libc::POLLIN)
        | any(bits::WRITE | bits::WRNORM, libc::POLLOUT)
        | any(bits::PRI, libc::POLLPRI)
}

fn member_host_fixup(fd: &ffi::fd, revents: c_short, wanted: c_int) -> c_int {
    if is_realfs(fd) {
        return with_urgent(fd, wanted, poll_add_aliases(realfs::map::realfs_poll_fixup(fd, revents as c_int)));
    }
    // An epoll set, and the host's word is not an answer either way. A quiet
    // backend: a ready queue filled by a member with no host descriptor -- an
    // eventfd, a timerfd, a tty -- moves nothing on the host. A readable one:
    // what moved may be nothing the set was asked about, and a program told
    // that the set is ready asks it, is told nothing is, and comes back.
    epoll_member_poll(fd, wanted)
}

fn member_is_socket(fd: &ffi::fd) -> bool {
    sockrestart::sockrestart_is_socket(fd)
}

/// A description a transient set holds: a reference, and the address beside
/// it so that each method's borrow is one load rather than a read through the
/// owner handle's control block -- `Owned::as_ptr`'s note asks for exactly
/// that on a per-member scan, and `poll_bench` at 1800 descriptors is where
/// this tree has twice measured whether such an indirection is free.
pub struct Member {
    fd: std::ptr::NonNull<ffi::fd>,
    _held: fs_fdobj::Owned,
}

impl Member {
    pub fn new(held: fs_fdobj::Owned) -> Member {
        Member { fd: std::ptr::NonNull::from(&*held), _held: held }
    }

    fn get(&self) -> &ffi::fd {
        // SAFETY: `_held` is a reference to this description, alive for as
        // long as `self` is.
        unsafe { self.fd.as_ref() }
    }
}

/// This kernel's descriptors, as `crates/fs/pollset` sees them. A marker:
/// every method is an associated function over a [`Member`].
///
/// A safe impl since 2026-10-01: it was an `unsafe impl` over
/// `NonNull<ffi::fd>` handles that the set retained with `fd_retain` and
/// released with `fd_close`, and each method dereferenced its handle on that
/// promise. The handle owns its reference now.
pub struct Fd;

impl pollset::Members for Fd {
    type Fd = Member;

    fn poll(fd: &Member, wanted: c_int) -> c_int {
        member_poll(fd.get(), wanted)
    }
    fn host_fd(fd: &Member) -> c_int {
        member_host_fd(fd.get())
    }
    fn host_events(fd: &Member) -> c_short {
        member_host_events(fd.get())
    }
    fn host_wanted(types: c_int) -> c_short {
        host_wanted(types)
    }
    fn host_fixup(fd: &Member, revents: c_short, wanted: c_int) -> c_int {
        member_host_fixup(fd.get(), revents, wanted)
    }
    fn carries_urgent(fd: &Member) -> bool {
        fd.get().ops.is_some_and(|ops| ops.carries_urgent(fd.get()))
    }
    fn is_socket(fd: &Member) -> bool {
        member_is_socket(fd.get())
    }

    fn map_errno() -> c_int {
        kernel_errno::errno_map()
    }

    // One bracket for the whole set, where the C walked every member and took
    // sockrestart's global lock once per socket -- 1800 acquisitions a pass for
    // a server polling that many, on a lock every thread shares. The count only
    // ever answers "is it zero".
    fn begin_listen_wait() {
        sockrestart::sockrestart_begin_listen_wait_bare();
    }
    fn end_listen_wait() {
        sockrestart::sockrestart_end_listen_wait_bare();
    }
    fn should_restart_listen_wait() -> bool {
        sockrestart::sockrestart_should_restart_listen_wait()
    }
}

/// A transient set for `poll()`, `ppoll()`, `select()` or `pselect()`: built,
/// waited on once, and recycled per thread to avoid per-wait heap allocations.
pub struct Set(Option<pollset::PollSet<Fd>>);

impl std::ops::Deref for Set {
    type Target = pollset::PollSet<Fd>;
    fn deref(&self) -> &pollset::PollSet<Fd> {
        self.0.as_ref().expect("Set is live until Drop")
    }
}

impl std::ops::DerefMut for Set {
    fn deref_mut(&mut self) -> &mut pollset::PollSet<Fd> {
        self.0.as_mut().expect("Set is live until Drop")
    }
}

thread_local! {
    static SPARE_SET: std::cell::Cell<Option<pollset::PollSet<Fd>>> = const { std::cell::Cell::new(None) };
}

impl Drop for Set {
    fn drop(&mut self) {
        if let Some(mut inner) = self.0.take()
            && inner.reset_for_reuse(4096)
        {
            let _ = SPARE_SET.try_with(|slot| {
                let prev = slot.replace(Some(inner));
                drop(prev);
            });
        }
    }
}

/// One, ready to have members added.
pub fn poll_create_transient() -> Set {
    let inner = SPARE_SET
        .try_with(|slot| slot.take())
        .ok()
        .flatten()
        .unwrap_or_else(|| pollset::PollSet::new(bits::ERR | bits::HUP));
    Set(Some(inner))
}

/// Register a descriptor; the set keeps the reference `fd` carries.
pub fn poll_add_fd(set: &mut Set, fd: fs_fdobj::Owned, types: c_int, info: u64) -> c_int {
    let watchers = std::sync::Arc::clone(&fd.poll_watchers);
    set.add(Member::new(fd), watchers, types, info)
}

/// Fast non-blocking readiness probe for `poll()`/`ppoll()` without building a
/// `PollSet`, allocating a `Waiter`, or touching any description's `Watchers`
/// mutex.
///
/// When `probe_host` is `false`, host-backed descriptors are not queried via
/// `poll_now` (caller intends to enter a blocking `PollSet` if no virtual
/// descriptor is ready, avoiding a redundant host `poll(2)` syscall on small
/// blocking polls). Returns `true` if any host-backed descriptor was deferred
/// because `probe_host` was `false`.
pub fn poll_probe_fast<T: std::ops::Deref<Target = ffi::fd>, P>(
    fds: &[Option<T>],
    entries: &mut [P],
    probe_host: bool,
    wanted: impl Fn(&P) -> c_int,
    mut on_ready: impl FnMut(&mut P, c_int),
) -> bool {
    const STACK_HOST: usize = 64;
    const EMPTY_PFD: libc::pollfd = libc::pollfd { fd: -1, events: 0, revents: 0 };

    thread_local! {
        static HOST_FDS: std::cell::Cell<Vec<libc::pollfd>> = const { std::cell::Cell::new(Vec::new()) };
        static HOST_IDX: std::cell::Cell<Vec<usize>> = const { std::cell::Cell::new(Vec::new()) };
    }

    let always = bits::ERR | bits::HUP;
    // Extra +1 slot gives `poll_now` room for its always-ready sentinel pipe.
    let mut stack_pfds = [EMPTY_PFD; STACK_HOST + 1];
    let mut stack_idx = [0usize; STACK_HOST];
    let mut host_len = 0usize;
    let mut heap_pfds: Vec<libc::pollfd> = Vec::new();
    let mut heap_idx: Vec<usize> = Vec::new();
    let mut using_heap = false;
    let mut deferred_host = false;

    for (i, (slot, item)) in fds.iter().zip(entries.iter_mut()).enumerate() {
        let Some(fd) = slot.as_deref() else {
            continue;
        };
        let hfd = member_host_fd(fd);
        if hfd >= 0 {
            if !probe_host {
                deferred_host = true;
                continue;
            }
            let entry = libc::pollfd {
                fd: hfd,
                events: member_host_events(fd),
                revents: 0,
            };
            if !using_heap && host_len < STACK_HOST {
                stack_pfds[host_len] = entry;
                stack_idx[host_len] = i;
                host_len += 1;
            } else {
                if !using_heap {
                    heap_pfds = HOST_FDS.with(|c| c.take());
                    heap_idx = HOST_IDX.with(|c| c.take());
                    heap_pfds.clear();
                    heap_idx.clear();
                    heap_pfds.extend_from_slice(&stack_pfds[..host_len]);
                    heap_idx.extend_from_slice(&stack_idx[..host_len]);
                    using_heap = true;
                }
                heap_pfds.push(entry);
                heap_idx.push(i);
                host_len += 1;
            }
        } else {
            let w = wanted(item);
            let types = member_poll(fd, w) & (w | always);
            if types != 0 {
                on_ready(item, types);
            }
        }
    }

    if host_len == 0 {
        return deferred_host;
    }

    let (pfds, idxs): (&mut [libc::pollfd], &[usize]) = if using_heap {
        // One spare slot for `poll_now`'s sentinel.
        heap_pfds.push(EMPTY_PFD);
        (&mut heap_pfds, &heap_idx)
    } else {
        (&mut stack_pfds[..=host_len], &stack_idx[..host_len])
    };

    let host_ok = pollset::poll_now(pfds, host_len) >= 0;
    for slot in 0..host_len {
        let i = idxs[slot];
        let Some(fd) = fds[i].as_deref() else {
            continue;
        };
        let item = &mut entries[i];
        let w = wanted(item);
        let mut types = -1;
        if host_ok {
            let revents = pfds[slot].revents;
            types = member_host_fixup(fd, revents, w);
        }
        if types < 0 {
            types = member_poll(fd, w);
        }
        types &= w | always;
        if types != 0 {
            on_ready(item, types);
        }
    }

    if using_heap {
        const RETAIN_CAP: usize = 4096;
        if heap_pfds.capacity() <= RETAIN_CAP {
            heap_pfds.clear();
            HOST_FDS.with(|c| c.set(heap_pfds));
        }
        if heap_idx.capacity() <= RETAIN_CAP {
            heap_idx.clear();
            HOST_IDX.with(|c| c.set(heap_idx));
        }
    }
    false
}

// -------------------------------------------------------------------- epoll
//
// Both directions of the link between a description and the sets watching it
// live in crates/kernel/epoll; what is here is what needs `struct fd` — a
// member's readiness, its host descriptor and whether it is a socket.

/// The three questions only `crates/kernel/epollcalls` can answer about a
/// descriptor, because the answer to all of them starts with "is `fd->ops` the
/// epoll table", and that table is its object.
///
/// # Why a hook
///
/// Calling it directly made the wait loop depend on the epoll *syscalls*, which
/// depend on `crates/fs/devices` for `readiness_is_constant`, which depends on
/// this crate: a cycle, and a cycle because a descriptor-layer wait loop was
/// reaching up into a syscall family. Same shape as `crates/fs/inotify`'s
/// notify hook and `crates/kernel/pidfd`'s wakeup.
///
/// Nothing is installed until the first `epoll_create1`, and before then no
/// descriptor is an epoll set, so [`EpollFd::is_instance`] answering false is
/// the right answer rather than a default.
pub struct EpollFd {
    /// Is this descriptor an epoll set at all? A different question from
    /// whether it has state: a set whose state failed to allocate is still one.
    pub is_instance: fn(fd: &ffi::fd) -> bool,
    /// Has the set behind it anything to report? False for a descriptor that is
    /// not one.
    pub is_ready: fn(fd: &ffi::fd) -> bool,
    /// The host descriptor the set waits on, or -1 — including for a descriptor
    /// that is not a set.
    pub backend: fn(fd: &ffi::fd) -> c_int,
}

static EPOLL_FD: std::sync::OnceLock<EpollFd> = std::sync::OnceLock::new();

/// Install the three. The first call wins, so every `epoll_create1` may call it.
pub fn set_epoll_fd_hook(ops: EpollFd) {
    let _ = EPOLL_FD.set(ops);
}

fn epoll_member_poll(fd: &ffi::fd, wanted: c_int) -> c_int {
    // An outer backend reports the inner backend fd becoming readable. Transfer
    // those host transitions into the inner durable queue before asking whether
    // the epoll description itself is readable.
    if let Some(e) = EPOLL_FD.get()
        && (e.is_instance)(fd)
    {
        return if (e.is_ready)(fd) { bits::READ } else { 0 };
    }
    member_poll(fd, wanted)
}

// `epoll_member_is_socket` was here, and was `member_is_socket` with a
// `c_int::from(..)` on the way out and a `!= 0` at its one call site -- a
// `bool` through an integer and back for nothing, and a second copy of a
// one-line function. Both went on 2026-09-16; the trait method calls
// `member_is_socket` directly.

/// This kernel's descriptors, as `crates/kernel/epoll` sees them.
///
/// The three methods took a `usize` key and cast it back to a `*mut ffi::fd`
/// until 2026-09-16 — an integer-to-pointer conversion the compiler cannot
/// check, beside an associated `Member` type that named the right thing and
/// was never used. They take a `&ffi::fd` now and the trait's `Member` is what
/// says so.
///
/// It was a `kernel_epoll::Ops` static of three function pointers until
/// 2026-09-09, and bindgen's `epoll_state_ops` before that — the same three
/// rendered twice, meeting through a C ABI call that reinterpreted and checked
/// nothing, which is the shape `crates/kernel/taskview` exists to prevent and
/// the same one `siginfo_`, `timeval_` and `pollset_ops` were found in.
pub struct EpollMember;

impl kernel_epoll::Members for EpollMember {
    type Member = ffi::fd;

    fn poll(fd: &ffi::fd, wanted: u32) -> c_int {
        epoll_member_poll(fd, wanted as c_int)
    }
    fn host_fd(fd: &ffi::fd) -> c_int {
        member_host_fd(fd)
    }
    fn is_socket(fd: &ffi::fd) -> bool {
        member_is_socket(fd)
    }
    fn holds_back_writable(fd: &ffi::fd) -> bool {
        fd.ops.is_some_and(|ops| ops.holds_back_writable(fd))
    }
}

/// The four `epoll_watch_*` functions below are Rust-only since 2026-09-06.
/// `crates/kernel/epollcalls` is their only caller, so a C ABI would add an
/// interface nobody uses and an optimisation barrier on the epoll path.
///
/// **Safe since 2026-09-30**: they took the member as a `*mut ffi::fd` only
/// to dereference it, and had no `# Safety` section saying so -- a crate-level
/// `allow(clippy::missing_safety_doc)` was over them. The member is a `&fd`
/// and the set the `&Arc` [`kernel_epoll::epoll_add`] needs.
pub fn epoll_watch_add(
    epoll: &std::sync::Arc<kernel_epoll::Epoll>,
    nested: Option<&kernel_epoll::Epoll>,
    member: &fs_fdobj::Owned,
    fd_no: c_int,
    types: c_int,
    data: u64,
) -> c_int {
    let err = kernel_epoll::epoll_add::<EpollMember>(
        epoll,
        nested,
        &member.downgrade(),
        &member.poll_watchers,
        fd_no,
        types as u32,
        data,
    );
    if err < 0 { err } else { 0 }
}

pub fn epoll_watch_mod(epoll: &kernel_epoll::Epoll, member: &ffi::fd, fd_no: c_int, types: c_int, data: u64) -> c_int {
    kernel_epoll::epoll_modify::<EpollMember>(epoll, member, fd_no, types as u32, data)
}

pub fn epoll_watch_del(
    epoll: &std::sync::Arc<kernel_epoll::Epoll>,
    nested: Option<&kernel_epoll::Epoll>,
    member: &ffi::fd,
    fd_no: c_int,
) -> c_int {
    let err = kernel_epoll::epoll_delete::<EpollMember>(epoll, nested, member, &member.poll_watchers, fd_no);
    if err < 0 { err } else { 0 }
}

pub fn epoll_copy_ready(
    epoll: &kernel_epoll::Epoll,
    events: &mut [kernel_epoll::Event],
    timeout: std::time::Duration,
) -> c_int {
    kernel_epoll::epoll_take_ready::<EpollMember>(epoll, events, timeout)
}

/// Publish a readiness transition.
///
/// No descriptor lock: each side of the reverse edge holds its own reference to
/// the list, so nothing here can be freed underneath. What the caller must
/// still not hold is a lock the description's own poll operation acquires — a
/// watcher may ask for that while delivering.
pub fn poll_wakeup(fd: &ffi::fd, events: c_int) {
    pollset::poll_watchers_notify(&fd.poll_watchers, events as u32);
}

#[cfg(test)]
mod tests {
    use super::*;

    /// What a wait asks the host for is what would answer it. Input does not
    /// answer a wait for the end of it.
    #[test]
    fn a_wait_asks_the_host_only_for_what_would_end_it() {
        for (types, host) in [
            (bits::READ, libc::POLLIN),
            (bits::RDNORM | bits::RDHUP, libc::POLLIN),
            (bits::WRITE, libc::POLLOUT),
            (bits::WRNORM, libc::POLLOUT),
            (bits::PRI, libc::POLLPRI),
            (bits::RDHUP, 0),
            (bits::RDHUP | bits::WRITE, libc::POLLOUT),
            (bits::ERR | bits::HUP, 0),
        ] {
            assert_eq!(host_wanted(types), host, "waiting for {types:#x}");
        }
    }
}
