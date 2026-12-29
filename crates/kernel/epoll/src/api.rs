//! Public epoll operations exposed to the descriptor and poll layers.

use super::*;
use kernel_errno::guest::{EEXIST, EINVAL, ELOOP, ENOENT, ENOMEM};
use pollset::Watcher;
use std::panic::{AssertUnwindSafe, catch_unwind};

pub(crate) fn error_code(error: Error) -> c_int {
    match error {
        Error::Exists => EEXIST,
        Error::Invalid => EINVAL,
        Error::Missing => ENOENT,
        Error::Loop => ELOOP,
        Error::OutOfMemory => ENOMEM,
    }
}

fn ffi_error(f: impl FnOnce() -> Result<c_int, Error>) -> c_int {
    match catch_unwind(AssertUnwindSafe(f)) {
        Ok(Ok(value)) => value,
        Ok(Err(error)) => error_code(error),
        Err(_) => EINVAL,
    }
}

/// Allocate an epoll state, or the guest errno for why not.
///
/// An `Arc` because a member's reverse edge holds a `Weak` of it. It was an
/// `Arc::into_raw` pointer and an out-parameter for the errno until
/// 2026-09-29, when the descriptor started owning its state: the
/// description holds this `Arc`, and [`epoll_add`] and [`epoll_delete`] take
/// it as one: a member's reverse edge needs a count of its own.
pub fn epoll_state_new() -> Result<Arc<Epoll>, c_int> {
    let backend = Backend::new()?;
    // `Arc::new` aborts on allocation failure where the C constructor's
    // contract is ENOMEM, but this is one fixed-size allocation: an emulator
    // that cannot make it is not going to answer a syscall either.
    let epoll = Arc::new(Epoll {
        core: Mutex::new(Core::default()),
        backend,
        host_watched: AtomicUsize::new(0),
        has_socket: AtomicBool::new(false),
        busy_poll: Default::default(),
    });
    LIVE.fetch_add(1, Ordering::Relaxed);
    Ok(epoll)
}

pub fn epoll_live_count() -> i64 {
    LIVE.load(Ordering::Relaxed)
}

/// Drain immediately available host transitions and report guest readiness.
pub fn epoll_probe_ready(state: &Epoll) -> c_int {
    let epoll = state;
    if epoll.host_watched.load(Ordering::Acquire) == 0 {
        let core = lock_core(epoll);
        if core.host_watched_count() == 0 {
            return core.is_ready() as c_int;
        }
    }
    let Ok(transitions) = epoll.backend.drain(std::time::Duration::ZERO) else {
        return 0;
    };
    let mut core = lock_core(epoll);
    let was_ready = core.is_ready();
    for (description, events) in transitions.iter() {
        core.notify(description, events);
    }
    let ready = core.is_ready();
    if !was_ready && ready {
        epoll.backend.wake();
    }
    ready as c_int
}

/// `state` must be live when non-null.
/// Not `#[unsafe(no_mangle)]` since 2026-09-06. No C source calls it, no
/// `ffi::` reaches it, and no header the embedder example compiles against
/// declares it -- so the export was a second interface with nobody on the
/// other side, and an optimisation barrier: LTO must emit an externally
/// visible function as written and cannot specialise the call.
pub fn epoll_backend_fd(state: &Epoll) -> c_int {
    std::os::fd::AsRawFd::as_raw_fd(&state.backend.fd)
}

/// Add a registration, and record this epoll in the member's reverse edge.
///
/// Returns 1 when the description was not already registered, 0 when it was, or
/// a negative guest errno.
///
/// **Safe since 2026-09-30.** Its `# Safety` section asked that "`state`, `fd`,
/// `watches` and `ops`" stay live, which the three references already say and
/// the fourth no longer existed. What it did need was unwritten: that the
/// `&Epoll` was the inside of an `Arc`, because the reverse edge clones one out
/// of it -- `Arc::from_raw` on a borrowed address. It takes the `Arc` now,
/// which is what every caller had.
///
/// Its one caller outside this crate is `crates/fs/poll`, which calls it
/// directly since 2026-09-06.
///
/// The member comes as a `Weak`, which is what the registration keeps; a
/// member already gone is `EBADF`'s case, answered as `Invalid` -- the caller
/// holds a reference, so it does not arise.
#[allow(clippy::too_many_arguments)]
pub fn epoll_add<M: Members>(
    state: &Arc<Epoll>,
    nested: Option<&Epoll>,
    member: &std::sync::Weak<M::Member>,
    watchers: &Arc<Watchers>,
    fd_number: c_int,
    events: u32,
    data: u64,
) -> c_int {
    // `fd` is a reference, so there is no null to test for -- the check that
    // was here went with the `*mut M::Member` on 2026-09-16.
    ffi_error(|| {
        let epoll: &Epoll = state;
        let strong = member.upgrade().ok_or(Error::Invalid)?;
        let fd: &M::Member = &strong;
        if nested.is_some() && events & EXCLUSIVE != 0 {
            return Err(Error::Invalid);
        }
        // `match` rather than `is_none()` and a `map_or` with a default the
        // other arm cannot reach: the two graph nodes are the two arms of the
        // `Option`, which is what `nested` means.
        let graph_target = match nested {
            None => GraphNode::File(FileId::of(fd)),
            Some(nested) => GraphNode::Epoll(SetId::of(nested)),
        };
        let mut graph_guard = Some(
            GRAPH
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        let graph_plan = {
            let graph = graph_guard
                .as_mut()
                .expect("epoll ADD holds the graph mutex")
                .get_or_insert_with(Graph::default);
            Some(graph.prepare_add(SetId::of(state), graph_target)?)
        };
        // The member's reverse edge before this epoll's core: that is the
        // order a wakeup takes them in, and it is the only order anything takes
        // them in. The entry is reserved here and filled in below, because the
        // key it registers under is the description id, which only exists once
        // the core has made it.
        let watcher: Arc<dyn Watcher> = state.clone();
        let mut listed = watchers.watchers_locked();
        if !listed.reserve(&watcher) {
            return Err(Error::OutOfMemory);
        }
        let mut core = lock_core(epoll);
        let added = core.insert(
            DescriptionKey::of(fd),
            member.clone(),
            watchers,
            fd_number,
            events,
            data,
            M::is_socket(fd),
            M::holds_back_writable(fd),
            Some(graph_target),
        )?;
        if let Some(host_fd) = Some(M::host_fd(fd))
            && host_fd >= 0
        {
            let error = core.watch(&epoll.backend, host_fd, added.description);
            if error < 0 {
                core.remove(DescriptionKey::of(fd), fd_number)
                    .expect("the just-added registration must roll back");
                if !added.new_description {
                    core.watch(&epoll.backend, host_fd, added.description);
                }
                return Ok(error);
            }
        }
        listed.commit(&watcher, pack(added.description));
        let ready = M::poll(fd, events) as u32;
        let became_ready =
            ready & ((events & !CONTROL) | HUP | ERR) != 0 && core.notify(added.description, ready);
        if became_ready {
            epoll.backend.wake();
        }
        if let Some(plan) = graph_plan {
            graph_guard
                .as_mut()
                .expect("nested add holds the graph mutex")
                .as_mut()
                .expect("the graph was initialized during prepare")
                .commit_add(plan, graph_target);
        }
        Ok(added.new_description as c_int)
    })
}

pub fn epoll_modify<M: Members>(
    state: &Epoll,
    fd: &M::Member,
    fd_number: c_int,
    events: u32,
    data: u64,
) -> c_int {
    ffi_error(|| {
        let epoll = state;
        let mut core = lock_core(epoll);
        let (id, description, old) = core.modify(DescriptionKey::of(fd), fd_number, events, data)?;
        if let Some(host_fd) = Some(M::host_fd(fd))
            && host_fd >= 0
        {
            let error = core.watch(&epoll.backend, host_fd, description);
            if error < 0 {
                core.restore_registration(id, old);
                core.watch(&epoll.backend, host_fd, description);
                return Ok(error);
            }
        }
        let ready = M::poll(fd, events) as u32;
        let became_ready =
            ready & ((events & !CONTROL) | HUP | ERR) != 0 && core.notify(description, ready);
        if became_ready {
            epoll.backend.wake();
        }
        Ok(0)
    })
}

/// Returns 1 when the last registration for the description was removed, which
/// is also when this epoll leaves the member's reverse edge.
///
/// Safe for [`epoll_add`]'s reason.
pub fn epoll_delete<M: Members>(
    state: &Arc<Epoll>,
    _nested: Option<&Epoll>,
    fd: &M::Member,
    watchers: &Arc<Watchers>,
    fd_number: c_int,
) -> c_int {
    // `fd` is a reference, so there is no null to test for -- the check that
    // was here went with the `*mut M::Member` on 2026-09-16.
    ffi_error(|| {
        let epoll: &Epoll = state;
        let mut graph_guard = Some(
            GRAPH
                .lock()
                .unwrap_or_else(|poisoned| poisoned.into_inner()),
        );
        let watcher: Arc<dyn Watcher> = state.clone();
        let mut listed = watchers.watchers_locked();
        let mut core = lock_core(epoll);
        let was_ready = core.is_ready();
        let (description, graph_target) = core.remove(DescriptionKey::of(fd), fd_number)?;
        let interest = core.host_interest(description);
        if let Some(host_fd) = Some(M::host_fd(fd))
            && host_fd >= 0
        {
            if interest.is_some() {
                // The answer has nowhere to go: DEL has already removed the
                // guest registration and Linux offers no rollback result.
                core.watch(&epoll.backend, host_fd, description);
            } else {
                epoll.backend.remove(host_fd);
            }
        }
        if was_ready && !core.is_ready() {
            epoll.backend.drain_notify();
        }
        if interest.is_none() {
            listed.remove(&watcher);
        }
        if let Some(target) = graph_target
            && let Some(graph) = graph_guard.as_mut()
        {
            graph
                .get_or_insert_with(Graph::default)
                .remove(SetId::of(state), target, 1);
        }
        Ok(interest.is_none() as c_int)
    })
}

/// Whether a wait would return at once.
pub fn epoll_is_ready(state: &Epoll) -> bool {
    lock_core(state).is_ready()
}

/// Whether any member is a socket, which is what brackets a wait for the iOS
/// resume path.
pub fn epoll_has_socket(state: &Epoll) -> bool {
    state.has_socket.load(Ordering::Acquire)
}

/// Copy up to `out.len()` ready events into `out`, answering how many.
///
/// A slice since 2026-09-30. It was an `unsafe fn` over an `*mut Event` and a
/// count, with a null test, from when the buffer was C's; the one caller has
/// a `Vec`.
/// The member a description names, if it is still open.
fn upgrade<M: Members>(member: &crate::core::MemberRef) -> Option<Arc<M::Member>> {
    member.upgrade()?.downcast::<M::Member>().ok()
}

/// One registration as `/proc/<pid>/fdinfo` lists it; see `Core::listing`.
pub struct Listed<T> {
    pub fd: i32,
    pub events: u32,
    pub data: u64,
    /// `None` for a member that is closing.
    pub member: Option<Arc<T>>,
}

/// The set's registrations, ordered by descriptor number.
pub fn epoll_listing<M: Members>(state: &Epoll) -> Vec<Listed<M::Member>> {
    let listing = lock_core(state).listing();
    listing
        .into_iter()
        .map(|(fd, events, data, member)| Listed { fd, events, data, member: upgrade::<M>(&member) })
        .collect()
}

struct HeldMembers<T> {
    inline: [std::mem::MaybeUninit<Arc<T>>; 16],
    len: usize,
    overflow: Vec<Arc<T>>,
}

impl<T> HeldMembers<T> {
    fn new() -> Self {
        Self {
            inline: [const { std::mem::MaybeUninit::uninit() }; 16],
            len: 0,
            overflow: Vec::new(),
        }
    }

    fn push(&mut self, member: Arc<T>) {
        if self.len < self.inline.len() {
            self.inline[self.len].write(member);
            self.len += 1;
        } else {
            self.overflow.push(member);
        }
    }
}

impl<T> Drop for HeldMembers<T> {
    fn drop(&mut self) {
        for slot in &mut self.inline[..self.len] {
            // SAFETY: `inline[..self.len]` were initialized by `push`.
            unsafe { slot.assume_init_drop() };
        }
    }
}

pub fn epoll_take_ready<M: Members>(
    state: &Epoll,
    out: &mut [Event],
    timeout: std::time::Duration,
) -> c_int {
    catch_unwind(AssertUnwindSafe(|| {
        let epoll = state;
        // The members asked, kept until the lock is dropped -- which is what
        // declaring this before the guard does, on every way out. A member
        // closed by another thread while it is being asked has its last
        // reference *here*, and giving that up finalizes it: its driver's
        // close runs, and it tells every set watching it to `detach` it, which
        // takes this same lock.
        let mut asked: HeldMembers<M::Member> = HeldMembers::new();

        // When no member has a host watch and the caller asked for an immediate
        // check, the kqueue can contain only the internal notify pipe, so skip
        // the host `kevent64` call entirely.
        let core = if timeout.is_zero() && epoll.host_watched.load(Ordering::Acquire) == 0 {
            let core = lock_core(epoll);
            if core.host_watched_count() == 0 {
                Some(core)
            } else {
                None
            }
        } else {
            None
        };

        let transitions = if core.is_none() {
            // Drain before delivery even when Rust already has a candidate. The
            // host may still hold the transition that caused an ADD-time
            // readiness check; consuming it first prevents that old transition
            // from being mistaken for a new edge on the next wait.
            match epoll.backend.drain(timeout) {
                Ok(transitions) => Some(transitions),
                Err(error) => return error,
            }
        } else {
            None
        };

        let mut core = core.unwrap_or_else(|| lock_core(epoll));
        let was_ready = core.is_ready();
        if let Some(transitions) = transitions {
            for (description, events) in transitions.iter() {
                core.notify(description, events);
            }
        }
        let mut refresh_inline = [const { std::mem::MaybeUninit::<DescriptionId>::uninit() }; 8];
        let mut refresh_len = 0usize;
        let mut refresh_overflow: Vec<DescriptionId> = Vec::new();
        // A member that cannot be upgraded is closing: not ready, and its
        // `detach` is about to remove it.
        let count = core.take_ready(
            out,
            |member, wanted| {
                let Some(fd) = upgrade::<M>(member) else {
                    return 0;
                };
                let ready = M::poll(&fd, wanted) as u32;
                asked.push(fd);
                ready
            },
            |description| {
                if refresh_len < refresh_inline.len() {
                    refresh_inline[refresh_len].write(description);
                    refresh_len += 1;
                } else {
                    refresh_overflow.push(description);
                }
            },
        );
        for description in refresh_inline[..refresh_len]
            .iter()
            // SAFETY: `refresh_inline[..refresh_len]` were initialized above.
            .map(|slot| unsafe { slot.assume_init() })
            .chain(refresh_overflow)
        {
            let Some(fd) = core.description_member(description).and_then(upgrade::<M>) else {
                continue;
            };
            let host_fd = M::host_fd(&fd);
            asked.push(fd);
            if host_fd >= 0 {
                core.watch(&epoll.backend, host_fd, description);
            }
        }
        let is_ready = core.is_ready();
        if was_ready && !is_ready {
            epoll.backend.drain_notify();
        } else if !was_ready && is_ready {
            // `backend.drain` consumed the host edge transitions above, while
            // more events remain queued in `core.ready`; wake the notify pipe
            // so nested epolls and concurrent waiters stay signalled.
            epoll.backend.wake();
        }
        count as c_int
    }))
    .unwrap_or(EINVAL)
}
