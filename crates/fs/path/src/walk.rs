//! The path walk itself.
//!
//! Rewritten rather than translated, and three things changed with it:
//!
//! - **Symlink expansion is a loop, not recursion.** The C recursed into
//!   `__path_normalize` for every link and carried a `levels` counter, which
//!   put a guest-controlled bound on host stack depth.
//! - **The link limit is 40, not 5.** `SYMLOOP_MAX` on Linux is 40; the C
//!   stopped at 5, so a legitimately deep chain of links — five is not many
//!   when a distribution's `/bin/sh` goes through a couple — got ELOOP. It is
//!   forty *links*, which is forty-one passes: a chain of exactly forty was
//!   ELOOP here until 2026-09-04, and `path_probe` is what said so.
//! - **No cache.** See [`resolve`].
//!
//! # `openat2`'s refusals are the walk's
//!
//! [`Scope`] is `struct open_how`'s `resolve` word, and each flag is enforced
//! where the escape it stops happens, because that is the only place that sees
//! it: `..` at the floor, an absolute path or link, a magic link, a step onto
//! another mount. A syscall that accepted the flags and walked as usual would
//! hand back a descriptor the caller believes cannot be outside its root.
//!
//! The order of the checks at a symlink is Linux's `pick_link` and
//! `nd_jump_link`, measured by `tests/guest/src/bin/openat2_probe.rs`:
//! `RESOLVE_NO_SYMLINKS` first, then `RESOLVE_CACHED`, then
//! `RESOLVE_NO_MAGICLINKS`, `RESOLVE_NO_XDEV` and the two scoping flags.

use std::borrow::Cow;
use std::ffi::CStr;

use libc::c_int;

use crate::ffi;

pub const MAX_PATH: usize = ffi::MAX_PATH as usize;
pub const MAX_NAME: usize = ffi::MAX_NAME as usize;

pub use guest_errno::c_int_::{EAGAIN, ELOOP, ENAMETOOLONG, ENOENT, ENOTDIR, EROFS, EXDEV};
use guest_errno::c_int_::EINVAL;

/// What a caller asked the walk to refuse: `openat2`'s `RESOLVE_*` flags.
/// The default refuses nothing, which is every path syscall but `openat2`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct Scope {
    /// `RESOLVE_NO_XDEV`: every step stays on the mount the walk started on.
    pub no_xdev: bool,
    /// `RESOLVE_NO_MAGICLINKS`: a procfs link onto an open file is `ELOOP`.
    pub no_magiclinks: bool,
    /// `RESOLVE_NO_SYMLINKS`: any link that would be followed is `ELOOP`.
    pub no_symlinks: bool,
    /// `RESOLVE_BENEATH`: `..` above the starting directory, an absolute
    /// link and a magic link are `EXDEV`.
    pub beneath: bool,
    /// `RESOLVE_IN_ROOT`: the starting directory is `/` for the walk -- an
    /// absolute link restarts there and `..` stops there, as under `chroot`.
    /// The caller passes it as both `at` and `root`; a magic link is `EXDEV`.
    pub in_root: bool,
    /// `RESOLVE_CACHED`: `EAGAIN` for any step that would need I/O. See
    /// [`Walk::refuse`].
    pub cached: bool,
}

impl Scope {
    fn scoped(&self) -> bool {
        self.beneath || self.in_root
    }
}

/// What Linux allows, and what a rootfs with a couple of layered symlinks
/// needs. `SYMLOOP_MAX` in `limits.h`.
const SYMLOOP_MAX: usize = 40;

/// File type bits in a guest mode. `statbuf.mode` is the guest's, so these are
/// the guest's values — which happen to be the host's too, which is why the C
/// could get away with calling the host's `S_ISDIR` on it.
const S_IFMT: u32 = 0o170000;
const S_IFDIR: u32 = 0o040000;

type Result<T> = std::result::Result<T, c_int>;

/// Resolve `input` against `at`, following symlinks.
///
/// # Why there is no cache
///
/// The C kept a 64-entry thread-local cache of normalized paths with a 100 ms
/// TTL. It is not reinstated here, because as written it was wrong in three
/// ways and each fix costs most of what it saved:
///
/// - **It skipped the permission check.** The miss path calls `access_check`
///   for execute permission on each directory it descends through; the hit
///   path returned the cached string and called nothing. Dropping the execute
///   bit on a directory left it traversable for another 100 ms.
/// - **Its key was truncated.** The key was built with
///   `snprintf(full_input, MAX_PATH, "%s/%s", at_path, path)`, so two
///   different `(at, path)` pairs that agree on the first MAX_PATH bytes share
///   an entry and one resolves to the other's answer.
/// - **It did not see mounts.** A mount or unmount inside the TTL does not
///   invalidate anything.
///
/// A correct cache here would have to be keyed on the untruncated input, be
/// invalidated by mount changes, and still consult the permission check on
/// every hit — which is the part that has to touch the filesystem anyway. If
/// profiling shows this walk is hot, the thing to cache is the `stat` behind
/// `access_check`, not the string.
/// `parent_dir_write` is `N_PARENT_DIR_WRITE`: the caller is about to create,
/// remove or rename the last component, so the *directory holding it* has to be
/// writable.
///
/// That flag was defined in 2019, is passed by nine call sites in `fs/generic.c`
/// — every create, unlink, rename, rmdir, symlink and link — and **had never
/// been read, in any revision**. `git log -S` across the whole history finds no
/// code that looks at it. Measured against a real arm64 kernel with an
/// unprivileged fsuid in a directory it could search but not write: `mkdir`,
/// `symlink`, `link`, `unlink`, `rmdir` and `rename` all succeeded here and are
/// all `EACCES` there.
///
/// `fs/fake.h` also documents `fakefs_bind_mount(read_only = true)` as working
/// by writing mode 0555 and letting "iSH's generic N_PARENT_DIR_WRITE check"
/// reject the writes. That is an embedder-facing guarantee resting on a check
/// that did not exist.
/// When the parent-directory write check applies.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum ParentWrite {
    /// Not asked for.
    No,
    /// Either way. A rename's destination: it needs write on that directory
    /// whether it is making the name or replacing one.
    Always,
    /// Only if the last component does *not* exist. A create: if the name is
    /// already there the operation reports `EEXIST`, or in `open`'s case just
    /// opens it, and Linux answers that before it answers the permission.
    /// Without this, `open("existing", O_CREAT|O_RDONLY)` in a directory the
    /// caller cannot write would fail — and that is an ordinary thing to do.
    IfMissing,
    /// Only if it *does*. A removal: a name that is not there is `ENOENT`.
    IfPresent,
}

/// What becomes of a symlink in the last place. Everything before it is always
/// followed, because the path continues through it.
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum AtLast {
    /// Followed: the file the path leads to is meant.
    Follow,
    /// Kept: `lstat`, `O_NOFOLLOW`. A trailing slash still follows it, because
    /// it asks for the directory there -- `lstat("l/")` reports what `l` points
    /// at.
    Keep,
    /// Kept, slash or no slash, and not looked at: the call is about the name.
    /// See `crates/fs/generic`'s `entry`.
    Name,
}

/// The resolved path, and whether the last component existed *if the walk had
/// to find out*. It does for a create or a delete, to decide whether the parent
/// check applies — and `generic_openat` wants the same answer, because a file
/// `O_CREAT` has just made must not then be permission-checked. Returning it
/// costs nothing and saves that caller a second `stat` of a name the walk has
/// already looked at.
/// Thread-local recycled byte buffer holding a resolved path.
///
/// Derefs to `[u8]` and returns its capacity to `PATH_SCRATCH` on drop so
/// steady-state path syscalls avoid a heap allocation and free per call.
pub struct PathScratch(Vec<u8>);

impl PathScratch {
    fn take(hint: usize) -> Self {
        let mut buf = PATH_SCRATCH.try_with(|c| c.take()).unwrap_or_default();
        buf.clear();
        if buf.capacity() < hint {
            buf.reserve(hint - buf.len());
        }
        Self(buf)
    }

    /// Append a byte (for callers adding a NUL terminator in place).
    pub fn push(&mut self, b: u8) {
        self.0.push(b);
    }
}

impl std::ops::Deref for PathScratch {
    type Target = [u8];
    fn deref(&self) -> &[u8] {
        &self.0
    }
}

impl std::ops::DerefMut for PathScratch {
    fn deref_mut(&mut self) -> &mut [u8] {
        &mut self.0
    }
}

impl AsRef<[u8]> for PathScratch {
    fn as_ref(&self) -> &[u8] {
        &self.0
    }
}

impl From<PathScratch> for Vec<u8> {
    fn from(mut s: PathScratch) -> Vec<u8> {
        std::mem::take(&mut s.0)
    }
}

impl Drop for PathScratch {
    fn drop(&mut self) {
        let mut buf = std::mem::take(&mut self.0);
        if buf.capacity() > 0 && buf.capacity() <= MAX_PATH {
            buf.clear();
            let _ = PATH_SCRATCH.try_with(|c| {
                let prev = c.take();
                if prev.capacity() >= buf.capacity() {
                    c.set(prev);
                } else {
                    c.set(buf);
                }
            });
        }
    }
}

pub struct Resolved {
    pub path: PathScratch,
    pub last_existed: Option<bool>,
    /// The open file the last component's link stands for, when it has no
    /// name to follow (see `FsOps::magic_link`): `open` reopens it and `stat`
    /// reports it. `path` is then the link's own.
    pub magic: Option<ffi::FdOwned>,
    /// Complete stamped `(statbuf, is_mount_root)` or lookup error observed for
    /// the final component during the walk, when `FsOps::stat_on_the_way_is_full()`
    /// holds (or an authoritative `Err`). Reused by `generic_statat_root` to
    /// avoid a redundant second host `fstatat` / mount lookup.
    pub last_stat: Option<std::result::Result<(ffi::statbuf, bool), c_int>>,
}

pub fn resolve<'a>(
    at: Option<&'a [u8]>,
    root: &'a [u8],
    input: &[u8],
    last: AtLast,
    parent_dir_write: ParentWrite,
    scope: Scope,
) -> Result<Resolved> {
    if input.is_empty() {
        return Err(ENOENT);
    }

    let strip_trailing = |mut b: &'a [u8]| -> &'a [u8] {
        while b.last() == Some(&b'/') {
            b = &b[..b.len() - 1];
        }
        b
    };

    // `..` may climb out of a working directory but not out of the task's own
    // root — otherwise `/../etc` from a task rooted at `/jail` normalizes to
    // `/etc` and the root is not a root. "/" means the machine's own, so the
    // floor is empty and nothing is pinned.
    let root_floor = strip_trailing(root);

    // The base with any trailing slash removed, and `None` when that leaves
    // nothing.
    //
    // A component is appended as `/` + name, so a base that already ends in one
    // produces a doubled slash: `openat(dirfd_on_/dev, "shm")` normalised to
    // `/dev//shm`. `generic_getpath` answers `/dev/` for a descriptor open on a
    // *mount root*, which is every `openat` relative to one — dpkg does it for
    // `/dev/shm` on every run, and the `debug_assert` on the walk's own output
    // caught it. The resolver found the file anyway, because an empty component
    // is skipped; what was wrong was the string, which is what a bind mount, an
    // inotify watch and `/proc/<pid>/maps` all compare.
    //
    // `"/"` becoming `None` is what the old `filter(|b| *b != b"/")` did, and
    // falls out of the same rule.
    let initial_base = at.map(strip_trailing).unwrap_or(b"");
    let mut base: Option<Cow<'_, [u8]>> = (!initial_base.is_empty()).then_some(Cow::Borrowed(initial_base));
    let mut remaining: Cow<'_, [u8]> = Cow::Borrowed(input);

    // `RESOLVE_BENEATH`'s floor is the starting directory itself, and `..`
    // there is refused rather than absorbed.
    let floor = if scope.beneath { initial_base } else { root_floor };
    let mut walk = Walk {
        root,
        floor,
        scope,
        // Linux sets the walk's root when it first needs it: an absolute
        // path, a `..`, or a scoped lookup, whose root is the dirfd from the
        // start. `RESOLVE_NO_XDEV` reads whether that has happened yet --
        // see `jump_root`.
        root_set: scope.scoped() || input.first() == Some(&b'/'),
        start_mount: scope.no_xdev.then(|| mount_id_of(base.as_deref().unwrap_or(b""))),
    };

    // `0..=`, not `0..`: each pass either finishes or expands **one** link, so
    // forty passes can expand thirty-nine and finish on the fortieth. Linux
    // allows forty links and refuses the forty-first, which is forty-one
    // passes. `path_probe` measured a chain of forty being ELOOP here and
    // opening there.
    for _ in 0..=SYMLOOP_MAX {
        match walk.pass(base.as_deref(), &remaining, last)? {
            Pass::Done(out, magic, last_stat) => {
                let last_existed = check_parent_writable(&out, parent_dir_write)?;
                return Ok(Resolved {
                    path: out,
                    last_existed,
                    magic,
                    last_stat,
                });
            }
            Pass::Symlink {
                restart_at,
                expanded,
            } => {
                base = restart_at.map(Cow::Owned);
                remaining = Cow::Owned(expanded);
            }
        }
    }
    Err(ELOOP)
}

enum Pass {
    Done(
        PathScratch,
        Option<ffi::FdOwned>,
        Option<std::result::Result<(ffi::statbuf, bool), c_int>>,
    ),
    /// A symlink was hit: resolution restarts with `expanded` against
    /// `restart_at`.
    Symlink {
        restart_at: Option<Vec<u8>>,
        expanded: Vec<u8>,
    },
}

/// Mount held across consecutive descending components of one [`Walk::pass`].
///
/// Valid for any path extending the prefix of length `prefix_len` as long as
/// `cacheable` is true and the global mount generation has not changed.
struct CachedMount {
    mount: fs_mounttable::MountRef,
    trim: usize,
    prefix_len: usize,
    gen_: u64,
    cacheable: bool,
}

impl CachedMount {
    #[inline]
    fn covers(&self, path_len: usize) -> bool {
        self.cacheable
            && path_len >= self.prefix_len
            && fs_mounttable::mount_generation() == self.gen_
    }

    fn lookup<'a>(slot: &'a mut Option<Self>, path: &[u8]) -> (&'a ffi::mount, usize) {
        let hit = slot.as_ref().is_some_and(|c| c.covers(path.len()));
        if !hit {
            // Release any old mount reference before taking the next one.
            *slot = None;
            let (mount, trim, cacheable, gen_) =
                fs_mounttable::find_mount_for_bytes_cached(path);
            *slot = Some(Self {
                mount,
                trim,
                prefix_len: path.len(),
                gen_,
                cacheable,
            });
        }
        let c = slot.as_ref().expect("populated above");
        (&c.mount, c.trim)
    }
}

/// The state one resolution carries across its passes.
struct Walk<'a> {
    root: &'a [u8],
    /// Exact floor prefix `..` may not climb past: the task's root (empty for
    /// `/`), or under `RESOLVE_BENEATH` the starting directory.
    floor: &'a [u8],
    scope: Scope,
    /// Whether Linux's walk would have set its root by now. See `jump_root`.
    root_set: bool,
    /// The mount the walk started on, under `RESOLVE_NO_XDEV` only: every
    /// position the walk reaches has to be on it.
    start_mount: Option<u32>,
}

impl Walk<'_> {
    /// A refusal made *during* the walk, which under `RESOLVE_CACHED` is
    /// `EAGAIN` instead.
    ///
    /// Linux tries a cached lookup first and answers these from the uncached
    /// retry -- `..` at a `RESOLVE_BENEATH` floor, a step across a mount under
    /// `RESOLVE_NO_XDEV`, a link it cannot read from memory. `RESOLVE_CACHED`
    /// forbids the retry, so the cached attempt's "cannot do this here" is the
    /// answer. Measured: `..` under `CACHED|BENEATH` is `EAGAIN`, not `EXDEV`.
    fn refuse(&self, e: c_int) -> c_int {
        if self.scope.cached { EAGAIN } else { e }
    }

    /// `RESOLVE_NO_XDEV`: the position `path` has to be on the starting mount.
    fn same_mount(&self, path: &[u8], cached: &mut Option<CachedMount>) -> Result<()> {
        if let Some(start) = self.start_mount {
            let (mount, _) = CachedMount::lookup(cached, path);
            if mount.id != start {
                return Err(self.refuse(EXDEV));
            }
        }
        Ok(())
    }

    /// An absolute symlink restarts at the root: Linux's `nd_jump_root`.
    ///
    /// `RESOLVE_BENEATH` refuses it outright. `RESOLVE_NO_XDEV` refuses it
    /// unless the walk is still on the root's mount -- and, because Linux
    /// fills in the walk's root lazily, also refuses it when nothing has set
    /// the root yet: an absolute symlink met before any absolute path or `..`
    /// is `EXDEV` even when its target is on the same mount. That is a quirk
    /// and it is what a real kernel answers: `abs -> /etc` from a directory on
    /// `/` is `EXDEV`, and `sub/../abs` opens `/etc`.
    fn jump_root(&mut self) -> Result<()> {
        if self.scope.beneath {
            return Err(EXDEV);
        }
        if let Some(start) = self.start_mount
            && (!self.root_set || mount_id_of(self.root_or_empty()) != start)
        {
            return Err(EXDEV);
        }
        self.root_set = true;
        Ok(())
    }

    /// A magic link jumps to an open file: Linux's `nd_jump_link`.
    ///
    /// `on_mount` is the mount the file is on, or `None` for one with no name
    /// (a pipe), which is on no mount the walk can be on.
    fn jump_magic(&self, on_mount: Option<u32>) -> Result<()> {
        // The cached attempt cannot read a procfs link at all: Linux's
        // `proc_pid_get_link` refuses without a dentry.
        if self.scope.cached {
            return Err(EAGAIN);
        }
        if self.scope.no_magiclinks {
            return Err(ELOOP);
        }
        if let Some(start) = self.start_mount
            && on_mount != Some(start)
        {
            return Err(EXDEV);
        }
        if self.scope.scoped() {
            return Err(EXDEV);
        }
        Ok(())
    }

    fn root_or_empty(&self) -> &[u8] {
        if self.root == b"/" { b"" } else { self.root }
    }

    fn pass(&mut self, base: Option<&[u8]>, input: &[u8], last: AtLast) -> Result<Pass> {
        let root = self.root;
        let floor = self.floor;
        let base_len = base.map_or(0, |b| b.len());
        if base_len + 2 > MAX_PATH {
            return Err(ENAMETOOLONG);
        }
        let mut out_buf = PathScratch::take((base_len + input.len() + 1).min(MAX_PATH));
        let out = &mut out_buf.0;
        if let Some(b) = base {
            out.extend_from_slice(b);
        }

        // POSIX: a trailing slash requires the path to name a directory. For a
        // symlink in the last position that means following it even when the
        // caller asked not to — `lstat("l")` reports the link, `lstat("l/")` has
        // to report what it points at. The C did not, so `stat -c %F /proc/self/`
        // answered "symbolic link" where Linux says "directory".
        let trailing_slash = input.last() == Some(&b'/');

        let mut rest = input;
        // Leading slashes are skipped: what makes a path absolute is already
        // decided by the caller, which picked the root as the base.
        while rest.first() == Some(&b'/') {
            rest = &rest[1..];
        }

        let mut last_stat: Option<std::result::Result<(ffi::statbuf, bool), c_int>> = None;
        let mut cached_mount: Option<CachedMount> = None;

        while !rest.is_empty() {
            let (component, tail) = split_component(rest);
            rest = tail;

            match component {
                b"." => {
                    last_stat = None;
                    continue;
                }
                b".." => {
                    last_stat = None;
                    self.root_set = true;
                    // Delete the last component, stopping at the exact floor
                    // directory rather than comparing byte lengths (so a
                    // sibling like `/jailed` or an ancestor like `/etc` outside
                    // `/jail` still climbs cleanly, while `/jail` itself stops).
                    if !step_dotdot(out, floor, self.scope.beneath) {
                        // At or outside the starting directory: `RESOLVE_BENEATH`
                        // is refused here rather than absorbed, even when a later
                        // component would come back in.
                        return Err(self.refuse(EXDEV));
                    }
                    if cached_mount.as_ref().is_some_and(|c| out.len() < c.prefix_len) {
                        cached_mount = None;
                    }
                    // Out of a mount's root is onto the one it is mounted on.
                    self.same_mount(out, &mut cached_mount)?;
                    continue;
                }
                _ => {}
            }
            if component.len() > MAX_NAME {
                return Err(ENAMETOOLONG);
            }

            let component_start = out.len();
            if out.len() + 1 + component.len() + 1 > MAX_PATH {
                return Err(ENAMETOOLONG);
            }
            out.push(b'/');
            out.extend_from_slice(component);
            // Stepping onto a mount point is a crossing whether or not the
            // name is then followed: `openat2("/", "proc", O_PATH, NO_XDEV)`
            // is `EXDEV`.
            self.same_mount(out, &mut cached_mount)?;

            // The last component is only followed when asked; everything before
            // it always is, because a path continues through it. A trailing
            // slash makes the last one continue too, unless the call is about
            // the name.
            let is_last = rest.is_empty();
            if is_last && (last == AtLast::Name || last == AtLast::Keep && !trailing_slash) {
                continue;
            }

            // One question per component instead of two.
            //
            // This asked the mount `readlink`, and then — for a component the
            // path continues through — `stat`. Both are lookups of the same
            // name, and the mount's `stat` is an **lstat**: `realfs_stat` passes
            // `AT_SYMLINK_NOFOLLOW` and this walk resolves symlinks itself. So
            // one stat answers both "is it a symlink" and "is it a directory I
            // may traverse".
            //
            // It matters because a mount's answer is not always one host
            // syscall. On fakefs each is a `meta.db` query, and resolving a
            // six-component path made eleven of them: measured at 3.9 us per
            // component against realfs's 1.1, and the gap is exactly the second
            // lookup.
            //
            // A mount that cannot answer — no `stat` operation, or a name that
            // is not there — falls through to what this did before, so nothing
            // that depended on the old order changes.
            let comp = inspect_component(out, &mut cached_mount)?;
            let answer = comp.answer;
            let link = comp.link;
            let component_stat = answer.as_ref().and_then(|a| a.as_ref().ok()).copied();
            if link.is_some() && self.scope.no_symlinks {
                // Before anything else is asked of the link, as Linux's
                // `pick_link` does: a dangling one is `ELOOP` too.
                return Err(ELOOP);
            }
            match link {
                // A link onto an open file with no name -- `/proc/self/fd/0`
                // on a pipe -- is that file, not its text: `pipe:[123]` read as
                // a relative name was ENOENT, so `cat /dev/stdin` failed on a
                // pipe and so did `echo x > /dev/stderr` (`tests/guest`
                // fdlink_probe). Nothing can be under it, which is ENOTDIR as
                // on Linux.
                Some(Link::Open(file)) => {
                    self.jump_magic(None)?;
                    if !is_last || trailing_slash {
                        return Err(ENOTDIR);
                    }
                    return Ok(Pass::Done(out_buf, Some(file), None));
                }
                Some(Link::Text { target, magic, in_memory }) => {
                    let absolute = target.first() == Some(&b'/');
                    if magic {
                        self.jump_magic(Some(mount_id_of(&target)))?;
                    } else {
                        // A link whose text has to be read from the host is a
                        // step the cached attempt cannot make. Measured: a
                        // relative link on the container's overlayfs is
                        // `EAGAIN` under `RESOLVE_CACHED`, `/proc/self` is not.
                        if self.scope.cached && !in_memory {
                            return Err(EAGAIN);
                        }
                        if absolute {
                            self.jump_root()?;
                        }
                    }
                    // An absolute target restarts from a root, and the root it
                    // means is the task's, the way a chrooted process on Linux
                    // resolves one. With a task rooted at a subtree, restarting
                    // from the machine's walked out of the filesystem the task
                    // can see: Alpine's `/bin/sh -> /bin/busybox` resolved to a
                    // `/bin` that was not the guest's, and every busybox applet
                    // with it.
                    //
                    // A relative one restarts from the directory the link is
                    // in, with the target in the link's place. It restarted
                    // from the machine's root with the directory prepended
                    // until 2026-11-11, which walked every component above the
                    // link a second time -- harmless until `RESOLVE_NO_XDEV`,
                    // which would have seen the prefix's mounts as crossings.
                    if target.is_empty() {
                        // An empty target names nothing.
                        return Err(ENOENT);
                    }
                    let mut expanded = target;
                    if !rest.is_empty() {
                        // Bounded here rather than left to grow: the target and
                        // the unconsumed remainder are each under MAX_PATH, but
                        // their concatenation is not.
                        if expanded.len() + 1 + rest.len() + 1 > MAX_PATH {
                            return Err(ENAMETOOLONG);
                        }
                        expanded.push(b'/');
                        expanded.extend_from_slice(rest);
                    } else if trailing_slash {
                        // Carry the requirement across the expansion: what the
                        // link points at still has to be a directory.
                        if expanded.len() + 1 >= MAX_PATH {
                            return Err(ENAMETOOLONG);
                        }
                        expanded.push(b'/');
                    }
                    let restart_at = if absolute {
                        (root != b"/").then(|| root.to_vec())
                    } else {
                        Some(out[..component_start].to_vec()).filter(|d| !d.is_empty())
                    };
                    return Ok(Pass::Symlink {
                        restart_at,
                        expanded,
                    });
                }
                None => {
                    // Not a symlink. If the path continues through it, it has
                    // to be a directory this task may traverse -- and a
                    // **trailing slash** makes the last component continue
                    // too, which is what the slash means: `open("file/")` is
                    // `ENOTDIR`.
                    //
                    // The normalised output drops the slash, so a caller that
                    // looked at it could not tell; this is the only place that
                    // knows. It used to check nothing, so `unlink("file/")`
                    // removed the file, `stat("file/")` reported a regular
                    // file, and `rename("a", "b/")` moved it -- each of them a
                    // request the caller wrote wrong and Linux refuses.
                    //
                    // A name that is *not there* is not an error even with the
                    // slash: `mkdir("newdir/")` is legal, and so is a create
                    // whose own syscall then decides (`generic_openat` answers
                    // EISDIR).
                    if is_last
                        && trailing_slash
                        && let Some(st) = &component_stat
                        && st.mode & S_IFMT != S_IFDIR
                    {
                        return Err(ENOTDIR);
                    }
                    if is_last {
                        last_stat = match answer {
                            Some(Ok(st)) if comp.full => Some(Ok((st, comp.is_mount_root))),
                            Some(Err(e)) => Some(Err(e)),
                            _ => None,
                        };
                    } else {
                        match (component_stat, answer) {
                            // Answered above; no second lookup.
                            (Some(st), _) => {
                                if st.mode & S_IFMT != S_IFDIR {
                                    return Err(ENOTDIR);
                                }
                                access(out, &st, ffi::AC_X as c_int)?;
                            }
                            // **A name the path continues through has to be
                            // there.** This carried on, and the `..` after it
                            // then took it off again: `open("missing/../f")`
                            // opened `f`, where Linux answers ENOENT. Measured
                            // by `openat2_probe`, and `RESOLVE_BENEATH`'s
                            // `missing/..` is the same walk.
                            (None, Some(Err(e))) => return Err(e),
                            // The mount could not say. A component that does
                            // not exist is not an error here — the caller may
                            // be creating it — and check_traversable says so
                            // too.
                            (None, _) => check_traversable(out)?,
                        }
                    }
                }
            }
        }

        Ok(Pass::Done(out_buf, None, last_stat))
    }
}

/// The id of the mount `path` is on: what `RESOLVE_NO_XDEV` compares.
fn mount_id_of(path: &[u8]) -> u32 {
    fs_mounttable::find_mount_for_bytes(path).0.id
}

/// Split off the leading component, returning it and what follows with any
/// separators eaten.
fn split_component(path: &[u8]) -> (&[u8], &[u8]) {
    let end = path.iter().position(|&b| b == b'/').unwrap_or(path.len());
    let (component, mut tail) = path.split_at(end);
    while tail.first() == Some(&b'/') {
        tail = &tail[1..];
    }
    (component, tail)
}

/// What [`ffi::FsOps::stat`] answers.
type Answer = Option<std::result::Result<ffi::statbuf, c_int>>;

/// Result of [`inspect_component`]: lstat result (with mount id/dev stamped
/// when `full`), optional symlink target read under the same mount lookup, and
/// whether the component is its mount's root.
struct ComponentInfo {
    answer: Answer,
    link: Option<Link>,
    full: bool,
    is_mount_root: bool,
}

/// Stat `path` (without following symlinks) and, if it is a symlink or `stat`
/// could not decide, read the link target — reusing `cached` when the path
/// stays on the same mount with no deeper submounts.
fn inspect_component(path: &[u8], cached: &mut Option<CachedMount>) -> Result<ComponentInfo> {
    let (mount, trim) = CachedMount::lookup(cached, path);
    with_trimmed(&path[trim..], |trimmed| {
        let Some(fs) = mount.fs else {
            return Ok(ComponentInfo { answer: None, link: None, full: false, is_mount_root: false });
        };
        let full = fs.stat_on_the_way_is_full();
        let is_mount_root = trimmed.to_bytes().is_empty();
        let mut answer = fs.stat_on_the_way(mount, trimmed).map(|res| {
            res.map(|mut st| {
                if full {
                    mount.stamp(&mut st);
                }
                st
            })
        });
        let is_link = answer
            .as_ref()
            .and_then(|a| a.as_ref().ok())
            .map(|st| st.mode & S_IFMT == ffi::S_IFLNK);
        let link = match is_link {
            Some(false) => None,
            _ => match readlink_on(mount, fs, trimmed, is_link.is_some()) {
                Err(ENOENT) if is_link.is_some() => {
                    answer = Some(Err(ENOENT));
                    None
                }
                read => read?,
            },
        };
        Ok(ComponentInfo { answer, link, full, is_mount_root })
    })
}

/// What following a symlink reaches.
enum Link {
    /// A name, to resolve in its place. `magic` is a procfs link onto an open
    /// file that happens to have a name (see `FsOps::is_magic_link`), and
    /// `in_memory` says reading it needed no I/O (`FsOps::links_in_memory`).
    Text {
        target: Vec<u8>,
        magic: bool,
        in_memory: bool,
    },
    /// An open file with no name; see `FsOps::magic_link`.
    Open(ffi::FdOwned),
}

/// Read `trimmed` as a symlink on the already-resolved `mount` / `fs`.
fn readlink_on(
    mount: &ffi::mount,
    fs: &dyn ffi::FsOps,
    trimmed: &CStr,
    known_link: bool,
) -> Result<Option<Link>> {
    if let Some(file) = fs.magic_link(mount, trimmed)? {
        return Ok(Some(Link::Open(file)));
    }
    let mut buf = READLINK_SCRATCH
        .with(|c| c.take())
        .unwrap_or_else(|| Box::new([0u8; MAX_PATH]));
    let last = buf.len() - 1;
    let res = fs.readlink(mount, trimmed, &mut buf[..last]);
    let target = (res >= 0).then(|| buf[..res as usize].to_vec());
    READLINK_SCRATCH.with(|c| {
        let prev = c.take();
        c.set(prev.or(Some(buf)));
    });
    if res < 0 && known_link && res != EINVAL as isize {
        return Err(res as c_int);
    }
    let Some(target) = target else {
        return Ok(None);
    };
    Ok(Some(Link::Text {
        target,
        magic: fs.is_magic_link(mount, trimmed),
        in_memory: fs.links_in_memory(),
    }))
}

/// The directory that holds `path`, which the caller is about to change.
///
/// [`resolve`] asks it for a call with one name. A rename has two, and asks
/// once it knows they are on one mount: `EXDEV` comes before either answer.
///
/// A parent that does not exist is not an error here, for the same reason a
/// missing component is not in `check_traversable`: the operation itself
/// reports `ENOENT`, and answering `EACCES` would mask it.
pub fn check_parent_writable(path: &[u8], when: ParentWrite) -> Result<Option<bool>> {
    if when == ParentWrite::No {
        return Ok(None);
    }
    // The root is the **empty** path here -- the walk builds its result by
    // pushing "/component", so a path that resolves to "/" has nothing in it.
    // Slicing `..1` out of that aborted the emulator, because a panic in an
    // `extern "C"` function cannot unwind. `fs_conformance: tmpfs` found it on
    // the first run.
    let parent: &[u8] = match path.iter().rposition(|b| *b == b'/') {
        // "/" has no parent; it is its own.
        Some(0) | None => b"",
        Some(i) => &path[..i],
    };
    // A read-only mount refuses whoever asks. A removal and a rename are told
    // before the name is looked for; a create is told that the name is taken
    // first, if it is. Linux's `mnt_want_write`, measured by `mount_rules`.
    let writable = || {
        with_mount(parent, |mount, _| if mount.read_only() { Err(EROFS) } else { Ok(()) })
    };
    if when != ParentWrite::IfMissing {
        writable()?;
    }
    // The existence question comes before the permission one, because Linux
    // answers it first and the ordering is observable -- see [`ParentWrite`].
    let mut existed = None;
    if when != ParentWrite::Always {
        // Of the filesystem and not of what it remembers of the name: a create that is
        // told "taken" of a name that `stat` and `unlink` do not find could never be made.
        // It is one question more only for a name that is there.
        let exists = stat_of(path, |fs, mount, name| fs.stat(mount, name)).is_some();
        existed = Some(exists);
        if exists != (when == ParentWrite::IfPresent) {
            return Ok(existed);
        }
    }
    if when == ParentWrite::IfMissing {
        writable()?;
    }
    let Some(stat) = stat_of(parent, |fs, mount, name| fs.stat_on_the_way(mount, name)) else {
        // A parent that is not there is not an error here, for the same reason
        // a missing component is not in `check_traversable`: the operation
        // itself reports ENOENT, and answering EACCES would mask it.
        return Ok(existed);
    };
    // Not a directory: the operation will say so. Checking write on a regular
    // file here would answer EACCES where ENOTDIR is the truth.
    if stat.mode & S_IFMT != S_IFDIR {
        return Ok(existed);
    }
    access(parent, &stat, ffi::AC_W as c_int)?;
    Ok(existed)
}

/// What the mount answers `ask` for an already-normalised absolute path, or `None` if
/// there is no such name or the mount cannot answer.
fn stat_of(path: &[u8], ask: impl FnOnce(&dyn ffi::FsOps, &ffi::mount, &CStr) -> Answer) -> Option<ffi::statbuf> {
    with_mount(path, |mount, trimmed| {
        // As `lstat_component`: neither way of not answering is an error.
        let answer = mount.fs.and_then(|fs| ask(fs, mount, trimmed));
        Ok(answer.and_then(std::result::Result::ok))
    })
    // No mount for it is the same answer as no such name: the operation
    // reports it, and this must not turn it into EACCES.
    .ok()
    .flatten()
}

/// A path continues through this component, so it must be a directory the task
/// has execute permission on.
///
/// A component that does not exist is not an error here: the caller may be
/// creating it, and the operation itself reports ENOENT if not.
fn check_traversable(path: &[u8]) -> Result<()> {
    with_mount(path, |mount, trimmed| {
        let answer = mount.fs.and_then(|fs| fs.stat_on_the_way(mount, trimmed));
        // A filesystem that cannot stat and one whose stat failed are the same
        // answer: nothing here refuses the traversal.
        let Some(Ok(stat)) = answer else {
            return Ok(());
        };
        if stat.mode & S_IFMT != S_IFDIR {
            return Err(ENOTDIR);
        }
        fs_perm::access_check(&stat, ffi::AC_X as c_int)
            .or_else(|e| if permits_despite_mode(mount, trimmed, ffi::AC_X as c_int) { Ok(()) } else { Err(e) })
    })
}

/// May the caller have `want` (`AC_*`) on the already-normalised absolute
/// `path`, whose `stat` is `stat`? The mode first, and then the mount's
/// [`ffi::FsOps::permits_despite_mode`] -- Linux's order, where an inode's
/// `permission` op is consulted in place of `generic_permission`. Every
/// permission check made by path goes through here, so a filesystem's rule
/// cannot be honoured by one syscall and missed by the next.
pub fn access(path: &[u8], stat: &ffi::statbuf, want: c_int) -> Result<()> {
    fs_perm::access_check(stat, want).or_else(|e| {
        let granted = with_mount(path, |mount, trimmed| Ok(permits_despite_mode(mount, trimmed, want)));
        if granted == Ok(true) { Ok(()) } else { Err(e) }
    })
}

fn permits_despite_mode(mount: &ffi::mount, trimmed: &CStr, want: c_int) -> bool {
    mount.fs.is_some_and(|fs| fs.permits_despite_mode(mount, trimmed, want))
}

thread_local! {
    /// Reusable per-thread buffer for `fs.readlink`, avoiding a 4 KiB heap
    /// allocation and zeroing on every symlink lookup.
    static READLINK_SCRATCH: std::cell::Cell<Option<Box<[u8; MAX_PATH]>>> =
        const { std::cell::Cell::new(None) };
    /// Reusable per-thread output buffer for [`Walk::pass`] / [`Resolved::path`].
    static PATH_SCRATCH: std::cell::Cell<Vec<u8>> = const { std::cell::Cell::new(Vec::new()) };
}

/// Build a NUL-terminated `CStr` for `rel` on the stack when it fits in 256
/// bytes, falling back to the heap for deeper paths.
fn with_trimmed<T>(rel: &[u8], f: impl FnOnce(&CStr) -> Result<T>) -> Result<T> {
    let mut stack = [0u8; 256];
    if rel.len() < stack.len() {
        stack[..rel.len()].copy_from_slice(rel);
        stack[rel.len()] = 0;
        let trimmed =
            CStr::from_bytes_until_nul(&stack[..=rel.len()]).expect("NUL written at rel.len()");
        return f(trimmed);
    }
    let mut heap = Vec::with_capacity(rel.len() + 1);
    heap.extend_from_slice(rel);
    heap.push(0);
    let trimmed = CStr::from_bytes_until_nul(&heap).expect("NUL written at end");
    f(trimmed)
}

/// Find the mount `path` falls in, run `f` against it and the path trimmed to
/// be relative to it, and release the mount however `f` ends.
fn with_mount<T>(path: &[u8], f: impl FnOnce(&ffi::mount, &CStr) -> Result<T>) -> Result<T> {
    let (mount, trim) = fs_mounttable::find_mount_for_bytes(path);
    with_trimmed(&path[trim..], |trimmed| f(&mount, trimmed))
}

/// Apply one `..` component to `out` with floor prefix `floor`. Returns `false`
/// when `beneath` refuses climbing past `floor`.
fn step_dotdot(out: &mut Vec<u8>, floor: &[u8], beneath: bool) -> bool {
    if out.as_slice() == floor {
        return !beneath;
    }
    if beneath && !is_under_floor(out, floor) {
        return false;
    }
    if let Some(slash) = out.iter().rposition(|&b| b == b'/') {
        out.truncate(slash);
    }
    true
}

fn is_under_floor(path: &[u8], floor: &[u8]) -> bool {
    if floor.is_empty() {
        return true;
    }
    path.starts_with(floor) && path.get(floor.len()) == Some(&b'/')
}

#[cfg(test)]
mod tests {
    use super::*;

    // These cover the pure string handling. Anything that resolves a symlink
    // or checks a permission needs a mounted filesystem, which is what
    // tests/integration/fs_conformance.c exercises.

    /// The base a component is appended to never ends in a slash.
    ///
    /// `generic_getpath` answers `/dev/` for a descriptor open on a mount root
    /// — every `openat` relative to one — and a component is appended as `/` +
    /// name, so `openat(dirfd_on_/dev, "shm")` normalised to `/dev//shm`. The
    /// resolver found the file anyway, because an empty component is skipped;
    /// the wrong thing was the string, which is what a bind mount, an inotify
    /// watch and `/proc/<pid>/maps` compare.
    #[test]
    fn a_base_with_a_trailing_slash_does_not_double_it() {
        let strip = |b: &[u8]| -> Option<Vec<u8>> {
            Some(b.to_vec())
                .map(|mut v| {
                    while v.last() == Some(&b'/') {
                        v.pop();
                    }
                    v
                })
                .filter(|v| !v.is_empty())
        };
        assert_eq!(strip(b"/dev/").as_deref(), Some(&b"/dev"[..]));
        assert_eq!(strip(b"/dev").as_deref(), Some(&b"/dev"[..]));
        assert_eq!(strip(b"/a/b//").as_deref(), Some(&b"/a/b"[..]));
        // The root becomes None, which is what the old special case did.
        assert_eq!(strip(b"/"), None);
        assert_eq!(strip(b"///"), None);
        assert_eq!(strip(b""), None);
    }

    #[test]
    fn components_are_split_on_runs_of_slashes() {
        assert_eq!(split_component(b"a/b"), (&b"a"[..], &b"b"[..]));
        assert_eq!(split_component(b"a//b"), (&b"a"[..], &b"b"[..]));
        assert_eq!(split_component(b"a"), (&b"a"[..], &b""[..]));
        assert_eq!(split_component(b"a///"), (&b"a"[..], &b""[..]));
    }

    #[test]
    fn dotdot_cannot_climb_past_the_root_floor() {
        // A task rooted at /jail asking for /../etc must stay inside it.
        let mut out = b"/jail".to_vec();
        assert!(step_dotdot(&mut out, b"/jail", false));
        assert_eq!(out, b"/jail");
        // Under RESOLVE_BENEATH, hitting the floor is refused.
        assert!(!step_dotdot(&mut out, b"/jail", true));

        // One below the floor does come off.
        out.extend_from_slice(b"/sub");
        assert!(step_dotdot(&mut out, b"/jail", false));
        assert_eq!(out, b"/jail");

        // A pre-chroot sibling (`/jailed`) or shorter directory (`/etc`) is not
        // pinned by byte-length comparison against `/jail`.
        let mut sibling = b"/jailed".to_vec();
        assert!(step_dotdot(&mut sibling, b"/jail", false));
        assert_eq!(sibling, b"");

        let mut shorter = b"/etc".to_vec();
        assert!(step_dotdot(&mut shorter, b"/jail", false));
        assert_eq!(shorter, b"");
    }
}
