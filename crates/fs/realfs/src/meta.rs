//! Fd-safe guest ownership and permission metadata for `realfs`.
//!
//! On macOS and iOS sandboxes, `realfs` runs as an unprivileged host user, so
//! host `chown` and `chmod` with set-id or sticky bits fail with `EPERM`, and
//! host `0000`/`0400`/`0200` modes would block `CAP_DAC_OVERRIDE` or xattr I/O.
//!
//! This module keeps two invariants on `Realfs` mounts:
//! 1. Every file or directory created or modified through `realfs` keeps owner
//!    read/write (files, FIFOs, sockets: `| 0o600`) or read/write/search (dirs:
//!    `| 0o700`) on the host and strips host `0o7000`, so descriptors can always
//!    be opened without temporary chmod-and-restore dances.
//! 2. Guest `uid`, `gid`, and exact 12-bit `mode` (`0o7777`) are stored in the
//!    `com.flul.meta` host xattr strictly via open descriptors (`fgetxattr`,
//!    `fsetxattr`, `fremovexattr`, `fchmod`, never path-based `chmod` following
//!    symlinks). Intermediate directory components are walked with
//!    `O_SEARCH | O_DIRECTORY | O_NOFOLLOW` so a racing symlink in a parent
//!    component can never escape the mount while search-only (`0111`/`0311`)
//!    parent directories still work; final components use `O_SYMLINK` to
//!    preserve dangling-symlink ownership support. `S_IFSOCK` and `S_IFIFO`
//!    nodes use `XATTR_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW` against the safely
//!    resolved parent directory so `stat`/`chmod`/`chown` never open a FIFO
//!    read end or wake a blocked writer.
//!
//! When a file carries no `com.flul.meta` xattr (such as an unpacked rootfs
//! tree), the host process's own `euid`/`egid` maps to guest `0:0` (root), so
//! the common case stays zero-xattr and keeps APFS's `EF_NO_XATTRS` fast path.

use std::ffi::{CStr, CString};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::{Mutex, MutexGuard, OnceLock, RwLock, RwLockReadGuard, RwLockWriteGuard};

use rustix::fs::{self as host_fs, AtFlags, Mode, OFlags, XattrFlags};

use crate::errno::{Result, rx};
use crate::{at_path, ffi, xattr};

pub(crate) const REALFS_MAGIC: u32 = 0x7265616c;
pub(crate) const META_XATTR: &CStr = c"com.flul.meta";
pub(crate) const META_PREFIX: &[u8] = b"com.flul.";
pub(crate) const UNSET: u32 = u32::MAX;

const SPECIAL_MASK: u32 = 0o7000;
const RWX_MASK: u32 = 0o0777;
const PERM_MASK: u32 = 0o7777;
const S_ISGID: u32 = 0o2000;

/// Coordinates path-based metadata updates on non-openable nodes (`S_IFIFO`
/// and `S_IFSOCK`) against directory-entry mutations (`realfs_rename`,
/// `realfs_unlink`, `realfs_rmdir`).
///
/// Renames, unlinks, and rmdirs take the shared read lock so normal directory
/// mutations run concurrently without contention, while non-open metadata
/// writes take the exclusive write lock so no concurrent guest thread can
/// replace the directory entry between `statat` and `chmodat`/`setxattr`.
///
/// Lock ordering: `NAMESPACE_LOCK` -> `INODE_LOCKS` -> `util_fchdir::Chdir`.
static NAMESPACE_LOCK: RwLock<()> = RwLock::new(());

pub(crate) fn namespace_read_lock() -> RwLockReadGuard<'static, ()> {
    NAMESPACE_LOCK.read().unwrap_or_else(|e| e.into_inner())
}

pub(crate) fn namespace_write_lock() -> RwLockWriteGuard<'static, ()> {
    NAMESPACE_LOCK.write().unwrap_or_else(|e| e.into_inner())
}

/// Striped per-inode mutex table serializing concurrent read-modify-write
/// updates to `com.flul.meta` (e.g. racing `fchown(uid, -1)` + `fchown(-1, gid)`
/// through separate descriptors or hardlinks). Always a leaf lock with respect
/// to kernel locks; at most one stripe is ever held at a time.
const INODE_LOCK_STRIPES: usize = 64;
static INODE_LOCKS: [Mutex<()>; INODE_LOCK_STRIPES] =
    [const { Mutex::new(()) }; INODE_LOCK_STRIPES];

fn lock_inode(dev: u64, ino: u64) -> MutexGuard<'static, ()> {
    let idx = (dev.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ ino) as usize % INODE_LOCK_STRIPES;
    INODE_LOCKS[idx].lock().unwrap_or_else(|e| e.into_inner())
}

/// Whether `mount` is a passthrough `Realfs` mount (as opposed to `Fakefs`
/// borrowing `realfs` helpers for its backing files).
pub(crate) fn is_realfs_mount(mount: &ffi::mount) -> bool {
    mount.fs.is_some_and(|fs| fs.magic() == REALFS_MAGIC)
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct GuestMeta {
    pub uid: u32,
    pub gid: u32,
    /// Set-id and sticky bits (`0o7000`), kept in bytes `8..12` for wire
    /// compatibility with 12-byte `com.flul.meta` records written by `fl_tty`.
    pub special_bits: u32,
    /// Exact guest 12-bit permission mode (`0o7777`), or `UNSET` to derive rwx
    /// from the host's `st_mode` plus `special_bits`.
    pub full_mode: u32,
}

impl Default for GuestMeta {
    fn default() -> Self {
        Self {
            uid: UNSET,
            gid: UNSET,
            special_bits: UNSET,
            full_mode: UNSET,
        }
    }
}

impl GuestMeta {
    pub(crate) fn encode(self) -> [u8; 16] {
        let mut buf = [0u8; 16];
        buf[0..4].copy_from_slice(&self.uid.to_le_bytes());
        buf[4..8].copy_from_slice(&self.gid.to_le_bytes());
        buf[8..12].copy_from_slice(&self.special_bits.to_le_bytes());
        buf[12..16].copy_from_slice(&self.full_mode.to_le_bytes());
        buf
    }

    pub(crate) fn decode(buf: &[u8]) -> Option<Self> {
        match buf.len() {
            12 => Some(Self {
                uid: u32::from_le_bytes(buf[0..4].try_into().ok()?),
                gid: u32::from_le_bytes(buf[4..8].try_into().ok()?),
                special_bits: u32::from_le_bytes(buf[8..12].try_into().ok()?),
                full_mode: UNSET,
            }),
            16 => Some(Self {
                uid: u32::from_le_bytes(buf[0..4].try_into().ok()?),
                gid: u32::from_le_bytes(buf[4..8].try_into().ok()?),
                special_bits: u32::from_le_bytes(buf[8..12].try_into().ok()?),
                full_mode: u32::from_le_bytes(buf[12..16].try_into().ok()?),
            }),
            _ => None,
        }
    }

    /// Whether this metadata differs from the file's implicit `(default_uid,
    /// default_gid)` and `host_mode`.
    fn needs_xattr(self, default_uid: u32, default_gid: u32, host_mode: u32) -> bool {
        if self.uid != UNSET && self.uid != default_uid {
            return true;
        }
        if self.gid != UNSET && self.gid != default_gid {
            return true;
        }
        if self.special_bits != UNSET && (self.special_bits & SPECIAL_MASK) != 0 {
            return true;
        }
        if self.full_mode != UNSET && (self.full_mode & PERM_MASK) != (host_mode & PERM_MASK) {
            return true;
        }
        false
    }
}

fn host_process_uid() -> u32 {
    static UID: OnceLock<u32> = OnceLock::new();
    *UID.get_or_init(|| rustix::process::geteuid().as_raw())
}

fn host_process_gid() -> u32 {
    static GID: OnceLock<u32> = OnceLock::new();
    *GID.get_or_init(|| rustix::process::getegid().as_raw())
}

/// Guest `(uid, gid)` implied when `com.flul.meta` omits them (or is absent).
fn default_guest_ids(host_uid: u32, host_gid: u32) -> (u32, u32) {
    let uid = if host_uid == host_process_uid() { 0 } else { host_uid };
    let gid = if host_gid == host_process_gid() { 0 } else { host_gid };
    (uid, gid)
}

/// Whether `EACCES` while opening/reading metadata on a host entry is expected
/// because either the emulator does not own the host entry or its host owner
/// read bit (`0o400`) is absent.
fn host_unreadable_by_process(host_uid: u32, host_mode: u32) -> bool {
    host_uid != host_process_uid() || (host_mode & 0o400) == 0
}

/// Whether a file type must use path-based `XATTR_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW`
/// instead of `open`: sockets cannot be opened on Darwin (`EOPNOTSUPP`), and
/// opening a FIFO read end has observable side effects (waking blocked writers
/// and triggering `EPIPE`/`SIGPIPE` when closed).
fn is_nonopen_fmt(fmt: u32) -> bool {
    fmt == libc::S_IFSOCK as u32 || fmt == libc::S_IFIFO as u32
}

/// Host permission bits for a guest mode: strips `0o7000` (which iOS sandboxes
/// refuse or host writes clear) and preserves owner rw/rwx so the emulator can
/// always access the file and its xattrs without temporary `chmod` calls.
pub(crate) fn host_mode_for(guest_mode: u32, is_dir: bool) -> u32 {
    let min_host = if is_dir { 0o700 } else { 0o600 };
    (guest_mode & RWX_MASK) | min_host
}

/// Effective guest `uid`, `gid`, and 12-bit `mode` derived from a host stat and
/// optional `GuestMeta`.
fn resolved_fields(host_uid: u32, host_gid: u32, host_mode: u32, meta: Option<GuestMeta>) -> (u32, u32, u32) {
    let (mut uid, mut gid) = default_guest_ids(host_uid, host_gid);
    let mut perms = host_mode & PERM_MASK;
    if let Some(m) = meta {
        if m.uid != UNSET {
            uid = m.uid;
        }
        if m.gid != UNSET {
            gid = m.gid;
        }
        if m.full_mode != UNSET {
            perms = m.full_mode & PERM_MASK;
        } else if m.special_bits != UNSET {
            perms = (perms & RWX_MASK) | (m.special_bits & SPECIAL_MASK);
        }
    }
    (uid, gid, perms)
}

/// Overlay guest ownership and permissions onto a converted `statbuf`.
pub(crate) fn apply_to_stat(stat: &mut ffi::statbuf, meta: Option<GuestMeta>) {
    let (uid, gid, perms) = resolved_fields(stat.uid, stat.gid, stat.mode, meta);
    stat.uid = uid;
    stat.gid = gid;
    stat.mode = (stat.mode & (libc::S_IFMT as u32)) | perms;
}

/// Walks every intermediate directory component of `rel` beneath `root` using
/// `O_SEARCH | O_DIRECTORY | O_NOFOLLOW | O_CLOEXEC`, rejecting symlinks in
/// directory components and `..` traversal while still allowing search-only
/// (`0111`/`0311`) parent directories. Returns `(Some(parent_fd), leaf)` when
/// `rel` has directory components, or `(None, leaf)` when `leaf` sits directly
/// in `root` (zero extra syscalls).
pub(crate) fn resolve_parent_nofollow(
    root: BorrowedFd<'_>,
    rel: &CStr,
) -> Result<(Option<OwnedFd>, CString)> {
    let mut comps = Vec::new();
    for seg in rel.to_bytes().split(|&b| b == b'/') {
        if seg.is_empty() || seg == b"." {
            continue;
        }
        if seg == b".." {
            return Err(crate::errno::ELOOP);
        }
        comps.push(seg);
    }
    let Some((&leaf_bytes, parents)) = comps.split_last() else {
        return Ok((None, CString::new(".").map_err(|_| crate::errno::EINVAL)?));
    };
    let leaf = CString::new(leaf_bytes).map_err(|_| crate::errno::EINVAL)?;
    if parents.is_empty() {
        return Ok((None, leaf));
    }
    // `O_SEARCH` (`O_EXEC | O_DIRECTORY` on Darwin, macOS 10.10+ / iOS 8+)
    // requires only search permission on intermediate directories.
    let dir_flags = OFlags::from_bits_retain(libc::O_SEARCH as _)
        | OFlags::DIRECTORY
        | OFlags::NOFOLLOW
        | OFlags::CLOEXEC;
    let mut cur: Option<OwnedFd> = None;
    for &seg in parents {
        let seg_c = CString::new(seg).map_err(|_| crate::errno::EINVAL)?;
        let base = cur.as_ref().map_or(root, |fd| fd.as_fd());
        let next = rx(host_fs::openat(base, seg_c.as_c_str(), dir_flags, Mode::empty()))?;
        cur = Some(next);
    }
    Ok((cur, leaf))
}

pub(crate) fn parent_fd<'a>(
    root: BorrowedFd<'a>,
    owned: &'a Option<OwnedFd>,
) -> BorrowedFd<'a> {
    owned.as_ref().map_or(root, |fd| fd.as_fd())
}

/// Opens a non-following, non-blocking descriptor for a single path component
/// `leaf` inside `parent`. Works for regular files, directories, and symlinks
/// (including dangling ones). Fails with `EOPNOTSUPP` on sockets; callers must
/// avoid calling this on FIFOs when opening a read end would disturb writers.
fn open_leaf_meta_fd(parent: BorrowedFd<'_>, leaf: &CStr) -> Result<OwnedFd> {
    let flags = OFlags::RDONLY
        | OFlags::NONBLOCK
        | OFlags::NOCTTY
        | OFlags::CLOEXEC
        | OFlags::from_bits_retain(libc::O_SYMLINK as _);
    rx(host_fs::openat(parent, leaf, flags, Mode::empty()))
}

/// Opens a non-following, non-blocking descriptor at `rel` beneath `root`,
/// rejecting symlinks in any intermediate directory component.
pub(crate) fn open_meta_fd(root: BorrowedFd<'_>, rel: &CStr) -> Result<OwnedFd> {
    let (owned_parent, leaf) = resolve_parent_nofollow(root, rel)?;
    open_leaf_meta_fd(parent_fd(root, &owned_parent), leaf.as_c_str())
}

/// Reads `com.flul.meta` from an open descriptor.
/// Returns `Ok(None)` only when the attribute is absent or xattrs are
/// unsupported; propagates host read errors and returns `Err(EIO)` on
/// malformed/oversized records.
pub(crate) fn read_fd(fd: BorrowedFd<'_>) -> Result<Option<GuestMeta>> {
    let mut buf = [0u8; 16];
    match host_fs::fgetxattr(fd, META_XATTR, &mut buf) {
        Ok(n) => GuestMeta::decode(&buf[..n]).map(Some).ok_or(crate::errno::EIO),
        Err(rustix::io::Errno::NOATTR) | Err(rustix::io::Errno::NOTSUP) => Ok(None),
        Err(rustix::io::Errno::RANGE) => Err(crate::errno::EIO),
        Err(e) => rx(Err(e)),
    }
}

/// Variant of [`read_fd`] for `fstat`: if `fgetxattr` returns `EACCES` on a
/// host entry that the emulator does not own or that lacks host owner-read
/// permission (e.g. an unpacked `0200` file opened `O_WRONLY`), treats metadata
/// as absent rather than failing `fstat`; all other errors and malformed
/// records still propagate.
pub(crate) fn read_fd_for_stat(
    fd: BorrowedFd<'_>,
    host_uid: u32,
    host_mode: u32,
) -> Result<Option<GuestMeta>> {
    match read_fd(fd) {
        Err(e) if e == crate::errno::EACCES && host_unreadable_by_process(host_uid, host_mode) => {
            Ok(None)
        }
        other => other,
    }
}

/// Writes or removes `com.flul.meta` on `fd`. Returns `Ok(true)` if an xattr
/// mutation occurred on the inode, or `Ok(false)` if it was a no-op removal.
fn write_fd(
    fd: BorrowedFd<'_>,
    meta: GuestMeta,
    default_uid: u32,
    default_gid: u32,
    host_mode: u32,
) -> Result<bool> {
    if !meta.needs_xattr(default_uid, default_gid, host_mode) {
        return match host_fs::fremovexattr(fd, META_XATTR) {
            Ok(()) => Ok(true),
            Err(rustix::io::Errno::NOATTR) | Err(rustix::io::Errno::NOTSUP) => Ok(false),
            Err(e) => rx(Err(e)),
        };
    }
    let encoded = meta.encode();
    rx(host_fs::fsetxattr(fd, META_XATTR, &encoded, XattrFlags::empty()))?;
    Ok(true)
}

/// Reads host `stat` and `com.flul.meta` for the **same inode** at `path`
/// without following symlinks (and rejecting symlinks in intermediate
/// directory components). Uses an inode-verified `EF_NO_XATTRS` fast path when
/// possible; reads `S_IFSOCK` and `S_IFIFO` via `XATTR_NOFOLLOW` + inode
/// recheck (never opening a FIFO read end); and otherwise reads both `fstat`
/// and `fgetxattr` from a single open descriptor.
pub(crate) fn stat_with_meta(
    root: BorrowedFd<'_>,
    path: &CStr,
) -> Result<(rustix::fs::Stat, Option<GuestMeta>)> {
    let (owned_parent, leaf) = resolve_parent_nofollow(root, at_path(path))?;
    let parent = parent_fd(root, &owned_parent);
    let leaf_c = leaf.as_c_str();

    for attempt in 0..4 {
        let host_st = rx(host_fs::statat(parent, leaf_c, AtFlags::SYMLINK_NOFOLLOW))?;
        if xattr::has_none_for_ino(parent, leaf_c, false, host_st.st_ino) {
            return Ok((host_st, None));
        }
        let fmt = host_st.st_mode as u32 & (libc::S_IFMT as u32);
        if is_nonopen_fmt(fmt) {
            let meta = match read_path_xattr_at(parent, leaf_c) {
                Ok(m) => m,
                Err(e)
                    if e == crate::errno::EACCES
                        && host_unreadable_by_process(host_st.st_uid, host_st.st_mode as u32) =>
                {
                    None
                }
                Err(e) if e == crate::errno::ENOENT && attempt < 3 => continue,
                Err(e) => return Err(e),
            };
            let after = match rx(host_fs::statat(parent, leaf_c, AtFlags::SYMLINK_NOFOLLOW)) {
                Ok(s) => s,
                Err(e) if e == crate::errno::ENOENT && attempt < 3 => continue,
                Err(e) => return Err(e),
            };
            if after.st_ino == host_st.st_ino && after.st_dev == host_st.st_dev {
                return Ok((host_st, meta));
            }
            continue;
        }
        match open_leaf_meta_fd(parent, leaf_c) {
            Ok(fd) => {
                let fd_st = rx(host_fs::fstat(fd.as_fd()))?;
                let meta = read_fd_for_stat(fd.as_fd(), fd_st.st_uid, fd_st.st_mode as u32)?;
                return Ok((fd_st, meta));
            }
            Err(e)
                if e == crate::errno::EACCES
                    && host_unreadable_by_process(host_st.st_uid, host_st.st_mode as u32) =>
            {
                return Ok((host_st, None));
            }
            Err(e) if e == crate::errno::ENOENT && attempt < 3 => continue,
            Err(e) => return Err(e),
        }
    }
    let host_st = rx(host_fs::statat(parent, leaf_c, AtFlags::SYMLINK_NOFOLLOW))?;
    Ok((host_st, None))
}

fn read_path_xattr_at(parent: BorrowedFd<'_>, leaf: &CStr) -> Result<Option<GuestMeta>> {
    let _at = util_fchdir::Chdir::to(parent).map_err(crate::errno::io_err)?;
    let mut buf = [0u8; 16];
    // SAFETY: `leaf` is NUL-terminated and `buf` is valid for 16 bytes;
    // `XATTR_NOFOLLOW` never follows symlinks.
    let n = unsafe {
        libc::getxattr(
            leaf.as_ptr(),
            META_XATTR.as_ptr(),
            buf.as_mut_ptr().cast(),
            buf.len(),
            0,
            libc::XATTR_NOFOLLOW,
        )
    };
    if n < 0 {
        let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
        if e == libc::ENOATTR || e == libc::ENOTSUP {
            return Ok(None);
        }
        if e == libc::ERANGE {
            return Err(crate::errno::EIO);
        }
        return Err(kernel_errno::raised(e));
    }
    GuestMeta::decode(&buf[..n as usize]).map(Some).ok_or(crate::errno::EIO)
}

fn write_path_xattr_at(
    parent: BorrowedFd<'_>,
    leaf: &CStr,
    meta: GuestMeta,
    default_uid: u32,
    default_gid: u32,
    host_mode: u32,
) -> Result<bool> {
    let _at = util_fchdir::Chdir::to(parent).map_err(crate::errno::io_err)?;
    if !meta.needs_xattr(default_uid, default_gid, host_mode) {
        // SAFETY: `leaf` and `META_XATTR` are NUL-terminated; `XATTR_NOFOLLOW` never follows symlinks.
        let rc = unsafe { libc::removexattr(leaf.as_ptr(), META_XATTR.as_ptr(), libc::XATTR_NOFOLLOW) };
        if rc < 0 {
            let e = std::io::Error::last_os_error().raw_os_error().unwrap_or(0);
            if e != libc::ENOATTR && e != libc::ENOTSUP {
                return Err(kernel_errno::raised(e));
            }
            return Ok(false);
        }
        return Ok(true);
    }
    let encoded = meta.encode();
    // SAFETY: pointers and lengths are valid; `XATTR_NOFOLLOW` never follows symlinks.
    let rc = unsafe {
        libc::setxattr(
            leaf.as_ptr(),
            META_XATTR.as_ptr(),
            encoded.as_ptr().cast(),
            encoded.len(),
            0,
            libc::XATTR_NOFOLLOW,
        )
    };
    if rc < 0 {
        return Err(kernel_errno::errno_map());
    }
    Ok(true)
}

/// Computes guest `(uid, gid, guest_mode)` for a newly created entry at `path`,
/// applying Linux's parent-directory `S_ISGID` inheritance rule and stripping
/// `S_ISGID` on non-directories when the caller is neither in `gid` nor holds
/// `CAP_FSETID` (CVE-2018-13405).
pub(crate) fn creation_attrs(
    root: BorrowedFd<'_>,
    path: &CStr,
    requested_mode: u32,
    is_dir: bool,
) -> (u32, u32, u32) {
    let rel = at_path(path).to_bytes();
    let parent_bytes = match rel.iter().rposition(|&b| b == b'/') {
        Some(0) | None => b"." as &[u8],
        Some(idx) => &rel[..idx],
    };
    creation_attrs_in_parent(root, parent_bytes, requested_mode, is_dir)
}

/// Same as [`creation_attrs`], when the caller already holds the parent
/// directory path directly (e.g. `O_TMPFILE`).
pub(crate) fn creation_attrs_in_dir(
    root: BorrowedFd<'_>,
    dir: &CStr,
    requested_mode: u32,
    is_dir: bool,
) -> (u32, u32, u32) {
    creation_attrs_in_parent(root, at_path(dir).to_bytes(), requested_mode, is_dir)
}

fn creation_attrs_in_parent(
    root: BorrowedFd<'_>,
    parent_bytes: &[u8],
    requested_mode: u32,
    is_dir: bool,
) -> (u32, u32, u32) {
    let (uid, mut gid) = taskview::current_fsids();
    let mut mode = requested_mode & PERM_MASK;
    if let Some((parent_gid, parent_mode)) = dir_guest_id_mode(root, parent_bytes)
        && parent_mode & S_ISGID != 0
    {
        gid = parent_gid;
        if is_dir {
            mode |= S_ISGID;
        }
    }
    if !is_dir && mode & S_ISGID != 0 {
        mode = taskview::with_current_creds(|c| c.chmod_mode(gid, mode)).unwrap_or(mode);
    }
    (uid, gid, mode)
}

fn dir_guest_id_mode(root: BorrowedFd<'_>, dir_bytes: &[u8]) -> Option<(u32, u32)> {
    let dir_c = CString::new(dir_bytes).ok()?;
    let (st, meta) = stat_with_meta(root, dir_c.as_c_str()).ok()?;
    if (st.st_mode as u32 & (libc::S_IFMT as u32)) != (libc::S_IFDIR as u32) {
        return None;
    }
    let (_uid, gid, perms) = resolved_fields(st.st_uid, st.st_gid, st.st_mode as u32, meta);
    Some((gid, perms))
}

fn meta_for_fields(
    uid: u32,
    gid: u32,
    guest_mode: u32,
    default_uid: u32,
    default_gid: u32,
    host_mode: u32,
    store_mode: bool,
) -> GuestMeta {
    let guest_perms = guest_mode & PERM_MASK;
    let special_bits = if store_mode && (guest_perms & SPECIAL_MASK) != 0 {
        guest_perms & SPECIAL_MASK
    } else {
        UNSET
    };
    let full_mode = if store_mode && guest_perms != (host_mode & PERM_MASK) {
        guest_perms
    } else {
        UNSET
    };
    GuestMeta {
        uid: if uid == default_uid { UNSET } else { uid },
        gid: if gid == default_gid { UNSET } else { gid },
        special_bits,
        full_mode,
    }
}

/// Persists guest ownership/mode on a freshly created open descriptor.
pub(crate) fn init_created_fd(
    fd: BorrowedFd<'_>,
    uid: u32,
    gid: u32,
    guest_mode: u32,
    is_dir: bool,
) -> Result<()> {
    let st = rx(host_fs::fstat(fd))?;
    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let min_host = if is_dir { 0o700 } else { 0o600 };
    let actual_host = if (cur_host & min_host) != min_host || (cur_host & SPECIAL_MASK) != 0 {
        let target = host_mode_for(guest_mode, is_dir);
        rx(host_fs::fchmod(fd, Mode::from_raw_mode(target as libc::mode_t)))?;
        target
    } else {
        cur_host
    };
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, actual_host, true);
    write_fd(fd, meta, def_uid, def_gid, actual_host)?;
    Ok(())
}

/// Persists guest ownership/mode on a newly created path (directory, FIFO, or
/// symlink). Rejects symlinks in parent components and validates
/// `expected_fmt` + inode identity so a concurrent replacement never inherits
/// stale attributes. Uses `XATTR_NOFOLLOW` for FIFOs so no read end is opened.
pub(crate) fn init_created_at(
    root: BorrowedFd<'_>,
    path: &CStr,
    expected_fmt: u32,
    uid: u32,
    gid: u32,
    guest_mode: u32,
) -> Result<()> {
    let is_dir = expected_fmt == libc::S_IFDIR as u32;
    let is_symlink = expected_fmt == libc::S_IFLNK as u32;
    let (owned_parent, leaf) = match resolve_parent_nofollow(root, at_path(path)) {
        Ok(pair) => pair,
        Err(e) if e == crate::errno::ENOENT => return Ok(()),
        Err(e) => return Err(e),
    };
    let parent = parent_fd(root, &owned_parent);
    let leaf_c = leaf.as_c_str();

    let st = match rx(host_fs::statat(parent, leaf_c, AtFlags::SYMLINK_NOFOLLOW)) {
        Ok(st) => st,
        Err(e) if e == crate::errno::ENOENT => return Ok(()),
        Err(e) => return Err(e),
    };
    if (st.st_mode as u32 & (libc::S_IFMT as u32)) != expected_fmt {
        return Ok(());
    }
    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let min_host = if is_dir { 0o700 } else { 0o600 };
    let need_widen = !is_symlink && ((cur_host & min_host) != min_host || (cur_host & SPECIAL_MASK) != 0);
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, cur_host, !is_symlink);
    if !need_widen && !meta.needs_xattr(def_uid, def_gid, cur_host) {
        return Ok(());
    }

    if is_nonopen_fmt(expected_fmt) {
        let _ns = namespace_write_lock();
        let st2 = match rx(host_fs::statat(parent, leaf_c, AtFlags::SYMLINK_NOFOLLOW)) {
            Ok(s) => s,
            Err(e) if e == crate::errno::ENOENT => return Ok(()),
            Err(e) => return Err(e),
        };
        if (st2.st_mode as u32 & (libc::S_IFMT as u32)) != expected_fmt
            || st2.st_ino != st.st_ino
            || st2.st_dev != st.st_dev
        {
            return Ok(());
        }
        let _inode = lock_inode(st2.st_dev as u64, st2.st_ino);
        return init_nonopen_entry_locked(parent, leaf_c, &st2, uid, gid, guest_mode);
    }

    let fd = match open_leaf_meta_fd(parent, leaf_c) {
        Ok(fd) => fd,
        Err(e) if e == crate::errno::ENOENT => return Ok(()),
        Err(e) => return Err(e),
    };
    let fd_st = rx(host_fs::fstat(fd.as_fd()))?;
    if (fd_st.st_mode as u32 & (libc::S_IFMT as u32)) != expected_fmt
        || fd_st.st_ino != st.st_ino
        || fd_st.st_dev != st.st_dev
    {
        return Ok(());
    }
    let (def_uid, def_gid) = default_guest_ids(fd_st.st_uid, fd_st.st_gid);
    let cur_host = fd_st.st_mode as u32 & PERM_MASK;
    let actual_host = if !is_symlink && ((cur_host & min_host) != min_host || (cur_host & SPECIAL_MASK) != 0) {
        let target = host_mode_for(guest_mode, is_dir);
        rx(host_fs::fchmod(fd.as_fd(), Mode::from_raw_mode(target as libc::mode_t)))?;
        target
    } else {
        cur_host
    };
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, actual_host, !is_symlink);
    write_fd(fd.as_fd(), meta, def_uid, def_gid, actual_host)?;
    Ok(())
}

fn init_nonopen_entry_locked(
    parent: BorrowedFd<'_>,
    leaf: &CStr,
    st: &rustix::fs::Stat,
    uid: u32,
    gid: u32,
    guest_mode: u32,
) -> Result<()> {
    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let need_widen = (cur_host & 0o600) != 0o600 || (cur_host & SPECIAL_MASK) != 0;
    let actual_host = if need_widen {
        let target = host_mode_for(guest_mode, false);
        rx(host_fs::chmodat(
            parent,
            leaf,
            Mode::from_raw_mode(target as libc::mode_t),
            AtFlags::SYMLINK_NOFOLLOW,
        ))?;
        target
    } else {
        cur_host
    };
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, actual_host, true);
    if meta.needs_xattr(def_uid, def_gid, actual_host) {
        write_path_xattr_at(parent, leaf, meta, def_uid, def_gid, actual_host)?;
    }
    Ok(())
}

/// Persists guest ownership/mode on a newly staged non-open node (`S_IFIFO` or
/// `S_IFSOCK`) under `parent` while the caller holds [`NAMESPACE_LOCK`] for
/// writing, before the node is atomically published via `renameat_with(NOREPLACE)`.
pub(crate) fn init_staged_nonopen_locked(
    parent: BorrowedFd<'_>,
    leaf: &CStr,
    expected_fmt: u32,
    uid: u32,
    gid: u32,
    guest_mode: u32,
    _ns: &RwLockWriteGuard<'static, ()>,
) -> Result<()> {
    let st = rx(host_fs::statat(parent, leaf, AtFlags::SYMLINK_NOFOLLOW))?;
    if (st.st_mode as u32 & (libc::S_IFMT as u32)) != expected_fmt {
        return Err(crate::errno::EIO);
    }
    let _inode = lock_inode(st.st_dev as u64, st.st_ino);
    init_nonopen_entry_locked(parent, leaf, &st, uid, gid, guest_mode)
}

/// Applies `Owner` or `Mode` changes onto an already-open descriptor.
pub(crate) fn apply_setattr_fd(fd: BorrowedFd<'_>, attr: ffi::Attr) -> Result<()> {
    let initial = rx(host_fs::fstat(fd))?;
    let guard = lock_inode(initial.st_dev as u64, initial.st_ino);
    apply_setattr_fd_locked(fd, attr, None, &guard)
}

/// Restores an open descriptor's original host mode on any early error return
/// unless explicitly disarmed once metadata persistence succeeds.
struct HostModeRollback<'a> {
    fd: BorrowedFd<'a>,
    restore_to: Option<u32>,
}

impl Drop for HostModeRollback<'_> {
    fn drop(&mut self) {
        if let Some(mode) = self.restore_to {
            let _ = host_fs::fchmod(self.fd, Mode::from_raw_mode(mode as libc::mode_t));
        }
    }
}

fn apply_setattr_fd_locked(
    fd: BorrowedFd<'_>,
    attr: ffi::Attr,
    orig_host_mode: Option<u32>,
    _guard: &MutexGuard<'static, ()>,
) -> Result<()> {
    let mut rollback = HostModeRollback { fd, restore_to: orig_host_mode };
    let st = rx(host_fs::fstat(fd))?;
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    let is_dir = fmt == libc::S_IFDIR as u32;
    let is_symlink = fmt == libc::S_IFLNK as u32;
    if is_symlink && matches!(attr, ffi::Attr::Mode(_)) {
        return Err(crate::errno::EOPNOTSUPP);
    }
    let mut cur_host = st.st_mode as u32 & PERM_MASK;
    let base_host = orig_host_mode.unwrap_or(cur_host);

    // A write-only (`0200`) host file opened `O_WRONLY` cannot serve `fgetxattr`
    // until owner-read is enabled. Widen under the inode lock, reread metadata,
    // and rely on `rollback` to restore `base_host` if any later step fails.
    let current = match read_fd(fd) {
        Ok(m) => m,
        Err(e) if e == crate::errno::EACCES && !is_symlink && (cur_host & 0o400) == 0 => {
            let widen = host_mode_for(cur_host, is_dir);
            if widen == cur_host {
                return Err(e);
            }
            rx(host_fs::fchmod(fd, Mode::from_raw_mode(widen as libc::mode_t)))?;
            rollback.restore_to = Some(base_host);
            cur_host = widen;
            read_fd(fd)?
        }
        Err(e) => return Err(e),
    };

    let (mut uid, mut gid, mut guest_mode) =
        resolved_fields(st.st_uid, st.st_gid, base_host, current);
    let mut mode_changed = false;

    match attr {
        ffi::Attr::Owner(to) => {
            if let Some(u) = to.uid {
                uid = u;
            }
            if let Some(g) = to.gid {
                gid = g;
            }
            if let Some(m) = to.mode {
                guest_mode = u32::from(m) & PERM_MASK;
                mode_changed = !is_symlink;
            }
        }
        ffi::Attr::Mode(m) => {
            guest_mode = u32::from(m) & PERM_MASK;
            mode_changed = true;
        }
        ffi::Attr::Size(_) => return Ok(()),
    }

    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let target_host = if is_symlink {
        cur_host
    } else {
        host_mode_for(guest_mode, is_dir)
    };
    let need_host_chmod = !is_symlink && (mode_changed || target_host != cur_host);
    if need_host_chmod {
        rx(host_fs::fchmod(fd, Mode::from_raw_mode(target_host as libc::mode_t)))?;
        rollback.restore_to = Some(base_host);
    }

    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, target_host, !is_symlink);
    let mutated = write_fd(fd, meta, def_uid, def_gid, target_host)?;
    // POSIX requires `chown(-1, -1)` and `chmod` to update `st_ctime`
    // even when the resulting owner/mode matches the default no-xattr state.
    if !need_host_chmod && !mutated {
        let _ = host_fs::fchmod(fd, Mode::from_raw_mode(target_host as libc::mode_t));
    }
    rollback.restore_to = None;
    Ok(())
}

/// Applies `Owner` or `Mode` changes by path using a non-following fd (or
/// `XATTR_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW` for `S_IFSOCK` / `S_IFIFO` nodes
/// and pre-existing host `0000`/`0111`/`0200` entries), rejecting symlinks in
/// intermediate directory components.
pub(crate) fn apply_setattr_at(root: BorrowedFd<'_>, path: &CStr, attr: ffi::Attr) -> Result<()> {
    let (owned_parent, leaf) = resolve_parent_nofollow(root, at_path(path))?;
    let parent = parent_fd(root, &owned_parent);
    let leaf_c = leaf.as_c_str();
    let st = rx(host_fs::statat(parent, leaf_c, AtFlags::SYMLINK_NOFOLLOW))?;
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    if is_nonopen_fmt(fmt) {
        return apply_setattr_nonopen(parent, leaf_c, attr);
    }
    match open_leaf_meta_fd(parent, leaf_c) {
        Ok(fd) => apply_setattr_fd(fd.as_fd(), attr),
        Err(e) if e == crate::errno::EOPNOTSUPP => apply_setattr_nonopen(parent, leaf_c, attr),
        Err(e) if e == crate::errno::EACCES => apply_setattr_unreadable(parent, leaf_c, attr),
        Err(e) => Err(e),
    }
}

/// Opens a non-following, non-blocking write-only descriptor for host `0200`
/// regular files whose owner-read bit is absent.
fn open_leaf_wronly_fd(parent: BorrowedFd<'_>, leaf: &CStr) -> Result<OwnedFd> {
    let flags = OFlags::WRONLY
        | OFlags::NONBLOCK
        | OFlags::NOCTTY
        | OFlags::CLOEXEC
        | OFlags::from_bits_retain(libc::O_SYMLINK as _);
    rx(host_fs::openat(parent, leaf, flags, Mode::empty()))
}

struct OpenedUnreadable {
    fd: OwnedFd,
    st: rustix::fs::Stat,
    /// `Some(old_mode)` if we widened the host mode under `guard`; `None` if a
    /// concurrent task already widened it before we acquired `guard`.
    widened_from: Option<u32>,
    next_host: u32,
    guard: MutexGuard<'static, ()>,
}

/// Acquires the inode lock BEFORE reading/widening a pre-existing host entry
/// lacking owner-read permission (`0200`, `0111`, or `0000`), and returns the
/// open metadata descriptor together with the held lock guard so a concurrent
/// `chmod` can never slip between widening and writing `com.flul.meta`.
///
/// For write-only (`0200`) files, widens strictly via an `O_WRONLY | O_SYMLINK`
/// descriptor (`fstat` + `fchmod`) with zero path TOCTOU. For `0000`/`0111`
/// entries — which Darwin refuses to `open` even with `O_EVTONLY` — falls back
/// to `fchmodat(..., AT_SYMLINK_NOFOLLOW)` (which never follows symlinks) and
/// verifies `(st_dev, st_ino)` on the reopened descriptor.
fn open_unreadable_for_meta(
    parent: BorrowedFd<'_>,
    leaf: &CStr,
    precheck: impl FnOnce(u32, u32, u32) -> bool,
) -> Result<OpenedUnreadable> {
    // Prefer fd-based widening when `O_WRONLY | O_SYMLINK` succeeds (e.g. 0200).
    if let Ok(wfd) = open_leaf_wronly_fd(parent, leaf) {
        let initial = rx(host_fs::fstat(wfd.as_fd()))?;
        let guard = lock_inode(initial.st_dev as u64, initial.st_ino);
        let st = rx(host_fs::fstat(wfd.as_fd()))?;
        let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
        if fmt != libc::S_IFREG as u32 && fmt != libc::S_IFDIR as u32 {
            return Err(crate::errno::EACCES);
        }
        let is_dir = fmt == libc::S_IFDIR as u32;
        let cur_host = st.st_mode as u32 & PERM_MASK;
        let next_host = host_mode_for(cur_host, is_dir);
        if next_host == cur_host {
            // Already widened by a concurrent task before we took the lock.
            let fd = open_leaf_meta_fd(parent, leaf)?;
            let fd_st = rx(host_fs::fstat(fd.as_fd()))?;
            if fd_st.st_ino != st.st_ino || fd_st.st_dev != st.st_dev {
                return Err(crate::errno::EACCES);
            }
            return Ok(OpenedUnreadable { fd, st: fd_st, widened_from: None, next_host, guard });
        }
        if !precheck(st.st_uid, st.st_gid, st.st_mode as u32) {
            return Err(crate::errno::EACCES);
        }
        rx(host_fs::fchmod(wfd.as_fd(), Mode::from_raw_mode(next_host as libc::mode_t)))?;
        let fd = match open_leaf_meta_fd(parent, leaf) {
            Ok(fd) => fd,
            Err(e) => {
                let _ = host_fs::fchmod(wfd.as_fd(), Mode::from_raw_mode(cur_host as libc::mode_t));
                return Err(e);
            }
        };
        let fd_st = match rx(host_fs::fstat(fd.as_fd())) {
            Ok(s) => s,
            Err(e) => {
                let _ = host_fs::fchmod(wfd.as_fd(), Mode::from_raw_mode(cur_host as libc::mode_t));
                return Err(e);
            }
        };
        if fd_st.st_ino != st.st_ino || fd_st.st_dev != st.st_dev {
            let _ = host_fs::fchmod(wfd.as_fd(), Mode::from_raw_mode(cur_host as libc::mode_t));
            return Err(crate::errno::EACCES);
        }
        return Ok(OpenedUnreadable {
            fd,
            st,
            widened_from: Some(cur_host),
            next_host,
            guard,
        });
    }

    let _ns = namespace_write_lock();
    let initial = rx(host_fs::statat(parent, leaf, AtFlags::SYMLINK_NOFOLLOW))?;
    let guard = lock_inode(initial.st_dev as u64, initial.st_ino);
    let st = rx(host_fs::statat(parent, leaf, AtFlags::SYMLINK_NOFOLLOW))?;
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    if fmt != libc::S_IFREG as u32 && fmt != libc::S_IFDIR as u32 {
        return Err(crate::errno::EACCES);
    }
    let is_dir = fmt == libc::S_IFDIR as u32;
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let next_host = host_mode_for(cur_host, is_dir);
    if next_host == cur_host {
        let fd = open_leaf_meta_fd(parent, leaf)?;
        let fd_st = rx(host_fs::fstat(fd.as_fd()))?;
        if fd_st.st_ino != st.st_ino || fd_st.st_dev != st.st_dev {
            return Err(crate::errno::EACCES);
        }
        return Ok(OpenedUnreadable { fd, st: fd_st, widened_from: None, next_host, guard });
    }
    if !precheck(st.st_uid, st.st_gid, st.st_mode as u32) {
        return Err(crate::errno::EACCES);
    }
    rx(host_fs::chmodat(
        parent,
        leaf,
        Mode::from_raw_mode(next_host as libc::mode_t),
        AtFlags::SYMLINK_NOFOLLOW,
    ))?;
    let fd = match open_leaf_meta_fd(parent, leaf) {
        Ok(fd) => fd,
        Err(e) => {
            let _ = host_fs::chmodat(
                parent,
                leaf,
                Mode::from_raw_mode(cur_host as libc::mode_t),
                AtFlags::SYMLINK_NOFOLLOW,
            );
            return Err(e);
        }
    };
    let fd_st = match rx(host_fs::fstat(fd.as_fd())) {
        Ok(s) => s,
        Err(e) => {
            let _ = host_fs::fchmod(fd.as_fd(), Mode::from_raw_mode(cur_host as libc::mode_t));
            return Err(e);
        }
    };
    if fd_st.st_ino != st.st_ino || fd_st.st_dev != st.st_dev {
        return Err(crate::errno::EACCES);
    }
    Ok(OpenedUnreadable {
        fd,
        st,
        widened_from: Some(cur_host),
        next_host,
        guard,
    })
}

/// Handles `setattr` on a pre-existing host entry lacking owner-read permission
/// (e.g. an externally unpacked `0000`/`0111`/`0200` file) without ever
/// following symlinks.
fn apply_setattr_unreadable(parent: BorrowedFd<'_>, leaf: &CStr, attr: ffi::Attr) -> Result<()> {
    let opened = open_unreadable_for_meta(parent, leaf, |_, _, _| true)?;
    apply_setattr_fd_locked(opened.fd.as_fd(), attr, opened.widened_from, &opened.guard)
}

/// Applies `Owner` or `Mode` changes onto `S_IFSOCK` or `S_IFIFO` nodes via
/// `XATTR_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW` without opening the node.
fn apply_setattr_nonopen(parent: BorrowedFd<'_>, leaf: &CStr, attr: ffi::Attr) -> Result<()> {
    let _ns = namespace_write_lock();
    let initial = rx(host_fs::statat(parent, leaf, AtFlags::SYMLINK_NOFOLLOW))?;
    let _guard = lock_inode(initial.st_dev as u64, initial.st_ino);
    let st = rx(host_fs::statat(parent, leaf, AtFlags::SYMLINK_NOFOLLOW))?;
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    if !is_nonopen_fmt(fmt) {
        return Err(crate::errno::EOPNOTSUPP);
    }
    let mut cur_host = st.st_mode as u32 & PERM_MASK;
    let base_host = cur_host;
    let mut pre_widened = false;

    let current = match read_path_xattr_at(parent, leaf) {
        Ok(m) => m,
        Err(e) if e == crate::errno::EACCES && (cur_host & 0o400) == 0 => {
            let widen = host_mode_for(cur_host, false);
            if widen == cur_host {
                return Err(e);
            }
            rx(host_fs::chmodat(
                parent,
                leaf,
                Mode::from_raw_mode(widen as libc::mode_t),
                AtFlags::SYMLINK_NOFOLLOW,
            ))?;
            match read_path_xattr_at(parent, leaf) {
                Ok(m) => {
                    cur_host = widen;
                    pre_widened = true;
                    m
                }
                Err(read_err) => {
                    let _ = host_fs::chmodat(
                        parent,
                        leaf,
                        Mode::from_raw_mode(base_host as libc::mode_t),
                        AtFlags::SYMLINK_NOFOLLOW,
                    );
                    return Err(read_err);
                }
            }
        }
        Err(e) => return Err(e),
    };

    let (mut uid, mut gid, mut guest_mode) =
        resolved_fields(st.st_uid, st.st_gid, base_host, current);
    let mut mode_changed = false;

    match attr {
        ffi::Attr::Owner(to) => {
            if let Some(u) = to.uid {
                uid = u;
            }
            if let Some(g) = to.gid {
                gid = g;
            }
            if let Some(m) = to.mode {
                guest_mode = u32::from(m) & PERM_MASK;
                mode_changed = true;
            }
        }
        ffi::Attr::Mode(m) => {
            guest_mode = u32::from(m) & PERM_MASK;
            mode_changed = true;
        }
        ffi::Attr::Size(_) => return Ok(()),
    }

    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let target_host = host_mode_for(guest_mode, false);
    let need_host_chmod = mode_changed || target_host != cur_host;
    if need_host_chmod
        && let Err(e) = rx(host_fs::chmodat(
            parent,
            leaf,
            Mode::from_raw_mode(target_host as libc::mode_t),
            AtFlags::SYMLINK_NOFOLLOW,
        ))
    {
        if pre_widened {
            let _ = host_fs::chmodat(
                parent,
                leaf,
                Mode::from_raw_mode(base_host as libc::mode_t),
                AtFlags::SYMLINK_NOFOLLOW,
            );
        }
        return Err(e);
    }

    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, target_host, true);
    match write_path_xattr_at(parent, leaf, meta, def_uid, def_gid, target_host) {
        Err(e) => {
            if need_host_chmod || pre_widened {
                let _ = host_fs::chmodat(
                    parent,
                    leaf,
                    Mode::from_raw_mode(base_host as libc::mode_t),
                    AtFlags::SYMLINK_NOFOLLOW,
                );
            }
            return Err(e);
        }
        Ok(mutated) => {
            if !need_host_chmod && !mutated {
                let _ = host_fs::chmodat(
                    parent,
                    leaf,
                    Mode::from_raw_mode(target_host as libc::mode_t),
                    AtFlags::SYMLINK_NOFOLLOW,
                );
            }
        }
    }
    Ok(())
}

/// Guest DAC access requested by an `open` call's guest flags.
pub(crate) fn open_want(flags: u32) -> u32 {
    if flags & ffi::O_PATH_ != 0 {
        return 0;
    }
    let mut want = match flags & ffi::O_ACCMODE_ {
        ffi::O_WRONLY_ => ffi::AC_W,
        ffi::O_RDWR_ => ffi::AC_R | ffi::AC_W,
        _ => ffi::AC_R,
    };
    if flags & ffi::O_TRUNC_ != 0 {
        want |= ffi::AC_W;
    }
    want
}

fn guest_access_allowed(uid: u32, gid: u32, full_guest_mode: u32, want: u32) -> bool {
    taskview::with_current_creds(|c| c.access(uid, gid, full_guest_mode, want).is_ok())
        .unwrap_or(true)
}

/// Promotes a pre-existing host file lacking owner rw/rwx (e.g. an unpacked
/// `0444`, `0200`, or `0000` file from an archive) to host `| 0o600` / `| 0o700`
/// without following symlinks (including intermediate directory components),
/// preserving its exact guest mode in `com.flul.meta`.
///
/// Refuses read-only mounts and checks the calling guest task's DAC/capability
/// permissions for `want` before mutating the host inode. Returns `true` if the
/// host mode was widened (or already widened concurrently) so the caller can
/// retry its open once.
pub(crate) fn promote_host_rw_at(
    mount: &ffi::mount,
    root: BorrowedFd<'_>,
    path: &CStr,
    want: u32,
) -> bool {
    if mount.read_only() {
        return false;
    }
    let Ok((owned_parent, leaf)) = resolve_parent_nofollow(root, at_path(path)) else {
        return false;
    };
    let parent = parent_fd(root, &owned_parent);
    let leaf_c = leaf.as_c_str();
    let Ok(st) = host_fs::statat(parent, leaf_c, AtFlags::SYMLINK_NOFOLLOW) else {
        return false;
    };
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    if fmt == libc::S_IFLNK as u32 || fmt == libc::S_IFSOCK as u32 {
        return false;
    }
    if fmt == libc::S_IFIFO as u32 {
        return promote_fifo_at(parent, leaf_c, want);
    }
    match open_leaf_meta_fd(parent, leaf_c) {
        Ok(fd) => promote_open_fd(fd.as_fd(), want),
        Err(e) if e == crate::errno::EACCES => promote_unreadable_at(parent, leaf_c, want),
        Err(_) => false,
    }
}

fn promote_fifo_at(parent: BorrowedFd<'_>, leaf: &CStr, want: u32) -> bool {
    let _ns = namespace_write_lock();
    let Ok(initial) = host_fs::statat(parent, leaf, AtFlags::SYMLINK_NOFOLLOW) else {
        return false;
    };
    let _guard = lock_inode(initial.st_dev as u64, initial.st_ino);
    let Ok(st) = host_fs::statat(parent, leaf, AtFlags::SYMLINK_NOFOLLOW) else {
        return false;
    };
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    if fmt != libc::S_IFIFO as u32 {
        return false;
    }
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let next_host = host_mode_for(cur_host, false);
    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let mut pre_widened = false;

    let current = match read_path_xattr_at(parent, leaf) {
        Ok(m) => m,
        Err(e) if e == crate::errno::EACCES && (cur_host & 0o400) == 0 => {
            if !guest_access_allowed(def_uid, def_gid, fmt | cur_host, want) {
                return false;
            }
            if host_fs::chmodat(
                parent,
                leaf,
                Mode::from_raw_mode(next_host as libc::mode_t),
                AtFlags::SYMLINK_NOFOLLOW,
            )
            .is_err()
            {
                return false;
            }
            pre_widened = true;
            match read_path_xattr_at(parent, leaf) {
                Ok(m) => m,
                Err(_) => {
                    let _ = host_fs::chmodat(
                        parent,
                        leaf,
                        Mode::from_raw_mode(cur_host as libc::mode_t),
                        AtFlags::SYMLINK_NOFOLLOW,
                    );
                    return false;
                }
            }
        }
        Err(_) => return false,
    };

    let (uid, gid, guest_mode) = resolved_fields(st.st_uid, st.st_gid, cur_host, current);
    if !guest_access_allowed(uid, gid, fmt | guest_mode, want) {
        if pre_widened {
            let _ = host_fs::chmodat(
                parent,
                leaf,
                Mode::from_raw_mode(cur_host as libc::mode_t),
                AtFlags::SYMLINK_NOFOLLOW,
            );
        }
        return false;
    }
    if next_host == cur_host {
        return true;
    }
    if !pre_widened
        && host_fs::chmodat(
            parent,
            leaf,
            Mode::from_raw_mode(next_host as libc::mode_t),
            AtFlags::SYMLINK_NOFOLLOW,
        )
        .is_err()
    {
        return false;
    }
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, next_host, true);
    if write_path_xattr_at(parent, leaf, meta, def_uid, def_gid, next_host).is_err() {
        let _ = host_fs::chmodat(
            parent,
            leaf,
            Mode::from_raw_mode(cur_host as libc::mode_t),
            AtFlags::SYMLINK_NOFOLLOW,
        );
        return false;
    }
    true
}

fn promote_open_fd(fd: BorrowedFd<'_>, want: u32) -> bool {
    let Ok(initial) = host_fs::fstat(fd) else {
        return false;
    };
    let _guard = lock_inode(initial.st_dev as u64, initial.st_ino);

    let Ok(st) = host_fs::fstat(fd) else {
        return false;
    };
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    if fmt == libc::S_IFLNK as u32 {
        return false;
    }
    let is_dir = fmt == libc::S_IFDIR as u32;
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let next_host = host_mode_for(cur_host, is_dir);
    let Ok(current) = read_fd(fd) else {
        return false;
    };
    let (uid, gid, guest_mode) = resolved_fields(st.st_uid, st.st_gid, st.st_mode as u32, current);
    if !guest_access_allowed(uid, gid, fmt | guest_mode, want) {
        return false;
    }
    // Another task may have promoted the file between our failed open and this lock.
    if next_host == cur_host {
        return true;
    }
    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, next_host, true);
    // Darwin requires host owner write permission before `fsetxattr` succeeds.
    // Widen via the non-following fd first and roll back if writing xattr fails.
    if host_fs::fchmod(fd, Mode::from_raw_mode(next_host as libc::mode_t)).is_err() {
        return false;
    }
    if write_fd(fd, meta, def_uid, def_gid, next_host).is_err() {
        let _ = host_fs::fchmod(fd, Mode::from_raw_mode(cur_host as libc::mode_t));
        return false;
    }
    true
}

fn promote_unreadable_at(parent: BorrowedFd<'_>, leaf: &CStr, want: u32) -> bool {
    let Ok(opened) = open_unreadable_for_meta(parent, leaf, |host_uid, host_gid, host_mode| {
        let (def_uid, def_gid) = default_guest_ids(host_uid, host_gid);
        guest_access_allowed(def_uid, def_gid, host_mode, want)
    }) else {
        return false;
    };
    let _guard = opened.guard;
    let fd = opened.fd;
    let st = opened.st;
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    let Ok(current) = read_fd(fd.as_fd()) else {
        if let Some(old) = opened.widened_from {
            let _ = host_fs::fchmod(fd.as_fd(), Mode::from_raw_mode(old as libc::mode_t));
        }
        return false;
    };
    let base_host = opened.widened_from.unwrap_or(st.st_mode as u32 & PERM_MASK);
    let (uid, gid, guest_mode) = resolved_fields(st.st_uid, st.st_gid, base_host, current);
    // Re-check guest DAC against the resolved xattr metadata now that `fd` is
    // readable; roll back host mode if the stored guest owner/mode denies access.
    if !guest_access_allowed(uid, gid, fmt | guest_mode, want) {
        if let Some(old) = opened.widened_from {
            let _ = host_fs::fchmod(fd.as_fd(), Mode::from_raw_mode(old as libc::mode_t));
        }
        return false;
    }
    // If another task already promoted it before we took `guard`, let caller retry.
    let Some(old_host) = opened.widened_from else {
        return true;
    };
    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, opened.next_host, true);
    if write_fd(fd.as_fd(), meta, def_uid, def_gid, opened.next_host).is_err() {
        let _ = host_fs::fchmod(fd.as_fd(), Mode::from_raw_mode(old_host as libc::mode_t));
        return false;
    }
    true
}

/// Copies guest ownership and mode from `src` to `dst` when
/// `realfs_link_unnamed` links an unnamed file into place. Holds `src`'s inode
/// lock while snapshotting its host mode and `com.flul.meta` so a concurrent
/// `fchmod` cannot tear the two apart.
pub(crate) fn copy_fd_meta(src: BorrowedFd<'_>, dst: BorrowedFd<'_>) -> Result<()> {
    let (uid, gid, guest_mode) = {
        let initial = rx(host_fs::fstat(src))?;
        let _guard = lock_inode(initial.st_dev as u64, initial.st_ino);
        let src_st = rx(host_fs::fstat(src))?;
        let src_meta = read_fd_for_stat(src, src_st.st_uid, src_st.st_mode as u32)?;
        resolved_fields(src_st.st_uid, src_st.st_gid, src_st.st_mode as u32, src_meta)
    };
    let dst_st = rx(host_fs::fstat(dst))?;
    let target_host = host_mode_for(guest_mode, false);
    rx(host_fs::fchmod(dst, Mode::from_raw_mode(target_host as libc::mode_t)))?;
    let (def_uid, def_gid) = default_guest_ids(dst_st.st_uid, dst_st.st_gid);
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, target_host, true);
    write_fd(dst, meta, def_uid, def_gid, target_host)?;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs::File;
    use std::sync::{Arc, Barrier};

    fn scratch(name: &str) -> std::path::PathBuf {
        let dir = std::env::temp_dir().join(format!("realfs-meta-{name}-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir(&dir).unwrap();
        dir
    }

    #[test]
    fn encodes_and_decodes_16_byte_and_legacy_12_byte_records() {
        let m = GuestMeta {
            uid: 100,
            gid: 65534,
            special_bits: 0o4000,
            full_mode: 0o4755,
        };
        let enc = m.encode();
        assert_eq!(GuestMeta::decode(&enc), Some(m));

        // Legacy 12-byte record written by fl_tty's guest_mode.dart (e.g. /tmp sticky).
        let mut legacy = [0u8; 12];
        legacy[0..4].copy_from_slice(&UNSET.to_le_bytes());
        legacy[4..8].copy_from_slice(&UNSET.to_le_bytes());
        legacy[8..12].copy_from_slice(&0o1000u32.to_le_bytes());
        let decoded = GuestMeta::decode(&legacy).unwrap();
        assert_eq!(decoded.uid, UNSET);
        assert_eq!(decoded.gid, UNSET);
        assert_eq!(decoded.special_bits, 0o1000);
        assert_eq!(decoded.full_mode, UNSET);

        let mut st = ffi::statbuf {
            uid: host_process_uid(),
            gid: host_process_gid(),
            mode: (libc::S_IFDIR as u32) | 0o777,
            ..Default::default()
        };
        apply_to_stat(&mut st, Some(decoded));
        assert_eq!((st.uid, st.gid, st.mode & PERM_MASK), (0, 0, 0o1777));
    }

    #[test]
    fn non_process_host_gid_records_explicit_root_gid() {
        // Simulates a host directory (e.g. macOS group 80 "admin") where a newly
        // created file inherits a non-process host gid. Guest gid 0 must be
        // stored explicitly rather than encoded as UNSET (which would decode as 80).
        let host_gid = if host_process_gid() == 80 { 81 } else { 80 };
        let (def_uid, def_gid) = default_guest_ids(host_process_uid(), host_gid);
        assert_eq!((def_uid, def_gid), (0, host_gid));

        let meta = meta_for_fields(0, 0, 0o644, def_uid, def_gid, 0o644, true);
        assert_eq!(meta.uid, UNSET);
        assert_eq!(meta.gid, 0);
        assert!(meta.needs_xattr(def_uid, def_gid, 0o644));

        let mut st = ffi::statbuf {
            uid: host_process_uid(),
            gid: host_gid,
            mode: (libc::S_IFREG as u32) | 0o644,
            ..Default::default()
        };
        apply_to_stat(&mut st, Some(meta));
        assert_eq!((st.uid, st.gid, st.mode & PERM_MASK), (0, 0, 0o644));
    }

    #[test]
    fn fd_round_trip_preserves_zero_mode_setuid_and_non_root_owner() {
        let dir = scratch("roundtrip");
        let root = File::open(&dir).unwrap();

        // Create with guest mode 0o000 owned by _apt (42:65534).
        let host_m = host_mode_for(0o000, false);
        assert_eq!(host_m, 0o600);
        let fd = host_fs::openat(
            root.as_fd(),
            c"secret",
            OFlags::CREATE | OFlags::EXCL | OFlags::RDWR,
            Mode::from_raw_mode(host_m as libc::mode_t),
        )
        .unwrap();
        init_created_fd(fd.as_fd(), 42, 65534, 0o000, false).unwrap();

        let host_st = host_fs::fstat(fd.as_fd()).unwrap();
        let mut guest_st = crate::stat::convert(&host_st);
        apply_to_stat(&mut guest_st, read_fd(fd.as_fd()).unwrap());
        assert_eq!((guest_st.uid, guest_st.gid, guest_st.mode & PERM_MASK), (42, 65534, 0o000));

        // Chmod to 0o4755 and chown back to 0:0.
        apply_setattr_fd(fd.as_fd(), ffi::Attr::Mode(0o4755)).unwrap();
        apply_setattr_fd(
            fd.as_fd(),
            ffi::Attr::Owner(ffi::Owner { uid: Some(0), gid: Some(0), mode: None }),
        )
        .unwrap();
        let host_st = host_fs::fstat(fd.as_fd()).unwrap();
        assert_eq!(host_st.st_mode as u32 & SPECIAL_MASK, 0, "host never holds set-id bits");
        let mut guest_st = crate::stat::convert(&host_st);
        apply_to_stat(&mut guest_st, read_fd(fd.as_fd()).unwrap());
        assert_eq!((guest_st.uid, guest_st.gid, guest_st.mode & PERM_MASK), (0, 0, 0o4755));

        // Chmod back to plain 0o644 removes the xattr when host defaults match 0:0.
        apply_setattr_fd(fd.as_fd(), ffi::Attr::Mode(0o644)).unwrap();
        let host_st = host_fs::fstat(fd.as_fd()).unwrap();
        let (def_uid, def_gid) = default_guest_ids(host_st.st_uid, host_st.st_gid);
        if (def_uid, def_gid) == (0, 0) {
            assert_eq!(read_fd(fd.as_fd()).unwrap(), None);
        }

        // No-op chown(-1, -1) still updates st_ctime.
        let before_ctime = (host_st.st_ctime, host_st.st_ctime_nsec);
        std::thread::sleep(std::time::Duration::from_millis(15));
        apply_setattr_fd(
            fd.as_fd(),
            ffi::Attr::Owner(ffi::Owner { uid: None, gid: None, mode: None }),
        )
        .unwrap();
        let after_st = host_fs::fstat(fd.as_fd()).unwrap();
        assert!((after_st.st_ctime, after_st.st_ctime_nsec) > before_ctime);

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fsetattr_handles_wronly_fd_on_host_0200_file() {
        let dir = scratch("wronly-0200");
        let root = File::open(&dir).unwrap();
        std::fs::write(dir.join("wo"), b"data").unwrap();
        host_fs::chmodat(root.as_fd(), c"wo", Mode::from_raw_mode(0o200), AtFlags::empty()).unwrap();

        let wfd = host_fs::openat(
            root.as_fd(),
            c"wo",
            OFlags::WRONLY | OFlags::CLOEXEC,
            Mode::empty(),
        )
        .unwrap();
        apply_setattr_fd(
            wfd.as_fd(),
            ffi::Attr::Owner(ffi::Owner { uid: Some(42), gid: Some(65534), mode: None }),
        )
        .unwrap();
        let (st, meta) = stat_with_meta(root.as_fd(), c"/wo").unwrap();
        assert_eq!(st.st_mode as u32 & 0o600, 0o600);
        let mut guest_st = crate::stat::convert(&st);
        apply_to_stat(&mut guest_st, meta);
        assert_eq!((guest_st.uid, guest_st.gid, guest_st.mode & PERM_MASK), (42, 65534, 0o200));

        apply_setattr_fd(wfd.as_fd(), ffi::Attr::Mode(0o640)).unwrap();
        let (st2, meta2) = stat_with_meta(root.as_fd(), c"/wo").unwrap();
        let mut guest_st2 = crate::stat::convert(&st2);
        apply_to_stat(&mut guest_st2, meta2);
        assert_eq!((guest_st2.uid, guest_st2.gid, guest_st2.mode & PERM_MASK), (42, 65534, 0o640));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn search_only_0311_parent_directory_supports_stat_setattr_and_promote() {
        let dir = scratch("search-only-parent");
        let sub = dir.join("sub");
        std::fs::create_dir(&sub).unwrap();
        std::fs::write(sub.join("ro.txt"), b"hello").unwrap();

        let root = File::open(&dir).unwrap();
        let rw_mount = ffi::mount::default();
        host_fs::chmodat(root.as_fd(), c"sub/ro.txt", Mode::from_raw_mode(0o444), AtFlags::empty())
            .unwrap();
        host_fs::chmodat(root.as_fd(), c"sub", Mode::from_raw_mode(0o311), AtFlags::empty())
            .unwrap();

        let (st, meta) = stat_with_meta(root.as_fd(), c"/sub/ro.txt").unwrap();
        let mut guest_st = crate::stat::convert(&st);
        apply_to_stat(&mut guest_st, meta);
        assert_eq!(guest_st.mode & PERM_MASK, 0o444);

        assert!(promote_host_rw_at(&rw_mount, root.as_fd(), c"/sub/ro.txt", ffi::AC_W));
        apply_setattr_at(
            root.as_fd(),
            c"/sub/ro.txt",
            ffi::Attr::Owner(ffi::Owner { uid: Some(1000), gid: Some(1000), mode: None }),
        )
        .unwrap();
        let (st2, meta2) = stat_with_meta(root.as_fd(), c"/sub/ro.txt").unwrap();
        let mut guest_st2 = crate::stat::convert(&st2);
        apply_to_stat(&mut guest_st2, meta2);
        assert_eq!((guest_st2.uid, guest_st2.gid, guest_st2.mode & PERM_MASK), (1000, 1000, 0o444));

        host_fs::chmodat(root.as_fd(), c"sub", Mode::from_raw_mode(0o755), AtFlags::empty())
            .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn fifo_stat_and_setattr_preserve_metadata_without_opening_read_end() {
        let dir = scratch("fifo-no-open");
        let root = File::open(&dir).unwrap();
        let fifo_path = dir.join("pipe");
        let fifo_c = CString::new(fifo_path.as_os_str().as_encoded_bytes()).unwrap();
        // SAFETY: `fifo_c` is NUL-terminated.
        assert_eq!(unsafe { libc::mkfifo(fifo_c.as_ptr(), 0o600) }, 0);

        init_created_at(root.as_fd(), c"/pipe", libc::S_IFIFO as u32, 42, 65534, 0o640).unwrap();

        // Spawn a writer blocked on `open(O_WRONLY)` — if `stat_with_meta` or
        // `apply_setattr_at` opened the FIFO read end, this writer would unblock
        // prematurely instead of staying blocked until our explicit reader opens.
        let writer_unblocked = Arc::new(std::sync::atomic::AtomicBool::new(false));
        let flag = Arc::clone(&writer_unblocked);
        let wp = fifo_path.clone();
        let writer = std::thread::spawn(move || {
            let f = std::fs::OpenOptions::new().write(true).open(&wp).unwrap();
            flag.store(true, std::sync::atomic::Ordering::SeqCst);
            drop(f);
        });
        std::thread::sleep(std::time::Duration::from_millis(30));

        let (st, meta) = stat_with_meta(root.as_fd(), c"/pipe").unwrap();
        let mut guest_st = crate::stat::convert(&st);
        apply_to_stat(&mut guest_st, meta);
        assert_eq!((guest_st.uid, guest_st.gid, guest_st.mode & PERM_MASK), (42, 65534, 0o640));

        apply_setattr_at(root.as_fd(), c"/pipe", ffi::Attr::Mode(0o600)).unwrap();
        std::thread::sleep(std::time::Duration::from_millis(30));
        assert!(
            !writer_unblocked.load(std::sync::atomic::Ordering::SeqCst),
            "FIFO stat/setattr must never wake a blocked O_WRONLY writer",
        );

        // Now open a real reader so the writer thread exits cleanly.
        let _reader = std::fs::OpenOptions::new().read(true).open(&fifo_path).unwrap();
        writer.join().unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn dangling_symlink_owner_changes_and_mode_refuses_eopnotsupp() {
        let dir = scratch("sym");
        let root = File::open(&dir).unwrap();
        std::os::unix::fs::symlink("/nonexistent/target", dir.join("dangling")).unwrap();

        apply_setattr_at(
            root.as_fd(),
            c"/dangling",
            ffi::Attr::Owner(ffi::Owner { uid: Some(1000), gid: Some(1000), mode: None }),
        )
        .unwrap();
        let (st, meta) = stat_with_meta(root.as_fd(), c"/dangling").unwrap();
        let mut guest_st = crate::stat::convert(&st);
        apply_to_stat(&mut guest_st, meta);
        assert_eq!((guest_st.uid, guest_st.gid), (1000, 1000));

        assert_eq!(
            apply_setattr_at(root.as_fd(), c"/dangling", ffi::Attr::Mode(0o755)),
            Err(crate::errno::EOPNOTSUPP),
        );

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn setattr_widens_externally_unpacked_readonly_and_zero_mode_files() {
        let dir = scratch("unpacked");
        let root = File::open(&dir).unwrap();

        for (name, orig_mode) in [("ro.txt", 0o444u32), ("zero.txt", 0o000u32), ("wo.txt", 0o200u32)] {
            std::fs::write(dir.join(name), b"world").unwrap();
            let c_rel = CString::new(name).unwrap();
            let c_abs = CString::new(format!("/{name}")).unwrap();
            host_fs::chmodat(
                root.as_fd(),
                c_rel.as_c_str(),
                Mode::from_raw_mode(orig_mode as libc::mode_t),
                AtFlags::empty(),
            )
            .unwrap();
            apply_setattr_at(
                root.as_fd(),
                c_abs.as_c_str(),
                ffi::Attr::Owner(ffi::Owner { uid: Some(42), gid: Some(65534), mode: None }),
            )
            .unwrap();
            let (st, meta) = stat_with_meta(root.as_fd(), c_abs.as_c_str()).unwrap();
            assert_eq!(st.st_mode as u32 & 0o600, 0o600, "{name} should be host owner rw");
            let mut guest_st = crate::stat::convert(&st);
            apply_to_stat(&mut guest_st, meta);
            assert_eq!((guest_st.uid, guest_st.gid, guest_st.mode & PERM_MASK), (42, 65534, orig_mode));
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn promote_host_rw_respects_readonly_mount_symlinks_and_unreadable_files() {
        let dir = scratch("promote");
        let outside = scratch("promote-outside");
        let root = File::open(&dir).unwrap();
        let ro_mount = ffi::mount { flags: ffi::MS_READONLY_ as i32, ..Default::default() };
        let rw_mount = ffi::mount::default();

        std::fs::write(dir.join("ro.txt"), b"hello").unwrap();
        host_fs::chmodat(root.as_fd(), c"ro.txt", Mode::from_raw_mode(0o444), AtFlags::empty()).unwrap();
        std::os::unix::fs::symlink("ro.txt", dir.join("link")).unwrap();

        // Intermediate directory symlink pointing outside the mount.
        std::fs::write(outside.join("escape.txt"), b"outside").unwrap();
        let out_root = File::open(&outside).unwrap();
        host_fs::chmodat(out_root.as_fd(), c"escape.txt", Mode::from_raw_mode(0o444), AtFlags::empty()).unwrap();
        std::os::unix::fs::symlink(&outside, dir.join("dirlink")).unwrap();

        // Read-only mount must never mutate host permissions.
        assert!(!promote_host_rw_at(&ro_mount, root.as_fd(), c"/ro.txt", ffi::AC_W));
        assert_eq!(
            host_fs::statat(root.as_fd(), c"ro.txt", AtFlags::SYMLINK_NOFOLLOW).unwrap().st_mode as u32 & PERM_MASK,
            0o444,
        );

        // Must refuse to follow a final-component symlink.
        assert!(!promote_host_rw_at(&rw_mount, root.as_fd(), c"/link", ffi::AC_W));
        assert_eq!(
            host_fs::statat(root.as_fd(), c"ro.txt", AtFlags::SYMLINK_NOFOLLOW).unwrap().st_mode as u32 & PERM_MASK,
            0o444,
        );

        // Must refuse to follow an intermediate directory symlink outside the mount.
        assert!(!promote_host_rw_at(&rw_mount, root.as_fd(), c"/dirlink/escape.txt", ffi::AC_W));
        assert_eq!(
            host_fs::statat(out_root.as_fd(), c"escape.txt", AtFlags::SYMLINK_NOFOLLOW).unwrap().st_mode as u32 & PERM_MASK,
            0o444,
        );
        let err = apply_setattr_at(
            root.as_fd(),
            c"/dirlink/escape.txt",
            ffi::Attr::Owner(ffi::Owner { uid: Some(1000), gid: None, mode: None }),
        );
        assert!(
            matches!(err, Err(e) if e == crate::errno::ELOOP || e == guest_errno::c_int_::ENOTDIR),
            "expected ELOOP or ENOTDIR for intermediate symlink, got {err:?}",
        );

        // Promoting the real file widens host to 0o644 while guest still sees 0o444.
        assert!(promote_host_rw_at(&rw_mount, root.as_fd(), c"/ro.txt", ffi::AC_W));
        // A concurrent caller arriving after promotion still gets `true` to retry once.
        assert!(promote_host_rw_at(&rw_mount, root.as_fd(), c"/ro.txt", ffi::AC_W));
        let (st, meta) = stat_with_meta(root.as_fd(), c"/ro.txt").unwrap();
        assert_eq!(st.st_mode as u32 & PERM_MASK, 0o644);
        let mut guest_st = crate::stat::convert(&st);
        apply_to_stat(&mut guest_st, meta);
        assert_eq!(guest_st.mode & PERM_MASK, 0o444);

        // Externally unpacked 0o000 file promotes to host 0o600 while guest still sees 0o000.
        std::fs::write(dir.join("zero.txt"), b"secret").unwrap();
        host_fs::chmodat(root.as_fd(), c"zero.txt", Mode::from_raw_mode(0o000), AtFlags::empty()).unwrap();
        assert!(promote_host_rw_at(&rw_mount, root.as_fd(), c"/zero.txt", ffi::AC_R));
        let (st0, meta0) = stat_with_meta(root.as_fd(), c"/zero.txt").unwrap();
        assert_eq!(st0.st_mode as u32 & PERM_MASK, 0o600);
        let mut guest_st0 = crate::stat::convert(&st0);
        apply_to_stat(&mut guest_st0, meta0);
        assert_eq!(guest_st0.mode & PERM_MASK, 0o000);

        std::fs::remove_dir_all(&dir).unwrap();
        std::fs::remove_dir_all(&outside).unwrap();
    }

    #[test]
    fn malformed_meta_xattr_returns_eio_instead_of_defaults() {
        let dir = scratch("malformed");
        let root = File::open(&dir).unwrap();
        let file = File::create(dir.join("bad")).unwrap();

        // Corrupt 5-byte record.
        host_fs::fsetxattr(file.as_fd(), META_XATTR, &[1, 2, 3, 4, 5], XattrFlags::empty()).unwrap();
        assert_eq!(read_fd(file.as_fd()), Err(crate::errno::EIO));
        assert_eq!(stat_with_meta(root.as_fd(), c"/bad").err(), Some(crate::errno::EIO));
        assert_eq!(
            apply_setattr_fd(file.as_fd(), ffi::Attr::Mode(0o600)),
            Err(crate::errno::EIO),
        );

        // Oversized 20-byte record (ERANGE on 16-byte buffer).
        host_fs::fsetxattr(file.as_fd(), META_XATTR, &[0u8; 20], XattrFlags::empty()).unwrap();
        assert_eq!(read_fd(file.as_fd()), Err(crate::errno::EIO));
        assert_eq!(stat_with_meta(root.as_fd(), c"/bad").err(), Some(crate::errno::EIO));

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn setattr_on_unreadable_file_with_malformed_xattr_restores_host_mode() {
        let dir = scratch("malformed-zero");
        let root = File::open(&dir).unwrap();
        let file = File::create(dir.join("corrupt")).unwrap();
        host_fs::fsetxattr(file.as_fd(), META_XATTR, &[1, 2, 3, 4, 5], XattrFlags::empty()).unwrap();
        drop(file);
        host_fs::chmodat(root.as_fd(), c"corrupt", Mode::from_raw_mode(0o000), AtFlags::empty())
            .unwrap();

        assert_eq!(
            apply_setattr_at(root.as_fd(), c"/corrupt", ffi::Attr::Mode(0o644)),
            Err(crate::errno::EIO),
        );
        let st_after_mode =
            host_fs::statat(root.as_fd(), c"corrupt", AtFlags::SYMLINK_NOFOLLOW).unwrap();
        assert_eq!(st_after_mode.st_mode as u32 & PERM_MASK, 0o000);

        assert_eq!(
            apply_setattr_at(
                root.as_fd(),
                c"/corrupt",
                ffi::Attr::Owner(ffi::Owner { uid: Some(42), gid: Some(42), mode: None }),
            ),
            Err(crate::errno::EIO),
        );
        let st_after_owner =
            host_fs::statat(root.as_fd(), c"corrupt", AtFlags::SYMLINK_NOFOLLOW).unwrap();
        assert_eq!(st_after_owner.st_mode as u32 & PERM_MASK, 0o000);

        host_fs::chmodat(root.as_fd(), c"corrupt", Mode::from_raw_mode(0o600), AtFlags::empty())
            .unwrap();
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn staged_nonopen_mknod_racing_rename_never_clobbers_replacement_inode() {
        let dir = scratch("nonopen-rename-race");
        let root = File::open(&dir).unwrap();
        let dir_c = CString::new(dir.as_os_str().as_encoded_bytes()).unwrap();
        let mut mount = ffi::mount { source: dir_c, fs: Some(&crate::Realfs), ..Default::default() };
        assert_eq!(crate::realfs_mount(&mut mount), 0);
        let mount = Arc::new(mount);

        for (label, fmt) in [("fifo", libc::S_IFIFO as u32), ("sock", libc::S_IFSOCK as u32)] {
            for i in 0..32u32 {
                let name = CString::new(format!("/race_{label}_{i}")).unwrap();
                let repl_name = CString::new(format!("/repl_{label}_{i}")).unwrap();
                let repl_rel = CString::new(format!("repl_{label}_{i}")).unwrap();

                // Pre-create a distinct replacement file owned by guest 777:888 mode 0o640.
                let repl_fd = host_fs::openat(
                    root.as_fd(),
                    repl_rel.as_c_str(),
                    OFlags::CREATE | OFlags::EXCL | OFlags::RDWR,
                    Mode::from_raw_mode(0o640),
                )
                .unwrap();
                let repl_ino = host_fs::fstat(repl_fd.as_fd()).unwrap().st_ino;
                init_created_fd(repl_fd.as_fd(), 777, 888, 0o640, false).unwrap();
                drop(repl_fd);

                let barrier = Arc::new(Barrier::new(2));
                let b1 = Arc::clone(&barrier);
                let b2 = Arc::clone(&barrier);
                let m1 = Arc::clone(&mount);
                let m2 = Arc::clone(&mount);
                let name1 = name.clone();
                let name2 = name.clone();
                let repl2 = repl_name.clone();

                let t_mknod = std::thread::spawn(move || {
                    b1.wait();
                    crate::realfs_mknod(&m1, name1.as_c_str(), (fmt | 0o600) as u16, 0)
                });
                let t_rename = std::thread::spawn(move || {
                    b2.wait();
                    crate::realfs_rename(&m2, repl2.as_c_str(), name2.as_c_str(), 0)
                });

                let rc_mknod = t_mknod.join().unwrap();
                let rc_rename = t_rename.join().unwrap();
                assert_eq!(rc_rename, 0, "{label} rename must succeed (iteration {i})");
                assert!(
                    rc_mknod == 0 || rc_mknod == crate::errno::EEXIST,
                    "{label} mknod must either win or fail with EEXIST, got {rc_mknod}",
                );

                // Whichever won, the final inode at `name` MUST be `repl_ino` with
                // its own untouched metadata (777:888, 0o640) — never the staged node's.
                let (st, meta) = stat_with_meta(root.as_fd(), name.as_c_str()).unwrap();
                assert_eq!(st.st_ino, repl_ino, "{label} iteration {i}");
                let mut guest_st = crate::stat::convert(&st);
                apply_to_stat(&mut guest_st, meta);
                assert_eq!(
                    (guest_st.uid, guest_st.gid, guest_st.mode & PERM_MASK),
                    (777, 888, 0o640),
                    "{label} replacement inode must never inherit staged metadata (iteration {i})",
                );
            }
        }

        // No staged temp files should leak in the directory.
        for entry in std::fs::read_dir(&dir).unwrap() {
            let fname = entry.unwrap().file_name();
            let s = fname.to_string_lossy();
            assert!(!s.starts_with(".iul-"), "leaked staged node: {s}");
        }
        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn concurrent_partial_fchown_updates_do_not_clobber_each_other() {
        let dir = scratch("concurrent-chown");
        let path = dir.join("shared");
        std::fs::write(&path, b"x").unwrap();

        for i in 0..32u32 {
            let f_reset = File::open(&path).unwrap();
            apply_setattr_fd(
                f_reset.as_fd(),
                ffi::Attr::Owner(ffi::Owner { uid: Some(0), gid: Some(0), mode: None }),
            )
            .unwrap();

            let f1 = File::open(&path).unwrap();
            let f2 = File::open(&path).unwrap();
            let barrier = Arc::new(Barrier::new(2));
            let b1 = Arc::clone(&barrier);
            let b2 = Arc::clone(&barrier);
            let uid = 100 + i;
            let gid = 200 + i;

            let t1 = std::thread::spawn(move || {
                b1.wait();
                apply_setattr_fd(
                    f1.as_fd(),
                    ffi::Attr::Owner(ffi::Owner { uid: Some(uid), gid: None, mode: None }),
                )
                .unwrap();
            });
            let t2 = std::thread::spawn(move || {
                b2.wait();
                apply_setattr_fd(
                    f2.as_fd(),
                    ffi::Attr::Owner(ffi::Owner { uid: None, gid: Some(gid), mode: None }),
                )
                .unwrap();
            });
            t1.join().unwrap();
            t2.join().unwrap();

            let st = host_fs::fstat(f_reset.as_fd()).unwrap();
            let mut guest_st = crate::stat::convert(&st);
            apply_to_stat(&mut guest_st, read_fd(f_reset.as_fd()).unwrap());
            assert_eq!((guest_st.uid, guest_st.gid), (uid, gid), "iteration {i}");
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn dir_guest_id_mode_ignores_non_directory_parent() {
        let dir = scratch("parent-type");
        let root = File::open(&dir).unwrap();
        std::fs::write(dir.join("notadir"), b"x").unwrap();
        apply_setattr_at(
            root.as_fd(),
            c"/notadir",
            ffi::Attr::Owner(ffi::Owner { uid: Some(0), gid: Some(500), mode: Some(0o2755) }),
        )
        .unwrap();
        assert_eq!(dir_guest_id_mode(root.as_fd(), b"notadir"), None);
        std::fs::remove_dir_all(&dir).unwrap();
    }
}
