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
//!    symlinks). Only `S_IFSOCK` nodes (which Darwin refuses to `open`) and
//!    one-time promotion of pre-existing host `0000`/`0111`/`0200` entries use
//!    `XATTR_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW`.
//!
//! When a file carries no `com.flul.meta` xattr (such as an unpacked rootfs
//! tree), the host process's own `euid`/`egid` maps to guest `0:0` (root), so
//! the common case stays zero-xattr and keeps APFS's `EF_NO_XATTRS` fast path.

use std::ffi::{CStr, CString};
use std::os::fd::{AsFd, BorrowedFd, OwnedFd};
use std::sync::OnceLock;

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

/// Opens a non-following, non-blocking descriptor for metadata operations.
/// Works for regular files, directories, FIFOs, and symlinks (including
/// dangling ones). Fails with `EOPNOTSUPP` on Unix domain sockets.
pub(crate) fn open_meta_fd(root: BorrowedFd<'_>, rel: &CStr) -> Result<OwnedFd> {
    let flags = OFlags::RDONLY
        | OFlags::NONBLOCK
        | OFlags::NOCTTY
        | OFlags::CLOEXEC
        | OFlags::from_bits_retain(libc::O_SYMLINK as _);
    rx(host_fs::openat(root, rel, flags, Mode::empty()))
}

pub(crate) fn read_fd(fd: BorrowedFd<'_>) -> Option<GuestMeta> {
    let mut buf = [0u8; 16];
    match host_fs::fgetxattr(fd, META_XATTR, &mut buf) {
        Ok(n) => GuestMeta::decode(&buf[..n]),
        Err(_) => None,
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

/// Reads `com.flul.meta` at `rel` (relative to `root`) without following
/// symlinks. Uses the `EF_NO_XATTRS` fast path to avoid opening ordinary files.
pub(crate) fn read_at(root: BorrowedFd<'_>, rel: &CStr, host_mode: u32) -> Option<GuestMeta> {
    if xattr::has_none(root, rel, false) {
        return None;
    }
    if (host_mode & (libc::S_IFMT as u32)) == (libc::S_IFSOCK as u32) {
        return read_sock_at(root, rel);
    }
    let fd = open_meta_fd(root, rel).ok()?;
    read_fd(fd.as_fd())
}

fn read_sock_at(root: BorrowedFd<'_>, rel: &CStr) -> Option<GuestMeta> {
    let _at = util_fchdir::Chdir::to(root).ok()?;
    let mut buf = [0u8; 16];
    // SAFETY: `rel` is NUL-terminated and `buf` is valid for 16 bytes;
    // `XATTR_NOFOLLOW` never follows symlinks.
    let n = unsafe {
        libc::getxattr(
            rel.as_ptr(),
            META_XATTR.as_ptr(),
            buf.as_mut_ptr().cast(),
            buf.len(),
            0,
            libc::XATTR_NOFOLLOW,
        )
    };
    if n < 0 { None } else { GuestMeta::decode(&buf[..n as usize]) }
}

fn write_sock_at(
    root: BorrowedFd<'_>,
    rel: &CStr,
    meta: GuestMeta,
    default_uid: u32,
    default_gid: u32,
    host_mode: u32,
) -> Result<bool> {
    let _at = util_fchdir::Chdir::to(root).map_err(crate::errno::io_err)?;
    if !meta.needs_xattr(default_uid, default_gid, host_mode) {
        // SAFETY: `rel` and `META_XATTR` are NUL-terminated; `XATTR_NOFOLLOW` never follows symlinks.
        let rc = unsafe { libc::removexattr(rel.as_ptr(), META_XATTR.as_ptr(), libc::XATTR_NOFOLLOW) };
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
            rel.as_ptr(),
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
    let st = host_fs::statat(root, dir_c.as_c_str(), AtFlags::SYMLINK_NOFOLLOW).ok()?;
    if (st.st_mode as u32 & (libc::S_IFMT as u32)) != (libc::S_IFDIR as u32) {
        return None;
    }
    let meta = read_at(root, dir_c.as_c_str(), st.st_mode as u32);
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
/// symlink) using a non-following descriptor. Validates `expected_fmt` and
/// inode identity so a concurrent replacement never inherits stale attributes.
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
    let rel = at_path(path);
    let st = match rx(host_fs::statat(root, rel, AtFlags::SYMLINK_NOFOLLOW)) {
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
    let fd = match open_meta_fd(root, rel) {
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

/// Persists guest ownership/mode on a newly created `S_IFSOCK` node relative to
/// `root`. Validates `S_IFSOCK` before writing `com.flul.meta`.
pub(crate) fn init_created_sock_rel(
    root: BorrowedFd<'_>,
    rel: &CStr,
    uid: u32,
    gid: u32,
    guest_mode: u32,
) -> Result<()> {
    let st = match rx(host_fs::statat(root, rel, AtFlags::SYMLINK_NOFOLLOW)) {
        Ok(st) => st,
        Err(e) if e == crate::errno::ENOENT => return Ok(()),
        Err(e) => return Err(e),
    };
    if (st.st_mode as u32 & (libc::S_IFMT as u32)) != (libc::S_IFSOCK as u32) {
        return Ok(());
    }
    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, cur_host, true);
    if !meta.needs_xattr(def_uid, def_gid, cur_host) {
        return Ok(());
    }
    write_sock_at(root, rel, meta, def_uid, def_gid, cur_host)?;
    Ok(())
}

/// Applies `Owner` or `Mode` changes onto an already-open descriptor.
pub(crate) fn apply_setattr_fd(fd: BorrowedFd<'_>, attr: ffi::Attr) -> Result<()> {
    apply_setattr_fd_inner(fd, attr, None)
}

fn apply_setattr_fd_inner(
    fd: BorrowedFd<'_>,
    attr: ffi::Attr,
    orig_host_mode: Option<u32>,
) -> Result<()> {
    let st = rx(host_fs::fstat(fd))?;
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    let is_dir = fmt == libc::S_IFDIR as u32;
    let is_symlink = fmt == libc::S_IFLNK as u32;
    if is_symlink && matches!(attr, ffi::Attr::Mode(_)) {
        return Err(crate::errno::EOPNOTSUPP);
    }
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let base_host = orig_host_mode.unwrap_or(cur_host);
    let current = read_fd(fd);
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
    }

    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, target_host, !is_symlink);
    match write_fd(fd, meta, def_uid, def_gid, target_host) {
        Err(e) => {
            if need_host_chmod || orig_host_mode.is_some() {
                let _ = host_fs::fchmod(fd, Mode::from_raw_mode(base_host as libc::mode_t));
            }
            return Err(e);
        }
        Ok(mutated) => {
            // POSIX requires `chown(-1, -1)` and `chmod` to update `st_ctime`
            // even when the resulting owner/mode matches the default no-xattr state.
            if !need_host_chmod && !mutated {
                let _ = host_fs::fchmod(fd, Mode::from_raw_mode(target_host as libc::mode_t));
            }
        }
    }
    Ok(())
}

/// Applies `Owner` or `Mode` changes by path using a non-following fd (or
/// `XATTR_NOFOLLOW` / `AT_SYMLINK_NOFOLLOW` for `S_IFSOCK` nodes and
/// pre-existing host `0000`/`0111`/`0200` entries).
pub(crate) fn apply_setattr_at(root: BorrowedFd<'_>, path: &CStr, attr: ffi::Attr) -> Result<()> {
    let rel = at_path(path);
    match open_meta_fd(root, rel) {
        Ok(fd) => apply_setattr_fd(fd.as_fd(), attr),
        Err(e) if e == crate::errno::EOPNOTSUPP => apply_setattr_sock(root, rel, attr),
        Err(e) if e == crate::errno::EACCES => apply_setattr_unreadable(root, rel, attr),
        Err(e) => Err(e),
    }
}

/// Opens a non-following, non-blocking write-only descriptor for host `0200`
/// regular files whose owner-read bit is absent.
fn open_meta_wronly_fd(root: BorrowedFd<'_>, rel: &CStr) -> Result<OwnedFd> {
    let flags = OFlags::WRONLY
        | OFlags::NONBLOCK
        | OFlags::NOCTTY
        | OFlags::CLOEXEC
        | OFlags::from_bits_retain(libc::O_SYMLINK as _);
    rx(host_fs::openat(root, rel, flags, Mode::empty()))
}

/// Widens a pre-existing host entry lacking owner-read permission (`0200`,
/// `0111`, or `0000`) so it can be opened via `open_meta_fd`.
///
/// For write-only (`0200`) files, widens strictly via an `O_WRONLY | O_SYMLINK`
/// descriptor (`fstat` + `fchmod`) with zero path TOCTOU. For `0000`/`0111`
/// entries — which Darwin refuses to `open` even with `O_EVTONLY` — falls back
/// to `fchmodat(..., AT_SYMLINK_NOFOLLOW)` (which never follows symlinks) and
/// verifies `(st_dev, st_ino)` on the reopened descriptor.
///
/// Returns `(rd_fd, orig_host_st, cur_host_mode, next_host_mode)`.
fn open_unreadable_for_meta(
    root: BorrowedFd<'_>,
    rel: &CStr,
    precheck: impl FnOnce(u32, u32, u32) -> bool,
) -> Result<(OwnedFd, rustix::fs::Stat, u32, u32)> {
    // Prefer fd-based widening when `O_WRONLY | O_SYMLINK` succeeds (e.g. 0200).
    if let Ok(wfd) = open_meta_wronly_fd(root, rel) {
        let st = rx(host_fs::fstat(wfd.as_fd()))?;
        let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
        if fmt != libc::S_IFREG as u32 && fmt != libc::S_IFDIR as u32 && fmt != libc::S_IFIFO as u32 {
            return Err(crate::errno::EACCES);
        }
        let is_dir = fmt == libc::S_IFDIR as u32;
        let cur_host = st.st_mode as u32 & PERM_MASK;
        let next_host = host_mode_for(cur_host, is_dir);
        if next_host == cur_host || !precheck(st.st_uid, st.st_gid, st.st_mode as u32) {
            return Err(crate::errno::EACCES);
        }
        rx(host_fs::fchmod(wfd.as_fd(), Mode::from_raw_mode(next_host as libc::mode_t)))?;
        let fd = match open_meta_fd(root, rel) {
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
        return Ok((fd, st, cur_host, next_host));
    }

    let st = rx(host_fs::statat(root, rel, AtFlags::SYMLINK_NOFOLLOW))?;
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    if fmt != libc::S_IFREG as u32 && fmt != libc::S_IFDIR as u32 && fmt != libc::S_IFIFO as u32 {
        return Err(crate::errno::EACCES);
    }
    let is_dir = fmt == libc::S_IFDIR as u32;
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let next_host = host_mode_for(cur_host, is_dir);
    if next_host == cur_host || !precheck(st.st_uid, st.st_gid, st.st_mode as u32) {
        return Err(crate::errno::EACCES);
    }
    rx(host_fs::chmodat(
        root,
        rel,
        Mode::from_raw_mode(next_host as libc::mode_t),
        AtFlags::SYMLINK_NOFOLLOW,
    ))?;
    let fd = match open_meta_fd(root, rel) {
        Ok(fd) => fd,
        Err(e) => {
            let _ = host_fs::chmodat(
                root,
                rel,
                Mode::from_raw_mode(cur_host as libc::mode_t),
                AtFlags::SYMLINK_NOFOLLOW,
            );
            return Err(e);
        }
    };
    let fd_st = rx(host_fs::fstat(fd.as_fd()))?;
    if fd_st.st_ino != st.st_ino || fd_st.st_dev != st.st_dev {
        return Err(crate::errno::EACCES);
    }
    Ok((fd, st, cur_host, next_host))
}

/// Handles `setattr` on a pre-existing host entry lacking owner-read permission
/// (e.g. an externally unpacked `0000`/`0111`/`0200` file) without ever
/// following symlinks.
fn apply_setattr_unreadable(root: BorrowedFd<'_>, rel: &CStr, attr: ffi::Attr) -> Result<()> {
    let (fd, _st, cur_host, _next_host) = open_unreadable_for_meta(root, rel, |_, _, _| true)?;
    apply_setattr_fd_inner(fd.as_fd(), attr, Some(cur_host))
}

fn apply_setattr_sock(root: BorrowedFd<'_>, rel: &CStr, attr: ffi::Attr) -> Result<()> {
    let st = rx(host_fs::statat(root, rel, AtFlags::SYMLINK_NOFOLLOW))?;
    if (st.st_mode as u32 & (libc::S_IFMT as u32)) != (libc::S_IFSOCK as u32) {
        return Err(crate::errno::EOPNOTSUPP);
    }
    let current = read_sock_at(root, rel);
    let (mut uid, mut gid, mut guest_mode) =
        resolved_fields(st.st_uid, st.st_gid, st.st_mode as u32, current);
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
    let cur_host = st.st_mode as u32 & PERM_MASK;
    let target_host = host_mode_for(guest_mode, false);
    let need_host_chmod = mode_changed || target_host != cur_host;
    if need_host_chmod {
        rx(host_fs::chmodat(
            root,
            rel,
            Mode::from_raw_mode(target_host as libc::mode_t),
            AtFlags::SYMLINK_NOFOLLOW,
        ))?;
    }

    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, target_host, true);
    match write_sock_at(root, rel, meta, def_uid, def_gid, target_host) {
        Err(e) => {
            if need_host_chmod {
                let _ = host_fs::chmodat(
                    root,
                    rel,
                    Mode::from_raw_mode(cur_host as libc::mode_t),
                    AtFlags::SYMLINK_NOFOLLOW,
                );
            }
            return Err(e);
        }
        Ok(mutated) => {
            if !need_host_chmod && !mutated {
                let _ = host_fs::chmodat(
                    root,
                    rel,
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
/// without following symlinks, preserving its exact guest mode in `com.flul.meta`.
///
/// Refuses read-only mounts and checks the calling guest task's DAC/capability
/// permissions for `want` before mutating the host inode. Returns `true` if the
/// host mode was widened so the caller can retry its open once.
pub(crate) fn promote_host_rw_at(
    mount: &ffi::mount,
    root: BorrowedFd<'_>,
    path: &CStr,
    want: u32,
) -> bool {
    if mount.read_only() {
        return false;
    }
    let rel = at_path(path);
    match open_meta_fd(root, rel) {
        Ok(fd) => promote_open_fd(fd.as_fd(), want),
        Err(e) if e == crate::errno::EACCES => promote_unreadable_at(root, rel, want),
        Err(_) => false,
    }
}

fn promote_open_fd(fd: BorrowedFd<'_>, want: u32) -> bool {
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
    if next_host == cur_host {
        return false;
    }
    let current = read_fd(fd);
    let (uid, gid, guest_mode) = resolved_fields(st.st_uid, st.st_gid, st.st_mode as u32, current);
    if !guest_access_allowed(uid, gid, fmt | guest_mode, want) {
        return false;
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

fn promote_unreadable_at(root: BorrowedFd<'_>, rel: &CStr, want: u32) -> bool {
    let Ok((fd, st, cur_host, next_host)) =
        open_unreadable_for_meta(root, rel, |host_uid, host_gid, host_mode| {
            let (def_uid, def_gid) = default_guest_ids(host_uid, host_gid);
            guest_access_allowed(def_uid, def_gid, host_mode, want)
        })
    else {
        return false;
    };
    let fmt = st.st_mode as u32 & (libc::S_IFMT as u32);
    let current = read_fd(fd.as_fd());
    let (uid, gid, guest_mode) = resolved_fields(st.st_uid, st.st_gid, cur_host, current);
    // Re-check guest DAC against the resolved xattr metadata now that `fd` is
    // readable; roll back host mode if the stored guest owner/mode denies access.
    if !guest_access_allowed(uid, gid, fmt | guest_mode, want) {
        let _ = host_fs::fchmod(fd.as_fd(), Mode::from_raw_mode(cur_host as libc::mode_t));
        return false;
    }
    let (def_uid, def_gid) = default_guest_ids(st.st_uid, st.st_gid);
    let meta = meta_for_fields(uid, gid, guest_mode, def_uid, def_gid, next_host, true);
    if write_fd(fd.as_fd(), meta, def_uid, def_gid, next_host).is_err() {
        let _ = host_fs::fchmod(fd.as_fd(), Mode::from_raw_mode(cur_host as libc::mode_t));
        return false;
    }
    true
}

/// Copies guest ownership and mode from `src` to `dst` when
/// `realfs_link_unnamed` falls back from APFS `fclonefileat` to a byte copy.
pub(crate) fn copy_fd_meta(src: BorrowedFd<'_>, dst: BorrowedFd<'_>) -> Result<()> {
    let src_st = rx(host_fs::fstat(src))?;
    let dst_st = rx(host_fs::fstat(dst))?;
    let (uid, gid, guest_mode) =
        resolved_fields(src_st.st_uid, src_st.st_gid, src_st.st_mode as u32, read_fd(src));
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
        apply_to_stat(&mut guest_st, read_fd(fd.as_fd()));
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
        apply_to_stat(&mut guest_st, read_fd(fd.as_fd()));
        assert_eq!((guest_st.uid, guest_st.gid, guest_st.mode & PERM_MASK), (0, 0, 0o4755));

        // Chmod back to plain 0o644 removes the xattr when host defaults match 0:0.
        apply_setattr_fd(fd.as_fd(), ffi::Attr::Mode(0o644)).unwrap();
        let host_st = host_fs::fstat(fd.as_fd()).unwrap();
        let (def_uid, def_gid) = default_guest_ids(host_st.st_uid, host_st.st_gid);
        if (def_uid, def_gid) == (0, 0) {
            assert_eq!(read_fd(fd.as_fd()), None);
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
        let st = host_fs::statat(root.as_fd(), c"dangling", AtFlags::SYMLINK_NOFOLLOW).unwrap();
        let meta = read_at(root.as_fd(), c"dangling", st.st_mode as u32);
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
            let st = host_fs::statat(root.as_fd(), c_rel.as_c_str(), AtFlags::SYMLINK_NOFOLLOW).unwrap();
            assert_eq!(st.st_mode as u32 & 0o600, 0o600, "{name} should be host owner rw");
            let mut guest_st = crate::stat::convert(&st);
            apply_to_stat(&mut guest_st, read_at(root.as_fd(), c_rel.as_c_str(), st.st_mode as u32));
            assert_eq!((guest_st.uid, guest_st.gid, guest_st.mode & PERM_MASK), (42, 65534, orig_mode));
        }

        std::fs::remove_dir_all(&dir).unwrap();
    }

    #[test]
    fn promote_host_rw_respects_readonly_mount_symlinks_and_unreadable_files() {
        let dir = scratch("promote");
        let root = File::open(&dir).unwrap();
        let ro_mount = ffi::mount { flags: ffi::MS_READONLY_ as i32, ..Default::default() };
        let rw_mount = ffi::mount::default();

        std::fs::write(dir.join("ro.txt"), b"hello").unwrap();
        host_fs::chmodat(root.as_fd(), c"ro.txt", Mode::from_raw_mode(0o444), AtFlags::empty()).unwrap();
        std::os::unix::fs::symlink("ro.txt", dir.join("link")).unwrap();

        // Read-only mount must never mutate host permissions.
        assert!(!promote_host_rw_at(&ro_mount, root.as_fd(), c"/ro.txt", ffi::AC_W));
        assert_eq!(
            host_fs::statat(root.as_fd(), c"ro.txt", AtFlags::SYMLINK_NOFOLLOW).unwrap().st_mode as u32 & PERM_MASK,
            0o444,
        );

        // Must refuse to follow a symlink.
        assert!(!promote_host_rw_at(&rw_mount, root.as_fd(), c"/link", ffi::AC_W));
        assert_eq!(
            host_fs::statat(root.as_fd(), c"ro.txt", AtFlags::SYMLINK_NOFOLLOW).unwrap().st_mode as u32 & PERM_MASK,
            0o444,
        );

        // Promoting the real file widens host to 0o644 while guest still sees 0o444.
        assert!(promote_host_rw_at(&rw_mount, root.as_fd(), c"/ro.txt", ffi::AC_W));
        let st = host_fs::statat(root.as_fd(), c"ro.txt", AtFlags::SYMLINK_NOFOLLOW).unwrap();
        assert_eq!(st.st_mode as u32 & PERM_MASK, 0o644);
        let mut guest_st = crate::stat::convert(&st);
        apply_to_stat(&mut guest_st, read_at(root.as_fd(), c"ro.txt", st.st_mode as u32));
        assert_eq!(guest_st.mode & PERM_MASK, 0o444);

        // Externally unpacked 0o000 file promotes to host 0o600 while guest still sees 0o000.
        std::fs::write(dir.join("zero.txt"), b"secret").unwrap();
        host_fs::chmodat(root.as_fd(), c"zero.txt", Mode::from_raw_mode(0o000), AtFlags::empty()).unwrap();
        assert!(promote_host_rw_at(&rw_mount, root.as_fd(), c"/zero.txt", ffi::AC_R));
        let st0 = host_fs::statat(root.as_fd(), c"zero.txt", AtFlags::SYMLINK_NOFOLLOW).unwrap();
        assert_eq!(st0.st_mode as u32 & PERM_MASK, 0o600);
        let mut guest_st0 = crate::stat::convert(&st0);
        apply_to_stat(&mut guest_st0, read_at(root.as_fd(), c"zero.txt", st0.st_mode as u32));
        assert_eq!(guest_st0.mode & PERM_MASK, 0o000);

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
