//! Generic path lookup, access, link, unlink, and stat operations.

use super::*;

// ---------------------------------------------------------------------------
// The operations that name a file
// ---------------------------------------------------------------------------

fn check_access_on_mount(
    mount: Option<&ffi::mount>,
    st: &ffi::statbuf,
    mode: c_int,
    perm: impl FnOnce() -> Result<(), c_int>,
) -> c_int {
    const X_OK: c_int = 1;
    const W_OK: c_int = 2;
    // What the mount says of every file on it: Linux asks about `noexec` before
    // the mode and about `ro` after it. A device or a FIFO is written to
    // without writing to the mount.
    if mode & X_OK != 0 && is(st.mode, S_IFREG) && mount.is_some_and(ffi::mount::noexec) {
        return errno::EACCES;
    }
    if let Err(e) = perm() {
        return e;
    }
    let on_the_mount = matches!(st.mode & S_IFMT, S_IFREG | S_IFDIR | S_IFLNK);
    if mode & W_OK != 0 && on_the_mount && mount.is_some_and(ffi::mount::read_only) {
        return errno::EROFS;
    }
    0
}

/// `access` by path. `follow` is `faccessat`'s `AT_SYMLINK_NOFOLLOW`, which
/// was not passed down until 2026-11-11: the walk always followed, so asking
/// about a dangling symlink itself answered ENOENT where Linux answers 0.
pub fn generic_accessat(at: ffi::At<'_>, name: &CStr, mode: c_int, follow: bool) -> c_int {
    let mut path = match normalize(at, name, crate::ops::symlink_flag(follow)) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let full = path.clone_buf();
    let mount = Mount::of(&mut path);
    let st = match mount.stat(&path) {
        Ok(st) => st,
        Err(e) => return e,
    };
    check_access_on_mount(Some(mount.get()), &st, mode, || {
        path::access(full.as_cstr().to_bytes(), &st, mode)
    })
}

/// `access` directly on an open descriptor (`faccessat2(..., "", mode, AT_EMPTY_PATH)`),
/// enforcing the same mount `noexec`/`read_only` rules as [`generic_accessat`].
pub fn generic_access_fd(fd: &ffi::fd, mode: c_int) -> c_int {
    let st = match fs_fdobj::fd_fstat(fd) {
        Ok(st) => st,
        Err(e) => return e,
    };
    check_access_on_mount(fd.mount(), &st, mode, || fs_perm::access_check(&st, mode))
}

pub fn generic_linkat(
    src_at: ffi::At<'_>,
    src_name: &CStr,
    dst_at: ffi::At<'_>,
    dst_name: &CStr,
    follow_src: bool,
) -> c_int {
    // `AT_SYMLINK_FOLLOW` is the one `*at` flag whose *absence* is the special
    // case: a hard link is made to the symlink itself unless the caller asks
    // for the target. This took no flag at all until 2026-09-03, so
    // `linkat(..., AT_SYMLINK_FOLLOW)` linked the wrong file.
    // `N_SYMLINK_FOLLOW` and `N_SYMLINK_NOFOLLOW` are separate bits and neither
    // is the default: zero means "whatever the walk does by default", which is
    // not to follow. Asking for the target takes the *positive* flag.
    let src_flags = if follow_src {
        ffi::N_SYMLINK_FOLLOW as c_int
    } else {
        ffi::N_SYMLINK_NOFOLLOW as c_int
    };
    // `/proc/self/fd/<n>` onto an `O_TMPFILE` file, followed: the way every
    // caller without `CAP_DAC_READ_SEARCH` names one.
    if follow_src {
        match crate::normalize::resolve(src_at, src_name.to_bytes(), src_flags) {
            Ok(r) if r.magic.as_ref().is_some_and(|f| f.unnamed.is_some()) => {
                let file = r.magic.expect("checked");
                return crate::open::generic_link_unnamed(&file, dst_at, dst_name);
            }
            Ok(_) => {}
            Err(e) => return e,
        }
    }
    let mut src = match normalize(src_at, src_name, src_flags) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let mut dst = match crate::ops::new_name(dst_at, dst_name, false) {
        Ok(p) => p,
        Err(e) => return e,
    };
    let mount = Mount::of(&mut src);
    let dst_mount = Mount::of(&mut dst);
    if mount.as_ptr() != dst_mount.as_ptr() {
        return errno::EXDEV;
    }
    let fs = mount.fs();
    // protected_hardlinks, after the mounts agree and before anything is made.
    // `src` has been trimmed to be relative to its mount, so this stats it
    // through the mount rather than by path.
    let src_stat = match mount.stat(&src) {
        Ok(st) => st,
        Err(e) => return e,
    };
    if let Err(e) = fs_perm::link_check(&src_stat) {
        return e;
    }
    let err = fs.link(
mount.get(), src.as_cstr(), dst.as_cstr());
    if err >= 0 {
        notify_made(mount.get(), &dst, true);
    }
    err
}

pub fn generic_unlinkat(at: ffi::At<'_>, name: &CStr) -> c_int {
    let entry = match Entry::resolve(at, name, ffi::N_PARENT_DIR_WRITE_DELETE) {
        Ok(e) => e,
        Err(e) => return e,
    };
    if entry.last != path::Last::Name {
        return errno::EISDIR;
    }
    let mut path = entry.path;
    if let Err(e) = sticky_check(&path) {
        return e;
    }
    let mount = Mount::of(&mut path);
    // Spelled as a directory: refused if it is one, and refused if it is not.
    if entry.slash {
        return match mount.stat(&path) {
            Err(e) => e,
            Ok(st) if is(st.mode, S_IFDIR) => errno::EISDIR,
            Ok(_) => errno::ENOTDIR,
        };
    }
    let watched = doomed(&mount, &path);
    let err = mount.fs().unlink(
mount.get(), path.as_cstr());
    if err >= 0 {
        inotify::names_moved();
        notify_removed(&mount, &path, watched);
    }
    err
}

/// `stat` a path.
///
/// It was the last operation still in `fs/stat.c` after the format moved.
pub fn generic_statat(
    at: ffi::At<'_>,
    name: &CStr,
    stat: &mut ffi::statbuf,
    follow_links: bool,
) -> c_int {
    match generic_statat_root(at, name, follow_links) {
        Ok((st, _)) => {
            *stat = st;
            0
        }
        Err(e) => e,
    }
}

/// [`generic_statat`], and whether what it names is the root of its mount --
/// `statx`'s `STATX_ATTR_MOUNT_ROOT`. Free to answer here: the mount lookup
/// trims the path to be relative to the mount, and a mount's root trims to
/// nothing.
pub fn generic_statat_root(
    at: ffi::At<'_>,
    name: &CStr,
    follow_links: bool,
) -> Result<(ffi::statbuf, bool), c_int> {
    let flags = if follow_links {
        ffi::N_SYMLINK_FOLLOW
    } else {
        ffi::N_SYMLINK_NOFOLLOW
    };
    let resolved = crate::normalize::resolve(at, name.to_bytes(), flags as c_int)?;
    // A link onto an open file with no name: that file's own stat, as
    // `fstat` reports it. It is on no mount anything can be the root of.
    if let Some(file) = &resolved.magic {
        return fs_fdobj::fd_fstat(file).map(|st| (st, false));
    }
    // Reuse the full stat (or authoritative error) already obtained for the
    // final component during path resolution, skipping a second host `fstatat`.
    if let Some(res) = resolved.last_stat {
        return res;
    }
    let (mount, trim) = fs_mounttable::find_mount_for_bytes(&resolved.path);
    let rel = &resolved.path[trim..];
    let stat_rel = |trimmed: &CStr| -> Result<ffi::statbuf, c_int> {
        let mut st = mount
            .fs
            .unwrap_or(&UNBOUND)
            .stat(&mount, trimmed)
            .ok_or(errno::EPERM)??;
        mount.stamp(&mut st);
        Ok(st)
    };
    let mut stack = [0u8; 256];
    let st = if rel.len() < stack.len() {
        stack[..rel.len()].copy_from_slice(rel);
        stack[rel.len()] = 0;
        let trimmed =
            CStr::from_bytes_until_nul(&stack[..=rel.len()]).expect("NUL written at rel.len()");
        stat_rel(trimmed)?
    } else {
        let mut heap = Vec::with_capacity(rel.len() + 1);
        heap.extend_from_slice(rel);
        heap.push(0);
        let trimmed = CStr::from_bytes_until_nul(&heap).expect("NUL written at end");
        stat_rel(trimmed)?
    };
    Ok((st, rel.is_empty()))
}

/// Whether a descriptor's file is the root of the mount it is on: the
/// descriptor form of [`generic_statat_root`]'s answer, which has no path to
/// trim and asks the mount for its root's inode instead.
pub fn generic_fd_is_mount_root(fd: &ffi::fd, st: &ffi::statbuf) -> bool {
    let Some(mount) = fd.mount() else {
        return false;
    };
    let root = mount.fs.and_then(|fs| fs.stat(mount, c""));
    matches!(root, Some(Ok(r)) if r.inode == st.inode && st.mount_id == mount.id)
}
