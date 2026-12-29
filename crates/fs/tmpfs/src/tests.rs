//! Tests for tmpfs path lookup and parent resolution.

use super::*;

fn root() -> Arc<Dirent> {
    Dirent::new_root(Inode::new(S_IFDIR | 0o777, 0, 0, 0))
}

#[test]
fn empty_path_is_the_mount_root() {
    let root = root();
    assert!(Arc::ptr_eq(&lookup(&root, b"").unwrap(), &root));
}

#[test]
fn components_match_path_next_component() {
    let got: Vec<&[u8]> = components(b"/a/b").collect();
    assert_eq!(got, vec![&b"a"[..], b"b"]);
    // A lone slash yields one empty component, matching no name — the same
    // as the C, where it produced an empty `component` buffer.
    assert_eq!(components(b"/").collect::<Vec<_>>(), vec![&b""[..]]);
    // The empty path yields nothing: it is the mount root.
    assert_eq!(components(b"").count(), 0);
}

#[test]
fn lookup_descends_and_reports_missing_names() {
    let root = root();
    let dir = link_into(&root, b"dir", Inode::new(S_IFDIR | 0o755, 0, 0, 0)).unwrap();
    link_into(&dir, b"file", Inode::new(S_IFREG | 0o644, 0, 0, 0)).unwrap();

    assert_eq!(lookup(&root, b"/dir/file").unwrap().name(), b"file");
    assert_eq!(lookup(&root, b"/dir/nope").unwrap_err(), ENOENT);
    // Descending through a regular file is ENOTDIR, not ENOENT.
    assert_eq!(lookup(&root, b"/dir/file/x").unwrap_err(), ENOTDIR);
}

#[test]
fn an_overlong_component_is_enametoolong() {
    let root = root();
    let mut path = vec![b'/'];
    path.extend(std::iter::repeat_n(b'x', MAX_NAME + 1));
    assert_eq!(lookup(&root, &path).unwrap_err(), ENAMETOOLONG);
}

#[test]
fn lookup_parent_splits_the_last_component() {
    let root = root();
    let dir = link_into(&root, b"dir", Inode::new(S_IFDIR | 0o755, 0, 0, 0)).unwrap();
    let (parent, name) = lookup_parent(&root, b"/dir/new").unwrap();
    assert!(Arc::ptr_eq(&parent, &dir));
    assert_eq!(name, b"new");
    assert_eq!(lookup_parent(&root, b"/dir/").unwrap_err(), EEXIST);
}

fn mounted() -> ffi::mount {
    let mut m = ffi::mount::default();
    assert_eq!(tmpfs_mount(&mut m), 0);
    m
}

#[test]
fn truncate_updates_mtime_even_when_size_is_unchanged() {
    let m = mounted();
    let fd = tmpfs_open(&m, c"/f", (ffi::O_RDWR_ | ffi::O_CREAT_) as c_int, 0o644).unwrap();
    fd.set_flags(ffi::O_RDWR_);
    assert_eq!(tmpfs_write(&fd, b"abc"), 3);

    let old = Timespec { sec: 1000, nsec: 0 };
    {
        let mut body = lock(&fd_state(&fd).unwrap().dirent.inode.body);
        body.mtime = old;
        body.ctime = old;
    }
    assert_eq!(tmpfs_fsetattr(&fd, ffi::Attr::Size(3)), 0);
    let st = tmpfs_fstat(&fd).unwrap();
    assert_ne!(st.mtime, old.sec, "same-size ftruncate must update mtime");
    assert_ne!(st.ctime, old.sec, "same-size ftruncate must update ctime");

    {
        let mut body = lock(&fd_state(&fd).unwrap().dirent.inode.body);
        body.mtime = old;
        body.ctime = old;
    }
    assert_eq!(tmpfs_fsetattr(&fd, ffi::Attr::Size(1)), 0);
    let st = tmpfs_fstat(&fd).unwrap();
    assert_eq!(st.size, 1);
    assert_ne!(st.mtime, old.sec, "shrinking ftruncate must update mtime");
}

#[test]
fn directory_lseek_rejects_negative_and_reports_nonnegative_eof_cookie() {
    let m = mounted();
    let dir = tmpfs_open(&m, c"", ffi::O_RDONLY_ as c_int, 0).unwrap();

    assert_eq!(
        tmpfs_lseek(&dir, -1, ffi::LSEEK_SET as c_int),
        EINVAL as ffi::off_t_,
        "negative SEEK_SET on a directory must return EINVAL"
    );
    assert_eq!(
        tmpfs_lseek(&dir, -4096, ffi::LSEEK_SET as c_int),
        EINVAL as ffi::off_t_,
        "negative SEEK_SET -4096 must return EINVAL"
    );
    assert_eq!(
        tmpfs_lseek(&dir, -1, ffi::LSEEK_CUR as c_int),
        EINVAL as ffi::off_t_,
        "SEEK_CUR below zero must return EINVAL"
    );

    // Drain `.` and `..` to reach DirPos::End.
    while tmpfs_readdir(&dir).unwrap().is_some() {}
    let eof_pos = tmpfs_lseek(&dir, 0, ffi::LSEEK_CUR as c_int);
    assert!(
        eof_pos >= 0,
        "SEEK_CUR at directory EOF must be non-negative (not -1/EPERM), got {eof_pos}"
    );
    assert_eq!(
        tmpfs_lseek(&dir, 1, ffi::LSEEK_CUR as c_int),
        EINVAL as ffi::off_t_,
        "SEEK_CUR past directory EOF must return EINVAL"
    );
}

#[test]
fn concurrent_o_creat_without_o_excl_never_fails_with_eexist() {
    use std::sync::Barrier;
    use std::sync::atomic::{AtomicUsize, Ordering};

    let m = mounted();
    let threads = 8;
    let barrier = Barrier::new(threads);
    let failures = AtomicUsize::new(0);
    std::thread::scope(|s| {
        for _ in 0..threads {
            s.spawn(|| {
                for i in 0..500 {
                    let name = std::ffi::CString::new(format!("/race-{i}")).unwrap();
                    barrier.wait();
                    if tmpfs_open(&m, &name, (ffi::O_RDWR_ | ffi::O_CREAT_) as c_int, 0o644).is_err()
                    {
                        failures.fetch_add(1, Ordering::Relaxed);
                    }
                }
            });
        }
    });
    assert_eq!(
        failures.load(Ordering::Relaxed),
        0,
        "concurrent O_CREAT without O_EXCL must never fail with EEXIST"
    );
}
