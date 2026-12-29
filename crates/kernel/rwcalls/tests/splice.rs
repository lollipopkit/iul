//! `splice(2)` semantics: negative offsets, pipe-to-pipe transfers, and
//! `SPLICE_F_NONBLOCK` on blocking pipe descriptors.

use asbestos_gadgets as _;
use iul as _;

use std::ffi::c_int;
use std::sync::mpsc;
use std::time::Duration;

use guest_errno::Errno;
use mmapcalls::sys_mmap64;
use rwcalls::{ffi, sys_read, sys_splice, sys_write};

const SPLICE_F_NONBLOCK: u32 = 2;

fn boot_tmpfs() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        // SAFETY: `tmpfs` is a static filesystem handle and the source is empty.
        assert_eq!(unsafe { kernel_boot::mount_root(&tmpfs::tmpfs, c"/tmp".as_ptr()) }, 0);
        assert_eq!(kernel_boot::become_first_process(), 0);
    });
}

fn guest_buf(bytes: &[u8]) -> u64 {
    let addr = sys_mmap64(
        0,
        4096,
        ffi::P_READ | ffi::P_WRITE,
        ffi::MMAP_PRIVATE | ffi::MMAP_ANONYMOUS,
        -1,
        0,
    )
    .expect("mmap") as u64;
    if !bytes.is_empty() {
        assert_eq!(usercopy::usermem::write_current(addr, bytes), 0);
    }
    addr
}

fn make_pipe() -> (c_int, c_int) {
    let (rd, wr) = pipecalls::pair(0);
    let r = fs_fdobj::f_install(rd, 0);
    let w = fs_fdobj::f_install(wr, 0);
    assert!(r >= 0 && w >= 0);
    (r, w)
}

fn make_file(name: &std::ffi::CStr, data: &[u8]) -> c_int {
    let fd = fs_generic::generic_openat(
        ffi::At::Pwd,
        name,
        (ffi::O_RDWR_ | ffi::O_CREAT_ | ffi::O_TRUNC_) as c_int,
        0o644,
    )
    .expect("open tmpfs file");
    let no = fs_fdobj::f_install(fd, 0);
    assert!(no >= 0);
    if !data.is_empty() {
        let buf = guest_buf(data);
        assert_eq!(sys_write(no, buf, data.len() as u64), Ok(data.len() as i64));
    }
    no
}

#[test]
fn splice_rejects_negative_offsets_and_supports_pipe_to_pipe_and_nonblock() {
    boot_tmpfs();

    // 1. Negative explicit offset on either regular-file end must be EINVAL.
    let file = make_file(c"/splice_neg", b"hello");
    let (p_r, p_w) = make_pipe();
    let payload = guest_buf(b"world");
    assert_eq!(sys_write(p_w, payload, 5), Ok(5));

    for neg in [-1i64, -4096i64] {
        let off_addr = guest_buf(&neg.to_le_bytes());
        assert_eq!(
            sys_splice(file, off_addr, p_w, 0, 4, 0),
            Err(Errno::EINVAL),
            "negative in_off {neg} must fail with EINVAL"
        );
        assert_eq!(
            sys_splice(p_r, 0, file, off_addr, 4, 0),
            Err(Errno::EINVAL),
            "negative out_off {neg} must fail with EINVAL"
        );
    }

    // 2. Same-pipe splice must be EINVAL; different-pipe splice must succeed.
    assert_eq!(
        sys_splice(p_r, 0, p_w, 0, 4, 0),
        Err(Errno::EINVAL),
        "splicing a pipe into itself must be EINVAL"
    );
    let (p2_r, p2_w) = make_pipe();
    assert_eq!(
        sys_splice(p_r, 0, p2_w, 0, 5, 0),
        Ok(5),
        "splicing between two different pipes must move bytes"
    );
    let out_buf = guest_buf(&[]);
    assert_eq!(sys_read(p2_r, out_buf, 5), Ok(5));
    let mut got = [0u8; 5];
    assert_eq!(usercopy::usermem::read_current(out_buf, &mut got), 0);
    assert_eq!(&got, b"world");

    // 3. SPLICE_F_NONBLOCK on an empty blocking pipe must return EAGAIN, not block.
    // Run a watchdog thread that closes the write end if splice blocks so a RED
    // run fails cleanly instead of hanging.
    let (tx, rx) = mpsc::channel();
    let (wd_r, wd_w) = pipecalls::pair(0);
    let wd_r_no = fs_fdobj::f_install(wd_r, 0);
    let watchdog = std::thread::spawn(move || {
        if rx.recv_timeout(Duration::from_millis(200)).is_err() {
            // Unblock a buggy blocking splice by closing the write end.
            drop(wd_w);
        }
    });
    let res = sys_splice(wd_r_no, 0, file, 0, 4, SPLICE_F_NONBLOCK);
    let _ = tx.send(());
    watchdog.join().unwrap();
    assert_eq!(
        res,
        Err(Errno::EAGAIN),
        "SPLICE_F_NONBLOCK on an empty blocking pipe must return EAGAIN"
    );

    // 4. SPLICE_F_NONBLOCK from a non-empty pipe to a full pipe must return EAGAIN
    // without losing bytes from the source pipe.
    let (src_r, src_w) = make_pipe();
    let (dst_r, dst_w) = make_pipe();
    let four = guest_buf(b"ABCD");
    assert_eq!(sys_write(src_w, four, 4), Ok(4));
    // Fill dst pipe completely (default capacity 65536).
    let zeros = guest_buf(&[0u8; 4096]);
    for _ in 0..16 {
        assert_eq!(sys_write(dst_w, zeros, 4096), Ok(4096));
    }
    assert_eq!(
        sys_splice(src_r, 0, dst_w, 0, 4, SPLICE_F_NONBLOCK),
        Err(Errno::EAGAIN),
        "splicing into a full pipe with SPLICE_F_NONBLOCK must return EAGAIN"
    );
    let check = guest_buf(&[]);
    assert_eq!(
        sys_read(src_r, check, 4),
        Ok(4),
        "source pipe must retain its bytes after EAGAIN"
    );
    let mut kept = [0u8; 4];
    assert_eq!(usercopy::usermem::read_current(check, &mut kept), 0);
    assert_eq!(&kept, b"ABCD");

    // 5. SPLICE_F_NONBLOCK from file to full blocking pipe must return EAGAIN
    // and leave the explicit input offset unchanged.
    let zero_off = guest_buf(&0i64.to_le_bytes());
    assert_eq!(
        sys_splice(file, zero_off, dst_w, 0, 4, SPLICE_F_NONBLOCK),
        Err(Errno::EAGAIN),
        "splicing a file into a full blocking pipe with SPLICE_F_NONBLOCK must return EAGAIN"
    );
    let mut off_after = [0u8; 8];
    assert_eq!(usercopy::usermem::read_current(zero_off, &mut off_after), 0);
    assert_eq!(i64::from_le_bytes(off_after), 0);

    for fd in [file, p_r, p_w, p2_r, p2_w, wd_r_no, src_r, src_w, dst_r, dst_w] {
        fs_fdobj::f_close(fd);
    }
}
