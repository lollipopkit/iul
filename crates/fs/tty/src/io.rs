//! Terminal input, output, read, write, and poll behavior.

use super::*;

// ---------------------------------------------------------------------------
// Input.

/// Feed bytes in from the driver side: the console's reader thread, or the
/// other end of a pty. Answers how many were taken.
///
/// The loop is here and the decisions are in `crates/fs/ldisc`. What is left
/// is the two things the discipline cannot do: wait for room in a way a guest
/// signal can interrupt, and signal a process group.
pub fn input(tty: &Arc<Tty>, bytes: &[u8], blocking: bool) -> isize {
    feed(tty, bytes, blocking, true, |byte| ([byte, 0], 1))
}

/// [`input`], with each byte becoming what `expand` makes of it on the way: up
/// to two, and how many. The answer counts what the *caller* gave.
///
/// The two are taken together or not at all, so a write that stops at a
/// newline has not sent half of it. When `identity` is true (`expand` maps
/// every byte to itself) and the discipline is in raw passthrough mode, whole
/// slices are copied straight into the ring buffer.
fn feed(
    tty: &Arc<Tty>,
    bytes: &[u8],
    blocking: bool,
    identity: bool,
    expand: impl Fn(u8) -> ([u8; 2], usize),
) -> isize {
    let mut done = 0usize;
    let mut err = 0isize;
    // Accumulated rather than sent: sending needs pids_lock, and this holds
    // the terminal's lock, which is below it in the order.
    let mut signals: u64 = 0;
    let mut wake = false;
    // A signal character throws away what was queued and an erase takes some of
    // it back, which is room for somebody else's write.
    let mut freed = false;
    let mut echo: Vec<u8> = Vec::new();

    let mut state = tty.lock();
    // Hung up and not opened since: there is no reader, and what arrives
    // is dropped -- a master writing into a slave `vhangup` took away
    // gets its count back and the bytes go nowhere, as on Linux.
    if state.hung_up || tty.is_external_closed() {
        return bytes.len() as isize;
    }
    let generation = state.generation;
    'bytes: while done < bytes.len() {
        if identity {
            let termios = state.termios;
            if let Some(taken) = state.ldisc.input_raw_slice(&termios, &bytes[done..]) {
                if taken > 0 {
                    done += taken;
                    wake = true;
                    continue;
                }
                err = EAGAIN as isize;
                if !blocking {
                    break 'bytes;
                }
                if std::mem::take(&mut wake) {
                    drop(state);
                    tty.notify_produced();
                    tty.wake_pollers(POLL_READ);
                    state = tty.lock();
                } else if state.wait(CONSUMED, None) == Woke::Interrupted {
                    err = EINTR as isize;
                    break 'bytes;
                }
                if state.hung_up || state.generation != generation || tty.is_external_closed() {
                    return bytes.len() as isize;
                }
                continue;
            }
        }
        let byte = bytes[done];
        let (made, n) = expand(byte);
        for (i, &ch) in made[..n].iter().enumerate() {
            loop {
                // Room for both of two before the first of them goes in.
                let step = if n == 2 && i == 0 && state.ldisc.buffer.room() < 2 {
                    Step::NeedRoom
                } else {
                    let termios = state.termios;
                    let queued = state.ldisc.buffer.len();
                    let step = state.ldisc.input(&termios, ch);
                    freed |= state.ldisc.buffer.len() < queued;
                    step
                };
                match step {
                    Step::Consumed(outcome) => {
                        if outcome.signal != 0 && state.jobctl.fg_group() != 0 {
                            signals |= 1u64 << (outcome.signal.clamp(1, 64) - 1);
                        }
                        wake |= outcome.wake;
                        break;
                    }
                    Step::NeedRoom => {
                        // Full. A reader has to take something before this byte
                        // fits.
                        err = EAGAIN as isize;
                        if !blocking {
                            break 'bytes;
                        }
                        if std::mem::take(&mut wake) {
                            // And has to be told there is something: it may be
                            // waiting for exactly that. This waited for it
                            // without saying so, and a write longer than the
                            // buffer and the read it was for stopped each other.
                            drop(state);
                            tty.notify_produced();
                            tty.wake_pollers(POLL_READ);
                            state = tty.lock();
                        } else if state.wait(CONSUMED, None) == Woke::Interrupted {
                            err = EINTR as isize;
                            break 'bytes;
                        }
                        if state.hung_up || state.generation != generation || tty.is_external_closed() {
                            return bytes.len() as isize;
                        }
                    }
                }
            }
        }
        done += 1;
    }
    // Taken under the lock and written without it: for a pty the write is
    // the *other* end's input path, which takes the other end's lock, and
    // doing that under this one deadlocked.
    echo.append(&mut state.ldisc.take_echo());
    let fg_group = state.jobctl.fg_group();
    drop(state);

    if wake {
        tty.notify_produced();
        tty.wake_pollers(POLL_READ);
    }
    if !echo.is_empty() {
        write_out(tty, &echo, false, 0);
    }
    if freed {
        tty.made_room();
    }
    if fg_group != 0 {
        for sig in 1..=64 {
            if signals & (1u64 << (sig - 1)) != 0 {
                task().signal_group(fg_group, sig as c_int);
            }
        }
    }

    if done > 0 { done as isize } else { err }
}

/// Send bytes to whatever is on the other side of this terminal, through its
/// output processing. Answers how many **of `bytes`** went, which is not how
/// many arrived: a newline is two on the way out.
fn write_out(tty: &Arc<Tty>, bytes: &[u8], blocking: bool, oflags: u32) -> isize {
    let driver = |write: &dyn Fn(&[u8]) -> isize| {
        if oflags & OPOST == 0 {
            {
                let mut state = tty.lock();
                if state.split_nl {
                    state.split_nl = false;
                }
            }
            let sent = write(bytes);
            let Ok(sent) = usize::try_from(sent) else {
                return sent;
            };
            return if sent == 0 || sent >= bytes.len() {
                bytes.len() as isize
            } else {
                sent as isize
            };
        }
        let onlcr = oflags & (OPOST | ONLCR) == (OPOST | ONLCR);
        let skip_cr = {
            let mut state = tty.lock();
            let had = state.split_nl;
            if had && (!onlcr || bytes.first() != Some(&b'\n')) {
                state.split_nl = false;
            }
            had && onlcr && bytes.first() == Some(&b'\n')
        };
        let mut made = Vec::with_capacity(bytes.len());
        for (i, &b) in bytes.iter().enumerate() {
            if i == 0 && skip_cr {
                made.push(b'\n');
            } else {
                let (exp, n) = output(oflags, b);
                made.extend_from_slice(&exp[..n]);
            }
        }
        let sent = write(&made);
        let Ok(sent) = usize::try_from(sent) else {
            return sent;
        };
        if sent == 0 || sent >= made.len() {
            if skip_cr {
                tty.lock().split_nl = false;
            }
            return bytes.len() as isize;
        }
        if skip_cr {
            tty.lock().split_nl = false;
        }
        let (mut went, boundary) = whole_bytes_boundary(oflags, bytes, sent, skip_cr);
        if boundary > sent {
            if went == 0 {
                let tail = &made[sent..boundary];
                let rest = write(tail);
                if rest >= 0 && (rest == 0 || rest as usize >= tail.len()) {
                    went = whole_bytes_boundary(oflags, bytes, boundary, skip_cr).0;
                } else {
                    tty.lock().split_nl = true;
                }
            } else {
                tty.lock().split_nl = true;
            }
        }
        if went > 0 { went as isize } else { EAGAIN as isize }
    };
    if let Some(write) = tty.external {
        return driver(&|made| write(tty, made, blocking) as isize);
    }
    match tty.kind {
        Kind::Console => match console() {
            Some(console) => driver(&|made| console.write(tty.num, made)),
            // No console driver bound: the bytes are accepted and dropped,
            // which is what a build with no host terminal does.
            None => bytes.len() as isize,
        },
        // A write to one end of a pty is input to the other.
        Kind::PtyMaster | Kind::PtySlave => match tty.other() {
            // The other end can be gone: a write drops the terminal's lock
            // before getting here, so one that has already passed the hung-up
            // check can arrive afterwards.
            None => EIO as isize,
            Some(other) => {
                feed(&other, bytes, blocking, oflags & OPOST == 0, |byte| {
                    output(oflags, byte)
                })
            }
        },
    }
}

/// How many caller bytes are completely covered by `sent` expanded bytes, and
/// the expanded offset ending the partially-written character if `sent` split
/// a 2-byte sequence (equal to `sent` if it ended on a boundary).
fn whole_bytes_boundary(oflags: u32, bytes: &[u8], sent: usize, skip_cr: bool) -> (usize, usize) {
    let mut out = 0;
    for (i, &byte) in bytes.iter().enumerate() {
        let n = if i == 0 && skip_cr { 1 } else { output(oflags, byte).1 };
        if out + n > sent {
            let boundary = if out < sent { out + n } else { sent };
            return (i, boundary);
        }
        out += n;
    }
    (bytes.len(), sent)
}

/// Output processing, a byte at a time: what one becomes, and how many of the
/// two that is.
fn output(oflags: u32, byte: u8) -> ([u8; 2], usize) {
    if oflags & OPOST == 0 {
        return ([byte, 0], 1);
    }
    match byte {
        b'\r' if oflags & ONLRET != 0 => ([0, 0], 0),
        b'\r' if oflags & OCRNL != 0 => ([b'\n', 0], 1),
        b'\n' if oflags & ONLCR != 0 => (*b"\r\n", 2),
        other => ([other, 0], 1),
    }
}

// ---------------------------------------------------------------------------
// The background rules a read, a write and an ioctl share.

/// Returns 0 to carry on, or a negative guest errno.
///
/// `pids_lock` is taken above the terminal's own, and this function takes it
/// itself rather than requiring one from the caller: the cheap answer below
/// settles every foreground read without it, so the common path pays nothing.
/// `reopened` says the slow path ran, which is what tells the caller that
/// everything decided before the gap has to be decided again after it.
fn background_check(tty: &Arc<Tty>, sig: c_int, reopened: &mut bool) -> c_int {
    *reopened = false;
    // The cheap answer first, and without pids_lock. It settles every read an
    // interactive terminal ever does: the caller is in the foreground group.
    // Taking the kernel-wide lock on every one of them cost 4.6x under load --
    // see tests/guest/src/bin/tty_bench.rs.
    let settings = tty.settings_side();
    {
        // Asked *before* the terminal's lock, not under it. The answer comes
        // from the process layer and that layer takes a lock of its own -- the
        // one `set_controlling` holds while it calls `tty_claim`, which wants
        // this one. Two threads of a single process are enough to close that
        // cycle: one reading a terminal it does not control while the other
        // does TIOCSCTTY. See the note above `is_controlling_terminal`.
        let is_current = is_controlling_terminal(&settings);
        let state = settings.lock();
        if !state.jobctl.access_needs_orphan(is_current, task().pgid()) {
            return 0;
        }
    }
    *reopened = true;
    crate::ops::with_pids_lock(|pids| {
        let pgid = task().pgid();
        let orphaned = task().orphaned(pids, pgid);
        let is_current = is_controlling_terminal(&settings);
        let state = settings.lock();
        let ignored = task().ignores(sig);
        let which = if sig == SIGTTIN { Sig::Ttin } else { Sig::Ttou };
        match state
            .jobctl
            .access(is_current, pgid, which, ignored, orphaned)
        {
            Access::Allow => 0,
            Access::Eio => EIO,
            Access::Stop => {
                // The whole process group, as Linux's kill_pgrp does, so a
                // background job of several processes stops together rather
                // than one at a time as each reaches the terminal.
                drop(state);
                task().signal_group_locked(pids, pgid, sig);
                EINTR
            }
        }
    })
}

/// Whether this terminal is the calling process's controlling one.
///
/// **Never call this holding the terminal's own lock.** It asks the process
/// layer, which takes the lock over a thread group's controlling-terminal
/// field, and the call that *sets* that field holds that lock while it calls
/// `tty_claim` -- which takes this terminal's. Two threads of one process close
/// the cycle: one reading a terminal it does not control, one doing
/// `TIOCSCTTY`.
///
/// `tools/lock-order.py` cannot see it: one of the two locks is Rust's. Read
/// rather than reproduced -- the window is two mutex acquisitions wide and no
/// test has produced it -- so this is a rule the callers keep, and three of
/// them were not keeping it.
///
/// The answer is advisory either way: nothing stops the terminal changing hands
/// between this call and whatever is decided from it, which is as true of the
/// callers that already asked outside the lock.
pub(crate) fn is_controlling_terminal(tty: &Arc<Tty>) -> bool {
    // SAFETY: `tty` is live for the length of the call.
    task().is_controlling(crate::ops::TtyId::of(tty))
}

// ---------------------------------------------------------------------------
// Reading.

/// Returns how many bytes were written into `out`, or a negative guest errno.
///
/// A master whose slave has closed answers what is queued and then `EIO`,
/// from [`read_canonical`] and [`read_raw`]; it answered end of file at once
/// until 2026-11-12, dropping whatever the slave wrote last.
pub fn read(open: &Open, out: &mut [u8], nonblock: bool) -> isize {
    let tty = open.tty();
    // A read from a hung-up description is end of file, not an error.
    if open.hung_up() || out.is_empty() {
        return 0;
    }

    let mut reopened = false;
    let err = background_check(tty, SIGTTIN, &mut reopened);
    if err < 0 {
        return err as isize;
    }

    let mut state = tty.lock();
    // Asked again under the lock that a hangup takes, so a hangup in the gap
    // above is not missed.
    let generation = open.generation();
    if state.generation != generation {
        return 0;
    }

    // Unified loop so a `TCSETS` changing `ICANON`, `VMIN` or `VTIME` while a
    // reader is blocked takes effect on the very next wakeup.
    let mut raw_since: Option<(usize, Instant)> = None;
    let (total, consumed) = loop {
        if state.generation != generation {
            return 0;
        }
        let packet = tty.kind == Kind::PtyMaster && state.packet_mode;
        if packet && state.packet_flags != 0 {
            out[0] = std::mem::replace(&mut state.packet_flags, 0);
            return 1;
        }
        let payload = if packet { &mut out[1..] } else { &mut out[..] };

        if state.termios.lflags & ICANON != 0 {
            raw_since = None;
            if let Some(mut line) = state.ldisc.buffer.canon_len() {
                // A line ending in a null byte was terminated by end of file,
                // which is not part of what the reader asked for.
                let ended_with_eof = line > 0 && state.ldisc.buffer.at(line - 1) == Some(0);
                if ended_with_eof {
                    line -= 1;
                }
                let take = payload.len().min(line);
                let taken = state.ldisc.buffer.read(&mut payload[..take]);
                let mut consumed = taken > 0;
                // Consume the EOF marker only when this read finished the line
                // it terminated; do not swallow a standalone EOF belonging to
                // the following line (e.g. `abc\n` followed by Ctrl-D).
                if ended_with_eof && taken == line {
                    let mut dummy = [0u8; 1];
                    consumed |= state.ldisc.buffer.read(&mut dummy) > 0;
                }
                if line == 0 {
                    break (0, consumed);
                }
                let total = if packet {
                    out[0] = 0;
                    1 + taken
                } else {
                    taken
                };
                break (total, consumed);
            }
            if tty.half_closed_master() {
                return EIO as isize;
            }
            if nonblock {
                return EAGAIN as isize;
            }
            let woke = state.wait(PRODUCED, None);
            if state.generation != generation {
                return 0;
            }
            if woke == Woke::Interrupted {
                return EINTR as isize;
            }
        } else {
            let min = state.termios.cc[VMIN] as usize;
            let time = state.termios.cc[VTIME] as u64;
            let time = (time != 0).then(|| Duration::from_millis(time * 100));
            // Never more than the caller has room for; for a 1-byte `TIOCPKT`
            // read (`payload.is_empty()`), wait for at least 1 queued byte.
            let enough = if payload.is_empty() {
                1
            } else {
                min.min(payload.len()).max(1)
            };

            let len = state.ldisc.buffer.len();
            let (finish, wait_left) = if len >= enough {
                (Some(None), None)
            } else if tty.half_closed_master() {
                (Some(Some(EIO)), None)
            } else if min == 0 && time.is_none() {
                (Some(None), None)
            } else if nonblock {
                (Some(Some(EAGAIN)), None)
            } else {
                // What the time runs from: the last byte to arrive, or the call.
                let since = match raw_since {
                    Some((prev, t)) if prev == len => (prev, t),
                    _ => {
                        let now = (len, Instant::now());
                        raw_since = Some(now);
                        now
                    }
                };
                match time {
                    Some(limit) if min == 0 || len > 0 => match limit.checked_sub(since.1.elapsed())
                    {
                        Some(left) if !left.is_zero() => (None, Some(left)),
                        _ => (Some(None), None),
                    },
                    _ => (None, None),
                }
            };

            let ended = match finish {
                Some(e) => e,
                None => {
                    let woke = state.wait(PRODUCED, wait_left);
                    if state.generation != generation {
                        return 0;
                    }
                    if woke == Woke::Interrupted {
                        Some(EINTR)
                    } else {
                        continue;
                    }
                }
            };

            let avail = state.ldisc.buffer.len();
            if let Some(err) = ended
                && avail == 0
            {
                return err as isize;
            }
            if avail == 0 {
                break (0, false);
            }
            let take = payload.len().min(avail);
            let taken = state.ldisc.buffer.read(&mut payload[..take]);
            let total = if packet {
                out[0] = 0;
                1 + taken
            } else {
                taken
            };
            break (total, taken > 0);
        }
    };
    drop(state);
    if consumed {
        tty.made_room();
    }
    total as isize
}

// ---------------------------------------------------------------------------
// Writing.

/// A master whose slave has closed is written as usual: the bytes wait in
/// the slave for whoever opens it next, as Linux's do.
pub fn write(open: &Open, bytes: &[u8], nonblock: bool) -> isize {
    let tty = open.tty();
    let oflags = {
        let state = tty.lock();
        if state.generation != open.generation() {
            return EIO as isize;
        }
        state.termios.oflags
    };

    // TOSTOP is what makes a *write* from a background group stop it, the way
    // a read always does. It was defined and read by nothing, so `stty tostop`
    // changed nothing at all.
    if tty.settings_side().lock().termios.lflags & TOSTOP != 0 {
        let mut reopened = false;
        let err = background_check(tty, SIGTTOU, &mut reopened);
        if err < 0 {
            return err as isize;
        }
        if reopened && open.hung_up() {
            return EIO as isize;
        }
    }

    // With the terminal's lock dropped: for a pty the driver's write is the
    // other end's input path. What it answers is how much went, and it may be
    // less than was asked -- the whole length was reported whatever happened,
    // so a program that handles a short write correctly lost the rest anyway.
    write_out(tty, bytes, !nonblock, oflags)
}

// ---------------------------------------------------------------------------
// Polling.

/// A hung-up description is readable, writable, in error and hung up, which
/// is Linux's `hung_up_tty_poll`. A master whose slave has closed is
/// `POLLHUP`, and readable only while something is queued (`n_tty_poll`).
pub fn poll(open: &Open) -> c_int {
    let tty = open.tty();
    if open.hung_up() {
        return POLL_READ | POLL_WRITE | POLL_ERR | POLL_HUP;
    }
    let mut types = 0;
    if has_room(tty) {
        types |= POLL_WRITE;
    }
    // Asked without this terminal's lock held: it takes the *slave's*, and
    // this may be the master's.
    if tty.half_closed_master() {
        types |= POLL_HUP;
    }
    let state = tty.lock();
    if state.is_readable() {
        types |= POLL_READ;
    }
    if tty.kind == Kind::PtyMaster && state.packet_flags != 0 {
        types |= POLL_PRI;
    }
    types
}

/// Is there room for a write?
///
/// For a pty a write goes to the *other* end's line discipline, and when that
/// buffer is full the write waits on the other end. So writability is a
/// question about the other end -- and this used to answer it with an
/// unconditional POLL_WRITE under a comment saying it was wrong. A program that
/// polls before writing, which is the whole point of polling, was told to go
/// ahead and then blocked.
///
/// **try_lock, not lock.** The only nesting of two terminal locks allowed is
/// master then slave, and the slave's poll would need the reverse. Failing to
/// take it answers "writable", which is what the code did unconditionally
/// before, so a momentary contention costs the old behaviour for one poll.
///
/// Room for **two** bytes, whatever the output flags say now. A newline is two
/// to a terminal with `ONLCR`, and [`feed`] takes both or neither, so with one
/// byte free this said go ahead and the write answered `EAGAIN`: a program that
/// believes `poll` asked again, for ever.
fn has_room(tty: &Arc<Tty>) -> bool {
    if !tty.kind.is_pty() {
        return true; // a console: the write goes to the host and does not queue
    }
    let Some(other) = tty.other() else {
        return true; // hung up; the write fails rather than blocking
    };
    match other.try_lock() {
        Some(state) => state.ldisc.buffer.room() >= 2,
        None => true,
    }
}
