//! System V semaphore batch operations and waiting.

use super::*;
use std::time::Duration;
use strace::strace;
use usercopy::GuestMem;
use util_guestlock::Woke;

// -------------------------------------------------------------------- semop

pub fn sys_semop(id: i32, ops_addr: u64, nsops: u64) -> Result<(), Errno> {
    semop_inner(id, ops_addr, nsops, None)
}

/// `semtimedop`. The timeout is a `struct timespec` in guest memory, or null
/// for none -- which is exactly `semop`.
pub fn sys_semtimedop(
    id: i32,
    ops_addr: u64,
    nsops: u64,
    ts_addr: u64,
) -> Result<(), Errno> {
    let timeout = if ts_addr == 0 {
        None
    } else {
        let mut buf = [0u8; 16];
        if GuestMem.read(ts_addr, &mut buf) != 0 {
            return Err(Errno::EFAULT);
        }
        let secs = i64::from_le_bytes(buf[0..8].try_into().unwrap());
        let nanos = i64::from_le_bytes(buf[8..16].try_into().unwrap());
        if secs < 0 || !(0..1_000_000_000).contains(&nanos) {
            return Err(Errno::EINVAL);
        }
        Some(Duration::new(secs as u64, nanos as u32))
    };
    semop_inner(id, ops_addr, nsops, timeout)
}

fn semop_inner(
    id: i32,
    ops_addr: u64,
    nsops: u64,
    timeout: Option<Duration>,
) -> Result<(), Errno> {
    strace!("semop({id}, {ops_addr:#x}, {nsops})");
    let n = plan::check_nsops(nsops)?;
    let mut bytes = vec![0u8; n * plan::SEMBUF_LEN];
    if GuestMem.read(ops_addr, &mut bytes) != 0 {
        return Err(Errno::EFAULT);
    }
    let ops = plan::decode_ops(&bytes);
    // A batch that only waits for zeroes changes nothing and needs read; one
    // that adjusts anything needs write.
    let want = if plan::alters(&ops) {
        sysvipc::WRITE
    } else {
        sysvipc::READ
    };
    let set = find(id, want)?;
    let pid = taskview::current_tgid();

    // The call's timeout is one deadline. Handing the whole of it to each wait
    // started it again whenever *any* semaphore of the set changed, so on a
    // busy set it never ran out. A length past the end of time is no deadline.
    let deadline = timeout.and_then(|t| util_timeabi::monotonic_ns().checked_add(u64::try_from(t.as_nanos()).ok()?));

    let mut s = set.state.lock();
    // Which specific `(sem_num, wait_zero)` counter this caller incremented
    // while parked, so the exact slot is decremented on every exit or re-block.
    let mut counted: Option<(usize, bool)> = None;
    loop {
        if s.removed {
            uncount(&mut s, &mut counted);
            return Err(Errno::EIDRM);
        }
        let values: Vec<u16> = s.sems.iter().map(|x| x.value).collect();
        match plan::apply(&values, &ops) {
            Err(e) => {
                uncount(&mut s, &mut counted);
                return Err(e);
            }
            Ok(plan::Outcome::Applied(next)) => {
                for (sem, v) in s.sems.iter_mut().zip(next) {
                    if sem.value != v {
                        sem.value = v;
                        sem.pid = pid;
                    }
                }
                s.otime = now();
                uncount(&mut s, &mut counted);
                super::undo::record_undo(id, &ops);
                drop(s);
                set.state.notify(CHANGED);
                return Ok(());
            }
            Ok(plan::Outcome::Blocked { sem_num, wait_zero, nowait }) => {
                if nowait {
                    uncount(&mut s, &mut counted);
                    return Err(Errno::EAGAIN);
                }
                let want_slot = (sem_num, wait_zero);
                if counted != Some(want_slot) {
                    uncount(&mut s, &mut counted);
                    count(&mut s, sem_num, wait_zero);
                    counted = Some(want_slot);
                }
                let left = match deadline {
                    Some(d) => {
                        let now = util_timeabi::monotonic_ns();
                        if now >= d {
                            uncount(&mut s, &mut counted);
                            return Err(Errno::EAGAIN);
                        }
                        Some(Duration::from_nanos(d - now))
                    }
                    None => None,
                };
                match s.wait(CHANGED, left) {
                    Woke::Notified => {}
                    Woke::Interrupted => {
                        uncount(&mut s, &mut counted);
                        return Err(Errno::EINTR);
                    }
                    Woke::TimedOut => {
                        uncount(&mut s, &mut counted);
                        return Err(Errno::EAGAIN);
                    }
                }
            }
        }
    }
}

fn count(s: &mut SetState, sem_num: usize, wait_zero: bool) {
    if let Some(sem) = s.sems.get_mut(sem_num) {
        if wait_zero {
            sem.zcnt += 1;
        } else {
            sem.ncnt += 1;
        }
    }
}

fn uncount(s: &mut SetState, counted: &mut Option<(usize, bool)>) {
    if let Some((sem_num, wait_zero)) = counted.take()
        && let Some(sem) = s.sems.get_mut(sem_num)
    {
        if wait_zero {
            sem.zcnt = sem.zcnt.saturating_sub(1);
        } else {
            sem.ncnt = sem.ncnt.saturating_sub(1);
        }
    }
}
