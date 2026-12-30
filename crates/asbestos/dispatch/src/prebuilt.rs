use super::*;

/// Put `cpu->pc` on the instruction that faulted, rather than on the block it
/// is in.
///
/// # What this is for
///
/// Nothing writes `cpu->pc` from one block to the next, so after a fault it names
/// some earlier block altogether. Everything downstream reads that pc: the
/// `SIGSEGV` handed to the guest carries it in `uc_mcontext.pc`, and
/// `rt_sigreturn` resumes there. Were it the start of the block that faulted, a
/// handler that repairs the page and returns would still run every instruction
/// before the fault again: a store to a counter, a flag or a queue index is
/// silently doubled, and a `sub sp, sp, #N` compounds.
///
/// The gadget's segfault path records the threaded-code cursor in
/// `cpu->fault_code_pc`, which is the one thing only it knows: the fault is not
/// a host `SIGSEGV`, so nothing has been unwound and the cursor is still in a
/// register. `asbestos_gen::guest_pc_at_offset` turns the offset back into a
/// guest address by compiling the block a second time.
///
/// # The block comes from `last_code`
///
/// Every way into a block stores it, and the cursor check ties the two together: a
/// cursor written by the faulting gadget that lands inside that code is proof the
/// block was the one running.
///
/// # Everything is checked rather than assumed
///
/// There has to be a block. The cursor has to lie inside its code, and the
/// re-decode has to reach an instruction at or after the block's start, or the
/// answer is the block's start. A fault that did not come from a memory gadget — a `block_for`
/// failure, a tagged pc, a null pc — never reaches here, and `fault_code_pc` is
/// cleared on every visit so a stale one cannot be believed.
///
/// # Safety
/// Called on the guest thread, between `fiber_enter` returning and anything
/// reading the pc.
#[cold]
#[inline(never)]
pub(super) unsafe fn name_the_faulting_instruction(frame: *mut Frame, tlb: *mut Tlb) {
    let cursor = unsafe { (*frame).cpu.fault_code_pc };
    // Cleared every time, so a later fault of a different kind cannot be given
    // this one's answer.
    unsafe { (*frame).cpu.fault_code_pc = 0 };
    if cursor == 0 {
        return;
    }
    let block = Block::of_code(unsafe { (*frame).last_code });
    if block.is_null() {
        return;
    }
    let (pc, end, used) = unsafe { ((*block).addr, (*block).end_addr(), (*block).used()) };
    let offset = cursor.wrapping_sub(Block::code(block) as u64) as usize / size_of::<u64>();
    let at = if (1..used).contains(&offset) {
        // SAFETY: this thread's TLB, between two blocks; what has the page maps none.
        unsafe { emu_tlb::access::Tlb::new(tlb).code_page(pc) }
            .and_then(|page| asbestos_gen::compile::guest_pc_at_offset(pc, page, offset))
    } else {
        None
    };
    // The block's start is the next best answer.
    unsafe { (*frame).cpu.pc = at.filter(|&at| (pc..=end).contains(&at)).unwrap_or(pc) };
}

// A frame per nesting depth, kept for the life of the thread.
//
// The frame is 48 KB, so allocating one per nested call is a cost
// `prebuilt_call` cannot carry: `spec_outer` calls it once per loop iteration.
// Depth is 1 in every case that exists — a spec_fn running a guest callee —
// and the vector grows if one ever nests further.
//
// Owned since 2026-10-01. The vector held `usize` addresses from
// `libc::calloc` that nothing freed, so a thread that ever ran a nested
// prebuilt call leaked its frames when it exited; the `Box`es go with the
// thread-local now.
thread_local! {
    static NESTED_FRAMES: std::cell::RefCell<Vec<(Box<Frame>, Box<ffi::RetCache>)>> =
        const { std::cell::RefCell::new(Vec::new()) };
}

/// The frame and return cache for nesting `depth` (1 or more), made on first
/// use. Both addresses are stable for the life of the thread: a `Box` does not
/// move when the vector holding it grows.
pub(super) fn nested_frame(depth: u32) -> (*mut Frame, *mut ffi::RetCache) {
    NESTED_FRAMES.with(|f| {
        let mut v = f.borrow_mut();
        while v.len() < depth as usize {
            v.push((Frame::new_boxed(), ffi::RetCache::new_boxed()));
        }
        let (frame, rcache) = &mut v[depth as usize - 1];
        (&raw mut **frame, &raw mut **rcache)
    })
}

struct ActiveJetsam(Vec<*const Asbestos>);

impl ActiveJetsam {
    fn release_all(&mut self) {
        while let Some(asbestos) = self.0.pop() {
            // SAFETY: each entry was pushed on entry to `prebuilt_call`, while
            // the enclosing `Run` holds `(*asbestos).jetsam_lock` for reading
            // and has not unlocked it.
            unsafe { locks::wrlock::read_unlock(&(*asbestos).jetsam_lock) };
        }
    }
}

impl Drop for ActiveJetsam {
    fn drop(&mut self) {
        self.release_all();
    }
}

thread_local! {
    /// Enclosing `Asbestos::jetsam_lock` read holds active while nested inside
    /// [`prebuilt_call`].
    ///
    /// Populated only on the rare `prebuilt_call` boundary (zero overhead on
    /// ordinary syscalls) so `pthread_exit` cleanup and `execve` mm replacement
    /// can release abandoned outer read holds without leaking them (Darwin
    /// `pthread_exit` does not unwind Rust stack frames).
    static ACTIVE_JETSAM: std::cell::RefCell<ActiveJetsam> =
        const { std::cell::RefCell::new(ActiveJetsam(Vec::new())) };
}

/// Release all outer `jetsam_lock` read holds abandoned on this host thread by
/// a nested [`prebuilt_call`] that exited or replaced its address space.
///
/// Safe to call even when no `prebuilt_call` is active or during TLS teardown.
pub fn release_thread_jetsam_locks() {
    let _ = ACTIVE_JETSAM.try_with(|stack| stack.borrow_mut().release_all());
}

struct TrackOuterJetsam(*const Asbestos);

impl TrackOuterJetsam {
    fn push(asbestos: *const Asbestos) -> Self {
        if !asbestos.is_null() {
            let _ = ACTIVE_JETSAM.try_with(|stack| stack.borrow_mut().0.push(asbestos));
        }
        Self(asbestos)
    }
}

impl Drop for TrackOuterJetsam {
    fn drop(&mut self) {
        if !self.0.is_null() {
            let _ = ACTIVE_JETSAM.try_with(|stack| {
                let mut stack = stack.borrow_mut();
                if stack.0.last().copied() == Some(self.0) {
                    stack.0.pop();
                } else if let Some(pos) = stack.0.iter().rposition(|&p| p == self.0) {
                    stack.0.remove(pos);
                }
            });
        }
    }
}

thread_local! {
    /// How many dispatch loops this thread is inside. Zero for the ordinary
    /// case; one while a prebuilt spec_fn is running a guest callee through
    /// [`prebuilt_call`]. Read by `cpu_step_to_interrupt` to decide whether the
    /// TLB's reusable frame is free to use.
    static DEPTH: std::cell::Cell<u32> = const { std::cell::Cell::new(0) };
}

pub(super) fn current_depth() -> u32 {
    DEPTH.with(|d| d.get())
}

/// Whether this thread is currently executing inside a nested [`prebuilt_call`].
pub fn in_prebuilt_call() -> bool {
    DEPTH.try_with(|d| d.get() > 0).unwrap_or(false)
}

/// Unwind out of a nested [`prebuilt_call`] after `execve` replaced the address
/// space, returning control directly to the outer depth-0 `run_loop` with
/// [`crate::INT_EXEC_RESTART`] so repeated `execve`s never leak host stack
/// frames or leave `DEPTH` elevated.
///
/// # Safety
/// Must be called on a guest thread currently inside a nested [`prebuilt_call`]
/// whose depth-0 dispatch entered `gadget_prebuilt_entry` on `outer_frame`,
/// after the old address space has been replaced and all outer `jetsam_lock`
/// holds have been released.
pub unsafe fn abort_prebuilt_exec(outer_frame: *mut Frame) -> ! {
    release_thread_jetsam_locks();
    let _ = DEPTH.try_with(|d| d.set(0));
    // SAFETY: caller guarantees `outer_frame` is the live depth-0 frame whose
    // `jit_exit_sp` points to `fiber_enter`'s saved frame (with `d8-d15` saved
    // immediately below it by `gadget_prebuilt_entry`).
    unsafe { crate::fiber_abort_exec(outer_frame, crate::INT_EXEC_RESTART) }
}

struct DepthGuard;

impl DepthGuard {
    fn enter() -> Self {
        DEPTH.with(|d| d.set(d.get() + 1));
        Self
    }
}

impl Drop for DepthGuard {
    fn drop(&mut self) {
        let _ = DEPTH.try_with(|d| d.set(d.get().saturating_sub(1)));
    }
}

/// Run guest function `target_pc` to completion and answer its result (x0).
///
/// **Mixed execution.** A prebuilt spec_fn — `crates/asbestos/offloadprebuilt`'s
/// third offload mechanism — is host code standing in for one guest function.
/// When it reaches a `bl` or `blr` it cannot call the callee itself, because the
/// callee is still guest code; it calls it *the guest way* through this, which
/// points the callee's return address at [`ffi::PREBUILT_SENTINEL`] and drives
/// the ordinary dispatch loop until the interpreter hands control back with
/// `INT_PREBUILT_RET`. `pc` and the link register are saved and restored so the
/// spec_fn resumes where it was.
///
/// Interrupts other than the sentinel are serviced the way the kernel's run
/// loop would and the nested call continues: a syscall inside the callee is
/// still a syscall.
///
/// # It was missing between 2026-09-06 and 2026-09-08
///
/// `asbestos/asbestos.c` had it, and the declaration in `kernel/native_offload.h`
/// went with the sweep in `docs/changelog/2026-09-06-a-header-declaration-is-not-a-caller.md`
/// — correctly by that check's rule, since the only callers are the offload
/// fixtures and **those have never compiled in this repository**. So the
/// mechanism kept its registry, its sentinel and its unwind, and lost the entry
/// point between them; nothing said so, because the build that would have said
/// so was already broken for a different reason.
///
/// # Safety
/// `cpu` and `tlb` are the running guest's, and this is called from a spec_fn
/// the interpreter entered — so the dispatch loop is re-entered on a thread
/// that is already inside it, which is what the sentinel exists to unwind.
pub unsafe fn prebuilt_call(cpu: *mut Cpu, tlb: *mut Tlb, target_pc: u64) -> u64 {
    // SAFETY: the caller's contract.
    unsafe {
        let save_pc = (*cpu).pc;
        let save_lr = (*cpu).regs[30];

        (*cpu).regs[30] = ffi::PREBUILT_SENTINEL; // the callee returns here
        (*cpu).pc = target_pc;

        let outer_asbestos = Asbestos::of((*(*cpu).mmu).asbestos)
            .map_or(std::ptr::null(), |a| a as *const Asbestos);
        let _outer_jetsam = TrackOuterJetsam::push(outer_asbestos);
        let _depth = DepthGuard::enter();
        loop {
            let interrupt = cpu_step_to_interrupt(cpu, tlb);
            if interrupt == INT_PREBUILT_RET {
                break;
            }
            // A syscall, a timer or a fault fired inside the callee. The outer
            // run loop is not going to see it, so service it here and carry on.
            (*cpu).trapno = interrupt as ffi::dword_t;
            (HANDLE_INTERRUPT.get().expect(
                "crates/asbestos/dispatch: the interrupt hook was never \
                 installed. `become_first_process` does it; an interrupt \
                 inside a prebuilt gadget cannot be serviced without it, and \
                 the outer run loop will not see it either.",
            ))(interrupt);
        }

        drop(_depth);

        let ret = (*cpu).regs[0];
        (*cpu).pc = save_pc;
        (*cpu).regs[30] = save_lr;
        ret
    }
}

/// Dispatch an interrupt that fired *inside* a prebuilt gadget's callee.
///
/// A hook. `crates/kernel/syscalldispatch` owns the dispatcher and depends on
/// this crate through the interpreter it drives, so a dependency either way is
/// a cycle — and this crate is `asbestos`, two layers below `kernel`, so the
/// edge could not be a cargo one whichever direction gave way. It was an
/// `extern "C"` declaration until 2026-09-09.
///
/// **`expect` rather than a default**, as with the two in
/// `crates/kernel/taskcalls`: an interrupt this loop cannot service is one the
/// outer run loop will not see either, so ignoring it spins here for ever.
static HANDLE_INTERRUPT: OnceLock<unsafe fn(c_int)> = OnceLock::new();

/// Install it. `crates/kernel/boot`'s `become_first_process` does, beside the
/// two the run loop needs.
pub fn set_interrupt_hook(f: unsafe fn(c_int)) {
    let _ = HANDLE_INTERRUPT.set(f);
}

/// Whether it is installed — for the test in `crates/kernel/boot`.
pub fn interrupt_hook_installed() -> bool {
    HANDLE_INTERRUPT.get().is_some()
}
