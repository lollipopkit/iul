/*
 * ARM64 Guest Entry/Exit Code
 *
 * This file contains the entry and exit points for transitioning between
 * the host (native) code and the emulated ARM64 guest code.
 *
 * Calling convention matches x86 guest:
 *   fiber_enter(block, frame, tlb)
 *   - x0 = block (pointer to fiber_block)
 *   - x1 = frame (pointer to fiber_frame, contains cpu_state)
 *   - x2 = tlb
 *
 * Register assignments during gadget execution:
 *   _cpu (x1) = pointer to cpu_state within fiber_frame
 *   _left (x26) = blocks until the dispatch loop looks round
 *   _tlb (x2) = pointer to tlb entries
 *   _pc (x28) = instruction pointer (gadget stream)
 *   _tmp (x0) = return value / scratch
 */

#include "gadgets.h"

.text

/*
 * fiber_enter - Enter the fiber (guest) execution context
 *
 * Arguments:
 *   x0 - Pointer to fiber_block
 *   x1 - Pointer to fiber_frame (contains cpu_state at offset 0)
 *   x2 - Pointer to tlb
 *
 * Returns (in x0):
 *   Interrupt number (reason for returning to caller)
 */
.global NAME(fiber_enter)
NAME(fiber_enter):
    // Save callee-saved registers
    stp x18, x19, [sp, #-0x80]!      // 0x80 to make room for original _cpu
    stp x20, x21, [sp, #0x10]
    stp x22, x23, [sp, #0x20]
    stp x24, x25, [sp, #0x30]
    stp x26, x27, [sp, #0x40]
    stp x28, x29, [sp, #0x50]
    str lr, [sp, #0x60]
    str x1, [sp, #0x70]              // Save original _cpu for verification

    // Save SP for crash recovery: signal handler restores SP to this value
    // so fiber_exit can correctly pop the callee-saved register frame.
    mov x8, sp
    str x8, [x1, #LOCAL_jit_exit_sp]

    // Setup gadget instruction pointer from block
    add _pc, x0, #FIBER_BLOCK_code

    // _cpu is already x1 (frame pointer, cpu_state is at offset 0)
    // One address space for as long as it runs: `execve` is a syscall.
    ldr _changes, [x2, #TLB_mmu]
    add _changes, _changes, #MMU_changes

    // _tlb needs to point to TLB_entries
    add _tlb, x2, #TLB_entries
    // Cache block_cache, block_cache_gen, ret_cache and invalidate_gen for branches/returns
    add _bcache, _tlb, #(TLB_block_cache - TLB_entries)
    ldur _bcgen, [_tlb, #(TLB_block_cache_gen - TLB_entries)]
    ldr _invgen, [x1, #LOCAL_invalidate_gen]
    ldr _rcache, [x1, #LOCAL_ret_cache]

    mov _left, #BLOCKS_PER_ENTRY

    // Jump to first gadget (gret equivalent)
    gret

/*
 * fiber_ret - Return from fiber with INT_NONE
 */
.global fiber_ret
fiber_ret:
    mvn w0, wzr       // w0 = -1 (INT_NONE)
    // fallthrough to fiber_exit

/*
 * fiber_exit - Exit the fiber execution context
 *
 * Expected state:
 *   _tmp (x0) = interrupt number to return
 *   _cpu = pointer to cpu_state (already saved if needed)
 *
 * A fault's cursor is not stored here: `fault` (memory.S) stores it in
 * `cpu->fault_code_pc` before branching here.
 */
.global fiber_exit
fiber_exit:
    // The blocks that ran one into the next, which is what ends a quantum.
    ldr x8, [_cpu, #CPU_cycle]
    add x8, x8, #BLOCKS_PER_ENTRY
    sub x8, x8, _left
    str x8, [_cpu, #CPU_cycle]
leave:
    // Restore callee-saved registers
    ldr lr, [sp, #0x60]
    ldp x28, x29, [sp, #0x50]
    ldp x26, x27, [sp, #0x40]
    ldp x24, x25, [sp, #0x30]
    ldp x22, x23, [sp, #0x20]
    ldp x20, x21, [sp, #0x10]
    ldp x18, x19, [sp], #0x80       // 0x80 to match fiber_enter (includes saved _cpu)

    // x0 (_tmp) already contains return value
    ret

/*
 * Debug gadget: record guest PC for crash diagnosis
 * Code stream: [gadget_set_pc addr][guest_pc (64-bit)]
 */
.gadget set_pc
    str _ops, [_cpu, #CPU_pc]
    gret

/*
 * Gadgets for block termination
 */

// gadget_interrupt - Generate an interrupt and exit
// Code stream: [gadget_interrupt addr][interrupt type (32-bit)]
.gadget interrupt
    mov w0, w22
    b fiber_exit

// gadget_exit - Exit the block and return to dispatcher
// Code stream: [gadget_exit addr][next IP (64-bit)]
.gadget exit
    str _ops, [_cpu, #CPU_pc] // Store as guest PC
    mvn w0, wzr            // Return INT_NONE (-1)
    b fiber_exit

// Debug: trace gadget - calls C function to log registers at specific PCs
// Code stream: [gadget_trace addr][guest_pc (64-bit)]
// **Nothing emits this**, and that is what it is for: the hook is a place a
// build under investigation can put something without touching a gadget, which
// is what `crates/asbestos/diag`'s `jit_trace_regs` says about the no-op it
// calls.
.gadget trace
    str _ops, [_cpu, #CPU_pc]  // Update guest PC for the trace function

    // Save callee-saved registers (gadgets use x19-x28)
    stp x19, x20, [sp, #-0x60]!
    stp x21, x22, [sp, #0x10]
    stp x23, x24, [sp, #0x20]
    stp x25, x26, [sp, #0x30]
    stp x27, x28, [sp, #0x40]
    str lr, [sp, #0x50]

    save_c
    mov x0, _cpu               // arg0: cpu_state pointer
    bl NAME(jit_trace_regs)
    restore_c

    // Restore callee-saved registers
    ldr lr, [sp, #0x50]
    ldp x27, x28, [sp, #0x40]
    ldp x25, x26, [sp, #0x30]
    ldp x23, x24, [sp, #0x20]
    ldp x21, x22, [sp, #0x10]
    ldp x19, x20, [sp], #0x60

    gret

/*
 * jit_crash_trampoline - Signal handler redirects PC here after JIT SIGSEGV
 *
 * The crash_handler has already:
 *   1. Written segfault_addr and segfault_was_write to cpu_state via _cpu (x1)
 *   2. Restored SP from frame->jit_exit_sp so fiber_exit can pop correctly
 *
 * The dispatch loop takes the block that faulted from `last_code`. The blocks
 * that ran are not counted: _left and _cpu are whatever the crash left.
 */
.global NAME(jit_crash_trampoline)
NAME(jit_crash_trampoline):
    mov w0, #INT_JIT_CRASH
    b leave

/*
 * fiber_abort_exec - Non-local return from a nested `prebuilt_call` whose
 * guest callee executed `execve`, back to the single outer `fiber_enter` call
 * site in the depth-0 run loop without leaking host stack frames.
 *
 * Arguments:
 *   x0 - Pointer to the depth-0 `fiber_frame` whose `jit_exit_sp` holds the
 *        outer `fiber_enter` SP (with d8-d15 saved directly below it by
 *        `gadget_prebuilt_entry`).
 *   w1 - Interrupt code to return from `fiber_enter` (`INT_EXEC_RESTART`).
 */
.global NAME(fiber_abort_exec)
NAME(fiber_abort_exec):
    ldr x8, [x0, #LOCAL_jit_exit_sp]
    sub sp, x8, #0x40
    ldp d8, d9, [sp]
    ldp d10, d11, [sp, #0x10]
    ldp d12, d13, [sp, #0x20]
    ldp d14, d15, [sp, #0x30]
    add sp, sp, #0x40
    mov w0, w1
    b leave
