/*
 * ARM64 Cryptographic Extension Gadgets
 *
 * AES, SHA1, and SHA256 are part of the ARMv8.0-A crypto extension present on
 * the Apple A9 host floor (`armv8-a+crypto`), so they execute natively using
 * real mnemonics (never `.inst`, which bypasses the assembler's ISA check).
 * SHA512 (FEAT_SHA512, ARMv8.2, Apple A13+), SHA3, SM3, SM4, PMULL, TBL/TBX,
 * and CRC32 run via `slow_call` in `crates/asbestos/crypto`.
 */

.arch armv8-a+crypto

#include "gadgets.h"

.text

/*
 * AESE - AES single round encryption
 * Performs AddRoundKey, SubBytes, and ShiftRows
 * Code stream: [gadget addr][rd | rn<<8]
 *
 * Native AESE does XOR(Vd,Vn) then SubBytes+ShiftRows in one instruction
 */
.gadget aese
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Vd
    lsl x14, x10, #4
    ldr q1, [x12, x14]      // q1 = Vn (round key)

    // Native AESE: v0 = SubBytes(ShiftRows(v0 XOR v1))
    aese v0.16b, v1.16b

    str q0, [x12, x13]

    gret

/*
 * AESD - AES single round decryption
 * Performs AddRoundKey, InvSubBytes, and InvShiftRows
 * Code stream: [gadget addr][rd | rn<<8]
 */
.gadget aesd
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Vd
    lsl x14, x10, #4
    ldr q1, [x12, x14]      // q1 = Vn

    // Native AESD: v0 = InvSubBytes(InvShiftRows(v0 XOR v1))
    aesd v0.16b, v1.16b

    str q0, [x12, x13]

    gret

/*
 * AESMC - AES MixColumns
 * Code stream: [gadget addr][rd | rn<<8]
 */
.gadget aesmc
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    lsl x14, x10, #4
    ldr q0, [x12, x14]      // q0 = Vn

    // Native AESMC: v0 = MixColumns(v0)
    aesmc v0.16b, v0.16b

    str q0, [x12, x13]      // store to Vd

    gret

/*
 * AESIMC - AES Inverse MixColumns
 * Code stream: [gadget addr][rd | rn<<8]
 */
.gadget aesimc
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    lsl x14, x10, #4
    ldr q0, [x12, x14]      // q0 = Vn

    // Native AESIMC: v0 = InvMixColumns(v0)
    aesimc v0.16b, v0.16b

    str q0, [x12, x13]      // store to Vd

    gret

/*
 * SHA1 instructions - ARMv8.0-A crypto extension
 */

// SHA1H Sd, Sn - SHA1 fixed rotate
// Code stream: [gadget addr][rd | rn<<8]
.gadget sha1h
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn

    add x12, _cpu, #CPU_fp
    lsl x14, x10, #4
    ldr s0, [x12, x14]      // s0 = Sn (32-bit scalar)

    sha1h s0, s0

    // Store s0 to Sd and clear upper bits
    lsl x13, x9, #4
    add x15, x12, x13
    str s0, [x15]            // store 32-bit result
    str xzr, [x15, #4]      // clear bits 32-63
    str xzr, [x15, #8]      // clear bits 64-127

    gret

// SHA1C Qd, Sn, Vm.4S - SHA1 hash update (Choose)
// Code stream: [gadget addr][rd | rn<<8 | rm<<16]
.gadget sha1c
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn
    ubfx x11, x8, #16, #5   // rm

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Qd
    lsl x14, x10, #4
    ldr s1, [x12, x14]      // s1 = Sn (32-bit hash state)
    lsl x15, x11, #4
    ldr q2, [x12, x15]      // q2 = Vm.4S

    sha1c q0, s1, v2.4s

    str q0, [x12, x13]      // store result to Qd

    gret

// SHA1M Qd, Sn, Vm.4S - SHA1 hash update (Majority)
.gadget sha1m
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn
    ubfx x11, x8, #16, #5   // rm

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Qd
    lsl x14, x10, #4
    ldr s1, [x12, x14]      // s1 = Sn
    lsl x15, x11, #4
    ldr q2, [x12, x15]      // q2 = Vm.4S

    sha1m q0, s1, v2.4s

    str q0, [x12, x13]

    gret

// SHA1P Qd, Sn, Vm.4S - SHA1 hash update (Parity)
.gadget sha1p
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn
    ubfx x11, x8, #16, #5   // rm

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Qd
    lsl x14, x10, #4
    ldr s1, [x12, x14]      // s1 = Sn
    lsl x15, x11, #4
    ldr q2, [x12, x15]      // q2 = Vm.4S

    sha1p q0, s1, v2.4s

    str q0, [x12, x13]

    gret

// SHA1SU0 Vd.4S, Vn.4S, Vm.4S - SHA1 schedule update 0
.gadget sha1su0
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn
    ubfx x11, x8, #16, #5   // rm

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Vd
    lsl x14, x10, #4
    ldr q1, [x12, x14]      // q1 = Vn
    lsl x15, x11, #4
    ldr q2, [x12, x15]      // q2 = Vm

    sha1su0 v0.4s, v1.4s, v2.4s

    str q0, [x12, x13]

    gret

// SHA1SU1 Vd.4S, Vn.4S - SHA1 schedule update 1
.gadget sha1su1
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Vd
    lsl x14, x10, #4
    ldr q1, [x12, x14]      // q1 = Vn

    sha1su1 v0.4s, v1.4s

    str q0, [x12, x13]

    gret

/*
 * SHA256 instructions
 */

// SHA256H Qd, Qn, Vm.4S
.gadget sha256h
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn
    ubfx x11, x8, #16, #5   // rm

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Qd
    lsl x14, x10, #4
    ldr q1, [x12, x14]      // q1 = Qn
    lsl x15, x11, #4
    ldr q2, [x12, x15]      // q2 = Vm.4S

    sha256h q0, q1, v2.4s

    str q0, [x12, x13]

    gret

// SHA256H2 Qd, Qn, Vm.4S
.gadget sha256h2
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn
    ubfx x11, x8, #16, #5   // rm

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Qd
    lsl x14, x10, #4
    ldr q1, [x12, x14]      // q1 = Qn
    lsl x15, x11, #4
    ldr q2, [x12, x15]      // q2 = Vm.4S

    sha256h2 q0, q1, v2.4s

    str q0, [x12, x13]

    gret

// SHA256SU0 Vd.4S, Vn.4S
.gadget sha256su0
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Vd
    lsl x14, x10, #4
    ldr q1, [x12, x14]      // q1 = Vn

    sha256su0 v0.4s, v1.4s

    str q0, [x12, x13]

    gret

// SHA256SU1 Vd.4S, Vn.4S, Vm.4S
.gadget sha256su1
    ldr x8, [_pc]
    add _pc, _pc, #8

    and x9, x8, #0x1f       // rd
    ubfx x10, x8, #8, #5    // rn
    ubfx x11, x8, #16, #5   // rm

    add x12, _cpu, #CPU_fp
    lsl x13, x9, #4
    ldr q0, [x12, x13]      // q0 = Vd
    lsl x14, x10, #4
    ldr q1, [x12, x14]      // q1 = Vn
    lsl x15, x11, #4
    ldr q2, [x12, x15]      // q2 = Vm

    sha256su1 v0.4s, v1.4s, v2.4s

    str q0, [x12, x13]

    gret

/*
 * SHA512H, SHA512H2, SHA512SU0, SHA512SU1 are `slow_call`s into
 * `asbestos_crypto::slow` because FEAT_SHA512 is ARMv8.2 (Apple A13+) and
 * faults with SIGILL on A9-A12 hosts.
 *
 * EOR3, BCAX, RAX1, SM3PARTW1, SM4E, SVE EOR, XAR, PMULL, TBL and TBX are
 * `slow_call`s into `asbestos_crypto::slow` since 2026-10-17. Each was a
 * gadget here that saved x19-x28 and the link register, computed register
 * addresses and called an `extern "C"` helper with raw pointers into the FP
 * register file.
 */
