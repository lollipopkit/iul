#!/usr/bin/env bash
# Every instruction in an iOS `libiul.a` executes on the oldest CPU the
# deployment target supports (Apple A9: ARMv8.0-A + AdvSIMD + AES/SHA1/SHA256,
# i.e. `armv8-a+crypto`; no CRC32, LSE, SHA3, SHA512, DotProd, FP16, etc.).
#
#   tools/ios-isa-floor.sh build-ios/libiul.a
#
# Companion to `tools/ios-symbol-floor.sh`. A host instruction newer than the
# floor builds cleanly and passes every test on an Apple Silicon Mac and on a
# current simulator, then faults with EXC_BAD_INSTRUCTION (SIGILL) on older
# phones and iPads (e.g. `.inst` SHA-512 on Apple A12, `.arch_extension crc`
# on Apple A9).
#
# Compiler-emitted outline-atomics (`compiler_builtins`'s `*-lse_*.o` members)
# are gated by a runtime feature check and are the sole exemption, and only for
# `instruction requires: lse`.
set -euo pipefail

lib=${1:?usage: $0 <libiul.a for aarch64-apple-ios>}
here=$(cd "$(dirname "$0")" && pwd)
# shellcheck source=build-common.sh
. "$here/build-common.sh"
RUST_TARGET=aarch64-apple-ios apple_deployment_target
floor=$IPHONEOS_DEPLOYMENT_TARGET

objdump="$(rustc --print sysroot)/lib/rustlib/$(rustc -vV | sed -n 's/^host: //p')/bin/llvm-objdump"
[ -x "$objdump" ] || { echo "ios-isa-floor: needs rustup component add llvm-tools" >&2; exit 2; }

python3 - "$objdump" "$lib" "$floor" <<'EOF'
import os
import re
import subprocess
import sys
import tempfile

objdump, lib, floor = sys.argv[1], sys.argv[2], sys.argv[3]

out = subprocess.check_output(
    [objdump, "-d", "--no-show-raw-insn", "--mattr=+all", lib],
    text=True,
)

# Standard ARMv8.0-A PC-relative branches/address loads carry disassembly target
# addresses that cannot be reassembled standalone; none depend on extensions.
SKIP_OPS = {"b", "bl", "cbz", "cbnz", "tbz", "tbnz", "adr", "adrp"}
OUTLINE_LSE_RE = re.compile(
    r"[0-9a-f]+-lse_(?:cas|swp|ldadd|ldclr|ldeor|ldset)(?:1|2|4|8|16)_(?:relax|acq|rel|acq_rel)\.o"
)


def normalize(insn: str):
    insn = re.sub(r"\s*//.*$", "", insn)
    # Require leading whitespace before symbol annotations so bare `<unknown>`
    # from undecodable opcodes is preserved and reported as a violation.
    insn = re.sub(r"\s+<[^>]+>$", "", insn).strip()
    if not insn:
        return None
    op = insn.split()[0]
    if op in SKIP_OPS or op.startswith("b."):
        return None
    if op in ("ldr", "ldrsw", "prfm") and re.search(r",\s*0x[0-9a-f]+$", insn):
        return None
    return insn


samples = {}
undecoded = []
cur_member = ""
cur_sym = ""
for line in out.splitlines():
    m_mem = re.match(r"^.*\(([^()]+)\):\s+file format", line)
    if m_mem:
        cur_member = m_mem.group(1)
        cur_sym = ""
        continue
    m_sym = re.match(r"^[0-9a-f]+ <(.+)>:$", line)
    if m_sym:
        cur_sym = m_sym.group(1)
        continue
    m = re.match(r"^\s*[0-9a-f]+:\s+(.+)$", line)
    if not m:
        continue
    insn = normalize(m.group(1))
    if insn is None:
        continue
    op = insn.split()[0]
    if insn == "<unknown>" or op in (".word", ".long", ".inst"):
        undecoded.append((insn, "undecoded opcode", [(cur_member, cur_sym)]))
        continue
    # Preserve mnemonic, vector suffixes, and register classes while collapsing
    # register numbers and immediates so every distinct instruction form is checked.
    shape = re.sub(r"\b([xwvqdsbh])([0-9]+)\b", r"\1N", insn)
    shape = re.sub(r"#-?(?:0x[0-9a-f]+|[0-9]+)", "#IMM", shape)
    is_outline_lse = bool(OUTLINE_LSE_RE.fullmatch(cur_member))
    key = (shape, is_outline_lse)
    if key not in samples:
        samples[key] = (insn, set())
    if len(samples[key][1]) < 5:
        samples[key][1].add((cur_member, cur_sym))

if not samples:
    print("ios-isa-floor: disassembled 0 instructions", file=sys.stderr)
    sys.exit(2)

keys = list(samples.keys())
asm_lines = [".arch armv8-a+crypto", ".text"]
for k in keys:
    asm_lines.append(samples[k][0])

with tempfile.NamedTemporaryFile("w", suffix=".s", delete=False) as tf:
    tf.write("\n".join(asm_lines) + "\n")
    sfile = tf.name

try:
    res = subprocess.run(
        [
            "xcrun", "--sdk", "iphoneos", "clang",
            "-target", f"arm64-apple-ios{floor}",
            "-march=armv8-a+crypto",
            "-c", sfile, "-o", "/dev/null",
        ],
        capture_output=True,
        text=True,
    )
finally:
    os.unlink(sfile)

violations = list(undecoded)
exempt_lse = 0
unmatched_errors = []
for line in res.stderr.splitlines():
    m = re.match(r"^.+?:(\d+):\d+: error: (.+)$", line)
    if not m:
        if "error:" in line:
            unmatched_errors.append(line)
        continue
    idx = int(m.group(1)) - 3
    err = m.group(2)
    if not (0 <= idx < len(keys)):
        unmatched_errors.append(line)
        continue
    _, is_outline_lse = keys[idx]
    if is_outline_lse and err == "instruction requires: lse":
        exempt_lse += 1
        continue
    insn, locs = samples[keys[idx]]
    violations.append((insn, err, sorted(locs)))

print(
    f"ios-isa-floor: {len(keys)} instruction shapes checked against armv8-a+crypto "
    f"(iOS {floor}), {exempt_lse} runtime-gated outline-lse exempt, {len(violations)} violations"
)
if unmatched_errors or (res.returncode != 0 and exempt_lse == 0 and not violations):
    print("ios-isa-floor: assembler failed unexpectedly:", file=sys.stderr)
    for e in unmatched_errors:
        print(f"  {e}", file=sys.stderr)
    if not unmatched_errors:
        print(res.stderr, file=sys.stderr)
    sys.exit(2)
if violations:
    print("ios-isa-floor: instructions above the Apple A9 (armv8-a+crypto) floor:", file=sys.stderr)
    for insn, err, locs in violations:
        print(f"  {insn}  ({err})  in {locs}", file=sys.stderr)
    sys.exit(1)
EOF
