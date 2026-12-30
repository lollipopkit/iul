#!/usr/bin/env python3
"""Report a time-scale multiplication that can overflow.

A guest names a timeout as a `timespec` or a `timeval`, and this kernel turns it
into one number. `timespec_valid` is Linux's rule and puts **no upper bound on
`tv_sec`** — Linux saturates — so `LLONG_MAX` is a request a real kernel accepts,
and

    sec * 1_000_000_000 + nsec

in an `i64` does not have that number.

## Why it is worth a tool

Because the fix for one is not the fix for the others. `poll_probe` found the
first in `ppoll` on 2026-09-03 and it was fixed where `ppoll` reads its timeout;
the same line was still written out by hand in **five** other places, and
`deadline_probe` found them the same day:

    rt_sigtimedwait   sec * 1_000_000_000 + nsec
    futex(WAIT)       the same
    recvmmsg          now_ns() + sec as u64 * 1_000_000_000 + nsec
    clock_nanosleep   now_sec + req_sec
    SO_RCVTIMEO       tv_sec * 1000, in the socket wait

What the overflow costs depends on the build and both answers are bad. With
overflow checks on — the default build — it is a panic inside an `extern "C"`
function, which cannot unwind, so the **whole emulator aborts**: one syscall,
one argument, from any guest. Without them it wraps, and a wait meant to last
for ever ends at whatever time the wrapped number names.

The `SO_RCVTIMEO` one is the argument for a tool rather than a rule somebody
remembers. Its input arrives from `getsockopt`, which reads as a bounded host
value; it is not, because the guest put it there — and the fatal call is a later
`recv` rather than the one that named the number.

## What it looks for

A multiplication by 1000, 1_000_000 or 1_000_000_000 that is not
`saturating_mul`, `checked_mul` or `wrapping_mul`. That is narrow on purpose:
every member of the family above is one, and a narrow check with a short
allowlist is one people keep.

Three shapes are exempt without an entry, because they are bounded by
construction: a **literal** left operand, a **`% <the same scale>`**
remainder, which is what a millisecond-to-timespec conversion is made of, and
an **`i128::from(..)`** widening -- `From` into `i128` exists only for types of
64 bits or fewer, and 2^64 times a billion is far below 2^127.

It does not model addition, which `clock_nanosleep`'s was. There is no way to
tell `now + guest` from `a + b` by reading, and the answer for that one is that
the arithmetic belongs in `crates/util/timeabi` — where `absolute_deadline`
already saturates — rather than written out at the call site.

Usage:  tools/deadline-overflow.py [--quiet]
Exit:   0 if every unchecked multiplication is exempt or in ALLOWED, 1 otherwise.
"""

import os
import pathlib
import re
import sys

# Bounded for a reason that is not visible in the expression. The reason is the
# point of the entry. Any entry that stops firing fails the check as stale.
ALLOWED: dict[tuple[str, str], str] = {}

PRUNE = {"build", "target", ".git", ".claude", "node_modules"}
SCALE_VALUES = {
    "1_000_000_000": 1_000_000_000,
    "1000000000": 1_000_000_000,
    "1_000_000": 1_000_000,
    "1000000": 1_000_000,
    "1_000": 1_000,
    "1000": 1_000,
    "NSEC_PER_SEC": 1_000_000_000,
    "USEC_PER_SEC": 1_000_000,
    "NSEC_PER_MSEC": 1_000_000,
    "NSEC_PER_USEC": 1_000,
}
SCALE_PAT = r"(?:[\w]+::)*(" + "|".join(SCALE_VALUES) + r")(?:_?[iu](?:8|16|32|64|128|size))?"

# `<something> * <scale>` and `<scale> * <something>`.
MUL = re.compile(
    r"([\w\.\(\)\[\]]+(?:\s+as\s+\w+)?)\s*\*\s*" + SCALE_PAT + r"\b"
)
MUL_REV = re.compile(
    r"\b" + SCALE_PAT + r"(?:\s+as\s+\w+)?\s*\*\s*"
    r"((?:i128::from\([^)]*\)|\([^)]*\)|[\w:\.\(\)\[\]]+)(?:\s+as\s+\w+)?)"
)
FN = re.compile(
    r"^\s*(?:pub(?:\([\w:]+\))?\s+)?(?:const\s+)?(?:unsafe\s+)?"
    r"(?:extern\s+\"C\"\s+)?fn\s+(\w+)")
CFG_TEST = re.compile(r"#\[cfg\(test\)\]")
COMMENT = re.compile(r"//[^\n]*|/\*.*?\*/", re.S)
LITERAL = re.compile(r"^\d[\d_]*(?:_?[iu](?:8|16|32|64|128|size))?$")


def walk(root):
    found = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [d for d in dirnames if d not in PRUNE and not d.startswith(".")]
        for name in filenames:
            if name.endswith(".rs"):
                found.append(pathlib.Path(dirpath) / name)
    return sorted(found)


def blank_comments(text):
    """Comments blanked, keeping offsets: this file's own prose is full of the
    expressions it looks for, and so are the comments beside every fix."""
    return COMMENT.sub(lambda m: re.sub(r"[^\n]", " ", m.group(0)), text)


MODULUS = re.compile(r"%\s*(\d[\d_]*)\s*\)?\s*(?:as\s+\w+\s*)?$")


def bounded_by_modulus(before, scale):
    """Whether the left operand is a remainder small enough to multiply.

    `(ms % 1000) * 1_000_000` is a `timespec`'s nanosecond field: the remainder
    is below 1000 whatever `ms` was, so the product is below a billion. The
    check is the arithmetic rather than the spelling, because the modulus and
    the scale are different numbers -- milliseconds in, nanoseconds out.
    """
    m = MODULUS.search(before)
    if not m:
        return False
    return int(m.group(1).replace("_", "")) * scale < 2**62


def widened_to_i128(before, left):
    """Whether the operand is `i128::from(..)`, in either LHS or RHS order."""
    return left.startswith("i128::from(") or (left.startswith("from(") and before.endswith("i128::"))


def stale_allowlist(root, fired):
    """Entries naming a deleted file or a multiplication that no longer exists
    suppress nothing and are waiting to cover whatever lands on the same name.
    The rule every allowlist in this tree has."""
    stale = []
    for k in ALLOWED:
        if not (root / k[0]).exists():
            stale.append(f"ALLOWED: {k} names {k[0]}, which does not exist")
        elif k not in fired:
            stale.append(f"ALLOWED: {k} did not match any multiplication")
    return stale


def main():
    quiet = "--quiet" in sys.argv
    root = pathlib.Path(__file__).resolve().parent.parent

    findings, examined, exempt = [], 0, 0
    fired = set()
    for path in walk(root / "crates"):
        rel = str(path.relative_to(root))
        if rel.endswith("tests.rs") or "/tests/" in rel or rel.endswith("build.rs"):
            continue
        text = blank_comments(path.read_text(errors="ignore"))
        lines = text.split("\n")
        fn, depth, test_depth, pending = "?", 0, None, False
        for i, line in enumerate(lines, 1):
            if CFG_TEST.search(line):
                pending = True
            m = FN.match(line)
            if m:
                fn = m.group(1)
            if test_depth is None and pending:
                if "{" in line:
                    test_depth, pending = depth, False
                elif ";" in line:
                    pending = False

            if test_depth is None:
                # Join a trailing `*` continuation with the next line so
                # multiline multiplications (`sec *\n 1_000_000_000`) are seen.
                scan = line
                if line.rstrip().endswith("*") and i < len(lines):
                    scan = line.rstrip() + " " + lines[i].lstrip()
                matches = [
                    (m.group(1), m.group(2), m.start(1), m.end(1), f"{m.group(1)} * {m.group(2)}")
                    for m in MUL.finditer(scan)
                ]
                seen_spans = {(m.start(), m.end()) for m in MUL.finditer(scan)}
                for m in MUL_REV.finditer(scan):
                    if (m.start(), m.end()) in seen_spans:
                        continue
                    matches.append((
                        m.group(2),
                        m.group(1),
                        m.start(2),
                        m.end(2),
                        f"{m.group(1)} * {m.group(2)}",
                    ))
                for operand, scale, op_start, op_end, expr in matches:
                    examined += 1
                    scale_val = SCALE_VALUES[scale]
                    if LITERAL.match(operand) or widened_to_i128(
                        scan[:op_start], operand
                    ) or bounded_by_modulus(
                        scan[:op_end], scale_val
                    ):
                        exempt += 1
                        continue
                    key = (rel, fn)
                    if key in ALLOWED:
                        fired.add(key)
                        if not quiet:
                            print(f"known    {rel}:{i} {fn}(): `{expr}`\n"
                                  f"         {ALLOWED[key]}\n")
                        exempt += 1
                        continue
                    findings.append((rel, i, fn, expr))

            for ch in line:
                if ch == "{":
                    depth += 1
                elif ch == "}":
                    depth -= 1
                    if test_depth is not None and depth <= test_depth:
                        test_depth = None

    for rel, i, fn, expr in findings:
        print(f"OVERFLOW {rel}:{i} {fn}(): `{expr}` is not saturating")

    stale = stale_allowlist(root, fired)
    for s in stale:
        print(f"stale: {s}")

    if not quiet:
        print(f"{examined} multiplications by a time scale, {exempt} bounded or "
              f"allowed, {len(findings)} unchecked")
    if findings:
        print("A guest chooses `tv_sec` and Linux puts no upper bound on it, so "
              "this can be `LLONG_MAX`. Saturate -- a deadline past the end of "
              "time is one that never arrives, which is what the caller asked "
              "for. If the value cannot come from a guest, say why in ALLOWED.")
    return 1 if findings or stale else 0


if __name__ == "__main__":
    sys.exit(main())
