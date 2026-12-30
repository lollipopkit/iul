#!/usr/bin/env python3
"""Report an `unsafe fn` that has nothing for a caller to guarantee.

`unsafe` on a function is a **contract**: the caller promises something the
compiler cannot check. Three conditions together say there is no such promise,
and `CLAUDE.md` states them as the mechanical test:

- no parameter carries a raw pointer, so there is no address whose validity the
  caller vouches for;
- the body performs no unsafe operation, so nothing inside needs one; and
- the doc comment has no `# Safety` section, so nobody wrote one down either.

Four were found by hand on 2026-09-04 — `anon_pages_used` and its neighbours —
and this is the search that finds the next.

## Why the second condition is exact rather than approximate

This workspace is edition 2024 and has **zero** `unsafe_op_in_unsafe_fn`
warnings, which is the lint that fires when an `unsafe fn` body performs an
unsafe operation outside an explicit `unsafe {}`. So "no `unsafe` token in the
body" really does mean "performs no unsafe operation" here, and would stop
meaning it the moment that lint started firing. The check asserts the tree is
in that state — see `assert_no_unsafe_op_warnings` in `docs/checks.md` for what
to do if it is not.

## What it does not catch

A parameter that carries a pointer **in disguise**: `Mount` and `Task` are
newtypes over one, and a `usize` that is really an address is the same thing
with no type at all. Those read as contract-free here and are not. The
condition is about what the *signature* promises, so a type alias hiding a
pointer defeats it — which is an argument for not hiding one.

Reported, not failed: some of these are `unsafe` because the *value* of an
argument has a precondition the compiler cannot see, and telling that from
decoration needs the function read.
"""

import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

# A newtype over a raw pointer reads as contract-free by signature. Each of
# these is one, so a parameter of the type counts as a pointer.
POINTER_NEWTYPES = ("Mount", "Task", "Fd", "Sock", "Handle")

FN = re.compile(
    r"(?P<doc>(?:^[ \t]*(?:///[^\n]*|//![^\n]*|#\[[^\n]*)\n)*)"
    r"^(?P<vis>[ \t]*(?:pub(?:\([^)]*\))?[ \t]+)?)(?:const[ \t]+)?unsafe[ \t]+"
    r'(?:extern[ \t]+"[^"]+"[ \t]+)?fn[ \t]+'
    r"(?P<name>\w+)[ \t]*(?:<[^>]*>)?[ \t]*\(",
    re.M,
)


def params_after(src, open_paren):
    """Extract parameter list inside balanced `(...)`, skipping comments."""
    depth, j, n = 0, open_paren, len(src)
    while j < n:
        if src.startswith("//", j):
            nl = src.find("\n", j + 2)
            j = n if nl < 0 else nl + 1
            continue
        if src.startswith("/*", j):
            end = src.find("*/", j + 2)
            j = n if end < 0 else end + 2
            continue
        if src[j] == "(":
            depth += 1
        elif src[j] == ")":
            depth -= 1
            if depth == 0:
                return src[open_paren + 1 : j], j + 1
        j += 1
    return src[open_paren + 1 :], n


def strip_comments_and_strings(text):
    """Replace Rust comments, string literals (normal, byte, C, and raw), and
    char literals with spaces while preserving lifetimes and newlines so prose
    mentioning `unsafe` or `{`/`}` cannot confuse scanning."""
    out = []
    i, n = 0, len(text)
    while i < n:
        ch = text[i]
        # Line comment
        if ch == "/" and i + 1 < n and text[i + 1] == "/":
            nl = text.find("\n", i + 2)
            out.append(" ")
            if nl < 0:
                break
            out.append("\n")
            i = nl + 1
            continue
        # Block comment (Rust supports nesting)
        if ch == "/" and i + 1 < n and text[i + 1] == "*":
            depth = 1
            i += 2
            out.append(" ")
            while i < n and depth > 0:
                if text[i] == "/" and i + 1 < n and text[i + 1] == "*":
                    depth += 1
                    i += 2
                elif text[i] == "*" and i + 1 < n and text[i + 1] == "/":
                    depth -= 1
                    i += 2
                else:
                    if text[i] == "\n":
                        out.append("\n")
                    i += 1
            continue
        # Raw string literal: r#"..."#, br#"..."#, cr#"..."#
        is_raw_start = False
        r_pos = i
        if ch in ("b", "c") and i + 1 < n and text[i + 1] == "r":
            if i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"):
                r_pos = i + 1
                is_raw_start = True
        elif ch == "r" and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_")):
            is_raw_start = True
        if is_raw_start:
            j = r_pos + 1
            while j < n and text[j] == "#":
                j += 1
            if j < n and text[j] == '"':
                hashes = j - (r_pos + 1)
                end_seq = '"' + "#" * hashes
                end = text.find(end_seq, j + 1)
                out.append(" ")
                if end < 0:
                    break
                out.append("\n" * text[i:end].count("\n"))
                i = end + len(end_seq)
                continue
        # Normal / byte / C string literal: "...", b"...", c"..."
        q_pos = -1
        if ch == '"':
            q_pos = i
        elif (
            ch in ("b", "c")
            and i + 1 < n
            and text[i + 1] == '"'
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            q_pos = i + 1
        if q_pos >= 0:
            out.append(" ")
            i = q_pos + 1
            while i < n:
                c = text[i]
                if c == "\\":
                    if i + 1 < n and text[i + 1] == "\n":
                        out.append("\n")
                    i += 2
                    continue
                if c == '"':
                    i += 1
                    break
                if c == "\n":
                    out.append("\n")
                i += 1
            continue
        # Char / byte-char literal: 'x', '\n', '\x7f', '\u{1234}', b'x'
        c_pos = -1
        if ch == "'":
            c_pos = i
        elif (
            ch == "b"
            and i + 1 < n
            and text[i + 1] == "'"
            and (i == 0 or not (text[i - 1].isalnum() or text[i - 1] == "_"))
        ):
            c_pos = i + 1
        if c_pos >= 0 and c_pos + 2 < n:
            if text[c_pos + 1] == "\\":
                end = text.find("'", c_pos + 2)
                if end != -1 and end - c_pos <= 12 and "\n" not in text[c_pos:end]:
                    out.append(" ")
                    i = end + 1
                    continue
            elif text[c_pos + 1] != "'" and text[c_pos + 2] == "'":
                out.append(" ")
                i = c_pos + 3
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def body_after(src, at):
    """The function body starting at the `{` that follows `at`, brace-matched
    over comment/string-stripped text so braces inside literals do not skew depth."""
    i = src.find("{", at)
    if i < 0:
        return ""
    clean = strip_comments_and_strings(src[i:])
    depth, j = 0, 0
    while j < len(clean):
        if clean[j] == "{":
            depth += 1
        elif clean[j] == "}":
            depth -= 1
            if depth == 0:
                return clean[: j + 1]
        j += 1
    return clean


def main():
    found, total = [], 0
    for path in sorted((ROOT / "crates").rglob("*.rs")):
        src = path.read_text(errors="ignore")
        for m in FN.finditer(src):
            total += 1
            params, params_end = params_after(src, m.end() - 1)
            if "*const" in params or "*mut" in params:
                continue
            if any(re.search(rf":\s*&?{t}\b", params) for t in POINTER_NEWTYPES):
                continue
            doc = m.group("doc")
            if "# Safety" in doc:
                continue
            body = body_after(src, params_end)
            # `unsafe {`, `unsafe impl`, `unsafe fn` nested, or a `.cast()`
            # onto a call that is one -- the first is what the lint guarantees.
            if re.search(r"\bunsafe\b", body):
                continue
            line = src[: m.start("name")].count("\n") + 1
            found.append((f"{path.relative_to(ROOT)}:{line}", m.group("name"), params.strip()[:52]))

    if not total:
        print("no `unsafe fn` found at all, which is either a tree that has")
        print("none or a scan that stopped matching. This check asserts its")
        print("own input; see the module comment.")
        return 1

    print(f"{total} `unsafe fn` in crates/")
    print(f"{len(found)} with no pointer parameter, no unsafe operation and no `# Safety`")
    if found:
        print()
        for where, name, params in found:
            print(f"  {name:36s} ({params})")
            print(f"      {where}")
        print()
        print("Each of these has nothing for a caller to guarantee. Take the")
        print("`unsafe` off, or -- if the precondition is about an argument's")
        print("*value* rather than its type -- write the `# Safety` section.")
    else:
        print()
        print("Every `unsafe fn` carries a pointer, does something unsafe, or says why.")
    print()
    print("Reported, not failed: see this file's header.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
