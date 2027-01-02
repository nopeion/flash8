#!/usr/bin/env python3
"""Generate Unicode letter/number range tables for the C++ pre-tokenizer.

Writes src/format/unicode.hpp between the GENERATED markers. Requires only
the stdlib (unicodedata). Run from the flash8/ root:

    python scripts/gen_unicode.py
"""
import sys
import unicodedata
from pathlib import Path

MAX_CP = 0x110000


def category_ranges(pred):
    ranges = []
    start = None
    prev = None
    for cp in range(MAX_CP):
        try:
            cat = unicodedata.category(chr(cp))
        except ValueError:
            cat = "Cn"
        if pred(cat):
            if start is None:
                start = prev = cp
            elif cp == prev + 1:
                prev = cp
            else:
                ranges.append((start, prev))
                start = prev = cp
        # letters: L* ; numbers: N*
    if start is not None:
        ranges.append((start, prev))
    return ranges


def fmt(name, ranges):
    lines = [f"inline constexpr Range {name}[] = {{"]
    for i in range(0, len(ranges), 4):
        chunk = ", ".join(f"{{0x{a:X}, 0x{b:X}}}" for a, b in ranges[i:i + 4])
        lines.append(f"    {chunk},")
    lines.append("};")
    return "\n".join(lines)


def main():
    letters = category_ranges(lambda c: c.startswith("L"))
    numbers = category_ranges(lambda c: c.startswith("N"))
    upper_other = category_ranges(lambda c: c in ("Lu", "Lt", "Lm", "Lo") or c.startswith("M"))
    lower_other = category_ranges(lambda c: c in ("Ll", "Lm", "Lo") or c.startswith("M"))
    print(
        f"letter ranges: {len(letters)}, number ranges: {len(numbers)}, "
        f"upper_other: {len(upper_other)}, lower_other: {len(lower_other)}"
    )

    path = Path(__file__).resolve().parent.parent / "src" / "format" / "unicode.hpp"
    text = path.read_text(encoding="utf-8")
    begin = "// BEGIN GENERATED (scripts/gen_unicode.py)"
    end = "// END GENERATED"
    i, j = text.find(begin), text.find(end)
    if i < 0 or j < 0:
        sys.exit("GENERATED markers not found in unicode.hpp")
    new_block = (
        f"{begin}\n"
        f"{fmt('kLetters', letters)}\n"
        f"{fmt('kNumbers', numbers)}\n"
        f"{fmt('kUpperOrOther', upper_other)}\n"
        f"{fmt('kLowerOrOther', lower_other)}\n"
        f"{end}"
    )
    path.write_text(text[:i] + new_block + text[j + len(end):], encoding="utf-8")
    print(f"wrote {path}")


if __name__ == "__main__":
    main()
