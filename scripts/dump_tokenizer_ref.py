#!/usr/bin/env python3
"""Dump golden tokenizer outputs for tests/test_tokenizer.cpp.

Uses HF `tokenizers` as the reference implementation and writes
tests/tokenizer_golden.txt with one "text<TAB>id,id,..." line per sample.

Requires: pip install tokenizers

    python scripts/dump_tokenizer_ref.py
"""
from pathlib import Path

from tokenizers import Tokenizer

ROOT = Path(__file__).resolve().parent.parent
tok = Tokenizer.from_file(str(ROOT / "models/tokenizer/tokenizer.json"))

SAMPLES = [
    "Hello, world!",
    "The quick brown fox jumps over the lazy dog.",
    "def main():\n    print('hello')\n    return 0\n",
    "Türkçe metin: ışığın rengi nasıl olur?",
    "  leading spaces and   multiple   gaps  ",
    "trailing   ",
    "\n\nnewlines\n\n\nhere\n",
    "don't stop, it's Bob's 1234 apples!!!",
    "x = (a+b)*c / d - e; // comment",
    "日本語のテキストと絵文字 🚀🔥 test",
    "<|user|>\nWrite a function<|assistant|>\n",
    "tabs\tand\tnewlines\nmixed \r\n crlf",
    "numbers 1234567890 and 3.14159",
    "UPPER lower MiXeD 9x9",
    "a  b   c    d",
    "vector<vector<int>> v = {{1,2},{3,4}};",
    "#include <iostream>\nint main() { std::cout << \"hi\"; }",
    "¿cómo estás? — em-dash … ellipsis",
]


def main():
    lines = []
    for s in SAMPLES:
        ids = tok.encode(s).ids
        lines.append(s.replace("\n", "\\n").replace("\t", "\\t") + "\t" +
                     ",".join(map(str, ids)))
    out = ROOT / "tests/tokenizer_golden.txt"
    # test reads literal text; keep tabs/newlines escaped in text portion
    # and unescape inside the C++ test
    out.write_text("\n".join(lines), encoding="utf-8")
    print(f"wrote {out} ({len(lines)} lines)")


if __name__ == "__main__":
    main()
