"""The 9B's extra resident embedding rows: chat/assets_9b/rows_extra.bin.

With a second block of GPU memory the engine keeps a table of embedding rows in GPU memory (chat/engine.c rowtab):
the MTP head's draft rows (lm_head's first rows, the order of pc/vocab_order.npy) and, after them, the rows of the
tokens this file lists, read from the embedding in the weights file at start-up. A token with a row there costs no
disk read when it comes up in a prompt or after a rejected draft. The list is the head of pc/vocab_order_27b.npy (an
order made from more languages and code) without the tokens that already are draft rows: no weights file changes.

File: "PROW", count (uint32), then the token ids (uint32), ascending.

Run: python rows_extra_9b.py [--rows=32768] [--draft=32768]
"""
import struct
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def pick(rows, draft):
    mine = np.load(HERE / "vocab_order.npy")
    other = np.load(HERE / "vocab_order_27b.npy")
    have = set(mine[:draft].tolist())
    out = []
    for t in other.tolist():
        if t not in have:
            out.append(t)
            if len(out) == rows:
                break
    return sorted(out)


if __name__ == "__main__":
    arg = lambda k, d: int(next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d))
    toks = pick(arg("rows", 32768), arg("draft", 32768))
    out = HERE.parent / "chat" / "assets_9b" / "rows_extra.bin"
    out.write_bytes(struct.pack("<4sI", b"PROW", len(toks)) + struct.pack(f"<{len(toks)}I", *toks))
    print(f"{out}: {len(toks)} tokens ({toks[0]} .. {toks[-1]})")
