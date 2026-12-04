"""Several tokens a pass for the 27B, simulated on the PC from tokens the model already wrote.

A draft is the tokens that followed the longest earlier copy of the context's end (2 to 32 tokens, the latest copy).
With exact-match acceptance (each row sampled with the seed it would have had alone) a draft is accepted exactly when
it is what the model wrote, so replaying a written text gives the passes, the accepted drafts and the time it would
have taken, without the model. Nothing here runs on the console.

Input: files of GID1 records (main.c, test aid /data/garlic_ids.txt: one per reply), each
    b"GID1", u32 n, u32 r0, u32 tag, n x u32 ids, n x u8 sampled
ids are the context (system prompt, conversation, this reply), r0 where this reply begins, sampled 1 where the
model drew the token (0: the app wrote it, as the closing sentence of a reasoning cut short), tag a text type (below).

Out: per text type, how often a draft exists and is right (by the length of the copy), and the ms per token of:
  none      one token a pass (T1)
  fixed     a draft of 1 when the copy is at least m1 long, of 2 when at least m2 (the best m1, m2 over all texts)
  online    as the engine would decide: per copy length, the rates seen so far (in the shadow: every position, drafted
            or not) and the K of most tokens per ms, 3 % over none
  ceiling   K chosen knowing how many drafts will be right
Run: python pc/spec27_sim.py ids1.bin [ids2.bin ...] --t1 78 --t2 100 --t3 127 --c 3
"""
import argparse
import struct
import sys
from collections import defaultdict

TAGS = {0: "other", 1: "chat", 2: "reasoning", 3: "new code", 4: "rewrite/quote/table", 5: "math answer",
        6: "code answer"}
BUCKETS = [(2, 2), (3, 3), (4, 5), (6, 9), (10, 15), (16, 32)]
MAXN = 32     # the longest copy looked for
KMAX = 2      # drafts a pass (3 rows: the tmv products take up to 3 at a time)


def bucket(L):
    for b, (lo, hi) in enumerate(BUCKETS):
        if lo <= L <= hi:
            return b
    return len(BUCKETS) - 1


def read_gid(path):
    recs = []
    data = open(path, "rb").read()
    o = 0
    while o + 16 <= len(data):
        if data[o:o + 4] != b"GID1":
            raise ValueError(f"{path}: no GID1 record at byte {o}")
        n, r0, tag = struct.unpack_from("<III", data, o + 4)
        o += 16
        ids = list(struct.unpack_from(f"<{n}I", data, o))
        o += 4 * n
        sampled = list(data[o:o + n])
        o += n
        recs.append((ids, r0, tag, sampled))
    return recs


class Drafter:
    """Longest earlier copy of the context's end: n-gram tables of 2..8 tokens give the latest place, which is
    then extended backwards to its true length (up to MAXN)."""
    GRAMS = (8, 6, 4, 3, 2)

    def __init__(self, special):
        self.ids = []
        self.at = {g: {} for g in self.GRAMS}
        self.special = special

    def push(self, t):
        self.ids.append(t)
        i = len(self.ids) - 1
        for g in self.GRAMS:   # (the table holds the gram ending at i - 1: a copy must end before the context does)
            if i - 1 >= g - 1:
                self.at[g][tuple(self.ids[i - g:i])] = i - 1

    def propose(self, k):
        """(copy length, draft of up to k tokens) after the context's last token; (0, []) if none."""
        ids, i = self.ids, len(self.ids) - 1
        for g in self.GRAMS:
            if i + 1 < g:
                continue
            j = self.at[g].get(tuple(ids[i - g + 1:i + 1]))
            if j is None:
                continue
            L = g
            while L < MAXN and j - L >= 0 and ids[j - L] == ids[i - L]:
                L += 1
            d = []
            for q in range(j + 1, min(j + 1 + k, i + 1)):
                if ids[q] in self.special:
                    break
                d.append(ids[q])
            return (L, d) if d else (0, [])
        return 0, []


def passes(recs, special):
    """Per reply position of a sampled token: (tag, copy length, draft right count, draft length)"""
    out = []
    for ids, r0, tag, sampled in recs:
        dr = Drafter(special)
        for t in ids[:r0]:
            dr.push(t)
        rows = []
        for i in range(r0, len(ids)):
            # the context ends at i - 1; the model writes ids[i]
            if sampled[i]:
                L, d = dr.propose(KMAX + 1)
                ok = 0
                while ok < len(d) and i + ok < len(ids) and d[ok] == ids[i + ok] and sampled[i + ok]:
                    ok += 1
                rows.append((L, ok, len(d)))
            else:
                rows.append(None)
            dr.push(ids[i])
        out.append((tag, rows))
    return out


def run_policy(rows, policy, T, C, stats=None):
    """ms and tokens of one reply under a policy; stats: online rates per bucket (shadow), updated as it goes"""
    ms, tok, i, n = 0.0, 0, 0, len(rows)
    spec = [0] * (KMAX + 1)
    while i < n:
        r = rows[i]
        if r is None:   # (written by the app: fed with the next pass, no sampling of its own)
            i += 1
            continue
        L, ok, dl = r
        K = min(policy(L, dl, ok, stats), dl, KMAX)
        j = min(ok, K)
        ms += T[K] + (C if K else 0.0)
        spec[K] += 1
        step = 1 + j
        if stats is not None:   # the shadow sees every position the pass covers
            for q in range(i, min(i + step, n)):
                rq = rows[q]
                if rq is not None and rq[0]:
                    s = stats[bucket(rq[0])]
                    s[0] += 1
                    s[1] += rq[1] >= 1
                    if rq[1] >= 1 and rq[2] >= 2:
                        s[2] += 1
                        s[3] += rq[1] >= 2
        tok += step
        i += step
    return ms, tok, spec


def online_policy(T, C):
    prior = 8

    def pol(L, dl, ok, stats):
        if not L or not dl:
            return 0
        s = stats[bucket(L)]
        if s[0] < prior:
            return 0
        a1 = s[1] / s[0]
        a2 = s[3] / s[2] if s[2] else 0.0
        best, k = 1.0 / T[0], 0
        if (1 + a1) / (T[1] + C) > best * 1.03:
            best, k = (1 + a1) / (T[1] + C), 1
        if dl >= 2 and (1 + a1 + a1 * a2) / (T[2] + C) > max(best, 1.03 / T[0]):
            k = 2
        return k
    return pol


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--t1", type=float, default=78.0)
    ap.add_argument("--t2", type=float, default=100.0)
    ap.add_argument("--t3", type=float, default=127.0)
    ap.add_argument("--c", type=float, default=3.0, help="ms a pass with drafts adds (decision, state commit)")
    ap.add_argument("--special", default="248044,248045,248046,248068,248069",
                    help="ids never proposed (<|im_start|>, <|im_end|>, <|endoftext|>, <think>, </think>)")
    a = ap.parse_args()
    T = [a.t1, a.t2, a.t3]
    special = {int(x) for x in a.special.split(",") if x}
    recs = []
    for f in a.files:
        recs += read_gid(f)
    reps = passes(recs, special)
    by = defaultdict(list)
    for tag, rows in reps:
        by[tag].append(rows)
    print(f"T1 {a.t1:.1f} ms, T2 {a.t2:.1f}, T3 {a.t3:.1f}, C {a.c:.1f}; {len(recs)} replies")

    # rates by copy length
    print("\ndrafts by the length of the copy (all texts): positions, share, 1st right, 2nd right after the 1st")
    agg = [[0, 0, 0, 0] for _ in BUCKETS]
    total = 0
    for tag, rows in reps:
        for r in rows:
            if r is None:
                continue
            total += 1
            if r[0]:
                s = agg[bucket(r[0])]
                s[0] += 1
                s[1] += r[1] >= 1
                if r[1] >= 1 and r[2] >= 2:
                    s[2] += 1
                    s[3] += r[1] >= 2
    for b, (lo, hi) in enumerate(BUCKETS):
        s = agg[b]
        if s[0]:
            print(f"  copy {lo:2d}-{hi:2d}: {s[0]:6d} ({100 * s[0] / total:4.1f} %)  a1 {s[1] / s[0]:.2f}  "
                  f"a2 {s[3] / s[2] if s[2] else 0:.2f}")

    # best fixed thresholds over all texts
    best = None
    for m1 in range(2, 17):
        for m2 in list(range(m1, 33)) + [99]:
            def pol(L, dl, ok, st, m1=m1, m2=m2):
                return 0 if not L else 2 if L >= m2 else 1 if L >= m1 else 0
            ms = tk = 0
            for tag, rows in reps:
                x, y, _ = run_policy(rows, pol, T, a.c)
                ms, tk = ms + x, tk + y
            if best is None or ms / tk < best[0]:
                best = (ms / tk, m1, m2)
    _, m1, m2 = best
    fixed = lambda L, dl, ok, st: 0 if not L else 2 if L >= m2 else 1 if L >= m1 else 0
    none = lambda L, dl, ok, st: 0
    ceil = lambda L, dl, ok, st: ok
    print(f"\nfixed policy (best over all texts): a draft of 1 from a copy of {m1}, of 2 from {m2 if m2 < 99 else '-'}")
    print("\nper text type: tokens, positions with a draft, 1st right; ms per token and tokens/s (gain over none)")
    hdr = f"  {'type':22s} {'tokens':>7s} {'draft':>6s} {'a1':>5s} | " + " | ".join(
        f"{p:>16s}" for p in ("none", "fixed", "online", "ceiling"))
    print(hdr)
    tags = sorted(by)
    for tag in tags + [None]:
        groups = [rows for t in tags for rows in by[t]] if tag is None else by[tag]
        n = sum(1 for rows in groups for r in rows if r is not None)
        dr = sum(1 for rows in groups for r in rows if r is not None and r[0])
        a1 = sum(1 for rows in groups for r in rows if r is not None and r[0] and r[1] >= 1)
        cells, base = [], None
        for name, pol in (("none", none), ("fixed", fixed), ("online", None), ("ceiling", ceil)):
            ms = tk = 0
            for rows in groups:
                st = [[0, 0, 0, 0] for _ in BUCKETS] if name == "online" else None
                x, y, _ = run_policy(rows, pol or online_policy(T, a.c), T, a.c, st)
                ms, tk = ms + x, tk + y
            mpt = ms / tk
            base = base or mpt
            cells.append(f"{mpt:5.1f} {1000 / mpt:4.1f} {100 * (base / mpt - 1):+4.0f}%")
        name = "all" if tag is None else TAGS.get(tag, str(tag))
        print(f"  {name:22s} {n:7d} {100 * dr / max(n, 1):5.1f}% {a1 / max(dr, 1):5.2f} | " + " | ".join(
            f"{c:>16s}" for c in cells))


if __name__ == "__main__":
    sys.exit(main())
