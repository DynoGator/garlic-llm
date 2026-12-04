"""Read a GGUF file's header (metadata and tensor table) and slices of its tensors, from a local file or over HTTP
with range requests, so that a 6 GB file need not be downloaded to look at its shapes or to check a converter on a
few rows.

    src = open_source("https://huggingface.co/<repo>/resolve/main/<file>.gguf", cache="some/folder")
    g = Gguf(src)
    g.meta["qwen35.block_count"], g.tensors["blk.0.ffn_up.weight"]   # Tensor(name, dims, type, offset, nbytes)
    g.read(g.tensors[...], start, n)   # n bytes of that tensor's data from byte `start` of it

Over HTTP the bytes come in chunks of CHUNK bytes, a long read as several range requests of up to SPAN chunks at
once (PARALLEL of them); with `cache`, each chunk is kept as a file named by the file's size and the chunk number, so
a second run reads nothing again. Hugging Face redirects to a CDN address signed for an hour: when a request fails
(that address expired, or the network), the address is asked for again and the request retried.

Run: python gguf_read.py <path or URL> [--cache=DIR] [--tensors]   (prints the metadata, and the tensor table)
"""

import hashlib
import os
import struct
import sys
import threading
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

CHUNK = 1 << 20
SPAN, PARALLEL = 16, 8   # chunks per range request of a long read, requests at once

# ggml types this repository knows by number: (block size in weights, bytes per block). The ternary types of the
# Bonsai files are not in upstream ggml; their numbers are read from the file and named by convert_27b.py.
GGML_TYPES = {0: ("F32", 1, 4), 1: ("F16", 1, 2), 2: ("Q4_0", 32, 18), 3: ("Q4_1", 32, 20), 6: ("Q5_0", 32, 22),
              7: ("Q5_1", 32, 24), 8: ("Q8_0", 32, 34), 10: ("Q2_K", 256, 84), 11: ("Q3_K", 256, 110),
              12: ("Q4_K", 256, 144), 13: ("Q5_K", 256, 176), 14: ("Q6_K", 256, 210), 15: ("Q8_K", 256, 292),
              24: ("I8", 1, 1), 25: ("I16", 1, 2), 26: ("I32", 1, 4), 27: ("I64", 1, 8), 28: ("F64", 1, 8),
              30: ("BF16", 1, 2), 34: ("TQ1_0", 256, 54), 35: ("TQ2_0", 256, 66)}


class LocalSource:
    def __init__(self, path):
        self.f = open(path, "rb")
        self.size = os.fstat(self.f.fileno()).st_size
        self.name = str(path)

    def read(self, off, n):
        self.f.seek(off)
        data = self.f.read(n)
        if len(data) != n:
            raise EOFError(f"{self.name}: {n} bytes at {off} past the end")
        return data


class HttpSource:
    """Range requests on one URL (Hugging Face answers with a redirect to its CDN, which is followed; its address is
    asked for again when a request fails)."""

    def __init__(self, url, cache=None, quiet=False):
        self.orig, self.quiet = url, quiet
        self._resolve()
        self.name = url.rsplit("/", 1)[-1]
        self.cache = Path(cache) if cache else None
        if self.cache:
            self.cache.mkdir(parents=True, exist_ok=True)
        self.key = hashlib.sha256(f"{url}|{self.size}".encode()).hexdigest()[:16]
        self.mem = {}
        self.fetched = 0
        self.retries = 0
        self.lock = threading.Lock()

    def _resolve(self):
        """The CDN address and the file's size, from a request for its first byte (urllib follows a HEAD's redirect
        with a GET of the whole file; a range keeps its header through the redirect)."""
        req = urllib.request.Request(self.orig, headers={"Range": "bytes=0-0", "User-Agent": "gguf-read"})
        with urllib.request.urlopen(req, timeout=60) as r:
            self.url = r.geturl()
            cr = r.headers.get("Content-Range")
            if r.status != 206 or not cr:
                raise IOError(f"{self.orig}: no range requests ({r.status})")
            size = int(cr.rsplit("/", 1)[1])
            r.read()
        if getattr(self, "size", size) != size:
            raise IOError(f"{self.orig}: now {size} bytes, {self.size} before (the file changed)")
        self.size = size

    def _fetch(self, lo, hi):
        """Bytes lo..hi (inclusive) in one range request; on a failure the CDN address is asked for again (it is
        signed for an hour) and the request retried, waiting a little longer each time."""
        for attempt in range(8):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={lo}-{hi}", "User-Agent": "gguf-read"})
                with urllib.request.urlopen(req, timeout=120) as r:
                    if r.status != 206:
                        raise IOError(f"range request answered {r.status}")
                    data = r.read()
                if len(data) != hi - lo + 1:
                    raise IOError(f"bytes {lo}-{hi}: {len(data)} came")
                with self.lock:
                    self.fetched += len(data)
                return data
            except Exception:
                if attempt == 7:
                    raise
                with self.lock:
                    self.retries += 1
                time.sleep(min(2 ** attempt, 30))
                try:
                    self._resolve()
                except Exception:
                    pass

    def _cached(self, i):
        path = self.cache / f"{self.key}_{i:06d}.bin" if self.cache else None
        return path.read_bytes() if path and path.exists() else None

    def _run(self, run):
        """Consecutive chunks in one request: [(chunk number, bytes)]."""
        lo, hi = run[0] * CHUNK, min(self.size, (run[-1] + 1) * CHUNK) - 1
        data = self._fetch(lo, hi)
        out = [(i, data[(i - run[0]) * CHUNK:(i - run[0] + 1) * CHUNK]) for i in run]
        if self.cache:
            for i, d in out:
                (self.cache / f"{self.key}_{i:06d}.bin").write_bytes(d)
        return out

    def read(self, off, n):
        if off < 0 or off + n > self.size:
            raise EOFError(f"{self.name}: {n} bytes at {off} past the end ({self.size})")
        if n == 0:
            return b""
        first, last = off // CHUNK, (off + n - 1) // CHUNK
        got, runs = {}, []
        for i in range(first, last + 1):
            d = self.mem.get(i)
            if d is None:
                d = self._cached(i)
            if d is not None:
                got[i] = d
            elif runs and runs[-1][-1] == i - 1 and len(runs[-1]) < SPAN:
                runs[-1].append(i)
            else:
                runs.append([i])
        if len(runs) > 1:
            with ThreadPoolExecutor(PARALLEL) as ex:
                for part in ex.map(self._run, runs):
                    got.update(part)
        elif runs:
            got.update(self._run(runs[0]))
        if len(self.mem) + len(got) > 64:   # (small reads near one another come from memory)
            self.mem.clear()
        if len(got) <= 64:
            self.mem.update(got)
        o = off - first * CHUNK
        if first == last:
            return got[first][o:o + n]
        return b"".join(got[i] for i in range(first, last + 1))[o:o + n]


def open_source(where, cache=None):
    if str(where).startswith(("http://", "https://")):
        return HttpSource(str(where), cache)
    return LocalSource(where)


@dataclass
class Tensor:
    name: str
    dims: tuple          # ggml order: dims[0] is the contiguous one (columns of a matrix)
    type: int
    offset: int          # from the start of the file
    nbytes: int

    @property
    def rows(self):
        n = 1
        for d in self.dims[1:]:
            n *= d
        return n

    @property
    def cols(self):
        return self.dims[0]


class Gguf:
    def __init__(self, src, type_sizes=None):
        """type_sizes: {ggml type number: (weights per block, bytes per block)} for types GGML_TYPES lacks (the
        sizes of tensors of an unknown type are then taken from the gaps between their offsets)."""
        self.src = src
        self.pos = 0
        if self._raw(4) != b"GGUF":
            raise ValueError(f"{src.name}: not a GGUF file")
        self.version, = struct.unpack("<I", self._raw(4))
        n_tensors, n_kv = struct.unpack("<QQ", self._raw(16))
        self.meta, self.meta_types = {}, {}
        for _ in range(n_kv):
            key = self._str()
            t, = struct.unpack("<I", self._raw(4))
            self.meta_types[key] = t
            self.meta[key] = self._value(t)
        infos = []
        for _ in range(n_tensors):
            name = self._str()
            nd, = struct.unpack("<I", self._raw(4))
            dims = struct.unpack(f"<{nd}Q", self._raw(8 * nd))
            t, off = struct.unpack("<IQ", self._raw(12))
            infos.append((name, dims, t, off))
        align = int(self.meta.get("general.alignment", 32))
        self.data_start = (self.pos + align - 1) // align * align
        self.header_bytes = self.pos
        sizes = dict(GGML_TYPES)
        for k, v in (type_sizes or {}).items():
            sizes[k] = ("?",) + tuple(v)
        order = sorted(range(len(infos)), key=lambda i: infos[i][3])
        ends = {}
        for j, i in enumerate(order):
            nxt = infos[order[j + 1]][3] if j + 1 < len(order) else src.size - self.data_start
            ends[i] = nxt
        self.tensors = {}
        for i, (name, dims, t, off) in enumerate(infos):
            n = 1
            for d in dims:
                n *= d
            if t in sizes:
                _, bw, bb = sizes[t]
                nbytes = n // bw * bb
            else:
                nbytes = ends[i] - off   # (includes the alignment padding after it)
            self.tensors[name] = Tensor(name, tuple(dims), t, self.data_start + off, nbytes)

    def _raw(self, n):
        b = self.src.read(self.pos, n)
        self.pos += n
        return b

    def _str(self):
        n, = struct.unpack("<Q", self._raw(8))
        return self._raw(n).decode("utf-8", "replace")

    def _value(self, t):
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fmt:
            size = struct.calcsize("<" + fmt[t])
            return struct.unpack("<" + fmt[t], self._raw(size))[0]
        if t == 8:
            return self._str()
        if t == 9:
            et, n = struct.unpack("<IQ", self._raw(12))
            if et in fmt:   # numbers: one read
                size = struct.calcsize("<" + fmt[et])
                return list(struct.unpack(f"<{n}{fmt[et]}", self._raw(size * n)))
            return [self._value(et) for _ in range(n)]
        raise ValueError(f"unknown GGUF value type {t}")

    def read(self, tensor, start, n):
        """n bytes of a tensor's data from byte `start` of it."""
        if start < 0 or start + n > tensor.nbytes:
            raise ValueError(f"{tensor.name}: bytes {start}..{start + n} outside its {tensor.nbytes}")
        return self.src.read(tensor.offset + start, n)


def main():
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    cache = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--cache=")), None)
    src = open_source(args[0], cache)
    g = Gguf(src)
    print(f"{src.name}: GGUF v{g.version}, {src.size} bytes, header {g.header_bytes} bytes, data at {g.data_start}, "
          f"{len(g.tensors)} tensors")
    for k, v in g.meta.items():
        if isinstance(v, list) and len(v) > 16:
            v = f"[{len(v)} items: {v[:4]} ...]"
        print(f"  {k} = {v}")
    if "--tensors" in sys.argv:
        for t in g.tensors.values():
            tn = GGML_TYPES.get(t.type, (f"type{t.type}",))[0]
            print(f"  {t.name:48s} {str(t.dims):24s} {tn:8s} {t.nbytes:>12d} @ {t.offset}")
    if isinstance(src, HttpSource):
        print(f"(fetched {src.fetched} bytes over HTTP)")


if __name__ == "__main__":
    main()
