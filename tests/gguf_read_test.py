"""pc/gguf_read.py's HttpSource against a small HTTP server of its own that answers as Hugging Face does: the file's
address redirects to a CDN address with a signature, which here expires every few requests (403 after that, as the
real one does after an hour) and now and then drops the connection.

Checks: reads of every size at any offset give the file's bytes (one chunk, many chunks in parallel, the last
partial chunk); the expired signature and the dropped connections are retried with a new address; with a cache
folder a second source reads nothing over HTTP; a file that changes size between addresses is an error.

No network beyond 127.0.0.1. Run (from the repository's root): python tests/gguf_read_test.py
"""
import sys
import tempfile
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "pc"))
import gguf_read as gr  # noqa: E402

gr.time.sleep = lambda s: None   # (no waiting between retries here)
gr.SPAN = 4                      # (more, shorter requests: more of them expire or drop)

DATA = np.random.default_rng(3).integers(0, 256, 37 * gr.CHUNK + 12345, dtype=np.uint8).tobytes()


class Cdn:
    def __init__(self, expire_every=7, drop_every=0):
        self.gen, self.count, self.expire_every, self.drop_every = 0, 0, expire_every, drop_every
        self.ranges = self.expired = self.dropped = 0
        self.size = len(DATA)
        self.lock = threading.Lock()
        cdn = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def do_HEAD(self):
                self.route(head=True)

            def do_GET(self):
                self.route(head=False)

            def route(self, head):
                if self.path == "/repo/resolve/main/m.gguf":
                    self.send_response(302)
                    self.send_header("Location", f"/cdn/m.gguf?sig={cdn.gen}")
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    return
                if not self.path.startswith("/cdn/m.gguf?sig="):
                    self.send_error(404)
                    return
                if int(self.path.rsplit("=", 1)[1]) != cdn.gen:
                    with cdn.lock:
                        cdn.expired += 1
                    self.send_error(403)
                    return
                if head:
                    self.send_response(200)
                    self.send_header("Content-Length", str(cdn.size))
                    self.end_headers()
                    return
                if not self.headers["Range"]:
                    self.send_error(400, "only range requests here")
                    return
                lo, hi = map(int, self.headers["Range"].split("=")[1].split("-"))
                with cdn.lock:
                    cdn.ranges += 1
                    cdn.count += 1
                    n = cdn.count
                    if cdn.expire_every and n % cdn.expire_every == 0:
                        cdn.gen += 1   # (this request is served; the next ones on the old address are not)
                    drop = cdn.drop_every and n % cdn.drop_every == 0
                    if drop:
                        cdn.dropped += 1
                self.send_response(206)
                self.send_header("Content-Range", f"bytes {lo}-{hi}/{cdn.size}")
                self.send_header("Content-Length", str(hi - lo + 1))
                self.end_headers()
                body = DATA[lo:hi + 1]
                self.wfile.write(body[:len(body) // 2] if drop else body)
                if drop:
                    self.close_connection = True

        self.srv = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.srv.server_address[1]}/repo/resolve/main/m.gguf"
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()

    def close(self):
        self.srv.shutdown()
        self.srv.server_close()


def main():
    fails = 0

    def ok(cond, what):
        nonlocal fails
        print(("ok    " if cond else "FAIL  ") + what)
        fails += not cond

    rng = np.random.default_rng(5)
    cdn = Cdn(expire_every=7, drop_every=11)
    src = gr.HttpSource(cdn.url)
    ok(src.size == len(DATA) and "/cdn/" in src.url, "size from the redirected address")
    reads = [(0, 4), (5, gr.CHUNK), (gr.CHUNK - 3, 10), (3 * gr.CHUNK + 7, 20 * gr.CHUNK + 99),
             (len(DATA) - 50, 50), (0, len(DATA))]
    reads += [(int(o), int(n)) for o, n in zip(rng.integers(0, len(DATA) - 1, 30), rng.integers(1, 6 * gr.CHUNK, 30))]
    bad = []
    for o, n in reads:
        src.mem.clear()   # (every read over HTTP)
        if o + n <= len(DATA) and src.read(o, n) != DATA[o:o + n]:
            bad.append((o, n))
    ok(not bad, f"{len(reads)} reads (one chunk to the whole file), the file's bytes ({len(bad)} wrong)")
    ok(cdn.expired > 0 and cdn.dropped > 0 and src.retries >= cdn.expired,
       f"retried: {cdn.expired} expired signatures, {cdn.dropped} dropped connections, {src.retries} retries")
    try:
        src.read(len(DATA) - 5, 10)
        ok(False, "a read past the end is an error")
    except EOFError:
        ok(True, "a read past the end is an error")
    cdn.close()

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        cdn = Cdn(expire_every=0)
        a = gr.HttpSource(cdn.url, cache=td)
        whole = a.read(0, len(DATA))
        before = cdn.ranges
        b = gr.HttpSource(cdn.url, cache=td)
        ok(whole == DATA and b.read(0, len(DATA)) == DATA and cdn.ranges == before + 1 and b.fetched == 0,
           f"cache: a second source reads it all from the folder (one request: its address)")
        cdn.size = len(DATA) - 1   # (the file replaced: another size behind a new address)
        try:
            b._resolve()
            ok(False, "a file that changed size is an error")
        except IOError:
            ok(True, "a file that changed size is an error")
        cdn.close()

    print(f"gguf_read test: {'ok' if not fails else f'{fails} FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
