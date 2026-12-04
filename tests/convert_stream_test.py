"""The 27B converter writing straight to the console over FTP (pc/convert_27b.py --to-ps4), against a small FTP server
of its own that answers as the console's does (passive mode, LIST with the size, SIZE cut at 32 bits, RNFR / RNTO).

On the small model of tests/ref27_synthetic_test.py:
1. the file streamed as it is made is the same, byte for byte, as the one written to the disk, and its model.idx the
   same (with another path on the console: only the path differs);
2. it goes up as NAME.part and is renamed only once its size and sha256 on the server match; an older NAME is replaced;
3. a byte changed on the way, a file cut short or a connection dropped by the server: the conversion stops with an
   error, NAME is not touched and no NAME.part is renamed;
4. the command line: --to-ps4 (streamed) and --to-ps4 --via-file=DIR (written to DIR, sent, checked, deleted from DIR).

No network beyond 127.0.0.1. Run (from the repository's root): python tests/convert_stream_test.py
"""
import contextlib
import ftplib
import hashlib
import io
import os
import socket
import sys
import tempfile
import threading
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tests"))
sys.path.insert(0, str(ROOT))
import ref27_synthetic_test as syn  # noqa: E402  (draws the small model and imports pc/convert_27b.py)
import build  # noqa: E402
from gguf_read import Gguf, open_source  # noqa: E402

cv = syn.cv


class MiniFtp:
    """An FTP server on 127.0.0.1 for one test: '/data/x' is ROOT/x. fault: None, "flip" (one byte changed in each
    STOR), "short" (the last 4 KiB of each STOR not written) or "drop" (the data connection closed after 1 MiB)."""

    def __init__(self, root, fault=None):
        self.root, self.fault = Path(root), fault
        self.sock = socket.create_server(("127.0.0.1", 0))
        self.port = self.sock.getsockname()[1]
        self.stored = 0
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self):
        while True:
            try:
                c, _ = self.sock.accept()
            except OSError:
                return
            threading.Thread(target=self.session, args=(c,), daemon=True).start()

    def local(self, path):
        assert path.startswith("/data/"), path
        return self.root / path[len("/data/"):]

    def session(self, c):
        send = lambda line: c.sendall((line + "\r\n").encode())
        send("220 ready")
        pasv = rnfr = None
        for raw in c.makefile("rb"):
            cmd, _, a = raw.decode().rstrip("\r\n").partition(" ")
            cmd = cmd.upper()
            if cmd in ("USER", "PASS"):
                send("230 logged in")
            elif cmd == "TYPE":
                send("200 type set")
            elif cmd == "PASV":
                pasv = socket.create_server(("127.0.0.1", 0))
                p = pasv.getsockname()[1]
                send(f"227 Entering Passive Mode (127,0,0,1,{p >> 8},{p & 255})")
            elif cmd in ("STOR", "RETR", "LIST"):
                path = self.local(a)
                if cmd != "STOR" and not path.exists():
                    if cmd == "LIST":
                        send("150 listing")
                        d, _ = pasv.accept()
                        d.close()
                        send("226 done")
                    else:
                        send("550 no such file")
                    pasv.close()
                    continue
                send("150 opening data connection")
                d, _ = pasv.accept()
                pasv.close()
                ok = True
                if cmd == "STOR":
                    ok = self.store(d, path)
                elif cmd == "RETR":
                    with open(path, "rb") as f:
                        for b in iter(lambda: f.read(1 << 20), b""):
                            d.sendall(b)
                else:
                    st = path.stat()
                    d.sendall(f"-rw-rw-rw-   1 root  wheel  {st.st_size} Nov 30 12:00 {path.name}\r\n".encode())
                d.close()
                send("226 transfer complete" if ok else "426 connection closed; transfer aborted")
            elif cmd == "SIZE":
                p = self.local(a)
                send(f"213 {p.stat().st_size & 0xFFFFFFFF}" if p.exists() else "550 no such file")
            elif cmd == "DELE":
                p = self.local(a)
                if p.exists():
                    p.unlink()
                    send("250 deleted")
                else:
                    send("550 no such file")
            elif cmd == "RNFR":
                rnfr = self.local(a)
                send("350 ready for RNTO" if rnfr.exists() else "550 no such file")
            elif cmd == "RNTO":
                os.replace(rnfr, self.local(a))
                send("250 renamed")
            elif cmd == "QUIT":
                send("221 bye")
                break
            else:
                send("502 not implemented")
        c.close()

    def store(self, d, path):
        n = 0
        with open(path, "wb") as f:
            while True:
                b = d.recv(1 << 20)
                if not b:
                    break
                if self.fault == "drop" and n + len(b) > 1 << 20:
                    f.write(b[:(1 << 20) - n])
                    d.close()
                    return False
                if self.fault == "flip" and n <= 1000 < n + len(b):
                    b = bytearray(b)
                    b[1000 - n] ^= 0x40
                f.write(b)
                n += len(b)
            if self.fault == "short":
                f.truncate(max(n - 4096, 0))
        self.stored += n
        return True

    def connect(self, timeout=30):
        ftp = ftplib.FTP()
        ftp.connect("127.0.0.1", self.port, timeout=timeout)
        ftp.login()
        return ftp

    def close(self):
        self.sock.close()


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def main():
    fails = 0

    def ok(cond, what):
        nonlocal fails
        print(("ok    " if cond else "FAIL  ") + what)
        fails += not cond

    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as td:
        td = Path(td)
        syn.write_gguf(td / "tiny.gguf")
        np.save(td / "keep.npy", syn.rng.permutation(syn.VOCAB)[:syn.VOCAB - 12])
        g = Gguf(open_source(td / "tiny.gguf"), {cv.PTQ1_0: (128, cv.BLK)})
        s = cv.Shape(g)
        calib = np.concatenate([syn.hf_forward([int(t) for t in syn.rng.integers(0, syn.VOCAB, 12)], hidden=True)
                                for _ in range(4)]).astype(np.float32)
        np.save(td / "calib.npy", calib)
        opt = dict(head=384, groups=64, calib=str(td / "calib.npy"), safety=1.0, ab8=False, state32=False, drop=set(),
                   layout="t1", keep=str(td / "keep.npy"))
        class Mute(io.StringIO):
            def reconfigure(self, **_):   # (convert_27b.main sets the output's encoding)
                pass
        quiet = contextlib.redirect_stdout(Mute())

        # 1. the same bytes as the file on the disk
        with quiet:
            want_sha = cv.convert(g, s, opt, td / "disk", td / "disk")
        want = (td / "disk" / cv.WEIGHTS_NAME).read_bytes()
        ok(want_sha == hashlib.sha256(want).hexdigest(), f"file on the disk: {len(want)} bytes, its sha256 as given")
        console = td / "console"
        console.mkdir()
        srv = MiniFtp(console)
        (console / cv.WEIGHTS_NAME).write_bytes(b"an older conversion")
        on_pc = lambda: {p for p in td.rglob("*") if p.is_file() and console not in p.parents}
        before = on_pc()
        ftp = srv.connect()
        with quiet:
            got_sha = cv.convert(g, s, dict(opt, to_ps4="/data/" + cv.WEIGHTS_NAME), None, td / "idx1", ftp=ftp)
        ftp.quit()
        ok(on_pc() - before == {td / "idx1" / "model.idx"}, "streamed: nothing written to the PC's disk but model.idx")
        ok(got_sha == want_sha, "streamed: the same sha256 as the file on the disk")
        ok((console / cv.WEIGHTS_NAME).read_bytes() == want, "streamed: on the server byte for byte, the older one "
                                                              "replaced")
        ok(not (console / (cv.WEIGHTS_NAME + ".part")).exists(), "streamed: no .part left")
        ok(srv.stored == len(want), f"streamed: sent once ({srv.stored} bytes; read back for the hash, not resent)")
        ok((td / "idx1" / "model.idx").read_bytes() == (td / "disk" / "model.idx").read_bytes(),
           "model.idx: the same as the disk conversion's")
        (console / "garlic").mkdir()
        ftp = srv.connect()
        with quiet:
            cv.convert(g, s, dict(opt, to_ps4="/data/garlic/b27.bin", reread=False), None, td / "idx2", ftp=ftp)
        ftp.quit()
        a, b = (td / "disk" / "model.idx").read_bytes(), (td / "idx2" / "model.idx").read_bytes()
        diff = [i for i in range(len(a)) if a[i] != b[i]]
        at = b.find(b"/data/garlic/b27.bin\0")
        ok(len(a) == len(b) and at >= 0 and diff and at <= diff[0] and diff[-1] < at + 128,
           "another path on the console: model.idx differs only in the path it keeps")
        ok((console / "garlic" / "b27.bin").read_bytes() == want, "another path, without the read back: the file as "
                                                                   "well")
        srv.close()

        # 2./3. what goes wrong on the way: an error, the console's file untouched, nothing renamed
        for fault, what in (("flip", "a byte changed on the way"), ("short", "the file cut short"),
                            ("drop", "the data connection dropped")):
            box = td / f"console-{fault}"
            box.mkdir()
            (box / cv.WEIGHTS_NAME).write_bytes(b"the good one")
            srv = MiniFtp(box, fault)
            ftp = srv.connect(timeout=10)
            err = None
            try:
                with quiet:
                    cv.convert(g, s, dict(opt, to_ps4="/data/" + cv.WEIGHTS_NAME), None, td / f"idx-{fault}", ftp=ftp)
            except (IOError, OSError, ftplib.Error) as e:
                err = e
            ok(err is not None, f"{what}: stops with an error ({type(err).__name__}: {str(err)[:70]})")
            ok((box / cv.WEIGHTS_NAME).read_bytes() == b"the good one", f"{what}: the file on the console untouched")
            ok(not (td / f"idx-{fault}" / "model.idx").exists(), f"{what}: no model.idx written")
            srv.close()

        # 4. the command line: streamed, and through a file that is deleted once the console has it checked
        box = td / "console-cli"
        box.mkdir()
        srv = MiniFtp(box)
        build.ps4_ftp = lambda timeout=30: srv.connect(timeout)
        base = [f"--gguf={td / 'tiny.gguf'}", "--head=384", "--groups=64", f"--calib={td / 'calib.npy'}",
                f"--keep={td / 'keep.npy'}"]
        for extra, name in (([], "streamed.bin"), ([f"--via-file={td / 'tmp'}"], "via-file.bin")):
            sys.argv = ["convert_27b.py", *base, f"--to-ps4=/data/{name}", f"--idx-out={td / ('cli-' + name)}", *extra]
            with quiet:
                cv.main()
            ok((box / name).read_bytes() == want, f"command line, {name}: on the server byte for byte")
            ok((td / ("cli-" + name) / "model.idx").is_file(), f"command line, {name}: model.idx in --idx-out")
        ok(not (td / "tmp" / cv.WEIGHTS_NAME).exists(), "command line, --via-file: the file deleted from the PC")
        srv.close()
        g.src.f.close()   # (Windows keeps open files from being deleted)

    print(f"convert stream test: {'ok' if not fails else f'{fails} FAILED'}")
    sys.exit(1 if fails else 0)


if __name__ == "__main__":
    main()
