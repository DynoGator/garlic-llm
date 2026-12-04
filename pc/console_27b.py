"""The 27B mode's tests on the console, over FTP (GoldHEN's server; set PS4_IP, see build.py). The app itself is
started from the console (the controller, or a remote-play client); everything else goes through files in /data.

  python console_27b.py upload --weights=models/bonsai-2.5-27b-t1.bin   the weights to /data (~6 min at 15 MiB/s)
  python console_27b.py upload --pkg                                     build/chat/*PSAI0002[79]*.pkg to /data/pkg
  python console_27b.py prepare [--ctx=16384] [--state=32|16|8] [--no-snap] [--act=8|qkv|qkv+in|all] [--kv=4,4|3,3|2,3]
         [--recall=N]   the test flags: at
         the next start the app runs its context tests (a speed test, then recall at 4.5K, 7.8K, 14.7K and 29.7K
         tokens, as far as the context goes; chat/main.c kv_split_test), with the context and DeltaNet state asked
         for, and int8 activations (8, the default) or float ones in the full-attention wqkv (qkv), also in the Gated
         DeltaNet w_in (qkv+in) or in every product (all): to find what the long context loses; --kv: the cache's
         k and v bits instead of model.idx's (without it: model.idx's); --recall=2..9: each recall test in that
         many variants (other values, filler and, every other one, English), not one
  python console_27b.py ask "question" [--think]                         a question through the keys file
  python console_27b.py report [--save=DIR]                              the app's log, read and judged
  python console_27b.py clean                                            the test flags removed

The tests, in order:
  1. boot:     upload, install the package, prepare --ctx=8192, start the app -> report: it is ready, memory figures
  2. memory:   the same at 16K (prepare --ctx=16384) and with the default (32K if it fits) -> what the engine laid out
  3. recall:   report checks the facts of every context test the app ran (7351, GIRASOL, TURQUESA, PELÍCANO, ...)
  4. speed:    report: tokens/s of the speed test and of each recall answer, the prompt's ms per token
  5. lm_head:  a few questions in several languages (ask), report: how many rows came from the disk and how long
"""

import io
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build as b  # noqa: E402

LOG = "/data/ps4ai_log_27b.txt"
FLAGS = {"kvtest": "/data/garlic_kvtest.txt", "ctx": "/data/garlic_ctx.txt", "state16": "/data/garlic_state16.txt",
         "snap": "/data/garlic_snap.txt", "act": "/data/garlic_act.txt",
         "kv": "/data/garlic_kv.txt"}
FACTS = [("número", "7351"), ("palabra", "GIRASOL"), ("color", "TURQUESA"), ("animal", "PELÍCANO"),
         ("ciudad", "CUSCO"), ("fruta", "MARACUYÁ")]


def put_text(ftp, path, text):
    """A small file, written under another name and renamed: the app reads its files every half second and must not
    see one half written (an empty keys file is taken as done)."""
    tmp = path + ".up"
    ftp.storbinary(f"STOR {tmp}", io.BytesIO(text.encode("utf-8")))
    try:
        ftp.delete(path)
    except Exception:
        pass
    ftp.rename(tmp, path)


def arg(k, d=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)


def cmd_upload():
    if arg("weights"):
        import upload_model
        upload_model.upload_plain([arg("weights")])
    if "--pkg" in sys.argv:
        pkgs = sorted((b.ROOT / "build" / "chat").glob("*PSAI0002[79]*.pkg"))
        if not pkgs:
            sys.exit("no 27B package in build/chat (python build_chat.py --27b [--test])")
        ftp = b.ps4_ftp(timeout=60)
        for p in pkgs:
            with open(p, "rb") as f:
                ftp.storbinary(f"STOR /data/pkg/{p.name}", f, blocksize=1 << 20)
            print(f"/data/pkg/{p.name}: {p.stat().st_size / 2**20:.0f} MiB; install it from GoldHEN's package installer")
        ftp.quit()


def cmd_prepare():
    ftp = b.ps4_ftp()
    reps = arg("recall", "1")
    if reps not in tuple("123456789"):
        sys.exit("--recall: 1 to 9 variants of each recall test")
    put_text(ftp, FLAGS["kvtest"], reps)
    put_text(ftp, FLAGS["ctx"], arg("ctx", "32768"))
    state = arg("state") or ("32" if "--state32" in sys.argv else None)   # (without it: model.idx's)
    if state is not None and state not in ("32", "16", "8"):
        sys.exit("--state: 32, 16 or 8 (the DeltaNet state in fp32, fp16 or int8)")
    if state:
        put_text(ftp, FLAGS["state16"], {"32": "0", "16": "1", "8": "8"}[state])
    else:
        try:
            ftp.delete(FLAGS["state16"])
        except Exception:
            pass
    put_text(ftp, FLAGS["snap"], "0" if "--no-snap" in sys.argv else "1")
    act = arg("act", "8")
    if act not in ("8", "qkv", "qkv+in", "all"):
        sys.exit("--act: 8, qkv, qkv+in or all")
    put_text(ftp, FLAGS["act"], act)
    kv = arg("kv")
    if kv is not None and kv not in ("4,4", "3,3", "2,3"):
        sys.exit("--kv: 4,4, 3,3 or 2,3")
    if kv:
        put_text(ftp, FLAGS["kv"], kv)
    else:
        try:
            ftp.delete(FLAGS["kv"])
        except Exception:
            pass
    ftp.quit()
    print(f"ready: context {arg('ctx', '32768')} at most, DeltaNet state "
          f"{({'32': 'fp32', '16': 'fp16', '8': 'int8'}[state] if state else 'of model.idx')}, activations {act}, cache bits {kv or 'of model.idx'}; "
          "start Garlic LLM 27B, wait for the chat, then: report")


def cmd_ask():
    q = next(a for a in sys.argv[2:] if not a.startswith("--"))
    lines = ["wait 1"] + (["R3"] if "--think" in sys.argv else []) + [f"ask {q}", "wait 120", "shot"]
    ftp = b.ps4_ftp()
    put_text(ftp, "/data/garlic_keys.txt", "\n".join(lines) + "\n")
    ftp.quit()
    print("sent; the answer goes to the log (report)")


def cmd_clean():
    ftp = b.ps4_ftp()
    for p in FLAGS.values():
        try:
            ftp.delete(p)
        except Exception:
            pass
    ftp.quit()
    print("test flags removed")


def judge(text):
    """The report: (lines to print, failures)."""
    out, bad = [], []
    lines = text.splitlines()
    grab = lambda pat: [m for m in (re.search(pat, l) for l in lines) if m]
    con = grab(r"direct memory (\d+) MiB, system RAM free (\d+) MiB \(([^)]*)\)")
    if con:
        out.append(f"memoria directa {con[0][1]} MiB, RAM del sistema libre al arrancar {con[0][2]} MiB ({con[0][3]})")
    else:
        bad.append("no está la línea del arranque (¿es el registro del 27B?)")
    for m in grab(r"\[ps4ai\] (\d+) MiB of GPU memory"):
        out.append(f"bloque del motor: {m[1]} MiB")
    for m in grab(r"27B: lm_head (\d+) rows in GPU memory \+ (\d+) probes, (\d+) rows on the disk; .* DeltaNet state (\w+)"):
        out.append(f"lm_head: {m[1]} filas en la GPU + {m[2]} sondas, {m[3]} en el disco; estado DeltaNet {m[4]}")
    for m in grab(r"lean build: screen copies (\d+) MiB, (\d+) MiB left to the system's dialogs"):
        out.append(f"paquete ligero: copias de pantalla {m[1]} MiB, {m[2]} MiB para los diálogos del sistema")
    for m in grab(r"27B: cache (\d)-bit k / (\d)-bit v \(/data/garlic_kv.txt\)"):
        out.append(f"caché KV: k {m[1]} bits / v {m[2]} bits (pedido con --kv)")
    for m in grab(r"27B: lm_head pack (\w+): (\d+) rows in (\d+) ms"):
        out.append(f"lm_head: paquete de {'código' if m[1] == 'code' else 'chat'} cargado ({m[2]} filas en {m[3]} ms)")
    for m in grab(r"27B: float activations in (\d+) products \((.*)\)"):
        out.append(f"activaciones float en {m[1]} productos ({m[2]}); el resto int8")
    for m in grab(r"context: (.*)"):
        out.append(f"contexto: {m[1]}")
    ready = grab(r"language model ready; GPU memory used (\d+) of (\d+) MiB; context cache ([^,]*), (\d+) tokens")
    if ready:
        r = ready[-1]
        out.append(f"modelo listo: {r[1]} de {r[2]} MiB usados ({int(r[2]) - int(r[1])} libres), caché {r[3]}, "
                   f"contexto {r[4]}")
    else:
        bad.append("el modelo no llegó a estar listo")
    fin = grab(r"ready: GPU memory used (\d+) of (\d+) MiB; system RAM free (\d+) MiB; context (\d+).*system prompt state (\w+ ?\w*)")
    if fin:
        r = fin[-1]
        out.append(f"todo listo: {r[1]} de {r[2]} MiB, RAM del sistema libre {r[3]} MiB, contexto {r[4]}, estado del "
                   f"prompt de sistema {r[5]}")
    for m in grab(r"(error: .*|cannot .*|does not fit.*|not supported.*|GPU did not finish.*)"):
        if "context: " not in m.string:   # (a context that falls back to a shorter one is said above)
            bad.append(m[1])
    for m in grab(r"speed test \(.*\): (\d+) tokens after a prompt of (\d+), ([\d.]+) tokens/s: (.*)"):
        out.append(f"velocidad: {m[3]} fichas/s ({m[1]} fichas): {m[4][:100]}")
    prompts = grab(r"kv test: prompt of (\d+) tokens in ([\d.]+) s \(([\d.]+) ms per token")
    answers = grab(r"kv test answer \((\d+) tokens at position (\d+)\+, ([\d.]+) tokens/s\): (.*)")
    asked = grab(r"kv test facts \(variant (\d+)\): (.*)")
    tally = {}
    for i, a in enumerate(answers):
        n = int(a[2])
        if i < len(asked):   # (the facts the app logged; older logs: the original test's)
            v, words = int(asked[i][1]), asked[i][2].split()
        else:
            v = 0
            words = [w for _, w in FACTS[:2] + (FACTS[2:3] if n > 7000 else []) + (FACTS[3:4] if n > 14000 else [])
                     + (FACTS[4:] if n > 29000 else [])]
        found = [w for w in words if w.lower() in a[4].lower()]
        p = prompts[i] if i < len(prompts) else None
        out.append(f"recuerdo a {n} fichas (variante {v}): {len(found)} de {len(words)} datos"
                   + (f"; prompt {p[2]} s ({p[3]} ms/ficha)" if p else "") + f"; respuesta a {a[3]} fichas/s: "
                   f"{a[4][:120]}")
        if len(found) < len(words):
            bad.append(f"recuerdo a {n} fichas (variante {v}): faltan {[w for w in words if w not in found]}")
        key = len(words)
        t = tally.setdefault(key, [0, 0, 0, 0])
        t[0] += 1
        t[1] += len(found) == len(words)
        t[2] += len(found)
        t[3] += len(words)
    for k in sorted(tally):
        t = tally[k]
        if t[0] > 1:
            out.append(f"  con {k} datos: {t[1]} de {t[0]} variantes completas, {t[2]} de {t[3]} datos")
    if not answers:
        out.append("(sin pruebas de contexto: prepare antes de abrir la app)")
    for m in grab(r"reply of (\d+) tokens \((\w+), ([\d.]+) tokens/s in the engine.*?\): (.*)"):
        out.append(f"respuesta: {m[1]} fichas a {m[3]} fichas/s: {m[4][:100]}")
    for m in grab(r"27B lm_head: (\d+) checks read (\d+) rows from the disk \(([\d.]+) s\); (\d+) tokens came from them"):
        out.append(f"  filas raras: {m[1]} comprobaciones, {m[2]} filas leídas del disco en {m[3]} s, {m[4]} fichas de ellas")
    return out, bad


def cmd_report():
    ftp = b.ps4_ftp()
    buf = io.BytesIO()
    ftp.retrbinary(f"RETR {LOG}", buf.write)
    ftp.quit()
    text = buf.getvalue().decode("utf-8", "replace")
    if arg("save"):
        Path(arg("save")).mkdir(parents=True, exist_ok=True)
        (Path(arg("save")) / f"ps4ai_log_27b_{time.strftime('%Y%m%d_%H%M%S')}.txt").write_text(text, encoding="utf-8")
    out, bad = judge(text)
    print("\n".join(out))
    print("\nBIEN" if not bad else "\nMAL:\n  " + "\n  ".join(bad))
    sys.exit(1 if bad else 0)


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmds = {"upload": cmd_upload, "prepare": cmd_prepare, "ask": cmd_ask, "report": cmd_report, "clean": cmd_clean}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    if sys.argv[1] == "report" and arg("file"):   # (a log already on the PC)
        out, bad = judge(Path(arg("file")).read_text(encoding="utf-8", errors="replace"))
        print("\n".join(out))
        print("\nBIEN" if not bad else "\nMAL:\n  " + "\n  ".join(bad))
        sys.exit(1 if bad else 0)
    cmds[sys.argv[1]]()


if __name__ == "__main__":
    main()
