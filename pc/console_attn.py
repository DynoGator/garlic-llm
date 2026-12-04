"""The long-context attention (shaders/attn_long.h, chat/engine_attn.inc) measured on the console, over FTP (GoldHEN's
server; set PS4_IP, see build.py). The app itself is started from the console (the controller, or a remote-play
client); everything else goes through files in /data, read by the app when it starts.

  python pc/console_attn.py upload                 build/chat/*PSAI00009*.pkg (python build_chat.py --test) to
                                                   /data/pkg/Garlic-LLM-atencion.pkg; install it with GoldHEN
  python pc/console_attn.py kvtest --old|--new [--waves=N]
         the context tests at the next start (chat/main.c kv_split_test: a speed test, then recall at 4.5K, 7.8K,
         14.7K and 29.7K tokens), with the attention of 1.21 (--old) or the new one (--new, N waves per dispatch,
         default 144). One start each: compare the two reports.
  python pc/console_attn.py prof [--pos=14000] [--reps=3]
         the per-dispatch profile at the next start (engine_spec.inc spec_profile): the verification of 1-4 rows and
         the draft at that position with the kernels of 1.21 (mask 0) and with every shortcut (the new attention
         among them), the attention swept over 36..432 waves per dispatch, then spec_vtest (the logits of each
         shortcut against mask 0)
  python pc/console_attn.py exact [--tokens=128]
         answers of /data/garlic_spectest_ids.bin, greedy and at T 0.7, with mask 0 against mask 63 (every shortcut
         but the new attention: the same tokens) and 127 (all): how the new attention's rounding moves the text
  python pc/console_attn.py report [--file=LOG] [--save=DIR]   the app's log, read and summed up
  python pc/console_attn.py clean                  the test files removed (the app starts as usual)
  python pc/console_attn.py kernels [--file=K]     registers and scratch of a kernels.bin's kernels, before uploading

A whole run: upload; kvtest --old; start the app, wait for "kv test answer" at 29.7K (~20 min); report --save=runs;
kvtest --new; start again; report --save=runs; prof; start; report; clean.
"""

import io
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build as b  # noqa: E402

LOG = "/data/ps4ai_log.txt"
FLAGS = {"kvtest": "/data/garlic_kvtest.txt", "attn": "/data/garlic_attn.txt", "prof": "/data/garlic_specprof.txt",
         "spectest": "/data/garlic_spectest.txt", "fast": "/data/garlic_fast.txt"}
VTEST_MAX = 0.5                 # logits further apart than this between the old and the new attention: wrong
FACTS = [("número", "7351"), ("palabra", "GIRASOL"), ("color", "TURQUESA"), ("animal", "PELÍCANO"),
         ("ciudad", "CUSCO"), ("fruta", "MARACUYÁ")]


def arg(k, d=None):
    return next((a.split("=", 1)[1] for a in sys.argv if a.startswith(f"--{k}=")), d)


def put_text(ftp, path, text):
    """A small file, written under another name and renamed: the app must not read one half written."""
    tmp = path + ".up"
    ftp.storbinary(f"STOR {tmp}", io.BytesIO(text.encode("utf-8")))
    try:
        ftp.delete(path)
    except Exception:
        pass
    ftp.rename(tmp, path)


def drop(ftp, *names):
    for n in names:
        try:
            ftp.delete(FLAGS[n])
        except Exception:
            pass


def cmd_upload():
    pkgs = sorted((b.ROOT / "build" / "chat").glob("*PSAI00009*.pkg"))
    if not pkgs:
        sys.exit("no test package in build/chat (python build_chat.py --test)")
    ftp = b.ps4_ftp(timeout=60)
    with open(pkgs[-1], "rb") as f:
        ftp.storbinary("STOR /data/pkg/Garlic-LLM-atencion.pkg", f, blocksize=1 << 20)
    ftp.quit()
    print(f"/data/pkg/Garlic-LLM-atencion.pkg: {pkgs[-1].stat().st_size / 2**20:.0f} MiB; install it from GoldHEN's "
          "package installer (it replaces Garlic LLM test, PSAI00009)")


def cmd_kvtest():
    old = "--old" in sys.argv
    if old == ("--new" in sys.argv):
        sys.exit("kvtest --old or --new")
    ftp = b.ps4_ftp()
    put_text(ftp, FLAGS["kvtest"], "1")
    put_text(ftp, FLAGS["attn"], "0" if old else f"1 {int(arg('waves', '144'))}")
    drop(ftp, "prof", "spectest", "fast")
    ftp.quit()
    print(f"ready: context tests with the {'attention of 1.21' if old else 'new attention'}; start Garlic LLM test, "
          "wait for the recall answer at 29.7K tokens, then: report")


def cmd_prof():
    ftp = b.ps4_ftp()
    put_text(ftp, FLAGS["prof"], f"{int(arg('pos', '14000'))} {int(arg('reps', '3'))}")
    put_text(ftp, FLAGS["kvtest"], "0")
    drop(ftp, "attn", "spectest", "fast")
    ftp.quit()
    print(f"ready: profile at {arg('pos', '14000')} at the next start (a few minutes: the context is filled first); "
          "then report")


def cmd_exact():
    ftp = b.ps4_ftp()
    put_text(ftp, FLAGS["spectest"], f"{int(arg('tokens', '128'))} 63 127")
    put_text(ftp, FLAGS["kvtest"], "0")
    drop(ftp, "attn", "prof", "fast")
    ftp.quit()
    print("ready: exactness answers at the next start (needs /data/garlic_spectest_ids.bin); then report")


def cmd_clean():
    ftp = b.ps4_ftp()
    drop(ftp, *FLAGS)
    ftp.quit()
    print("test files removed")


def judge(text):
    """The report: lines to print, and the failures."""
    out, bad = [], []
    lines = text.splitlines()
    grab = lambda pat: [m for m in (re.search(pat, l) for l in lines) if m]
    for m in grab(r"attention: (long-context kernels.*|the kernels of 1.21.*)"):
        out.append(f"atención: {m[1]}")
    for m in grab(r"speed test \(.*\): (\d+) tokens after a prompt of (\d+), ([\d.]+) tokens/s"):
        out.append(f"contexto corto: {m[3]} fichas/s ({m[1]} fichas)")
    prompts = grab(r"kv test: prompt of (\d+) tokens in ([\d.]+) s \(([\d.]+) ms per token")
    answers = grab(r"kv test answer \((\d+) tokens at position (\d+)\+, ([\d.]+) tokens/s\): (.*)")
    for i, a in enumerate(answers):
        n = int(a[2])
        facts = FACTS[:2] + (FACTS[2:3] if n > 7000 else []) + (FACTS[3:4] if n > 14000 else []) + \
            (FACTS[4:] if n > 29000 else [])
        found = [w for _, w in facts if w.lower() in a[4].lower()]
        p = prompts[i] if i < len(prompts) else None
        out.append(f"recuerdo a {n:6d} fichas: {len(found)} de {len(facts)} datos; respuesta {a[3]:>5} fichas/s"
                   + (f"; prompt {p[2]} s ({p[3]} ms/ficha)" if p else "") + f": {a[4][:80]}")
        if len(found) < len(facts):
            bad.append(f"recuerdo a {n} fichas: faltan {[w for _, w in facts if w not in found]}")
    # profile: per mask, the verification of 3 rows and the draft over 3 pairs, with their attention
    mask = None
    cur = None
    for l in lines:
        m = re.search(r"prof: verification shortcuts mask (\d+)", l)
        if m:
            mask = int(m[1])
            continue
        m = re.search(r"prof (verify (\d) rows at (\d+)|draft over (\d) pairs[^:]*)[^:]*: GPU ([\d.]+) ms", l)
        if m:
            cur = (m[1], float(m[5]))
            if (m[2] == "3") or (m[4] == "3"):
                out.append(f"perfil máscara {mask}: {m[1].split(' (')[0]}: GPU {m[5]} ms")
            continue
        m = re.search(r"prof\s+(attn|qk|m:att)\s+(\d+) disp\s+([\d.]+) ms", l)
        if m and cur and (" 3 rows" in cur[0] or "over 3 pairs" in cur[0]):
            out.append(f"    {m[1]:6s} {m[2]:>3} despachos {m[3]:>8} ms")
    for m in grab(r"prof attn waves (\d+): verify 3 rows at (\d+): attention ([\d.]+) ms, GPU ([\d.]+) ms"):
        out.append(f"ondas {m[1]:>4}: atención {m[3]} ms, verificación {m[4]} ms (posición {m[2]})")
    vt = 0
    for m in grab(r"vtest T ([\d.]+) rows (\d) mask\s+(\d+): (\d+) of (\d+) logits differ \(max ([^)]*)\), argmax same in "
                  r"(\d+) of (\d+) rows; (.*)$"):
        if m[3] not in ("64", "127"):
            continue
        vt += 1
        nan = "NOT FINITE" in m[9] or (int(m[4]) > 0 and float(m[6]) == 0.0)   # (logits differ by 0: a NaN)
        dec = "DECISION DIFFERS" in m[9]
        out.append(f"vtest T {m[1]} {m[2]} filas máscara {m[3]}: {m[4]} de {m[5]} logits distintos (máx {m[6]}), "
                   f"argmax igual en {m[7]} de {m[8]}" + ("; DECISIÓN DISTINTA" if dec else "") + ("; NaN" if nan else ""))
        # rounding moves logits by hundredths; a wrong attention by units (VTEST_MAX: see the notes)
        if nan or m[7] != m[8] or float(m[6]) > VTEST_MAX or (dec and m[1] == "0.0"):
            bad.append(f"vtest T {m[1]} {m[2]} filas máscara {m[3]}: la atención nueva no da los logits de la vieja")
    prof = any("prof: filling the context" in l for l in lines)
    if prof and not any("prof: done" in l for l in lines):
        bad.append("perfil sin «prof: done»: cuelgue o error a medias")
    elif prof and not vt:
        bad.append("perfil sin vtest de las máscaras 64/127: la atención nueva no estaba activa")
    if len(prompts) > len(answers):
        bad.append("prueba de contexto sin terminar (prompt leído y sin respuesta)")
    if any("spec test: mask" in l for l in lines) and not any("spec test: done" in l for l in lines):
        bad.append("prueba de exactitud sin «spec test: done»")
    for m in grab(r"spec test: mask (\d+): (\d+) of (\d+) runs with the same tokens; engine ([\d.]+) -> ([\d.]+) tokens/s"):
        out.append(f"exactitud máscara {m[1]}: {m[2]} de {m[3]} respuestas con las mismas fichas; {m[4]} -> {m[5]} fichas/s")
        if m[1] == "63" and m[2] != m[3]:
            bad.append("la máscara 63 (sin la atención nueva) ya no da las mismas fichas que la 0")
    for m in grab(r"(GPU did not finish.*|error: .*)"):
        bad.append(m[1])
    if not out:
        bad.append("nada que leer en el registro (¿se abrió la app tras preparar?)")
    return out, bad


def cmd_report():
    if arg("file"):
        text = Path(arg("file")).read_text(encoding="utf-8", errors="replace")
    else:
        ftp = b.ps4_ftp()
        buf = io.BytesIO()
        ftp.retrbinary(f"RETR {LOG}", buf.write)
        ftp.quit()
        text = buf.getvalue().decode("utf-8", "replace")
        if arg("save"):
            Path(arg("save")).mkdir(parents=True, exist_ok=True)
            (Path(arg("save")) / f"ps4ai_log_{time.strftime('%Y%m%d_%H%M%S')}.txt").write_text(text, encoding="utf-8")
    out, bad = judge(text)
    print("\n".join(out))
    print("\nBIEN" if not bad else "\nMAL:\n  " + "\n  ".join(bad))
    return 1 if bad else 0


def cmd_kernels():
    """VGPR, SGPR, LDS and scratch of the kernels of a kernels.bin (--file=, default chat/assets_9b/kernels.bin), from
    their COMPUTE_PGM_RSRC1/2 as the engine writes them: any kernel with scratch would find no scratch memory (the
    engine sets none), SGPR over 104 do not exist on gfx7; the attention kernels are listed."""
    import struct
    d = Path(arg("file") or b.ROOT / "chat" / "assets_9b" / "kernels.bin").read_bytes()
    bad = 0
    for i in range(struct.unpack_from("<I", d, 4)[0]):
        name, _, r1, r2 = struct.unpack_from("<32sIII", d, 12 + i * 52)
        name = name.split(b"\0")[0].decode()
        vg, sg, lds = ((r1 & 63) + 1) * 4, ((r1 >> 6 & 15) + 1) * 8, (r2 >> 15 & 511) * 512
        why = [w for c, w in ((r2 & 1, "SCRATCH"), (sg > 104, "SGPR > 104"), (vg > 128, "una onda por SIMD")) if c]
        bad += bool(r2 & 1) or sg > 104
        if re.match(r"attn_(tq\d*w?_r|merge_tq)|qk_rope_cache_tq\d*w?_rows", name) or (r2 & 1) or sg > 104:
            print(f"{name:28s} VGPR {vg:3d}  SGPR {sg:3d}  LDS {lds:5d} B  {', '.join(why)}")
    print("BIEN: ningún núcleo con scratch ni más de 104 SGPR" if not bad else "MAL: no subir este kernels.bin")
    return 1 if bad else 0


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmds = {"upload": cmd_upload, "kvtest": cmd_kvtest, "prof": cmd_prof, "exact": cmd_exact, "report": cmd_report,
            "clean": cmd_clean, "kernels": cmd_kernels}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    sys.exit(cmds[sys.argv[1]]() or 0)


if __name__ == "__main__":
    main()
