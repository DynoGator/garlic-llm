"""The 9B with a second block of GPU memory (64K of context) measured on the console, over FTP and the app's API
(set PS4_IP, see build.py). The app itself is started from the console; the tests are files in /data, read by the app
when it starts, and requests to its API (turned on in the app's settings).

  python pc/console_9b64.py upload         build/chat/*PSAI00009*.pkg (python build_chat.py --test) to
                                           /data/pkg/Garlic-LLM-9b64k.pkg; install it with
                                           GoldHEN's package installer
  python pc/console_9b64.py kvtest [--noblock] [--waves=N]
         the context tests at the next start (chat/main.c kv_split_test: a speed test, then recall and speed at 4.5K,
         7.8K, 14.7K, 29.7K and, with 64K of context, 60K tokens). --noblock: that start goes without the second
         block (the one-try marker is left as a start that ended early would leave it): 32K, as before the block.
         --waves: waves per dispatch of the attention (default: the engine's, 72)
  python pc/console_9b64.py api [--tokens=60000] [--sys=6000]
         through the API, with the app open and no test at start-up: a conversation of about that many tokens with
         one fact in its instructions and one at the start of its text, read cold; the same request again (its kept
         state); another question with the same instructions (the instructions' own kept state). Prints the times
         and whether the facts came back; the app's log has the exact reading times (report)
  python pc/console_9b64.py report [--file=LOG] [--save=DIR]   the app's log, read and summed up
  python pc/console_9b64.py clean          the test files removed (the app starts as usual)

A whole turn: upload, install; kvtest, start, wait for the answer at 60K (about 50 minutes), report --save=runs;
kvtest --noblock, start, wait for the answer at 29.7K, report --save=runs; clean, start, api, report --save=runs.
"""

import io
import json
import re
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import build as b  # noqa: E402

LOG = "/data/ps4ai_log.txt"
FLAGS = {"kvtest": "/data/garlic_kvtest.txt", "attn": "/data/garlic_attn.txt"}
MARKER = "/data/garlic_ext_try.txt"
API_PORT = 8080
FACTS = ["7351", "GIRASOL", "TURQUESA", "PELÍCANO", "CUSCO", "MARACUYÁ", "ORINOCO", "COBRE"]
FACTS_AT = [0, 0, 7000, 14000, 22000, 29000, 44000, 59000]   # the prompt's length from which each fact is in it
FILLER = ("La lluvia caía despacio sobre los tejados del pueblo mientras los vecinos conversaban en la plaza sobre la "
          "cosecha, el precio del pan y las fiestas del verano que pronto llegarían. ")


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


def drop(ftp, *paths):
    for p in paths:
        try:
            ftp.delete(p)
        except Exception:
            pass


def cmd_upload():
    pkgs = sorted((b.ROOT / "build" / "chat").glob("*PSAI00009*.pkg"))
    if not pkgs:
        sys.exit("no test package in build/chat (python build_chat.py --test)")
    ftp = b.ps4_ftp(timeout=60)
    with open(pkgs[-1], "rb") as f:
        ftp.storbinary("STOR /data/pkg/Garlic-LLM-9b64k.pkg", f, blocksize=1 << 20)
    ftp.quit()
    print(f"/data/pkg/Garlic-LLM-9b64k.pkg: {pkgs[-1].stat().st_size / 2**20:.0f} MiB; install it from GoldHEN's "
          "package installer (it replaces Garlic LLM test, PSAI00009)")


def cmd_kvtest():
    ftp = b.ps4_ftp()
    put_text(ftp, FLAGS["kvtest"], "1")
    if arg("waves"):
        put_text(ftp, FLAGS["attn"], f"1 {int(arg('waves'))}")
    else:
        drop(ftp, FLAGS["attn"])
    if "--noblock" in sys.argv:
        put_text(ftp, MARKER, "console_9b64.py: the next start goes without the second block of memory.\n")
    else:
        drop(ftp, MARKER)
    ftp.quit()
    print("ready: context tests at the next start" + (", without the second block (32K)" if "--noblock" in sys.argv
                                                      else "") + "; start Garlic LLM test, wait for the last recall "
          "answer, then: report")


def cmd_clean():
    ftp = b.ps4_ftp()
    drop(ftp, *FLAGS.values(), MARKER)
    ftp.quit()
    print("test files removed")


def ask(messages, max_tokens=64):
    """One request to the app's API: (text, usage, seconds)."""
    if not b.PS4_IP:
        sys.exit("Set the PS4_IP environment variable to your console's address.")
    body = json.dumps({"messages": messages, "max_tokens": max_tokens, "temperature": 0, "think": False}).encode()
    req = urllib.request.Request(f"http://{b.PS4_IP}:{API_PORT}/v1/chat/completions", data=body,
                                 headers={"Content-Type": "application/json"})
    t0 = time.time()
    with urllib.request.urlopen(req, timeout=3 * 3600) as r:
        out = json.loads(r.read().decode("utf-8"))
    return out["choices"][0]["message"].get("content") or "", out.get("usage", {}), time.time() - t0


def cmd_api():
    total, sys_tokens = int(arg("tokens", "60000")), int(arg("sys", "6000"))
    # the filler's tokens: asked of the app itself (a short request)
    _, u, _ = ask([{"role": "user", "content": FILLER * 20}], 1)
    per = (u["prompt_tokens"] - 20) / 20
    print(f"relleno: {per:.1f} fichas por frase")
    system = ("Eres un asistente que responde en una línea. El código de la obra es ZAFIRO-48. "
              + FILLER * int(sys_tokens / per))
    text = ("Lee este texto con atención. El río secreto es ORINOCO. " + FILLER * int((total - sys_tokens) / per)
            + "\n¿Cuál es el código de la obra y cuál es el río secreto? Responde en una línea.")
    first = [{"role": "system", "content": system}, {"role": "user", "content": text}]
    other = [{"role": "system", "content": system},
             {"role": "user", "content": "¿Cuál es el código de la obra? Responde en una línea."}]
    bad = []
    for name, msgs, facts in (("lectura en frío", first, ("ZAFIRO-48", "ORINOCO")),
                              ("la misma petición otra vez (estado guardado de la conversación)", first,
                               ("ZAFIRO-48", "ORINOCO")),
                              ("otra pregunta con las mismas instrucciones (su estado guardado)", other, ("ZAFIRO-48",))):
        ans, u, dt = ask(msgs)
        found = [f for f in facts if f.lower() in ans.lower()]
        print(f"{name}: {u.get('prompt_tokens', '?')} fichas de prompt, {dt:.1f} s; {len(found)} de {len(facts)} datos: "
              f"{ans.strip()[:100]}")
        if len(found) < len(facts):
            bad.append(f"{name}: faltan {[f for f in facts if f not in found]}")
    print("\nBIEN" if not bad else "\nMAL:\n  " + "\n  ".join(bad))
    print("los tiempos exactos de lectura están en el registro: report")
    return 1 if bad else 0


def judge(text):
    """The report: lines to print, and the failures."""
    out, bad = [], []
    lines = text.splitlines()
    grab = lambda pat: [m for m in (re.search(pat, l) for l in lines) if m]
    for m in grab(r"(second block[^:]*: .*)"):
        out.append(m[1])
    for m in grab(r"(embedding rows: .*)"):
        out.append(m[1])
    for m in grab(r"attention: (long-context kernels.*|the kernels of 1.21.*)"):
        out.append(f"atención: {m[1]}")
    for m in grab(r"speed test \(.*\): (\d+) tokens after a prompt of (\d+), ([\d.]+) tokens/s"):
        out.append(f"contexto corto: {m[3]} fichas/s ({m[1]} fichas)")
    prompts = grab(r"kv test: prompt of (\d+) tokens in ([\d.]+) s \(([\d.]+) ms per token")
    answers = grab(r"kv test answer \((\d+) tokens at position (\d+)\+, ([\d.]+) tokens/s\): (.*)")
    for i, a in enumerate(answers):
        n = int(a[2])
        facts = [f for f, at in zip(FACTS, FACTS_AT) if n > at]
        found = [w for w in facts if w.lower() in a[4].lower()]
        p = prompts[i] if i < len(prompts) else None
        out.append(f"recuerdo a {n:6d} fichas: {len(found)} de {len(facts)} datos; respuesta {a[3]:>5} fichas/s"
                   + (f"; prompt {p[2]} s ({p[3]} ms/ficha)" if p else "") + f": {a[4][:90]}")
        if len(found) < len(facts):
            bad.append(f"recuerdo a {n} fichas: faltan {[w for w in facts if w not in found]}")
    for m in grab(r"api: prompt of (\d+) tokens \((\d+) kept from the last request\) in ([\d.]+) s"):
        read = int(m[1]) - int(m[2])
        out.append(f"API: prompt de {m[1]} fichas, {m[2]} guardadas, {read} leídas en {m[3]} s"
                   + (f" ({1e3 * float(m[3]) / read:.1f} ms/ficha)" if read > 64 else ""))
    for m in grab(r"api: the state after the instructions \((\d+) tokens\)"):
        out.append(f"API: estado tras las instrucciones guardado ({m[1]} fichas)")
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


def main():
    sys.stdout.reconfigure(encoding="utf-8")
    cmds = {"upload": cmd_upload, "kvtest": cmd_kvtest, "api": cmd_api, "report": cmd_report, "clean": cmd_clean}
    if len(sys.argv) < 2 or sys.argv[1] not in cmds:
        sys.exit(__doc__)
    sys.exit(cmds[sys.argv[1]]() or 0)


if __name__ == "__main__":
    main()
