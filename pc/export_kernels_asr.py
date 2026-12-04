"""The dictation's GPU kernels on their own: shaders/asr.cl (parakeet.cl and nemotron.cl) ->
chat/assets_27b/kernels_asr.bin. The 27B mode loads them with the dictation model, while the user dictates
(chat/engine_asr27.inc), so its own kernels.bin and kernels32.bin stay as they are.

Run: python export_kernels_asr.py [--out=DIR]
"""
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import export_chat  # noqa: E402

if __name__ == "__main__":
    import tempfile
    out = next((a.split("=", 1)[1] for a in sys.argv if a.startswith("--out=")), None)
    final = Path(out) if out else HERE.parent / "chat" / "assets_27b"
    final.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as td:   # (export_kernels writes kernels.bin: made apart, kept under its name)
        export_chat.OUT = Path(td)
        export_chat.export_kernels("asr")
        (final / "kernels_asr.bin").write_bytes((Path(td) / "kernels.bin").read_bytes())
    (HERE.parent / "shaders" / "asr.o").unlink(missing_ok=True)
    print(f"-> {final / 'kernels_asr.bin'}")
