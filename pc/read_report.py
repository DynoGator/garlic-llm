"""Garlic LLM's log back from a photo of the TV (Settings > Report and log): finds the QR code, undoes base45 and
deflate (chat/report.c) and prints the log, or writes it to a file. Reading a photo needs zxing-cpp
(pip install zxing-cpp pillow).
Run: python read_report.py photo.jpg [out.txt]       (also accepts the QR's text itself, starting with GL1:)"""
import sys
import zlib
from pathlib import Path

B45 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ $%*+-./:"


def unbase45(s):
    out = bytearray()
    for i in range(0, len(s) - 2, 3):
        v = B45.index(s[i]) + 45 * B45.index(s[i + 1]) + 2025 * B45.index(s[i + 2])
        out += bytes([v >> 8, v & 255])
    if len(s) % 3 == 2:
        out.append(B45.index(s[-2]) + 45 * B45.index(s[-1]))
    return bytes(out)


def decode_text(t):
    if not t.startswith("GL1:"):
        raise ValueError("not a Garlic LLM report")
    return zlib.decompress(unbase45(t[4:]), -15).decode("utf-8", "replace")


def read_photo(path):
    import zxingcpp
    from PIL import Image
    img = Image.open(path)
    for scale in (1.0, 0.5, 2.0):
        im = img if scale == 1.0 else img.resize((int(img.width * scale), int(img.height * scale)))
        for r in zxingcpp.read_barcodes(im):
            if r.text.startswith("GL1:"):
                return r.text
    raise SystemExit("no Garlic LLM QR code found in the photo")


def main():
    src = sys.argv[1]
    text = src if src.startswith("GL1:") else read_photo(src)
    log = decode_text(text)
    if len(sys.argv) > 2:
        Path(sys.argv[2]).write_text(log, encoding="utf-8")
        print(f"{len(log)} characters written to {sys.argv[2]}")
    else:
        sys.stdout.reconfigure(encoding="utf-8")
        print(log)


if __name__ == "__main__":
    main()
