"""Pure-Python PS4 Fake PKG (FPKG) & Orbis PFS/PFSC random-access reader and extractor.

Uses stdlib ctypes (libcrypto EVP_aes_128_xts), hashlib, hmac, struct, and zlib — zero third-party packages.
Allows:
  1. Listing and extracting embedded model weights (e.g. qwen3.5-9b-q4s.bin, qwen3.5-9b-mtp.bin, bonsai-2.5-27b-t1.bin)
     from all-in-one PS4 Fake PKGs (such as Garlic-LLM-*-1.22.pkg or DarkGarlic-LLM-1.20-full.pkg) on modern Linux
     without .NET / libssl1.1 / PkgTool.Core.
  2. Random-access reading (local path or HTTP Range URL via gguf_read.open_source) so pc/variant_27b.py --base can
     point directly at Garlic-LLM-27B-1.22.pkg (or its Hugging Face URL) without extracting 6 GiB to disk first.

CLI:
  python pc/fpkg_read.py <path_or_url.pkg> --list
  python pc/fpkg_read.py <path_or_url.pkg> --extract <inner_path> <dest_file>
"""
from __future__ import annotations

import ctypes
import ctypes.util
import hashlib
import hmac
import struct
import sys
import zlib
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
from gguf_read import open_source  # noqa: E402

PFS_MAGIC = 20130315
PFSC_MAGIC = 0x43534650
PFS_MODE_SIGNED = 0x1
PFS_MODE_64BIT = 0x2
PFS_MODE_ENCRYPTED = 0x4
XTS_SECTOR_SIZE = 0x1000


def _load_libcrypto():
    for candidate in ("libcrypto.so.3", "libcrypto.so.1.1", ctypes.util.find_library("crypto")):
        if not candidate:
            continue
        try:
            lib = ctypes.CDLL(candidate)
            lib.EVP_CIPHER_CTX_new.restype = ctypes.c_void_p
            lib.EVP_CIPHER_CTX_free.argtypes = [ctypes.c_void_p]
            lib.EVP_aes_128_xts.restype = ctypes.c_void_p
            lib.EVP_DecryptInit_ex.argtypes = [
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.c_char_p,
            ]
            lib.EVP_DecryptUpdate.argtypes = [
                ctypes.c_void_p,
                ctypes.c_char_p,
                ctypes.POINTER(ctypes.c_int),
                ctypes.c_char_p,
                ctypes.c_int,
            ]
            return lib
        except OSError:
            continue
    raise RuntimeError("OpenSSL libcrypto shared library not found for AES-128-XTS Fake PKG decryption")


_LIBCRYPTO = None


def _get_libcrypto():
    global _LIBCRYPTO
    if _LIBCRYPTO is None:
        _LIBCRYPTO = _load_libcrypto()
    return _LIBCRYPTO


def compute_fpkg_ekpfs(content_id: str, passcode: str = "0" * 32) -> bytes:
    if len(content_id) != 36:
        raise ValueError(f"Expected 36-char Content ID, got {content_id!r}")
    if len(passcode) != 32:
        raise ValueError("Expected 32-char passcode")
    h_idx = hashlib.sha256(struct.pack(">I", 1)).digest()
    h_cid = hashlib.sha256(content_id.encode("ascii").ljust(48, b"\0")).digest()
    return hashlib.sha256(h_idx + h_cid + passcode.encode("ascii")).digest()


def derive_pfs_xts_keys(ekpfs: bytes, seed: bytes, new_crypt: bool = False) -> tuple[bytes, bytes]:
    key = hmac.new(ekpfs, seed, hashlib.sha256).digest() if new_crypt else ekpfs
    enc = hmac.new(key, struct.pack("<I", 1) + seed, hashlib.sha256).digest()
    return enc[:16], enc[16:]  # (tweak_key, data_key)


class _XtsReader:
    """Random-access AES-128-XTS reader over [base_off, base_off + pfs_size) of a source."""

    def __init__(self, src, base_off: int, data_key: bytes, tweak_key: bytes, start_sector: int):
        self.src = src
        self.base_off = base_off
        self.ossl_key = data_key + tweak_key
        self.start_sector = start_sector
        self.lib = _get_libcrypto()
        self.ctx = self.lib.EVP_CIPHER_CTX_new()
        self.cipher = self.lib.EVP_aes_128_xts()

    def __del__(self):
        if getattr(self, "ctx", None) and getattr(self, "lib", None):
            self.lib.EVP_CIPHER_CTX_free(self.ctx)
            self.ctx = None

    def read(self, pos: int, size: int) -> bytes:
        if size <= 0:
            return b""
        sec0 = pos // XTS_SECTOR_SIZE
        sec1 = (pos + size - 1) // XTS_SECTOR_SIZE
        raw_start = sec0 * XTS_SECTOR_SIZE
        raw_len = (sec1 - sec0 + 1) * XTS_SECTOR_SIZE
        raw = self.src.read(self.base_off + raw_start, raw_len)

        out = bytearray(raw_len)
        out_buf = ctypes.create_string_buffer(XTS_SECTOR_SIZE)
        out_len = ctypes.c_int()

        for i in range(sec1 - sec0 + 1):
            sec = sec0 + i
            chunk = raw[i * XTS_SECTOR_SIZE : (i + 1) * XTS_SECTOR_SIZE]
            if sec >= self.start_sector:
                iv = struct.pack("<QQ", sec, 0)
                self.lib.EVP_DecryptInit_ex(self.ctx, self.cipher, None, self.ossl_key, iv)
                self.lib.EVP_DecryptUpdate(self.ctx, out_buf, ctypes.byref(out_len), chunk, XTS_SECTOR_SIZE)
                out[i * XTS_SECTOR_SIZE : (i + 1) * XTS_SECTOR_SIZE] = out_buf.raw
            else:
                out[i * XTS_SECTOR_SIZE : (i + 1) * XTS_SECTOR_SIZE] = chunk

        rel = pos - raw_start
        return bytes(out[rel : rel + size])


class _PlainSubReader:
    def __init__(self, parent, offset: int, blocks: list[int] | None = None, block_size: int = 0x10000):
        self.parent = parent
        self.offset = offset
        self.blocks = blocks
        self.block_size = block_size

    def read(self, pos: int, size: int) -> bytes:
        if size <= 0:
            return b""
        if self.blocks is None:
            return self.parent.read(self.offset + pos, size)
        out = bytearray()
        rem = size
        cur = pos
        while rem > 0:
            b_idx = cur // self.block_size
            in_b = cur % self.block_size
            take = min(rem, self.block_size - in_b)
            phys = self.blocks[b_idx] * self.block_size + in_b
            out.extend(self.parent.read(phys, take))
            cur += take
            rem -= take
        return bytes(out)


class _PfscReader:
    """Random-access PFSC (zlib block-compressed inner PFS) reader."""

    def __init__(self, parent):
        self.parent = parent
        hdr = parent.read(0, 0x30)
        magic, unk4, _unk8, bsz, bsz2, boff, _dstart, dlen = struct.unpack_from("<IIIIqqQq", hdr, 0)
        if magic != PFSC_MAGIC or unk4 != 0 or bsz != bsz2:
            raise ValueError("Invalid PFSC header inside Fake PKG")
        self.sector_size = bsz
        self.data_length = dlen
        n_blocks = int(dlen // bsz2)
        tbl_raw = parent.read(boff, (n_blocks + 1) * 8)
        self.sector_map = struct.unpack(f"<{n_blocks + 1}q", tbl_raw)
        self._last_idx = -1
        self._last_data = b""

    def _read_sector(self, idx: int) -> bytes:
        if idx == self._last_idx:
            return self._last_data
        off = self.sector_map[idx]
        sz = self.sector_map[idx + 1] - off
        if sz == self.sector_size:
            data = self.parent.read(off, self.sector_size)
        elif sz > self.sector_size:
            data = bytes(self.sector_size)
        else:
            # 2-byte zlib header at off; raw deflate payload at off+2, or full zlib stream at off
            comp = self.parent.read(off, int(sz))
            try:
                data = zlib.decompress(comp)
            except zlib.error:
                data = zlib.decompress(comp[2:], -15)
            if len(data) != self.sector_size:
                raise ValueError(f"PFSC sector {idx} decompressed to {len(data)} bytes (expected {self.sector_size})")
        self._last_idx = idx
        self._last_data = data
        return data

    def read(self, pos: int, size: int) -> bytes:
        if size <= 0:
            return b""
        if pos < 0 or pos + size > self.data_length:
            raise ValueError(f"PFSC read out of range: [{pos}, {pos + size}) > {self.data_length}")
        out = bytearray()
        cur = pos
        rem = size
        ss = self.sector_size
        while rem > 0:
            idx = cur // ss
            in_s = cur % ss
            take = min(rem, ss - in_s)
            # Fast batch read across contiguous uncompressed sectors!
            if in_s == 0 and take == ss and (self.sector_map[idx + 1] - self.sector_map[idx]) == ss:
                run = 1
                max_run = min(rem // ss, 64)
                while (
                    run < max_run
                    and self.sector_map[idx + run] == self.sector_map[idx] + run * ss
                    and (self.sector_map[idx + run + 1] - self.sector_map[idx + run]) == ss
                ):
                    run += 1
                bulk = self.parent.read(self.sector_map[idx], run * ss)
                out.extend(bulk)
                cur += run * ss
                rem -= run * ss
                continue
            sec_bytes = self._read_sector(idx)
            out.extend(sec_bytes[in_s : in_s + take])
            cur += take
            rem -= take
        return bytes(out)


class _PfsFilesystem:
    """Parser for an Orbis PFS filesystem (signed/unsigned, 32-bit inodes)."""

    def __init__(self, reader):
        self.reader = reader
        sb = reader.read(0, 0x400)
        ver, magic = struct.unpack_from("<QQ", sb, 0)
        if ver != 1 or magic != PFS_MAGIC:
            raise ValueError(f"Not an Orbis PFS superblock (ver={ver}, magic={magic})")
        self.mode = struct.unpack_from("<H", sb, 0x1C)[0]
        self.block_size = struct.unpack_from("<I", sb, 0x20)[0]
        _nblock, self.ndinode, _ndblock, self.ndinodeblock = struct.unpack_from("<QQQQ", sb, 0x28)
        self.seed = sb[0x370:0x380]
        self.signed = bool(self.mode & PFS_MODE_SIGNED)
        if self.mode & PFS_MODE_64BIT:
            raise ValueError("64-bit PFS inodes not expected in OpenOrbis Fake PKGs")

        ino_size = 0x2C8 if self.signed else 0xA8
        per_block = self.block_size // ino_size
        raw_inos = reader.read(self.block_size, self.block_size * int(self.ndinodeblock))

        self.inodes = []
        total = 0
        for b in range(int(self.ndinodeblock)):
            b_off = b * self.block_size
            for j in range(per_block):
                if total >= self.ndinode:
                    break
                off = b_off + j * ino_size
                imode, _nlink, iflags, isize, isize_c = struct.unpack_from("<HHIQQ", raw_inos, off)
                blocks = struct.unpack_from("<I", raw_inos, off + 0x60)[0]
                if self.signed:
                    dbs = [struct.unpack_from("<i", raw_inos, off + 0x64 + k * 36 + 32)[0] for k in range(12)]
                    ibs = [struct.unpack_from("<i", raw_inos, off + 0x64 + 12 * 36 + k * 36 + 32)[0] for k in range(5)]
                else:
                    dbs = list(struct.unpack_from("<12i", raw_inos, off + 0x64))
                    ibs = list(struct.unpack_from("<5i", raw_inos, off + 0x64 + 48))
                self.inodes.append(
                    dict(mode=imode, flags=iflags, size=isize, size_compressed=isize_c, blocks=blocks, db=dbs, ib=ibs)
                )
                total += 1

        self.files: dict[str, dict] = {}
        self._walk_dir(0, "")

    def _file_blocks(self, ino: dict) -> list[int] | None:
        if ino["blocks"] <= 1 or ino["db"][1] == -1:
            return None
        if not self.signed:
            return None
        n_blocks = int(ino["blocks"])
        blocks = [0] * n_blocks
        rem = n_blocks
        sigs_per_block = self.block_size // 36
        for i in range(min(12, rem)):
            blocks[i] = ino["db"][i]
        rem -= 12
        idx_off = 12
        if rem > 0:
            ib0_raw = self.reader.read(ino["ib"][0] * self.block_size, self.block_size)
            take = min(rem, sigs_per_block)
            for i in range(take):
                blocks[idx_off + i] = struct.unpack_from("<i", ib0_raw, i * 36 + 32)[0]
            rem -= take
            idx_off += take
        if rem > 0:
            ib1_raw = self.reader.read(ino["ib"][1] * self.block_size, self.block_size)
            j = 0
            while rem > 0:
                ind_blk = struct.unpack_from("<i", ib1_raw, j * 36 + 32)[0]
                ind_raw = self.reader.read(ind_blk * self.block_size, self.block_size)
                take = min(rem, sigs_per_block)
                for i in range(take):
                    blocks[idx_off + i] = struct.unpack_from("<i", ind_raw, i * 36 + 32)[0]
                rem -= take
                idx_off += take
                j += 1
        if all(blocks[i - 1] + 1 == blocks[i] for i in range(1, len(blocks))):
            return None
        return blocks

    def _walk_dir(self, ino_idx: int, prefix: str) -> None:
        ino = self.inodes[ino_idx]
        for blk_offset in range(int(ino["blocks"])):
            blk_data = self.reader.read((ino["db"][0] + blk_offset) * self.block_size, self.block_size)
            pos = 0
            while pos + 16 <= self.block_size:
                d_ino, d_type, namelen, entsz = struct.unpack_from("<IIII", blk_data, pos)
                if entsz == 0:
                    break
                name = blk_data[pos + 16 : pos + 16 + namelen].decode("utf-8", "replace")
                if d_type == 2:  # File
                    f_ino = self.inodes[d_ino]
                    rel = f"{prefix}/{name}".lstrip("/")
                    self.files[rel] = dict(
                        ino=d_ino,
                        size=f_ino["size"],
                        size_compressed=f_ino["size_compressed"],
                        flags=f_ino["flags"],
                        offset=f_ino["db"][0] * self.block_size,
                        blocks=self._file_blocks(f_ino),
                    )
                elif d_type == 3 and name not in (".", ".."):  # Directory
                    rel = f"{prefix}/{name}".lstrip("/")
                    self._walk_dir(d_ino, rel)
                pos += entsz

    def open_file(self, rel_path: str, decompress_pfsc: bool = False):
        norm = rel_path.lstrip("/")
        if norm not in self.files and f"uroot/{norm}" in self.files:
            norm = f"uroot/{norm}"
        if norm not in self.files:
            raise KeyError(f"{rel_path!r} not found in PFS (available: {sorted(self.files)})")
        meta = self.files[norm]
        view = _PlainSubReader(self.reader, meta["offset"], meta["blocks"], self.block_size)
        if decompress_pfsc and (meta["flags"] & 0x1 or meta["size"] != meta["size_compressed"]):
            pfsc = _PfscReader(view)
            return pfsc, pfsc.data_length
        return view, meta["size"]


class FpkgArchive:
    """Open a PS4 Fake PKG (from local path or HTTP URL) and access inner uroot/* files directly."""

    def __init__(self, where, passcode: str = "0" * 32, cache=None):
        self.where = str(where)
        self.src = open_source(str(where), cache)
        hdr = self.src.read(0, 0x1000)
        if hdr[:4] != b"\x7fCNT":
            raise ValueError(f"{where}: not a PS4 PKG (missing \\x7fCNT magic)")
        self.content_id = hdr[0x40 : 0x40 + 36].decode("ascii")
        pfs_flags, pfs_off, _pfs_size = struct.unpack_from(">QQQ", hdr, 0x408)
        sb = self.src.read(pfs_off, 0x400)
        mode = struct.unpack_from("<H", sb, 0x1C)[0]
        bsz = struct.unpack_from("<I", sb, 0x20)[0]
        seed = sb[0x370:0x380]

        if mode & PFS_MODE_ENCRYPTED:
            ekpfs = compute_fpkg_ekpfs(self.content_id, passcode)
            tweak_key, data_key = derive_pfs_xts_keys(ekpfs, seed, new_crypt=bool(pfs_flags & 0x2000000000000000))
            outer_reader = _XtsReader(self.src, pfs_off, data_key, tweak_key, bsz // XTS_SECTOR_SIZE)
        else:
            outer_reader = _PlainSubReader(self.src, pfs_off)

        self.outer_pfs = _PfsFilesystem(outer_reader)
        pfs_dat_reader, _ = self.outer_pfs.open_file("uroot/pfs_image.dat", decompress_pfsc=True)
        self.inner_pfs = _PfsFilesystem(pfs_dat_reader)

    def list_files(self) -> list[tuple[str, int]]:
        out = []
        for k, meta in sorted(self.inner_pfs.files.items()):
            clean = k[len("uroot/") :] if k.startswith("uroot/") else k
            out.append((clean, int(meta["size"])))
        return out

    def open_inner(self, path_in_pkg: str) -> FpkgInnerFile:
        view, size = self.inner_pfs.open_file(path_in_pkg, decompress_pfsc=False)
        return FpkgInnerFile(view, size)

    def extract(self, path_in_pkg: str, dest: Path, chunk_bytes: int = 8 << 20) -> int:
        f = self.open_inner(path_in_pkg)
        dest.parent.mkdir(parents=True, exist_ok=True)
        part = dest.with_suffix(dest.suffix + ".part")
        done = 0
        with open(part, "wb") as out:
            while done < f.size:
                take = min(chunk_bytes, f.size - done)
                out.write(f.read(done, take))
                done += take
        part.replace(dest)
        return done


class FpkgInnerFile:
    """Source-compatible wrapper (size + read(off, n)) usable directly by pc/variant_27b.py Base."""

    def __init__(self, view, size: int):
        self._view = view
        self.size = int(size)

    def read(self, off: int, n: int) -> bytes:
        return self._view.read(off, n)


def main(argv: list[str]) -> None:
    if len(argv) < 2 or argv[1] not in ("--list", "--extract"):
        sys.exit(__doc__)
    pkg = FpkgArchive(argv[0])
    if argv[1] == "--list":
        print(f"Content-ID: {pkg.content_id}")
        for name, sz in pkg.list_files():
            print(f"  {sz:13,d}  {name}")
    elif argv[1] == "--extract":
        if len(argv) != 4:
            sys.exit("Usage: python pc/fpkg_read.py <file.pkg> --extract <inner_path> <dest_file>")
        n = pkg.extract(argv[2], Path(argv[3]))
        print(f"Extracted {argv[2]} -> {argv[3]} ({n:,d} bytes)")


if __name__ == "__main__":
    main(sys.argv[1:])
