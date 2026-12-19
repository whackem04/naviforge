"""Minimal GGUF header reader (stdlib only). Reads metadata and tensor table, never tensor data."""
from __future__ import annotations

import mmap
import struct
from pathlib import Path

from . import kvcache

TYPES = ["F32", "F16", "Q4_0", "Q4_1", "-", "-", "Q5_0", "Q5_1", "Q8_0", "Q8_1", "Q2_K", "Q3_K",
         "Q4_K", "Q5_K", "Q6_K", "Q8_K", "IQ2_XXS", "IQ2_XS", "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ2_S",
         "IQ4_XS", "I8", "I16", "I32", "I64", "F64", "IQ1_M", "BF16"]


class GGUFError(ValueError):
    pass


# What a header may make us keep in memory. The toolbox reads scalars, short strings and per-layer arrays (a few
# hundred entries); everything bigger is skipped and recorded as its length. Without these limits a crafted file
# turned every array element into a Python object: a 95 MiB header of uint32 arrays took the parser to 969 MiB, so a
# file the size of a small model could run the box (which may also serve models) out of memory under tbx try / fit.
KEEP_ARRAY_MAX = 65_536          # elements of one array kept as a list; longer: {"array_length": n}
KEEP_STRING_MAX = 1 << 20        # bytes of one string value kept; longer: {"string_length": n}
KEEP_TOTAL_ELEMENTS = 1_000_000  # array elements kept over the whole header
KEEP_TOTAL_BYTES = 64 << 20      # string bytes kept over the whole header
NAME_MAX = 4096                  # bytes of a key or tensor name (llama.cpp's GGML_MAX_NAME is 64)
DIMS_MAX = 8                     # tensor dimensions (GGML_MAX_DIMS is 4)
TENSORS_MAX = 1_000_000          # tensors (the largest MoE files have a few thousand)


class _R:
    def __init__(self, fh):
        self.fh = fh
        self.kept_elements = 0
        self.kept_bytes = 0

    def _skip(self, n: int) -> None:
        """Move n bytes forward; past the end of the file is a truncated header."""
        start = self.fh.tell()
        end = self.fh.seek(0, 2)
        if start + n > end:
            raise GGUFError("unexpected end of file")
        self.fh.seek(start + n)

    def name(self) -> str:
        """A key or tensor name: a short string, never skipped."""
        n = self.u("Q")
        if n > NAME_MAX:
            raise GGUFError("implausible name length")
        return self.fh.read(n).decode("utf-8", "replace")

    def string_value(self):
        """A metadata string: kept up to KEEP_STRING_MAX bytes (and the header-wide budget), else skipped."""
        n = self.u("Q")
        if n > 1 << 32:
            raise GGUFError("implausible string length")
        if n > KEEP_STRING_MAX:
            self._skip(n)
            return {"string_length": n}
        self.kept_bytes += n
        if self.kept_bytes > KEEP_TOTAL_BYTES:
            raise GGUFError("implausibly large metadata (string values over %d MiB)" % (KEEP_TOTAL_BYTES >> 20))
        return self.fh.read(n).decode("utf-8", "replace")

    def u(self, fmt):
        n = struct.calcsize("<" + fmt)
        b = self.fh.read(n)
        if len(b) != n:
            raise GGUFError("unexpected end of file")
        return struct.unpack("<" + fmt, b)[0]

    def skip_strings(self, n: int) -> bool:
        """Skip n length-prefixed strings of a huge array by walking their lengths in a memory map of the file.

        Same checks and errors as reading each string (implausible length, unexpected end of file), without the
        per-string Python call overhead of read + decode. Returns False, leaving the position unchanged, when the
        file cannot be mapped (not a real file, or empty); the caller then falls back to the loop."""
        try:
            fileno = self.fh.fileno()
        except (AttributeError, OSError):
            return False
        start = self.fh.tell()
        try:
            mm = mmap.mmap(fileno, 0, access=mmap.ACCESS_READ)
        except (OSError, ValueError):
            return False
        try:
            off, end = start, len(mm)
            unpack = struct.unpack_from
            for _ in range(n):
                if off + 8 > end:
                    raise GGUFError("unexpected end of file")
                ln = unpack("<Q", mm, off)[0]
                if ln > 1 << 32:
                    raise GGUFError("implausible string length")
                off += 8 + ln   # a last string cut short is not an error, as when s() reads it
        finally:
            mm.close()
        self.fh.seek(off)
        return True

    def val(self, t, depth=0):
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fmt:
            return self.u(fmt[t])
        if t == 8:
            return self.string_value()
        if t == 9:
            if depth > 1:
                raise GGUFError("nested arrays")
            et = self.u("I")
            n = self.u("Q")
            # Inner arrays are never kept (nothing reads them); long arrays are skipped, scalars in one seek.
            if n > KEEP_ARRAY_MAX or depth > 0:
                # skip huge arrays (tokenizer vocab) without keeping them
                if et in fmt:
                    # fixed-size scalars: one seek instead of n Python-loop reads
                    size = n * struct.calcsize("<" + fmt[et])
                    start = self.fh.tell()
                    end = self.fh.seek(0, 2)
                    if start + size > end:
                        raise GGUFError("unexpected end of file")
                    self.fh.seek(start + size)
                    return {"array_length": n}
                if et == 8 and self.skip_strings(n):
                    return {"array_length": n}
                for _ in range(n):
                    self.skip_val(et, depth + 1)
                return {"array_length": n}
            self.kept_elements += n
            if self.kept_elements > KEEP_TOTAL_ELEMENTS:
                raise GGUFError("implausibly large metadata (more than %d array elements)" % KEEP_TOTAL_ELEMENTS)
            return [self.val(et, depth + 1) for _ in range(n)]
        raise GGUFError(f"unknown metadata type {t}")

    def skip_val(self, t, depth=0) -> None:
        """Move past one value of type t without building it."""
        fmt = {0: "B", 1: "b", 2: "H", 3: "h", 4: "I", 5: "i", 6: "f", 7: "?", 10: "Q", 11: "q", 12: "d"}
        if t in fmt:
            self._skip(struct.calcsize("<" + fmt[t]))
        elif t == 8:
            n = self.u("Q")
            if n > 1 << 32:
                raise GGUFError("implausible string length")
            self._skip(n)
        elif t == 9:
            if depth > 1:
                raise GGUFError("nested arrays")
            et, n = self.u("I"), self.u("Q")
            if et in fmt:
                self._skip(n * struct.calcsize("<" + fmt[et]))
            elif not (et == 8 and self.skip_strings(n)):
                for _ in range(n):
                    self.skip_val(et, depth + 1)
        else:
            raise GGUFError(f"unknown metadata type {t}")


def read_header(path: str | Path) -> dict:
    """Return {metadata, tensors, file_bytes}. Raises GGUFError for non-GGUF files."""
    path = Path(path)
    with open(path, "rb") as fh:
        r = _R(fh)
        if fh.read(4) != b"GGUF":
            raise GGUFError(f"{path} is not a GGUF file")
        version = r.u("I")
        n_tensors = r.u("Q")
        n_kv = r.u("Q")
        if n_kv > 100_000 or n_tensors > TENSORS_MAX:
            raise GGUFError("implausible GGUF header")
        meta = {}
        for _ in range(n_kv):
            k = r.name()
            t = r.u("I")
            meta[k] = r.val(t)
        tensors = []
        for _ in range(n_tensors):
            name = r.name()
            nd = r.u("I")
            if nd > DIMS_MAX:
                raise GGUFError("implausible tensor dimensions")
            dims = [r.u("Q") for _ in range(nd)]
            ty = r.u("I")
            r.u("Q")
            tensors.append((name, dims, TYPES[ty] if ty < len(TYPES) else str(ty)))
    return {"version": version, "metadata": meta, "tensors": tensors, "file_bytes": path.stat().st_size}


def summarize(path: str | Path) -> dict:
    """Human/JSON summary: arch, name, layers, experts, context, quant mix, shard info."""
    h = read_header(path)
    m = h["metadata"]
    arch = m.get("general.architecture", "unknown")
    mix: dict[str, int] = {}
    for _, _, t in h["tensors"]:
        mix[t] = mix.get(t, 0) + 1
    g = lambda k, d=None: m.get(f"{arch}.{k}", d)
    host = [n for n, _, _ in h["tensors"] if n.startswith("per_layer_token_embd")]
    host_only = bool(h["tensors"]) and len(host) == len(h["tensors"])
    shards = sorted(Path(path).parent.glob(Path(path).name.replace("-00001-of-", "-*-of-"))) if "-00001-of-" in Path(path).name else [Path(path)]
    shard_info = []
    for sh in shards:
        try:
            hh = h if sh.resolve() == Path(path).resolve() else read_header(sh)
            names = [n for n, _, _ in hh["tensors"]]
            ho = bool(names) and all(n.startswith("per_layer_token_embd") for n in names)
        except (GGUFError, OSError):
            ho = False
        shard_info.append({"path": str(sh), "bytes": sh.stat().st_size, "host_table": ho})
    host_bytes = sum(x["bytes"] for x in shard_info if x["host_table"])
    return {
        "host_table_only": host_only,
        "host_table_bytes": host_bytes,
        "gpu_bytes": sum(x["bytes"] for x in shard_info) - host_bytes,
        "shard_info": shard_info,
        "path": str(path),
        "architecture": arch,
        "name": m.get("general.name"),
        "layers": g("block_count"),
        "embedding_length": g("embedding_length"),
        "experts": g("expert_count"),
        "experts_used": g("expert_used_count"),
        "context_length": g("context_length"),
        "kv_layout": kvcache.layout(m),
        "file_type": m.get("general.file_type"),
        "tensor_types": dict(sorted(mix.items(), key=lambda kv: -kv[1])),
        "tensor_count": len(h["tensors"]),
        "shards": [str(s) for s in shards],
        "total_bytes": sum(s.stat().st_size for s in shards),
    }
