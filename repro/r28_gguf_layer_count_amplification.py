"""r28: a few hundred bytes of GGUF header could make tbx try allocate gigabytes, or crash it.

kvcache.layout() (run by gguf.summarize for tbx try, including --plan on a Hugging Face repo) built per-layer lists
sized by the header's block_count, so a 276-byte file claiming 150M layers took 2.4 GiB and 13 s, growing linearly;
the round 10 parser limits bound arrays and strings but not this scalar. Float64 values far past the uint32 range
made the KV estimate raise OverflowError. Expected: a block_count far above llama.cpp's 512-layer limit is refused,
and values outside 0..2^32-1 fall back to defaults."""
import struct
import sys
import tracemalloc

from _fake import REPO, verdict

sys.path.insert(0, str(REPO))
from naviforge import kvcache  # noqa: E402

meta = {"general.architecture": "llama", "llama.block_count": 5_000_000, "llama.embedding_length": 4096,
        "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8, "llama.full_attention_interval": 4}
header_bytes = len(b"GGUF") + struct.calcsize("<IQQ") + sum(8 + len(k) + 4 + 8 for k in meta) + 5
tracemalloc.start()
try:
    kvcache.layout(meta)
    outcome = "accepted"
except ValueError:
    outcome = "refused"
peak = tracemalloc.get_traced_memory()[1]
tracemalloc.stop()

floats = {"general.architecture": "llama", "llama.block_count": 4, "llama.attention.head_count": 32,
          "llama.attention.head_count_kv": 1.7e308, "llama.attention.key_length": 1.7e308}
try:
    kvcache.kv_gib(kvcache.layout(floats), 32768)
    crash = ""
except OverflowError as e:
    crash = f"; float64 header values: OverflowError ({e})"
verdict(peak > 16 << 20 or bool(crash),
        f"~{header_bytes}-byte header claiming 5M layers: {outcome}, {peak >> 20} MiB allocated{crash}")
