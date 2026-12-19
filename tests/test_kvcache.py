"""KV-cache estimate from GGUF headers (header values copied from the published GGUF files)."""
import struct
import tempfile
import unittest
from pathlib import Path

from toolbox import gguf, kvcache, trycmd

GIB = 1024 ** 3
# bartowski/Meta-Llama-3-8B-Instruct-GGUF (header read 2026-12-15)
LLAMA3_8B = {"general.architecture": "llama", "llama.block_count": 32, "llama.embedding_length": 4096,
             "llama.attention.head_count": 32, "llama.attention.head_count_kv": 8, "llama.rope.dimension_count": 128}
# unsloth/Qwen4-35B-A3B-GGUF UD-Q4_K_XL (header read 2026-12-15), attention/SSM keys only
QWEN4 = {"general.architecture": "qwen4exp", "qwen4exp.block_count": 41, "qwen4exp.nextn_predict_layers": 1,
         "qwen4exp.embedding_length": 2048, "qwen4exp.attention.head_count": 16, "qwen4exp.attention.head_count_kv": 2,
         "qwen4exp.attention.key_length": 256, "qwen4exp.attention.value_length": 256,
         "qwen4exp.full_attention_interval": 4, "qwen4exp.ssm.conv_kernel": 4, "qwen4exp.ssm.state_size": 128,
         "qwen4exp.ssm.group_count": 16, "qwen4exp.ssm.inner_size": 4096, "qwen4exp.rope.dimension_count": 64}


def write_gguf(path, meta: dict, size=0):
    def s(x):
        b = x.encode()
        return struct.pack("<Q", len(b)) + b
    body = b"GGUF" + struct.pack("<IQQ", 3, 1, len(meta))
    for k, v in meta.items():
        if isinstance(v, str):
            body += s(k) + struct.pack("<I", 8) + s(v)
        else:
            body += s(k) + struct.pack("<I", 4) + struct.pack("<I", v)
    body += s("blk.0.attn_q.weight") + struct.pack("<I", 1) + struct.pack("<Q", 4) + struct.pack("<I", 0) + struct.pack("<Q", 0)
    with open(path, "wb") as fh:
        fh.write(body)
        fh.truncate(max(size, len(body)))


class KVLayout(unittest.TestCase):
    def test_llama3_8b_dense_32k_f16_is_4_gib(self):
        lay = kvcache.layout(LLAMA3_8B)
        self.assertEqual((lay["attention_layers"], lay["key_length"]), (32, 128))
        self.assertAlmostEqual(kvcache.kv_gib(lay, 32768, "f16"), 4.0, places=6)
        self.assertAlmostEqual(kvcache.kv_gib(lay, 32768, "q8_0"), 4.0 * 34 / 64, places=6)

    def test_qwen4_hybrid_matches_citron_calibration(self):
        lay = kvcache.layout(QWEN4)
        self.assertEqual(lay["layers"], 40)              # MTP layer excluded
        self.assertEqual(lay["attention_layers"], 10)    # every 4th layer attends
        self.assertEqual(lay["recurrent_layers"], 30)
        # upstream Citron measurement: Q8 K/V for the 10 attention layers = 2.65625 GiB at 262,144 positions
        kv_only = lay["kv_elems_per_token"] * kvcache.KV_ELEM_BYTES["q8_0"] * 262144 / GIB
        self.assertAlmostEqual(kv_only, 2.65625, places=6)
        self.assertLess(lay["recurrent_state_bytes"], 128 << 20)   # constant, small

    def test_dense_is_not_scaled_from_the_hybrid_layout(self):
        # the old fit_table scaled the Qwen hybrid layout: 0.27 GiB for this case
        sm = {"total_bytes": 4 * GIB, "gpu_bytes": 4 * GIB, "kv_layout": kvcache.layout(LLAMA3_8B)}
        rows = trycmd.fit_table(sm, "llama.cpp", [{"vram_total_gib": 19.98}], 32768, "f16")
        self.assertAlmostEqual(rows[0]["per_card_gib"][0], 4 + 4.0 + trycmd.FIXED_OVERHEAD_GIB, places=2)
        rows = trycmd.fit_table(sm, "llama.cpp", [{"vram_total_gib": 19.98}], 131072, "f16")
        self.assertFalse(rows[0]["fits"])                # 16 GiB of KV + 4 GiB weights does not fit 20 GiB

    def test_per_layer_head_array_and_mla_and_fallback(self):
        jamba = {"general.architecture": "jamba", "jamba.block_count": 4, "jamba.embedding_length": 1024,
                 "jamba.attention.head_count": 8, "jamba.attention.head_count_kv": [0, 0, 0, 2],
                 "jamba.ssm.inner_size": 2048, "jamba.ssm.state_size": 16, "jamba.ssm.conv_kernel": 4}
        lay = kvcache.layout(jamba)
        self.assertEqual((lay["attention_layers"], lay["recurrent_layers"]), (1, 3))
        self.assertEqual(lay["kv_elems_per_token"], 2 * (128 + 128))
        ds = {"general.architecture": "deepseek2", "deepseek2.block_count": 2, "deepseek2.attention.head_count": 16,
              "deepseek2.attention.head_count_kv": 16, "deepseek2.attention.kv_lora_rank": 512,
              "deepseek2.rope.dimension_count": 64, "deepseek2.embedding_length": 2048}
        self.assertEqual(kvcache.layout(ds)["kv_elems_per_token"], 2 * 576)
        bare = kvcache.layout({"general.architecture": "x", "x.block_count": 2, "x.embedding_length": 100})
        self.assertEqual(bare["kv_elems_per_token"], 400)
        self.assertTrue(any("upper bound" in n for n in bare["notes"]))
        with self.assertRaises(ValueError):
            kvcache.kv_bytes(bare, 10, "q3")

    def test_summarize_reads_layout_from_file(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "llama3.gguf"
            write_gguf(p, LLAMA3_8B, size=1 << 20)
            sm = gguf.summarize(p)
            self.assertAlmostEqual(trycmd.kv_estimate_gib(sm, "llama.cpp", 32768, "f16"), 4.0, places=6)
            q = Path(d) / "qwen4.gguf"
            write_gguf(q, QWEN4)
            citron = trycmd.kv_estimate_gib(gguf.summarize(q), "citron", 262144)
            self.assertAlmostEqual(citron, 2.65625 + 0.15625 + kvcache.layout(QWEN4)["recurrent_state_bytes"] / GIB, places=6)


if __name__ == "__main__":
    unittest.main()
