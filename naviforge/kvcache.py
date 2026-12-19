"""KV-cache size from a GGUF header (stdlib only).

bytes = context x sum over attention layers of n_head_kv(layer) x (key_length + value_length) x bytes/element
        + a constant recurrent state for SSM / linear-attention layers (hybrid models).

Handled header shapes:
  * dense attention (llama, qwen2/3, mistral, ...): block_count, attention.head_count_kv (scalar or per-layer
    array), attention.key_length / value_length, else embedding_length / head_count
  * hybrid attention + SSM with full_attention_interval (Qwen3-Next / Qwen4 style: every Nth layer attends)
  * hybrid with a per-layer head_count_kv array where 0 marks a recurrent layer (Jamba, Granite-H, ...)
  * MTP / next-token-prediction layers (nextn_predict_layers) are not counted
  * MLA latent cache (attention.kv_lora_rank + rope.dimension_count; DeepSeek-V2/V3 style)
Not modelled (the estimate is then an upper bound and says so): sliding-window layers.
"""
from __future__ import annotations

GIB = 1024 ** 3
# bytes per element of llama.cpp cache types (block size 32: q8_0 = 34 B, q4_0 = 18 B, ...)
KV_ELEM_BYTES = {"f32": 4.0, "f16": 2.0, "bf16": 2.0, "q8_0": 34 / 32, "q5_1": 24 / 32, "q5_0": 22 / 32,
                 "q4_1": 20 / 32, "q4_0": 18 / 32, "iq4_nl": 18 / 32}
STATE_BYTES = 4  # recurrent state is kept in f32
U32_MAX = 0xFFFF_FFFF   # llama.cpp reads every hparam used here as uint32
# llama.cpp loads at most 512 layers (LLAMA_MAX_LAYERS); a header claiming far more is not a real model, and the
# per-layer lists below must not grow with a number taken from an untrusted file
MAX_LAYERS = 4096


def _int(x, default=0):
    """Header metadata as an int in 0..2^32-1; anything else (negative, float, string, bool, array summary, or a
    value no uint32 field can hold) gives default, so a crafted header cannot push the estimate past float range."""
    if isinstance(x, bool) or not isinstance(x, int) or not 0 <= x <= U32_MAX:
        return default
    return x


def layout(meta: dict) -> dict:
    """Attention layout (layers, KV heads, head sizes, sliding window) from GGUF metadata."""
    arch = meta.get("general.architecture", "unknown")

    def g(key, default=None):
        return meta.get(f"{arch}.{key}", default)

    n_layer = _int(g("block_count"))
    if n_layer > MAX_LAYERS:
        raise ValueError(f"block_count {n_layer} is not plausible (llama.cpp loads at most 512 layers); "
                         "this is not a usable model header")
    nextn = _int(g("nextn_predict_layers"))
    n_main = max(0, n_layer - nextn)
    notes: list[str] = []
    if nextn:
        notes.append(f"{nextn} next-token-prediction layer(s) not counted")
    n_embd = _int(g("embedding_length"))
    n_head = g("attention.head_count")
    n_head_max = max((_int(x) for x in n_head), default=0) if isinstance(n_head, list) else _int(n_head)
    hkv = g("attention.head_count_kv", n_head)
    if isinstance(hkv, list):
        heads = [_int(x) for x in hkv[:n_main]] + [0] * max(0, n_main - len(hkv))
    else:
        heads = [_int(hkv, n_head_max)] * n_main
    k_len = _int(g("attention.key_length")) or (n_embd // n_head_max if n_embd and n_head_max else 0)
    v_len = _int(g("attention.value_length")) or k_len
    interval = _int(g("full_attention_interval"))
    if interval > 0:
        heads = [h if (i + 1) % interval == 0 else 0 for i, h in enumerate(heads)]
        notes.append(f"hybrid: every {interval}th layer is full attention")
    lora = _int(g("attention.kv_lora_rank"))
    if lora:
        per_layer = lora + _int(g("rope.dimension_count"))
        elems = sum(per_layer for h in heads if h) if any(heads) else per_layer * n_main
        attn_layers = sum(1 for h in heads if h) or n_main
        notes.append("MLA latent cache (kv_lora_rank + rope dims per layer)")
    else:
        elems = sum(h * (k_len + v_len) for h in heads)
        attn_layers = sum(1 for h in heads if h)
    has_ssm = any(k.startswith(f"{arch}.ssm.") for k in meta)
    recurrent = 0
    state = 0
    if has_ssm:
        recurrent = n_main - attn_layers
        inner, dstate = _int(g("ssm.inner_size")), _int(g("ssm.state_size"))
        groups, conv = max(1, _int(g("ssm.group_count"), 1)), _int(g("ssm.conv_kernel"))
        per = max(0, conv - 1) * (inner + 2 * groups * dstate) + dstate * inner
        state = recurrent * per * STATE_BYTES
    if not elems and not has_ssm and n_main and n_embd:
        elems = 2 * n_main * n_embd   # no head info: assume plain multi-head attention (upper bound)
        attn_layers = n_main
        notes.append("no attention head info in header: assumed full multi-head attention (upper bound)")
    if g("attention.sliding_window"):
        notes.append("sliding-window layers not modelled: KV estimate is an upper bound")
    return {"architecture": arch, "layers": n_main, "attention_layers": attn_layers, "recurrent_layers": recurrent,
            "kv_elems_per_token": elems, "recurrent_state_bytes": state, "key_length": k_len, "value_length": v_len,
            "notes": notes}


def kv_bytes(lay: dict, ctx: int, kv_type: str = "f16") -> float:
    """KV cache size in bytes for a layout, context and KV type."""
    if kv_type not in KV_ELEM_BYTES:
        raise ValueError(f"unknown KV cache type {kv_type}; choose from {sorted(KV_ELEM_BYTES)}")
    if ctx < 0:
        raise ValueError(f"context must be >= 0, got {ctx}")
    return lay["kv_elems_per_token"] * KV_ELEM_BYTES[kv_type] * ctx + lay["recurrent_state_bytes"]


def kv_gib(lay: dict, ctx: int, kv_type: str = "f16") -> float:
    """KV cache size in GiB for a layout, context and KV type."""
    return kv_bytes(lay, ctx, kv_type) / GIB
