"""VRAM / host-RAM fit calculator for 1x and 2x RX 7900 XT (or any N x M GiB).

Model (all GiB). Calibration points are upstream Citron measurements on an
RX 7900 XTX (kazuho/citron benchmark.md, 'GPU memory and the 256k context'):
  IQ3_XXS, 262,144 ctx, DFlash2: weights 13.060 + arena total 17.020 + drafter 0.292, board peak 17.357
  (older itemised run e5cbe3f; newest upstream peak is 17.06 GiB at 96819db, so this calibration is ~0.3 GiB conservative)
  UD-Q4_K_M, 65,536 ctx, DFlash2: target+drafter 23.362, board peak 23.416
Q8 K/V for the 10 attention layers = 2.65625 GiB + 0.15625 GiB pooled index keys at 262,144 positions.
Everything not calibrated is labelled an estimate in the output.
"""
from __future__ import annotations

import argparse
import json
import math
from dataclasses import asdict, dataclass, field

from .util import gib, load_catalog

CTX_REF = 262_144
KV_Q8_GIB = 2.65625 / CTX_REF          # per token, measured-upstream
INDEX_KEYS_GIB = 0.15625 / CTX_REF     # per token, measured-upstream
CITRON_STATE_SCRATCH = 1.15            # calibrated: 17.020 - 13.060 - 2.8125
CITRON_WIDE_PREFILL_EXTRA = 0.10       # prefill batch 4096 vs 512 (upstream note)
CITRON_NONRESIDENT_EST = 1.15          # file bytes not uploaded (token embedding etc.), est when unmeasured
LLAMA_NONRESIDENT_EST = 1.41           # llama.cpp keeps token_embd on host, est
LLAMA_COMPUTE_EST = 0.60               # compute buffer at default ubatch, calibrated on 1 third-party XT run
LLAMA_DEFAULT_UBATCH = 512             # llama.cpp -ub default; the compute buffer is scaled from it (est)
BOARD_OVERHEAD = 0.05
# RX 7900 XT reference rig, measured 2026-12-14 (Phase 0, Citron --vram board sampler at 50 ms, IQ3_XXS, 256K,
# 65,024-token prompt): peak 18.496 GiB with DFlash2, 17.815 GiB without. The XTX-calibrated model gave
# 17.36 / 17.07 GiB, i.e. ~1.1 / ~0.75 GiB low. sysfs samples every 0.5 s only saw 17.1 GiB, missing the spike.
XT_MAX_CAPACITY_GIB = 21.0        # cards with <= 21 GiB are treated as RX 7900 XT (XTX = 24 GiB)
XT_CITRON_PEAK_EXTRA = 0.745     # added to every Citron card on an XT (transient peak not in the XTX budget)
XT_CITRON_DRAFTER_EXTRA = 0.389  # DFlash2 peak cost on the XT is ~0.68 GiB, not the 0.292 GiB arena
PROCESS_RAM_EST = 1.5                  # host RAM per server process besides caches, est
KV_BYTES = {"q8_0": 1.0625, "f16": 2.0, "bf16": 2.0, "q4_0": 0.5625, "f32": 4.0}


@dataclass
class Card:
    gpu: int
    weights: float = 0.0
    kv: float = 0.0
    scratch: float = 0.0
    drafter: float = 0.0
    overhead: float = BOARD_OVERHEAD
    capacity: float = 0.0

    @property
    def total(self) -> float:
        return self.weights + self.kv + self.scratch + self.drafter + self.overhead

    @property
    def free(self) -> float:
        return self.capacity - self.total


@dataclass
class FitResult:
    model: str
    backend: str
    mode: str
    ctx: int
    draft: bool
    cards: list[Card]
    host_ram_need: float
    host_ram_total: float
    reserve: float
    estimated: list[str] = field(default_factory=list)
    warnings: list[str] = field(default_factory=list)

    @property
    def fits_vram(self) -> bool:
        return all(c.free >= self.reserve for c in self.cards)

    @property
    def fits_ram(self) -> bool:
        return self.host_ram_need <= self.host_ram_total

    @property
    def fits(self) -> bool:
        # Host RAM is advisory: the PLE table is file-backed (mmap) and pages from NVMe when RAM is short.
        # Measured on the reference rig: a cold 65K-prompt bench touched ~1.5 GiB of it, and decode was unchanged at MemoryMax=4G.
        return self.fits_vram

    def to_dict(self) -> dict:
        d = asdict(self)
        for c, src in zip(d["cards"], self.cards):
            c["total"] = round(src.total, 3)
            c["free"] = round(src.free, 3)
        d.update(fits=self.fits, fits_vram=self.fits_vram, fits_ram=self.fits_ram)
        return d


def find_model(model_id: str, catalog: dict | None = None) -> dict:
    """Look up a catalog model by id (error lists the known ids)."""
    catalog = catalog or load_catalog()
    for m in catalog["models"]:
        if m["id"] == model_id:
            return m
    raise KeyError(f"unknown model id {model_id!r}; see 'tbx fit --list'")


def _weights(model: dict, backend: str, estimated: list[str]) -> float:
    file_gib = gib(model["target"]["bytes"])
    if backend == "citron":
        if model.get("citron_resident_gib"):
            return model["citron_resident_gib"]
        estimated.append("weights (citron resident size not measured; file - 1.15 GiB)")
        return file_gib - CITRON_NONRESIDENT_EST
    estimated.append("weights (llama.cpp: file - token_embd est 1.41 GiB)")
    return file_gib - LLAMA_NONRESIDENT_EST


def _kv(backend: str, ctx: int, kv_type: str, estimated: list[str]) -> float:
    if backend == "citron":
        return ctx * (KV_Q8_GIB + INDEX_KEYS_GIB)
    if kv_type not in KV_BYTES:
        raise ValueError(f"unknown kv type {kv_type}")
    estimated.append(f"kv ({kv_type} scaled from Citron Q8 layout)")
    return ctx * (KV_Q8_GIB * KV_BYTES[kv_type] / KV_BYTES["q8_0"] + INDEX_KEYS_GIB)


def _scratch(backend: str, wide_prefill: bool, estimated: list[str], ubatch: int = LLAMA_DEFAULT_UBATCH) -> float:
    if backend == "citron":
        return CITRON_STATE_SCRATCH + (CITRON_WIDE_PREFILL_EXTRA if wide_prefill else 0.0)
    if ubatch == LLAMA_DEFAULT_UBATCH:
        estimated.append("llama.cpp compute buffer (0.6 GiB est)")
        return LLAMA_COMPUTE_EST
    # activations per micro-batch grow with its token count; unmeasured above 512, so scaled linearly
    est = LLAMA_COMPUTE_EST * ubatch / LLAMA_DEFAULT_UBATCH
    estimated.append(f"llama.cpp compute buffer ({est:.2f} GiB est: 0.6 GiB at ubatch 512, scaled to {ubatch})")
    return est


def _drafter(backend: str, draft: bool, catalog: dict) -> float:
    if not draft:
        return 0.0
    d = catalog["drafters"][0]
    return d["citron_arena_gib"] if backend == "citron" else d["llama_vram_gib_est"]


def fit(model_id: str, backend: str = "citron", gpus: int = 1, vram_gib: float | list[float] = 19.98,
        ram_gib: float = 31.0, ctx: int = 65_536, draft: bool = True, mode: str = "auto",
        kv_type: str = "q8_0", reserve: float = 0.5, cache_ram_gib: float = 2.0,
        wide_prefill: bool = False, catalog: dict | None = None, ubatch: int = LLAMA_DEFAULT_UBATCH) -> FitResult:
    """Return the per-card budget for one configuration.

    mode: single (one card), split (pipeline/layer split across all cards),
          dual (one independent instance per card), auto (single if gpus == 1 else dual).
    """
    catalog = catalog or load_catalog()
    model = find_model(model_id, catalog)
    if backend not in model["backends"]:
        raise ValueError(f"{model_id} is not supported by backend {backend} (supported: {model['backends']})")
    if gpus < 1:
        raise ValueError(f"gpus must be >= 1, got {gpus}")
    if ctx < 1:
        raise ValueError(f"ctx must be >= 1 token, got {ctx}")
    if type(ubatch) is not int or ubatch < 1:
        raise ValueError(f"ubatch must be an integer >= 1, got {ubatch}")
    if backend == "citron" and ubatch != LLAMA_DEFAULT_UBATCH:
        raise ValueError("--ubatch is a llama.cpp setting; Citron picks its own prefill batches")
    for label, v in (("vram", vram_gib if not isinstance(vram_gib, list) else None), ("ram", ram_gib),
                     ("reserve", reserve), ("cache-ram", cache_ram_gib)):
        if v is not None and (not math.isfinite(float(v)) or float(v) < 0):
            raise ValueError(f"{label} must be a finite number >= 0, got {v}")
    caps = vram_gib if isinstance(vram_gib, list) else [float(vram_gib)] * gpus
    if any(not math.isfinite(float(c)) or float(c) < 0 for c in caps):
        raise ValueError(f"vram must be finite and >= 0, got {vram_gib}")
    if len(caps) != gpus:
        raise ValueError("vram list length must equal gpus")
    if mode == "auto":
        mode = "single" if gpus == 1 else "dual"
    if mode in ("split", "dual") and gpus < 2:
        raise ValueError(f"mode {mode} needs 2 GPUs")
    if mode == "split" and backend == "citron":
        warn_split = "Citron split needs the layer-split patch (backends/citron/patches/0002); split VRAM is an estimate from weights+KV"
    else:
        warn_split = None

    est: list[str] = []
    w = _weights(model, backend, est)
    k = _kv(backend, ctx, kv_type, est)
    s = _scratch(backend, wide_prefill, est, ubatch)
    d = _drafter(backend, draft, catalog)
    table = gib(model["host_table"]["bytes"])

    xt = backend == "citron" and max(caps) <= XT_MAX_CAPACITY_GIB
    if xt:
        s += XT_CITRON_PEAK_EXTRA
        if d:
            d += XT_CITRON_DRAFTER_EXTRA
        est.append("RX 7900 XT transient-peak correction (+0.745 GiB, +0.389 GiB drafter; measured on IQ3_XXS 256K)")

    cards: list[Card] = []
    instances = 1
    if mode == "single":
        cards = [Card(0, w, k, s, d, capacity=caps[0])]
    elif mode == "dual":
        instances = gpus
        cards = [Card(i, w, k, s, d, capacity=caps[i]) for i in range(gpus)]
    elif mode == "split":
        if gpus != 2:
            raise ValueError("split mode is modelled for exactly 2 GPUs")
        body = w + k
        # equalise leftover: caps0 - (f*body + s + o) == caps1 - ((1-f)*body + s + o + d)
        f = (caps[0] - caps[1] + body + d) / (2 * body)
        f = min(max(f, 0.05), 0.95)
        cards = [Card(0, w * f, k * f, s, 0.0, capacity=caps[0]),
                 Card(1, w * (1 - f), k * (1 - f), s, d, capacity=caps[1])]
        est.append("pipeline split balance (layer granularity ignored)")
    else:
        raise ValueError(f"unknown mode {mode}")

    cache = cache_ram_gib if backend == "citron" else 0.0
    ram_need = table + instances * (PROCESS_RAM_EST + cache)
    res = FitResult(model_id, backend, mode, ctx, draft, cards, round(ram_need, 3), ram_gib, reserve,
                    sorted(set(est)))
    if warn_split:
        res.warnings.append(warn_split)
    if backend == "citron" and cache_ram_gib > 4 and ram_gib <= 32:
        res.warnings.append(f"--cache-ram {cache_ram_gib:g} GiB on a <=32 GiB host: keep Citron's prompt cache at 2 GiB "
                            "(tbx serve default cache_ram_mib = 2048; Citron's own default is 8192 MiB)")
    if backend == "llama.cpp" and mode == "split" and kv_type not in ("f16", "bf16", "f32"):
        res.warnings.append("llama.cpp -sm tensor needs non-quantized KV; -sm layer is fine with q8_0")
    return res


def sweep(gpus: int, vram_gib: float, ram_gib: float, ctxs: tuple[int, ...] = (65_536, 131_072, 262_144),
          reserve: float = 0.5) -> list:
    """Fit estimates for every catalog model at several context sizes."""
    catalog = load_catalog()
    rows = []
    for m in catalog["models"]:
        for backend in m["backends"]:
            modes = ["single"] if gpus == 1 else ["dual", "split"]
            for mode in modes:
                for ctx in ctxs:
                    r = fit(m["id"], backend, gpus, vram_gib, ram_gib, ctx, True, mode, reserve=reserve,
                            cache_ram_gib=2.0, catalog=catalog)
                    rows.append(r)
    return rows


def _print_result(r: FitResult) -> None:
    flag = ("FITS" if r.fits_ram else "FITS (host RAM below the full-cache estimate; table pages from NVMe)") if r.fits else "NO (VRAM)"
    print(f"{r.model} | {r.backend} | {r.mode} | ctx {r.ctx:,} | draft {'on' if r.draft else 'off'} -> {flag}")
    for c in r.cards:
        print(f"  GPU{c.gpu}: weights {c.weights:6.2f} + kv {c.kv:5.2f} + scratch {c.scratch:4.2f} + drafter {c.drafter:4.2f}"
              f" + overhead {c.overhead:4.2f} = {c.total:6.2f} / {c.capacity:5.2f} GiB (free {c.free:5.2f}, reserve {r.reserve})")
    print(f"  host RAM need ~{r.host_ram_need:.1f} GiB of {r.host_ram_total:.1f} (PLE table page cache + per-process est)")
    print("  note: the 20.27 GiB PLE n-gram table is mmapped (file-backed, MAP_PRIVATE) and shared by all instances "
          "through the page cache; if host RAM is short it pages from NVMe instead of failing, which costs speed "
          "(measure with phase0-run.sh --ram-sweep)")
    if r.estimated:
        print("  estimated terms: " + "; ".join(r.estimated))
    for w in r.warnings:
        print("  warning: " + w)



def detect_host(sysfs: str = "/sys/class/drm", meminfo: str = "/proc/meminfo") -> tuple[int, float | None, float | None]:
    """(amdgpu card count, smallest card VRAM GiB, host MemTotal GiB) from sysfs/procfs; zeros/None when unknown."""
    import glob as _glob
    vrams = []
    for f in sorted(_glob.glob(f"{sysfs}/card[0-9]*/device/mem_info_vram_total")):
        try:
            with open(f) as fh:
                vrams.append(int(fh.read().strip()) / 2**30)
        except (OSError, ValueError):
            pass
    vrams = [v for v in vrams if v >= 4.0]  # ignore small iGPU carve-outs
    ram = None
    try:
        with open(meminfo) as fh:
            for line in fh:
                if line.startswith("MemTotal:"):
                    ram = round(int(line.split()[1]) / 2**20, 2)
    except OSError:
        pass
    return len(vrams), (round(min(vrams), 2) if vrams else None), ram

def main(argv: list[str] | None = None) -> int:
    """CLI entry point for tbx fit."""
    p = argparse.ArgumentParser(prog="tbx fit", description="VRAM/RAM fit calculator")
    p.add_argument("--model", help="catalog model id (see --list)")
    p.add_argument("--backend", default="citron", choices=["citron", "llama.cpp"], help="backend to estimate for (default citron)")
    p.add_argument("--gpus", type=int, default=None, help="number of cards (default: detected amdgpu cards, else 1)")
    p.add_argument("--vram", type=float, default=None,
                   help="usable VRAM per card in GiB (default: smallest detected card, else RX 7900 XT = 19.98)")
    p.add_argument("--ram", type=float, default=None, help="host RAM GiB (default: detected MemTotal, else 31.0)")
    p.add_argument("--ctx", type=int, default=65_536, help="context size in tokens (default 65536)")
    p.add_argument("--no-draft", action="store_true", help="estimate without the drafter model")
    p.add_argument("--mode", default="auto", choices=["auto", "single", "split", "dual"],
                    help="single card, layer split, or one instance per card (default auto)")
    p.add_argument("--kv", default="q8_0", choices=sorted(KV_BYTES), help="KV cache type (default q8_0)")
    p.add_argument("--ubatch", type=int, default=LLAMA_DEFAULT_UBATCH,
                   help="llama.cpp physical batch (-ub, preset key ubatch; default 512): scales the compute buffer")
    p.add_argument("--reserve", type=float, default=0.5, help="GiB to keep free per card (1.75 if a desktop runs on it)")
    p.add_argument("--cache-ram", type=float, default=2.0,
                   help="Citron host prompt-cache budget GiB (default 2 = what tbx serve passes, --cache-ram 2048)")
    p.add_argument("--sweep", action="store_true", help="evaluate every catalog model at 64K/128K/256K")
    p.add_argument("--list", action="store_true", help="list the catalog models and exit")
    p.add_argument("--json", action="store_true", help="print the estimate as JSON")
    a = p.parse_args(argv)
    det_gpus, det_vram, det_ram = detect_host()
    a.gpus = a.gpus if a.gpus is not None else (det_gpus or 1)
    a.vram = a.vram if a.vram is not None else (det_vram or 19.98)
    a.ram = a.ram if a.ram is not None else (det_ram or 31.0)
    if a.list:
        for m in load_catalog()["models"]:
            print(f"{m['id']:18} {m['quant']:18} target {gib(m['target']['bytes']):6.2f} GiB  host table {gib(m['host_table']['bytes']):6.2f} GiB  backends {','.join(m['backends'])}")
        return 0
    if a.sweep:
        try:
            rows = sweep(a.gpus, a.vram, a.ram, reserve=a.reserve)
        except (KeyError, ValueError) as e:   # e.g. --vram nan or --gpus 0: the same errors fit() gives below
            p.error(e.args[0] if e.args else str(e))
        if a.json:
            print(json.dumps([r.to_dict() for r in rows], indent=1))
            return 0
        print(f"{'model':18} {'backend':9} {'mode':6} {'ctx':>8}  fits  max-card-GiB")
        for r in rows:
            print(f"{r.model:18} {r.backend:9} {r.mode:6} {r.ctx:>8}  {'yes ' if r.fits else 'no  '}  {max(c.total for c in r.cards):6.2f}")
        return 0
    if not a.model:
        p.error("--model is required (or use --list / --sweep)")
    try:
        r = fit(a.model, a.backend, a.gpus, a.vram, a.ram, a.ctx, not a.no_draft, a.mode, a.kv, a.reserve, a.cache_ram,
                ubatch=a.ubatch)
    except (KeyError, ValueError) as e:   # unknown model id, unsupported backend
        p.error(e.args[0] if e.args else str(e))
    if a.json:
        print(json.dumps(r.to_dict(), indent=1))
    else:
        _print_result(r)
    return 0 if r.fits else 2


if __name__ == "__main__":
    raise SystemExit(main())
