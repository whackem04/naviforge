# Measured on the reference rig (2x RX 7900 XT, 2026-12-14, Citron IQ3_XXS + DFlash2 Q8 unless noted)

Moved here from the README. Numbers are unchanged; only internal batch ticket ids were dropped from the labels.

## How to read these results
* **Lead result:** with thinking on, plain `speed` mode scores **243/262 (0.927, 95% CI 0.890-0.953)** on MATH levels 4-5
  at a 1.94 s median latency; adding the verifier on top gives 244/262, i.e. essentially nothing, at ~1.6x the median latency
  (see [ext-evals.md](ext-evals.md)). The thinking-off mode comparisons below (218 -> 228/230) are the older, smaller effect.
* **Exploratory, uncorrected statistics:** every p-value here is a per-comparison exact McNemar test with no correction for
  the many modes, quants and batches compared. Treat them as exploratory. Example: the full-MATH table compares five setups
  against single IQ3; with a Bonferroni correction for those five (threshold 0.05 / 5 = 0.01), only retry_verifier
  (p = 0.002) stays significant; verifier (p = 0.013) and retry (p = 0.039) do not.
* **Run-to-run divergence:** the same greedy configuration scored 54/60 through the server and 46/60 through the CLI on a
  MATH 60-item subset (p = 0.008; see *Drafter tuning by task*). Small numeric differences flip greedy trajectories, so a
  difference of a few items between two runs is not evidence by itself.
* **MBPP best-of-n is inflated:** `bench/eval_hard.py` best_of_n picked the candidate with the same public asserts it was then
  graded on (default `TBX_EVAL_SELECT=graded`, as in these runs), so the MBPP best-of-2 rows (91/100, 92/100) overstate it.
  Re-run with `TBX_EVAL_SELECT=heldout` for an honest number (selection on the first assert, `correct_heldout` graded on the rest).
* GSM-Hard and MATH per-item results of the published runs are re-graded in `tests/test_grading.py` (0 disagreements).

## Results

Single card (Phase 0, citron-bench, 65,024-token Python prompt, 256 output tokens):

| config | decode tok/s | board VRAM peak (Citron 50 ms sampler) |
|---|---:|---:|
| 1x XT, 256K, ordinary | 177.18 | 17.815 GiB |
| 1x XT, 256K, DFlash2 | 293.00 | 18.496 GiB |
| 1x XT, 256K, DFlash2, English prompt | 213.76 | |

Two instances + `tbx router` (card 0: 256K, card 1: 128K, both DFlash2; card 1 also held another GPU service, ~2.4 GiB). Short chat prompts, 256 output tokens:

| load | aggregate tok/s | median latency | per-request tok/s (median) |
|---|---:|---:|---:|
| 1 stream via router | 222.69 | 1.08 s | 237.21 |
| 2 streams via router (2 runs) | 441.17 / 418.17 | 1.12 / 1.10 s | 231.25 / 238.77 |
| 4 streams via router | 454.03 | 1.96 s | 130.79 |
| 2 streams queued on one card | 250.92 | 1.92 s | 133.14 |

Two cards give ~1.9x the aggregate of one stream and ~1.7x two streams queued on one card, at the same ~1.1 s per-request latency.
Estimate before the run was ~2x aggregate; measured 1.7-1.9x.

card 1 fit next to another GPU service (20,464 MiB card):

| card 1 config | sysfs VRAM after load | notes |
|---|---:|---|
| 256K + DFlash2 | 19,887 MiB short prompt; peak 20,186 MiB with a ~54K-token prompt | works, ~278 MiB margin |
| 256K, no drafter | 19,322 MiB | decode ~182 tok/s vs ~311 with drafter (short prompt) |
| 128K + DFlash2 | 18,446 MiB | ~2.0 GiB margin, recommended while another GPU service stays on card 1 |
| 64K + DFlash2 | 17,726 MiB | ~2.7 GiB margin |

Host RAM with both instances: each Citron process ~0.53 GiB PSS after load; the 20.27 GiB n-gram table is mmapped and shared,
and only 0.22-1.48 GiB of it was resident after these runs. MemAvailable stayed >= 19.5 GiB.

Accuracy modes (40 GSM8K + 30 HumanEval items, temperature 0 for speed/verifier, reasoning off):

| mode | GSM8K | HumanEval | median latency GSM8K / HumanEval |
|---|---|---|---|
| single (speed) | 39/40 | 30/30 | 0.68 s / 0.60 s |
| best-of-2 | 39/40 | 29/30 | 0.65 s / 0.52 s |
| verifier, judge = same card | 39/40 | 30/30 | 1.14 s / 0.77 s |
| verifier, judge = card 1 | 39/40 | 30/30 | 1.09 s / 0.95 s |

The set is at ceiling for this model, so no mode improved accuracy; best-of-2 lost one HumanEval item because its vote key is the
last number in the answer, which is meaningless for code. Treat accuracy modes as unproven on this model.

Layer split across both cards (Citron branch with the layer-split patches, WIP prototype, ordinary greedy, no drafter; 2026-12-14 evening):
CITRON_SPLIT_AT=k runs groups k.. and the head on card 1, with a host-staged, fence-synchronous handoff at the boundary.
Outputs were compared byte for byte with the single-card run.

| model / context | single card decode tok/s | split decode tok/s | output vs single card |
|---|---:|---:|---|
| IQ3_XXS, 8K | 186.4 / 186.2 | split 2: 144.2 / 145.1; split 1: 165.5 / 166.2 | identical, splits 1-4, 2 prompts x 200 tokens |
| IQ3_XXS, 256K | 186.0 | split 2: 146.3; split 3: 146.4 | identical (also a ~1,100-token prompt) |
| UD-Q4_K_XL, 8K | 20.1 (does not fit: 23.2 GiB arenas) | split 6: 136.0 | identical, splits 2-7 |
| UD-Q4_K_XL, 256K | does not fit | split 5: 135.5; split 6: 135.1 | splits 2/3/5/6/7 identical to each other |
| UD-Q5_K_XL, 8K | not run | split 6: 130.9 | splits identical to each other |
| UD-Q5_K_XL, 256K | does not fit | split 6: 130.4; split 7: 130.4 | splits identical to each other |

The IQ3 split is correct but ~22% slower than one card, because each token waits for two queue submissions and a host copy.
Its value is capacity: Q4_K_XL and Q5_K_XL at 256K run across both cards (card 1 also held another GPU service, ~2.4 GiB).
Split points that push one card to ~20 GiB drop to 10-34 tok/s. 
DFlash2 drafter on the split (final run, batch W2, 21:09-21:16 ET; 256K context, temperature 0, default adaptive drafting,
up to 512 output tokens). The drafter shares the target's buffers, so it runs on the card that owns its five tapped layers and the
head (card 1). Split points that put a tapped layer on the other card fail. Decode = emitted tok/s; prefill in brackets.

| model / placement | code (43-token prompt) | long code (8,234-token prompt) | prose (40-token prompt) |
|---|---:|---:|---:|
| IQ3_XXS, one card | 391.8 | 427.6 [prefill 2,086] | 212.1 |
| IQ3_XXS, split 2 | 296.2 | 316.4 [prefill 2,707] | 160.4 |
| UD-Q4_K_XL, split 4 | 310.5 | 293.9 [prefill 1,631] | 151.0 |
| UD-Q4_K_XL, split 5 | 315.7 | not run | not run |
| UD-Q5_K_XL, split 5 | 299.9 | 299.7 [prefill 1,554] | 151.5 |
| UD-Q5_K_XL, split 6 | out of VRAM with the drafter (Vulkan -3) | | |

Reference on one card (IQ3_XXS, 200 tokens): no drafter 182-187 tok/s; non-adaptive drafter 435 (code), 475 (math), 212-231 (prose).
On an 8,196-token prose prompt the drafter does not help (172 tok/s drafted vs 179 without; split 2 drafted 127).
`tbx serve` with the `2x-split-q4-256k` preset: router healthy, 300.6 / 310.5 tok/s server-side, VRAM card 0 9.6 GiB, card 1 19.1 GiB.

Correctness (token ids, split vs one card, same drafter settings): identical for IQ3 code (512 tokens), long code (367) and the
8,196-token prompt (128, non-adaptive); UD-Q4_K_XL split 4 and split 5 identical to each other. Earlier: 10 IQ3 prompts identical with
non-adaptive drafting. **One divergence:** IQ3 prose with adaptive drafting matched for 386 tokens, then picked a different token
at position 387 (both continuations fluent; one card stopped at 400 tokens, split at 391). The drafter's adaptive-window decisions
already differ between split and one card even where the output matches (code: 20 vs 19 "shorter" windows, 597 vs 590 drafted), so the
drafter sees slightly different numbers on the split. Different draft lengths change the target's verify batch widths, which are not
bit-identical (drafted output already differs from plain greedy on one card), and a near-tie flipped. Not yet confirmed on the GPU;
for bit-reproducible output across placements use `--no-dflash2-adaptive`.
Server mode (`--listen`) honours CITRON_SPLIT_AT.
An experimental timeline-semaphore handoff (CITRON_SPLIT_SEMA=1) was correct but slower than the fence handoff, so the fence stays the default.

Cold RAM sweep (n-gram file pages dropped with `posix_fadvise(DONTNEED)` before each run; resident confirmed 0 bytes afterwards):

| MemoryMax | rc | cgroup peak | n-gram resident after | prefill tok/s | decode tok/s |
|---|---:|---:|---:|---:|---:|
| 4G | 0 | 4.00 GiB (at the limit) | 1.48 GiB | 3653.7 | 290.14 |
| 6G | 0 | 4.85 GiB | 1.48 GiB | 3651.3 | 290.72 |
| 8G | 0 | 3.71 GiB | 1.48 GiB | 3685.6 | 288.91 |
| 12G | 0 | 4.40 GiB | 1.48 GiB | 3671.7 | 291.78 |
| 16G | 0 | 4.69 GiB | 1.48 GiB | 3667.8 | 278.35 |
| infinity | 0 | 4.70 GiB | 1.48 GiB | 3655.5 | 275.26 |
| infinity, warm | 0 | | 1.48 GiB | | 286.73 |

Even cold, one 65K-prompt bench run touches only ~1.5 GiB of the 20.27 GiB table, so limits down to 4G do not slow decode.

`tbx fit` now adds the measured RX 7900 XT transient peak (cards <= 21 GiB): IQ3_XXS 256K + DFlash2 predicts 18.50 GiB
(was 17.36), without drafter 17.82 (was 17.07). Recommended dual-card preset: `configs/presets/2x-dual-citron.toml`
(card 0 256K, card 1 128K while another GPU service stays on card 1).

Harder accuracy eval (batch G, 18:05-18:57 ET; MATH-500 levels 4-5 first 120 items, GSM-Hard first 100, MBPP first 100;
temperature 0 for speed/verifier, reasoning off, 1 worker; 95% Wilson intervals; card 0 256K, card 1 128K as judge):

| suite | mode | correct | accuracy [95% CI] | median latency | p90 latency | paired vs single (gained/lost, McNemar p) |
|---|---|---:|---|---:|---:|---|
| MATH L4-5 | single | 101/120 | 0.842 [0.766, 0.896] | 2.08 s | 6.33 s | |
| MATH L4-5 | best-of-2 | 101/120 | 0.842 [0.766, 0.896] | 3.99 s | 10.97 s | 8/8, p=1.00 |
| MATH L4-5 | verifier (card 1 judge) | 105/120 | 0.875 [0.804, 0.923] | 3.32 s | 16.08 s | 4/0, p=0.125 |
| GSM-Hard | single | 83/100 | 0.830 [0.745, 0.891] | 1.02 s | 2.56 s | |
| GSM-Hard | best-of-2 | 84/100 | 0.840 [0.756, 0.899] | 1.95 s | 4.93 s | 3/2, p=1.00 |
| GSM-Hard | verifier (card 1 judge) | 88/100 | 0.880 [0.802, 0.930] | 1.95 s | 6.52 s | 5/0, p=0.062 |
| MBPP | single | 89/100 | 0.890 [0.814, 0.938] | 0.46 s | 1.50 s | |
| MBPP | best-of-2 (public tests pick) | 91/100 | 0.910 [0.838, 0.952] | 0.68 s | 4.62 s | 2/0, p=0.50 |
| MBPP | verifier (card 1 judge) | 90/100 | 0.900 [0.826, 0.945] | 1.09 s | 5.61 s | 2/1, p=1.00 |

No difference is statistically significant at 0.05. The verifier never lost an item on MATH or GSM-Hard (+4 and +5), which is
suggestive but unproven. Best-of-2 in this batch ran both samples on card 0, because card 1 had role "judge" and best-of-2 only
used speed/quality backends; its accuracy stands, but its latency is single-card latency. MBPP best-of-2 chose by the public tests
for 91 items and by the judge for 9.

Best-of-2 re-measured with the spread fix (samples on both cards; batch U, 20:10 ET): MATH L4-5 101/120 (paired vs single p = 1.0),
GSM-Hard 85/100 (p = 0.69), MBPP 92/100 (p = 0.25). Still no significant gain from best-of-2 on this model.

**Verifier on the full MATH L4-5 set (262 items; batches U and W1, 20:10-21:04 ET; temperature 0, reasoning off, card 1 judge):**

| mode | correct | accuracy | median latency | paired vs single |
|---|---:|---:|---:|---|
| single (speed) | 218/262 | 0.832 | 2.04 s | |
| verifier (card 1 judge) | 228/262 | 0.870 | 3.33 s | fixed 12 / broke 2, exact McNemar p = 0.0129; diff +0.038, 95% CI (+0.011, +0.066) |

This is the first accuracy difference in these evals that is significant at 0.05. On items 120-261 (not used while the router was
being fixed) it went 117 -> 124. Six of the 12 fixes were single answers truncated at the length limit (`finish_reason = length`),
so a cheaper "retry when truncated" mode may capture part of the gain; that is not measured yet.

**Quant split and retry-on-cutoff on the full MATH L4-5 set (262 items; batches A1 21:31-22:10 and A2 22:15-22:53 ET;
temperature 0, reasoning off, 1 worker; 95% Wilson intervals; paired = exact McNemar vs single IQ3):**

| setup | correct | accuracy [95% CI] | median / p90 latency | truncated | paired vs single IQ3 |
|---|---:|---|---|---:|---|
| IQ3_XXS single card, speed | 218/262 | 0.832 [0.782, 0.872] | 2.04 / 5.24 s | 11 | |
| UD-Q5_K_XL split 5, speed | 224/262 | 0.855 [0.807, 0.892] | 3.09 / 5.96 s | 11 | fixed 17 / broke 11, p = 0.345 |
| UD-Q4_K_XL split 4, speed | 221/262 | 0.844 [0.795, 0.883] | 3.15 / 7.95 s | 12 | fixed 17 / broke 14, p = 0.720 |
| IQ3_XXS dual, verifier (card 1 judge) | 228/262 | 0.870 [0.824, 0.906] | 3.33 / 9.81 s | 4 | fixed 12 / broke 2, p = 0.013 |
| IQ3_XXS dual, retry | 225/262 | 0.859 [0.811, 0.896] | 2.08 / 5.10 s | 2 | fixed 8 / broke 1, p = 0.039 |
| IQ3_XXS dual, retry_verifier | 230/262 | 0.878 [0.833, 0.912] | 3.33 / 10.22 s | 4 | fixed 13 / broke 1, p = 0.002 |

GSM-Hard (100 items): UD-Q5_K_XL split 5 scored 84/100 vs 83/100 for single IQ3 (p = 1.0).

The bigger quants on the split did not give a reliable accuracy gain: both fixed 17 items but also broke 11-14, and they are
~50% slower at the median. Retry mode is the cheapest gain: it retried 10 items, cut truncations from 11 to 2, and reached
225/262 at essentially single-answer latency (median 2.08 s). Six of its 8 fixes were answers the single run had truncated.
retry_verifier scored highest (230/262) but costs verifier latency; against plain verifier (230 vs 228, p = 0.73) and against
retry (p = 0.23) the differences are not significant. Recommendation: use `retry` as the default accuracy mode when latency
matters, and `retry_verifier` (or `verifier`) when accuracy matters most and the card 1 judge is available.

**Drafter tuning by task (IQ3_XXS, one card, CLI, temperature 0; batch B1/B1c, 23:02-00:04 ET):**

| prompt | adaptive drafter | non-adaptive drafter | no drafter |
|---|---:|---:|---:|
| long code (~8.2K tokens) | 428.0 tok/s | 426.7 tok/s | 184.7 tok/s |
| long prose (~8.2K tokens) | 182.6 tok/s | 170.1 tok/s | 179.1 tok/s |

Keep the drafter on for code (about 2.3x faster); for long prose it gives no real gain, but it does not cost speed either, so there is no
reason to switch it off per task. Accuracy between drafter modes differed in both directions across runs (MATH60 of 60: server
no-drafter 54 vs adaptive 48; CLI no-drafter 46 vs adaptive 49 and non-adaptive 49; GSM60 CLI 46 vs 46). The same configuration
also changed between the server and the CLI (no-drafter 54 vs 46, p = 0.008), and token ids differ between drafter settings on
most prompts. These are greedy-trajectory differences from small numeric changes (verify batch widths, near-tie flips), not an
accuracy cost of the drafter. No per-task drafter switch was added.

**Long context on the Q4 split (UD-Q4_K_XL split 4, 256K context, DFlash2 drafter, CLI; batch B2, 00:09-00:26 ET):**
needle-in-a-haystack with a 7-digit code hidden at 10%, 50% and 90% depth of a War and Peace text.

| prompt tokens | prefill tok/s | decode tok/s (50% depth) | peak VRAM card 0 / card 1 | needle found |
|---|---:|---:|---|---|
| 64K (65,529) | 2202-2489 | 139.2 | 12.2 / 19.9 GiB | 3/3 |
| 128K (131,067) | 2434-2448 | 143.5 | 12.2 / 19.6 GiB | 3/3 |
| 192K (196,577) | 2390-2395 | 124.4 | 12.2 / 20.0 GiB | 3/3 |
| 256K (258,010) | 2347-2352 | 128.7 | 12.2 / 19.9 GiB | 3/3 |

All 12 needles were found. Prefill stays about 2,200-2,490 tok/s and decode about 124-144 tok/s out to 256K. Card 1 VRAM includes
another GPU service (~2.4 GiB).

**Split handoff: fence vs timeline semaphore (UD-Q4_K_XL split 4, drafter unless noted, 2 repeats; batch B3, 00:31-00:46 ET).**
The fence handoff is the default; the semaphore is opt-in with `CITRON_SPLIT_SEMA=1`.

| prompt | fence decode tok/s | semaphore decode tok/s | fence handoff us | semaphore handoff us |
|---|---:|---:|---:|---:|
| short code | 313.3 / 315.8 | 189.5 / 190.4 | 570 / 581 | 12157 / 10402 |
| short prose | 155.7 / 155.3 | 83.2 / 82.5 | 378 / 360 | 5016 / 5382 |
| short math | 275.5 / 277.3 | 164.6 / 163.9 | 573 / 519 | 6225 / 8268 |
| short code, no drafter | 136.0 | 63.1 | 280 | 4229 |
| 64K | 132.1 / 133.5 | 72.4 / 71.0 | 2804 / 2757 | 5585 / 4798 |
| 256K | 126.6 / 129.5 | 73.0 / 73.9 | 3995 / 3944 | 4323 / 4254 |

Prefill at 64K/256K was similar for both modes (about 2,190-2,460 tok/s). All 8 long-context runs found the needle (50% depth).
Short-prompt token ids were identical between modes; at 64K/256K the ids varied between modes and even between repeats of the same
mode (adaptive drafting), but the needle was always found. The fence is clearly faster everywhere (about 1.6-1.9x decode at long
context), so it stays the default. `tbx serve` now sets `CITRON_SPLIT_SEMA=0` explicitly for split instances (preset key
`split_sema = true` opts in to the semaphore), so an inherited environment variable cannot silently switch the handoff.

**Phase C (batch C, 01:31-01:48 ET, 2026-12-15):**

*Retry on MBPP code (IQ3_XXS one card, 100 problems, same set as the earlier best-of-2 runs).*

| mode | passed | truncated | wall | median latency |
|---|---:|---:|---:|---:|
| speed | 90/100 | 3 | 92.7 s | 0.48 s |
| retry | 91/100 | 1 | 78.6 s | 0.41 s |

Retry triggered on 2 problems (fixed 1, broke 0, exact McNemar p = 1.0). Earlier runs: speed 89, best-of-2 91-92, verifier 90.
On code, retry removes cut-offs, but the accuracy change is not significant (90 vs 91 of 100, 1 discordant, p = 1.0).

*Concurrency: two independent IQ3_XXS instances (card 0 and card 1), both router backends with role speed, least-inflight routing.*

| workload | setup | correct | wall | items/min | aggregate tok/s | median latency |
|---|---|---:|---:|---:|---:|---:|
| GSM-Hard 100 | 1 card, workers=1 | 83 | 129.4 s | 46.4 | 293 | 1.01 s |
| GSM-Hard 100 | 2 cards, workers=1 | 84 | 123.8 s | 48.5 | 307 | 0.95 s |
| GSM-Hard 100 | 2 cards, workers=2 (run 1) | 82 | 70.2 s | 85.5 | 549 | 0.94 s |
| GSM-Hard 100 | 2 cards, workers=2 (run 2) | 83 | 61.6 s | 97.4 | 616 | 0.93 s |
| MBPP 100 | 1 card, workers=1 | 89 | 80.6 s | 74.4 | 201 | 0.47 s |
| MBPP 100 | 2 cards, workers=2 | 89 | 39.0 s | 153.8 | 410 | 0.43 s |

Two cards at workers=2 give about 1.9-2.1x total throughput with unchanged per-request latency. Accuracy shows no significant difference
(GSM-Hard fixed 2 / broke 2, 4 discordant, p = 1.0; MBPP identical answers, 0 / 0 discordant). With workers=1 all requests went to card 0, as expected.
Each instance used about 17.5 GiB; card 1 peaked at 19.9 GiB including another GPU service (~2.4 GiB). This layout only helps
when card 1 is not needed for the verifier/judge or the split.

*Retry on the Q4 split with long context (router /v1/completions, raw needle prompts, 64K and 128K).*
The needle was found in all 16 runs (speed and retry). At max_tokens 256, 128K speed stopped at the length limit and retry
continued it to a normal stop. At max_tokens 64, speed hit the length limit in 6/6 runs and retry finished normally in 6/6.
Retry ran right after speed on the same prompt, so prefix caching makes the retry latencies (1-6 s) not comparable; no latency
claim is made for this part.
