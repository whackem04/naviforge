# External eval results (EvalPlus + lm-evaluation-harness)

Harness: `bench/ext_evals.sh` (evalplus 0.3.1, lm_eval 0.4.13), reasoning off via the shim, greedy.
Model: Qwen4-35B-A3B IQ3_XXS (GSQ-RCO) + DFlash2 drafter, Citron. Scores are pass@1 (greedy).
Mode comparisons here are exploratory: McNemar p-values are per comparison, uncorrected for the number of comparisons
(see [reference-rig.md](reference-rig.md#how-to-read-these-results)).

## Harness smoke test (Dec 15, 2026, window D2 02:26:54-02:40:00 ET)

Setup: IQ3 single card (citron0 on card0), tbx router.

| Suite | Mode | Base pass@1 | Plus pass@1 | Wall |
|---|---|---|---|---|
| HumanEval+ (164) | speed | 0.933 | 0.909 | 261 s |
| HumanEval+ (164) | retry | 0.927 | 0.902 | 253 s |
| GSM8K 5-shot, first 200 | speed | 0.955 | - | 234 s |

## MBPP+ by router mode (Dec 15, 2026, window E1 03:51:43-04:21:55 ET)

Setup: IQ3 citron0 on card0 (256K, speed) + citron1 on card1 (128K, judge role, as in the A2 quant/retry batch) + tbx router.
retry_verifier uses the judge backend; speed and retry only use citron0.

| Suite | Mode | MBPP base pass@1 | MBPP+ pass@1 | Wall | Length-capped |
|---|---|---|---|---|---|
| MBPP+ (378) | speed | 0.878 (332/378) | 0.759 (287/378) | 428 s | 16 |
| MBPP+ (378) | retry | 0.886 (335/378) | 0.765 (289/378) | 434 s | 6 |
| MBPP+ (378) | retry_verifier | 0.929 (351/378) | 0.791 (299/378) | 906 s | 2 |

Notes:
- Length-capped = shim finish_length count (responses that hit max_new_tokens 1024).
- retry vs speed: +3 base / +2 plus tasks, no significant difference (base: gained 3, lost 0, 3 discordant, exact McNemar p=0.25; plus: gained 2, lost 0, 2 discordant, p=0.50) (consistent with phase C MBPP 91 vs 90 on 100 tasks).
- retry_verifier vs speed: +19 base (+5.0 pts) / +12 plus (+3.2 pts) tasks, at about 2.1x wall time.
- Raw results: kept on the reference rig under the lab's results/ and logs/ directories (not in this repo).
- ext_evals.sh exited rc=1 after each completed suite (post-run exit code quirk); all 378 samples were generated and scored in each mode. (Cause: set -e aborted the script on the first non-zero command in a harness pipeline, before the summary was written. Since the review fixes, every suite runs, summary.txt records each suite's rc, and the exit status is non-zero only when a harness command failed.)

## Thinking ON (Dec 15, 2026, windows T1 04:35-04:54 and V1-V3 04:58-06:53 ET)

Setup: Qwen reasoning on (generator), EvalPlus max_tokens 8192, EvalPlus per-request alarm disabled. MATH L4-5 speed = one instance per card (2 cards); retry_verifier = generator + judge on card1/card0 (V1 generator card0, MBPP+ follow-ups generator on card1).

| Suite | Mode | Thinking | Base / accuracy | Plus | Median latency | Wall |
|---|---|---|---|---|---|---|
| MATH L4-5 (262) | speed, 2 cards | on | 0.927 (243/262), CI 0.890-0.953 | - | 1.94 s | <10 min |
| MATH L4-5 (262) | retry_verifier | on | 0.931 (244/262), CI 0.894-0.956 | - | 3.09 s (p90 12.9 s) | 1757 s |
| MATH L4-5 (262) | speed | off | 218/262 | - | - | - |
| MATH L4-5 (262) | retry_verifier | off | 230/262 | - | - | - |
| HumanEval+ (164) | speed | on | 0.945 | 0.896 | - | 541 s |
| HumanEval+ (164) | speed | off | 0.933 | 0.909 | - | 261 s |
| MBPP+ (378) | retry_verifier | on | 0.955 (361/378) | 0.733 (277/378) | - | 1562 s (V1, 123 samples) + 2226 s (V3, resumed) |

Notes:
- MATH: thinking on lifts speed from 218 to 243/262. Adding the verifier on top of thinking gives 244 vs 243 (+1 task), at about 1.6x median latency.
- HumanEval+: thinking on vs thinking off shows no significant difference (speed thinking-on 155 base / 147 plus vs speed thinking-off 153 / 149: base gained 7, lost 5, 12 discordant, p=0.77; plus gained 8, lost 10, 18 discordant, p=0.81).
- MBPP+ retry_verifier thinking on vs thinking off (0.929 base / 0.791 plus): base +10 tasks (361 vs 351, McNemar exact p=0.087); plus -22 tasks (277 vs 299, lost 44, gained 22, p=0.0092). Plus vs speed thinking-off 0.759: p=0.30; vs retry thinking-off 0.765: p=0.21.
- Likely cause of the plus drop: thinking-on code is defensive. 143/378 solutions raise exceptions (mostly input type checks) vs 1/378 thinking-off; 35 of the 44 tasks lost on plus vs retry_verifier thinking-off contain a raise. Plus tests include edge inputs that the base tests do not.
- MBPP+ thinking-on length-capped: 3 (V1) + 3 (V3) shim finish_length.
- MBPP+ scored set: 123 V1 samples + 255 V3 samples = 378 unique task ids, none missing or duplicated. V2 (05:57-06:14, stopped on purpose, rc=143) used --id-range, which filters by task id rather than dataset index, so its 55 samples are not part of the scored set.
- Thermal: under sustained thinking load, card0 reached about 100-103 C junction / 96 C memory; card1 under the same workload reached about 81-84 C junction / 76-78 C memory. Follow-up windows ran the generator on card1. V3 maxima: card0 78/74, card1 81/76 (junction/memory).
- Raw results: kept on the reference rig under the lab's results/ directory (not in this repo). The MATH thinking-on speed per-item results are re-graded in tests/test_grading.py.

## Split routing (Dec 15, 2026)

Setup: staged master 256df3f with the split routing preset. Generator: Citron IQ3_XXS 256K on card1 (no --reasoning flag, so thinking on unless the route turns it off). Judge: Citron IQ3 128K on card0, --reasoning off. tbx router on 127.0.0.1:18099 (lab only). Split sends logic to thinking on + speed, and code to thinking off + retry_verifier. p-values are paired exact McNemar tests. CIs are 95% Wilson.

| Suite | Split | Baseline | Paired result | Split median / p90 latency | Misroutes |
|---|---|---|---|---|---|
| MATH L4-5 (262) | 241/262 = 0.920 (CI 0.881-0.947) | thinking-on speed, 2 cards: 243/262 = 0.927 (CI 0.890-0.953) | fixed 4, broke 6, 10 discordant, p=0.75: no significant difference | 4.37 / 21.1 s (baseline 1.94 / 7.7 s) | 0/262 (all logic) |
| MBPP+ (378) | base 0.931 (352, CI 0.901-0.953) / plus 0.796 (301, CI 0.753-0.834) | retry_verifier thinking-off (E1): 0.929 (351) / 0.791 (299) | base: fixed 2, broke 1, 3 discordant, p=1.00; plus: fixed 2, broke 0, 2 discordant, p=0.50: no significant difference | 1.21 / 3.30 s | 0/378 |
| HumanEval+ (164) | base 0.945 (155, CI 0.899-0.971) / plus 0.890 (146, CI 0.833-0.929) | speed thinking-off (D2): 0.933 (153) / 0.909 (149) | base: fixed 5, broke 3, 8 discordant, p=0.73; plus: fixed 2, broke 5, 7 discordant, p=0.45: no significant difference | 1.75 / 4.11 s | 0/164 |
| HumanEval+ (164) | same | retry thinking-off (D2): 0.927 (152) / 0.902 (148) | base: fixed 6, broke 3, 9 discordant, p=0.51; plus: fixed 3, broke 5, 8 discordant, p=0.73: no significant difference | | |

Reasoning probe: Citron follows per-request reasoning_effort. With "off" it produced 0 reasoning chars, and with "high" or no value it thinks. Through the router, a logic prompt came back with route=logic, mode=speed, reasoning=high. A code prompt came back with route=code, mode=retry_verifier, reasoning=off.

### Trader eval (138 tasks: 58 coding-fix, 80 trading-logic)

| Run | Overall | Coding | Logic | Median / p90 latency | Wall |
|---|---|---|---|---|---|
| split, route forced by task type | 127/138 = 0.920 (CI 0.863-0.955) | 55/58 = 0.948 (CI 0.859-0.982) | 72/80 = 0.900 (CI 0.815-0.948) | 3.88 / 19.9 s | 494 s |
| split, heuristic route | 127/138 = 0.920 (CI 0.863-0.955) | 55/58 = 0.948 | 72/80 = 0.900 | 3.98 / 19.2 s | 486 s |
| retry_verifier, thinking off | 125/138 = 0.906 (CI 0.845-0.944) | 55/58 = 0.948 | 70/80 = 0.875 (CI 0.785-0.931) | 4.10 / 13.8 s | 451 s |
| speed, thinking off | 108/138 = 0.783 (CI 0.707-0.843) | 53/58 = 0.914 (CI 0.814-0.963) | 55/80 = 0.688 (CI 0.579-0.778) | 2.30 / 13.3 s | 361 s |

Paired McNemar, split (forced route) vs the others:

| Comparison | Overall | Coding | Logic |
|---|---|---|---|
| split vs speed thinking-off | +19 (gained 20, lost 1), p=0.00002 | +2 (2/0), 2 discordant, p=0.50: no significant difference | +17 (18/1), p=0.00008 |
| split vs retry_verifier thinking-off | +2 (4/2), 6 discordant, p=0.69: no significant difference | 0 (0/0), 0 discordant, p=1.00 | +2 (4/2), 6 discordant, p=0.69: no significant difference |
| split vs split heuristic | 0 (1/1), 2 discordant, p=1.00: no significant difference | 0 (0/0), 0 discordant, p=1.00 | 0 (1/1), 2 discordant, p=1.00: no significant difference |
| retry_verifier thinking-off vs speed thinking-off | +17 (17/0), p=0.00002 | +2 (2/0), 2 discordant, p=0.50: no significant difference | +15 (15/0), p=0.00006 |

- Heuristic routing: 1/138 misrouted (0.7%). logic_gate_04 (adversarial gate) went to the code route and still passed. All 58 coding tasks went to code.
- Split logic misses (8): indicators 3/7 (logic_rsi_01..03, all hit the 4096-token cap while thinking), position_sizing 2/12 (logic_combo_01/02), trail_stop 1/7, stage1_rubric 1/12, json_validation 1/6 (hit the token cap). speed thinking-off lost most on stage1_rubric (3/12), trail_stop (2/7), stage2_rules (6/10) and stops_risk_reward (4/6).
- Task-key bug: logic_combo_01 and logic_combo_02 store the answer 3.12. build_logic.py computed it with kelly(p=0.50, aw=1.2), but the prompt states the default stats p=0.60, avg_win=1.80, avg_loss=1.00. Following the prompt gives the position cap, and all four runs answered the cap. Counting those two as correct: split 129/138 overall and 74/80 logic, heuristic split 129/138 and 74/80, retry_verifier thinking-off 127/138 and 72/80, speed thinking-off 110/138 and 57/80. The paired conclusions do not change. logic_combo_04 in the extra set has the same bug. The keys were not changed at the time of this run; they were fixed later (see the task-key fix bullet below).

Caveats: the trader logic answers come from a re-implementation of DemoScreener's rules, and two of them are wrong (above). The latency doubling under split on MATH is most likely the one-generator layout (one generator on card1 plus a judge on card0), compared with two generators in the thinking-on speed baseline. That is not proven, though: the split logic route also sends reasoning=high, and the baseline's reasoning setting and token counts are not recorded here, so a routing or reasoning effect cannot be ruled out. Thermal: in batch T the watchdog tried 46 times (09:03:42-09:11:18 ET) to lower card0's power cap from 250 W to 230 W, and every write failed (readback unchanged at 250 W). The cause was not sudo: the writes ran as root, and the kernel refused 230 W because it is below the driver's minimum, power1_cap_min = 231 W ("New power limit (230) is out of range [231,333]"). caps.log kept only 33 of the failures because its first 13 entries were apparently overwritten by a stray "0". Card0 peaked at 96 C junction / 90 C memory, below the 100 C hard stop. Batches A, G and B peaked at card0 79 C and card1 87 C junction.

What the comparisons measure:
- Routing: split's gain over speed thinking-off (+19 tasks, 127 vs 108 of 138, +13.8 pp) is mostly the retry_verifier / thinking setup, not the routing itself. retry_verifier thinking-off, which does no routing, already beats speed thinking-off by 17 tasks (125 vs 108, gained 17, lost 0). Split vs retry_verifier thinking-off is +2 tasks (127 vs 125; rescored 129 vs 127), +1.4 pp, with a paired 95% CI of about -2.0 to +4.9 pp (gained 4, lost 2, p=0.69): no significant difference. No arm ran thinking on for every task, so the routing itself has not been isolated.
- Public sets: split sends every MATH item to thinking-on speed, which is the MATH baseline's own setup, and every MBPP+ item to retry_verifier thinking-off, which is the MBPP+ baseline's setup. Those rows compare one setup with itself across sessions. Only HumanEval+ compares two different setups: split's code route (thinking off + retry_verifier) vs speed or retry thinking-off.
- Token caps: the 4096-token cap on the trader runs cost only split a task. logic_schema_s1_10 hit 4096 in split and failed, while split_heuristic used 883 tokens and passed, and rv_off and speed_off passed it too. logic_rsi_01..03 hit 4096 in both split runs and failed in all four configs. On MATH, 2 of the 6 tasks split broke (math-2, math-143) stopped at the 16384-token cap (finish=length).
- Routing keywords: the trading words in the split heuristic (buy, sell, ticker, portfolio, position size, ...) were added in the same commit that introduced split routing (256df3f), shortly before the trader eval was built, and were likely chosen with trading tasks in mind. The 1/138 heuristic misroute rate is therefore not an out-of-sample figure. On this branch those words live only in the opt-in rig profile.
- Wilson CIs in the trader table are computed from the raw counts. Three bounds printed earlier (0.846, 0.949, 0.779) were off by 0.001 because traderlib rounded to 4 decimals first; they now read 0.845, 0.948 and 0.778.

Reading the null results: "no significant difference" means the paired test did not detect a difference with these few discordant tasks. It is not evidence that the two configurations are equivalent.

Caveats on repeats and routing: every configuration ran once, at temperature 0. Even so, the split run (route forced by task type) and the split heuristic run returned different final answer text (the stored `response`, which is message.content) on 40 of the 138 trader tasks (3 coding, 37 logic; correctness differed on 2: logic_schema_s1_10 and logic_stage2_05, one each way). Their completion_tokens counts, which include reasoning tokens, differed on 57 tasks (3 coding, 54 logic): 18 of those have identical final answer text, and 1 task has different answer text with the same token count. Single runs therefore carry run-to-run variance, and differences of a few tasks should not be read as real. The trader runner's `--route auto` sets `tbx_route` from the task's own type (coding -> code, logic -> logic), so the forced-route split run sees the ground-truth task type. The heuristic run, where the router picks the route from the prompt, is the leak-free check.

HumanEval+ plus vs speed thinking-off, checked again: baseline 149/164, split 146/164, fixed 2 (HumanEval/83, 127), broke 5 (HumanEval/95, 134, 140, 151, 163), p=0.45. The per-task CSV also lists HumanEval/91 with split plus = 0, but its baseline plus was already 0 (baseline base 1, plus 0), so it is not a plus break. It is one of the 3 base breaks.

Raw results: kept on the reference rig under the lab's results/ and logs/ directories (not in this repo).
- Task-key fix (Dec 15, later): build_logic.py now computes the logic_combo answers from the default stats the prompt states (p=0.60, avg_win=1.80). logic_combo_01, logic_combo_02 and logic_combo_04 (extra set) changed to the capped size. No other task changed. The SFT export was regenerated. The stored split-routing outputs were rescored with no new inference: split 129/138 (coding 55/58, logic 74/80), heuristic split 129/138 (55/58, 74/80), retry_verifier thinking-off 127/138 (55/58, 72/80), speed thinking-off 110/138 (53/58, 57/80). Paired exact McNemar, rescored: speed-off vs split p=2.1e-05 overall (gained 20, lost 1), logic p=7.6e-05 (18/1); rv-off vs split p=0.688 (4/2, 6 discordant): no significant difference; heuristic split vs split p=1.0 (1/1, 2 discordant): no significant difference. The rescored files are kept with the private run data.

### Trader task set v4 (Dec 17, 2026)

- The pipeline is called DemoScreener everywhere (was a private short name).
- The strategy constants are generic values, not the private pipeline's: Stage 1 and Stage 2 execute thresholds, bear-gate margin, math gate, Kelly confidence tiers and fractions, position cap and floor, circuit-breaker limits, earnings blackout and the score-divergence limit. Boundary probes moved with the thresholds, and every answer was recomputed by build_logic.py. validate_tasks.py and grade-reference report 0 problems.
- The tasks test the same skills, but v4 scores are not directly comparable with v3. The results above are v1-v3.

### Trader task set v2 (Dec 15, 2026)

Runs now record task_set_version in their meta (evals/trader/traderlib.py TASK_SET_VERSION). The split-routing run above and earlier runs are v1.
- logic_rsi_01..04 (3 core, 1 extra): the prompt now says where the averages start. They start at the first change, the same as pandas diff().dropna() then ewm(alpha=1/14, adjust=False). v1 left this open. In an earlier GPU run, 5 of 8 reasoning-on answers used the classic 14-change SMA seed and missed.
- The RSI tasks grade with 0.05 absolute tolerance (was 0.01). Working 23 updates by hand drifts a few hundredths (an earlier GPU run: 32.73 vs 32.69 with the right method). The two seeding conventions differ by at least 0.6 on every task, so a wrong method still fails (tests/test_trader_eval.py RsiTaskKeys).
- The answers did not change. They were re-verified against an independent pandas computation: 86.7, 42.48, 32.69, 71.21. No other task changed.
- The split preset (2x-gen-plus-judge-split) logic route now uses reasoning low, max_tokens 16384 and min_max_tokens 16384 (was high and 8192). The router's built-in defaults are unchanged.
- v1 and v2 scores are not directly comparable on the indicators category. Every other task is identical.

