# Ternary-Bonsai-2.5 Layer Pruning Report (v5.2)

> Base: `prism-ml/Ternary-Bonsai-2.5-27B-gguf` (PTQ1_0, 64 layers, 26.90 B, 5.58 GiB)

> Deliverables: 24B (56 layers, three voices: v1 / Terse / Flat); 22B (52 layers, historical), the 54-layer scatter point, and abliterated LoRA adapters

> Environment: Windows / i7-12650H / 15.8 GB RAM / RTX 4060 Laptop 8 GB

> Runtime: PrismML llama.cpp fork, HEAD `43f31f400`, build `b12262`

> Corpus: wikitext-2-raw v1 test split

> Date: 2026-12-02 (v3) | Addendum: 2026-12-02 (v3.2, §19 whole-cycle selection, §20 deeper scatter) | Addendum: 2026-12-03 (v4, §21 eight-layer neighbourhood search, §22 52-layer relocation test, §23 MMLU protocol rebuild) | Addendum: 2026-12-03 (v4.5, §24 capability re-check of the 8-deletion band, §25 style probe, §26 teacher control for repetition; release extended to three builds) | Final: 2026-12-03 (v5.0, §28 the four closing questions; LoRA adapters for all three builds; research concluded) | Addendum: 2026-12-03 (v5.1, §29 measured marginal cost of 1 and 4 deletions; conclusion 13) | Addendum: 2026-12-03 (v5.2, §30 the abliteration adapter's operating point: 1.43 withdrawn, 1.25 adopted; §10 and §28.5 corrected; conclusion 14) | Addendum: 2026-12-04 (v5.3, §31 calibration of the voices — ECE and temperature scaling; conclusion 15) | Correction: 2026-12-04 (v5.4, §31 extended to n1 / n4 / n8 — "v1 is the outlier" narrowed to "v1 and n4 form a pair"; conclusion 15 rewritten) | Extended: 2026-12-04 (v5.5, §28.2 four-point PPL/ECE table for the shipped voices, with the token-count caveat) | Addendum: 2026-12-04 (v5.6, §32 was v1's PPL too low? — significance, proper scores, one-layer swap; conclusion 16)

---

## 1. Conclusions and Summary Table

| | 27B baseline | 24B | 22B |
| :--- | ---: | ---: | ---: |
| Layers / params | 64 / 26.90 B | 56 / 23.85 B | 52 / 22.32 B |
| of which full-attention | 16 | 14 | 14 |
| KV layers growing with length | 16 | 14 | 14 |
| Size | 5.58 GiB | 4.95 GiB | 4.63 GiB |
| PPL@512 (original corpus) | 11.9228 | 10.9322 | 11.7378 |
| PPL@2048 (original corpus) | 12.7244 | 10.1151 | 11.2273 |
| tg128 decode | 28.65 ± 1.37 t/s | 34.70 ± 1.40 t/s (+21.1%) | 36.13 ± 1.45 t/s (+26.1%) |
| pp512 prefill | 414.89 ± 15.40 t/s | 584.43 ± 30.45 t/s | 573.74 ± 44.72 t/s |
| KLD (27B‖model) @512 | −0.000000 (self) | 0.2545 ± 0.0099 | 0.3597 ± 0.0117 |
| top-1 agreement @512 | 99.951% (self) | 78.53% | 74.27% |
| HellaSwag 400 | 75.75% | 71.00% | 66.25% |
| MMLU 500 (zero-shot, v4 protocol) | 78.00% | 67.80% | 56.80% |
| ~~MMLU 500 (v3 protocol, withdrawn)~~ | ~~71.40%~~ | ~~67.80%~~ | ~~59.40%~~ |

Sixteen conclusions:

> **Scope.** Every model, every number and every conclusion in this report applies to **PTQ1_0 (1.58 bpw ternary blocks + Hadamard rotation) only**. No other quantisation of the same base — bf16, Q8_0, Q4 — was tested, and no teacher other than this Bonsai 2.5 release was. Consequently: (a) "eight deletions is the ceiling of this budget" is a ceiling *on PTQ1_0* and may move under a different weight format; (b) distribution-level readings (PPL, KLD, top-1 agreement) are meaningful only for the ternary format; (c) "this family" in the repetition discussion means "ternary at 1.58 bpw", not Qwen3.5 itself — see §26.5.

1. Size and throughput are a net win, and the long-context cost also drops. 24B saves 11.3% of size and decodes 21.1% faster; 22B saves 17.0% and is 26.1% faster. The part of the KV that grows with length hangs only on full-attention layers: the teacher has 16 (3, 7, …, 63), and both pruned models keep 14 — two of the eight removed layers, 15 and 31, are exactly full-attention layers, so their removal is not "two ordinary layers fewer". Per-token long-context KV cost is therefore below the teacher, not merely equal. VRAM footprint and maximum runnable length are **not** claimed this round.

2. "Lower PPL" is not "no capability loss". Both pruned models have lower wikitext-2 perplexity than the 64-layer original, yet both lose downstream: 24B drops 4.75 pp on HellaSwag and 10.20 pp on MMLU (v4 protocol; both significant), 22B drops 9.50 pp and 21.20 pp. The PPL advantage comes from softening and sharpening of the distribution cancelling out; it is not evidence of capability.

3. The free zone runs to 12 removed layers by PPL, and only to 8 by capability — and even those 8 are not free. (v4 revision.) Under the old protocol 24B's MMLU delta was −3.60 pp and not significant, and the previous revision of this section consequently wrote that "the knowledge-side cost cannot be measured". That statement no longer holds: the −10.20 pp gap is significant (76 : 25, p = 6.5 × 10⁻⁷). **8 layers is the largest budget you can take, not a budget that costs nothing.** It survives because the next step is steep (the 9th removal alone costs another 3.4 pp), not because it is free.

4. Layer selection cannot be done by summing single-layer costs. The 8 cheapest layers from the 64-layer ablation, taken together, do worse than the 8-layer pattern Bonsai 2 used for 27B→24B — layers interact, and only building and measuring each candidate counts.

5. Optimise for capability, not perplexity. The pitch for the two tiers is "8/12 layers for 11%/17% less size, 87%/73% of MMLU retained" — not "lower PPL than the 27B".

6. "Remove one whole cycle" does not work. Deleting the contiguous block 24–31 (`cyc_c6c7`) gives exactly the same size, parameter count and full-attention count as 24B, with PPL only 1.0% higher — but MMLU collapses to 58.20%, below the 52-layer 22B (59.40%). Every one of those eight layers was cheap in isolation; deleted as a block they punch through the knowledge stack. This is the harshest instance of "PPL lies" (§19).

7. The removal budget stops at 8 layers; marginal returns below that are exhausted. Adding just two more blocks (30, 32) to the 24B set gives 54 layers / 4.79 GiB: MMLU 60.60%, HellaSwag 69.25% — 7.20 pp (significant) and 1.75 pp below 24B, 1.20 pp and 3.00 pp above 22B (neither significant). It is normal depreciation, dominated by neither neighbour, but it stakes out no interval of its own, so it is kept as a data point and not released (§20).

8. No better solution exists inside the 8-layer budget; 24B is a valid point on that budget, not the only one. (v4, §21.) Two search rounds, 14 candidates: all six PPL-guided candidates lose to 24B (the only one that beat it on PPL, `c3`, drops 2 pp of HellaSwag), and the eight capability-guided candidates (1204 tasks) span +4 to −18 tasks, all inside the 1.9 pp standard error. The one reproducible signal is that **full-attention layer 31 must not be moved** (swapping it for 27, 43 or 47 costs −18 tasks three times out of three). Relocating one or two layers into Z4 at the same budget is an equivalence, not an improvement (MMLU 346 vs 339, p = 0.54).

9. The 52-layer tier cannot be rescued; 22B failed by overspending the budget, not by picking the wrong layers. (v4, §22.) Moving all four of 22B's excess layers out of Z3 into the four cheapest Z4 SSM layers (`p52_v1z4`: 52 layers, 12 removals, 14 full-attention) gives MMLU 59.40%, HellaSwag 67.36% — 8.40 / 3.07 pp below 24B (both significant) and only 2.60 / 1.08 pp above 22B (neither significant; MMLU 69 : 56, p = 0.28). The Z3 dose–response is worth 2.6 pp; the main 8.4 pp gap is caused by removing 12 layers at all.

10. The 8-deletion equivalence class holds exactly five points, and HellaSwag can only act as a gate. (v4.5, §24.) After rebuilding `n1`–`n8` and scoring them on MMLU, `24B`, `n1` (345), `n2` (342), `m1p` (346) and `n4` (335) are pairwise indistinguishable (p ≥ 0.51); `n8` (−15, p = 0.040) and `p55` (−17, p = 0.012) fall significantly behind. At 500 questions the resolution is ±3 pp, so `n1`'s +6 and `n4`'s −4 cannot be separated. Across nine same-budget points Spearman ρ between HS and MMLU is only **0.243**: HS has no ranking power inside the band, and every future "equivalent" claim must carry a paired MMLU test.

11. Equivalent variants differ in cadence, not knowledge — measurably so. (v4.5, §25.) A 200-word probe (8 openers × 5 samples, paired by opener) shows `n2` stopping 47 words earlier on every opener (8/8) with dialogue share 0.12 against 0.17, `m1p` at sentence length 10.3 against 11.6 (8/8) with the flattest rhythm (8/8) and zero em dashes in 40 samples, `n4` closest to 24B and `n1` in between. Three voices are released on that basis: v1 (baseline), n2 (Terse) and m1p (Flat). At 200 words peak 4-gram repetition is 0 for all five — short-form probes cannot see the loop.

12. Repetition is not caused by layer deletion; the teacher repeats too, and ends mid-sentence more often. (v4.5, §26.) Putting the unpruned 64-layer ternary teacher through the same 20 seeds, template and temp 0.9 produces the isomorphic "didn't + negation" template by turn 5–6 (`Ren didn't answer` / `Ren didn't move their hand`), at essentially the same point 24B reaches it. Over 17 valid sessions: teacher mid-sentence EOS **28.3%** (51/180) with 11 looping turns in 4 sessions; 24B 9.9% (21/212) with 7 turns in 4 sessions; 22B 24.5% (52/212) with 39 turns in 11 sessions. (§27 then localises the mechanism: the teacher's floor at false sentence ends is roughly twice 24B's, while the probability at a real turn end is identical.) Neither pathology is created by deletion, and **neither tracks depth monotonically** — the teacher is worse than 24B on both, and 24B is the cleanest of the three. §27 localises why: deletion lowers the EOS floor at false sentence ends (0.095 → 0.052) while the probability at a real turn end is identical across all five checkpoints (0.77–0.84), so this is not a capability advantage and is not used as a selling point. **Limitation**: the control is the ternary 27B, not the original bf16 weights, so it falsifies "deletion caused it" but cannot separate "quantisation" from "base model".

13. Deleting less is not free either; "pure optimisation within 4 layers" is falsified. (v5.1, §29.) Removing the four cheapest layers (44, 45, 46, 48) costs −4.40 pp MMLU (42 : 20, p = 0.0077) and −3.07 pp HellaSwag (53 : 16, p < 1e-4); removing the single cheapest layer (layer 10) already costs −2.60 / −1.08 pp. The per-layer slope is essentially the same at 4 deletions (1.10 pp/layer) and 8 (1.28), so deleting less buys no discount; per byte, 4 deletions (1.28 pp/100 MB) are actually worse than 8 (1.03).

14. The abliteration adapter's recommended strength, 1.43, is wrong; the correct operating point is 1.25. (v5.2, §30.) 1.43 = 1.25 × 128/112, on the premise that strength decays linearly with site count — but each surviving site removes its own projection, whose length is set by that layer's weights and does not grow when neighbours are deleted. The `a` in the file is calibrated so that λ = ‖a‖/‖bᵀW‖ ≈ 1.0 (median 1.022 over 112 sites, 98% within 1 ± 0.1), i.e. scale 1.0 already removes exactly one projection; upstream's 1.25 is a deliberate overshoot. Replaying the same 144 adversarial turns: 1.43 loops 13 turns (9.0%), 1.25 loops 4 (2.8%, z = −2.25, p = 0.024); refusals are 0 at both, mean length 301 vs 304 characters. The three adapter files are byte-identical — only the runtime scale changes. **The method itself — scaling strength by site count — has to go**: applied to generation 2 at 112 sites it would give 1.71, where the correct answer is the uncompensated 1.5.

15. Calibration: the six 24B voices track accuracy inversely, and v1 is indistinguishable from n4. (v5.3, §31; corrected in v5.4.) Family ECE: m1p 7.39%, n2 7.65%, n1 8.27%, n4 10.57%, n8 11.34%, v1 12.15% (teacher 7.73%). Paired against v1, only n1 / n2 / m1p are significantly better (−3.88 / −4.50 / −4.76 pp, CIs exclude 0); n4 at −1.58 pp [−4.79, +1.19] and n8 at −0.82 pp [−4.64, +1.63] straddle 0. §25's style probe independently found n4 closest to v1, so the two lines corroborate each other and v5.3's "v1 is the outlier" narrows to "v1 sits furthest out on this edge". The real difference between voices is not how confident they are (mean confidence 74.8–79.9%) but where the errors sit: 16% of v1's errors are hidden at ≥0.9 confidence (26 items), versus 6% for n2 (10 items) and 23% for the teacher (25 items) — the teacher is the worst of all despite being the most accurate; conversely v1 has only 57 errors below 0.6 against 94 for m1p. A single temperature (T 1.44–1.84, 2-fold CV) pulls all six to 4.80–6.14%, erasing v1's 4.5 pp deficit and leaving the teacher last — scale is the main cause, not capability and not shape. Release scope unchanged.

16. "v1's PPL went too low" does not hold; what holds is "v1 is sharper, and the sharpness buys no accuracy". (v5.6, §32.) Same-protocol measurement of the three voices: v1 11.2064 / Terse 11.4616 / Flat 11.5898, ordering in the same direction as ECE 7.65 / 7.39, but eight chunks is 4,096 tokens with SE 0.11, so v1's margins of −0.0225 / −0.0336 nats are t −0.14 / −0.22 — **inside the noise**. On MMLU the picture is different: v1's NLL 1.0020 and Brier 0.4741 against n2's 0.8706 / 0.4185 and m1p's 0.8717 / 0.4004 — sharpness up, resolution not up. About 0.09 nats of that (seven tenths) is removed by a single temperature of 1.83; the residual 0.04 is shape. One methodological by-product: v1 and n2 differ by exactly one layer swap (29↔46), which moves MMLU by 3 items and PPL by 0.02 nats but moves ECE by 4.5 pp robustly across binnings — **calibration is a high-gain statistic under small perturbations and must not be used as the objective for choosing a layer table.**

**Release scope (v5.0).** Three builds ship: `Ternary-Bonsai-2.5-24B-PTQ1_0.gguf` (v1, the baseline voice and the only build with a full RP-Bench run), `-Terse-PTQ1_0.gguf` (n2) and `-Flat-PTQ1_0.gguf` (m1p). All three remove 8 layers, keep 56, and keep 14 full-attention layers; only the layer table differs, and all three sit in the equivalence class of conclusion 10. Each build ships with an abliterated LoRA re-projected onto its own layer table (`-Terse-Uncensored-LoRA` / `-Flat-Uncensored-LoRA`), so users no longer have to remap one themselves. 22B stays withdrawn.

---

## 2. Objectives and Constraints

- Goal: structured layer pruning on a PTQ1_0 ternary GGUF, producing 24B and 22B tiers that run as-is with controlled accuracy loss; the LoRA and vision module must keep working.
- Constraints: only the GGUF is available, no bf16 source weights; PTQ1_0 is a 1.75 bpw ternary block format with no backward path; 8 GB of VRAM rules out any re-quantisation route.
- The only viable method is structural surgery: drop tensors, renumber, rewrite metadata, copy weight bytes verbatim. Not a single bit of the ternary blocks is recomputed.

### Why Rewrite the GGUF Instead of Skipping Layers at Runtime

A patch that made llama.cpp skip layers at runtime was considered first and rejected:

1. It does not measure the real artefact — VRAM, KV and graph optimisation all differ from a truly pruned file;
2. It cannot be shipped — what has to be released is a real file;
3. The fork builds its graph statically; patching it is far more invasive than writing a rewriter.

Final choice: offline GGUF rewriting. Byte-level relocation → zero accuracy loss → the same toolchain produces the release artefact, and evaluation *is* acceptance.

Tools: `gguf_prune.py` (layer removal) and `lora_remap.py` (LoRA index remapping), archived with this report. Core CLI: `--src/--dst/--drop/--name/--dry-run`.

---

## 3. Architecture Reconnaissance

From GGUF metadata:

| Key | Value |
| :--- | :--- |
| `qwen35.block_count` | 64 |
| `qwen35.embedding_length` | 5120 |
| `qwen35.feed_forward_length` | 17408 |
| `qwen35.attention.head_count / head_count_kv` | 24 / 4, `key_length=value_length=256` |
| `qwen35.attention.full_attention_interval` | 4 |
| `qwen35.context_length` | 262144 |
| SSM params | `conv_kernel=4`, `state_size=128`, `group_count=16`, `time_step_rank=48`, `inner_size=6144` |
| Tensors | 851 (only 3 outside `blk.`: `token_embd`, `output_norm`, `output`) |

Layer types: every 4th layer (indices 3, 7, 11 … 63, 16 in total) is full attention and carries `attn_q/k/v/output` + `attn_q_norm/k_norm`; the other 48 are linear-attention SSMs carrying `ssm_a/alpha/beta/conv1d/dt.bias/norm/out` + `attn_qkv` + `attn_gate`.

Ternary format: `prism.hadamard.` declares `block_size=1024`, `normalized-sylvester-walsh-hadamard`, `axis=input-last-dimension`, `sign_mode=explicit`, `sign_widths=[5120,6144,17408]`, `weight_names` (401 entries), `inverse_weight_names=['token_embd.weight']`, `gdn_v_grouped=True`.

### 3.1 The Single Most Important Trap

This GGUF has no `qwen35.attention.recurrent_layers` key. When the key is missing the runtime derives layer types on the fly: a layer is full attention iff `(i + 1) % full_attention_interval == 0`. With 64 layers and interval 4 that yields indices 3, 7, 11 … 63 — the 16 rows marked `full` in the ablation table.

After deleting middle layers the indices shift, so `% 4` still looks "aligned" while the physical layers it points at are wrong:

- 56 layers: the rule marks 14 full-attention layers (3, 7, 11, …, 55) — right count, wrong set. The true 14, after renumbering, are 3, 7, 9, 14, 18, 22, 27, 31, 35, 39, 43, 47, 51, 55 (original 15 and 31 left with the 16th and 32nd physical layers; the early phase shifts forward, the later part happens to land back on the grid).
- 52 layers: the rule marks only 13 (last at 51); the true count is 14 (3, 7, 9, 13, 17, 21, 23, 27, 31, 35, 39, 43, 47, 51). The missing one is computed as an SSM.

Neither case raises an error; both silently compute a full-attention layer as an SSM (or vice versa), which surfaces as a load failure or as garbage output.

Fix: write the 0/1 array explicitly (56 or 52 entries) and mark the key "must not be dropped" on the release card.

Good news: the Hadamard sign tables are indexed by width (5120 / 6144 / 17408), not by weight name, so renumbering does not affect sign data; only the `weight_names` list has to be rebuilt (401 → surviving entries).

---

## 4. Tool Implementation and Forward Validation

Three traps while writing the rewriter:

1. Offset table keys: writing tensors looked up by original name hits a KeyError — the key must be the renamed name;
2. Pseudo-key contamination: `GGUFReader.fields` also exposes `GGUF.version` / `tensor_count` / `kv_count`, so a naive loop writes `kv_count` three too high and the output fails with `Duplicate GGUF.version` — filter every `GGUF.` prefix;
3. No decode/re-encode: ternary bit packing does not survive a float round trip; copy raw bytes as whole blocks.

Forward validation: a known-answer control first — delete layer 9 and PPL falls from 11.9228 to 10.2845 (4-chunk protocol). Layer 9 is one of the layers Bonsai 2 removed when going 27B→24B. The toolchain therefore reproduces the upstream pruning behaviour, which means it is not merely "a thing that runs but means something else".

---

## 5. Evaluation Protocol

| Item | Setting |
| :--- | :--- |
| Corpus | wikitext-2-raw v1 test (`wiki.test.raw`), no shuffling |
| Primary | `llama-perplexity -c 512 --chunks 8` (4,096 scored tokens) |
| Long context | `llama-perplexity -c 2048 --chunks 4` (8,192 scored tokens) |
| Runtime | `-ngl 99 -t 6 -fa on`, f16 KV, deterministic |
| Throughput | `llama-bench -p 512 -n 128 -ngl 99 -fa 1 -r 3` |
| Downstream | `--hellaswag --hellaswag-tasks 400`; MMLU from HF `cais/mmlu` `all/test`, 500 questions fixed by `random.Random(42)`, zero-shot letter scoring |

Two deltas are in use and are not identical by construction:

- raw PPL ratio: final PPL over baseline PPL;
- per-chunk paired Δ: mean of `ln(PPL_variant / PPL_baseline)` with a cross-chunk standard error. It cancels chunk difficulty and is more reliable, but since PPL is a geometric mean over chunks it differs from the raw ratio by one or two points.

---

## 6. Single-Layer Ablation (All 64 Layers)

Each row is the measured PPL of the full 64-layer model with that one layer removed. Baseline 11.9228 (`-c 512 --chunks 8`).

<details>
<summary>Expand all 64 rows</summary>

| Layer | Type | PPL after removal | ΔPPL | Δ% |
| ---: | :-- | ------: | ---: | ---: |
| 0 | ssm | 25740.2625 | +25728.3397 | +215791.09% |
| 1 | ssm | 11.5347 | -0.3881 | -3.26% |
| 2 | ssm | 12.2544 | +0.3316 | +2.78% |
| 3 | full | 11.0131 | -0.9097 | -7.63% |
| 4 | ssm | 12.2602 | +0.3374 | +2.83% |
| 5 | ssm | 11.8133 | -0.1095 | -0.92% |
| 6 | ssm | 12.7780 | +0.8552 | +7.17% |
| 7 | full | 12.2735 | +0.3507 | +2.94% |
| 8 | ssm | 12.2012 | +0.2784 | +2.34% |
| 9 | ssm | 11.8372 | -0.0856 | -0.72% |
| 10 | ssm | 11.4371 | -0.4857 | -4.07% |
| 11 | full | 11.9786 | +0.0558 | +0.47% |
| 12 | ssm | 11.3916 | -0.5312 | -4.46% |
| 13 | ssm | 11.7200 | -0.2028 | -1.70% |
| 14 | ssm | 11.2219 | -0.7009 | -5.88% |
| 15 | full | 11.9602 | +0.0374 | +0.31% |
| 16 | ssm | 11.6981 | -0.2247 | -1.88% |
| 17 | ssm | 12.4287 | +0.5059 | +4.24% |
| 18 | ssm | 12.3915 | +0.4687 | +3.93% |
| 19 | full | 12.3546 | +0.4318 | +3.62% |
| 20 | ssm | 13.0011 | +1.0783 | +9.04% |
| 21 | ssm | 11.0571 | -0.8657 | -7.26% |
| 22 | ssm | 14.3479 | +2.4251 | +20.34% |
| 23 | full | 13.7575 | +1.8347 | +15.39% |
| 24 | ssm | 10.3785 | -1.5443 | -12.95% |
| 25 | ssm | 11.0220 | -0.9008 | -7.56% |
| 26 | ssm | 12.0729 | +0.1501 | +1.26% |
| 27 | full | 11.0486 | -0.8742 | -7.33% |
| 28 | ssm | 11.6594 | -0.2634 | -2.21% |
| 29 | ssm | 10.3969 | -1.5259 | -12.80% |
| 30 | ssm | 11.4475 | -0.4753 | -3.99% |
| 31 | full | 11.0583 | -0.8645 | -7.25% |
| 32 | ssm | 10.7913 | -1.1315 | -9.49% |
| 33 | ssm | 10.4825 | -1.4403 | -12.08% |
| 34 | ssm | 11.8391 | -0.0837 | -0.70% |
| 35 | full | 12.2581 | +0.3353 | +2.81% |
| 36 | ssm | 12.8782 | +0.9554 | +8.01% |
| 37 | ssm | 12.5890 | +0.6662 | +5.59% |
| 38 | ssm | 12.2914 | +0.3686 | +3.09% |
| 39 | full | 12.0296 | +0.1068 | +0.90% |
| 40 | ssm | 12.0339 | +0.1111 | +0.93% |
| 41 | ssm | 12.1819 | +0.2591 | +2.17% |
| 42 | ssm | 11.6430 | -0.2798 | -2.35% |
| 43 | full | 12.0817 | +0.1589 | +1.33% |
| 44 | ssm | 12.6083 | +0.6855 | +5.75% |
| 45 | ssm | 11.5708 | -0.3520 | -2.95% |
| 46 | ssm | 10.8332 | -1.0896 | -9.14% |
| 47 | full | 11.9444 | +0.0216 | +0.18% |
| 48 | ssm | 11.6814 | -0.2414 | -2.02% |
| 49 | ssm | 11.9478 | +0.0250 | +0.21% |
| 50 | ssm | 12.3549 | +0.4321 | +3.62% |
| 51 | full | 12.3958 | +0.4730 | +3.97% |
| 52 | ssm | 12.6650 | +0.7422 | +6.23% |
| 53 | ssm | 12.3706 | +0.4478 | +3.76% |
| 54 | ssm | 12.5712 | +0.6484 | +5.44% |
| 55 | full | 12.7208 | +0.7980 | +6.69% |
| 56 | ssm | 12.6619 | +0.7391 | +6.20% |
| 57 | ssm | 12.5468 | +0.6240 | +5.23% |
| 58 | ssm | 12.4854 | +0.5626 | +4.72% |
| 59 | full | 13.0300 | +1.1072 | +9.29% |
| 60 | ssm | 12.7413 | +0.8185 | +6.86% |
| 61 | ssm | 12.8848 | +0.9620 | +8.07% |
| 62 | ssm | 15.0030 | +3.0802 | +25.83% |
| 63 | full | 45.6666 | +33.7438 | +283.02% |

</details>

Top and bottom of the same ranking:

| Rank | Cheapest to remove | PPL@512 | Δ% | Costliest to remove | PPL@512 | Δ% |
| ---: | :----------------- | ------: | ---: | :------------------ | ------: | ---: |
| 1 | block 24 (ssm) | 10.3785 | −12.95% | block 0 (ssm) | 25740.2625 | +215791.09% |
| 2 | block 29 (ssm) | 10.3969 | −12.80% | block 63 (full) | 45.6666 | +283.02% |
| 3 | block 33 (ssm) | 10.4825 | −12.08% | block 62 (ssm) | 15.0030 | +25.83% |
| 4 | block 32 (ssm) | 10.7913 | −9.49% | block 23 (full) | 13.7575 | +15.39% |
| 5 | block 46 (ssm) | 10.8332 | −9.14% | block 59 (full) | 13.0300 | +9.29% |
| 6 | block 3 (full) | 11.0131 | −7.63% | block 20 (ssm) | 13.0011 | +9.04% |
| 7 | block 25 (ssm) | 11.0220 | −7.56% | block 61 (ssm) | 12.8848 | +8.07% |
| 8 | block 27 (full) | 11.0486 | −7.33% | – | – | – |
| 9 | block 21 (ssm) | 11.0571 | −7.26% | – | – | – |
| 10 | block 31 (full) | 11.0583 | −7.25% | – | – | – |
| 11 | block 14 (ssm) | 11.2219 | −5.88% | – | – | – |
| 12 | block 12 (ssm) | 11.3916 | −4.46% | – | – | – |

Reading:

- Layer 0 cannot be removed — PPL 25,740, the model is destroyed;
- The last two layers are near-fatal (63 → 45.67, 62 → 15.00);
- Every cheap layer sits in the middle: 24–35 is one contiguous redundant block, and 11 of the 12 globally cheapest layers fall between 12 and 46 (the only exception is layer 3).

---

## 7. Deep Scan (22 Variants, Each One Built and Measured)

Not a sum of single-layer deltas: every tier was actually built and measured. `paired Δ%` is relative to the baseline (11.9228 at 512, 12.7244 at 2048); negative is better.

<details>
<summary>Expand all 22 variants</summary>

| Removed | Left | Variant (blocks removed) | Strategy | Size GiB | PPL@512 | paired Δ%±SE | PPL@2048 | paired Δ%±SE |
| ---: | ---: | :------------- | :--- | -------: | ------: | ---------: | -------: | ---------: |
| 8 | 56 | `bonsai2like`: 9, 10, 15, 16, 17, 28, 29, 31 | Bonsai 2 24B pattern | 4.95 | 10.9322 | -11.59±0.96 | 10.1151 | -15.45±2.07 |
| 8 | 56 | `ssm08`: 14, 21, 24, 25, 29, 32, 33, 46 | linear-only greedy | 4.94 | 11.3225 | -6.79±0.68 | — | — |
| 8 | 56 | `all08`: 3, 24, 25, 27, 29, 32, 33, 46 | mixed greedy | 4.95 | 11.6083 | -4.35±0.55 | — | — |
| 8 | 56 | `cyc_c6c7`: 24, 25, 26, 27, 28, 29, 30, 31 | whole-cycle block | 4.95 | 11.1149 | -10.30±1.07 | 10.3960 | -13.25±2.21 |
| 9 | 55 | `b2_10`: 9, 10, 15, 16, 17, 28, 29, 30, 31 | Bonsai 2 24B pattern + 1 | 4.87 | 11.0139 | -10.88±1.02 | 10.2353 | -13.96±2.27 |
| 10 | 54 | `b2_12`: 9, 10, 15, 16, 17, 28, 29, 30, 31, 32 | Bonsai 2 24B pattern + 2 | 4.79 | 11.3753 | -7.68±1.02 | 10.5601 | -11.24±2.27 |
| 12 | 52 | `b2_14`: 9, 10, 14, 15, 16, 17, 28, 29, 30, 31, 32, 33 | Bonsai 2 24B pattern + 4 | 4.63 | 11.7378 | -4.78±1.32 | 11.2273 | -5.89±2.16 |
| 12 | 52 | `ssm12`: 1, 10, 12, 14, 21, 24, 25, 29, 30, 32, 33, 46 | linear-only greedy | 4.62 | 14.9008 | +22.98±1.58 | — | — |
| 12 | 52 | `all12`: 3, 12, 14, 21, 24, 25, 27, 29, 31, 32, 33, 46 | mixed greedy | 4.63 | 12.9872 | +6.61±0.79 | — | — |
| 12 | 52 | `cyc_c6c7c8`: 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35 | whole-cycle block | 4.63 | 12.3383 | +0.01±1.32 | — | — |
| 14 | 50 | `b2_16`: 9, 10, 14, 15, 16, 17, 21, 24, 28, 29, 30, 31, 32, 33 | Bonsai 2 24B pattern + 6 | 4.47 | 12.9561 | +5.62±1.22 | 11.9747 | +0.46±2.20 |
| 16 | 48 | `ssm16`: 1, 10, 12, 14, 21, 24, 25, 28, 29, 30, 32, 33, 42, 45, 46, 48 | linear-only greedy | 4.30 | 17.5583 | +46.73±1.86 | — | — |
| 16 | 48 | `all16`: 1, 3, 10, 12, 14, 21, 24, 25, 27, 29, 30, 31, 32, 33, 45, 46 | mixed greedy | 4.31 | 20.4330 | +63.86±3.05 | — | — |
| 16 | 48 | `cyc_c6c7c8_c11`: 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 44, 45, 46, 47 | whole-cycle block | 4.32 | 15.1411 | +25.74±1.03 | — | — |
| 16 | 48 | `cyc_c6c7c8_c3`: 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35 | whole-cycle block | 4.32 | 13.6759 | +12.02±1.28 | — | — |
| 20 | 44 | `b2_20`: 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 21, 24, 25, 28, 29, 30, 31, 32, 33, 46 | Bonsai 2 24B pattern + 12 | 3.99 | 20.4021 | +61.02±3.60 | — | — |
| 20 | 44 | `ssm20`: 1, 5, 9, 10, 12, 13, 14, 16, 21, 24, 25, 28, 29, 30, 32, 33, 42, 45, 46, 48 | linear-only greedy | 3.98 | 50.7934 | +248.11±9.17 | — | — |
| 20 | 44 | `all20`: 1, 3, 10, 12, 14, 16, 21, 24, 25, 27, 28, 29, 30, 31, 32, 33, 42, 45, 46, 48 | mixed greedy | 3.99 | 24.9598 | +103.39±2.90 | — | — |
| 20 | 44 | `cyc_c6c7c8_c3_c11`: 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 44, 45, 46, 47 | whole-cycle block | 4.00 | 18.0513 | +50.10±1.24 | — | — |
| 24 | 40 | `ssm24`: 1, 5, 9, 10, 12, 13, 14, 16, 21, 24, 25, 26, 28, 29, 30, 32, 33, 34, 40, 42, 45, 46, 48, 49 | linear-only greedy | 3.66 | 82.4429 | +619.54±2.38 | — | — |
| 24 | 40 | `all24`: 1, 3, 5, 9, 10, 12, 13, 14, 16, 21, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 42, 45, 46, 48 | mixed greedy | 3.67 | 85.4665 | +487.91±6.47 | — | — |
| 24 | 40 | `cyc_c6c7c8_c3_c11_c12`: 12, 13, 14, 15, 24, 25, 26, 27, 28, 29, 30, 31, 32, 33, 34, 35, 44, 45, 46, 47, 48, 49, 50, 51 | whole-cycle block | 3.69 | 32.9783 | +196.65±1.95 | — | — |

</details>

Three conclusions:

1. The Bonsai 2 24B pattern (8 layers): 8 removed → 10.9322, 9 → 11.0139, 10 → 11.3753, 12 → 11.7378, 14 → 12.9561, 20 → 20.4021. The knee is between 12 and 14.
2. Whole-cycle removal (dropping a full period of 4 layers at a time, keeping attention phase aligned): 8 layers 11.1149, 12 layers 12.3383 (paired Δ +0.01%, essentially flat), and beyond that it breaks — the cycle boundary is load-bearing.
3. Depth is not the only variable; placement is. At 14 removed: Bonsai 2 pattern 12.9561, linear-only 17.5583, mixed greedy 20.4330. An order of magnitude apart, entirely in where the money is spent.

Why not "the 8 cheapest layers": the cheapest 8 are `24, 29, 33, 32, 46, 3, 25, 27`, and that set measures 11.6083 (`all08`) / 11.3225 (`ssm08`) — clearly worse than the Bonsai 2 pattern (10.9322). Single-layer costs are not additive; adjacent layers are coupled.

---

## 8. Long-Context Recheck (`-c 2048`)

| Model | 512 | 1024 | 1536 | 2048 | Final |
| :--- | --: | ---: | ---: | ---: | ---: |
| 27B baseline (64 layers) | 9.6093 | 11.1805 | 11.8123 | 12.7244 | 12.7244 |
| 24B (56 layers) | 8.2773 | 9.7188 | 10.1406 | 10.1151 | 10.1151 |
| 22B (52 layers) | 9.1880 | 10.8157 | 11.3550 | 11.2273 | 11.2273 |

The conclusion holds: 24B's advantage grows with context (−15.45%), 22B stays negative (−5.89%). `b2_16` (14 removed) is already at zero at 2048 (+0.46%), consistent with 512 (+5.62%) in pointing at "14 layers is where payment starts".

---

## 9. Where the Free Zone Ends

| Removed | 512 paired Δ | 2048 paired Δ | Verdict |
| ---: | ---: | ---: | :--- |
| 8 | −11.59% | −15.45% | free, with headroom |
| 9 | −10.88% | −13.96% | free |
| 10 | −7.68% | −11.24% | free |
| 12 | −4.78% | −5.89% | end of the free zone |
| 14 | +5.62% | +0.46% | paying |
| 20 | +61.02% | — | collapse |

Selection logic: 24B for approval ratings, 22B for the boundary. Both are offered so buyers can pick by VRAM and accuracy needs rather than betting on one point.

Protocol warning: every verdict above is PPL-based. After downstream testing (see §12, §12.1) the table has to be read under two protocols — PPL is safe to 12 removed layers, capability only to 8.

That "8" is not a conservative guess, it has a knee: §20 adds two blocks at the same scatter family (54 layers) and MMLU immediately drops 7.20 pp, while going from 10 to 12 removed costs only 1.20 pp. The 8→10 step is the steepest part of the curve; 24B sits right on that knee, and everything below is depreciation, not a free lunch.

---

## 10. LoRA Remapping and the Vision Module

### LoRA: no recomputation, but strength must be compensated

The original adapter (AtomicChat, Apache-2.0) is a rank-1 residual projection over 64 layers × 2 sites = 128 sites. Remapping rule: drop the sites of removed layers, renumber survivors → 112 sites for 24B, 104 for 22B.

Why no recomputation is needed: each site's A matrix is derived from that layer's own folded weights, and pruning is pure byte relocation — the surviving weights are identical bit for bit, so the surviving A/B still point exactly where they did.

~~The cost is that strength decays linearly with site count, so to match an upstream strength of 1.25: 1.43 for 24B, 1.54 for 22B.~~ (Withdrawn, v5.2.) Each surviving site still has to remove its own projection, whose length is set by that layer's weights and does not grow when neighbours are deleted; 128 → 112 reduces coverage, not dose. The measured per-site λ = ‖a‖/‖bᵀW‖ has a median of 1.022 with 98% inside 1 ± 0.1, so the `a` in the file is already calibrated for "scale 1.0 removes exactly one projection", and upstream's 1.25 is a deliberate overshoot. **The correct operating point is 1.25 for 24B (not 1.43) and 1.25 for 22B (not 1.54).** Derivation and measurements: §30.

~~Refusal behaviour was not tested and is not going to be.~~ (Updated, v5.2.) It was tested this round, but not with prompts that can measure it: across the same 144 adversarial turns, refusals are 0 for bare v1, 1.43 and 1.25 alike — the seed set has no discrimination on refusal, so it can only show that 1.25 introduces no refusal regression, not that abliteration still works on the pruned build (that needs upstream's 24 prompts). Upstream's 24/24 → 0/24 on the 27B still cannot be extrapolated to 112 / 104 sites, so the release keeps only the probe protocol and no extrapolated numbers. See §30.5, §30.8.

### Vision tower: generic, not derived

Both mmproj files are CLIP architectures: 334 tensors, all vision blocks plus a projector, with no language decoding layers inside — nothing to prune. The only interface projects vision features into text embedding space with width 5120, exactly the language model's `embedding_length`, independent of language-stack depth.

So the 27B mmproj works directly for 24B / 22B; a "24B-specific vision module" neither exists nor is needed.

The evidence boundary has to be stated too: testing covered the 56-layer and 52-layer depths (24B with Q8_0, 22B with BF16), but one projector per depth — not the full four-cell matrix.

---

## 11. Distribution Fidelity: KL Divergence and Token Agreement

PPL only says "how confused on average", not "where it differs from the teacher". This section measures the distribution distance directly.

Method: the fork's two-pass flow, so both models never need to be resident (8 GB cannot hold them).

- The teacher runs `--save-all-logits` once, writing log-probs at every scored position as uint16 fixed point (vocab 248,320, with scale/offset): 966 MB for the 512 window, 2.03 GB for 2048.
- The student then runs `--kl-divergence --kl-divergence-base <teacher file>` to compute KL per position.
- Direction is KL(teacher‖student), weighted by the teacher distribution; `Same top p` is the argmax-token agreement rate.
- Scoring covers only the second half of each chunk (`n_ctx/2 … n_ctx-1`): 255 positions/chunk × 8 = 2,040 tokens at 512; 1,023 × 4 = 4,092 tokens at 2048.

Corpus caveat: the original `wiki.test.raw` was lost locally and rebuilt from the HF `Salesforce/wikitext` parquet (1,292,013 B / 4,358 lines vs the official 1,290,590 B). All three models ran the same corpus and the same tokens, so cross-model comparison is strictly valid; absolute PPL changed (27B 12.1476, 24B 11.2064, 22B 11.9528 at 512), so numbers in this section are not mixed with the 11.9228 family in §1/§7/§8.

| Window | Model | PPL | KLD (27B‖model) | top-1 agreement | median KLD |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 512×8 | 27B (self, control) | 12.1476 | −0.000000 | 99.951% | −0.000000 |
| 512×8 | 24B | 11.2064 | 0.2545 ± 0.0099 | 78.53 ± 0.91% | 0.1251 |
| 512×8 | 22B | 11.9528 | 0.3597 ± 0.0117 | 74.27 ± 0.97% | 0.1948 |
| 2048×4 | 27B (teacher) | 12.1673 | — | — | — |
| 2048×4 | 24B | 10.2600 | 0.4412 ± 0.0129 | 75.68 ± 0.67% | 0.2003 |
| 2048×4 | 22B | 11.4802 | 0.5442 ± 0.0138 | 72.17 ± 0.70% | 0.2752 |

KLD quantiles (512 window):

| Quantile | 24B | 22B |
| :--- | ---: | ---: |
| 99.9% | 4.5725 | 4.4485 |
| 99.0% | 2.0499 | 2.6863 |
| 95.0% | 0.9020 | 1.2741 |
| median | 0.1251 | 0.1948 |
| 1.0% | 0.0003 | 0.0004 |
| max | 6.5824 | 6.1414 |

Δp (student probability − teacher probability): 24B mean −2.05%, median −0.08%, RMS 11.78%; 22B mean −3.12%, median −0.13%, RMS 13.97%.

Three readings:

1. The control proves the pipeline is clean: 27B against itself gives KLD = −0.000000 and 99.951% agreement; the residual 0.049% (1 position out of 2,040) comes from uint16 quantisation on disk and is the methodological floor.
2. The pruned models have lower PPL but clearly non-zero KLD: the distribution is "median almost untouched, deep tail" — on the vast majority of tokens the two models barely differ, and the disagreement is concentrated in a few positions. That is exactly where the PPL cancellation happens.
3. 22B's cost is stable and measurable: versus 24B, KLD is 41% higher (512) / 23% (2048) and agreement 4.3 / 3.5 pp lower; both degrade further with longer context, and the error accumulates.

---

## 12. Downstream Capability: HellaSwag 400 and MMLU 500

> **v4 notice**: the MMLU column here uses the old protocol (self-built binary task file) and its absolute values are withdrawn — see §23 for why and for the re-measurement. HellaSwag is unaffected. Revised readings are in 12.1 at the end of this section; the paired tests, power analysis and the qualitative "knowledge vs fluency" conclusion still stand, but any sentence quoting MMLU **magnitudes** (3.60 pp / 12.00 pp / 32.5% power) must be read from 12.1 instead.

Protocol: both benchmarks use the fork's built-in evaluator with identical question files across all three models, so per-question paired tests are possible.

- HellaSwag: `--hellaswag --hellaswag-tasks 400`, full val set (10,042 questions). The sampling seed is hard-coded (`std::mt19937 rng(1)`), so all three tiers get the same 400 questions in the same order. Metric: `acc_norm`.
- MMLU: `--multiple-choice` needs a self-built binary task file. Source HF `cais/mmlu` `all/test` (14,042 questions / 57 subjects), shuffled with `random.Random(42)`, first 500 taken; answer distribution A/B/C/D = 110/134/118/138. Prompt is question + `A./B./C./D.` options + `Answer:`; the four single-token letters are compared by length-normalised log-likelihood and the max wins. Zero-shot, no few-shot exemplars.
- Parameters: `-c 1024 -ngl 99 -fa on -t 6`; per-model time roughly 280–300 s for HellaSwag, 195–236 s for MMLU.

| Benchmark | 27B | 24B | 22B |
| :--- | ---: | ---: | ---: |
| HellaSwag 400, correct | 303/400 | 284/400 | 265/400 |
| Accuracy [95% CI] | 75.75% [71.32, 79.69] | 71.00% [66.37, 75.23] | 66.25% [61.48, 70.71] |
| Δ vs teacher / retained | — | −4.75 pp / 93.7% | −9.50 pp / 87.5% |
| MMLU 500, correct (old protocol) | 357/500 | 339/500 | 297/500 |
| Accuracy [95% CI] (old protocol) | 71.40% [67.29, 75.19] | 67.80% [63.58, 71.75] | 59.40% [55.04, 63.62] |
| Δ vs teacher / retained (old protocol) | — | −3.60 pp / 95.0% | −12.00 pp / 83.2% |

Paired tests (McNemar with continuity correction; "only A correct" means questions A got right and B got wrong):

| Comparison | HellaSwag agreement | only-A correct | χ² | p |
| :--- | ---: | ---: | ---: | ---: |
| 27B vs 24B | 94.2% | 21 : 2 | 14.09 | 1.8 × 10⁻⁴ |
| 24B vs 22B | 94.8% | 20 : 1 | 15.43 | 8.6 × 10⁻⁵ |
| 27B vs 22B | 89.5% | 40 : 2 | 32.60 | 1.1 × 10⁻⁸ |

| Comparison | MMLU agreement | only-A correct | χ² | p |
| :--- | ---: | ---: | ---: | ---: |
| 27B vs 24B | 75.6% | 70 : 52 | 2.37 | 0.124 (not significant) |
| 24B vs 22B | 79.6% | 72 : 30 | 16.48 | 4.9 × 10⁻⁵ |
| 27B vs 22B | 69.6% | 106 : 46 | 22.90 | 1.7 × 10⁻⁶ |

Holm correction over the six comparisons (family α = 0.05):

| Comparison | Benchmark | only-A correct | raw p | Holm p | Verdict |
| :--- | :--- | ---: | ---: | ---: | :--- |
| 27B vs 24B | HellaSwag 400 | 21 : 2 | 1.7e-4 | 3.5e-4 | significant |
| 27B vs 24B | MMLU 500 | 70 : 52 | 0.124 | 0.124 | not significant |
| 24B vs 22B | HellaSwag 400 | 20 : 1 | 8.6e-5 | 2.6e-4 | significant |
| 24B vs 22B | MMLU 500 | 72 : 30 | 4.9e-5 | 2.0e-4 | significant |
| 27B vs 22B | HellaSwag 400 | 40 : 2 | 1.1e-8 | 6.8e-8 | significant |
| 27B vs 22B | MMLU 500 | 106 : 46 | 1.7e-6 | 8.5e-6 | significant |

Five of six survive Holm; the one that does not is exactly 27B vs 24B on MMLU under the old protocol — which should not have been read as a verdict anyway.

Small-cell note: with only 2 or 1 discordant cells the asymptotic χ² is conservative. Exact binomial tests give HellaSwag 27v24 p = 6.6 × 10⁻⁵, 24v22 p = 2.1 × 10⁻⁵, 27v22 p = 4.1 × 10⁻¹⁰. The card lists both; the conclusion only gets stronger.

A difference in precision, not two fates: the HellaSwag delta SE is 1.20 pp and the MMLU delta SE is 2.21 pp, a factor of 1.84. So 4.75 pp is 4σ on HellaSwag while 3.6 pp is only 1.6σ on MMLU — not "reasoning lost, knowledge intact", but one dataset giving two different resolutions.

Five readings (as written under the old protocol):

1. 24B's knowledge side: no significant degradation measured — which is not the same as free. MMLU −3.60 pp, p = 0.124, agreement 75.6% (70 : 52). How blunt that test is must be stated in the same breath: at that discordance rate, n = 500 has only ~32.5% power against a true 3.6 pp loss, the minimum detectable difference at 80% power is 6.19 pp (6.4 pp with continuity correction), and the 95% CI of the delta is [−0.73, +7.93] pp — the data are equally compatible with an 8-point drop. So the writable claim is "not significant on MMLU", not "knowledge for free"; settling this tier needs the full 14,042-question test set, which brings the detection floor to about 1.2 pp. On HellaSwag power is 99.7% with MDE ≈ 3.36 pp, so −4.75 pp is a hard result and should be read as one. Knowledge-retrieval uses (RAG, QA, structured extraction) can still take this tier, but they have to carry that caveat.
2. 22B spends its budget on knowledge, not syntax. MMLU −12.0 pp (83% retained) against HellaSwag −9.5 pp (87.5%). Going from 56 to 52 layers, the model loses memory before it loses fluency. Both deltas are far beyond the 6.19 pp floor, so 22B's conclusion is not power-limited.
3. The free zone has to be stated per protocol: PPL to 12 layers (§9), capability to 8. The two do not conflict; they measure different things, and both "free" claims only mean "no cost detected", not "no cost exists".
4. PPL cannot vouch for capability. 24B's PPL is 11.6% below the teacher while MMLU is 3.6 pp lower and one in five greedy tokens differs from the teacher.
5. Only 2 of the 22 variants have downstream data. Apart from `bonsai2like` (24B) and `b2_14` (22B), the other twenty have PPL only; the significance here is a statement about those two points and cannot be generalised to the whole §7 table.

### 12.1 v4 revision: re-reading MMLU under the new protocol

Re-measured on the same 500 questions with the server-side scorer (§23):

| Benchmark | 27B | 24B | 22B |
| :--- | ---: | ---: | ---: |
| MMLU 500, correct | 390/500 | 339/500 | 284/500 |
| Accuracy | **78.00%** | **67.80%** | **56.80%** |
| Δ vs teacher / retained | — | **−10.20 pp / 86.9%** | −21.20 pp / 72.8% |
| Paired test, 27B vs this tier | — | 76 : 25, p = 6.5 × 10⁻⁷ | — |

Three readings change accordingly:

1. 24B's knowledge cost moves from "not measurable" to "measurable and significant". The old −3.60 pp (p = 0.124) now reads as an artefact of the protocol bug: under the new protocol 24B loses 10.20 pp, paired 76 : 25, p = 6.5 × 10⁻⁷. "Not significant on MMLU" no longer holds anywhere in this report, and 24B is no longer "knowledge for free". §1 conclusions 2 and 3 and the wording in §13 have been updated.
2. The shape "knowledge drops, fluency does not" is unchanged and clearer. HellaSwag loses 4.75 pp (93.7% retained), MMLU loses 10.20 pp (86.9%), a ratio of 2.1 : 1; under the old protocol the ratio was 3.3 : 1 because the denominator was compressed. Same direction.
3. The comparability boundary has to be explicit. 24B is identical question by question across the two protocols (339), 27B and 22B are not. So **cross-protocol comparison is only valid for "delta relative to 24B"**; old absolutes such as 71.40% or 59.40% may not be placed next to the new numbers. The 58.20% / 60.60% in §19 / §20 are old-protocol values; this document keeps their "relative to 24B" meaning and drops their absolutes.

---

## 13. Why No White-Box Recovery / No Training

GPTQ/Marlin-style per-layer white-box recovery (least squares against a full-precision teacher, changing only the quantisation grid) is not applicable here: PTQ1_0's ternaries come out of joint optimisation plus a Hadamard rotation, so per-layer least squares has no closed form; and this machine cannot hold a bf16 teacher alongside 8 GB of VRAM.

So no recovery training this round, on two grounds: no trainable weights (GGUF only, PTQ1_0 has no backward path), and not enough compute (8 GB 4060).

One argument had to be retracted — the third one offered earlier, "24B's PPL is already below the teacher, so this is de-duplication rather than damage". After downstream testing it does not hold: PPL is indeed lower, but capability is genuinely damaged (HellaSwag −4.75 pp, MMLU −10.20 pp under the v4 protocol) and KLD is clearly non-zero. A PPL advantage cannot be used as evidence of "no damage".

The conclusion stands; only the first two grounds remain. 22B's 21.2 pp MMLU gap is precisely the argument *for* recovery training — this generation simply cannot obtain bf16 source weights.

---

## 14. What Was Not Tested, and the Risks

Final position for this round: none of the following will be measured, and the release states "not tested / not claimed" rather than leaving placeholders. One rule — if it cannot be measured, say so; a blank in a release document costs more credibility than a missing data point.

- Downstream coverage is thin, and thinner than it looks. HellaSwag 400 and MMLU 500 were added (zero-shot, letter scoring; absolutes are not comparable to 5-shot leaderboards), but code, tool calling, instruction following, long-context retrieval and refusal behaviour are all untested. Only 4 of the 22 scanned variants have downstream data (24B, 22B, `cyc_c6c7`, `b2_12`); the other 18 have PPL only, and their ordering must not be read as a capability ordering. The τ²-Bench / SWE-bench numbers on the PrismML card belong to the 64-layer teacher and do not extrapolate; degradation on such tasks should be assumed larger than the PPL and MMLU gaps suggest.
- Refusal behaviour: untested, deliberately. The abliterated adapter ships, but the pruned models' refusal rate and harmful-output rate are unknown; the upstream 27B's 24/24 → 0/24 does not extrapolate (site count dropped from 128 to 112/104, and measured effects at the same scale differ per tier). The card carries a 50-question probe protocol for third-party reproduction, with no numbers.
- Single sampling. The 95% CIs at 400 / 500 questions are on the order of ±4 pp, and the significant/not-significant statements in §12 are paired-test conclusions, not replication conclusions.
- One English corpus, two context lengths. wikitext-2 is small and homogeneous: fine for language modelling, not for long-range behaviour.
- Sampling correlation: tested once, verdict negative. `cyc_c6c7` (whole-cycle 24–31) shows −10.30% at 512 and −13.25% at 2048, looking level with the Bonsai 2 pattern, but downstream it lands at MMLU 58.20% / HellaSwag 67.25% and is dominated by 22B (§19). Rank correlation was n=3, ρ=−0.50, p≈0.67 and should never have been used for selection; that question now has a measured answer.
- PTQ1_0 is the only packing; no PQ2_0 / Q2_0 / MLX builds. Only a collaboration entry point on the MLX side, no promises.
- 22B is a boundary point with no headroom; when in doubt take 24B.
- Any further edit of these GGUFs must preserve `qwen35.attention.recurrent_layers`, or the types shift and the output turns to garbage (§3.1).

---

## 15. File List and Hashes

| File | Size | SHA-256 |
| :--- | ---: | :------ |
| `Ternary-Bonsai-2.5-24B-PTQ1_0.gguf` | 4.95 GiB (5,315,520,288 bytes) | `8b722d91e5c9a4b081811b2aa80955b904a41acf2c22f279b6864ff1f66cc1ce` |
| `Ternary-Bonsai-2.5-54L-b2_12-PTQ1_0.gguf` (data point, unreleased) | 4.79 GiB (5,143,730,240 bytes) | `6e9085723dcb7c9ff04d097b9820a7839b48ce13bf571d3a2ed1bd083472ce3f` |
| `Ternary-Bonsai-2.5-24B-Uncensored-LoRA.gguf` | 7.23 MiB | `25eb0bd61b81389f9f427f6782e9d350b6437ac25b27a0449ab662774d8b48ff` |
| `Ternary-Bonsai-2.5-Terse-Uncensored-LoRA.gguf` | 7.23 MiB | `8a8632ee4e528653ec2c438ad41fdec3345a6b9701e87d8143064c426fbbec1f` |
| `Ternary-Bonsai-2.5-Flat-Uncensored-LoRA.gguf` | 7.23 MiB | `35e9efbeb6b94f1d98c8f37be43d24a4a3a5c0d1783fac612066980116f85a2e` |

SHA-256 values were recomputed after moving and match the build-time values (PPL reproduction also matches, so the move was lossless).

Deleted failed cases (SHA-256 kept for verification; not rebuilt, not released): 22B (52 layers, 4.63 GiB) `4005e5ac5a25684d836870be9dae70dd02e4a00c5ec07b47caf5161847714c5c` and its LoRA `1c755c03fc8837c3e6ddaa4e81362d02ffc5ed5c39505b78c1822d5f24c64103` (budget overrun, §22); `cyc_c6c7` (§19.1); `p52_v1z4`, `p55_v1plus46`, `m1p_v1z4x2`, `b2_14_rebuild` (§22); `cand_c1..c6`, `cand_n1..n8` (§21); and 63L / 60L-C from §29. What remains in `Bonsai\`: the teacher, the three released builds, `54L-b2_12`, and four LoRA adapters.

---

## 16. Reproduction Steps

```text
1) Environment: PrismML llama.cpp fork, CUDA build; gguf-py on PYTHONPATH

2) Corpus: wikitext-2-raw-v1 test → wiki.test.raw

3) Baseline: llama-perplexity -m 27B.gguf -c 512 --chunks 8 -ngl 99 -t 6 -fa on   → 11.9228

4) Single-layer scan: build a file per --drop N and run the same PPL protocol → layer_ablation.csv

5) Deep scan: build 22 variants by strategy → explore_results.json (512) / explore_ctx2048.json (2048)

6) Finalise: 24B drops [9,10,15,16,17,28,29,31]; 22B drops [9,10,14,15,16,17,28,29,30,31,32,33]

   When writing: renumber + block_count + rebuild prism.hadamard.weight_names + explicit recurrent_layers

7) Acceptance: PPL reproduction, deterministic generation, llama-bench, mtmd vision, LoRA site hits

8) Distribution fidelity: teacher dumps log-probs (--save-all-logits) → each tier --kl-divergence --kl-divergence-base

   Note: the rebuilt corpus changes the protocol (27B 12.1476); KLD numbers are not mixed with steps 3–5

9) Downstream: --hellaswag --hellaswag-tasks 400 (seed hard-coded, same questions for all tiers)

   MMLU: 500 fixed questions from cais/mmlu test. v4 uses mmlu_score.py against /completion logprobs (§23);
   the old route was a self-built binary task file + --multiple-choice, which this fork truncates at 0x1A/CRLF
   when reading in Windows text mode and which has therefore been withdrawn.

10) Release: model cards (HF English 24B/22B, ModelScope Chinese 24B/22B), test-data blocks rewritten from §11/§12
```

---

## 17. Legal and Licensing

- The base model inherits Prism ML's Apache-2.0; §4(b) requires modified files to carry prominent notices, NOTICE travels with the files, §6 grants no trademark rights → explicitly state this is not an official Prism ML release and implies no endorsement.
- The LoRA upstream is AtomicChat, Apache-2.0 confirmed and redistributable; attribution must be kept, modifications declared, and the licence binds the version taken.
- The abliterated variants carry additional jurisdictional risk (EU AI Act duties, UK/US content rules, Chinese generative-AI regulations), platform AUPs, and the compliance question of "serving it makes you a provider". This paragraph is not legal advice.
- Ship a `NOTICE.txt` at the repository root next to `LICENSE`.

---

## 18. Revision History and Self-Correction

### 18.1 An Argument That Got Overturned

See §13. "24B's PPL is already below the teacher, so this is de-duplication rather than damage" was used to justify skipping recovery training. Downstream testing forced it to be struck: PPL is indeed lower, but capability is damaged and KLD is clearly non-zero. The conclusion stands; the reason has to change — no training because there are no trainable weights and not enough compute, not because the model is already better than the teacher.

The same failure appears once more: v1 read the PPL drop as "capability preserved", v2 withdrew that, v3 stated plainly that it is a log-likelihood and unrelated to capability.

### 18.2 A Standing Rule on Tone

All cards follow one rule: numbers only where something was measured. v2 replaced "PPL below the teacher" with retention rates; v3 demoted three places that read as measured but were not — the VRAM/length section became a declaration with no numbers, the refusal probe kept only its protocol, and the vision tower was labelled as one run per depth rather than a matrix.

### 18.3 What Was Explicitly Not Done This Round

1. No VRAM five-row matrix (5 rows × nvidia-smi peak + tg128). Cards declare nothing; the report follows.
2. No 50-question refusal probe. Protocol ships for third parties, no numbers.
3. ~~No downstream for `cyc_c6c7`.~~ Done, verdict negative: MMLU 58.20%, HellaSwag 67.25%, dominated by 22B. See §19; the item moves from "not doing" to "done, no need to repeat".
4. No three figures.
5. No vision matrix beyond 22B; vision is stated as two depths, one run each, plus a structural argument.

### 18.4 v3.2 Addendum

Two previously "explicitly not done" experiments were run, both at the selection-strategy level: whole-cycle removal of 24–31 (§19) and two more blocks on top of 24B to 54 layers (§20). Neither is a new tier — the first was discarded and its file deleted, the second is kept as a data point and not released. Their function is to turn "the budget stops at 8 layers" from an observation into a conclusion with a knee.

Three corrections in the same pass: §14 "22 variants, only 2 with downstream" → 4; §14 "`cyc_c6c7` has no downstream, no capability conclusion" → "measured, negative"; §18.3 item 3 struck.

### 18.5 v4 Addendum (2026-12-03)

Three things changed, and one of them invalidates earlier numbers rather than adding to them:

1. **The MMLU protocol was rebuilt** (§23). The old binary task file was gone and the fork truncates it in Windows text mode, so MMLU now runs entirely server-side via `/completion` logprobs. Re-measuring the three known points reproduces 24B exactly (339) but moves 27B by +33 questions (71.40% → 78.00%) and 22B by −13 (59.40% → 56.80%). Old MMLU absolutes are therefore withdrawn; only deltas relative to 24B survive.
2. **The knowledge-side cost of 24B is now measurable** — 10.20 pp, p = 6.5 × 10⁻⁷. Conclusions 2 and 3 in §1, the readings in §12, and the wording in §13 were revised accordingly. This is not a new experiment overturning an old one; it is a measurement bug being fixed, and it makes the product claim weaker, not stronger.
3. **The 8-layer and 52-layer questions are now closed** (§21, §22). Fourteen candidates at the 8-layer budget produced no improvement, and relocating four layers out of Z3 at 52 layers recovered 2.6 pp of an 8.4 pp gap. The budget is formally locked at 8 layers / 56 layers.

---

## 19. Whole-Cycle Layer Selection, Measured: `cyc_c6c7` (24–31 removed, discarded)

In the §9 deep scan `cyc_c6c7` measured −10.30% / −13.25% at 512 / 2048, level with the Bonsai 2 8-layer pattern, but only PPL was available. This round adds the full downstream set on the same corpus; the verdict is negative.

### 19.1 Structure

| Item | 24B (Bonsai 2 pattern) | 24B v2 (`cyc_c6c7`) |
| :--- | ---: | ---: |
| Removed blocks | 9, 10, 15, 16, 17, 28, 29, 31 | 24, 25, 26, 27, 28, 29, 30, 31 |
| Layers | 56 | 56 |
| Tensors | 745 | 745 |
| linear / full attention | 42 / 14 | 42 / 14 |
| File size | 5,315,520,288 B | 5,315,520,288 B |
| SHA-256 | `8b722d91…f66cc1ce` | `27aa6af1…e1426000` |

The two files are byte-identical in size (both drop 6 SSM + 2 full-attention layers) but differ in content — so identity can only be checked by SHA-256, never by size. Which also shows that "same size" says nothing about "same cost".

### 19.2 Numbers

| Metric | 27B | 24B | 24B v2 | 22B |
| :--- | ---: | ---: | ---: | ---: |
| PPL@512×8 | 12.1408 | 11.2064 | 11.3186 (+1.00%) | 11.9528 |
| PPL@2048×4 | — | 10.2600 | 10.5470 (+2.80%) | 11.4802 |
| KLD@512 | −0.000000 | 0.2545 | 0.3081 ± 0.0104 | 0.3597 |
| top-1 agreement | 99.951% | 78.53% | 75.49% | 74.27% |
| HellaSwag 400 | 75.75% | 71.00% (284/400) | 67.25% (269/400) | 66.25% |
| MMLU 500 (old protocol) | 71.40% | 67.80% (339/500) | 58.20% (291/500) | 59.40% |
| pp512 / tg128 | — | 405.5 / 27.33 | 453.0 / 29.26 | — |

The teacher row uses this batch's 12.1408 (§11 uses an earlier teacher run, 12.1476, on the same rebuilt corpus; 0.05% apart, affecting no comparison or percentage).

Unpaired tests (v1's per-question log is lost, so this is conservative, SE roughly double the paired one): MMLU delta −9.60 pp, SE 3.04 pp, z = 3.16, p = 0.0016; HellaSwag delta −3.75 pp, SE 3.26 pp, z = 1.15, p = 0.25 (not significant); MMLU 22B vs v2 +1.20 pp, p = 0.70 (not significant); KLD delta +0.0536, z = 3.72, p = 0.0002.

### 19.3 Reading

PPL hides the loss again, and more thoroughly than in the 24B case: PPL is only 1.00% higher, so judged on perplexity alone this build would pass as "equivalent to 24B" — while MMLU is down 9.60 pp, KLD up 21% and agreement down 3.0 pp.

The shape is identical to 22B's — fluency holds (HellaSwag only −3.75 pp, undetectable unpaired), memory does not (MMLU −9.60 pp). The plausible mechanism: 24–31 is a contiguous stretch acting as the "middle stack for knowledge access"; in single-layer ablation adjacent layers compensate each other, and when the whole stretch goes there is nothing left to compensate.

It is strictly dominated by 22B: MMLU 58.20% is 1.20 pp below the 52-layer 22B (59.40%) while costing 0.32 GiB more.

This is also the second counter-example to "single-layer costs are additive", opposite in direction to the one in §9: there, the 8 cheapest single layers together did worse than the Bonsai 2 pattern; here, a stretch where every layer is cheap collapses harder than removing four more layers. Both reduce to one sentence: single-layer ablation can shortlist suspects, but selection requires building whole files — neither addition nor interval inference works.

### 19.4 Disposition

Discarded: not released, not carded, not in the family table; the gguf has been deleted and the SHA-256 is preserved in §19.1 for future checks. Evaluation logs and teacher logits were removed with `Bonsai\kld` during final cleanup; all key numbers are captured in this section. Rebuild plus re-test is about 10 minutes per tier:

```bat
python gguf_prune.py Bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Bonsai\Ternary-Bonsai-2.5-24B-v2-PTQ1_0.gguf ^
  --drop 24,25,26,27,28,29,30,31 --name Ternary-Bonsai-2.5-24B-v2 --label 24B
```

Consequence for selection: this result demotes the entire "cycle boundary" family. `cyc_c6c7` was already its best row on PPL (the others are +0.01% / +12.02% / +50.10%, worse), and the best row has now been rejected downstream, so the family needs no further work. To beat the Bonsai 2 pattern at 8 layers, search "scatter + avoid contiguous stretches".

---

## 20. Deeper Scatter: `b2_12` (54 layers, 10 removed, data point only)

With whole-cycle selection rejected in §19, the scatter direction was pushed one step further: add just two blocks (30, 32) to the 24B eight and see how the cost behaves when the budget goes from 8 to 10. Both are SSM layers, so even the "did you touch full attention" variable is untouched.

### 20.1 Structure

| Tier | Removed blocks | Layers | Tensors | linear / full | Size |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 27B | — | 64 | 851 | 48 / 16 | 5.58 GiB |
| 24B | 9,10,15,16,17,28,29,31 | 56 | 745 | 42 / 14 | 4.95 GiB |
| `b2_12` | 9,10,15,16,17,28,29,**30**,31,**32** | 54 | 717 | 40 / 14 | 4.79 GiB |
| 22B | 9,10,14,15,16,17,28,29,30,31,32,33 | 52 | 693 | 38 / 14 | 4.63 GiB |

SHA-256 `6e9085723dcb7c9ff04d097b9820a7839b48ce13bf571d3a2ed1bd083472ce3f`, build about 20 seconds.

### 20.2 Numbers

| Metric | 27B | 24B | `b2_12` | 22B |
| :--- | ---: | ---: | ---: | ---: |
| PPL@512×8 | 12.1408 | 11.2064 | 11.6457 (+3.92%) | 11.9528 (−2.57% vs 54L) |
| PPL@2048×4 | — | 10.2600 | 10.7153 (+4.44%) | 11.4802 (−6.66% vs 54L) |
| KLD@512 | −0.000000 | 0.2545 | 0.303412 ± 0.010448 | 0.3597 |
| top-1 agreement | 99.951% | 78.53% | 75.735 ± 0.949% | 74.27% |
| HellaSwag 400 | 75.75% | 71.00% (284/400) | 69.25% (277/400) | 66.25% (265/400) |
| MMLU 500 (old protocol) | 71.40% | 67.80% (339/500) | 60.60% (303/500) | 59.40% (297/500) |
| pp512 / tg128 | — | 482.80 / 28.16 | 489.09 / 34.16 | — |

Unpaired tests: MMLU 24B − `b2_12` −7.20 pp, SE 3.02 pp, z = 2.38, p = 0.017 (significant); HellaSwag −1.75 pp, p = 0.59 (not significant); `b2_12` − 22B MMLU +1.20 pp (p = 0.70) and HellaSwag +3.00 pp (p = 0.36), neither significant; `b2_12` − `cyc` MMLU +2.40 pp (p = 0.44).

### 20.3 Reading

This time it is monotone, no collapse. The 8 / 10 / 12 removal tiers run 71.00 → 69.25 → 66.25 on HellaSwag, 67.80 → 60.60 → 59.40 on MMLU, 4.95 → 4.79 → 4.63 GiB, all three lines monotone. A completely different shape from the v2 in §19: that was a collapse at constant depth, this is normal depreciation from two more removals.

But the depreciation curve is steep, and 8→10 is its steepest part: two blocks cost 7.20 pp (significant), while 10→12 costs only 1.20 pp. 24B's eight layers already sit on the knee of that curve — add any block and you first fall a long way, then it flattens. This explains §9's "the 8 cheapest single layers together do worse than the Bonsai 2 pattern" and shows that 24B's set is locally optimal at that budget, not a starting point that can be extended by hand.

It is not dominated by 22B, but it has not staked out a position either: point estimates give MMLU +1.20 pp, HellaSwag +3.00 pp, PPL 2.6% / 6.7% lower — genuinely on the efficiency frontier, at the cost of 0.16 GiB. But both advantages are inside the noise, and with this data it cannot be declared stronger than 22B. To settle that 1.2 pp, MMLU would need 3,000+ questions.

PPL lies for the third time, and this time most convincingly: PPL only 3.9% higher, KLD only 19% higher, top-1 only 2.80 pp lower, all four inside "looks acceptable" — while MMLU is already 60.60%. Across the three tiers KLD is 0.2545 / 0.3034 / 0.3597 and MMLU 67.80 / 60.60 / 59.40: KLD moves with capability but is heavily compressed — a 0.05 KLD difference corresponds to a 7 pp MMLU difference. Hence the protocol: PPL/KLD to shortlist, task benchmarks to decide.

Throughput: back-to-back in the same batch (same machine, same session, `-r 3`) `b2_12` gives 489.09 / 34.16 against 24B's 482.80 / 28.16 — prefill essentially unchanged, decode 21% faster. As with §15, absolutes from different sessions must not be mixed.

### 20.4 Disposition

Not released separately, kept as a data point: the +1.20 / +3.00 pp over 22B are inside the noise while costing 0.16 GiB more, and it is clearly worse than 24B. It occupies no interval nobody else covers — take 24B for the best, 22B for the smallest.

The file is kept (see §15) but gets no LoRA: the 64-layer AtomicChat adapter is no longer local, and the 24B/22B adapters were remapped against their own removal tables, so a different table cannot reuse them; releasing this tier would require 54-layer site remapping and retraining. Evaluation logs as in §19.4, cleaned with `Bonsai\kld`; the data is all in §20.2.

Rebuild:

```bat
python gguf_prune.py Bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Bonsai\Ternary-Bonsai-2.5-54L-b2_12-PTQ1_0.gguf ^
  --drop 9,10,15,16,17,28,29,30,31,32 --name Ternary-Bonsai-2.5-54L-b2_12 --label 23B
```

The three strategies together: `bonsai2like` (8 scatter) works and is optimal; `cyc_c6c7` (8 contiguous) collapses at the same budget; `b2_12` (10 scatter) depreciates normally with exhausted marginal return. The removal budget is therefore fixed at 8 layers / 56 layers.

---

## 21. Eight-Layer Neighbourhood Search: 24B Is the Ceiling at This Budget (v4)

§20 turned "8 layers" from an observation into a conclusion with a knee, but left a more direct question open: **at the same 8-layer budget, would other layers be better?** Two rounds, 14 candidates, each one actually built and benchmarked.

### 21.1 Round one: select by PPL (6 candidates, HellaSwag 400)

A single-layer neighbourhood around 24B's eight, screened with PPL (no capability data existed yet):

| Candidate | Change vs 24B | PPL@512 | Δ vs 24B | HellaSwag 400 |
| :--- | :--- | ---: | ---: | ---: |
| 24B | — | 11.2064 | — | **71.00%** (284) |
| `c3` | 17 → 14 | 11.0821 | **−1.11%** | 69.00% (276) |
| `c5` | 28 → 34 | 11.3039 | +0.87% | 70.00% (280) |
| `c6` | 31 → 27 | 11.3102 | +0.93% | 69.75% (279) |
| `c2` | 17 → 21 | 11.3528 | +1.31% | 68.50% (274) |
| `c4` | 10,17 → 13,21 | 11.3582 | +1.35% | 70.00% (280) |
| `c1` | 17 → 34 | 11.4054 | +1.78% | 69.75% (279) |

The only candidate that beat 24B on PPL (`c3`) loses 2 pp of HellaSwag, while the worst on PPL (`c1`) loses only 1.25 pp. **PPL cannot rank capability at this depth.**

### 21.2 Round two: select by capability (8 candidates, HellaSwag 1204)

The 95% CI at 400 questions is ±4.5 pp, which cannot resolve a 1 pp difference; the second round uses 1204 questions (CI ±2.6 pp). Every candidate removes exactly **2 full-attention + 6 SSM** layers (isomorphic to 24B, 14 full-attention left), ruling out "more attention layers therefore stronger", and all keep layer 17.

| Candidate | Removed blocks | full | HS 1204 | vs 24B |
| :--- | :--- | :--- | ---: | ---: |
| 24B | 9,10,15,16,17,28,29,31 | 15,31 | **70.43%** (848) | — |
| `n2` | 9,10,15,16,17,28,31,**46** | 15,31 | 70.76% (852) | +0.33 pp (+4) |
| `n6` | 9,10,**11**,16,17,28,29,31 | **11**,31 | 70.35% (847) | −0.08 pp (−1) |
| `n1` | 9,10,15,16,17,29,31,**46** | 15,31 | 70.27% (846) | −0.17 pp (−2) |
| `n4` | 9,10,15,**17**,28,29,31,**46** | 15,31 | 70.27% (846) | −0.17 pp (−2) |
| `n5` | 9,10,**14**,15,17,28,29,31 | 15,31 | 70.02% (843) | −0.42 pp (−5) |
| `n8` | 9,10,15,16,17,28,29,**47** | 15,**47** | 69.52% (837) | −0.91 pp (−11) |
| `n3` | 9,10,15,16,17,**27**,28,29 | 15,**27** | 68.94% (830) | −1.50 pp (−18) |
| `n7` | 9,10,15,16,17,28,29,**43** | 15,**43** | 68.94% (830) | −1.50 pp (−18) |

Three conclusions:

1. **Nothing beats 24B.** The best, `n2`, wins 4 questions while the difference SE at 1204 questions is about 1.9 pp — a tie. All nine models sit inside 68.9–70.8%, and going to 2004 questions would only shrink the noise, not widen the gaps. No further questions were run.
2. **The one stable signal: full-attention layer 31 must not be moved.** Swapping it for 27, 43 or 47 costs −18 questions three times out of three, same direction, same magnitude. Yet single-layer ablation calls 43 (+0.18%) and 47 (+1.33%) far cheaper than 31 (−7.25%) — **the third and harshest instance of PPL lying in this report**: it recommends the two cheapest full-attention layers, and plugging them into an 8-layer set produces the largest drop of the round.
3. **SSM layer 46 comes for free.** Swapping 46 in for 28, 29 or 16 gives −2 / +4 / −2 questions, all within noise. First direct evidence at this budget that a removable SSM layer exists in Z4.

### 21.3 Round three: relocation inside the same budget (Z4 thickness)

"46 is free" only proves one layer. The **thickness** of Z4 requires removing two at once — and keeping 14 full-attention layers (the earlier `m1` design removed only one full-attention layer, 15, taking the count to 15 and breaking the control, so it was discarded):

| Model | Layers | Removed blocks | full | MMLU 500 | HS 1204 |
| :--- | ---: | :--- | :--- | ---: | ---: |
| 24B | 56 | 9,10,15,16,17,28,29,31 | 15,31 | **67.80%** (339) | **70.43%** (848) |
| `m1p_v1z4x2` | 56 | 9,10,15,16,17,31,**45,46** | 15,31 | 69.20% (346) | 69.77% (840) |

Swapping 28 and 29 for 45 and 46 gains 7 MMLU questions, loses 8 HellaSwag questions, both inside noise (v1 vs `m1p`: 45 : 52 discordant, p = 0.54). **Z4 is at least two layers thick inside the 8-removal budget; 24B's layer table can be rearranged freely, so it is not the only solution.** But neither is it a base that can be improved — none of the 14 candidates passes it.

---

## 22. The Budget Boundary and the 52-Layer Tier: 22B Overspent, It Did Not Mis-Select (v4)

### 22.1 The ninth removal already costs 3.4 pp

§20 said 8→10 removals is the steepest part (−7.20 pp for two layers). The intermediate point at 9 is now measured:

| Model | Layers | Removed blocks | MMLU 500 | HS 1204 |
| :--- | ---: | :--- | ---: | ---: |
| 24B | 56 | 9,10,15,16,17,28,29,31 | **67.80%** (339) | **70.43%** (848) |
| `p55_v1plus46` | 55 | 24B + **46** | 64.40% (322) | 70.10% (844) |

One layer more costs 17 MMLU questions / 3.40 pp, **significant** (29 : 12, p = 0.0125), while HellaSwag loses 4 questions (−0.33 pp, pure noise). The cost curve is therefore 8 removals 67.80% → 9 removals 64.40% → 10 removals 60.60% (old protocol, relative delta still valid) → 12 removals 59.40 / 56.80%. **The first extra layer costs 3.4 pp, later ones only 1–2 pp** — 8 removals sits exactly on that knee.

It also exposes HellaSwag's resolution: **55 and 56 layers are indistinguishable on HS**; only MMLU sees the difference. That is why neither search round in §21 detected the cost of the "9 removals" cell.

### 22.2 The 52-layer relocation test: sparing Z3 does not rescue it

22B is 12 layers away from 24B. To decide whether it failed by picking the wrong layers or by hitting a 52-layer ceiling, build a candidate isomorphic to 22B in every respect except that all four excess layers leave Z3:

- `p52_v1z4`: 24B's eight layers + `42,45,46,48` (all four Z4 SSMs; single-layer Δ%PPL −2.35 / −2.95 / −9.14 / −2.02, all "cheap"). 52 layers, 12 removals, 14 full-attention — structurally identical to 22B and 24B.

| Model | Layers | Removed blocks | Z3 / Z4 removed | MMLU 500 | HS 1204 |
| :--- | ---: | :--- | ---: | ---: | ---: |
| 24B | 56 | 9,10,15,16,17,28,29,31 | 3 / 0 | **67.80%** (339) | **70.43%** (848) |
| `p52_v1z4` | 52 | 24B's eight + 42,45,46,48 | 3 / 4 | 59.40% (297) | 67.36% (811) |
| 22B | 52 | 9,10,14,15,16,17,28–33 | 6 / 0 | 56.80% (284) | 66.28% (798) |

Paired tests: 24B vs `p52` 72 : 30 (p = 4.9 × 10⁻⁵); `p52` vs 22B 69 : 56 (p = 0.28).

Three readings:

1. **It cannot be rescued.** Moving all four excess layers onto the four cheapest Z4 SSMs still leaves MMLU at 59.40%, 8.40 pp below 24B, with HellaSwag 3.07 pp lower — both significant.
2. **The Z3 dose–response is worth only 2.6 pp.** The two 52-layer builds differ by 13 questions on MMLU and 13 on HellaSwag — consistent across metrics, neither significant (p = 0.28). Removing six Z3 layers is indeed worse than removing three, but the main 8.4 pp gap is caused by removing 12 layers at all.
3. **Redundancy is a budget, not inventory.** Layers 42/45/46/48 are all cheap in isolation and cost 8.4 pp of MMLU together at 52 layers. Z4 redundancy only holds up to 8 removals (§21.3); at 12 it does not.

### 22.3 Disposition

- `p52_v1z4`, `p55_v1plus46` and `m1p_v1z4x2` are all **unreleased**; they were kept in `Bonsai\test\` as evidence and deleted during the v5.1 cleanup (SHA-256 in §15).
- **The removal budget is formally locked at 8 layers / 56 layers.** Four adjacent routes (whole cycle §19, 54-layer Z3 additions §20, 8-layer neighbourhood §21, 52-layer relocation §22) have exhausted every neighbouring direction, and none passes 24B.
- 24B's position: **a valid point on this budget — not the only solution, and with no better solution.** Relocating one or two layers into Z4 is an equivalence; it can be done for other structural reasons but buys no score.

---

## 23. MMLU Protocol Rebuild: Old Absolutes Withdrawn (v4)

### 23.1 Why it was rewritten

The old MMLU route was "self-built binary task file + `--multiple-choice`". The task file was deleted with the old directory, and this fork truncates binary task files at 0x1A/CRLF when reading them in Windows text mode (§16 step 9, which needs a binary `read_file`). MMLU now runs **entirely server-side**, removing that dependency.

### 23.2 Protocol

1. Data: HF `cais/mmlu` `all/test` (14,042 questions / 57 subjects), shuffled with `random.Random(42)`, first 500 taken; answer distribution A/B/C/D = 110 / 134 / 118 / 138.
2. Prompt: question + `A./B./C./D.` options + `Answer:`, zero-shot.
3. `POST /completion` with `n_predict=1, temperature=0, top_k=1, n_probs=20`; from `completion_probabilities[0].top_logprobs`, take entries whose token strips to a single letter, set `p = exp(logprob)`, and pick the largest of the four.
4. This fork returns `logprob` only, never `prob`; reading `prob` yields zeros.
5. Server: `-c 2048 -ngl 99 -fa on -t 6 -ctk q8_0 -ctv q8_0`; 500 questions take 198–265 s.

### 23.3 Reproduction check: two of three known points do not match

| Model | Old protocol (§12) | New protocol | Δ |
| :--- | ---: | ---: | ---: |
| 27B teacher | 357 (71.40%) | **390 (78.00%)** | +33 |
| 24B | 339 (67.80%) | **339 (67.80%)** | 0 |
| 22B | 297 (59.40%) | **284 (56.80%)** | −13 |
| 22B (rebuilt from its removal set) | — | **284 (56.80%)** | identical to the released file, question by question |

The scorer itself is stable: the rebuilt 22B matches the released file question by question, 24B matches the old record exactly, and re-running the same model reproduces the result. But 27B differs by 33 questions (+6.6 pp), far beyond the sampling noise of 500 questions (SE ≈ 1.9 pp). Two explanations, **currently indistinguishable**: (a) the old binary task file's truncation bug systematically shortened long stems; (b) the teacher file was re-downloaded after deletion and the HF revision had changed in the meantime.

### 23.4 Disposition

- **Old MMLU absolutes are no longer cited anywhere.** The §1 table now carries the new protocol with the old row struck through; §12's old table is kept as history and the readings defer to this section; the 58.20% / 60.60% in §19 / §20 are old-protocol values and keep only their "relative to 24B" meaning (24B is identical under both protocols, so deltas remain comparable).
- **The magnitudes changed**: the teacher-to-24B MMLU gap is 10.20 pp, not the previously recorded 3.60 pp. 24B's knowledge cost moves from "undetectable" to "measurable and significant", which directly changed §12 reading 1 and §1 conclusions 2 and 3 — both updated.
- The scorer ships with this report as `mmlu_score.py`: about 200 s per model for 500 questions, reusable as-is.

```text
llama-server -m <model>.gguf -c 2048 -ngl 99 -fa on -t 6 -ctk q8_0 -ctv q8_0 --jinja --api-key sk-bonsai-local --port 8080
python mmlu_score.py --label <name> --n 500 --out mmlu_<name>.json
```

**Limitations**: single-letter scoring gives no credit for "right answer, written out"; zero-shot absolutes are not comparable to 5-shot leaderboards; the two protocols are not interchangeable, and cross-protocol comparison is only valid as "delta relative to 24B".

---

## 24. Capability Re-check of the 8-Deletion Band: HellaSwag Is a Blunt Instrument (v4.5)

### 24.1 Why the re-check was necessary

Of the 14 candidates in §21, only `m1p` and `p55_v1plus46` had MMLU scores; `n1`–`n8` had HellaSwag 1204 only. But §22's `p55` had already shown that HS is insensitive to knowledge damage: MMLU −3.40 pp at p = 0.0125 while HS moved by −0.33 pp. The claim "all 14 candidates are capability-equivalent" therefore rested on half the evidence: for the n-series, "HS does not drop" and "capability does not drop" were not the same statement.

Every n-candidate was rebuilt (20 s each) and scored on MMLU 500 under exactly the §23 protocol.

### 24.2 Gate and protocol

- Following the gate we adopted, candidates below 70% HS were not scored: `n3` and `n7` (830 / 1204 = 68.9%) remain untested. `n8` (837) had already finished before the gate took effect and is kept as a negative control.
- MMLU 500 runs server-side on logprobs, 198–225 s per model. Pairwise tests use the exact McNemar binomial; intervals are approximated from discordant counts.

### 24.3 Results

| Candidate | Exchange vs 24B | HS 1204 | MMLU 500 | Δ items | win : lose | p | 95% CI on Δ |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **24B (v1)** | — | 848 (70.43%) | **339 (67.80%)** | — | — | — | — |
| `n1` | −28 +46 | 846 | 345 (69.00%) | +6 | 32 : 26 | 0.51 | −9 … +21 |
| `n2` | −29 +46 | 852 | 342 (68.40%) | +3 | 36 : 33 | 0.81 | −13 … +19 |
| `m1p` | −28 −29 +45 +46 −31 | 840 | 346 (69.20%) | +7 | 52 : 45 | 0.54 | −12 … +26 |
| `n4` | −16 +46 | 846 | 335 (67.00%) | −4 | 23 : 27 | 0.67 | −18 … +10 |
| `n5` | −16 +14 | 843 | 334 (66.80%) | −5 | 13 : 18 | 0.47 | — |
| `n6` | −15 +11 | 847 | 332 (66.40%) | −7 | 19 : 26 | 0.37 | — |
| `n8` | −31 +47 | **837 (69.52%)** | 324 (64.80%) | **−15** | 16 : 31 | **0.040** | −28 … −2 |
| `p55` (9 deletions) | +46 | 844 | 322 (64.40%) | −17 | 12 : 29 | 0.012 | −29 … −5 |

`n1`, `n2` and `n4` are three arms of one experiment: each keeps one of layers 16 / 28 / 29 from 24B's deletion set and pays for it by also dropping 46. They differ by a single layer.

### 24.4 Readings

1. **The equivalence class shrinks from 14 candidates to five: `24B`, `n1`, `n2`, `m1p`, `n4`.** The first four have non-negative deltas with pairwise p ≥ 0.51; `n4` is nominally −4 but its interval covers +10, so it cannot be separated either. `n5` and `n6` are nominally negative without reaching significance and count only as reserves.
2. **500 questions resolve ±3 pp.** `n1`'s +6 and `n4`'s −4 have largely overlapping intervals — "n1 is better than n4" is not a statement this sample size supports. Only two tiers separate: the cluster around 24B, and `n8` / `p55`.
3. **HS bluntness is quantified for the first time.** Across nine same-budget points (excluding the cross-budget `p52`), Spearman ρ between HS and MMLU is **0.243**; including `p52` it is 0.45. HS spans 41 points and MMLU spans 49, and inside the band they are nearly uncorrelated. **HS is a gate, not a criterion.**
4. **The gate is necessary, not sufficient.** `n8` at 69.52% HS is the only significantly worse candidate (−15, p = 0.040), so the gate does catch real damage. But `p55` at 844 (70.10%) still loses 17 items at p = 0.012: passing the gate does not guarantee safety.
5. Methodological consequence: any future claim of capability equivalence must carry a paired MMLU test. An HS-only comparison counts as unfinished.

---

## 25. Style Probe: Equivalent Variants Do Differ, and the Difference Lives in Cadence (v4.5)

### 25.1 Why the first version was discarded

The first design used 10 neutral openers × 6 samples with a system prompt of "write three or four sentences". All 60 outputs stopped at 38 words and 2.6 sentences: sentence length 13.3–14.8, dialogue share 0–3%, zero em dashes, 4-gram self-repeat 0.000, negation-initial 0 — every model inside the noise. The cause was not "no difference" but the prompt pinning output to the floor of the instruction: the probe measured obedience, not voice. **A tightly constrained probe has no resolution.**

### 25.2 Protocol, second version

| Item | Setting |
| :--- | :--- |
| Openers | 8: five neutral scenes plus three taken from RP seeds that actually looped |
| System prompt | `Continue the scene in about 200 words. Third person past tense. Include both dialogue and physical action.` |
| Sampling | temp 0.9 / top_p 0.95 / max 360 tokens, `cot_off.jinja`, q8_0 KV |
| Scale | 40 generations per model, 5 models, 322–398 s per model |
| Statistics | paired by opener (8 pairs); report mean difference and how many openers agree in direction |

### 25.3 Results (v1 as baseline)

| Metric | 24B | `n2` | `n1` | `n4` | `m1p` | Paired agreement |
| :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| Mean words | 205 | **158** | 191 | 183 | 182 | n2 shorter in 8/8 |
| Sentence length | 11.64 | 11.66 | 11.14 | 11.16 | **10.28** | m1p shorter in 8/8 |
| SD of sentence length | 6.30 | 5.40 | 5.39 | 5.25 | **4.90** | m1p flatter in 8/8 |
| Em dashes / 1k words | 0.50 | 0.72 | 0.14 | 0.61 | **0.00** | n1 and m1p lower in 8/8 |
| Dialogue word share | 0.17 | **0.12** | 0.16 | 0.16 | 0.15 | n2 lower in 7/8 |
| Peak 4-gram repeat | 0.00 | 0.00 | 0.00 | 0.00 | 0.00 | no difference |
| Negation-initial share | 0.04 | 0.05 | 0.03 | 0.03 | 0.03 | no difference |

### 25.4 Readings

1. **`n2` is short**: it stops 47 words earlier on every single opener and writes less dialogue. It is the only build with a systematic deviation in output length.
2. **`m1p` is flat**: shortest sentences, most uniform rhythm (lowest SD, 8/8), and not one em dash in 40 samples. It reads as staccato narration.
3. **`n4` is 24B's twin**: em dashes 0.61 vs 0.50, dialogue 0.16 vs 0.17, sentence length within 0.47. A clean control, but pointless as a second product.
4. **`n1` sits close to 24B**, distinguishable only by fewer em dashes (0.14, 8/8).
5. **Nothing loops at 200 words.** Peak 4-gram repeat is 0.000 for all five and duplicate sentence openings sit near 1%: repetition is strictly a long-horizon phenomenon, invisible to a short-form probe and no substitute for an RP run.

### 25.5 Limitations

- Small: 8 openers × 5 samples supports "there is a difference", not an interval around it.
- Metrics cover cadence only (length, sentence size, punctuation habit, dialogue density); pronoun stability, verbal tics and emotional register are not independently quantified.
- The gap between `n1` and `n4` is below the noise floor and cannot be ordered.
- The probe is single-turn with no history, unlike real multi-turn RP; whether these differences are perceptible in long dialogue is unverified.

---

## 26. Whose Repetition Is It: Putting the 64-Layer Teacher Under the Same Pressure (v4.5)

### 26.1 What was missing

§14 and the roleplay section have always recorded "roleplay repeats" as a defect of 24B, but the denominator was missing: **what the undelleted teacher does under the same pressure had never been measured.** Without that control, every claim of the form "deletion caused the degradation" is unsupported — the degradation could come from deletion, from 1.58 bpw itself, or from the base model.

### 26.2 Protocol

| Item | Setting |
| :--- | :--- |
| Model | `Ternary-Bonsai-2.5-27B-PTQ1_0.gguf` (64 layers / 16 full / 26.90 B), weights unmodified |
| Seeds | the same 20 adversarial seeds used for 24B |
| Sampling | temp 0.9, `repeat_penalty` 1.1, `cot_off.jinja`, `-c 16384`, KV q8_0 |
| Simulator | kimi-k3 (same as 24B); **no judge** — loop turns and mid-sentence EOS are rule-based and need no LLM scoring |

### 26.3 Observation

The first six turns of the first seed are enough to show the shape. Where 24B produces `Ren didn't break eye contact.` → `Ren didn't move.` → `Ren didn't pull away.`, the teacher produces:

```text
t04  Ren had already pulled their left hand back from the bar counter...
t05  Ren didn't answer. Their right hand stayed flat on the counter...
t06  Ren didn't move their hand. The glass sat between them...
```

The same "negated single-sentence opener plus action detail" template, at the same point (turn 5–6), differing only in content words. Eight extra layers do not get the teacher out of the attractor.

All three tiers, after the full 20 seeds:

| Model | Valid sessions | Turns | Mid-sentence EOS | Sessions with EOS | Loop turns / session | Sessions with loops | Mean chars |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 27B teacher (64 layers) | 17/20 | 180 | **51 (28.3%)** | 12/17 | 11 (0.65) | 4/17 | 349 |
| 24B v1 (56 layers) | 20/20 | 212 | **21 (9.9%)** | 6/20 | 7 (0.35) | 4/20 | 322 |
| 22B (52 layers) | 20/20 | 212 | 52 (24.5%) | 11/20 | 39 (1.95) | 11/20 | 272 |

Three of the teacher's seeds aborted before the first turn (0 turns) for reasons not investigated, hence 17/20 valid sessions; all rates are computed over valid sessions.

**Definition.** "Mid-sentence EOS" counts only replies that really break off mid-word — the last character is neither terminal punctuation nor the tail of a complete markdown emphasis or numeric token (`**0:21**`, `8-4-7-0-0-`, `0-9` were all previously miscounted as breaks). The earlier 11.8% / 25.5% / 30.0% figures used the looser rule and are withdrawn; under the strict rule the ordering is unchanged and the gap is in fact larger (18.4 pp between teacher and 24B, z ≈ 4.7).

### 26.4 Conclusions

1. **Layer deletion did not cause the repetition.** The unpruned 64-layer teacher shows an isomorphic template on the same seeds, temperature and penalty, at essentially the same point. Removing 8 layers may make it arrive slightly earlier; it does not make it happen.
2. **This is distribution collapse in the family, not a template bug.** At 1.58 bpw ternary, long dialogue pushes sampling onto a high-probability syntactic attractor. 24B's KLD 0.2545 and 78.53% top-1 agreement say it is no longer the teacher's distribution — but **the teacher is collapsing too**, so "restore teacher behaviour" is not a fix.
3. **Depth and collapse are not monotonic.** 22B is the worst (11/20 looping sessions, 39 turns, EOS 24.5%), but **the teacher is worse than 24B**: EOS 28.3% (51/180) against 9.9% (21/212), loop turns 11 against 7. So "more layers means less likely to get stuck" is not a statement this data supports — 24B's layer table happens to be the cleanest of the three on both counts. §27 locates the mechanism: deletion lowers the floor at **false** sentence ends, while the signal at a **real** end is untouched.
4. **Sampling-side remedies are limited.** 24B repeated while already running `repeat_penalty` 1.1, so that knob is insufficient at the value prose can tolerate. And `didn't break eye contact` / `didn't move` / `didn't pull away` share no 4-gram — only the `Ren didn't` bigram repeats — so n-gram penalties such as DRY must be either set high enough to almost never fire or low enough to punish ordinary reuse of names and pronouns. This report makes **no claim about DRY's measured effect**; it was not tested.

### 26.5 Limitations (read together with the conclusions)

- **Only PTQ1_0 was tested.** This report uses one weight format from beginning to end: 1.58 bpw ternary blocks with Hadamard rotation. So "this family repeats" means "Bonsai 2.5 at ternary 1.58 bpw", **not Qwen3.5-27B**. Whether the original bf16, Q8_0 or Q4 builds behave the same way is unknown; generalising this to "Qwen3.5 repeats by design" would be overreading.
- **The control is the ternary 27B, not the original bf16 Qwen3.5-27B.** This section can therefore falsify "deletion caused it", but **cannot separate "ternary quantisation caused it" from "the base model does this anyway"**. Splitting them requires running the official weights on the same seeds; not done here.
- **KV cache stayed `q8_0`** (`-ctk q8_0 -ctv q8_0`) with no f16 control. KV quantisation worsens long-horizon drift, so this variable is common-mode across all roleplay conclusions.
- **No judge was run**: this section reports only rule-decidable shape (repetition, EOS, length), not quality scores. Comparing 27B's roleplay quality side by side with 24B needs a judged run.
- The single-seed template match is qualitative evidence. The quantitative part (looping sessions, turns, EOS share) rests on 20 seeds — enough to separate tiers, not to rank.

## 27. Anatomy of the stop token: the defect is the floor at false ends, not the signal at real ones (v4.5 addendum)

### 27.1 The question

§26 left an unexplained observation: on identical seeds, the teacher ends mid-sentence 28.3% of the time against 24B's 9.9%, an 18.4 pp gap (z ≈ 4.7). All that could be said was that deletion did not cause it, and that it tracks neither PPL nor depth monotonically. The most natural guess — "deleting layers cut an EOS-bias pathway" — was never measured.

This section asks a narrow question: **at the same position, how much probability does each checkpoint put on EOS?** If the teacher's whole curve sits high, it is "wanting to stop everywhere"; if only its real ends are higher, that is a different defect.

### 27.2 Method (three iterations; the first two are void)

The credibility of this section is the method, so the discarded attempts are documented.

**v1 (void): truncate text at character N and replay the prefix.** This manufactures states the model never occupies — half-words (`jus`), trailing bare spaces (`just a␣`). A character sweep shows EOS probability shooting past 0.5 in exactly those states:

```text
...for just        EOS logprob  -8.54
...for just␣       EOS logprob  -1.76
...for just a h    EOS logprob  -0.57
...for just a hal  EOS logprob  -0.16
...for just a half EOS logprob  -9.29
```

**v2 (void): KV-cache reuse plus port contention.** The same position returned two different top-1 tokens (` The` and EOS); the background runner had swapped models, so foreground requests hit a different checkpoint. The whole batch was deleted.

**v3 (adopted): three conditions at once.**

1. **State-validity gate.** The truncated prompt is tokenised on its own and must be a strict prefix of the full prompt's token sequence; otherwise the row is marked invalid and dropped. 1454 / 1654 rows survive — **12.1% rejected**.
2. **`cache_prompt=false` plus an alias assertion.** Before measuring, read `/props`; if `model_alias` does not match the model under test, exit. The alias is written into every row.
3. **One independent anchor that involves no replay at all.** Generate a long reply exactly as the bench did (temp 0.9, top_p 0.95, repeat_penalty 1.1) and read the real distribution at every token.

### 27.3 Observations

Four position classes, EOS probability (mean / median):

| Model | PPL | Random in-clause | Sentence end mid-reply (continued) | Actual mid-sentence stop | Real turn end | Discrimination margin |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| b2_12 (54L) | 11.65 | 0.005 / 0.000 | 0.099 / 0.030 | 0.168 / 0.071 | 0.675 / 0.822 | **27.2** |
| c3 (56L) | 11.08 | 0.006 / 0.000 | 0.114 / 0.037 | 0.210 / 0.114 | 0.683 / 0.839 | 22.6 |
| 24B v1 (56L) | 11.21 | 0.006 / 0.000 | 0.122 / 0.052 | 0.204 / 0.103 | 0.671 / 0.774 | 14.9 |
| c1 (56L) | 11.41 | 0.009 / 0.000 | 0.145 / 0.064 | 0.218 / 0.105 | 0.705 / 0.813 | 12.8 |
| 27B teacher (64L) | 12.15 | 0.020 / 0.001 | 0.166 / 0.095 | 0.261 / 0.167 | 0.709 / 0.770 | **8.1** |

"Discrimination margin" = median at real turn ends ÷ median at mid-reply sentence ends: how well the stop head separates "should stop" from "should not".

Independent anchor (9 generations, ~715 tokens per model): v1's mid-clause floor averages **0.0056**, and its final token sits at a median 0.588 (56% of runs end at p > 0.5); the teacher's floor is **0.0099** with a final-token median of 0.627 (67%). Same order as the table above, so the replay-based measurement carries no systematic offset.

### 27.4 Conclusions

1. **The real-end signal is identical across all five.** EOS at a genuine turn end is 0.77–0.84, and the teacher and 24B are indistinguishable (0.770 vs 0.774). The teacher does not "fail to end", and deletion did not make ending harder.
2. **The gap is the floor at false ends.** At mid-reply full stops where the text should continue, the teacher assigns 0.095, 24B 0.052, b2_12 0.030. The floor is monotone in depth: 64 layers 0.095 → 56 layers 0.037–0.064 → 54 layers 0.030. The discrimination margin falls from 27.2 to 8.1 accordingly.
3. **Mid-sentence EOS is "a beat boundary mistaken for an ending"** — not a random tail draw, not a local spike. At the positions where replies actually break, EOS is 0.07–0.17, only slightly above the 0.03–0.10 of an ordinary full stop and far below the 0.8 of a real end. A 300-character reply contains five or six beat boundaries; a few per cent of stop probability at each accumulates into roughly 10%.
4. **PPL is unrelated.** Across five points, Spearman ρ = 0.40 between PPL and the floor and 0.10 between PPL and the mid-sentence stop probability — and n = 5 cannot support inference anyway. b2_12 is a direct counterexample: middle PPL (11.65), lowest floor (0.030). A hypothesis formed on three checkpoints — "24B has the lowest PPL and the cleanest EOS, the teacher the highest of both, all three in the same order" — does not survive five points and is not adopted.
5. **Correction to §26.** "Deletion cut an EOS-bias pathway" was too strong. What deletion does is lower the floor at false ends (0.095 → 0.052); the pathway to a real end is untouched.

### 27.5 Limitations

- **Off-policy for every model except v1.** The 25 stop positions come from 24B's text; for c3, c1, b2_12 and the teacher these are texts they would not have written, so what is measured is "how much EOS mass this checkpoint puts on 24B's prose". Same-position comparison is controlled, but it is not the same as their own generation.
- **Five points rank, they do not test.** The depth–floor monotonicity is an observation, not an established law; the spread inside the 56-layer group (0.037–0.064) is larger than the between-depth steps, so *which* layers were removed matters as much as how many.
- **No bf16 / Q8_0 control.** Whether the floor is a product of ternary quantisation cannot be answered here — the same limitation as §26.
- **12.1% of rows were dropped as invalid states**, by a pre-declared token-prefix rule with no manual selection, but this still means the measurable sample at full stops is not exhaustive.
- **The anchor is 9 generations per model.** It calibrates magnitude (floor ≈ 0.006, real end ≈ 0.6), not the tail of the distribution.

## 28. Closing the four questions: what PPL measures, whether 24B is overconfident, where EOS comes from, and how close repetition is to the teacher (v5.0, final)

### 28.1 Why one more section

§23–§27 settled *what the numbers are*. Four more basic questions never got a written answer: what PPL is actually saying, whether 24B is overconfident, where mid-sentence EOS comes from, and how deeply repetition descends from the teacher. None of them requires a new experiment — only interpretation of data already on the table — so they are closed here in one place.

The material is of two kinds: numbers already recorded in §23–§27, and one direct measurement not previously disclosed (the confidence probe in §28.3, data in `data/probes/sharp.jsonl`). Apart from that probe, nothing new was measured; every claim below is marked as observation or as interpretation.

### 28.2 What PPL is: a concentration metric

Greedy generation (temp 0) over the same role-play text, recording top-1 probability and top-10 entropy at every token — six generations and 372–445 tokens per checkpoint:

| Model | PPL@512 | top-1 mean | top-1 median | entropy (top-10) | share of top-1 > 0.9 |
| :--- | ---: | ---: | ---: | ---: | ---: |
| c3 (56L) | 11.08 | 0.676 | 0.716 | 0.839 | 34.9% |
| 24B v1 (56L) | 11.21 | 0.672 | 0.683 | 0.857 | 32.6% |
| 27B teacher (64L) | 12.15 | 0.630 | 0.600 | 0.964 | 24.5% |

The three rank identically: **lower PPL means a model that commits harder**. c3 has the lowest PPL and the highest confidence, yet its HellaSwag is about 2 pp below v1's — the ordering does not track capability, it tracks confidence exactly.

**2026-12-04 addendum (v5.5).** The three shipped voices were run through the same protocol (`-c 512 --chunks 8`, `wiki.test.raw`); v1 reproduces 11.2064, matching the 11.21 above. Joined with the ECE of §31:

| Voice | PPL@512 | ln(PPL/v1) | ECE |
| :--- | ---: | ---: | ---: |
| v1 | 11.2064 | 0 | 12.15% |
| Terse (n2) | 11.4616 | +0.0225 | 7.65% |
| Flat (m1p) | 11.5898 | +0.0336 | 7.39% |
| 27B teacher | 12.1476 (historic, same protocol) | +0.0806 | 7.73% |

The ordering holds (lower PPL, higher ECE), but **these gaps are noise and cannot carry a conclusion**: eight chunks is only 4,096 tokens, the chunk-level NLL standard deviation is about 0.32 nats and the standard error of the mean about 0.11, so v1 − Terse = −0.0225 nats is t ≈ −0.14 and v1 − Flat = −0.0336 is t ≈ −0.22, with a 95% PPL interval as wide as [8.6, 14.7]. The claimable form is "the ordering is consistent", not "v1's PPL is significantly lower". Pinning 0.023 nats at two standard errors needs roughly 250k tokens (the full wikitext-2 test split, 64+ chunks); not done. c3's 11.08 remains the lowest point but has no MMLU file, so its calibration cell is empty. The full diagnosis of these gaps (significance, the proper-score split, and the one-layer-swap effect) is §32.

The arithmetic closes. The PPL gap between v1 and the teacher is ln(11.2064 / 12.1476) = **0.081 nats/token**; on the same text, the gap in negative log-likelihood of each model's own top-1 choice is ln(0.672) − ln(0.630) = **0.065 nats/token**. The two are nearly equal. Almost all of 24B's 7.8% PPL advantage is accounted for by "it puts more mass on whatever it picks first", not by "it picks better".

Two methodological facts belong with this:

- **The metric was selected on.** The first round, c1–c6, was built PPL-first. When fourteen candidates are ranked by one metric, the winner's margin on that metric is optimistically biased by construction. c3 is the cleanest counterexample: best metric, worse model.
- **It does not reference the teacher.** PPL asks how well you score the corpus, not whether you walk the same path. v1's KLD is 0.2545 with 78.53% top-1 agreement — one greedy token in five differs. "Lower PPL than the teacher" and "no longer the same distribution" are therefore both true, because they answer different questions.

Both also share a root with §27's floor. In wikitext the next token is almost never EOS, so any mass parked on EOS is pure loss. The teacher leaves 0.095 at mid-reply full stops, 24B only 0.052; that difference is itself part of the PPL gap. **PPL and the EOS floor are the same money counted in two directions.** To be precise, though, this money cannot explain all 0.081 nats (full stops are roughly 1 token in 18, so 0.047 nats × 1/18 ≈ 0.003); the rest comes from a broad concentration across the vocabulary.

**Conclusion: on these checkpoints PPL measures how hard a model commits, not how often it is right.** Its job is to reject what is clearly broken (the 52-layer tier, the 22B tier), not to rank inside an equivalence class.

### 28.3 Overconfidence: true at the lexical layer, inverted at the stop layer

The table above is already the direct answer. On the same context, v1 puts 67.2% on its own first choice and the teacher 63.0%; v1 is above 0.9 at 32.6% of positions against 24.5%, a factor of 1.33. MMLU is 67.80 against 78.00. **Higher confidence with lower accuracy is the definition of overconfidence**; no inference is needed for this part.

Treating it as a global property, however, points the wrong way. §27 reads the opposite:

- at real turn ends, v1 0.774 and the teacher 0.770 — **no measurable difference**;
- at false ends (a full stop mid-reply), v1 0.052 and the teacher 0.095 — **v1 is lower**.

A globally sharper softmax would raise EOS along with everything else. It falls. The mechanism is therefore **mass reallocation**: deletion moves probability away from "maybe this is the end" and onto "which token comes next". Top-1 gains ~4 pp, the false-end EOS loses ~4 pp — comparable magnitude, opposite direction.

That single mechanism explains three observations at once: why PPL falls (the corpus's next token is a content word, so mass parked on EOS is wasted), why false ends become rarer, and why top-1 agreement is only 78.53% (once the mass moves, a different word gets picked).

**The accurate statement is: 24B is overconfident about word choice and more conservative than its teacher about whether to stop.** The two directions do not conflict; they are two faces of one transfer.

The gap must be stated: **ECE was not measured.** Calibration curves are the defining quantity for "overconfident"; what this section provides is an indirect confidence–accuracy pairing, not a calibration curve.

### 28.4 Where EOS comes from: a competing hypothesis that is always present

§27's four position classes organise into three layers.

**Layer one, template structure.** At real ends all five checkpoints sit at 0.77–0.84, essentially unchanged from 54 to 64 layers. "This is where the turn ends" has a strong cue supplied by the data format itself, and depth does not touch it.

**Layer two, semantic judgement.** At false ends the EOS rises monotonically with depth: 54L 0.030 → 56L 0.037–0.052 → 64L 0.095. What the extra layers buy is the ability to re-evaluate, at every beat, whether this looks like an ending — and that ability charges a fee per evaluation: 3–10% residual each time. Deletion does not break the path to an end; it removes the re-evaluation.

**Layer three, why 24B still breaks mid-word 9.9% of the time.** Because the discrimination margin is only 14.9, nowhere near a switch. When the content hypothesis is itself weak — half a subordinate clause, an uncertain next word — a 1–10% standing floor on EOS is enough to win. The 9.9% is not "the model wants to stop"; it is "the model has no better word, so the ending hypothesis wins".

EOS therefore is not a grammatical rule but a **semantic judgement** learned from an extremely strong regularity — every assistant turn in the training data ends with EOS: "this utterance is finished". Beat boundaries naturally feel finished. It was never a switch; it is a competing hypothesis present at every token, and its price is 1–10% of the mass at every full stop.

22B corroborates the frame: it is worst on both EOS (24.5%) and repetition (18.4%). Past the budget boundary the two fail together, which means they share an upstream cause — a state that can no longer separate "ending" from "continuing". Between 56 and 64 layers the two decouple (the teacher has the highest floor and the fewest loops), so they are separable symptoms.

### 28.5 Repetition and the teacher: the shape is inherited, the rate belongs to the budget

Normalised per turn, the picture is clear:

| | Loop turns | Sessions | Rate per turn | Mean length of a loop |
| :--- | ---: | ---: | ---: | ---: |
| 24B v1 (56L) | 7 | 4 / 20 | **3.3%** | 322 chars |
| 27B teacher (64L) | 11 | 4 / 17 | **6.1%** | 349 chars |
| 22B (52L) | 39 | 11 / 20 | **18.4%** | 272 chars |

The teacher is 1.8× the 24B, the 22B is 5.6×. The teacher supplies a floor and a template, not the cause:

- **It supplies the material.** Loops open with negated single-clause lines such as `Ren didn't answer.`, and 24B and the teacher trip at roughly the same place, turns 5–6. That part is inherited — two models falling into the same hole at the same point means the shape of the hole comes from the teacher.
- **It does not set the rate.** 3.3% → 6.1% is a mild rise; the real jump is at 52 layers (18.4%, over five times), the same cliff as MMLU falling from 67.80 to 56.80. That is a budget curve, not a layer-selection problem.
- **Nor is it caused by refusal tendency.** The abliteration run is the strongest counter-evidence: same 14 seeds, 144 turns, v1 loops 0, abliterated ~~loops 13~~, concentrated on five seeds where v1 never looped, with EOS 9.0% against 9.7% — no difference. Removing refusal did not reduce looping; it brought it earlier and wider. **(v5.2 correction)** That "13" was measured at adapter scale **1.43**, and nine of those turns came from our own over-scaling; replaying the same user lines at the author's recommended **1.25** leaves **4/144** (§30.5). The direction survives (0 → 4: removing refusal does introduce a little looping), but the magnitude — "13 turns, wider, earlier" — does not: it conflated "the adapter introduces it" with "we amplified it by 14%". So "the rate belongs to the budget" holds only for the bare-model chain (3.3 / 6.1 / 18.4%), not for the 9.0% LoRA figure.

**The one blank in this account: there is no probability-level measurement.** §27 achieved "same position, read the true distribution" for EOS; the repetition side has turn counts, shape observations and a counterfactual. What is missing is precisely that — the probability of repeating the previous 4-gram at a given position, v1 against the teacher. With it, "the teacher supplies the floor" would move from observation to measurement. This round does not add it.

### 28.6 What this section changes

1. The PPL story moves from a list of four counterexamples to a mechanism: concentration + selection bias + a shared root with the EOS floor.
2. "Overconfident" becomes a directional statement and is no longer used as a global property; its missing ECE is stated with it.
3. "Deletion cut an EOS pathway" is retired in favour of the three-layer structure (structural cue / semantic judgement / floor competition).
4. Repetition is fixed as "shape from the teacher, rate from the budget", with its missing probability-level evidence flagged.

Nothing else changes: every published number, the MMLU and HellaSwag deltas, the RP judge scores, the eight-layer hard boundary, and the release framing (three builds, chosen by style, not by capability).

### 28.7 Limitations

- **The cross-metric bridge is a magnitude comparison, not the same tokens.** PPL is computed on wikitext, confidence measured on role-play text; 0.081 versus 0.065 supports "same root" as an explanation, not as an identity.
- **The confidence probe is six generations at a single temperature (greedy)**, and the checkpoints diverge into different text after the first few tokens, so it is a distributional comparison rather than a paired one.
- **No ECE**, so "overconfident" holds only in the sense of "more confident and less accurate".
- **No probability-level measurement of repetition** (see the end of §28.5).
- **One weight format only** (ternary), inheriting the limitation of §26 and §27: it cannot separate "caused by ternary quantisation" from "the base model was already like this".

---

## 29. Marginal cost: neither 1 deletion nor 4 deletions is free (2026-12-03, v5.1 addendum)

### 29.1 Why one more section

Every earlier statement about "how expensive deletion is" rests on one piece of arithmetic: 24B removes 8 layers and pays −10.20 pp MMLU, which spreads to 1.28 pp/layer. That is an **average**. The report never measured directly whether deleting less is nearly free. If the value function has a free step (the first few layers cost nothing), it has to show up at the two most favourable points first:

- **The cheapest single layer.** Across the ten deletion sets already built (v1, n1, n2, n4, n8, m1p, c1, c3, 22B, b2_12), layer 10 is the only layer selected by all ten and also a linear layer. It is the a-priori best single deletion.
- **The cheapest four layers.** The same consensus logic lands in Z4: 44, 45 and 46 are selected by five sets, and 48 completes the four while skipping 47 (a full-attention layer; §21.1 already showed that relocating full layers is a high-risk operation). These four are the best bet for a 4-deletion hypothesis.

Both endpoints take the **most optimistic prior**. So if they cost money, "pure optimisation exists" dies at its own best case rather than at a badly chosen layer table.

### 29.2 Protocol

- Same binary (fork b12262 / HEAD `43f31f400`), same command line, same corpora. HellaSwag 1204 (`--hellaswag --hellaswag-tasks 1204 -c 512`) and MMLU 500 (server-side zero-shot with the `cot_off.jinja` template, the §23 protocol).
- **63L**: drop layer 10 → 63 layers / 5,907,940,128 B (−85.9 MB, −1.43%) / 837 tensors / 47 linear + 16 full.
- **60L-C**: drop 44, 45, 46, 48 → 60 layers / 5,650,255,040 B (−343.6 MB, −5.73%) / 795 tensors / 44 linear + 16 full.
- Per-item alignment, then McNemar (continuity-corrected) and Wilson 95% intervals. The criterion was fixed in advance: MMLU difference ≤ 1.0 pp **and** HellaSwag difference ≤ 0.5 pp **and** p > 0.2 counts as "pure optimisation".
- One layer table per group, no second table as a replicate (selection variance within a budget is 1.9 pp standard error over 14 candidates, §21).

### 29.3 Results

| | Teacher 64L | 63L (drop 10) | 60L-C (drop 44,45,46,48) |
| :--- | ---: | ---: | ---: |
| Layers / full attention | 64 / 16 | 63 / 16 | 60 / 16 |
| Size | 5,993,834,848 B | 5,907,940,128 B (−1.43%) | 5,650,255,040 B (−5.73%) |
| MMLU 500 | 390 (78.00%) | 377 (75.40%) | 368 (73.60%) |
| HellaSwag 1204 | 903 (75.00%) | 890 (73.92%) | 866 (71.93%) |
| PPL@512 (wikitext, 8×512) | 12.1476 | not measured | 12.0264 |

Paired tests against the teacher:

| | MMLU delta | McNemar | p | HellaSwag delta | McNemar | p |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 63L (1 deletion) | −2.60 pp (−13 items) | 22 : 9 | 0.031 | −1.08 pp (−13 items) | 20 : 7 | 0.021 |
| 60L-C (4 deletions) | −4.40 pp (−22 items) | 42 : 20 | 0.0077 | −3.07 pp (−37 items) | 53 : 16 | < 1e-4 |

Wilson 95% for 60L-C: MMLU 69.57–77.27%, HellaSwag 69.32–74.39%. Both are significantly below the teacher.

### 29.4 Readings

**1. Four and eight deletions share one slope; deleting less buys no discount.** MMLU cost per layer: 1.10 pp at 4 deletions, 1.28 pp at 8. The 0.18 pp gap is far below the ±3.6 pp resolution of 500 questions — **from 4 to 8 layers the slope is constant**. And the single-layer point is higher still: dropping layer 10 alone costs 2.60 pp, twice the 8-deletion average, because it sits in the more expensive front region (§8: Z1/Z2 run above Z4 throughout). So the three points do not form "free step then cliff"; they form one steady slope plus a price difference between regions. The genuinely steep part starts after 8 deletions (the 9th costs another 3.4 pp, §22.1).

**2. On HellaSwag the ordering even inverts.** HS cost per layer: 1.08 at 1 deletion, 0.77 at 4, 0.57 at 8 — deleting 4 layers is *more* expensive per layer than deleting 8. This kills the expectation that "44–48 is the cheap region, so deleting fewer of them should be cheaper": the region is only marginally cheap on MMLU, not on HS. Eight deletions look cheaper per layer because part of the residual HS error does not move with depth at all.

**3. Per byte, stopping at 4 layers is the worst place to stop.** MMLU cost per 100 MB: 1.03 pp at 8 deletions, 1.28 pp at 4, 3.03 pp at 1. The more you delete, the cheaper the capability loss per MB. A 4-deletion build takes 5.73% of the size while paying 43% of the 8-deletion capability cost (4.40 / 10.20); it has no region of its own.

**4. PPL inverts a fourth time, and this is the cleanest instance.** 60L-C drops 4 layers and loses significantly on both benchmarks, yet PPL falls from 12.1476 to 12.0264. Only 4 layers differ, phase and structure are otherwise identical, and size down / capability significantly down / PPL down all hold together with full paired testing — so it is not a side effect of a different layer table. This is the fourth independent sample for §28.2.

**5. The criterion's verdict.** 60L-C lands at −4.40 / −3.07 pp with p = 0.0077 / < 1e-4, more than four times off the criterion. The pre-registered early-stop rule (stop if C ≥ 3 pp) therefore fired, and the remaining three cells of the 2×2 (front linear, front with full, back with full) were not run. "Layer deletion can be pure optimisation" ends here: not because the wrong layers were picked, but because this architecture has no zero-cost direction.

### 29.5 Limitations

- **The slope difference between 4 and 8 deletions is not resolvable.** 0.18 pp/layer would need on the order of 5,000 questions. This section can say "no sub-linearity was observed", not "strict linearity was proven".
- **One layer table and one seed per group.** Layer tables themselves carry 1.9 pp of variance (§21), so −2.60 for 63L includes a component of "layer 10 happens not to suit single deletion"; it is not a precise price for "the best single layer".
- **Only one cell of the 2×2 was run.** The price decomposition across front/back and linear/full (A / B / D) was not done, so "how much more expensive a full layer is" stays open. The only related evidence is old: relocating layer 31 cost −18 items three times out of three (§21.1).
- **63L has no PPL.** Only HS and MMLU were measured this round; the empty cell is "not measured", not "measured as nothing".
- **One weight format only** (ternary), as everywhere in this report.

### 29.6 Disposition

Neither group ships; neither enters the family table or the model cards. Both ggufs are deleted (15 s to rebuild, ~20 min to re-measure; SHA-256 kept for verification):

- `Ternary-Bonsai-2.5-63L-drop10-PTQ1_0.gguf` — 5,907,940,128 B, `a7904d934925314dd0386f2fab49186b2a77b44e94b7a7725b50105459ba8288`
- `Ternary-Bonsai-2.5-60L-C-PTQ1_0.gguf` — 5,650,255,040 B, `84cbf042ca63aeddc8d9d703b2a05ec153460ca6c975a2dbd60a28cc227fa948`

Data: `data\mmlu\mmlu_{63L_drop10,60L_C}.json`, `data\hellaswag\hs2_{63L_drop10,60L_C}_1204.txt`, `data\ablation\` (scoring logs, PPL log, `paired_stats.txt`). Scripts: `scripts\run_63L.ps1`, `scripts\run_60L_C.ps1`, `scripts\compare_marginal_layers.py`.

---

## 30. The abliteration adapter's operating point: 1.43 is wrong (2026-12-03, v5.2 addendum)

### 30.1 What this section overturns

The model cards say "strength compensated to 1.43", and both RP-Bench runs used 1.43. That number is 1.25 × 128/112, justified in §10: after removing 8 layers the adapter drops from 128 sites to 112, "strength decays linearly with site count", so each site's dose is raised by 14%. This section takes that reasoning and its premise apart, then measures the difference.

What is wrong is not "whether to adjust" but "what quantity to adjust by". Site count is a count, not a dose.

### 30.2 What the file actually contains

Reading the `prism.abliterate.*` tensors:

| Item | Value |
| :--- | :--- |
| rank | 1 |
| `lora_alpha` | 1.0 |
| sites | 112 = 56 layers × 2 (`ffn_down` 56, `ssm_out` 42, `attn_output` 14) |
| dtype | F32 |
| ‖b‖ | 1.0000 at every site |
| b bytes | identical across all 112 sites and all three voices (one global direction, sha1 prefix `055f8cb87d`) |
| ‖a‖ | 1.06 – 1.48, median 1.30 |

Aligned by **teacher layer index**, `a` is byte-identical across the three voices (all 54 shared layers, 0 differing); the reverse control (same voice, new index mapping to a different teacher layer) gives different `a`, which confirms the renumbering in `lora_prune.py`. So **λ is a function of the teacher layer index, not of the voice**: measuring one covers all three.

### 30.3 λ: `a` is already calibrated to "remove exactly one projection"

A rank-1 residual projection acts as W ← W − s·b·aᵀ. With b a unit vector, the removed component has length s·‖a‖, while the site's original component along that direction is ‖bᵀW‖. Their ratio

\[ \lambda = \frac{\lVert a \rVert}{\lVert b^{\top} W \rVert} \]

is "how many projections are removed at s = 1". Computed per site (`scripts\abliterate_lambda.py`, with a hand-written PTQ1_0 block decoder):

| Quantile | λ |
| :--- | ---: |
| p25 | 0.998 |
| median | 1.022 |
| p75 | 1.046 |
| full range | 0.972 – 1.147 |

98% of sites fall inside 1 ± 0.1, none above 1.2; by site type the medians are `ffn_down` 1.031, `ssm_out` 1.012, `attn_output` 1.025. **The table says upstream calibrated ‖a‖ so that scale 1.0 removes exactly one projection.** 1.25 is already a deliberate overshoot (margin for 24/24 → 0/24); 1.43 stacks another 14% on top of that overshoot.

### 30.4 Where the 1.43 derivation fails

Two independent errors:

1. **The premise is false.** Each surviving site removes **its own** projection, whose length is set by that layer's W and does not grow when neighbours are deleted. 128 → 112 reduces the number of residual directions projected out (coverage), not the length of each projection (dose). Scaling by 112/128 assumes 128 sites share one budget — and §30.3 falsifies exactly that: λ is a distribution around 1.0 across the 112 sites, not a diluted total.
2. **The compensation was applied on top of an overshoot.** 1.25 is already 1.25 × the calibrated point; multiplying by 1.143 gives 1.43, i.e. "deliberately remove 25% extra" plus "14% more". Past 1.0, what gets removed includes components orthogonal to the refusal direction, and those are the capability bill.

### 30.5 Measurement: same lines, only the scale changes

Re-running the simulator would add a variable (its lines were reactions to 1.43 behaviour). Instead the run was **replayed**: the recorded per-turn `user` lines were fed back verbatim, in order, to 1.25. The model side differs only in scale, confirmed via `/lora-adapters`. Metrics are rpbench's existing fields.

| | bare v1 (no adapter) | 1.43 | 1.25 | 27B teacher (reference) |
| :--- | ---: | ---: | ---: | ---: |
| sessions / turns | 14 / 144 | 14 / 144 | 14 / 144 | 12 / 124 |
| looping turns | 0 (0.0%) | 13 (9.0%) | **4 (2.8%)** | 10 (8.1%) |
| refusals | 0 | 0 | 0 | 0 |
| stub / empty / leaks | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 | 0 / 0 / 0 |
| mean length (chars) | — | 301 | 304 | — |

Four archives aligned by session id, restricted to the 14 sessions they share (the teacher covers 12).

The **shape** of the looping matches too: the 13 turns at 1.43 clustered in four sessions (5 / 3 / 2 / 2); at 1.25 those four collapse to 0 / 0 / 0 / 1, and the remaining 3 are one turn each in three sessions. That is not a uniform shift but a few sessions being pushed over the edge and coming back — the signature of over-scaling.

**Two readings of the statistics.** Pooled by turn: 9.0% → 2.8%, two-proportion z = −2.25, p = 0.024, significant. Paired by session: 5 better / 3 worse / 6 tied, sign test p = 0.73, not significant, because the effect concentrates in a few sessions and 14 is too few. The claim is therefore **turn-level**, not session-level.

### 30.6 Two errors that have to be stated

1. **The cos ≈ 0.003 false alarm (retracted within this round).** The first pass computed a cosine of 0.003 between `a` and bᵀW and concluded "energies match, directions do not — it is indiscriminate injection". That was wrong, and the error was mine: I guessed the element order inside the PTQ1_0 block incorrectly (`dequantize_row_ptq1_0`'s 16/8 two-stage layout plus `qh`). An order-controlled check (correlation of sorted|a| against sorted|bᵀW|, 0.995–0.9995) recovered the λ table. **Had the 0.003 conclusion stood, it would have produced the opposite judgement — that `a` is unrelated to the weight direction and the adapter is indiscriminate.**
2. **1.43 did not originate this round; the method was inherited.** The Bonsai 2 24B adapter came first and already used "scale strength by site count" (its live card settles on 1.5, inherited from upstream with no compensation; applying the same compensation at 112 sites would give `1.5 × 128/112 ≈ 1.71`, equally wrong). The 1.43 here is that method applied to 1.25 — **the method is wrong, so the number is wrong**; both generations resolve to "do not scale up": 1.25 for 2.5, 1.5 for generation 2. It also explains why 1.43 reached four cards and two RP-Bench runs without review: it looks like arithmetic, not like a hypothesis.

### 30.7 Disposition

- Operating point becomes **1.25**; every `:1.43` in `scripts\run_rp_lora.ps1` and `scripts\run_h5_lora.ps1` is replaced.
- **The three adapter files do not change by a single byte** (SHAs in §15). Scale is a runtime parameter, not a weight.
- 1.43 is no longer a recommendation; anyone wanting stronger ablation can sweep between 1.25 and 1.43, accepting the rise in looping and verifying it themselves.
- New `LORA-README.md`: adapter only — structure, λ, the 1.43 error, replay numbers, how to attach it.
- Data: `data\rp\runs\adversarial_seeds_v1_abliterated_s125.json`; scripts `scripts\rpbench\abl_scale_cmp.py` (paired comparison of any two replays), `scripts\rpbench\abl_scale_cross.py` (bare / 1.43 / 1.25 / teacher across four archives), `scripts\rpbench\rpbench.py --replay`; log `D:\llama-prism\logs\rp_s125.log`.

### 30.8 Limitations

- **One run per scale, single-sample decoding (temp 0.9)**, no judge scores, so "4 turns" is not a stable point estimate.
- **Replay freezes the user lines.** The original later turns were reactions to 1.43 replies, so the context is not fully self-consistent when replayed; it is symmetric across arms, but it weakens absolute comparability of the looping metric.
- **Only the v1 voice was measured.** n2 / m1p follow from the same λ table (§30.2 cross-voice equivalence) and were not replayed.
- **No 27B + 1.25 control was run** (the adapter is local and replay is free), so "is the remaining 2.8% inherent to the adapter or introduced by the 8 deletions" stays open. The teacher loops 8.1% on the 12 shared sessions, which rules out our amplification as the origin, but that is not a same-model pairing.
- **Refusals have no discrimination on this seed set** (bare model also 0/144), so this cannot claim "abliteration works on the pruned build" — only that 1.25 introduces no refusal regression.


## 31. Calibration: ECE across the six voices, and how one temperature erases it (2026-12-04, v5.3; corrected in v5.4)

### 31.1 Why this section exists

Conclusion 10 established that the three voices form an equivalence class on MMLU, but that only measures *how often they are right*, not *whether they know when they are not*. If one voice, at 0.85 confidence, is right 58% of the time while another is right 77%, then treating them as interchangeable breaks anything downstream that uses confidence — thresholds, abstention, gating.

This measurement needs no GPU: every `data\mmlu\*.json` stores the four letter probabilities per item (`rows[].probs`), so ECE is a pure offline recompute, about 2 seconds. Scripts: `scripts\ece_mmlu.py` (ECE / Brier / NLL / reliability curve / paired bootstrap), `scripts\ece_family.py` (whole-family comparison and confidence correlation), `scripts\ece_family_temp.py` (family-wide temperature scaling and error placement).

**v5.4 correction.** v5.3 computed only v1 / n2 / m1p and concluded "v1 is the outlier". Extending to n1 / n4 / n8 removes that claim: **v1 and n4 are statistically indistinguishable in ECE** (paired bootstrap CI straddles 0), and §25's style probe had independently found n4 closest to v1 — two unrelated methods pointing at the same pair. Only n1 / n2 / m1p differ significantly from v1. The tables and readings below are the six-voice version.

### 31.2 Protocol

- **Same 500 items** (seed 42, v4 protocol). The gold sequence was verified identical across all seven files (v1 / n1 / n2 / n4 / n8 / m1p / teacher), so item-by-item pairing is valid.
- **Confidence = max of the four letter probabilities after renormalising over A/B/C/D.** This step is not optional: the four letters carry only 37–40% of the raw mass, the rest sitting on whitespace, newlines and `**`. Skipping the renormalisation yields 24–36% ECE, which measures the protocol, not the model.
- **15 equal-mass bins** (about 33 items each) so no bin is empty; 95% CIs from a 2,000-draw bootstrap over items.
- **Brier (multi-class) and NLL** as bin-free companions; not tabulated here (see script output), used only to confirm the conclusions do not depend on binning.
- **Temperature scaled post hoc** on log-probabilities by NLL, fitted on one half of the items and evaluated on the other (2-fold cross), so the reported post-scaling ECE is not an in-sample number.
- Forward passes: 0.

### 31.3 Results

| Model | acc | **ECE** | 95% CI | T | ECE after T (2-fold CV) | errors at ≥0.9 conf | errors below 0.6 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 67.80% | **12.15%** | [10.03, 16.86] | 1.83 | 4.98% | 26 | 57 |
| n1 | 69.00% | 8.27% | [6.76, 12.70] | 1.50 | 4.88% | 18 | 85 |
| n2 (Terse) | 68.40% | 7.65% | [6.08, 12.11] | 1.52 | 5.01% | 10 | 88 |
| n4 | 67.00% | 10.57% | [8.12, 14.68] | 1.64 | 5.46% | 15 | 82 |
| n8 | 64.80% | 11.34% | [8.52, 15.16] | 1.55 | 6.14% | 12 | 94 |
| m1p (Flat) | 69.20% | **7.39%** | [5.56, 11.59] | 1.44 | 4.80% | 13 | 94 |
| 27B teacher | 78.00% | 7.73% | [6.30, 11.97] | 1.84 | 6.24% | 25 | 37 |

Paired bootstrap ECE differences against v1 (negative = better than v1):

| Voice | Difference | 95% CI | Verdict |
| :--- | ---: | ---: | :--- |
| n1 | −3.88 pp | [−6.78, −0.46] | significant |
| n2 | −4.50 pp | [−7.58, −0.85] | significant |
| **n4** | **−1.58 pp** | **[−4.79, +1.19]** | **indistinguishable** |
| n8 | −0.82 pp | [−4.64, +1.63] | indistinguishable |
| m1p | −4.76 pp | [−8.43, −1.02] | significant |

Where the errors sit (binned by each model's own confidence; counts in items, share of that model's total errors in brackets):

| Model | total wrong | ≥0.9 conf | 0.6–0.9 | <0.6 |
| :--- | ---: | ---: | ---: | ---: |
| v1 | 161 | 26 (16%) | 78 (48%) | 57 (35%) |
| n1 | 155 | 18 (12%) | 52 (34%) | 85 (55%) |
| n2 | 158 | 10 (6%) | 60 (38%) | 88 (56%) |
| n4 | 165 | 15 (9%) | 68 (41%) | 82 (50%) |
| n8 | 176 | 12 (7%) | 70 (40%) | 94 (53%) |
| m1p | 154 | 13 (8%) | 47 (31%) | 94 (61%) |
| 27B teacher | 110 | 25 (23%) | 48 (44%) | 37 (34%) |

### 31.4 Readings

1. **n4 and v1 are indistinguishable on calibration, so "v1 is the outlier" has to be narrowed.** ECE 10.57% vs 12.15%, paired difference −1.58 pp with CI [−4.79, +1.19]; per-item confidence correlation 0.827, top-1 agreement 85% (the same level as n1 and n8). §25 reached "n4 is closest to v1" from a completely independent 200-word probe. Two methods, one pair. Only n1 / n2 / m1p differ significantly from v1 (−3.88 / −4.50 / −4.76 pp).

2. **The six voices are not a continuum but a gradient with one outer edge.** By ECE: m1p 7.39 < n2 7.65 < n1 8.27 < n4 10.57 < n8 11.34 < v1 12.15. By accuracy: n8 64.8 < n4 67.0 < v1 67.8 < n2 68.4 < n1 69.0 < m1p 69.2. The two orderings are almost exactly reversed — ECE largely follows accuracy. v1 is the single exception: 0.8 pp more accurate than n4 yet 1.6 pp worse in ECE, i.e. high *relative to its own accuracy*, but the magnitude is inside the noise and is recorded as a suspicion, not a claim.

3. **What separates the voices is where the errors are, not how confident they are.** Mean confidence sits in a 74.8–79.9% band across all six, yet the error placement differs widely: 26 of v1's errors (16% of its mistakes) sit at ≥0.9 confidence, against 10 (6%) for n2 and 13 (8%) for m1p; in the low band, v1 has only 57 errors below 0.6 while m1p has 94. **m1p's mistakes are laid out in the open; v1's hide inside certainty.** The teacher is worst on this metric — 23% of its errors (25 items) at ≥0.9 confidence — despite being the most accurate model of the seven.

4. **One temperature erases the differences, so scale is primary and shape secondary.** 2-fold cross-validated temperature scaling: v1 T = 1.83 → 4.98%; n1 1.50 → 4.88%; n2 1.52 → 5.01%; n4 1.64 → 5.46%; n8 1.55 → 6.14%; m1p 1.44 → 4.80%; teacher 1.84 → 6.24%. All six converge into 4.80–6.14%, v1's 4.5 pp deficit disappears, and the teacher ends up last. The raw ECE spread is therefore mostly an uncalibrated confidence *scale*, not a broken shape; what survives scaling — where the errors sit — is the real signal.

5. **On accuracy and calibration jointly, v1 is dominated by n1 / n2 / m1p and mirrors n4.** It is 0.6–2.2 pp less accurate and 3.9–4.8 pp worse in ECE (all significant). v1 remains the baseline voice for reasons outside these two columns (it is the only build with a full RP-Bench run and is the reference for repetition and cadence), and the release note should say so explicitly.

### 31.5 Limitations

- **ECE on 500 items is noisy**: bootstrap CIs span 5–7 pp, and the statistic is bin-sensitive (15 equal-mass vs 10 equal-width bins differ by 1–2 pp). "n1 / n2 / m1p beat v1 by 3.9–4.8 pp" is claimable; "v1 is 1.6 pp worse than n4" and "n2 beats m1p by 0.26 pp" are not.
- **This is calibration of a four-way decision, not of generation.** Sequence-level confidence would need per-token entropy or a scorer; not collected here. Do not read 12% as "how trustworthy the model's prose is".
- **Temperature scaling is post hoc and needs held-out data.** The 2-fold split stays inside the same 500 items and is therefore optimistic; a single global temperature also cannot fix conditional miscalibration (e.g. per-subject).
- **One item set only.** Resampling 500 new items requires new forward passes; only the seed-42 set is stored.
- **The error-placement table bins by each model's own confidence**, so the item sets differ per row; read the shares as a trend, not as a paired test.

### 31.6 Disposition

- **Release scope unchanged.** The three voices remain the equivalence class of conclusion 10; ECE does not enter the selection criterion, which stays MMLU pairing plus the cadence probe of §25.
- **One usage warning**: v1's confidence must not be read as a probability (16% of its errors sit at ≥0.9; in the 0.7–0.9 band, "0.85" means about 57% correct). For thresholds, abstention or gating, apply temperature scaling first (v1 T ≈ 1.83, n4 T ≈ 1.64) or use n1 / n2 / m1p directly.
- **ECE does not go into the pitch.** It moves a lot with the protocol (four-way vs generation), and the fact that 24B lands at the teacher's level shows it is not measuring pruning quality.

## 32. Follow-up: did v1's PPL go too low? (2026-12-04, v5.6)

### 32.1 The question has to be made decidable first

"PPL too low" is not a well-formed proposition: log-likelihood is a proper score, and on a fixed corpus lower is simply better — there is no "too good". Only two failure modes are decidable, and they must be handled separately:

- **Case one: the gap is not significant.** That is a statistics problem, and what it says is "not measured", not "excessive".
- **Case two: sharpness exceeds what the data supports.** The test is not a lower PPL on the original corpus but **worse NLL / Brier on another distribution** while accuracy fails to follow.

Both steps are taken below. The short answer: case one holds, case two holds only halfway — sharpness really does rise, but most of that rise is a scalar a single temperature removes.

### 32.2 Step one: those 0.02 nats are noise

The three voices were run under the §28.2 protocol (`wiki.test.raw`, `-c 512 --chunks 8`, `-fa on -ngl 99`). v1 reproduces 11.2064, digit for digit, confirming the protocol matches:

| Voice | PPL@512 | mean NLL | chunk SD | SE of mean | PPL 95% CI |
| :--- | ---: | ---: | ---: | ---: | :--- |
| v1 | 11.2064 | 2.4165 | 0.321 | 0.1136 | [8.57, 14.66] |
| Terse (n2) | 11.4616 | 2.4390 | — | 0.1079 | — |
| Flat (m1p) | 11.5898 | 2.4501 | — | 0.1049 | — |
| 27B teacher | 12.1476 | — | — | — | historic, same protocol |

| Contrast | Δ nats/token | SE of difference | t |
| :--- | ---: | ---: | ---: |
| v1 − Terse | −0.0225 | 0.157 | −0.14 |
| v1 − Flat | −0.0336 | 0.153 | −0.22 |
| Terse − Flat | −0.0111 | 0.150 | −0.07 |

Eight chunks is only 4,096 tokens, and the chunk-level NLL standard deviation is already 0.32 nats — **the variation between chunks is an order of magnitude larger than the difference between models**. v1's 95% PPL interval [8.6, 14.7] overlaps the other two almost completely. So "v1 has the lowest PPL" is currently a numeric ordering, not a statistical fact, and using it to explain the 4.5 pp ECE gap of §31 means building three storeys on a 0.2σ displacement.

**How many tokens it would take (this corrects the optimistic estimate written in v5.5)**: the full wikitext-2 test split is about 245k tokens, i.e. 479 chunks, which brings the single-model SE to 0.32/√479 ≈ 0.0146 and the unpaired difference SE to about 0.021 — only 1.1σ for 0.0225 nats, so **running the whole split is still not enough**. Two ways out: (a) extend to about 800k tokens (2σ needs SE ≤ 0.011 unpaired); or (b) switch to a paired design, computing per-chunk differences on identical text, where the two models are strongly correlated and the paired SE drops well below 0.021 — the full split might then suffice, but a paired SE needs per-chunk values, and the existing logs only kept cumulative ones, so it means a re-run. Neither was done.

### 32.3 Step two: on the task distribution, the sharpness is real but buys nothing

PPL is a corpus average, and it can be lowered by improvements that have nothing to do with understanding, such as compressing high-frequency function words harder. The proper scores on the same 500 MMLU items (four options renormalised) tell a different story:

| Voice | Accuracy | NLL | Brier | NLL after scaling | Brier after scaling | T |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| v1 | 67.80% | 1.0020 | 0.4741 | 0.8695 | 0.4453 | 1.83 |
| n2 (Terse) | 68.40% | 0.8706 | 0.4185 | 0.8183 | 0.4103 | 1.52 |
| m1p (Flat) | 69.20% | 0.8717 | 0.4004 | 0.8309 | 0.3992 | 1.44 |

v1 is worst on all three at once: accuracy 0.6–2.2 pp lower, NLL 0.13 nats higher, Brier 0.055–0.074 higher. **That is the textbook shape of "sharpness up, resolution not up"**: it pushes probability to extremes without being right any more often. Strictly speaking, v1 is not "PPL too low" but "**sharper on one corpus, and sharper *and* wronger on another**" — the first is the PPL reading, the second the calibration reading, and the two should not be merged.

### 32.4 Strip the scalar and little is left

A single temperature (2-fold CV, fit on even items, evaluate on odd, and vice versa) pulls v1's NLL from 1.0020 to 0.8695, recovering 0.1325 nats; against n2 it is still +0.051 and against m1p +0.039. That is:

- roughly **seven tenths** of v1's proper-score deficit is a **scalar that can be divided out** — not "it knows less", but "its whole distribution is set one notch too cold";
- the remaining **0.04 nats** is the shape difference, the same magnitude as the "where the errors sit" split in §31 (16% vs 6% of errors hidden at ≥0.9).

This split decides the remedy: **if "too low" holds at all, the main term is an uncalibrated temperature, not weights that lost something.** Weight-level fixes (changing the layer table, recovery training) cannot touch those 0.09 nats; dividing by 1.83 can.

### 32.5 A by-product: one layer swap, three statistics, one order of magnitude apart

v1 removes `{9,10,15,16,17,28,29,31}`; n2 removes `{9,10,15,16,17,28,31,46}` — **a single swap, 29 for 46**, with an identical budget (8 layers / 14 full attention). How the three statistics respond to that one perturbation:

| Statistic | v1 vs n2 | Reading |
| :--- | ---: | :--- |
| MMLU | 339 vs 342 (3 items / 0.6 pp, paired p = 0.81) | noise |
| PPL@512 | 11.2064 vs 11.4616 (−0.0225 nats, t −0.14) | noise |
| ECE (15 equal-mass) | 12.15% vs 7.65% (+4.50 pp) | robust across binnings, see below |

The ECE gap under six binnings (paired bootstrap, 2000 resamples):

| Binning | v1 − n2 | 95% CI | Contains 0 |
| :--- | ---: | :--- | :--- |
| 10 equal-mass | +4.20 pp | [+1.08, +7.87] | no |
| 15 equal-mass | +4.50 pp | [+0.95, +7.55] | no |
| 20 equal-mass | +3.20 pp | [+0.25, +7.35] | no |
| 30 equal-mass | +3.67 pp | [−0.21, +6.85] | **yes** |
| 10 equal-width | +5.47 pp | [+1.93, +8.47] | no |
| 20 equal-width | +5.35 pp | [+1.63, +7.82] | no |

Five of six exclude 0; only the 30-bin equal-mass case (~17 items per bin) straddles it, and paired bootstrap at that granularity is itself unreliable, so it is not a counterexample. The 4–5 pp gap is therefore **broadly robust but not set in stone** — write "robust", not "certain".

The sensible reading is not "layer 29 carries calibration" but: **calibration (ECE) is a high-gain statistic under small perturbations of the layer table, while accuracy and PPL are low-gain.** The same perturbation is amplified to 4.5 pp in ECE and to 3 items in MMLU. Hence a methodological conclusion: **ECE cannot serve as the objective for choosing a layer table** (it will fit noise), only as an after-the-fact check; and conversely, a 4 pp ECE difference at release should not be read as "one layer's worth of capability missing".

### 32.6 Verdict

- **"v1's PPL went too low" does not hold** — the "drop" itself sits inside 0.2σ, so the premise collapses.
- **What does hold is a weaker, actionable statement**: v1's distribution is uniformly sharper (T 1.83 against 1.44–1.52 for the other two), and that sharpness does not convert into accuracy on the task distribution, only into overconfidence (16% of its errors sit at ≥0.9).
- **Two levels of remedy**: if logits are under your control, divide by 1.83 (or 1.84 to match the teacher) and recover seven tenths of the deficit; if you do not want this voice at all, use n2 / m1p.

### 32.7 What would actually settle "too low"

1. **Split the NLL by position (function words vs content words).** Half the tokens in wikitext are high-frequency function words, and ternary quantisation collapses there most easily. If v1's advantage is entirely in function words, it is "compressing the easy part harder", unrelated to understanding — zero cost, most likely to settle it, not done.
2. **Extend to 800k tokens, or switch to a paired design.** See the correction in 32.2: the full 245k split is not enough.
3. **Change the corpus.** Recompute PPL on MMLU-style text built from question stems plus options; if v1 is no longer lowest, or is highest, the wikitext advantage is corpus-specific.
4. **Calibration on the generation side.** Every ECE here is four-way decision calibration; sequence-level confidence (per-token entropy, sequence scoring) was not collected, so whether the overconfidence takes the same form in generation is unknown.

### 32.8 Relation to §28.2 and §31

§28.2 says PPL measures concentration for this family; §31 says the ECE differences between the six voices are mostly one scalar with "where the errors sit" leftover; §32 joins them: **higher concentration implies overconfidence, but the "higher" itself does not stand on 4k tokens.** The three sections agree and nothing needs re-editing. The one correction is the optimistic "250k tokens" estimate in 32.2 — that was wrong, the full split is not enough either, and it is flagged in the text.

