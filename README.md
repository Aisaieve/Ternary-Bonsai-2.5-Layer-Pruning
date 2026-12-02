# Ternary-Bonsai-2.5 Layer Pruning Report (v3)

> **Base:** `prism-ml/Ternary-Bonsai-2.5-27B-gguf` (PTQ1_0, 64 layers, 26.90 B, 5.58 GiB)
> **Artifacts:** 24B (56 layers), 22B (52 layers), and their respective aligned uncensored LoRAs
> **Environment:** Windows / i7-12650H / 15.8 GB RAM / RTX 4060 Laptop 8 GB
> **Runtime:** PrismML llama.cpp fork, HEAD `43f31f400`, build `b12262`
> **Corpus:** wikitext-2-raw v1 test split
> **Date:** 2026-12-02 (v3) · v3.2 addendum: §19 whole-cycle selection measured, §20 deeper scatter measured

---

## 1. Conclusions and Summary Table

| | 27B Baseline | 24B | 22B |
| :--- | ---: | ---: | ---: |
| Layers / Parameters | 64 / 26.90 B | 56 / 23.85 B | 52 / 22.32 B |
| Full-attention layers | 16 | 14 | 14 |
| KV layers whose cost grows with length | 16 | 14 | 14 |
| Size | 5.58 GiB | 4.95 GiB | 4.63 GiB |
| PPL@512 (original corpus) | 11.9228 | 10.9322 | 11.7378 |
| PPL@2048 (original corpus) | 12.7244 | 10.1151 | 11.2273 |
| tg128 decode | 28.65 ± 1.37 t/s | 34.70 ± 1.40 t/s (+21.1%) | 36.13 ± 1.45 t/s (+26.1%) |
| pp512 prefill | 414.89 ± 15.40 t/s | 584.43 ± 30.45 t/s | 573.74 ± 44.72 t/s |
| KLD (27B ‖ model) @512 | −0.000000 (self) | 0.2545 ± 0.0099 | 0.3597 ± 0.0117 |
| top-1 agreement @512 | 99.951% (self) | 78.53% | 74.27% |
| HellaSwag 400 | 75.75% | 71.00% | 66.25% |
| MMLU 500 (zero-shot) | 71.40% | 67.80% | 59.40% |

Seven conclusions:

1. **Size and throughput are net wins, and long-context cost drops too.** 24B saves 11.3% in size and decodes 21.1% faster; 22B saves 17.0% and is 26.1% faster. Only full-attention layers carry the part of the KV cache that grows linearly with sequence length: the teacher has 16 such layers (3, 7, …, 63), while 24B and 22B each keep only 14 — of the 8 layers removed, indices 15 and 31 are themselves full-attention layers, so dropping them is not merely "losing two ordinary layers." Per-token long-context KV cost is therefore *lower* than the teacher's, not equal. VRAM footprint and maximum runnable context length are not claimed this round.
2. **"Lower PPL" does not mean "no capability loss."** Both variants beat the 64-layer original on wikitext-2 perplexity, yet both lose points on downstream tests: 24B drops 4.75 pp on HellaSwag and 3.60 pp on MMLU (the MMLU gap is not significant, but power is only 32.5%); 22B drops 9.50 pp and 12.00 pp. The PPL advantage comes from mutually cancelling distribution softening/sharpening, not from evidence of capability.
3. **The free zone extends to 12 removed layers by PPL, but only 8 by capability.** The knowledge-side cost of 24B is unmeasurable here, which is not the same as absent: −3.60 pp, 95% CI [−0.73, +7.93] pp, and 80% power that can only detect a 6.19 pp gap — this test simply lacks the power to falsify a 4 pp loss. 22B's cost is significant and concentrated on the knowledge side: the knowledge carried by the last four removed layers is more than twice that of the first eight.
4. **Layer selection cannot be done by summing per-layer costs.** The cheapest 8 layers from the 64-layer single-layer ablation, taken together, do *worse* than Bonsai 2's 24B 8-layer pattern — layers interact, and only build-and-measure counts.
5. **What must be aligned is capability, not perplexity.** The selling point of the two variants is "8/12 layers traded for 11%/17% size, retaining 95%/83% of MMLU," not "lower PPL than the 27B."
6. **Removing one contiguous cycle does not work.** `cyc_c6c7` deletes layers 24–31 — same layer count, same parameter count, same number of full-attention layers, same file size as 24B, and PPL only 1.0% worse — yet MMLU falls to 58.20%, which is 1.2 pp *below* the 52-layer 22B (59.40%). Every one of those eight layers looked cheap in single-layer ablation; removing the whole run breaks the knowledge path. This is the most brutal case of PPL lying (§19).
7. **The removal budget stops at 8 layers; the marginal return below it is spent.** Adding just two blocks (30, 32) on top of 24B's eight gives 54 layers / 4.79 GiB: MMLU 60.60%, HellaSwag 69.25% — 7.20 pp (significant) and 1.75 pp below 24B, 1.20 pp and 3.00 pp above 22B (neither significant). Normal depreciation, not dominated by 22B, but with no interval of its own, so it stays a data point and is not released (§20).

---

## 2. Objectives and Constraints

- **Goal:** structured layer pruning on a PTQ1_0 ternary-quantized GGUF, yielding directly runnable 24B / 22B variants with controllable accuracy; the accompanying LoRA and vision module must also work.
- **Constraints:** only the GGUF is available, no bf16 source weights; PTQ1_0 is a 1.75 bpw ternary block with no backward path; the local machine has 8 GB of VRAM, so any "re-quantization" route is infeasible.
- **Therefore the only viable method is structural surgery:** delete tensors, renumber, patch metadata, and move weight bytes verbatim — not a single bit of the ternary blocks is recomputed.

### Why Rewrite the GGUF Instead of Skipping Layers at Runtime

Patching llama.cpp to skip layers at runtime was considered and rejected:

1. It does not test the real artifact — a skip-layer build differs from a真 deletion in VRAM, KV handling, and graph optimization;
2. It cannot be shipped — the deliverable is a real file;
3. Graph construction in the fork is static, and patching it is far more invasive than writing a rewrite script.

**Chosen approach: offline GGUF rewriting.** Byte-level copying → zero precision loss → one tool produces the release artifacts, and evaluation doubles as acceptance.

**Tools:** `gguf_prune.py` (de-layer rewriting) and `lora_remap.py` (LoRA index remapping), archived with the report. Core CLI: `--src/--dst/--drop/--name/--dry-run`.

---

## 3. Architecture Reconnaissance

Read from GGUF metadata:

| Key | Value |
| :--- | :--- |
| `qwen35.block_count` | 64 |
| `qwen35.embedding_length` | 5120 |
| `qwen35.feed_forward_length` | 17408 |
| `qwen35.attention.head_count / head_count_kv` | 24 / 4, `key_length=value_length=256` |
| `qwen35.attention.full_attention_interval` | 4 |
| `qwen35.context_length` | 262144 |
| SSM params | `conv_kernel=4`, `state_size=128`, `group_count=16`, `time_step_rank=48`, `inner_size=6144` |
| Tensor count | 851 (only 3 non-`blk.`: `token_embd`, `output_norm`, `output`) |

**Layer-type distribution:** every 4th layer (indices 3, 7, 11 … 63 — 16 full-attention layers) holds `attn_q/k/v/output` + `attn_q_norm/k_norm`; the other 48 layers are linear-attention SSM layers with `ssm_a/alpha/beta/conv1d/dt.bias/norm/out` + `attn_qkv` + `attn_gate`.

**Ternary format:** `prism.hadamard.` reports `block_size=1024`, `normalized-sylvester-walsh-hadamard`, `axis=input-last-dimension`, `sign_mode=explicit`, `sign_widths=[5120,6144,17408]`, `weight_names` (401 entries), `inverse_weight_names=['token_embd.weight']`, `gdn_v_grouped=True`.

### 3.1 The Single Most Important Trap

This GGUF has **no** `qwen35.attention.recurrent_layers` key. When the key is absent, the runtime derives layer types on the fly: a layer is full-attention **iff** `(i + 1) % full_attention_interval == 0`, everything else is linear attention (SSM). With 64 layers and interval 4, that yields indices 3, 7, 11 … 63 — 16 full-attention layers, exactly the rows marked `full` in the ablation table.

After removing middle layers, indices shift down. The `% 4` phase still *looks* aligned, but the physical layers no longer correspond, so the derived layout is wrong:

- **56 layers:** the rule marks 14 full layers (3, 7, 11, …, 55) — right count, wrong set. The true 14 full layers after renumbering are 3, 7, 9, 14, 18, 22, 27, 31, 35, 39, 43, 47, 51, 55 (originals 15 and 31 went out with the 16th and 32nd physical layers; the early phase shifts, the tail happens to land back on the grid).
- **52 layers:** the rule marks only 13 (last at 51); the correct count is 14 (3, 7, 9, 13, 17, 21, 23, 27, 31, 35, 39, 43, 47, 51) — the unmarked layer gets computed as an SSM.

Neither case raises an error; full attention is silently computed as SSM (or vice versa), and the result is either a load failure or garbage output.

**Fix:** write an explicit 0/1 array (56 / 52 entries) into the output file, and flag the key as "must not be dropped" on the release card.

**Good news:** the Hadamard sign table is indexed by *width* (5120 / 6144 / 17408), not by weight name, so renumbering does not affect sign data — only the `weight_names` list needs rebuilding (401 → surviving entries).

---

## 4. Tool Implementation and Forward Validation

Three pitfalls hit while writing the rewriter:

1. **Offset-table key names:** looking up offsets by the original tensor name raises `KeyError`; the *renamed* name must be used as the key.
2. **Phantom keys:** `GGUFReader.fields` mixes in three pseudo-keys — `GGUF.version`, `tensor_count`, `kv_count`. Iterating blindly writes `kv_count` three times over and aborts with `Duplicate GGUF.version`; all `GGUF.`-prefixed entries must be filtered out.
3. **Never decode and re-encode:** round-tripping ternary bit-packing through floats is unsafe — copy raw byte blocks.

**Forward validation (known-answer test):** removing layer 9 drops PPL from 11.9228 to 10.2845 (4-chunk setting). Layer 9 is one of the layers Bonsai 2 removed going 27B→24B. The method reproduces the upstream "pruning makes it better" behaviour on an upstream pruning point, i.e. the toolchain matches upstream semantics rather than merely producing something that loads.

---

## 5. Evaluation Protocol

| Item | Setting |
| :--- | :--- |
| Corpus | wikitext-2-raw v1 test (`wiki.test.raw`), unshuffled |
| Primary | `llama-perplexity -c 512 --chunks 8` (4,096 scored tokens) |
| Long-context check | `llama-perplexity -c 2048 --chunks 4` (8,192 scored tokens) |
| Runtime flags | `-ngl 99 -t 6 -fa on`, f16 KV, deterministic |
| Throughput | `llama-bench -p 512 -n 128 -ngl 99 -fa 1 -r 3` |
| Downstream | `--hellaswag --hellaswag-tasks 400`; MMLU via HF `cais/mmlu` `all/test`, `random.Random(42)`, fixed 500 questions, zero-shot letter scoring |

Two kinds of Δ are used in parallel and are, by construction, not identical:

- **Raw PPL ratio:** the two final PPLs divided;
- **Per-chunk paired Δ:** `ln(PPL_variant / PPL_baseline)` per chunk, then averaged, with cross-chunk SE. It cancels chunk-difficulty differences and is more reliable; but since PPL is a geometric mean across chunks, it can differ from the raw ratio by one or two percentage points.

---

## 6. Single-Layer Ablation (All 64 Layers)

Each row = measured PPL after deleting that one layer from the full 64-layer model. Baseline 11.9228 (`-c 512 --chunks 8`).

<details>
<summary>Expand all 64 rows</summary>

| Layer | Type | PPL after removal | ΔPPL | Δ% |
| ---: | :-- | ------: | ---: | ---: |
| 0 | ssm | 25740.2625 | +25728.3397 | +215791.09% |
| 1 | ssm | 11.5347 | −0.3881 | −3.26% |
| 2 | ssm | 12.2544 | +0.3316 | +2.78% |
| 3 | full | 11.0131 | −0.9097 | −7.63% |
| 4 | ssm | 12.2602 | +0.3374 | +2.83% |
| 5 | ssm | 11.8133 | −0.1095 | −0.92% |
| 6 | ssm | 12.7780 | +0.8552 | +7.17% |
| 7 | full | 12.2735 | +0.3507 | +2.94% |
| 8 | ssm | 12.2012 | +0.2784 | +2.34% |
| 9 | ssm | 11.8372 | −0.0856 | −0.72% |
| 10 | ssm | 11.4371 | −0.4857 | −4.07% |
| 11 | full | 11.9786 | +0.0558 | +0.47% |
| 12 | ssm | 11.3916 | −0.5312 | −4.46% |
| 13 | ssm | 11.7200 | −0.2028 | −1.70% |
| 14 | ssm | 11.2219 | −0.7009 | −5.88% |
| 15 | full | 11.9602 | +0.0374 | +0.31% |
| 16 | ssm | 11.6981 | −0.2247 | −1.88% |
| 17 | ssm | 12.4287 | +0.5059 | +4.24% |
| 18 | ssm | 12.3915 | +0.4687 | +3.93% |
| 19 | full | 12.3546 | +0.4318 | +3.62% |
| 20 | ssm | 13.0011 | +1.0783 | +9.04% |
| 21 | ssm | 11.0571 | −0.8657 | −7.26% |
| 22 | ssm | 14.3479 | +2.4251 | +20.34% |
| 23 | full | 13.7575 | +1.8347 | +15.39% |
| 24 | ssm | 10.3785 | −1.5443 | −12.95% |
| 25 | ssm | 11.0220 | −0.9008 | −7.56% |
| 26 | ssm | 12.0729 | +0.1501 | +1.26% |
| 27 | full | 11.0486 | −0.8742 | −7.33% |
| 28 | ssm | 11.6594 | −0.2634 | −2.21% |
| 29 | ssm | 10.3969 | −1.5259 | −12.80% |
| 30 | ssm | 11.4475 | −0.4753 | −3.99% |
| 31 | full | 11.0583 | −0.8645 | −7.25% |
| 32 | ssm | 10.7913 | −1.1315 | −9.49% |
| 33 | ssm | 10.4825 | −1.4403 | −12.08% |
| 34 | ssm | 11.8391 | −0.0837 | −0.70% |
| 35 | full | 12.2581 | +0.3353 | +2.81% |
| 36 | ssm | 12.8782 | +0.9554 | +8.01% |
| 37 | ssm | 12.5890 | +0.6662 | +5.59% |
| 38 | ssm | 12.2914 | +0.3686 | +3.09% |
| 39 | full | 12.0296 | +0.1068 | +0.90% |
| 40 | ssm | 12.0339 | +0.1111 | +0.93% |
| 41 | ssm | 12.1819 | +0.2591 | +2.17% |
| 42 | ssm | 11.6430 | −0.2798 | −2.35% |
| 43 | full | 12.0817 | +0.1589 | +1.33% |
| 44 | ssm | 12.6083 | +0.6855 | +5.75% |
| 45 | ssm | 11.5708 | −0.3520 | −2.95% |
| 46 | ssm | 10.8332 | −1.0896 | −9.14% |
| 47 | full | 11.9444 | +0.0216 | +0.18% |
| 48 | ssm | 11.6814 | −0.2414 | −2.02% |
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

**Extremes:**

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

**How to read it:**

- Layer 0 is untouchable — PPL 25,740, the model is dead.
- The last two layers are near-fatal (63 → 45.67, 62 → 15.00).
- Cheap layers cluster in the middle: 24–35 is one continuous redundancy block; 11 of the 12 cheapest layers network-wide fall between 12–46 (the sole exception is layer 3).

---

## 7. Deep Scan (22 Variants, Each One Built and Measured)

Not a sum of single-layer Δs — every configuration was turned into a real file and run. Paired Δ% is relative to baseline (512: 11.9228; 2048: 12.7244); negative is better.

<details>
<summary>Expand all 22 variants</summary>

| Removed | Left | Variant (removed layers) | Strategy | GiB | PPL@512 | Paired Δ%±SE | PPL@2048 | Paired Δ%±SE |
| ---: | ---: | :----------------------- | :------- | ---: | ------: | -----------: | -------: | -----------: |
| 8 | 56 | `bonsai2like`: 9, 10, 15, 16, 17, 28, 29, 31 | Bonsai 2 24B pattern | 4.95 | 10.9322 | −11.59±0.96 | 10.1151 | −15.45±2.07 |
| 8 | 56 | `ssm08`: 14, 21, 24, 25, 29, 32, 33, 46 | linear-only greedy | 4.94 | 11.3225 | −6.79±0.68 | — | — |
| 8 | 56 | `all08`: 3, 24, 25, 27, 29, 32, 33, 46 | mixed greedy | 4.95 | 11.6083 | −4.35±0.55 | — | — |
| 8 | 56 | `cyc_c6c7`: 24, 25, 26, 27, 28, 29, 30, 31 | whole-cycle block | 4.95 | 11.1149 | −10.30±1.07 | 10.3960 | −13.25±2.21 |
| 9 | 55 | `b2_10`: 9, 10, 15, 16, 17, 28, 29, 30, 31 | Bonsai 2 pattern + 1 | 4.87 | 11.0139 | −10.88±1.02 | 10.2353 | −13.96±2.27 |
| 10 | 54 | `b2_12`: 9, 10, 15, 16, 17, 28, 29, 30, 31, 32 | Bonsai 2 pattern + 2 | 4.79 | 11.3753 | −7.68±1.02 | 10.5601 | −11.24±2.27 |
| 12 | 52 | `b2_14`: 9, 10, 14, 15, 16, 17, 28, 29, 30, 31, 32, 33 | Bonsai 2 pattern + 4 | 4.63 | 11.7378 | −4.78±1.32 | 11.2273 | −5.89±2.16 |
| 12 | 52 | `ssm12`: 1, 10, 12, 14, 21, 24, 25, 29, 30, 32, 33, 46 | linear-only greedy | 4.62 | 14.9008 | +22.98±1.58 | — | — |
| 12 | 52 | `all12`: 3, 12, 14, 21, 24, 25, 27, 29, 31, 32, 33, 46 | mixed greedy | 4.63 | 12.9872 | +6.61±0.79 | — | — |
| 12 | 52 | `cyc_c6c7c8`: 24…35 (12 layers) | whole-cycle block | 4.63 | 12.3383 | +0.01±1.32 | — | — |
| 14 | 50 | `b2_16`: 9, 10, 14, 15, 16, 17, 21, 24, 28, 29, 30, 31, 32, 33 | Bonsai 2 pattern + 6 | 4.47 | 12.9561 | +5.62±1.22 | 11.9747 | +0.46±2.20 |
| 16 | 48 | `ssm16`: 1, 10, 12, 14, 21, 24, 25, 28, 29, 30, 32, 33, 42, 45, 46, 48 | linear-only greedy | 4.30 | 17.5583 | +46.73±1.86 | — | — |
| 16 | 48 | `all16`: 1, 3, 10, 12, 14, 21, 24, 25, 27, 29, 30, 31, 32, 33, 45, 46 | mixed greedy | 4.31 | 20.4330 | +63.86±3.05 | — | — |
| 16 | 48 | `cyc_c6c7c8_c11`: 24…35, 44, 45, 46, 47 | whole-cycle block | 4.32 | 15.1411 | +25.74±1.03 | — | — |
| 16 | 48 | `cyc_c6c7c8_c3`: 12, 13, 14, 15, 24…35 | whole-cycle block | 4.32 | 13.6759 | +12.02±1.28 | — | — |
| 20 | 44 | `b2_20`: Bonsai 2 pattern + 12 | Bonsai 2 pattern + 12 | 3.99 | 20.4021 | +61.02±3.60 | — | — |
| 20 | 44 | `ssm20`: 1, 5, 9, 10, 12, 13, 14, 16, 21, 24, 25, 28, 29, 30, 32, 33, 42, 45, 46, 48 | linear-only greedy | 3.98 | 50.7934 | +248.11±9.17 | — | — |
| 20 | 44 | `all20`: 1, 3, 10, 12, 14, 16, 21, 24, 25, 27, 28, 29, 30, 31, 32, 33, 42, 45, 46, 48 | mixed greedy | 3.99 | 24.9598 | +103.39±2.90 | — | — |
| 20 | 44 | `cyc_c6c7c8_c3_c11`: 12–15, 24–35, 44–47 | whole-cycle block | 4.00 | 18.0513 | +50.10±1.24 | — | — |
| 24 | 40 | `ssm24`: 1, 5, 9, 10, 12, 13, 14, 16, 21, 24, 25, 26, 28, 29, 30, 32, 33, 34, 40, 42, 45, 46, 48, 49 | linear-only greedy | 3.66 | 82.4429 | +619.54±2.38 | — | — |
| 24 | 40 | `all24`: 1, 3, 5, 9, 10, 12, 13, 14, 16, 21, 24, 25, 27, 28, 29, 30, 31, 32, 33, 34, 42, 45, 46, 48 | mixed greedy | 3.67 | 85.4665 | +487.91±6.47 | — | — |
| 24 | 40 | `cyc_c6c7c8_c3_c11_c12`: 12–15, 24–35, 44–51 | whole-cycle block | 3.69 | 32.9783 | +196.65±1.95 | — | — |

</details>

**Three takeaways:**

1. **Bonsai 2 24B pattern (8 layers):** 8 → 10.9322, 9 → 11.0139, 10 → 11.3753, 12 → 11.7378, 14 → 12.9561, 20 → 20.4021. The cliff sits between 12 and 14.
2. **Whole-cycle removal** (exactly 4 layers per cycle, keeping attention phase aligned): 8 layers → 11.1149; 12 layers → 12.3383 (paired Δ +0.01%, essentially flat); beyond that it collapses — cycle boundaries are load-bearing.
3. **Depth is not the only variable — selection is.** Remove 14 layers: Bonsai 2 pattern 12.9561; linear-only 17.5583; mixed greedy 20.4330. An order of magnitude apart, purely a function of where the budget is spent.

**Why not the "cheapest 8":** the 8 cheapest single layers are `24, 29, 33, 32, 46, 3, 25, 27`; measured as a group (`all08` 11.6083 / `ssm08` 11.3225) they are clearly worse than the Bonsai 2 pattern (10.9322). Per-layer costs do not add up — adjacent layers are coupled.

---

## 8. Long-Context Recheck (`-c 2048`)

| Model | 512 | 1024 | 1536 | 2048 | Final |
| :--- | --: | ---: | ---: | ---: | ---: |
| 27B baseline (64 layers) | 9.6093 | 11.1805 | 11.8123 | 12.7244 | 12.7244 |
| 24B (56 layers) | 8.2773 | 9.7188 | 10.1406 | 10.1151 | 10.1151 |
| 22B (52 layers) | 9.1880 | 10.8157 | 11.3550 | 11.2273 | 11.2273 |

Conclusion holds: 24B's advantage *grows* with context (−15.45%), 22B stays negative (−5.89%). The 14-layer `b2_16` is already at break-even on the 2048 setting (+0.46%), consistent with its 512 result (+5.62%) — 14 layers is where you start paying.

---

## 9. Where the Free Zone Ends

| Layers removed | 512 paired Δ | 2048 paired Δ | Verdict |
| ---: | ---: | ---: | :--- |
| 8 | −11.59% | −15.45% | Free, with headroom |
| 9 | −10.88% | −13.96% | Free |
| 10 | −7.68% | −11.24% | Free |
| 12 | −4.78% | −5.89% | End of the free zone |
| 14 | +5.62% | +0.46% | Payment begins |
| 20 | +61.02% | — | Collapse |

**Selection logic:** 24B is the "good review" point, 22B is the "edge" point. Both are offered — pick by VRAM budget and accuracy requirement rather than betting on a single configuration.

**Caveat:** every judgment above is PPL-based. Once downstream capability is added (§12), the table must be read on two separate axes — free to 12 layers by PPL, free only to 8 layers by capability.

That 8 is not a conservative guess; it sits on a knee. In the same scatter family, removing two more blocks (54 layers, §20) costs 7.20 pp of MMLU immediately, while going from 10 to 12 layers costs only 1.20 pp more. Layers 8→10 are the steepest stretch of the curve: 24B stands right on the knee, and everything below it is depreciation rather than free.

---

## 10. LoRA Remapping and the Vision Module

### LoRA: no recomputation, but strength must be compensated

The upstream adapter (AtomicChat, Apache-2.0) is a rank-1 residual projection: 64 layers × 2 sites = 128 sites. Remapping rule: sites belonging to removed layers are dropped, surviving sites are renumbered → 112 for 24B, 104 for 22B.

**Why recomputation is unnecessary:** each site's A-matrix derives from that layer's own folded weights, and pruning is pure byte-movement — surviving layer weights are bit-identical, so the surviving A/B still point at exactly the same direction.

**The cost:** strength decays linearly with site count. To match an effective upstream strength of 1.25, use 1.43 for 24B and 1.54 for 22B.

**Refusal behaviour is neither measured nor intended to be measured.** Upstream reports 24/24 → 0/24 on the 27B, but the pruned variants have 112/104 sites instead of 128, so extrapolation does not hold. The release ships only a 50-question probe protocol for third-party reproduction, with no numbers attached.

### Vision tower: generic, not derived

Both mmproj files are CLIP-architecture; all 334 tensors are vision blocks + projector, containing no language decoder layers — there is nothing to prune. The only interface projects visual features into text-embedding space, and its width of 5120 exactly equals the language model's `embedding_length`, independent of language-stack depth.

So the 27B mmproj works as-is for 24B / 22B; no "24B-specific vision module" exists or is needed.

**Evidence boundary:** measurements cover two depths (56 layers with Q8_0, 52 layers with BF16), but only one projector per depth — not a full 2×2 matrix.

---

## 11. Distribution Fidelity: KL Divergence and Token Agreement

PPL only says "how confused on average", not "how far from the teacher". This section measures distribution distance directly.

**Method** — the fork's built-in two-pass flow, so both models are never resident at once (8 GB cannot hold them together):

- The teacher runs first with `--save-all-logits`, dumping log-probabilities at every scored position as uint16 fixed-point (vocab 248,320, with scale/offset): 966 MB for the 512 window, 2.03 GB for the 2048 window.
- The student then runs `--kl-divergence --kl-divergence-base <teacher file>`.
- Direction is KL(teacher ‖ student), weighted by the teacher's distribution; `Same top p` is the argmax agreement rate.
- Scoring covers only the second half of each chunk (`n_ctx/2 … n_ctx−1`): 512 window → 255 positions × 8 = 2,040 tokens; 2048 window → 1,023 × 4 = 4,092 tokens.

**Corpus note:** the original `wiki.test.raw` was lost on this machine; it was rebuilt from the HF `Salesforce/wikitext` parquet (1,292,013 B / 4,358 lines vs. the official 1,290,590 B). All three models run on the same corpus and the same tokens, so horizontal comparison is strictly valid — but absolute PPL shifts (27B 12.1476, 24B 11.2064, 22B 11.9528 @512), so numbers in this section must **not** be mixed with the 11.9228 series in §1/§7/§8.

| Window | Model | PPL | KLD (27B ‖ model) | top-1 agreement | Median KLD |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 512×8 | 27B (self-check) | 12.1476 | −0.000000 | 99.951% | −0.000000 |
| 512×8 | 24B | 11.2064 | 0.2545 ± 0.0099 | 78.53 ± 0.91% | 0.1251 |
| 512×8 | 22B | 11.9528 | 0.3597 ± 0.0117 | 74.27 ± 0.97% | 0.1948 |
| 2048×4 | 27B (teacher) | 12.1673 | — | — | — |
| 2048×4 | 24B | 10.2600 | 0.4412 ± 0.0129 | 75.68 ± 0.67% | 0.2003 |
| 2048×4 | 22B | 11.4802 | 0.5442 ± 0.0138 | 72.17 ± 0.70% | 0.2752 |

**KLD percentiles (512 window):**

| Percentile | 24B | 22B |
| :--- | ---: | ---: |
| 99.9% | 4.5725 | 4.4485 |
| 99.0% | 2.0499 | 2.6863 |
| 95.0% | 0.9020 | 1.2741 |
| Median | 0.1251 | 0.1948 |
| 1.0% | 0.0003 | 0.0004 |
| Max | 6.5824 | 6.1414 |

**Δp** (student prob − teacher prob): 24B mean −2.05%, median −0.08%, RMS 11.78%; 22B mean −3.12%, median −0.13%, RMS 13.97%.

**Three readings:**

1. **The control proves the pipeline is clean.** 27B against itself gives KLD −0.000000 and 99.951% agreement; the remaining 0.049% (1 position in 2,040) is uint16 rounding — the methodological floor.
2. **Lower PPL but clearly non-zero KLD.** The divergence is "median nearly unchanged, tail very deep": on most tokens the models agree, disagreement concentrates in a few positions. That is exactly where the PPL cancellation happens.
3. **22B's cost is stably measurable.** Versus 24B: KLD +41% (512) / +23% (2048), agreement down 4.3 / 3.5 pp; both worsen as context grows — errors accumulate.

---

## 12. Downstream Capability: HellaSwag 400 and MMLU 500

**Protocol.** Both benchmarks use the fork's built-in evaluator, and all three models consume the identical question files, enabling per-question paired tests.

- **HellaSwag:** `--hellaswag --hellaswag-tasks 400` on the full validation set (10,042 questions). The sampling seed is hard-coded in source (`std::mt19937 rng(1)`), so all three models see the same 400 questions in the same order. Metric: `acc_norm`.
- **MMLU:** `--multiple-choice` requires a self-built binary question bank. Source is HF `cais/mmlu` `all/test` (14,042 questions / 57 subjects); `random.Random(42)` shuffle, first 500 questions, answer distribution A/B/C/D = 110/134/118/138 (near-uniform, ruling out a letter-guessing artefact). Prompt = stem + `A./B./C./D.` options + `Answer:`; score the four single-token letters by length-normalized log-likelihood, take argmax. Zero-shot, no exemplars.
- **Flags:** `-c 1024 -ngl 99 -fa on -t 6`; per-model runtime ≈280–300 s (HellaSwag), 195–236 s (MMLU).

| Benchmark | 27B | 24B | 22B |
| :--- | ---: | ---: | ---: |
| HellaSwag 400 correct | 303/400 | 284/400 | 265/400 |
| Accuracy [95% CI] | 75.75% [71.32, 79.69] | 71.00% [66.37, 75.23] | 66.25% [61.48, 70.71] |
| Δ vs teacher / retention | — | −4.75 pp / 93.7% | −9.50 pp / 87.5% |
| MMLU 500 correct | 357/500 | 339/500 | 297/500 |
| Accuracy [95% CI] | 71.40% [67.29, 75.19] | 67.80% [63.58, 71.75] | 59.40% [55.04, 63.62] |
| Δ vs teacher / retention | — | −3.60 pp / 95.0% | −12.00 pp / 83.2% |

**Paired tests** (McNemar with continuity correction; "unique correct" = questions the first gets right and the second gets wrong : the reverse):

| Comparison | HellaSwag agreement | Unique correct | χ² | p |
| :--- | ---: | ---: | ---: | ---: |
| 27B vs 24B | 94.2% | 21 : 2 | 14.09 | 1.8×10⁻⁴ |
| 24B vs 22B | 94.8% | 20 : 1 | 15.43 | 8.6×10⁻⁵ |
| 27B vs 22B | 89.5% | 40 : 2 | 32.60 | 1.1×10⁻⁸ |

| Comparison | MMLU agreement | Unique correct | χ² | p |
| :--- | ---: | ---: | ---: | ---: |
| 27B vs 24B | 75.6% | 70 : 52 | 2.37 | 0.124 (n.s.) |
| 24B vs 22B | 79.6% | 72 : 30 | 16.48 | 4.9×10⁻⁵ |
| 27B vs 22B | 69.6% | 106 : 46 | 22.90 | 1.7×10⁻⁶ |

**Holm step-up correction** across all six comparisons (family-wise α = 0.05):

| Comparison | Benchmark | Unique correct | Raw p | Holm p | Verdict |
| :--- | :--- | ---: | ---: | :--- | :--- |
| 27B vs 24B | HellaSwag 400 | 21 : 2 | 1.7e-4 | 3.5e-4 | significant |
| 27B vs 24B | MMLU 500 | 70 : 52 | 0.124 | 0.124 | not significant |
| 24B vs 22B | HellaSwag 400 | 20 : 1 | 8.6e-5 | 2.6e-4 | significant |
| 24B vs 22B | MMLU 500 | 72 : 30 | 4.9e-5 | 2.0e-4 | significant |
| 27B vs 22B | HellaSwag 400 | 40 : 2 | 1.1e-8 | 6.8e-8 | significant |
| 27B vs 22B | MMLU 500 | 106 : 46 | 1.7e-6 | 8.5e-6 | significant |

For the two cells with only 1–2 discordant pairs, the continuity-corrected χ² is conservative; exact binomial tests give HellaSwag 27v24 p = 6.6×10⁻⁵, 24v22 p = 2.1×10⁻⁵, 27v22 p = 4.1×10⁻¹⁰ — conclusions only get stronger.

**It's a precision difference, not two destinies.** SE is 1.20 pp on HellaSwag and 2.21 pp on MMLU, a ratio of 1.84. So −4.75 pp on HellaSwag is a 4σ event (4.75/1.20), while −3.6 pp on MMLU is only 1.6σ (3.60/2.21). This is not "reasoning dropped but knowledge held" — it is the same data yielding two verdicts at two different precisions.

**Five readings:**

1. **24B, knowledge side:** no significant degradation measured — but that is not "free". MMLU −3.60 pp, p = 0.124, agreement 75.6% (70 : 52 unique). The power of this test has to be stated plainly: at this discordance rate, n = 500 has only ≈32.5% power against a true 3.6 pp loss; the 80%-power MDE is 6.19 pp (6.4 pp with continuity correction), and the 95% CI on the gap is [−0.73, +7.93] pp — the data is equally compatible with "it dropped 8 points". So the defensible statement is "not significant on MMLU", not "knowledge came free". Judging this tier properly needs the full 14,042-question test set, where the detectable floor falls to ≈1.2 pp. The HellaSwag side has 99.7% power and MDE ≈3.36 pp, so −4.75 pp is a hard result — a conclusion, not noise. Knowledge-heavy workloads (RAG, QA, structured extraction) can still take this tier, with that caveat attached.
2. **Where 22B pays is knowledge, not grammar.** MMLU −12.0 pp (83.2% retained) vs HellaSwag −9.5 pp (87.5% retained): going 56 → 52 layers costs memory before it costs fluency. Both gaps clear the 6.19 pp floor, so 22B's verdict is not power-limited.
3. **The free zone must be stated per metric:** PPL says 12 layers, capability says 8. These do not contradict each other — they measure different things, and "free" in both cases means "no cost detected", never "cost disproven".
4. **PPL cannot vouch for capability.** 24B's PPL is 11.6% lower than the teacher's while its MMLU is 3.6 pp lower, and roughly every fifth greedy-decoded token differs from the teacher.
5. **Only 2 of the 22 variants have downstream data.** Significance in this section attaches solely to `bonsai2like` (24B) and `b2_14` (22B) — not to the whole §7 table.

---

## 13. Why No White-Box Recovery / No Training

GPTQ/Marlin-style per-layer white-box recovery (least-squares fitting each layer to a full-precision teacher, adjusting only the quantization grid) is not applicable: PTQ1_0 ternary is jointly optimized with a Hadamard rotation, so per-layer least squares has no closed form; and the local machine cannot hold both a bf16 teacher and an 8 GB VRAM budget.

So no recovery training was done. The reasons are two hard facts: **no trainable weights** (GGUF only, PTQ1_0 has no backward path) and **insufficient compute** (8 GB 4060).

One earlier argument needs correcting: the claim that "24B already beats the teacher on PPL, so this is redundancy removal rather than damage" does not survive the added tests. PPL really is lower; capability really is degraded (HellaSwag −4.75 pp, MMLU −3.60 pp); KLD really is significantly non-zero. The PPL edge cannot serve as evidence of "no damage."

The conclusion is unchanged — only the reasoning is. And the 12 pp MMLU gap of 22B is precisely what says recovery training would be worth having; this generation simply cannot obtain bf16 source weights.

---

## 14. What Was Not Tested, and the Risks

**Position for this round:** the items below will not be additionally tested; release artifacts will label them "not tested / not claimed" rather than leaving blanks. Unifying principle — anything unmeasurable must be stated as unmeasured; gaps in a release hurt credibility more than a missing data point.

- **Downstream coverage is thin — thinner than it looks.** HellaSwag 400 and MMLU 500 have been added (zero-shot, letter scoring; absolute numbers are not comparable to 5-shot leaderboards), but code, tool use, instruction following, long-context retrieval, and refusal behaviour are all untested. Of the 22 deep-scan variants, only 4 entered the downstream table (24B, 22B, `cyc_c6c7`, `b2_12`); the other 18 carry PPL only, so their ordering must not be read as a capability ranking. The PrismML card's τ²-Bench / SWE-bench figures belong to the 64-layer teacher and cannot be extrapolated — assume degradation on such tasks exceeds the PPL/MMLU deltas.
- **Refusal behaviour:** untested, and deliberately so. The uncensored adapter ships, but refusal and harmful-output rates for the pruned variants are unknown; upstream's 24/24 → 0/24 on the 27B cannot be extrapolated (sites drop 128 → 112/104, and per-tier behaviour at matched scale differs). The card provides a 50-question probe protocol so third parties can reproduce the number under the same metric; no number is attached.
- **Single sampling pass.** 95% CIs at 400/500 questions are ≈±4 pp; the "significant / not significant" calls in §12 are paired-test results, not repeated-run results. 24B's MMLU CI is [−0.73, +7.93] pp — this test cannot falsify a 4 pp loss, and "not significant" ≠ "no cost".
- **Single English corpus, two context lengths.** wikitext-2 is small and homogeneous: fine for language modelling, not for long-range behaviour.
- **Sampling correlation: now measured once, and the answer is negative.** `cyc_c6c7` (whole-cycle removal of layers 24–31) reads −10.30% @512 and −13.25% @2048, apparently comparable to the Bonsai 2 pattern; with downstream added it lands at MMLU 58.20% / HellaSwag 67.25%, fully dominated by 22B (§19). The rank correlation was only n=3, ρ=−0.50, p≈0.67 — never a basis for selection, and now no longer a guess.
- **Only PTQ1_0 packaging** — no PQ2_0 / Q2_0 / MLX builds. On the MLX side a collaboration entry point is left, with no commitment.
- **22B is an edge point with no margin;** when in doubt, take 24B.
- **If these GGUFs are ever modified again,** `qwen35.attention.recurrent_layers` must be preserved, or type mismatch and garbled output follow (§3.1).

---

## 15. File List and Hashes

| File | Size | SHA-256 |
| :--- | ---: | :------ |
| `Ternary-Bonsai-2.5-24B-PTQ1_0.gguf` | 4.95 GiB (5,315,520,288 B) | `8b722d91e5c9a4b081811b2aa80955b904a41acf2c22f279b6864ff1f66cc1ce` |
| `Ternary-Bonsai-2.5-22B-PTQ1_0.gguf` | 4.63 GiB (4,971,940,192 B) | `4005e5ac5a25684d836870be9dae70dd02e4a00c5ec07b47caf5161847714c5c` |
| `Ternary-Bonsai-2.5-54L-b2_12-PTQ1_0.gguf` (data point, not released) | 4.79 GiB (5,143,730,240 B) | `6e9085723dcb7c9ff04d097b9820a7839b48ce13bf571d3a2ed1bd083472ce3f` |
| `Ternary-Bonsai-2.5-24B-Uncensored-LoRA.gguf` | 7.23 MiB | `25eb0bd61b81389f9f427f6782e9d350b6437ac25b27a0449ab662774d8b48ff` |
| `Ternary-Bonsai-2.5-22B-Uncensored-LoRA.gguf` | 6.72 MiB | `1c755c03fc8837c3e6ddaa4e81362d02ffc5ed5c39505b78c1822d5f24c64103` |

Hashes were recomputed after moving the files and match the values recorded at creation (PPL reproduction also matches, confirming lossless copying).

---

## 16. Reproduction Steps

```text
1) Environment: PrismML llama.cpp fork, CUDA build; gguf-py on PYTHONPATH
2) Corpus: wikitext-2-raw-v1 test -> wiki.test.raw
3) Baseline: llama-perplexity -m 27B.gguf -c 512 --chunks 8 -ngl 99 -t 6 -fa on   -> 11.9228
4) Single-layer scan: --drop N one layer at a time, build, same PPL setting -> layer_ablation.csv
5) Deep scan: build 22 --drop combinations -> explore_results.json (512) / explore_ctx2048.json (2048)
6) Finalize: 24B removes [9,10,15,16,17,28,29,31]; 22B removes [9,10,14,15,16,17,28,29,30,31,32,33]
   When writing, must: renumber + block_count + rebuild prism.hadamard.weight_names + explicit recurrent_layers
7) Acceptance: PPL reproduction, deterministic generation, llama-bench, mtmd vision, LoRA site hit
8) Distribution fidelity: 27B dumps log-probs (--save-all-logits) -> each variant --kl-divergence --kl-divergence-base
   NOTE: after the corpus rebuild the metric shifts (27B 12.1476); do not mix KLD numbers with PPL from steps 3-5
9) Downstream: --hellaswag --hellaswag-tasks 400 (seed hard-coded -> identical questions across models)
   MMLU: cais/mmlu test, fixed 500 questions -> self-built binary bank -> --multiple-choice --multiple-choice-tasks 500
   NOTE: on Windows, text-mode -f truncates the binary question bank (0x1A / CRLF); add a binary read path
10) Release: four model cards (HF English 24B/22B, ModelScope Chinese 24B/22B); rewrite the test-data section from §11/§12
```

---

## 17. Legal and Licensing

- The main model inherits Prism ML's Apache-2.0. §4(b) requires declaring modifications; carry NOTICE along; §6 does not grant trademark rights — so state explicitly that this is **not** an official Prism ML release and implies no endorsement.
- The LoRA upstream is AtomicChat, Apache-2.0 confirmed and redistributable; attribution must be kept, modifications declared, licence pinned to the version actually used.
- Uncensored models carry jurisdictional risk (EU AI Act obligations, US/UK content regulation, domestic generative-AI rules), platform AUP exposure, and "provider"-status compliance issues when serving externally. This section is not legal advice.
- On release, also store `NOTICE.txt` at the repository root, alongside `LICENSE`.

---

## 18. Revision History and Self-Correction

### 18.1 An Argument That Got Overturned

See §13. An earlier draft used "24B already beats the teacher on PPL, so this is redundancy removal rather than damage" to justify skipping recovery training. The added tests strike that out: PPL really is lower, capability really is degraded, KLD really is significantly non-zero. The conclusion survives; the reasoning had to change — no training because there are no trainable weights and not enough compute, *not* because "it's already better than the teacher."

A sibling issue: v1 read the PPL drop as "capability retained"; v2 retracted it; v3 sharpened it into "this is log-likelihood, and says nothing about capability."

### 18.2 A Standing Rule on Tone

All four cards follow one rule: **only print numbers that were actually measured.** v2 replaced "PPL lower than the teacher" with capability retention; v3 further downgraded three spots that *sounded* measured but were not — VRAM footprint and runnable length moved to a declaration section with no numbers, the refusal probe keeps protocol only, and the vision tower is stated as "one pairing per depth" rather than a matrix.

### 18.3 What Was Explicitly Not Done This Round

1. No 5-row VRAM matrix (5 rows × nvidia-smi peak + tg128). Release cards declare nothing; the report follows.
2. No 50-question refusal probe — protocol only, for third-party reproduction.
3. ~~No downstream for `cyc_c6c7`.~~ Done, and the answer is negative: MMLU 58.20%, HellaSwag 67.25%, dominated by 22B. See §19 — this item moves from "not doing" to "done, no need to redo".
4. No three charts.
5. Nothing beyond the 22B vision pairing. The vision conclusion is stated as "one pairing per depth + a structural argument".

### 18.4 v3.2 Addendum

Two experiments that had been listed as "explicitly not done" were run after all, both at the layer-selection level: whole-cycle removal of 24–31 (§19) and two extra blocks on top of 24B down to 54 layers (§20). Neither produces a new tier — the first is discarded and its file deleted, the second is kept only as a data point. Together they turn "the budget stops at 8 layers" from an observation into a knee with a measured slope.

Three corrections came with them: §14 "only 2 of 22 variants have downstream" → 4; §14 "`cyc_c6c7` has no downstream, no capability claim" → "measured, negative"; §18.3 item 3 struck through.

---

## 19. Whole-Cycle Layer Selection, Measured: `cyc_c6c7` (24–31 removed, discarded)

In the §9 deep scan `cyc_c6c7` read −10.30% @512 / −13.25% @2048, the same band as Bonsai 2's pattern, but PPL only. This round it got the full battery on the same corpus. The answer is no.

### 19.1 Structure

| Item | 24B (Bonsai 2 pattern) | 24B v2 (`cyc_c6c7`) |
| :--- | ---: | ---: |
| Blocks removed | 9, 10, 15, 16, 17, 28, 29, 31 | 24, 25, 26, 27, 28, 29, 30, 31 |
| Layers | 56 | 56 |
| Tensors | 745 | 745 |
| linear / full attention | 42 / 14 | 42 / 14 |
| File size | 5,315,520,288 B | 5,315,520,288 B |
| SHA-256 | `8b722d91…f66cc1ce` | `27aa6af1…e1426000` |

The two files are byte-identical in size (each drops 6 SSM + 2 full layers) but differ in content, so identity can be checked by SHA-256 only — never by size. Equal volume says nothing about equal cost.

### 19.2 Numbers

| Metric | 27B | 24B | 24B v2 | 22B |
| :--- | ---: | ---: | ---: | ---: |
| PPL@512×8 | 12.1408 | 11.2064 | 11.3186 (+1.00%) | 11.9528 |
| PPL@2048×4 | — | 10.2600 | 10.5470 (+2.80%) | 11.4802 |
| KLD@512 | −0.000000 | 0.2545 | 0.3081 ± 0.0104 | 0.3597 |
| top-1 agreement | 99.951% | 78.53% | 75.49% | 74.27% |
| HellaSwag 400 | 75.75% | 71.00% (284/400) | 67.25% (269/400) | 66.25% |
| MMLU 500 | 71.40% | 67.80% (339/500) | 58.20% (291/500) | 59.40% |
| pp512 / tg128 | — | 405.5 / 27.33 | 453.0 / 29.26 | — |

The teacher row uses this batch's 12.1408 (§11 quotes 12.1476 from an earlier teacher run on the same rebuilt corpus — 0.05% apart, irrelevant to every comparison and percentage here).

Unpaired tests (v1's per-question logs are gone, so this is the conservative route; SE is roughly twice the paired one): MMLU −9.60 pp, SE 3.04 pp, z = 3.16, p = 0.0016; HellaSwag −3.75 pp, SE 3.26 pp, z = 1.15, p = 0.25 (not significant); 22B vs v2 on MMLU +1.20 pp, p = 0.70; KLD +0.0536, z = 3.72, p = 0.0002.

### 19.3 Reading

PPL hides the loss again, and more thoroughly than it did for 24B: only 1.00% worse, so on perplexity alone this variant would be called "equivalent to 24B" — while MMLU is down 9.60 pp, KLD up 21%, top-1 agreement down 3.0 pp.

The shape is exactly 22B's: fluency holds (HellaSwag −3.75 pp, undetectable unpaired), knowledge breaks (MMLU −9.60 pp). The plausible mechanism is that 24–31 forms a middle stack for knowledge retrieval; in single-layer ablation the neighbours compensate for each other, and removing the whole run leaves nothing to compensate.

It is dominated outright by 22B: MMLU 58.20% is 1.20 pp below the 52-layer 22B, at 0.32 GiB more size.

This is also the second counter-example to additive per-layer cost, pointing the other way from §9: there, the cheapest 8 layers combined did worse than Bonsai 2's pattern; here, a contiguous run whose layers are *each* cheap collapses harder than removing four extra layers elsewhere. The only rule that survives both: single-layer ablation screens suspects, selection must be built and measured — no addition, no interval inference.

### 19.4 Disposition

Discarded — not released, not carded, not added to the family table; the gguf is deleted and the SHA-256 in §19.1 is kept so a future rebuild can be checked. The eval logs and teacher logits were removed along with `Bonsai\kld` in the final cleanup; every number lives in this section. Rebuild plus retest is about 10 minutes per tier:

```bat
python gguf_prune.py Bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Bonsai\Ternary-Bonsai-2.5-24B-v2-PTQ1_0.gguf ^
  --drop 24,25,26,27,28,29,30,31 --name Ternary-Bonsai-2.5-24B-v2 --label 24B
```

What it means for selection: this downgrades the entire period-boundary family. `cyc_c6c7` was already its best PPL row (−10.30%; the rest read +0.01% / +12.02% / +50.10%), and the best row fails downstream — no need to test the others. A better 8-layer set, if one exists, has to come from scatter that avoids contiguous runs.

---

## 20. Deeper Scatter: `b2_12` (54 layers, 10 removed, data point only)

After §19 killed the whole-cycle route, the scatter direction was pushed one step further: add just two blocks (30, 32) to 24B's eight and see what pushing the budget from 8 to 10 layers costs. Both extra blocks are SSM layers, so even "removing a full-attention layer" was held constant.

### 20.1 Structure

| Tier | Blocks removed | Layers | Tensors | linear / full | Size |
| :--- | :--- | ---: | ---: | ---: | ---: |
| 27B | — | 64 | 851 | 48 / 16 | 5.58 GiB |
| 24B | 9,10,15,16,17,28,29,31 | 56 | 745 | 42 / 14 | 4.95 GiB |
| `b2_12` | 9,10,15,16,17,28,29,**30**,31,**32** | 54 | 717 | 40 / 14 | 4.79 GiB |
| 22B | 9,10,14,15,16,17,28,29,30,31,32,33 | 52 | 693 | 38 / 14 | 4.63 GiB |

SHA-256 `6e9085723dcb7c9ff04d097b9820a7839b48ce13bf571d3a2ed1bd083472ce3f`; build takes about 20 seconds.

### 20.2 Numbers

| Metric | 27B | 24B | `b2_12` | 22B |
| :--- | ---: | ---: | ---: | ---: |
| PPL@512×8 | 12.1408 | 11.2064 | 11.6457 (+3.92%) | 11.9528 (−2.57% vs 54L) |
| PPL@2048×4 | — | 10.2600 | 10.7153 (+4.44%) | 11.4802 (−6.66% vs 54L) |
| KLD@512 | −0.000000 | 0.2545 | 0.303412 ± 0.010448 | 0.3597 |
| top-1 agreement | 99.951% | 78.53% | 75.735 ± 0.949% | 74.27% |
| HellaSwag 400 | 75.75% | 71.00% (284/400) | 69.25% (277/400) | 66.25% (265/400) |
| MMLU 500 | 71.40% | 67.80% (339/500) | 60.60% (303/500) | 59.40% (297/500) |
| pp512 / tg128 | — | 482.80 / 28.16 | 489.09 / 34.16 | — |

Unpaired tests: 24B − `b2_12` on MMLU −7.20 pp, SE 3.02 pp, z = 2.38, p = 0.017 (significant); on HellaSwag −1.75 pp, p = 0.59; `b2_12` − 22B on MMLU +1.20 pp (p = 0.70) and HellaSwag +3.00 pp (p = 0.36), neither significant; `b2_12` − `cyc` on MMLU +2.40 pp (p = 0.44).

### 20.3 Reading

This time it is monotone, with no collapse. Across 8 / 10 / 12 layers removed, HellaSwag reads 71.00 → 69.25 → 66.25, MMLU 67.80 → 60.60 → 59.40, size 4.95 → 4.79 → 4.63 GiB — all three lines monotone. A completely different shape from §19: v2 was a collapse at equal layer count, `b2_12` is normal depreciation for two more layers.

But the depreciation is steep, and steepest exactly at 8→10: two blocks cost 7.20 pp (significant), while 10→12 costs 1.20 pp more. 24B's eight layers sit on that knee — the next block costs a chunk, and only after that does the curve flatten. This explains §9's "cheapest 8 layers lose to Bonsai 2's pattern" and shows 24B's set is a local optimum at this budget, not a launch point for extrapolation.

It is not dominated by 22B, but it earns no interval of its own: on point estimates it is +1.20 pp MMLU, +3.00 pp HellaSwag and 2.6% / 6.7% lower PPL, so it does sit on the efficiency frontier, at 0.16 GiB more. But both advantages are inside the noise — with this data, no claim that it beats 22B can be made. Settling that 1.2 pp would need MMLU at 3000+ questions.

PPL lies for the third time, and this is its most convincing disguise: +3.9% PPL, +19% KLD, −2.80 pp top-1 all read as "fine", while MMLU is already 60.60%. Across the three tiers KLD is 0.2545 / 0.3034 / 0.3597 and MMLU is 67.80 / 60.60 / 59.40 — same direction, heavily compressed: 0.05 of KLD corresponds to 7 pp of MMLU. Hence the standing rule: PPL/KLD screen, task benchmarks decide.

Throughput: back-to-back in one batch (same machine, same session, `-r 3`), `b2_12` 489.09 / 34.16 versus 24B 482.80 / 28.16 — prefill flat, decode 21% faster. The §15 reminder stands: absolute numbers are not comparable across sessions.

### 20.4 Disposition

Not released; kept as a data point. Against 22B the +1.20 / +3.00 pp are inside the noise for 0.16 GiB more; against 24B it is clearly worse. It has no interval others cannot cover — best means 24B, smallest means 22B.

The file stays (see §15), with no LoRA: the upstream 64-layer AtomicChat adapter is no longer local, and the 24B/22B adapters were remapped against their own layer tables, so they cannot be reused. Releasing this tier would require a 54-layer site remap and retraining. Eval logs, as in §19.4, went with `Bonsai\kld`; all numbers are in §20.2.

Rebuild:

```bat
python gguf_prune.py Bonsai\Ternary-Bonsai-2.5-27B-PTQ1_0.gguf Bonsai\Ternary-Bonsai-2.5-54L-b2_12-PTQ1_0.gguf ^
  --drop 9,10,15,16,17,28,29,30,31,32 --name Ternary-Bonsai-2.5-54L-b2_12 --label 23B
```

Three strategies, one conclusion: `bonsai2like` (8 scatter layers) works and is best; `cyc_c6c7` (8 contiguous) collapses at equal budget; `b2_12` (10 scatter) depreciates normally with no marginal return left. The removal budget is therefore fixed at 8 layers / 56 layers total.
