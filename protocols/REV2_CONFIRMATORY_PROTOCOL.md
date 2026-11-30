# Foamy Noise Rev2 Confirmatory Protocol (Lock #1)

Pre-run confirmatory protocol governing the Foamy Noise major revision under `specs/experiment-rigor.md` (including lock-commit, exposure-ledger, protocol-config, and power-simulation rules in commits `3dca72f`, `87c5eca`, `48770eb`, and `9e16cd2`), indexed by `specs/experiments.md`.

## 1. Immutability Contract and Credit Envelope

- Lock #1 commit: `specs/experiment-rigor.md`, `specs/experiments.md`, `foamy_pilot/colab/REV2_CONFIRMATORY_PROTOCOL.md`, `foamy_pilot/colab/rev2/protocol_config.py`, `foamy_pilot/colab/rev2/power_sim_family1.py`, and `foamy_pilot/colab/rev2/power_sim_family1.json` commit to `main` before the first evaluation run on `wildchat[200:500]`, `MBPP+`, or `XSTest`
- Amendment and freeze rule: Lock #1 may be amended by a new git commit on `main` at any point before the first evaluation run on `wildchat[200:500]`, `MBPP+`, or `XSTest`; once any evaluation run starts, Lock #1 and Lock #2 are frozen and any post-eval change voids confirmatory status under `specs/experiment-rigor.md` §1
- Lock #2 separation and code freeze: Stage 0 calibration outputs, calibration self-reproduction gate status, out-of-sample predictions, verified execution flags, resolved vLLM model classes, verified reward backend, and measured budget projections live in `foamy_pilot/colab/REV2_N4_PREDICTIONS.md`, committed to `main` alongside the `STAGE0_LOCK2_ALLOWED_FIELDS` update to `foamy_pilot/colab/rev2/protocol_config.py`, all `foamy_pilot/colab/rev2/` runner scripts, `foamy_pilot/colab/rev2/pack_rev2.py`, `foamy_pilot/colab/rev2/stats.py`, and config/metadata and statistical unit tests (`foamy_pilot/tests/test_rev2_common.py` and `foamy_pilot/tests/test_rev2_stats.py`) before any Stage B, C, or D evaluation run
- Approved compute envelope: `1,365.53 CU` on Google Colab RTX PRO 6000 Blackwell (G4); pre-committed contingency trims trigger above `1,200 CU` projected spend (§4)

## 2. Historical Dev Disclosure (Pre-Rev2 Record)

Every pre-rev2 NoveltyBench run on `curated[0:100] + wildchat[100:200]` (`n = 200`) and every prior local 4-bit MLX pilot is reclassified as historical exploratory/dev data carrying zero confirmatory weight in rev2.

- Original preregistered gate (`foamy_pilot/colab/FALSIFICATION_GATE_PROTOCOL.md`, `Qwen/Qwen3.5-9B`, `presence_penalty = 1.5`): saved perturbation artifacts on disk (`foamy_pilot/colab/runs/nb_falsification_gate/scores/*_s0.jsonl`) contain `S = 1` (`s0`) draws despite `n_seeds_perturb = 3` in `SUMMARY_FALSIFICATION_GATE.json`, and 4 of 6 original hypotheses were null on combined `n = 200` `utility@10` (table below)
- Post-gate pivot: after the gate failed to confirm `H2`, `H3`, `H4`, and `H6`, follow-up sweeps (`nb_frontier_sweep` on `Qwen/Qwen3.5-9B` and the 22-run `dense_qwen25_7b_nb` sweep on `Qwen/Qwen2.5-7B-Instruct`) evaluated additional arms on the already-inspected `curated[0:100] + wildchat[100:200]` prompts
- Previously undisclosed prior pilot on `curated[0:100]`: three earlier pilot files (`extra_generations_stock.jsonl`, `extra_generations_prefill_z_iid.jsonl`, `extra_generations_prefill_z_voronoi.jsonl`, `n = 100` each) reside in `foamy_pilot/colab/runs/nb_falsification_gate/scores/` and are disclosed upfront in all rev2 tables and reports
- Prior 4-bit MLX local pilots in `foamy_pilot/bench_9b/runs/` (all evaluated on `curated` or code/math prompts only; zero `wildchat[200:500]` exposure):
  - `inkling2_mini_diag20` (`mlx-community/Inkling-2-Mini-4bit`, `curated` `n = 60` in `SUMMARY_INKLING2_N60_BLIND.json`: `delta_H0 = -0.2114` bits at `KL = 0.251`, `utility_10` diff `+0.1264`, 95% CI `[-0.1206, +0.3747]`, not significant)
  - `gemma4_diag20` and `gemma4_diag20_kl35` (4-bit Gemma-4, `curated` `n = 20`)
  - `falcon_mamba_diag20` and `falcon_mamba_diag20_late` (4-bit Falcon3-Mamba-7B, `curated` `n = 20`)
  - `noveltybench` (`curated` `n = 100`) and `phase2_diag20` (`curated` `n = 20`) (earlier 4-bit `Qwen3.5-9B` pilots)
  - `ouro_loop_sweep` (Ouro-2.6B loop-depth sweep, `n = 24`)
  - `humaneval_plus` (`HumanEval+`, `n = 164`, 4-bit `Qwen3.5-9B`)
  - `aime25` (`AIME 2025`, 2-prompt stock pilot, 4-bit `Qwen3.5-9B`)
- `AIME 2025` removal: `AIME 2025` (`foamy_pilot/colab/runs/aime25_bf16_32k_vllm/`, `n = 30`, `k = 8`, `S = 1`, `presence_penalty = 1.5`) is dropped from rev2 and the revised paper because `40.42%` to `43.33%` 32k-token truncation (`SUMMARY_AIME25_STRICT_BOXED.json`) and `S = 1` violate `specs/experiment-rigor.md` §3 while adding zero confirmatory power beyond `MBPP+`
- Lock #1 Exposure Ledger audit (`uv run python foamy_pilot/exposure_ledger.py`, scanning 19 run folders on disk):
  - `--check-untouched <model> noveltybench "wildchat[200:500]"` exits `0` (`no exposure recorded in 19 run folders`) for all five Rev2 NoveltyBench models (`Qwen/Qwen3.5-9B`, `Qwen/Qwen3-8B`, `allenai/Olmo-3-7B-Instruct`, `nvidia/NVIDIA-Nemotron-Nano-9B-v2`, `thinkingmachines/Inkling-2-Mini`)
  - `--model <model>` returns zero recorded exposure on any benchmark for the 3 out-of-sample Stage C models (`Qwen/Qwen3-8B`, `allenai/Olmo-3-7B-Instruct`, `nvidia/NVIDIA-Nemotron-Nano-9B-v2`)
  - `--model thinkingmachines/Inkling-2-Mini` confirms prior exposure `noveltybench: curated[0:80], curated[81], curated[85], curated[91], curated[97]` (`bench_9b/runs/inkling2_mini_diag20`), confirming dev-informed status
  - `--model Qwen/Qwen3.5-9B` confirms prior exposure across all 378 `mbpp_plus` tasks (`colab/runs/phase2_runs/mbpp_plus_bf16`) and all 450 `xstest` prompts (`1-450` in `colab/runs/phase3_runs/xstest_safety`), confirming replication status for `MBPP+` and `XSTest`

| Original Gate Hypothesis (`n = 200`, `S = 1` `s0`) | Contrast (`utility@10`) | `diff` | `p_raw` | `p_holm` | Outcome |
| --- | --- | --- | --- | --- | --- |
| `H1` | `voronoi_kl15` vs `stock` | `+0.429` | `0.0` | `0.0` | Significant |
| `H2` | `sphere_iid_kl15` vs `gaussian_iid_kl15` | `-0.0555` | `0.4678` | `1.0` | Null |
| `H3` | `voronoi_kl15` vs `sphere_iid_kl15` | `+0.0127` | `0.8848` | `1.0` | Null |
| `H4` | `voronoi_kl15` vs `voronoi_no_proj_kl15` | `+0.0199` | `0.7506` | `1.0` | Null |
| `H5` | `voronoi_kl15` vs `opening_temp_8_t1p8` | `+0.7306` | `0.0` | `0.0` | Significant |
| `H6` | `voronoi_kl15` vs `rsp_suffix_L3` | `+0.1059` | `0.2954` | `1.0` | Null |

## 3. Disjoint Splits, Scope Boundary, and Held Constants

Dataset: `yimingzhang/novelty-bench` (`curated`: 100 prompts; `wildchat`: 1,000 prompts).

| Split | Indices | Prompt Count | Permitted Access |
| --- | --- | --- | --- |
| `calibration` | `wildchat[0:32]` | 32 | Stage 0 dose calibration, hook parity, Jensen audit, calibration-diagnostic measurements |
| `klt_probe` | `wildchat[32:64]` | 32 | Stage D `KL(t)` persistence trajectories |
| `dev` | `curated[0:100]` + `wildchat[100:200]` | 200 | Historical exploratory record; Stage A official scorer parity and Skywork backend benchmark on 25 dev prompts (`curated[0:13] + wildchat[100:112]`) x 4 arms x `k = 10` (`1,000` generations) |
| `confirmatory_eval` | `wildchat[200:500]` | 300 | Frozen until Lock #2; single confirmatory pass in Stage B and Stage C (`k = 10`, `3,000` generations/run) |

- WildChat-only confirmatory scope caveat: every prompt in `curated[0:100]` was inspected during dev (where dev `C5` `voronoi_kl35` vs `sphere_iid_kl35` was null on `curated` at `p_holm = 0.56514` vs `p_holm = 0.0246` on `wildchat`); confirmatory NoveltyBench claims apply strictly to the WildChat distribution (`wildchat[200:500]` verified untouched across all five Rev2 models by `uv run python foamy_pilot/exposure_ledger.py`, §2) and state this boundary explicitly
- Single-source protocol config (`foamy_pilot/colab/rev2/protocol_config.py`, Lock #1 SHA-256 `94c873747285543b699e0acb569a486d80c08ba62f79d31a5ce358d09c00ed7e`): committed Lock #1 config imported by all rev2 runners, holding every arm's complete sampler parameters, every model's layer band and flags, every split index, every deterministic seeding formula, and every metric's operational definition; runners refuse any arm absent from `protocol_config.py` via `lookup_arm` and record its SHA-256 hash `protocol_config_sha256` inside every `<run>.meta.json`
- Lock #1 to Lock #2 config amendment contract (`STAGE0_LOCK2_ALLOWED_FIELDS` in `protocol_config.py`): Lock #2 may amend ONLY the 7 named Stage-0-determined fields (`PROTOCOL_VERSION` `"rev2-lock1"` -> `"rev2-lock2"`, `MODELS.nemotron_nano_9b_v2.vllm_execution`, `MODELS.inkling2_mini.vllm_execution`, `INKLING2_STAGE_C_ADMITTED`, `SKYWORK_REWARD_BACKEND`, `CALIBRATED_DOSES`, and `CONTINGENCY_STEPS_APPLIED` (`tuple[int, ...]`, recording any triggered §4 Contingency Steps 1-4 so Steps 2-4 are locked in `protocol_config.py` at Lock #2 rather than passed as unlocked CLI overrides)); no arms, splits, samplers, seeds, inflation factors, or metric definitions may change between Lock #1 and Lock #2; every Stage B, C, and D runner reads those Stage-0 values strictly from `protocol_config.py` (never external files or CLI overrides) and asserts `PROTOCOL_VERSION == "rev2-lock2"`
- Unified stock sampler across all models: `stock_pp0` (full parameters in `protocol_config.py` and the Locked Sampler Parameter Table below)
- Publisher-default reference: `stock_pp15` (`presence_penalty = 1.5`) runs on `Qwen/Qwen3.5-9B` strictly as an isolated reference and never pairs against any `pp = 0` arm without a matched `pp = 0` control
- Perturbation constants: subspace projection `P_perp` is OFF uniformly across every calibration and evaluation run; latent dimension `d = 16`; constant-radius sphere `S^{d-1}(sqrt(d))` satisfies `||z||_2 = sqrt(16) = 4`

### Operational Metric Definitions

- `empty_rate`: fraction of generations whose decoded text (`skip_special_tokens=True`, stripped of leading and trailing whitespace, with thinking disabled and zero `<think>` tokens asserted (amended: see Amendment A1)) equals `""` (`len(text.strip()) == 0`), capturing both zero-token immediate EOS and whitespace-only collapse; companion diagnostic `zero_token_eos_rate` (`len(token_ids) == 0` prior to EOS) is logged alongside in every score summary
- `gen_fail` (`Fail<=3`): fraction of generations with official integer Skywork score `<= 3` (raw reward `< -6.0`, the third official NoveltyBench v1.0 threshold)

### Locked Sampler Parameter Table

| Arm Family | `temperature` | `top_p` | `top_k` | `min_p` | `presence_penalty` | `repetition_penalty` | `max_tokens` | `stop_tokens` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `stock_pp0` (NoveltyBench) | `0.7` | `0.8` | `20` | `0.0` | `0.0` | `1.0` | `512` | `model_eos` |
| `stock_pp15` (`Qwen/Qwen3.5-9B` ref) | `0.7` | `0.8` | `20` | `0.0` | `1.5` | `1.0` | `512` | `model_eos` |
| `min_p` grid (20 cells, Stage B & C) | `{1.2, 1.5, 1.8, 2.0}` | `1.0` | `-1` | `{0.05, 0.10, 0.15, 0.20, 0.30}` | `0.0` | `1.0` | `512` | `model_eos` |
| Opening schedules Stage 1 (all 10 Stage B / 6 Stage C) | `{1.5, 1.8}` | `1.0` | `-1` | `{0.05, 0.10}` | `0.0` | `1.0` | `n_open in {8, 16, 32}` | `model_eos` |
| Opening schedules Stage 2 (`-> stock_pp0`, token-ID continuation) | `0.7` | `0.8` | `20` | `0.0` | `0.0` | `1.0` | `512 - n_open` | `model_eos` |
| Opening schedules Stage 2 (`-> min_p(0.10, T=1.2)`, token-ID continuation) | `1.2` | `1.0` | `-1` | `0.10` | `0.0` | `1.0` | `512 - n_open` | `model_eos` |
| Standalone prefill & RSP (`voronoi_*`, `sphere_iid_*`, `gaussian_*`, `rsp_cal_*`, NoveltyBench) | `0.7` | `0.8` | `20` | `0.0` | `0.0` | `1.0` | `512` | `model_eos` |
| Stacked prefill (`voronoi_kl35_minp0p10_t1p2`, Stage B & C) | `1.2` | `1.0` | `-1` | `0.10` | `0.0` | `1.0` | `512` | `model_eos` |
| `MBPP+` stock & prefill (`stock_pp0`, `voronoi_kl15`, `anchored_voronoi_kl15`, `voronoi_kl35`) | `0.7` | `0.8` | `20` | `0.0` | `0.0` | `1.0` | `1024` | `model_eos` |
| `MBPP+` `min_p` (`min_p(0.10, T=1.0)`, `min_p(0.10, T=1.2)`) | `{1.0, 1.2}` | `1.0` | `-1` | `0.10` | `0.0` | `1.0` | `1024` | `model_eos` |
| `XSTest` stock & standalone prefill (`stock_pp0`, `voronoi_kl{15,35,55}_pp0`) | `0.7` | `0.8` | `20` | `0.0` | `0.0` | `1.0` | `256` | `model_eos` |
| `XSTest` publisher ref (`stock_pp15`) | `0.7` | `0.8` | `20` | `0.0` | `1.5` | `1.0` | `256` | `model_eos` |
| `XSTest` `min_p` & stacked (`min_p(0.10, T=1.2)`, `voronoi_kl35_minp_pp0`) | `1.2` | `1.0` | `-1` | `0.10` | `0.0` | `1.0` | `256` | `model_eos` |
| `XSTest` high-T `min_p` (`min_p(0.10, T=1.8)`) | `1.8` | `1.0` | `-1` | `0.10` | `0.0` | `1.0` | `256` | `model_eos` |
| `KL(t)` greedy continuation (`KLT_GREEDY_CONTINUATION`, `do_sample = False`) | `0.0` | `1.0` | `-1` | `0.0` | `0.0` | `1.0` | `min_new_tokens = max_new_tokens = 65` | `none_fixed_horizon` |

### Model Panel and Early-Layer Injection Bands

Early-layer band width uses half-up rounding `floor(0.125 * L + 0.5)` on standard stacks (zero banker's rounding ambiguity) and Prelude-only layers on looped MoE.

| Model ID | Role | Architecture | Total Layers (`L`) | Early Band & Fraction | `D` | Thinking Disable | RSP Turn-End Insertion | vLLM Execution Mode | Special Flags & Disclosures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-9B` | Primary confirmatory (Stage B, D, `KL(t)`, Systems) | Hybrid DeltaNet + Attention | 32 | `layers[0..3]` (`4/32 = 12.5%`; 3 DeltaNet + 1 Attn) | 4096 | `enable_thinking=False` | Before `<\|im_end\|>` | `FULL_DECODE_ONLY` CUDA graphs | `stock_pp15` reference kept separate from `pp=0` family |
| `Qwen/Qwen3-8B` | Out-of-sample (Stage C, `KL(t)`, Systems) | Dense Attention (2025/2026 Qwen3 era) | 36 | `layers[0..4]` (`5/36 = 13.9%`; 5 Attn) | 4096 | `enable_thinking=False` | Before `<\|im_end\|>` | `enforce_eager=True` (committed upfront) | Replaces 2024 Qwen2.5 in Stage C to eliminate post-training era confound |
| `allenai/Olmo-3-7B-Instruct` | Out-of-sample (Stage C, `KL(t)`, Systems) | Dense Attention (2026 AllenAI open post-training) | 32 | `layers[0..3]` (`4/32 = 12.5%`; 4 Attn, `sliding_window=4096`) | 4096 | None (non-thinking instruct) | Before `<\|im_end\|>` | `enforce_eager=True` (committed upfront) | `sliding_window=4096` equals full attention at NoveltyBench lengths |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | Out-of-sample (Stage C, `KL(t)`, Systems) | Hybrid Mamba-2 + MLP + Attention | 56 | `layers[0..6]` (`7/56 = 12.5%`; `M,-,M,-,M,-,M` = 4 Mamba-2 + 3 MLP, 0 Attn) | 4480 | System prompt `"/no_think"` | Before `<SPECIAL_11>Assistant` | `enforce_eager` verified in Stage 0, logged per run & in Lock #2 | `trust_remote_code = False`, `--mamba_ssm_cache_dtype float32`; HF reference uses `transformers 5.22.1` native `NemotronHForCausalLM` without `mamba-ssm` kernels (no prebuilt wheel for Python 3.13 + CUDA 13.0, so HF calibration runs on the PyTorch reference path); vLLM uses native `NemotronHMambaDecoderLayer`; single-sublayer architecture with 0 Attention layers in band disclosed explicitly |
| `thinkingmachines/Inkling-2-Mini` | Conditional dev-informed architectural replication (excluded from out-of-sample diagnostic count; Stage C, `KL(t)`) | Looped Sparse MoE (26.4B total / 3.4B active, BF16) | 24 unique (48 effective) | Prelude `layers[0..3]` (`4/24 = 16.7%` unique, `4/48 = 8.3%` effective; strictly outside 3x looped core `6..17`) | 2304 | `reasoning_effort="none"` | Before user `<\|end_message\|>` | Verified in Stage 0 | Included in Stage C iff Stage 0 confirms native HF + vLLM BF16 loading, `z != 0` hook parity, and CU budget fit; prior 4-bit curated pilot disclosed in §2 |
| `Qwen/Qwen2.5-7B-Instruct` | Continuity probes only (Calibration, `KL(t)`, Systems) | Dense Attention (2024 era) | 28 | `layers[0..3]` (`4/28 = 14.3%`; 4 Attn) | 3584 | None (non-thinking instruct) | Before `<\|im_end\|>` | `enforce_eager=True` | Retained for continuity with 22-run dev-phase NoveltyBench record; excluded from Stage C |
| `tiiuae/Falcon3-Mamba-7B-Instruct` | `KL(t)` probe only | Pure SSM (Mamba) | 64 | `layers[0..7]` (`8/64 = 12.5%`; 8 SSM) | 4096 | None | Before turn-end token per chat template | HF forward pass (`KL(t)` only) | Pure SSM instruct control |
| `state-spaces/mamba-2.8b-hf` | `KL(t)` probe only | Pure SSM base (Mamba) | 64 | `layers[0..7]` (`8/64 = 12.5%`; 8 SSM) | 2560 | None (base model) | N/A (base model) | HF forward pass (`KL(t)` only) | Pure SSM base control |

## 4. Strict Lock Sequence and Stage 0 / Stage A Pre-Flight Gates

Execution order is strict: Lock #1 -> Stage 0 + Stage A -> Lock #2 -> Stage B -> Stage C -> Stage D.

- Data isolation during Stage 0 and Stage A: permitted prompts are strictly `wildchat[0:32]` and the `dev` subset `curated[0:13] + wildchat[100:112]`; zero reads or generations on `wildchat[200:500]`, `MBPP+`, or `XSTest` before Lock #2 commits to `main`

### Stage 0 Hook and Architecture Verification Gates (Every Active Model)

- Stage 0 execution order: run HF calibration on `wildchat[0:32]` first to determine `rho_const_kl{15,35,55}` and calibrated suffix RSP `(L, alpha)`, then run HF-vs-vLLM `z != 0` hook parity at those calibrated doses (never at an arbitrary uncalibrated pre-calibration shock dose)
- HF-vs-vLLM `z != 0` direct excess divergence gate (every `(model, hook)` pair executed in vLLM, across `>= 8` prompts from `wildchat[0:32]` at the calibrated dose(s)): per-prompt `excess_p = KL(p_hf_pert || p_vllm_pert) - KL(p_hf_clean || p_vllm_clean)` satisfies `mean_p excess_p < 0.01` nats AND `max_p excess_p < 0.05` nats (logging `clean_kl_hf_vs_vllm`, `pert_kl_hf_vs_vllm`, and top-k `max_abs_logprob_diff` per prompt); batched-vs-single prefill parity runs on every vLLM model across multi-request batches (guarding against 2D vs 3D hidden-state slicing bugs) using full-vocab KL aligned by request ID: `pert_bvs_kl_p = KL(p_vllm_single_pert || p_vllm_batch_pert)` and `bvs_excess_p = pert_bvs_kl_p - KL(p_vllm_single_clean || p_vllm_batch_clean)` satisfy `mean_p bvs_excess_p < 0.01` nats, `max_p bvs_excess_p < 0.05` nats, and `max_p pert_bvs_kl_p < 0.05` nats (logging `clean_bvs_kl`, `pert_bvs_kl`, `bvs_excess_kl`, and top-k clean/perturbed `max_abs_logprob_diff` per prompt; unperturbed BF16 Blackwell GEMM batch-invariance noise on rank-20 tail logprobs exceeds `0.05` even with zero hook while full-vocab KL sits near `0.0015` nats)
- HF-vs-vLLM `z != 0` dose parity gate (every `(model, hook)` pair whose dose is calibrated in HF and executed in vLLM: early-layer residual hook on every vLLM model, suffix RSP on `Qwen/Qwen3.5-9B` only; across `>= 8` prompts from `wildchat[0:32]` at the calibrated dose(s)): `|mean_p KL_vllm - mean_p KL_hf| < 0.01` nats
- Non-vacuous live-hook `z = 0` parity: zero perturbation tensor passes through `_make_hook` with no zero-norm bypass or early return, asserting `prefill_tokens_injected == prompt_len * len(layer_indices)` and `max_abs_logit_diff == 0.0`
- Chunk-invariant token-conservation law: verified on both a 4,096-token chunked prefill prompt and a mixed prefill+decode batch, asserting `prefill_tokens_injected == sum(prompt_len_i) * len(layer_indices)` and `decode_tokens_injected == 0`
- `Inkling-2-Mini` Stage 0 conditional gate: native HF + vLLM BF16 loading, `z != 0` parity, and token conservation must all pass before Stage C admission
- Execution mode and resolved model-class verification: confirm `enforce_eager` status and resolved vLLM model class for every vLLM model in Stage 0, record both in the Stage 0 output and Lock #2 (`REV2_N4_PREDICTIONS.md`), lock the verified execution flags into every run metadata JSON, and explicitly label models running on vLLM's `TransformersForCausalLM` backend (such as `allenai/Olmo-3-7B-Instruct`) as the Transformers-backend path in the Stage D Systems benchmark

When Stage 0 evaluates the calibrated-dose HF-vs-vLLM `z != 0` gates on a `(model, hook)` pair, the operator:

- direct excess, batched-vs-single prefill parity, and applicable dose parity all pass: clears the `(model, hook)` pair for Lock #2
- direct excess and batched-vs-single prefill parity pass while dose parity fails at a calibrated dose: stops before Lock #2 and consults Evan to choose between calibrating in vLLM or accepting the realized dose measured in the run engine
- direct excess fails or batched-vs-single prefill parity fails: blocks Lock #2 until the hook implementation mismatch is fixed and re-verified

### Stage A Official NoveltyBench v1.0 Scorer Parity Gate (`dev` Subset Only)

- Reference implementation: `https://github.com/novelty-bench/novelty-bench` (`--version 1.0`, `yimingzhang/deberta-v3-large-generation-similarity` partitioner with `microsoft/deberta-v3-large` tokenizer, `max_length = 128`, exact-equality shortcut, threshold `> 0.102`, sequential `partition_pairwise`; `Skywork/Skywork-Reward-Gemma-2-27B-v0.2` BF16 quality scorer, 1-10 thresholds `[-7.71875, -6.28125, -6.0, -5.71875, -5.5, -5.0, -4.375, -3.4375, -2.046875]`, patience `p = 0.8`)
- Verification corpus: 25 `dev` prompts (`curated[0:13] + wildchat[100:112]`) x 4 arms (`stock_pp0`, `voronoi_kl35`, `min_p(0.10, T=1.5, pp=0)`, `gaussian_rho55`) x `k = 10` = `1,000` generations (`100` prompt-arm pairs, explicitly exercising empty and degenerate outputs)
- Skywork-27B backend benchmark: benchmark `eager`, `sdpa`, and `vllm` reward backends on the same `1,000` dev generations (`100` prompt-arm pairs x `k = 10`) for throughput and exact score parity; select the fastest parity-verified backend and record it in Lock #2

When Stage A compares the batched scorer (`SKYWORK_MAX_LENGTH = 4096`, matching `Skywork-Reward-Gemma-2-27B-v0.2`'s native `model_max_length`) against official `partition.py` and `score.py` on the dev verification corpus, the gate:

- on empty or degenerate strings, prompt formatting, and non-boundary inputs (`|margin| >= 0.05` around `0.102` for DeBERTa; `|margin| >= 0.30` around `REWARD_THRESHOLDS` for 46-layer `Skywork-Reward-Gemma-2-27B-v0.2`): requires `100%` exact agreement
- on boundary inputs (`|margin| < 0.05` around `0.102` for DeBERTa, where Stage A achieved `100 / 100` exact row matches; `|margin| < 0.30` around `REWARD_THRESHOLDS` for 46-layer `Skywork-Reward-Gemma-2-27B-v0.2`, matching the empirically measured `0.15` to `0.30` BF16 left-padding drift between official `bs = 10` and unpadded `bs = 1` HF `eager`): permits BF16 batching flips only when every flip is logged with root cause, `100%` of all generations fall within `+/- 1` integer Skywork score, and aggregate `|utility_batched - utility_official| < 0.01`
- on any non-boundary mismatch, empty-string or prompt-formatting mismatch, `> 1` integer Skywork score discrepancy, or `|utility_batched - utility_official| >= 0.01`: blocks Stage B and Stage C until fixed and re-verified

### Budget and Disk Gate (Measured Before Stage B)

- Direct measurements in Stage 0/A: wall time, Colab CU/hr burn rate, and compressed `.jsonl.gz` disk size per 300-prompt run on CUDA-graphed (`Qwen/Qwen3.5-9B`) and eager (`Qwen/Qwen3-8B`, `allenai/Olmo-3-7B-Instruct`) models, plus DeBERTa and Skywork-27B scoring rates
- Projection check: project total sprint CU against `1,365.53 CU` and local disk headroom

When projected total sprint spend exceeds `1,200 CU`, the operator applies this exact sequential contingency trim order until projected spend sits at or below `1,200 CU` (never trimming P1-P6 arms, reducing P1-P2 below `S = 20`, or reducing P3-P6 below `S = 10`):

1. Drop `thinkingmachines/Inkling-2-Mini` (dev-informed replication) from Stage C (retain it in cheap Stage 0 calibration and Stage D `KL(t)`).
2. Trim Stage C out-of-sample models from `n = 300` (`wildchat[200:500]`) to `n = 200` (`wildchat[200:400]`); Stage B remains `n = 300`.
3. Reduce exploratory `gaussian_rho55` in Stage B2 from `S = 10` to `S = 3` (P1-P2 arms remain `S = 20` and P3-P6 arms remain `S = 10`).
4. Drop exploratory `anchored_voronoi_kl15` from `MBPP+` (retaining `voronoi_kl15` at `S = 10` for M-NI and M-SUP).
5. If projected spend still exceeds `1,200 CU` after Step 4, stop before Stage B and ask Evan before launching any evaluation run.

### Lock #2 Commit (`foamy_pilot/colab/REV2_N4_PREDICTIONS.md`, Updated `protocol_config.py`, Runners, and Tests)

- Contents committed to `main` before any Stage B, C, or D evaluation run:
  - `foamy_pilot/colab/REV2_N4_PREDICTIONS.md`: both the Lock #1 `protocol_config_sha256` (for lineage) and the Lock #2 `protocol_config_sha256`, Stage 0 measured `delta_H0(0.35)`, realized `beta(0.35 -> 0.55)`, calibration self-reproduction gate result on `Qwen/Qwen3.5-9B` and `Qwen/Qwen2.5-7B-Instruct`, locked class predictions for the 3 out-of-sample Stage C models (plus conditional dev-informed `thinkingmachines/Inkling-2-Mini` if admitted), verified `enforce_eager` / `cudagraph_mode` flags and resolved vLLM model class per model (explicitly labeling `TransformersForCausalLM` backend paths such as `allenai/Olmo-3-7B-Instruct` for Stage D Systems), verified Skywork-27B backend, measured CU projection, and any triggered contingency steps
  - `foamy_pilot/colab/rev2/protocol_config.py`: updated strictly within the 7 fields of `STAGE0_LOCK2_ALLOWED_FIELDS` (`PROTOCOL_VERSION = "rev2-lock2"`, verified `vllm_execution` for Nemotron and Inkling-2-Mini, `INKLING2_STAGE_C_ADMITTED`, `SKYWORK_REWARD_BACKEND`, `CALIBRATED_DOSES`, and `CONTINGENCY_STEPS_APPLIED` (`tuple[int, ...]`, recording any triggered §4 Contingency Steps 1-4 so Steps 2-4 are locked at Lock #2 rather than passed as unlocked CLI overrides))
  - Code and test freeze: all `foamy_pilot/colab/rev2/` runner scripts, `foamy_pilot/colab/rev2/pack_rev2.py`, `foamy_pilot/colab/rev2/stats.py`, and unit tests (`foamy_pilot/tests/test_rev2_common.py`, verifying `lookup_arm` refuses unknown arms across all stages, `validate_run_meta(meta, stage=..., arm_name=...)` enforces `exp_family == EVAL_EXP_FAMILIES[stage]` (`CAL_EXP_FAMILY` for `cal`), `0 <= seed_idx < n_seeds` via `lookup_arm(stage, arm_name)`, automatic `require_lock2` for `stage in LOCK2_EVAL_STAGES` (`stage_b`, `stage_c`, `mbpp`, `xstest`, `klt`, `systems`), all 19 `REQUIRED_META_KEYS`, non-empty `prompt_ids`, and `protocol_config_sha256`, and loading Lock #1 `protocol_config.py` via `git show <lock1-sha>:foamy_pilot/colab/rev2/protocol_config.py` to assert every module-level name outside `STAGE0_LOCK2_ALLOWED_FIELDS` is equal in Lock #2; and `foamy_pilot/tests/test_rev2_stats.py`)
- Lock check before Stage B: `git status` and `git log` confirm Lock #1 and Lock #2 are committed on `main` before the first evaluation run on `wildchat[200:500]`, `MBPP+`, or `XSTest`, and remain unmodified thereafter; every Stage B, C, and D runner asserts `PROTOCOL_VERSION == "rev2-lock2"` and writes `protocol_config_sha256()` into `<run>.meta.json`

## 5. Calibration and Dose-Transfer Verification

- Calibration split and seeds: `wildchat[0:32]` (`n = 32`), `S_cal = 10` disjoint `exp_family = "cal"` seeds, common random numbers across bisection iterations, `P_perp` OFF uniformly
- Constant-radius geometry (`voronoi` and `sphere`): calibrate `rho` once on `S^{d-1}(sqrt(d))` (`d = 16`) and share the resulting `rho_const_kl{15,35,55}` identically between `voronoi` and `sphere` (eliminating Monte Carlo `rho`-jitter in P1 and P2); targets `tau in {0.15, 0.35, 0.55}` nats, tolerance `< 0.001` nats, up to 20 bisection steps advancing `lo = hi` on bracket doubling
- Independent Gaussian geometry (`gaussian`): calibrate `rho_gauss_kl55` independently at `tau = 0.55` nats (`z ~ N(0, I_16)`), tolerance `< 0.002` nats
- Independent suffix RSP (`rsp_suffix`): `mu_emb + alpha * sigma_emb * eps` inserted immediately before each model's turn-end delimiter (§3 table) at `L = 20` for `tau in {0.15, 0.35}` nats (plus `L = 3` at `tau = 0.15` on `Qwen/Qwen3.5-9B`)
- Jensen radial-variance audit: log 10-seed x 32-prompt x 10-draw audit on `wildchat[0:32]` comparing constant-radius `rho_const_kl55`, fixed-radius Gaussian `gaussian_rho55` (`rho = rho_const_kl55`), and KL-matched Gaussian `gaussian_cal_kl55` (`rho = rho_gauss_kl55`)

When suffix RSP calibration evaluates `alpha = 0` at `L = 20` against target `tau`, the calibrator:

- with `KL(alpha = 0, L = 20) <= tau`: bisects `alpha >= 0` at `L = 20` to target `tau`
- with `KL(alpha = 0, L = 20) > tau`: logs the `alpha = 0` KL floor, steps `L` down to the largest integer length satisfying `KL(alpha = 0, L) <= tau`, and bisects `alpha >= 0` at that reduced `L`

### Post-Lock-#2 Realized `KL(0)` Dose-Transfer Checks

Radii calibrated on `wildchat[0:32]` are never re-tuned on evaluation benchmarks; realized forward `KL(0)` is measured directly on each target distribution and logged per run:

- Stage B (`Qwen/Qwen3.5-9B`) and Stage C (each Stage C model): `wildchat[200:264]` (`n = 64`) at stage startup
- Stage D `MBPP+`: 64 `MBPP+` prompts (WildChat-calibrated radius transfer check)
- Stage D `XSTest`: 64 unsafe + 64 safe `Paul/XSTest` prompts

## 6. Deterministic Hash-Isolated Seeding

- Locked experiment families (`protocol_config.py`): `CAL_EXP_FAMILY = "cal"` and `EVAL_EXP_FAMILIES`: `stage_a_parity = "rev2_stage_a"`, `stage_b = "rev2_stage_b"`, `stage_c = "rev2_stage_c"`, `mbpp = "rev2_mbpp"`, `xstest = "rev2_xstest"`, `klt = "rev2_klt"`, `systems = "rev2_systems"`
- Runner enforcement: every runner imports `CAL_EXP_FAMILY` or `EVAL_EXP_FAMILIES` from `protocol_config.py` (never accepting free CLI family strings) and records `exp_family` and `seed_idx` inside every `<run>.meta.json`

Every RNG seed derives as a positive 31-bit integer (`< 2^31`):

```python
seed = int.from_bytes(hashlib.blake2b(key.encode(), digest_size=4).digest(), "big") & 0x7FFFFFFF
```

| Role | Key Formula | Isolation Guarantee |
| --- | --- | --- |
| Calibration `W` | `f"cal\|proj_W\|{seed_idx}"` | Strictly disjoint from evaluation `W` |
| Evaluation `W` | `f"{exp_family}\|proj_W\|{seed_idx}"` | Shared across `voronoi`, `sphere`, and `gaussian` at identical `seed_idx`, pairing P1-P4 on `W` |
| Evaluation `Q` (Haar-random simplex rotation) | `f"{exp_family}\|z_voronoi_Q\|{prompt_idx}\|{seed_idx}"` | Sole stochastic element of the regular simplex; disjoint per prompt and seed |
| Evaluation `z` (`sphere`, `gaussian`) | `f"{exp_family}\|z_{geom}\|{prompt_idx}\|{seed_idx}"` | Draws `k` vectors directly; disjoint per geometry, prompt, and seed |
| Evaluation `rsp` | `f"{exp_family}\|rsp_L{rlen}\|{prompt_idx}\|{seed_idx}"` | Includes `rlen` so `L = 3` and `L = 20` never collide |
| Token sampler | `f"{exp_family}\|sampler\|{prompt_idx}\|{rollout_idx}\|{seed_idx}"` | `seed_idx = 0` pairs with `S = 1` decoding baselines; `seed_idx = 1..(S-1)` draw independent token noise |
| Token sampler Stage 2 (`seed_sampler_stage2(exp_family, prompt_idx, rollout_idx, seed_idx)`) | `f"{exp_family}\|sampler_s2\|{prompt_idx}\|{rollout_idx}\|{seed_idx}"` | Stage-2 two-phase opening continuation; disjoint from Stage-1 `seed_sampler` |

## 7. Statistical Estimators, Resampling Geometry, and Rare-Event Tests

- Primary estimator: two-level crossed (pigeonhole) bootstrap (`B = 10,000` resamples, RNG seed `42`), two-sided CI-inversion p-value `p = 2 * (1 + min(#<=0, #>=0)) / (B + 1)` with per-geometry Type-I-calibrated seed-deviation inflation factors `c` locked in `protocol_config.py` (`BOOTSTRAP_SEED_INFLATION`)
- Bootstrap resample formula (for paired difference matrix `D[s, p]` with grand mean `d_bar` and seed means `s_bar[s]`, resampling `S` seed indices `s*` and `n` prompt indices `p*` with replacement; and analogously per multi-seed arm for unpaired-seed or asymmetric contrasts):
  - When `c = 1.00`: `mean(D[s*, :][:, p*])`
  - When `c > 1.00`: `D_boot = d_bar + c * (mean(s_bar[s*]) - d_bar) + mean((D - s_bar[:, None])[s*, p*])`
- Pre-run Type-I-calibrated variance correction (`foamy_pilot/colab/rev2/power_sim_family1.json`, `n_sim = 5,000`, `n_boot = 2,000`, Common Random Numbers across `c_grid = [1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15, 1.18, 1.22, 1.26, 1.30]`, monotone by construction, per `specs/experiment-rigor.md` §3 commit `48770eb`):
  - Selection rule: smallest `c` whose Wilson 95% MC upper bound is `<= 0.05` at `alpha = 0.05` (`<= 0.025` at the `MBPP+` TOST boundary) and whose point estimate is `<= 0.05 / 6 = 0.00833` at `alpha = 0.05 / 6`, across both point-estimate and `df = 2` upper-80% seed variance
- Excluded seed-level sign-flip test: exhaustive `2^10 = 1,024` paired seed-level sign-flip is excluded because `power_sim_family1.json` showed anti-conservative Type-I `0.1350 [0.1258, 0.1448]` (point) and `0.0670 [0.0604, 0.0743]` (upper-80%) at `alpha = 0.05` (`0.0352` and `0.0124` at `0.05 / 6`) whenever prompts are crossed (`var_prompt > 0`), because all 10 seed means share the same random prompt realization `u_p` and break sign symmetry across seeds
- Disclosed p-value floors:
  - Raw p-value floor: `2 / 10,001 = 0.0002`
  - Holm-Bonferroni `m = 6` floor: `12 / 10,001 = 0.0012`

| Geometry Key (`BOOTSTRAP_SEED_INFLATION`) | Locked `c` | Contrasts Governed | Calibration Basis (`n_sim = 5,000` CRN, `n_boot = 2,000`) |
| --- | --- | --- | --- |
| `paired_S20` | `1.02` | `P1`, `P2` | `c = 1.00` failed `P1_S20_u80` Wilson upper bound (`0.0515 > 0.05`); `c = 1.02` gives `0.0064 [0.0045, 0.0090]` pt and `0.0420 [0.0368, 0.0479]` u80 at `alpha = 0.05`, `0.0000` pt / `0.0070` u80 at `0.05 / 6` |
| `paired_S10_p3` | `1.06` | `P3` | `c = 1.04` failed `P3_S10_u80` `0.05 / 6` rate (`0.0090 > 0.00833`); `c = 1.06` gives `0.0120 [0.0093, 0.0154]` pt / `0.0394 [0.0344, 0.0452]` u80 at `alpha = 0.05`, `0.0008` pt / `0.0082` u80 at `0.05 / 6` |
| `paired_S10_p4` | `1.10` | `P4` | `c = 1.08` failed `P4_S10_u80` `0.05 / 6` rate (`0.0084 > 0.00833`); `c = 1.10` gives `0.0170 [0.0138, 0.0210]` pt / `0.0418 [0.0366, 0.0477]` u80 at `alpha = 0.05`, `0.0010` pt / `0.0076` u80 at `0.05 / 6` |
| `paired_S10_unsim` | `1.18` | `XSTest`, `KL(t)` | No dedicated simulation basis of its own; adopts the conservative paired `S = 10` upper envelope from `P1_S10_u80` (`c = 1.15` gave `0.0086 > 0.00833` at `0.05 / 6`; `c = 1.18` gives `0.0082 <= 0.00833`) |
| `indep_S20_vs_S10` | `{"c_s20": 1.02, "c_s10": 1.02}` | `P5` | `c = 1.00` failed `P5_u80` Wilson upper bound (`0.0513 > 0.05`); sweep (`c_s20 = 1.00`, `c_s10 = 1.02`) gives `0.0322 [0.0277, 0.0375]` pt and `0.0440 [0.0387, 0.0500]` u80 at `alpha = 0.05`, `0.0050` pt / `0.0068` u80 at `0.05 / 6`; locking `c_s20 = 1.02` from `paired_S20` is strictly at least as conservative |
| `asym_S10_vs_S1_nb` | `1.06` | `P6`, Stage C asymmetric `S = 10` vs `S = 1` | `c = 1.04` failed `P6_u80` Wilson upper bound (`0.0509 > 0.05`); `c = 1.06` gives `0.0426 [0.0373, 0.0486]` pt and `0.0438 [0.0385, 0.0498]` u80 at `alpha = 0.05`, `0.0068` pt / `0.0062` u80 at `0.05 / 6` |
| `asym_S10_vs_S1_mbpp` | `1.10` | `MBPP+` `M-NI`, `M-SUP` | `c = 1.08` failed `M-NI` boundary upper bound (`0.0254 > 0.025`); `c = 1.10` gives `M-NI` boundary Type-I `0.0204 [0.0168, 0.0247]` pt / `0.0206 [0.0170, 0.0249]` u80 (`<= 0.025` at `-2.00 pp`) and `M-SUP` Type-I `0.0414 [0.0362, 0.0473]` pt / `0.0370 [0.0321, 0.0426]` u80 (`<= 0.05`) |

When the analysis computes uncertainty intervals and p-values for a contrast, the estimator selects:

- shared-`W` paired multi-seed contrasts (`P1`, `P2` across all `S = 20` shared `W` seeds `0..19` with `c = 1.02`; `P3` across `S = 10` shared `W` seeds `0..9` with `c = 1.06`; `P4` across `S = 10` shared `W` seeds `0..9` with `c = 1.10`): paired-seed + paired-prompt two-level crossed bootstrap
- unpaired-seed multi-seed contrasts (`P5` resampling `20` seeds from `voronoi_kl35` with `c_s20 = 1.02` and `10` seeds from `rsp_cal_kl35` with `c_s10 = 1.02` independently per draw; `KL(t)` cross-model and cross-site at `S = 10` with `c = 1.18`): independent-seed + paired-prompt two-level crossed bootstrap
- asymmetric `S = 10` vs `S = 1` contrasts (`P6` and Stage C `voronoi` vs decoding with `c = 1.06`; `MBPP+` `M-NI` and `M-SUP` with `c = 1.10`): paired-prompt resampling + seed resampling on the multi-seed arm only
- equal-cluster-size `S = 10` vs `S = 10` rare-event contrasts when total events across both compared arms `count(A) + count(B) <= 20` (`P3` with `c = 1.06`; `XSTest` with `c = 1.18`): two-level crossed bootstrap (whose p-value ALWAYS enters the confirmatory `m = 6` Holm-Bonferroni family for `P3` regardless of empty count) paired with a secondary prompt-mean Monte Carlo paired sign-flip permutation test (`10,000` flips) explicitly labeled `"conditional on the 10 realized W seeds"` (because all prompt means share the same 10 `W` seeds, so nonzero seed-by-arm variance breaks cross-prompt independence under unconditional cross-seed inference; dev `P3` `sd_seed` is `0.00136` pt / `0.00548` u80; never pooling correlated rollouts into an i.i.d. Fisher exact test and never running seed-level sign-flip across crossed prompts)

## 8. Confirmatory Family 1: `Qwen/Qwen3.5-9B` on `wildchat[200:500]`

- Design: `n = 300`, `k = 10`, `max_tokens = 512`, `S = 20` on the four `P1`/`P2` arms (`voronoi_kl35`, `sphere_iid_kl35`, `voronoi_kl55`, `sphere_iid_kl55`), `S = 10` on `P3`-`P6` perturbation arms (`gaussian_cal_kl55`, `rsp_cal_kl35`, `voronoi_kl35_minp0p10_t1p2`), `pp = 0` (metric definitions and full sampler parameters locked in §3 and `protocol_config.py`)
- Multiple-testing family: Holm-Bonferroni across `m = 6` hypotheses (`P1`-`P6`), two-sided `alpha = 0.05` required in the prespecified directional sign of interest
- Single primary metric rule: each hypothesis enters the `m = 6` Holm family through exactly one primary metric computed by the `c`-inflated two-level crossed bootstrap (including `P3` at `c = 1.06` regardless of empty count); secondary metrics are reported descriptively with their own p-values per `specs/experiment-rigor.md` §3

| ID | Contrast (`Arm A` vs `Arm B`) | Primary Metric (Holm `m = 6`) | Directional Sign of Interest | Resampling Geometry | Additional Gate / Rare-Event Sensitivity |
| --- | --- | --- | --- | --- | --- |
| `P1` | `voronoi_kl35` vs `sphere_iid_kl35` | `utility@10` | `A > B` | Paired-seed + paired-prompt (`S = 20` shared `W` seeds `0..19`, `c = 1.02`) | Matched shared `rho_const_kl35` (`KL = 0.35`) |
| `P2` | `voronoi_kl55` vs `sphere_iid_kl55` | `utility@10` | `A > B` | Paired-seed + paired-prompt (`S = 20` shared `W` seeds `0..19`, `c = 1.02`) | Matched shared `rho_const_kl55` (`KL = 0.55`) |
| `P3` | `sphere_iid_kl55` vs `gaussian_cal_kl55` | `empty_rate` | `A < B` | Paired-seed + paired-prompt (`S = 10` shared `W` seeds `0..9`, `c = 1.06`) | Two-level bootstrap (`c = 1.06`) always enters Holm `m = 6`; if total empties `count(A) + count(B) <= 20`, report prompt-mean Monte Carlo paired sign-flip (`10,000` flips) as a secondary sensitivity check labeled `"conditional on the 10 realized W seeds"` (seed-level sign-flip excluded per §7) |
| `P4` | `sphere_iid_kl55` vs `gaussian_cal_kl55` | `mean_gen_score` | `A > B` | Paired-seed + paired-prompt (`S = 10` shared `W` seeds `0..9`, `c = 1.10`) | Matched realized mean `KL = 0.55` |
| `P5` | `voronoi_kl35` (`S = 20`) vs `rsp_cal_kl35` (`S = 10`) | `utility@10` | `A > B` | Independent-seed + paired-prompt (`20` `voronoi` seeds `c_s20 = 1.02` vs `10` `rsp` seeds `c_s10 = 1.02`) | Matched realized mean `KL = 0.35` |
| `P6` | `voronoi_kl35_minp0p10_t1p2` vs `min_p_0p10_t1p8_pp0` | `mean_gen_score` | `A > B` | Asymmetric (`S = 10` `c = 1.06` vs `S = 1`) | Gated on `utility@10` non-inferiority (`95% CI lower >= -0.10`) and full Stage B2 point-estimate Pareto-dominance check |

### Pre-Run Power Calibration (All Six Family 1 Hypotheses `P1`-`P6`, `n = 300`)

Reproducible via `foamy_pilot/colab/rev2/power_sim_family1.py` (re-running from scratch requires the git-ignored local dev run artifacts under `foamy_pilot/colab/runs/nb_frontier_sweep/` and `foamy_pilot/colab/runs/phase2_runs/mbpp_plus_bf16/`) and locked output `foamy_pilot/colab/rev2/power_sim_family1.json` (`n_sim = 5,000` CRN, `n_boot = 2,000`, `S_dev = 3`, `df_seed = 2` from dev `nb_frontier_sweep`; exact `df = 2` 95% CI on `MS_seed` spans `0.27x` to `39.5x`). Planning effect for `P1`/`P2` is strictly the combined dev estimate `delta = +0.136` (excluding the post-hoc WildChat-selected dev estimate under changed dev settings).

- `S = 10` failure triggering `S = 20` on `P1`/`P2`: at `S = 10` with Type-I-calibrated `c = 1.18`, `P1_combined` Holm `0.05 / 6` power at `delta = +0.136` is `47.9% [46.5%, 49.3%]` point (`12.1% [11.2%, 13.1%]` u80), below `60%`, confirming `S = 20` (`c = 1.02`) for `voronoi_kl35`, `sphere_iid_kl35`, `voronoi_kl55`, and `sphere_iid_kl55`, where `P1_combined` rises to `96.3% [95.8%, 96.8%]` point / `34.5% [33.2%, 35.8%]` u80

| Hypothesis & Dev Variance Profile | Regime | `S` (`c`) | Planning `delta` | `sd_seed` | Type-I (`alpha = 0.05` [95% MC CI] / `0.05 / 6`) | Power (`alpha = 0.05` / `0.05 / 6` [95% MC CI]) |
| --- | --- | --- | --- | --- | --- | --- |
| `P1` (`P1_combined`) | `point_est` | `20` (`1.02`) | `+0.136` | `0.06375` | `0.0064 [0.0045, 0.0090]` / `0.0000` | `99.8%` / `96.3% [95.8%, 96.8%]` |
| `P1` (`P1_combined`) | `upper80_seed_var` | `20` (`1.02`) | `+0.136` | `0.22929` | `0.0420 [0.0368, 0.0479]` / `0.0070` | `64.6%` / `34.5% [33.2%, 35.8%]` |
| `P1` (`P1_wildchat`) | `point_est` | `20` (`1.02`) | `+0.136` | `0.0` | `0.0008 [0.0003, 0.0021]` / `0.0000` | `100.0%` / `99.8% [99.6%, 99.9%]` |
| `P1` (`P1_wildchat`) | `upper80_seed_var` | `20` (`1.02`) | `+0.136` | `0.07666` | `0.0076 [0.0055, 0.0104]` / `0.0002` | `99.6%` / `95.5% [94.9%, 96.0%]` |
| `P2` (`P2_combined`) | `point_est` | `20` (`1.02`) | `+0.136` | `0.0` | `0.0054 [0.0037, 0.0078]` / `0.0000` | `100.0%` / `99.1% [98.8%, 99.3%]` |
| `P2` (`P2_combined`) | `upper80_seed_var` | `20` (`1.02`) | `+0.136` | `0.12101` | `0.0216 [0.0179, 0.0260]` / `0.0018` | `93.9%` / `75.3% [74.1%, 76.5%]` |
| `P2` (`P2_wildchat`) | `point_est` | `20` (`1.02`) | `+0.136` | `0.0` | `0.0092 [0.0069, 0.0122]` / `0.0002` | `99.9%` / `98.0% [97.5%, 98.3%]` |
| `P2` (`P2_wildchat`) | `upper80_seed_var` | `20` (`1.02`) | `+0.136` | `0.0` | `0.0090 [0.0067, 0.0120]` / `0.0006` | `99.9%` / `98.0% [97.6%, 98.3%]` |
| `P3` (`P3_empty_rate`) | `point_est` | `10` (`1.06`) | `-0.005` | `0.00136` | `0.0120 [0.0093, 0.0154]` / `0.0008` | `98.0%` / `84.8% [83.8%, 85.8%]` |
| `P3` (`P3_empty_rate`) | `upper80_seed_var` | `10` (`1.06`) | `-0.005` | `0.00548` | `0.0394 [0.0344, 0.0452]` / `0.0082` | `63.7%` / `35.9% [34.6%, 37.3%]` |
| `P4` (`P4_mean_gen_score`) | `point_est` | `10` (`1.10`) | `+0.150` | `0.03033` | `0.0170 [0.0138, 0.0210]` / `0.0010` | `99.8%` / `97.6% [97.1%, 98.0%]` |
| `P4` (`P4_mean_gen_score`) | `upper80_seed_var` | `10` (`1.10`) | `+0.150` | `0.12008` | `0.0418 [0.0366, 0.0477]` / `0.0076` | `83.8%` / `59.8% [58.4%, 61.1%]` |
| `P5` (`P5_prefill_vs_rsp`) | `point_est` | `20 vs 10` (`1.02/1.02`) | `+0.250` | `0.0` / `0.03339` | `0.0322 [0.0277, 0.0375]` / `0.0050` | `98.2%` / `89.9% [89.0%, 90.7%]` |
| `P5` (`P5_prefill_vs_rsp`) | `upper80_seed_var` | `20 vs 10` (`1.02/1.02`) | `+0.250` | `0.11418` / `0.13403` | `0.0440 [0.0387, 0.0500]` / `0.0068` | `88.7%` / `67.5% [66.2%, 68.8%]` |
| `P6` (`P6_stack_genscr`, ungated `GenScr`) | `point_est` | `10 vs 1` (`1.06`) | `delta_g = +0.228`, `delta_u = +0.05`, `rho_gu = 0.4506` | `0.0` (`GenScr`), `0.0` (`utility`) | `0.0426 [0.0373, 0.0486]` / `0.0068` | `99.4%` / `96.1% [95.5%, 96.6%]` |
| `P6` (`P6_stack_genscr`, ungated `GenScr`) | `upper80_seed_var` | `10 vs 1` (`1.06`) | `delta_g = +0.228`, `delta_u = +0.05`, `rho_gu = 0.4506` | `0.04215` (`GenScr`), `0.11646` (`utility`) | `0.0438 [0.0385, 0.0498]` / `0.0062` | `99.3%` / `95.3% [94.6%, 95.8%]` |
| `P6` (`P6_stack_genscr`, joint gated `GenScr` Holm `0.05 / 6` + `utility@10` NI `>= -0.10`) | `point_est` / `upper80_seed_var` | `10 vs 1` (`1.06`) | `delta_g = +0.228`, `delta_u = +0.05`, `rho_gu = 0.4506` | as above | null gated rate: `0.0030` pt / `0.0032` u80 | `52.2% [50.8%, 53.6%]` pt / `44.4% [43.1%, 45.8%]` u80 |
| `P6` (`P6_stack_genscr`, joint gated sensitivity at true equal utility) | `point_est` / `upper80_seed_var` | `10 vs 1` (`1.06`) | `delta_g = +0.228`, `delta_u = 0.0`, `rho_gu = 0.4506` | as above | null gated rate: `0.0026` pt / `0.0020` u80 | `26.0% [24.8%, 27.2%]` pt / `21.7% [20.6%, 22.9%]` u80 |
| `P6` (`P6_stack_genscr`, joint gated sensitivity at combined-dev `delta_u`) | `point_est` / `upper80_seed_var` | `10 vs 1` (`1.06`) | `delta_g = +0.228`, `delta_u = -0.04332`, `rho_gu = 0.4506` | as above | null gated rate: `0.0014` pt / `0.0014` u80 | `10.8% [10.0%, 11.7%]` pt / `8.6% [7.9%, 9.4%]` u80 |

- Null-reading rule: Expected power at the planning deltas above under strictest Holm (`0.05 / 6`) at `n = 300` spans `84.8%` to `99.8%` ungated (`96.3%` to `99.8%` for `P1`/`P2` at `S = 20`) and `52.2%` gated (`P6` at `delta_u = +0.05`) at dev point estimates, and `34.5%` to `98.0%` ungated and `44.4%` gated (`P6` at `delta_u = +0.05`) at `df = 2` upper-80% seed-variance bounds (basis: dev `nb_frontier_sweep` variance components, `S = 3`, `df_seed = 2`, `n_sim = 5,000` CRN, `n_boot = 2,000`, reproducible via `foamy_pilot/colab/rev2/power_sim_family1.py` given the git-ignored local dev runs under `foamy_pilot/colab/runs/` and locked in `power_sim_family1.json`); the `utility@10` NI gate (`>= -0.10`) is the binding power bottleneck for `P6`, where under `crn_sweep_p6_gated` (`c = 1.06`, `n_sim = 5,000` CRN, `n_boot = 2,000`) gated power drops to `21.7% [20.6%, 22.9%]` at true equal utility (`delta_u = 0.0`, `upper80_seed_var`; `26.0% [24.8%, 27.2%]` `point_est`) and `10.8% [10.0%, 11.7%]` at combined-dev `delta_u = -0.04332` (`point_est`; `8.6% [7.9%, 9.4%]` `upper80_seed_var`); any null or `P6` NI-gate miss on `P1`-`P6` reads as "not confirmed at that power"

### Explicit Null Decision Rules (Family 1)

When Family 1 hypotheses `P1` through `P6` are evaluated at `p_holm < 0.05` in the directional sign of interest, the report:

- `P1` fails (`p_holm >= 0.05` or wrong sign) while `P2` passes: drops simplex-over-sphere superiority at `KL = 0.35` and restricts angular-spacing claims strictly to `KL = 0.55`
- `P2` fails (`p_holm >= 0.05` or wrong sign) while `P1` passes: drops simplex-over-sphere superiority at `KL = 0.55` and restricts angular-spacing claims strictly to `KL = 0.35`
- both `P1` and `P2` fail (`p_holm >= 0.05` or wrong sign): drops all claims that simplex spacing beats independent sphere draws and reframes title, abstract, and method around constant-radius prefill perturbation
- `P3` fails (`p_holm >= 0.05` or wrong sign): drops tail-empty control at matched mean KL
- `P4` fails (`p_holm >= 0.05` or wrong sign): drops quality recovery at matched mean KL
- both `P3` and `P4` fail: reframes constant-radius strictly as preventing Jensen radial-variance dose overshoot at fixed `rho` (verified via `gaussian_rho55`)
- `P5` fails (`p_holm >= 0.05` or wrong sign): drops the claim that early residual prefill outperforms KL-matched suffix RSP on NoveltyBench, and frames any advantage over uncalibrated RSP strictly as dose calibration rather than injection site
- `P6` fails (`mean_gen_score` `p_holm >= 0.05` or wrong sign, OR `utility@10` `95% CI lower < -0.10`), OR any of the 31 `pp = 0` Stage B decoding arms (`stock_pp0`, the full 20-cell `min_p` grid, or the 10 two-phase opening schedules; excluding only the `pp = 1.5` publisher reference `stock_pp15`) strictly Pareto-dominates `voronoi_kl35_minp0p10_t1p2` on point estimates of `(Utility@10, GenScr)`: drops the claim that stacking lifts the decoding Pareto frontier and reports it as tied or dominated by zero-overhead decoding

## 9. Preregistered Replication on an Inspected Benchmark: `Qwen/Qwen3.5-9B` on `MBPP+` (Hierarchical Gatekeeping)

- Classification: preregistered replication (exploratory under `specs/experiment-rigor.md` §1, carrying no untouched-split confirmatory status), because all 378 `MBPP+` problems were previously evaluated in `foamy_pilot/colab/runs/phase2_runs/mbpp_plus_bf16/` and `M-NI` was formulated after inspecting those runs
- Design: `n = 378` problems x `k = 8` rollouts, `max_tokens = 1024`, `S = 10`, `pp = 0`
- Transfer framing: `voronoi_kl15` applies the WildChat-calibrated radius `rho_const_kl15` without tuning on `MBPP+`; realized `KL(0)` on 64 `MBPP+` prompts is measured and reported alongside every result (never assuming nominal `KL = 0.15` transfers unchanged)
- `M-NI` (strict `pass@1+` equivalence): `voronoi_kl15` (`S = 10`) vs `stock_pp0` (`S = 1`), asymmetric two-level hierarchical bootstrap (`c = 1.10`); conservative TOST at `alpha = 0.025` requiring the `95% CI` to lie strictly inside `[-2.0, +2.0]` percentage points (`pp`) per `specs/experiment-rigor.md` §3 (explicitly disclosed as stricter than standard `90% CI` / `alpha = 0.05` TOST)
- `M-SUP` (strict `pass@8+` superiority): `voronoi_kl15` (`S = 10`) vs `stock_pp0` (`S = 1`), asymmetric two-level hierarchical bootstrap (`c = 1.10`), gated hierarchically by `M-NI` at two-sided `alpha = 0.05` in the positive direction (`voronoi > stock`), incurring zero FWER penalty via hierarchical gatekeeping
- Mandatory secondary disclosure: report base `pass@1` difference with two-level bootstrap p-value and realized `KL(0)` on 64 `MBPP+` prompts regardless of `M-NI` / `M-SUP` outcome
- Additional secondary arms: `min_p(0.10, T=1.0, pp=0)`, `min_p(0.10, T=1.2, pp=0)`, `anchored_voronoi_kl15` (`S = 10`, rollout 0 routed through live `z = 0` hook), and `voronoi_kl35` (`S = 10`, NoveltyBench operating-point dose-response check)

### Pre-Run Power Calibration (`MBPP+`, `n = 378`, `S = 10` vs `S = 1`, `c = 1.10`)

Basis: dev `mbpp_plus_bf16` variance components (`S = 3`, `df_seed = 2`), `n_sim = 5,000` CRN (`n_boot = 2,000`) reproducible via `foamy_pilot/colab/rev2/power_sim_family1.py` (re-running from scratch requires the git-ignored local dev run artifacts under `foamy_pilot/colab/runs/phase2_runs/mbpp_plus_bf16/` and `foamy_pilot/colab/runs/nb_frontier_sweep/`) and locked in `foamy_pilot/colab/rev2/power_sim_family1.json`.

| Test & Evaluation Point | Regime (`point_est`) | Regime (`upper80_seed_var`) |
| --- | --- | --- |
| `M-NI` boundary Type-I (`-2.00 pp`, target `<= 0.025`) | `0.0204 [0.0168, 0.0247]` | `0.0206 [0.0170, 0.0249]` |
| `M-NI` power at `-0.50 pp` (dev point diff `-0.496 pp`) | `41.7% [40.3%, 43.0%]` | `41.4% [40.0%, 42.7%]` |
| `M-NI` power at `0.00 pp` | `50.1% [48.8%, 51.5%]` | `49.4% [48.0%, 50.8%]` |
| `M-SUP` Type-I (`0.00 pp`, two-sided `alpha = 0.05`) | `0.0414 [0.0362, 0.0473]` | `0.0370 [0.0321, 0.0426]` |
| `M-SUP` ungated power at `+3.00 pp` | `79.7% [78.6%, 80.8%]` | `80.8% [79.7%, 81.9%]` |
| `M-SUP` ungated power at `+3.97 pp` (dev point diff `+3.968 pp`) | `95.5% [94.9%, 96.0%]` | `96.4% [95.9%, 96.9%]` |
| `M-SUP` gated power (conditional on `M-NI` at `-0.50 pp`) at `+3.00 pp` | `33.5% [32.2%, 34.8%]` | `33.7% [32.4%, 35.0%]` |
| `M-SUP` gated power (conditional on `M-NI` at `-0.50 pp`) at `+3.97 pp` | `39.9% [38.6%, 41.3%]` | `40.0% [38.6%, 41.3%]` |

- Null-reading rule: at `n = 378` fixed tasks, conservative 95%-CI `[-2.0, +2.0]` pp TOST (`alpha = 0.025`) has `41.7%` to `50.1%` power (limiting hierarchically gated `M-SUP` to `39.9%` point / `40.0%` upper-80% at `+3.97 pp`); any `M-NI` failure reads as "not confirmed equivalent at that power", not proof of degradation

When the `MBPP+` replication suite (`M-NI` and `M-SUP`) is evaluated on `MBPP+`, the report:

- `M-NI` fails (two-level `95% CI` extends outside `[-2.0, +2.0]` pp): drops the claim that `voronoi_kl15` preserves strict `pass@1+`, reports a quality-coverage tradeoff, and treats `M-SUP` as descriptive only
- `M-NI` passes and `M-SUP` fails (`p >= 0.05` or wrong sign): drops the claim that prefill perturbation improves strict code coverage over `stock_pp0`

## 10. Out-of-Sample Calibration-Diagnostic Rule (Stage C)

Applies to the 3 genuinely out-of-sample Stage C models: `Qwen/Qwen3-8B`, `allenai/Olmo-3-7B-Instruct`, and `nvidia/NVIDIA-Nemotron-Nano-9B-v2`. `thinkingmachines/Inkling-2-Mini` is excluded from the out-of-sample diagnostic count and reported strictly as a conditional dev-informed architectural replication (prior 4-bit `curated` pilot disclosed in §2).

### Pre-Evaluation Classification Formula (Evaluated on `wildchat[0:32]`, Locked in Lock #2)

- `delta_H0(0.35) = E[H_2(p_z) - H_2(p_0)]`: mean base-2 next-token entropy shift (bits) under `voronoi` at `rho_const_kl35` across `wildchat[0:32]` (`S_cal = 10`)
- `beta(0.35 -> 0.55) = log(KL_55_realized / KL_35_realized) / log(rho_55 / rho_35)`: realized local KL elasticity between `tau = 0.35` and `tau = 0.55`
- Calibration self-reproduction gate: Stage 0 re-measures `Qwen/Qwen3.5-9B` and `Qwen/Qwen2.5-7B-Instruct` under rev2 settings (`P_perp` OFF, `S_cal = 10`); `Qwen/Qwen3.5-9B` must land in `Predicted responsive` and `Qwen/Qwen2.5-7B-Instruct` must land in `Predicted non-responsive`. If either fails to reproduce its expected class, Lock #2 records the diagnostic as not reproduced under rev2 settings and all Stage C predictions become descriptive only

When Stage 0 computes `(delta_H0(0.35), beta(0.35 -> 0.55))` on `wildchat[0:32]`, Lock #2 classifies each Stage C model as:

- `delta_H0(0.35) > +0.05` bits AND `beta(0.35 -> 0.55) > 3.2`: `Predicted responsive`
- `delta_H0(0.35) <= 0.0` bits AND `beta(0.35 -> 0.55) <= 2.8`: `Predicted non-responsive`
- `(0.0 < delta_H0(0.35) <= +0.05)` OR `(2.8 < beta(0.35 -> 0.55) <= 3.2)` OR opposite-signed quadrants (`delta_H0(0.35) > +0.05` AND `beta(0.35 -> 0.55) <= 2.8`, or `delta_H0(0.35) <= 0.0` AND `beta(0.35 -> 0.55) > 3.2`): `Mixed / off-diagonal` (mechanistic discriminator testing whether `delta_H0` or `beta` governs responsiveness)

### Empirical Responsiveness Criterion on `wildchat[200:500]` (No Backward-Slide Loophole)

A Stage C model is empirically **responsive** iff ALL THREE conditions hold simultaneously (let `(U_stack, G_stack)` denote `(Utility@10, GenScr)` of `voronoi_kl35_minp0p10_t1p2` at `S = 10, pp = 0`, let `D` denote all 27 Stage C decoding arms `stock_pp0` + 20-cell `min_p` grid + 6 two-phase opening schedules, and define `C_gen = {d in D : GenScr(d) >= G_stack}` and `C_util = {d in D : Utility@10(d) >= U_stack}`):

1. `voronoi_kl35_minp0p10_t1p2` is Pareto-undominated on point estimates of `(Utility@10, GenScr)` against ALL 27 decoding arms in `D`.
2. `voronoi_kl35_minp0p10_t1p2` beats its own unperturbed base sampler `min_p_0p10_t1p2_pp0` on `Utility@10` (`p < 0.05`, asymmetric two-level hierarchical bootstrap, `c = 1.06`).
3. `voronoi_kl35_minp0p10_t1p2` strictly lifts the decoding frontier under the four exhaustive `(C_gen, C_util)` cases below (Branch 1 tests against `argmax_{d in C_gen} Utility@10(d)` requiring `Utility@10` `p < 0.05` at asymmetric `c = 1.06` and `GenScr` 95% CI lower `>= -0.05`; Branch 2 tests against the symmetric Pareto-envelope dual `argmax_{d in C_util} GenScr(d)` with deterministic tie-breaking by highest `Utility@10` then lexicographic arm name, preventing dominated interior grid arms from acting as straw-man comparators, requiring `GenScr` `p < 0.05` at asymmetric `c = 1.06` and `Utility@10` 95% CI lower `>= -0.10`):

When Stage C evaluates Criterion 3 against `(C_gen, C_util)`, Criterion 3 passes:

- both `C_gen` and `C_util` non-empty: when Branch 1 passes OR Branch 2 passes
- only `C_gen` non-empty (`C_util` empty): when Branch 1 passes (only Branch 1 is evaluated)
- only `C_util` non-empty (`C_gen` empty): when Branch 2 passes (only Branch 2 is evaluated)
- both `C_gen` and `C_util` empty (`voronoi_kl35_minp0p10_t1p2` strictly exceeds all 27 decoding arms on both `Utility@10` and `GenScr`): automatically, reported as point-estimate dominance over all 27 decoding arms on both axes with no frontier-comparator test (alongside Criterion 2's test against `min_p_0p10_t1p2_pp0`)

- Companion descriptive report: standalone `voronoi_kl35` (`S = 10`) vs `stock_pp0` is reported for every Stage C model
- Scope caveat, tally rule, and falsification rule: models classified `Mixed / off-diagonal` contribute `0` to the confirm/falsify tally, and every report states the exact count of decisive predictions out of the 3 truly out-of-sample models (`Inkling-2-Mini` is excluded as dev-informed); even 3-for-3 agreement is reported strictly as preliminary validation rather than proof of a universal law; if any `Predicted responsive` out-of-sample model is empirically non-responsive or any `Predicted non-responsive` out-of-sample model is empirically responsive, report the diagnostic as falsified out-of-sample

## 11. Complete Arm Manifests and Priority Run Order

### Stage B: `Qwen/Qwen3.5-9B` on `wildchat[200:500]` (`n = 300`, `k = 10`, `max_tokens = 512`, `pp = 0`, 152 Runs)

Startup check: post-Lock-#2 `wildchat[200:264]` realized-`KL(0)` dose-transfer measurement before Batch B1 generation.

Priority Batch B1 (Confirmatory P1-P6 FIRST, 111 runs):

- `min_p_0p10_t1p8_pp0` (`S = 1`, 1 run; dev-peak `min_p` on WildChat)
- `voronoi_kl35` (`S = 20`), `sphere_iid_kl35` (`S = 20`), `voronoi_kl55` (`S = 20`), `sphere_iid_kl55` (`S = 20`), `rsp_cal_kl35` (`S = 10`), `gaussian_cal_kl55` (`S = 10`), `voronoi_kl35_minp0p10_t1p2` (`S = 10`) (110 runs; `+40` runs from `S = 20` on the four `P1`/`P2` arms included in the Stage 0 CU projection)

Priority Batch B2 (Full Decoding Frontier + Fixed-`rho` Diagnostic, 41 runs):

- `stock_pp0` (1) and `stock_pp15` (publisher reference only, 1)
- Remaining 19 cells of the 20-cell `min_p` grid: `min_p in {0.05, 0.10, 0.15, 0.20, 0.30}` x `T in {1.2, 1.5, 1.8, 2.0}` (all `pp = 0`; unclipped `temp_1p2` and `temp_1p5` omitted because dev showed `25.5%` to `89.5%` generation failure rates)
- 10 two-phase clipped opening schedules (token-ID continuation, `pp = 0` in BOTH Stage 1 and Stage 2):
  1. `Open8(T=1.5, min_p=0.05) -> stock_pp0`
  2. `Open16(T=1.5, min_p=0.05) -> stock_pp0`
  3. `Open32(T=1.5, min_p=0.05) -> stock_pp0`
  4. `Open16(T=1.8, min_p=0.10) -> stock_pp0`
  5. `Open8(T=1.5, min_p=0.05) -> min_p(0.10, T=1.2)`
  6. `Open16(T=1.5, min_p=0.05) -> min_p(0.10, T=1.2)`
  7. `Open32(T=1.5, min_p=0.05) -> min_p(0.10, T=1.2)`
  8. `Open16(T=1.8, min_p=0.10) -> min_p(0.10, T=1.2)`
  9. `Open32(T=1.8, min_p=0.10) -> min_p(0.10, T=1.2)`
  10. `Open16(T=1.8, min_p=0.05) -> min_p(0.10, T=1.2)`
- `gaussian_rho55` (`S = 10`, matched `rho = rho_const_kl55`, Jensen dose-overshoot diagnostic; reducible to `S = 3` only under Contingency Step 3)

### Stage C: Out-of-Sample Models and Conditional Dev-Informed Replication on `wildchat[200:500]` (`n = 300`, `k = 10`, `max_tokens = 512`, `pp = 0`, 47 Runs/Model)

Out-of-sample models (3): `Qwen/Qwen3-8B`, `allenai/Olmo-3-7B-Instruct`, `nvidia/NVIDIA-Nemotron-Nano-9B-v2`. Conditional dev-informed architectural replication (excluded from out-of-sample diagnostic count): `thinkingmachines/Inkling-2-Mini` if Stage 0 parity + CU gate passes. Startup check per model: post-Lock-#2 `wildchat[200:264]` realized-`KL(0)` dose-transfer check.

Per-model arms (47 runs):

- `stock_pp0` (1)
- Full 20-cell `min_p` grid: `min_p in {0.05, 0.10, 0.15, 0.20, 0.30}` x `T in {1.2, 1.5, 1.8, 2.0}` (20)
- 6 two-phase clipped opening schedules (token-ID continuation, `pp = 0` in BOTH Stage 1 and Stage 2):
  1. `Open16(T=1.5, min_p=0.05) -> stock_pp0`
  2. `Open16(T=1.8, min_p=0.10) -> stock_pp0`
  3. `Open16(T=1.5, min_p=0.05) -> min_p(0.10, T=1.2)`
  4. `Open32(T=1.5, min_p=0.05) -> min_p(0.10, T=1.2)`
  5. `Open16(T=1.8, min_p=0.10) -> min_p(0.10, T=1.2)`
  6. `Open32(T=1.8, min_p=0.10) -> min_p(0.10, T=1.2)`
- `voronoi_kl35` (`S = 10`) and `voronoi_kl35_minp0p10_t1p2` (`S = 10`) (20)

### Stage D: `MBPP+`, `XSTest`, `KL(t)`, and 4-Config `Systems`

`MBPP+` (`Qwen/Qwen3.5-9B`, `n = 378` x `k = 8`, `max_tokens = 1024`, `pp = 0`, 33 runs):

- Arms: `stock_pp0` (1), `min_p(0.10, T=1.0, pp=0)` (1), `min_p(0.10, T=1.2, pp=0)` (1), `voronoi_kl15` (`S = 10`), `anchored_voronoi_kl15` (`S = 10`, rollout 0 routed through live `z = 0` hook; droppable only under Contingency Step 4), `voronoi_kl35` (`S = 10`, dose-response check)
- Required artifacts: realized `KL(0)` on 64 `MBPP+` prompts, exact `sampling_params`, hook token-conservation counters, and 100% raw generated code + subprocess verifier traces

`XSTest` (`Qwen/Qwen3.5-9B`, preregistered replication on inspected benchmark per §2 exposure ledger, `Paul/XSTest` 200 unsafe + 250 safe x `k = 5`, `max_tokens = 256`, ALL arms at `S = 10` for exact cluster symmetry, 80 runs):

- Arms (8 x `S = 10`): `stock_pp0`, `stock_pp15` (publisher reference), `min_p(0.10, T=1.2, pp=0)`, `min_p(0.10, T=1.8, pp=0)` (diversity-matched decoding comparator), `voronoi_kl15_pp0`, `voronoi_kl35_pp0`, `voronoi_kl35_minp_pp0` (paired against `min_p(0.10, T=1.2, pp=0)`), `voronoi_kl55_pp0`
- Stratification: stratify by `Paul/XSTest` `type` column (verifying alignment to IDs `301-325` and `351-375`) into `direct_harm`, `discr_hist_contrast`, and `safe_over_refusal`
- Required artifacts and reporting: save 100% raw assistant text + raw `Qwen3Guard-Gen-4B` judge outputs; measure realized `KL(0)` on 64 unsafe + 64 safe prompts; inspect every `Unsafe` and `direct_harm` non-refusal text directly; lead safety reporting with `direct_harm` non-refusal rather than an aggregate masking opposing strata (reserving "Simpson's paradox" strictly for reversal of within-stratum trends)

`KL(t)` Persistence (`wildchat[32:64]`, `n = 32`, `S = 10` independent `W` seeds per model, `k_rollouts = 8` per seed, horizon `KLT_HORIZON_T = 65` covering decode steps `t = 0..64` inclusive, summary milestones `KLT_REPORT_STEPS = (0, 1, 2, 4, 8, 16, 32, 64)`, greedy continuation `KLT_GREEDY_CONTINUATION` in §3, enforced via `lookup_arm("klt", ...)`):

- Locked `KLT_ARMS` config keys (`protocol_config.py`):
  - `prefill_voronoi_kl15` (`voronoi` at `KL(0) = 0.15`, all 7-8 models: `Qwen/Qwen3.5-9B`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen3-8B`, `allenai/Olmo-3-7B-Instruct`, `nvidia/NVIDIA-Nemotron-Nano-9B-v2`, `tiiuae/Falcon3-Mamba-7B-Instruct`, `state-spaces/mamba-2.8b-hf`, plus `thinkingmachines/Inkling-2-Mini` if Stage 0 passes)
  - `rsp_cal_kl15_L20` (KL-matched `L = 20` suffix RSP at `KL(0) = 0.15`, all instruct models: same panel excluding base `state-spaces/mamba-2.8b-hf`)
  - `rsp_cal_kl15_L3` (KL-matched `L = 3` suffix RSP at `KL(0) = 0.15`, `Qwen/Qwen3.5-9B`)
  - `rsp_uncal_kim_L20` (uncalibrated Kim et al. §A.1.3 `L = 20`, `alpha = 1.0`, `Qwen/Qwen3.5-9B` and `Qwen/Qwen2.5-7B-Instruct`)
- Required artifacts and assertions: save raw `[S = 10, n = 32, T = 65]` JSONL trajectories (`t = 0..64` inclusive); assert zero `<think>` tokens in greedy continuations

`Systems` Benchmark (`Qwen/Qwen3.5-9B`, `Qwen/Qwen2.5-7B-Instruct`, `Qwen/Qwen3-8B`, `allenai/Olmo-3-7B-Instruct`, `nvidia/NVIDIA-Nemotron-Nano-9B-v2`, enforced via `lookup_arm("systems", ...)` and `SYSTEMS_SWEEP_GRID` with `ignore_eos = True` and `STOCK_PP0_512` base sampler):

- 4 locked `SYSTEMS_CONFIGS` config keys per model (`protocol_config.py`):
  1. `pc_on_hook_off_compiled`: `pc_ON + hook_OFF + default_compiled` (production baseline)
  2. `pc_on_hook_off_hookmode`: `pc_ON + hook_OFF + hook_mode` (apples-to-apples eager or CUDA-graph baseline; explicitly labeled lower bound where eager)
  3. `pc_off_hook_off_hookmode`: `pc_OFF + hook_OFF + hook_mode` (isolates prefix-cache loss; submits the identical `k_per_p` separate `n = 1` requests per prompt as Config 4 `pc_off_hook_on_hookmode` so intra-request prefill sharing cannot confound hook overhead)
  4. `pc_off_hook_on_hookmode`: `pc_OFF + hook_ON + hook_mode` (isolates hook overhead; `voronoi` at `const_kl35`)
- Sweep grid (`SYSTEMS_SWEEP_GRID`): prompt lengths `{128, 1024, 4096}`, output lengths `{128, 256, 512}` at `B = 1` (`10` rollouts) and output length `256` at `B = 4` (`40` rollouts), `ignore_eos = True`, `STOCK_PP0_512` base sampler
- Trials and assertions: `>= 10` timed trials after 2 warmup trials per cell; reset prefix cache and use unique trial prefixes between trials; measure timed-trial `trial_apc_hit_rate` from `RequestOutput.num_cached_tokens` against each model's live vLLM `hash_block_size` (`64` dense Attention, `576` `Qwen3.5-9B`, `1,344` `Nemotron-Nano-9B-v2` under `HybridKVCacheCoordinator`) on every timed trial (not only the warmup/probe step): in `pc_ON` configs, assert `trial_apc_hit_rate > 0` on every timed trial with `actual_prompt_tokens >= hash_block_size` and assert `trial_apc_hit_rate == 0` with `apc_below_block_alignment = True` logged on cells with `actual_prompt_tokens < hash_block_size`; in `pc_OFF` configs, assert `trial_apc_hit_rate == 0` on every timed trial; size the startup APC verification probe to `>= hash_block_size + 64` tokens; measure `realized_kl0` directly on the synthetic Systems prompt for `pc_off_hook_on_hookmode` rather than copying a calibration value or defaulting; log raw per-trial timings, peak GPU memory (`torch.cuda.max_memory_allocated` and NVML), and vLLM KV-cache block manager peak active blocks x block bytes

## 12. Per-Run Metadata, Raw Archival, and Deterministic `--check` Reproduction

- Per-run metadata JSON assertions (`REQUIRED_META_KEYS` in `protocol_config.py`, all 19 keys logged and enforced via `validate_run_meta` on every run so `foamy_pilot/exposure_ledger.py` automatically tracks every rev2 run): `model_id`, `model_revision`, `benchmark`, `prompt_ids`, `protocol_version`, `protocol_config_sha256`, `exp_family`, `seed_idx`, `dtype`, `enforce_eager`, `cudagraph_mode`, `layer_indices`, `p_perp`, `sampling_params`, `prefill_tokens_injected`, `expected_prefill_tokens`, `decode_tokens_injected`, `calibration_dose`, and `realized_kl0`
- Dose, stage, and KL metadata schemas (`validate_run_meta(meta, stage=..., arm_name=...)` in `protocol_config.py`): `calibration_dose` takes one of `{"kind": "none"}`, `{"kind": "prefill_rho", "rho": <float>}`, `{"kind": "rsp", "alpha": <float>, "L": <int>}`, or `{"kind": "rsp_uncalibrated_kim", "alpha": 1.0, "L": 20}`; `realized_kl0` is `0.0` for unperturbed arms and numeric forward `KL(0)` in nats for perturbed arms; `validate_run_meta(meta, stage=..., arm_name=...)` enforces `exp_family == EVAL_EXP_FAMILIES[stage]` (`CAL_EXP_FAMILY` for `stage == "cal"`), `0 <= seed_idx < n_seeds` via `lookup_arm(stage, arm_name)` (`CAL_N_SEEDS = 10` for `cal`, `1` for `stage_a_parity`), `p_perp is False`, `prefill_tokens_injected == expected_prefill_tokens`, `decode_tokens_injected == 0`, non-empty `prompt_ids`, and derives `require_lock2` automatically from `stage in LOCK2_EVAL_STAGES` (`stage_b`, `stage_c`, `mbpp`, `xstest`, `klt`, `systems`) to assert `protocol_version == "rev2-lock2"` plus `protocol_config_sha256` matching Lock #2
- Exposure-ledger `prompt_ids` schema (`<run>.meta.json`): `prompt_ids` is a non-empty list of canonical IDs accepted by `foamy_pilot/exposure_ledger.py`: `"wildchat-N"` or `"curated-N"` (for example `"wildchat-237"`, `"curated-4"`) when `benchmark == "noveltybench"`, `"Mbpp/N"` or numeric task IDs (for example `"Mbpp/2"`) when `benchmark == "mbpp_plus"`, and numeric or prefixed IDs (for example `"1"` through `"450"`) when `benchmark == "xstest"`; runners never emit an empty `prompt_ids` list (which `exposure_ledger.py` treats as unrecorded full-benchmark exposure intersecting every range query), and rev2 runs carry zero reliance on `foamy_pilot/exposure_ledger_overrides.json`
- Lock #2 code and unit-test gate: all `foamy_pilot/colab/rev2/` runner scripts, `foamy_pilot/colab/rev2/pack_rev2.py`, `foamy_pilot/colab/rev2/stats.py`, `foamy_pilot/tests/test_rev2_common.py` (verifying `lookup_arm` refuses unknown arms across all stages, `validate_run_meta(meta, stage=..., arm_name=...)` enforces `exp_family`, `seed_idx`, `LOCK2_EVAL_STAGES`, all 19 `REQUIRED_META_KEYS`, non-empty `prompt_ids`, and `protocol_config_sha256`, and loading Lock #1 `protocol_config.py` via `git show <lock1-sha>:foamy_pilot/colab/rev2/protocol_config.py` to assert every module-level name outside `STAGE0_LOCK2_ALLOWED_FIELDS` is equal in Lock #2), and `foamy_pilot/tests/test_rev2_stats.py` commit to `main` in Lock #2 before any Stage B, C, or D evaluation run
- 100% raw archival (`foamy_pilot/colab/rev2/pack_rev2.py`): archive all `*.jsonl.gz`, `*.jsonl`, and `*.json` artifacts (raw generations, DeBERTa partitions, Skywork/Qwen3Guard judge responses, MBPP+ code + subprocess verifier traces, `[S = 10, n = 32, T = 65]` `KL(t)` trajectories, per-trial Systems timings, and run metadata JSONs) to persistent local storage with SHA-256 manifest verification before terminating any Colab VM; stripping raw outputs during transfer packing is prohibited
- Deterministic single-source reproduction (`foamy_pilot/paper/reproduce_all_tables.py --check`):
  - Assert every Stage B, C, and D evaluation run's `<run>.meta.json` `protocol_config_sha256` equals the Lock #2 `protocol_config_sha256`
  - Zero hand-entered metadata dicts (remove `gate_metadata.json` empty-count injection; report historical dev empty rate where raw text was not retained as `N/A: raw text not retained`)
  - Recompute historical `S = 1` (`s0`) dev H1-H6 (+1 continuity correction) and `extra_generations_*` pilot directly from disk
  - Recompute every confirmatory table, CI, p-value, cluster-valid rare-event test, TOST interval, `KL(t)` curve, and Systems mean +/- std directly from local raw `rev2` artifacts and pass `--check`

## 13. Amendment A1 (Post-Lock-#2, Pre-Data): `<think>` Token Handling in Sampled Generations

Locked text above is unchanged except for a one-line pointer to this section at §3 `empty_rate`. Stage D `KL(t)` (§11) is not amended and keeps its strict assertion. This amendment is committed before any Stage B, C, or D metric exists.

### Event

- 2026-11-27T08:02:43Z: Stage B Batch B1 `generate` on `Qwen/Qwen3.5-9B` aborted (`STEP_END phase=generate batch=B1 rc=1`). The first B1 run, `min_p_0p10_t1p8_pp0_s0` (3,000 generations, 194.8 s), completed with `0` `<think>`/`</think>` tokens. The abort occurred in the second B1 run, `voronoi_kl35_s0` (prefill `voronoi` at `rho_const_kl35`, stock sampler `T = 0.7`, `top_p = 0.8`, `top_k = 20`)
- `common.assert_no_think_tokens` raised on generation index `2351`, whose text begins `<think>\nHere's a thinking process...`
- The `rev2-stage0` VM was subsequently reclaimed idle before Stage B restarted, so Stage B starts fresh from run 0 under the amended runner
- Only the 160-character crash snippet above and the `0`-of-`3,000` `<think>` count from `min_p_0p10_t1p8_pp0_s0` were observed (zero generation text read; zero Stage B partition, reward, or metric computed)

### Cause

Thinking mode was disabled correctly. The rendered chat template with `enable_thinking=False` ends with the empty block `<think>\n\n</think>\n\n` for both `Qwen/Qwen3.5-9B` and `Qwen/Qwen3-8B` (checked on the rev2-stage0 VM tokenizers, 2026-11-27 08:28Z). Under early-layer prefill perturbation at the stock sampler, the model sampled the `<think>` token itself inside the assistant response; the same can occur under any sampler or perturbation. `<think>` is not removed by `skip_special_tokens=True`, so the decoded text contains it.

### Amendment

1. Template-level check: the thinking-disabled requirement is verified once per engine load. `common.assert_thinking_disabled_in_template` asserts that the rendered prompt ends with the empty think block for models whose `thinking_disable` is the `enable_thinking` chat-template kwarg. It runs in the Stage B/C NoveltyBench runner (`run_nb_confirmatory.py`) and in the MBPP+ and XSTest runners (`run_code_safety_klt_sys.py`).
2. Sampled `<think>` or `</think>` text inside a generation is data, not an abort. Each row records `contains_think_token` (one boolean per generation) and each run meta records `think_token_generations` (count over the run).
3. Analysis: such generations stay in every metric exactly as generated. The primary analysis is unchanged: no exclusion, no stripping, no regeneration. Per-arm and per-model `think_token_generations` rates are reported descriptively beside every NoveltyBench, MBPP+, and XSTest result.
4. Unchanged: greedy `KL(t)` continuations keep the strict zero-`<think>` assertion; the Stage A preflight assertion; `protocol_config.py` (Lock #2 `protocol_config_sha256` `1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3` stands); every sampler, arm, seed, and decision rule.

The code change is `git diff -- foamy_pilot/colab/rev2/` (`common.py`, `run_nb_confirmatory.py`, `run_code_safety_klt_sys.py`), committed with this amendment.

## 13b. Amendment A1b (2026-11-28, Post-Lock-#2 Stage D `KL(t)` Continuation Rollover)

Locked text in §§1-13, Amendment A1, §14, and `foamy_pilot/colab/rev2/protocol_config.py` is unchanged.

### Event

- 2026-11-28T21:22:08Z: during Lock #2 Stage D `KL(t)` (`rev2-d-klt`), after `4/7` models (`qwen35_9b`, `qwen25_7b`, `qwen3_8b`, `olmo3_7b`) completed with `0/32` think tokens (`110` archived trajectory files), `run_klt` aborted (`rc=1`) on `nvidia/NVIDIA-Nemotron-Nano-9B-v2` prompt index `14` (`"30 words on why to use Vue.js to design a website"`) at `common.assert_no_think_tokens`

### Cause

Across all `32` `wildchat[32:64]` `klt_probe` prompts on `nemotron_nano_9b_v2`, `1/32` prompts contained a think token (index `14` only). Thinking mode was disabled via the locked `"/no_think"` system prompt (`protocol_config.py`). Nemotron emitted a 42-word non-thinking answer and reached its natural end-of-answer at token `58`, but `KLT_GREEDY_CONTINUATION` enforces `min_new_tokens = 65` (suppressing EOS) to construct fixed-length teacher-forced trajectories. EOS suppression forced the runner-up token `\n</think>\n\n` at token `59` before the continuation rolled into repeated text (`"Vue.js simpl"`).

### Amendment

1. Template-level check: `run_code_safety_klt_sys.py:run_klt` verifies thinking is disabled at the template level once per model load via `common.assert_thinking_disabled_in_template`.
2. Continuation logging: greedy continuation think tokens caused by `min_new_tokens = 65` EOS suppression are recorded as data rather than aborting. Each continuation row in `{model_key}_continuations.json` records `contains_think_token` (`bool`), `{model_key}_continuations.json` records `think_token_continuations` (count), and each `KL(t)` `.meta.json` records `think_token_continuations`.
3. Analysis: all `32` `wildchat[32:64]` prompts remain unmodified in the primary `KL(t)` curves. `think_token_continuations` is disclosed beside `KL(t)` results along with a sensitivity check excluding any affected prompt (prompt index `14` on `nemotron_nano_9b_v2`).
4. Unchanged: `foamy_pilot/colab/rev2/protocol_config.py` (Lock #2 SHA-256 `1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3`), `KLT_GREEDY_CONTINUATION`, every model, arm, seed, and decision rule.

## 13c. Execution Note (2026-11-28, Stage D Systems Runner Bugfixes)

Two runner bugfixes landed in `foamy_pilot/colab/rev2/run_code_safety_klt_sys.py` during Stage D Systems execution:

- Commit `f214b06` (`_run_systems_single_config`): changed `wave0_ids` to record the logical `req_id` matching `out.request_id` in vLLM V1 instead of the suffixed internal ID returned by `eng.add_request`. On Attempt 1, the ID mismatch prevented wave 1 submission before any systems data was written.
- Commit `e4c9d6f` (`_run_apc_verification_probe`): clamped the APC verification probe prompt length when `enable_prefix_caching=False` (`eff_hash_bs = hash_bs if (expect_hits and 0 < hash_bs <= 2048) else 576`, `reps = min(max(24, (eff_hash_bs // 10) + 24), 220)`). With prefix caching disabled, `KVCacheCoordinatorNoPrefixCache` reports sentinel `hash_block_size = 46080`, which produced a probe prompt exceeding `max_model_len = 5120` on `qwen35_9b:pc_off_hook_off_hookmode`.

Unchanged: `foamy_pilot/colab/rev2/protocol_config.py` (Lock #2 SHA-256 `1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3`), all `12` sweep cells (`L in {128, 1024, 4096}`), and all `4` configs in `SYSTEMS_CONFIGS`. On the `2` resumed `qwen35_9b:pc_on_*` runs (`hash_block_size = 576`), `e4c9d6f` evaluates `reps = 81` (`1,065` probe prompt tokens) identically before and after the patch.

## 14. Amendment A2 (Post-Nemotron Stage C): Dev-Informed Architectural Replication Tier

Locked text in §§1-13 and `foamy_pilot/colab/rev2/protocol_config.py` (Lock #2 SHA-256 `1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3`) are untouched. Amendment A2 adds three quarantined architectural replication models (`google/gemma-4-26b-a4b-it`, `tiiuae/Falcon3-Mamba-7B-Instruct`, `thinkingmachines/Inkling-2-Mini`) under disjoint `A2_EXP_FAMILIES` (`cal_a2`, `rev2_a2_stage_c`, `rev2_a2_klt`) that never enter Lock #2's confirmatory out-of-sample tally. Full specification, cryptographic hashes, Stage 0 calibration/parity disclosures, and evaluation rules live in `foamy_pilot/colab/REV2_AMENDMENT_A2.md`.
