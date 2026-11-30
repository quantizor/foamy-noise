# Foamy Noise Rev2 Amendment A4: Quarantined Verifiable Domain-Transfer Validation on `Inkling-2-Mini` (`MBPP+` and `MATH-500`)

Purpose: Test whether `thinkingmachines/Inkling-2-Mini`'s large Amendment A2 WildChat quality-diversity lift (`+0.274` GenScr standalone; `+1.111` GenScr stacked over top decoding) translates into verifiable code (`MBPP+`) and competition-math (`MATH-500`) problem-solving gains (`pass@1` and `pass@8`), or reflects open-ended WildChat style alone.

## Tier Classification, Quarantine, and Cryptographic Lock

- Tier: **Quarantined pre-specified follow-up / domain-transfer validation tier** (designed post-A2 after inspecting `Inkling-2-Mini`'s WildChat results; carries zero Lock #2 confirmatory weight and is never pooled into Lock #2 or Stage C responsiveness tallies).
- Parent locks asserted at runtime: Lock #2 `protocol_config.py` (`1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3`) and Amendment A2 `protocol_config_a2.py` (`923b183fccb466164014cb24add48728a773eff6258775e3668e78ff0d42e8d4`).
- Locked config: `foamy_pilot/colab/rev2/protocol_config_a4.py` (SHA-256 `e61a265d53dfe91a9d9053045635b7c50e12311ea32472c3284b3fd5522ea8e7`).
- Canonical output container: `foamy_pilot/colab/runs/rev2_a4_runs` (`_runs` suffix so `exposure_ledger.py` discovers `mbpp_plus/` and `math500/` as independent run folders).
- Both `mbpp_plus` (`Mbpp/2-809`) and `math500` (`math500-0-499`) verified untouched for `thinkingmachines/Inkling-2-Mini` via `foamy_pilot/exposure_ledger.py` prior to lock.

## Model, Runtime, and Zero-Shot Dose Transfer

- Model: `thinkingmachines/Inkling-2-Mini` pinned explicitly to HF revision `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (passed via `revision=` to vLLM and verified against both `llm.llm_engine.model_config.revision` and `try_to_load_from_cache(..., revision=...)` snapshot path), served in native `NVFP4+MXFP8` on vLLM nightly with `enforce_eager=True`, `language_model_only=True`, `reasoning_effort="none"` plus manual assistant suffix `<|message_model|><|content_text|>` (identical to Amendment A2 Stage C).
- Single-engine execution: one `LLM` + `Inkling2VLLMPrefillInjector` (`uses_run_layer_wrapper is True` asserted) per benchmark runs matched-batch live `z=0` parity (`n=4` clean vs `n=4` perturbed `z=0`, `z0_max_logit_diff == 0.0`), one clean pass + two dose-transfer passes (`n=64`, with hook token conservation asserted on every pass and `dose_transfer.meta.json` written for ledger attribution), and all pending generation runs without mid-process engine teardown. Note that vLLM-only `realized_kl0` on `NVFP4+MXFP8` includes the ~`+0.05`–`+0.06` nat W4A4 batch-size noise floor documented in `REV2_AMENDMENT_A2.md`.
- Injection band: Prelude layers `(0, 1, 2, 3)`, subspace `d=16`, `p_perp=False`, zero decode-step hooks.
- Zero-shot WildChat-calibrated doses transferred unmodified from `protocol_config_a2.py`:
  - `voronoi_kl15`: `rho = 16.0` (calibrated on `wildchat_0_32` to `0.149745` nats; replicates `Qwen3.5-9B`'s Stage D `MBPP+` dose).
  - `voronoi_kl35`: `rho = 23.0` (calibrated on `wildchat_0_32` to `0.349458` nats; replicates `Inkling-2-Mini`'s Stage C standalone and stacked dose).
- Runtime invariants logged and validated on every run via `validate_a4_run_meta`: `arm`, `model_revision`, `dtype == "nvfp4_mxfp8"`, `enforce_eager is True`, `max_num_seqs`, `layer_indices == [0, 1, 2, 3]`, `sampling_params` parity, `realized_kl0`, `z0_max_logit_diff == 0.0`, `prefill_tokens_injected == expected_prefill_tokens` (`> 0` for prefill, `0` for decoding), `decode_tokens_injected == 0`, `rsp_tokens_injected == 0`, `empty_rate` (`pc.is_empty_generation`), `zero_token_eos_rate` (`non_eos == 0`), and `think_token_generations`.

## Benchmarks, Arms, and Held-Constant Samplers

Both benchmarks run the identical 6-arm design (`33` runs/benchmark, `k=8` rollouts/prompt, CRN `seed_sampler(exp_family, p_idx, r_idx, seed_idx)`). Non-treatment sampler constants match Rev2 Lock #2 / A2 identically within each compared pair:

| Arm | Type | Dose (`rho`) | Sampler (exact Rev2 parity) | Seeds (`S`) |
| --- | --- | --- | --- | --- |
| `stock_pp0` | Decoding control | `none` | `T=0.7, top_p=0.8, top_k=20, min_p=0.0, pp=0.0, rp=1.0` | `1` |
| `min_p_0p10_t1p2_pp0` | Stack base control | `none` | `T=1.2, top_p=1.0, top_k=-1, min_p=0.10, pp=0.0, rp=1.0` | `1` |
| `min_p_0p10_t1p8_pp0` | Strong decoding control | `none` | `T=1.8, top_p=1.0, top_k=-1, min_p=0.10, pp=0.0, rp=1.0` | `1` |
| `voronoi_kl15` | Prefill standalone | `16.0` | `T=0.7, top_p=0.8, top_k=20, min_p=0.0, pp=0.0, rp=1.0` | `10` (`s0..s9`) |
| `voronoi_kl35` | Prefill standalone | `23.0` | `T=0.7, top_p=0.8, top_k=20, min_p=0.0, pp=0.0, rp=1.0` | `10` (`s0..s9`) |
| `voronoi_kl35_minp0p10_t1p2` | Prefill stacked | `23.0` | `T=1.2, top_p=1.0, top_k=-1, min_p=0.10, pp=0.0, rp=1.0` | `10` (`s0..s9`) |

1. **`MBPP+` (`evalplus/mbppplus`, `n=378`, `k=8`, `max_tokens=1024`, `max_model_len=4096`, `99,792` generations):**
   - Exact Lock #2 Stage D prompt template, Python extraction, official `base + plus` subprocess verification, and metrics: `p1_plus`, `p8_plus`, `p1_base`, `p8_base`, `dist_ast_plus` (mean distinct passing canonical ASTs across all 378 tasks, `0` when no rollout passes, matching Lock #2), and `dist_cf_plus`.
2. **`MATH-500` (`HuggingFaceH4/MATH-500`, test split `0:500`, `task_id` `math500-000..499`, `k=8`, `max_tokens=2048`, `max_model_len=6144`, `132,000` generations):**
   - Prompt instructs step-by-step solution with final answer inside `\boxed{}`.
   - Official `math-verify` package required at `--stage verify` startup (subprocess-isolated timed SymPy fallback only for non-parsed expressions; `math_verify_version`, `sympy_version`, and per-method counts written to `verified/verify_meta.json`). Metrics: unbiased `pass@1`, `pass@8`, plus difficulty stratification across MATH Levels 1-5 and combined Levels 4-5.

## Pre-Specified Evaluation and Decision Rules

Deterministic evaluation runs via `run_a4_inkling_bench.py --stage summarize` (`--check` byte-identical verification, validating all `.meta.json` files, raw generation counts, `dose_transfer.json`, and `verify_meta.json`), reusing `stats.evaluate_mbpp_tost_and_sup` (`B=10,000`, `boot_seed=42`, CI-inversion two-sided p-values with raw floor `2/10,001 = 0.0002` and Holm `m=2` floor `4/10,001 = 0.0004`, asymmetric `c=1.10` transferred from `MBPP+` `n=378` to `MATH-500` `n=500`, two-sided TOST margin `ni_margin=0.02`, i.e., `(-2.0, +2.0)` pp, hierarchical gatekeeping). Multiplicity correction `m=2` applies within each benchmark's two standalone doses; cross-benchmark and stack contrasts are reported separately without pooling:

- **Primary standalone family (Holm-Bonferroni `m=2` per benchmark, exact sampler parity):**
  1. `voronoi_kl15` vs `stock_pp0`: TOST `(-2.0, +2.0)` pp on `pass@1(+)` (`M-NI` / `MATH-NI`) and gated Holm-adjusted superiority (`p_holm < 0.05`, `diff > 0`) on `pass@8(+)` (`M-SUP` / `MATH-SUP`).
  2. `voronoi_kl35` vs `stock_pp0`: identical gated TOST + Holm-adjusted superiority (`m=2`).
- **Matched stack contrast (exact sampler parity, non-confounded):**
  - `voronoi_kl35_minp0p10_t1p2` vs `min_p_0p10_t1p2_pp0` (never tested against `stock_pp0` as a primary treatment effect because the base sampler differs).
- **Descriptive frontier comparison:**
  - `voronoi_kl35_minp0p10_t1p2` against all three decoding controls (`stock_pp0`, `min_p_0p10_t1p2_pp0`, `min_p_0p10_t1p8_pp0`) on `pass@1(+)`, `pass@8(+)`, plus `dist_ast_plus` / `p1_base` / `dist_cf_plus` on `MBPP+` and Level 1-5 / Level 4-5 stratification on `MATH-500`.

## Post-Run Provenance and Audit Disclosures

Both benchmarks completed cleanly on Blackwell G4 (`33` runs / `99,792` `MBPP+` programs and `33` runs / `132,000` `MATH-500` rollouts, `0.00%` empties, exact prefill token conservation `2,079,104/2,079,104` on `MBPP+` and `1,816,960/1,816,960` on `MATH-500`, `0` decode/RSP firings, `z=0` logit diff `0.0`, official `math-verify 0.9.0` with `0` fallback rows) and are archived locally under `foamy_pilot/colab/runs/rev2_a4_runs/{mbpp_plus,math500}/`:

1. **`MBPP+` opening-fence clamping and `Mbpp/255`:** `dose_transfer` `KL(0)` was `0.000112` nats (`rho=16`, `99.98%` fenced across all 378 tasks) and `0.055861` nats (`rho=23`, `98.41%` fenced plus NVFP4 batch floor) due to deterministic ```` ```python ```` openings. `Mbpp/255` hits the `RLIMIT_AS=2 GiB` subprocess memory ceiling across arms (`0/264` plus passes).
2. **Stripped `<|content_thinking|>` special-token telemetry:** `comp.text` strips `special=true` thinking markers prior to string checks. From raw `token_lens`, `non_eos_token_lens`, and `finish_reasons`, stripped special tokens occurred on `0.00%` decoding, `0.01%` `voronoi_kl15`, `1.22%` `voronoi_kl35`, and `1.27%` stack on `MBPP+`, and `0.05%-0.40%` decoding, `0.14%` `voronoi_kl15`, `1.16%` `voronoi_kl35`, and `1.38%` stack on `MATH-500` (zeroing all `1,101` stripped `MATH-500` rollouts shifts `pass@8` by at most `-0.18` pp).
3. **`MATH-500` two-sided TOST gate and leaked-scratchpad forensics:** Under the locked two-sided `(-2.0, +2.0)` pp TOST gate, `m_ni_passed` and `m_sup_holm_passed` evaluate `False` on `MATH-500` strictly because `pass@1` overshot `+2.0` pp upward (`+4.35` / `+4.17` pp; `pass1_non_inferior_lower_only = True`, `m_sup_p_holm = 0.0004`). Raw-rollout inspection showed `58/62` stock `pass@8` failures had `0/8` `\boxed{}` outputs (including `19.80%` trailing empty `\boxed{}` in leaked internal-planning notes, which `extract_boxed_answer` `rfind` did not skip; conservative against Voronoi), while `acc | boxed` declined `96.07% -> 86.90%`.
4. **Cross-platform BLAS `--check` tolerance:** Archived `summary.json` files were generated on Linux x86_64 BLAS and SHA-locked in `MANIFEST.json`; macOS arm64 Accelerate differs by `1` ULP (`~2e-17`) in `stats.py` matrix products (flipping 1 zero-tie bootstrap draw on `mbpp_plus` `p8_base`), handled via tolerance verification in `summarize_a4_benchmark(..., check=True)` while leaving frozen archive files untouched.
