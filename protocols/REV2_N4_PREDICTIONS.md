# Foamy Noise Rev2 Lock #2: Pre-Evaluation Predictions and Stage 0 / Stage A Record

Lock #2 record required by `foamy_pilot/colab/REV2_CONFIRMATORY_PROTOCOL.md` §1 and §4. Every figure below is read from the committed Lock #1 protocol, the Lock #2 `foamy_pilot/colab/rev2/protocol_config.py`, and the six Stage 0 / Stage A summary files in `data/rev2_preflight_summaries/` (git-ignored; hashes in `MANIFEST.json`), cross-checked against the raw artifacts under `foamy_pilot/colab/runs/rev2_preflight_runs/` (`calibration_runs/`, `hook_parity_runs/`, `stage_a_runs/`). Zero reads or generations touched `wildchat[200:500]`, `MBPP+`, or `XSTest`. Nothing here amends a Lock #1 arm, split, sampler, seed, inflation factor, or metric definition.

## 1. Cryptographic Record

### Lock #1 Commit Chain (`main`)

| Commit | Date | Subject | `protocol_config_sha256` at commit |
| --- | --- | --- | --- |
| `7440e53` | 2026-11-26 | Commit rev2 confirmatory protocol (original Lock #1), protocol config, 5,000-rep CRN power simulation | `8c8fd4b8d080fc3277a76bdcf5e3644f99998a045496a3b76b8a2835a7e4c7f3` |
| `b4747f1` | 2026-11-26 | Amend #1: calibrated-dose Stage 0 parity, native NemotronH | `80574dd2366349b51c64711500f826a0d06798ca709bc9e7d5534a1bf3bdb401` |
| `63a0ef6` | 2026-11-27 | Amend #2: Stage C Branch 2 symmetry, contingency lock, Systems parity, Mbpp ledger | `94c873747285543b699e0acb569a486d80c08ba62f79d31a5ce358d09c00ed7e` |
| `093139d` | 2026-11-27 | Amend #3: full-vocab excess-KL batch parity, stats freeze, MANIFEST ignore | `94c873747285543b699e0acb569a486d80c08ba62f79d31a5ce358d09c00ed7e` |
| `e8fe2ae` | 2026-11-27 | Amend #4 (pre-eval): Skywork BF16 boundary envelope, Systems APC `hash_block_size` alignment; `git rev-parse HEAD` at verification | `94c873747285543b699e0acb569a486d80c08ba62f79d31a5ce358d09c00ed7e` |

- Lock #1 `protocol_config_sha256`: `94c873747285543b699e0acb569a486d80c08ba62f79d31a5ce358d09c00ed7e` (recomputed from `git show` of `63a0ef6`, `093139d`, and `e8fe2ae`; equal at all three; `protocol_version = "rev2-lock1"`)
- Final Lock #1 commit (`git rev-parse HEAD` at verification, the last commit before Lock #2): `e8fe2ae50697ca92a856718871d71a2beeb051ac`; `git show e8fe2ae:foamy_pilot/colab/rev2/protocol_config.py` is the Lock #1 config for the Lock #2 immutability test (the test constant is `e8fe2ae`)
- Stage 0 and Stage A summaries ran under the Lock #1 hash (every summary JSON and `MANIFEST.json` carries `protocol_version = "rev2-lock1"` and the same hash)
- Stage 0 calibration hash split (`cal_*.meta.json` `protocol_config_sha256`, all 8 files read in `calibration_runs/`): `80574dd2...` (`b4747f1`) in 6 of 8 (`qwen35_9b`, `qwen25_7b`, `qwen3_8b`, `olmo3_7b`, `falcon3_mamba_7b`, `mamba_2p8b_base`); `94c87374...` (`e8fe2ae`) in `nemotron_nano_9b_v2` and `inkling2_mini`. Reason: those 6 calibration results were reused from the cache, not recomputed. `git diff b4747f1 e8fe2ae -- foamy_pilot/colab/rev2/protocol_config.py` changes no calibration parameter; it adds `CONTINGENCY_STEPS_APPLIED` (`()`, also appended to `STAGE0_LOCK2_ALLOWED_FIELDS`), `seed_sampler_stage2`, and `extract_calibrated_rho`. Downstream verifiers accept either hash for Stage 0 calibration artifacts only; every other artifact must carry `94c87374...`
- Lock #2 `protocol_config_sha256`: `1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3` (`PROTOCOL_VERSION = "rev2-lock2"`; recomputed with `protocol_config_sha256()` on the working-tree file)

### Lock #1 to Lock #2 Delta (`STAGE0_LOCK2_ALLOWED_FIELDS`, 7 fields)

| # | Field | Lock #1 value | Lock #2 value |
| --- | --- | --- | --- |
| 1 | `PROTOCOL_VERSION` | `"rev2-lock1"` | `"rev2-lock2"` |
| 2 | `MODELS.nemotron_nano_9b_v2.vllm_execution` | `{enforce_eager: None, language_model_only: False, cudagraph_mode: None}` | `{enforce_eager: True, language_model_only: False, cudagraph_mode: None}` |
| 3 | `MODELS.inkling2_mini.vllm_execution` | `{enforce_eager: None, language_model_only: True, cudagraph_mode: None}` | unchanged (`enforce_eager: None`); Inkling-2-Mini never reached vLLM (§5) |
| 4 | `INKLING2_STAGE_C_ADMITTED` | `None` | `False` |
| 5 | `SKYWORK_REWARD_BACKEND` | `None` | `"vllm"` |
| 6 | `CALIBRATED_DOSES` | `{}` | populated for 7 models (§3) |
| 7 | `CONTINGENCY_STEPS_APPLIED` | `()` | `()` (no step triggered, §7) |

- Working-tree status at verification: `foamy_pilot/colab/rev2/protocol_config.py` modified and uncommitted; `foamy_pilot/colab/rev2/{__init__,calibrate,common,pack_rev2,run_code_safety_klt_sys,run_nb_confirmatory,run_preflight,stats}.py`, `foamy_pilot/tests/test_rev2_common.py`, and `foamy_pilot/tests/test_rev2_stats.py` untracked. All commit together with this file (§4 Lock #2 Commit).
- Diff scope: `git diff` of `protocol_config.py` against `e8fe2ae` touches only the 7 fields above (`PROTOCOL_VERSION`, `INKLING2_STAGE_C_ADMITTED`, `SKYWORK_REWARD_BACKEND`, `CALIBRATED_DOSES`, and the Nemotron `vllm_execution` line; `CONTINGENCY_STEPS_APPLIED` and Inkling `vllm_execution` are value-equal).

### `wildchat[200:500]` Zero-Exposure Verification

`uv run python foamy_pilot/exposure_ledger.py --check-untouched <model> noveltybench "wildchat[200:500]"` at verification (`35 run folders` scanned; Lock #1 scanned 19):

| Model | Exit | Output |
| --- | --- | --- |
| `Qwen/Qwen3.5-9B` | 0 | untouched (no exposure recorded in 35 run folders) |
| `Qwen/Qwen3-8B` | 0 | untouched (no exposure recorded in 35 run folders) |
| `allenai/Olmo-3-7B-Instruct` | 0 | untouched (no exposure recorded in 35 run folders) |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | 0 | untouched (no exposure recorded in 35 run folders) |
| `thinkingmachines/Inkling-2-Mini` | 0 | untouched (no exposure recorded in 35 run folders) |
| `Qwen/Qwen2.5-7B-Instruct` | 0 | untouched (no exposure recorded in 35 run folders) |

## 2. Self-Reproduction Calibration Gate

Split `wildchat[0:32]` (32 prompts), `S_cal = 10`, `exp_family = "cal"`, `k_cal = 8`, `P_perp = False` (`p_perp: false`), voronoi at `rho_const_kl35`. `delta_H0(0.35)` in bits (summary key `delta_h0_35_bits`); `beta` is `beta(0.35 -> 0.55)`.

| Model | Delta H0(0.35) (bits) | beta | Expected class | Observed class | Pass |
| --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-9B` | `0.435364` | `3.835706` | Predicted responsive | Predicted responsive | True |
| `Qwen/Qwen2.5-7B-Instruct` | `-0.065435` | `2.474321` | Predicted non-responsive | Predicted non-responsive | True |

- `self_reproduction_gate.passed = true`; `stage_c_predictions_status = "confirmatory_active"`; the Stage C predictions in §3 are confirmatory, not descriptive

## 3. Locked Out-of-Sample Stage C Pre-Evaluation Predictions

Computed on `wildchat[0:32]` only. Zero `wildchat[200:500]` data read. Classification formula (protocol §10): `Predicted responsive` iff `delta_H0(0.35) > +0.05` bits AND `beta > 3.2`; `Predicted non-responsive` iff `delta_H0(0.35) <= 0.0` bits AND `beta <= 2.8`; every other cell is `Mixed / off-diagonal`.

| Model | Delta H0(0.35) (bits) | beta | Locked classification | Decisive for tally |
| --- | --- | --- | --- | --- |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `0.198411` | `8.650003` | `Predicted responsive` | yes |
| `Qwen/Qwen3-8B` | `0.20634` | `1.88471` | `Mixed / off-diagonal` | no (0 to tally; mechanistic discriminator) |
| `allenai/Olmo-3-7B-Instruct` | `0.070893` | `2.874985` | `Mixed / off-diagonal` | no (0 to tally; mechanistic discriminator) |

- Mixed-cell reasons: `qwen3_8b` has `delta_H0 > +0.05` AND `beta <= 2.8` (opposite-signed quadrant); `olmo3_7b` has `delta_H0 > +0.05` and `2.8 < beta <= 3.2` (beta band)
- `nvidia/NVIDIA-Nemotron-Nano-9B-v2`: `delta_H0 > +0.05` AND `beta > 3.2` (`beta = 8.650003`, the largest of the 5 models)
- Tally at lock: 1 decisive prediction (`nemotron_nano_9b_v2`, `Predicted responsive`) and 2 mechanistic off-diagonal models (`qwen3_8b`, `olmo3_7b`) out of the 3 out-of-sample models; 0 `Predicted non-responsive` out-of-sample models. `thinkingmachines/Inkling-2-Mini` is not admitted (§5) and contributes no prediction.

### Pre-Committed Evaluation Rules (verbatim from Lock #1 §10, unchanged)

- Falsification: a `Predicted responsive` out-of-sample model that is empirically non-responsive falsifies the diagnostic out-of-sample; a `Predicted non-responsive` model that is empirically responsive does the same; `Mixed / off-diagonal` models contribute `0` to the confirm/falsify tally
- With 1 decisive predicted-responsive model, the confirm/falsify outcome rests on `nemotron_nano_9b_v2` alone: empirically responsive reads as 1-for-1 preliminary agreement (never proof of a universal law); empirically non-responsive reads as falsified out-of-sample. Every report states the exact count of decisive predictions out of the 3 out-of-sample models (here 1 of 3).
- A Stage C model is empirically **responsive** iff ALL THREE hold, with `(U_stack, G_stack)` = `(Utility@10, GenScr)` of `voronoi_kl35_minp0p10_t1p2` at `S = 10, pp = 0`, `D` = all 27 Stage C decoding arms (`stock_pp0`, 20-cell `min_p` grid, 6 two-phase opening schedules), `C_gen = {d in D : GenScr(d) >= G_stack}`, `C_util = {d in D : Utility@10(d) >= U_stack}`:
  1. `voronoi_kl35_minp0p10_t1p2` is Pareto-undominated on point estimates of `(Utility@10, GenScr)` against all 27 arms in `D`
  2. `voronoi_kl35_minp0p10_t1p2` beats `min_p_0p10_t1p2_pp0` on `Utility@10` (`p < 0.05`, asymmetric two-level hierarchical bootstrap, `c = 1.06`)
  3. `voronoi_kl35_minp0p10_t1p2` strictly lifts the decoding frontier per the case table below
- Branch 1 tests against `argmax_{d in C_gen} Utility@10(d)`: requires `Utility@10` `p < 0.05` at asymmetric `c = 1.06` and `GenScr` 95% CI lower `>= -0.05`
- Branch 2 tests against `argmax_{d in C_util} GenScr(d)` (ties broken by highest `Utility@10`, then lexicographic arm name): requires `GenScr` `p < 0.05` at asymmetric `c = 1.06` and `Utility@10` 95% CI lower `>= -0.10`
- Mechanistic-diagnostic reading: the `Mixed / off-diagonal` models test whether `delta_H0` or `beta` governs responsiveness; their empirical responsive/non-responsive outcome is reported descriptively and never enters the tally
- Companion descriptive report: standalone `voronoi_kl35` (`S = 10`) vs `stock_pp0` for every Stage C model

| `(C_gen, C_util)` state | Criterion 3 passes when |
| --- | --- |
| both non-empty | Branch 1 passes OR Branch 2 passes |
| only `C_gen` non-empty | Branch 1 passes (only Branch 1 evaluated) |
| only `C_util` non-empty | Branch 2 passes (only Branch 2 evaluated) |
| both empty | automatically; reported as point-estimate dominance over all 27 arms on both axes, no frontier-comparator test (Criterion 2 still tested) |

## 4. Stage 0 Calibration (8-Model Panel, `wildchat[0:32]`)

Model status (`model_statuses`): 7 `ok`, `inkling2_mini` `load_failed`. HF revisions: the 5 vLLM models from `STAGE0_HOOK_PARITY_SUMMARY.json` `model_revision`; Falcon3-Mamba and mamba-2.8b from `model_revision` in `calibration_runs/cal_falcon3_mamba_7b/` and `calibration_runs/cal_mamba_2p8b_base/` (`.json` and `.meta.json` agree; the calibration summary records none). Only Inkling-2-Mini (`cal_inkling2_mini.meta.json` `model_revision = "unknown"`; never loaded) and the two scorers come from the `rev2-stage0` Colab VM Hugging Face cache listing (`/root/.cache/huggingface/hub/models--*/snapshots/`, read 2026-11-27 07:24Z on the VM that ran Stage 0 / Stage A; one snapshot per repo cached). Scorer revisions from the same listing: `Skywork/Skywork-Reward-Gemma-2-27B-v0.2` = `a92f2ec997c806de469ff287ef3b71982e886fc2`, `yimingzhang/deberta-v3-large-generation-similarity` = `4e11444c12adf9837e58ae1e598472c45b1d3bd9`.

| Model | HF revision | Role | Status |
| --- | --- | --- | --- |
| `Qwen/Qwen3.5-9B` | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` | Primary; self-reproduction | `ok` |
| `Qwen/Qwen2.5-7B-Instruct` | `a09a35458c702b33eeacc393d103063234e8bc28` | Continuity; self-reproduction | `ok` |
| `Qwen/Qwen3-8B` | `b968826d9c46dd6066d109eabc6255188de91218` | Stage C out-of-sample | `ok` |
| `allenai/Olmo-3-7B-Instruct` | `6e5971d9eba42665f5bd5a0fcf047f299ce1dccc` | Stage C out-of-sample | `ok` |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `6533e8de2c68e4536bf7c411d7a3ce5734111476` | Stage C out-of-sample | `ok` |
| `thinkingmachines/Inkling-2-Mini` | `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` (VM cache) | Conditional; excluded (§5) | `load_failed` |
| `tiiuae/Falcon3-Mamba-7B-Instruct` | `79268d5c8e650ec0ec24aad2729bfc906f569580` (`cal_falcon3_mamba_7b`) | Pure-SSM `KL(t)` control | `ok` |
| `state-spaces/mamba-2.8b-hf` | `96c48e0292b63f5346b6d30061af2551f7101e26` (`cal_mamba_2p8b_base`) | Pure-SSM base `KL(t)` control | `ok` |

### Locked `CALIBRATED_DOSES` (voronoi / sphere constant-radius, `rho` on `S^{15}(4)`; Gaussian; suffix RSP)

| Model | Dose key | `rho` | Realized `KL(0)` (nats) | Delta H0 (bits) |
| --- | --- | --- | --- | --- |
| `qwen35_9b` | `const_kl15` | `0.914062` | `0.15061` | `0.104715` |
| `qwen35_9b` | `const_kl35` | `1.215775` | `0.3496` | `0.435364` |
| `qwen35_9b` | `const_kl55` | `1.367746` | `0.549258` | `0.819784` |
| `qwen35_9b` | `gauss_kl55` | `1.29061` | `0.550112` | `0.756023` |
| `qwen25_7b` | `const_kl15` | `5.25` | `0.15064` | `-0.036262` |
| `qwen25_7b` | `const_kl35` | `7.311035` | `0.349947` | `-0.065435` |
| `qwen25_7b` | `const_kl55` | `8.78181` | `0.550771` | `-0.04898` |
| `qwen3_8b` | `const_kl15` | `3.65625` | `0.149832` | `0.110989` |
| `qwen3_8b` | `const_kl35` | `5.291565` | `0.350369` | `0.20634` |
| `qwen3_8b` | `const_kl55` | `6.717807` | `0.549368` | `0.298172` |
| `olmo3_7b` | `const_kl15` | `1.03125` | `0.150722` | `0.016079` |
| `olmo3_7b` | `const_kl35` | `1.377686` | `0.349734` | `0.070893` |
| `olmo3_7b` | `const_kl55` | `1.611784` | `0.549145` | `0.150564` |
| `nemotron_nano_9b_v2` | `const_kl15` | `0.832031` | `0.149449` | `0.106959` |
| `nemotron_nano_9b_v2` | `const_kl35` | `0.950661` | `0.350401` | `0.198411` |
| `nemotron_nano_9b_v2` | `const_kl55` | `1.001722` | `0.550943` | `0.251615` |
| `falcon3_mamba_7b` | `const_kl15` | `0.279297` | `0.149999` | `-0.049279` |
| `mamba_2p8b_base` | `const_kl15` | `0.539062` | `0.150566` | `0.040649` |

| Model | Dose key | `alpha` | `L` (requested) | Realized `KL(0)` (nats) | `embed_mean` | `embed_std` | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen35_9b` | `rsp_kl15_L20` | `6.0` | `2` (`20`) | `0.150915` | `8.42e-06` | `0.01346625` | `L` stepped down |
| `qwen35_9b` | `rsp_kl35_L20` | `0.000332` | `20` (`20`) | `0.350437` | `8.42e-06` | `0.01346625` |  |
| `qwen35_9b` | `rsp_kl35` | `0.000332` | `20` (`20`) | `0.350437` | `8.42e-06` | `0.01346625` |  |
| `qwen35_9b` | `rsp_kl15_L3` | `6.0` | `2` (`3`) | `0.150915` | `8.42e-06` | `0.01346625` | `L` stepped down |
| `qwen25_7b` | `rsp_kl15_L20` | `0.0` | `11` (`20`) | `0.149587` | `7.04e-06` | `0.01364101` | `L` stepped down |
| `qwen3_8b` | `rsp_kl15_L20` | `0.000977` | `20` (`20`) | `0.149772` | `1.506e-05` | `0.02205015` |  |
| `olmo3_7b` | `rsp_kl15_L20` | `0.371094` | `20` (`20`) | `0.151473` | `-0.00012778` | `0.12573233` |  |
| `nemotron_nano_9b_v2` | `rsp_kl15_L20` | `0.0` | `1` (`20`) | `0.093505` | `-2.498e-05` | `0.01241422` | `saturated = True` (`rmsnorm_ceiling_below_target`) |
| `falcon3_mamba_7b` | `rsp_kl15_L20` | `0.125` | `2` (`20`) | `0.148712` | `-2.465e-05` | `0.03982465` | `L` stepped down |

- `rsp_kl15_L20` on `qwen35_9b` and `rsp_kl15_L3` on `qwen35_9b` resolve to the same `(alpha = 6.0, L = 2)`; `rsp_kl35_L20` and `rsp_kl35` on `qwen35_9b` resolve to the same `(alpha = 0.000332, L = 20)`
- No `L = 20` vs `L = 3` suffix-length contrast exists at `KL(0) = 0.15` on `qwen35_9b`: `rsp_cal_kl15_L20` and `rsp_cal_kl15_L3` both resolve to `(alpha = 6.0, L = 2)` (`cal_qwen35_9b.json`: `requested_L` `20` / `3`, `alpha0_kl_at_active_L = 0.11246` for both). After the seed fix (`seed_rsp` keys on the requested `rlen`, Lock #1 protocol §4 seed table), the two arms draw different seeds for the same intervention: independent replicates, not a length contrast
- `qwen25_7b` `rsp_kl15_L20` (`L = 11`) and `nemotron_nano_9b_v2` `rsp_kl15_L20` (`L = 1`) resolve to `alpha = 0.0`: deterministic constant-embedding padding. All `k` rollouts and `S` seeds are identical (`std_kl_fwd_nats = 0.0`, `per_seed_kl` constant at `0.149587` and `0.093505`), so their `KL(t)` curves measure a deterministic prompt shift, not stochastic perturbation persistence
- `qwen35_9b` `rsp_kl35` (the P5 comparator) draws `alpha0_kl_floor = 0.265714` of its `0.350437` nats from the deterministic `alpha = 0` insertion at `L = 20` (`cal_qwen35_9b.json` `rsp_kl35_L20`); the random component is the remaining `0.084723` nats
- `qwen25_7b` `rsp_kl15_L20` resolves to `alpha = 0.0` at `L = 11` (alpha-0 floor stepping, protocol §5); `falcon3_mamba_7b` resolves to `L = 2`; `qwen3_8b` and `olmo3_7b` keep `L = 20`
- Every constant-radius `kl_fwd_nats` sits within `0.000943` nats of its target (maximum: `nemotron_nano_9b_v2` `const_kl55`, `0.550943` vs `0.55`), inside the locked `< 0.001` tolerance; every non-saturated suffix RSP dose sits within `0.001473` nats of its target (maximum: `olmo3_7b` `rsp_kl15_L20`, `0.151473` vs `0.15`; the protocol locks no RSP tolerance) and `gauss_kl55` within `0.000112` nats

### Nemotron-Nano-9B-v2 RMSNorm Ceiling Saturation (Disclosure)

- `rsp_kl15_L20` for `nvidia/NVIDIA-Nemotron-Nano-9B-v2` is saturated (`saturation_reason = "rmsnorm_ceiling_below_target"`): at `L = 1`, `alpha = 0` the realized `KL(0) = 0.093505` nats, below the `0.15` target; at `L = 2`, `alpha = 0` it is `0.192852` nats, above the target. Bisection over `alpha >= 0` at `L = 1` could not reach the target, so the locked dose is `(alpha = 0.0, L = 1)` at `0.093505` nats (`saturated = True`)
- Random-direction `alpha > 0` saturates below the `alpha = 0` value: `sweep_best_kl_nats = 0.069118` at `sweep_best_alpha = 128.0` (`cal_nemotron_nano_9b_v2.json`; `sweep_last_kl_nats = 0.058137`), against `0.093505` at `alpha = 0`; the Nemotron RSP dose is therefore deterministic (zero seed variance, see above)
- Consequence: Stage D `KL(t)` `rsp_cal_kl15_L20` on Nemotron is not KL-matched to the `0.15`-nat voronoi arm; any Nemotron RSP versus prefill `KL(t)` comparison reports the realized `0.093505` nats against `0.149449` nats (`const_kl15`)

### `qwen35_9b` Jensen Radial-Variance Audit (`wildchat[0:32]`, 10 seeds x 32 prompts x 10 draws = 3,200 draws per arm)

| Arm | `rho` | Mean `KL(0)` (nats) | Std | Median | p95 | Max | Mean Delta H0 (bits) | `||z||^2` mean / std / max |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `const_kl55` | `1.367746` | `0.549065` | `0.023219` | `0.336444` | `1.800953` | `6.650001` | `0.825235` | `16.0` / `0.0` / `16.000001` |
| `gaussian_rho55` | `1.367746` | `0.716301` | `0.048602` | `0.311971` | `2.831075` | `9.815707` | `1.000805` | `16.122167` / `5.776376` / `50.569481` |
| `gaussian_cal_kl55` | `1.29061` | `0.552012` | `0.032325` | `0.224464` | `2.173113` | `8.608106` | `0.759372` | `16.122167` / `5.776376` / `50.569481` |

- Uncalibrated `gaussian_rho55` (`rho = rho_const_kl55 = 1.367746`) overshoots the constant-radius mean by `1.3046x` / `+0.1672` nats (`0.716301` vs `0.549065`); summary values `gaussian_rho55_overshoot_ratio = 1.304583`, `gaussian_rho55_overshoot_nats = 0.167236`
- KL-matched `gaussian_cal_kl55` (`rho = 1.29061`) lands at `0.552012` nats, within `0.002947` nats of the constant-radius mean; constant-radius `||z||^2` is exactly `16` (`std = 0.0`), Gaussian `||z||^2` spans `2.860086` to `50.569481`
- Audit draws differ from the bisection-calibrated realized values (`const_kl55` `0.549258` nats in `CALIBRATED_DOSES`, `0.549065` in the audit) because the audit uses its own `k_audit = 10` draws

### Pure-SSM `KL(t)` Controls

| Model | Architecture | Layers (`L`) / band | `const_kl15` `rho` | Realized `KL(0)` (nats) | Delta H0 (bits) | `rsp_kl15_L20` (`alpha`, `L`, `KL(0)`) |
| --- | --- | --- | --- | --- | --- | --- |
| `tiiuae/Falcon3-Mamba-7B-Instruct` | Pure SSM instruct | 64 / `layers[0..7]` | `0.279297` | `0.149999` | `-0.049279` | `0.125`, `2`, `0.148712` |
| `state-spaces/mamba-2.8b-hf` | Pure SSM base | 64 / `layers[0..7]` | `0.539062` | `0.150566` | `0.040649` | N/A (base model, no turn-end delimiter) |

- Both controls calibrate `KL(0) = 0.15` only (the `KL(t)` operating point); no `0.35` or `0.55` dose, `delta_H0(0.35)`, or `beta` exists for them and none is classified

## 5. `thinkingmachines/Inkling-2-Mini` Exclusion Record

| Item | Value |
| --- | --- |
| HF repo files | `15` |
| `.py` files in repo | `0` |
| `model_type` | `"inkling2_loop"` |
| `architectures` | `["Inkling2LoopForConditionalGeneration"]` |
| `auto_map` | `null` |
| Failure phase | `hf_bf16_load_or_calibration` |
| Error | `FileNotFoundError`: `No calibrated doses found for 'inkling2_mini' in protocol_config.CALIBRATED_DOSES or /content/rev2_preflight/calibration_runs; run Stage 0 calibrate first.` |
| Hook-parity summary | `passed: false`, `inkling2_stage_c_admitted: false` |
| Calibration summary | `model_statuses.inkling2_mini = "load_failed"`; no `CALIBRATED_DOSES` entry |
| `INKLING2_STAGE_C_ADMITTED` | `False` |

- Reading: the repo ships no custom modeling code (`0` `.py` files, `auto_map: null`) and the BF16 HF load or calibration fails (`failure_phase = hf_bf16_load_or_calibration`); the hook-parity `FileNotFoundError` (missing calibrated doses) is the downstream symptom. Root cause, archived at `foamy_pilot/colab/runs/rev2_preflight_runs/calibration_runs/cal_inkling2_mini/cal_inkling2_mini.json`: `status = "load_failed"`, `error_type = "ValueError"`, "The checkpoint you are trying to load has model type `inkling2_loop` but Transformers does not recognize this architecture" (`transformers 5.22.1`, `elapsed_s = 0.66`)
- Status: excluded from Stage C and from Stage D `KL(t)` (`KLT_ARMS` panel runs 7 models, not 8); the prior 4-bit MLX pilot (§2 of the Lock #1 protocol) remains the only Inkling-2-Mini record. The §4 admission gate, not a CU trim, removes Inkling from Stage C, so `CONTINGENCY_STEPS_APPLIED` stays `()`.

## 6. Stage 0 vLLM Hook Parity, Resolved Model Classes, and APC Probes (5 Active vLLM Models)

All 5 models pass (`all_required_models_passed = true`). Parity prompts: 32 from `wildchat[0:32]` (`per_prompt` length 32 for every dose entry), calibrated doses from §4, `kl_method = full_vocab_compute_logits`. Gates (protocol §4): `mean excess < 0.01` and `max excess < 0.05` nats; `mean bvs_excess < 0.01`, `max bvs_excess < 0.05`, `max pert_bvs_kl < 0.05` nats; dose parity `abs_mean_kl_diff < 0.01` nats.

### Execution Mode and Resolved vLLM Model Class

| Model | `enforce_eager` | `cudagraph_mode` | `language_model_only` | Resolved `vllm_model_class` | Layer-0 class | Transformers backend |
| --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-9B` | `False` | `FULL_DECODE_ONLY` | `True` | `vllm.models.qwen3_5.nvidia.model.Qwen3_5ForConditionalGeneration` | `vllm.models.qwen3_5.nvidia.model.Qwen3_5DecoderLayer` | `False` |
| `Qwen/Qwen2.5-7B-Instruct` | `True` | `None` | `False` | `vllm.model_executor.models.qwen2.Qwen2ForCausalLM` | `vllm.model_executor.models.qwen2.Qwen2DecoderLayer` | `False` |
| `Qwen/Qwen3-8B` | `True` | `None` | `False` | `vllm.model_executor.models.qwen3.Qwen3ForCausalLM` | `vllm.model_executor.models.qwen3.Qwen3DecoderLayer` | `False` |
| `allenai/Olmo-3-7B-Instruct` | `True` | `None` | `False` | `vllm.model_executor.models.transformers.TransformersForCausalLM` | `transformers.models.olmo3.modeling_olmo3.Olmo3DecoderLayer` | `True` |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `True` | `None` | `False` | `vllm.model_executor.models.nemotron_h.NemotronHForCausalLM` | `vllm.model_executor.models.nemotron_h.NemotronHMambaDecoderLayer` | `False` |

- Stage D Systems label: `allenai/Olmo-3-7B-Instruct` runs on `vllm.model_executor.models.transformers.TransformersForCausalLM`, the Transformers-backend path, and every Systems table and figure labels its rows "Transformers backend"; the other 4 models run native vLLM classes
- Nemotron attempt log: attempt 1 (`enforce_eager = False`, `cudagraph_mode = FULL_DECODE_ONLY`) `failed` with `AssertionError: Live z=0 token conservation failed for nemotron_nano_9b_v2: injected=0 != expected=10304`; attempt 2 (`enforce_eager = True`) `passed`. Under CUDA graphs the live hook injected `0` tokens, so Nemotron is locked eager (`MODELS.nemotron_nano_9b_v2.vllm_execution`, field 2 of §1).
- `qwen35_9b` runs the CUDA-graph path (`FULL_DECODE_ONLY`) with the hook live and conserved tokens; `qwen25_7b`, `qwen3_8b`, and `olmo3_7b` match their Lock #1 `enforce_eager = True`

### Live `z = 0` Parity (Non-Vacuous Hook) and Token Conservation

| Model | Layer indices | `prefill_tokens_injected` = expected | `decode_tokens_injected` | `max_abs_logit_diff` | `max_abs_logprob_diff_vs_vllm_unperturbed` | `max_abs_top1_logprob_diff_vs_hf` | `hf_z0_max_logit_diff` |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-9B` | `[0, 1, 2, 3]` | `5512` | `0` | `0.0` | `0.0` | `0.077936` | `0.0` |
| `Qwen/Qwen2.5-7B-Instruct` | `[0, 1, 2, 3]` | `7700` | `0` | `0.0` | `0.0` | `0.173102` | `0.0` |
| `Qwen/Qwen3-8B` | `[0, 1, 2, 3, 4]` | `6905` | `0` | `0.0` | `0.0` | `0.107353` | `0.0` |
| `allenai/Olmo-3-7B-Instruct` | `[0, 1, 2, 3]` | `8520` | `0` | `0.0` | `0.0` | `0.119629` | `0.0` |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `[0, 1, 2, 3, 4, 5, 6]` | `10304` | `0` | `0.0` | `0.0` | `0.114225` | `0.0` |

`live_z0` is `max_abs_logit_diff == 0.0` through the live `_make_hook` path (no zero-norm bypass) on all 5 models.

### Residual `z != 0` Parity at Calibrated Dose (excess KL, batched-vs-single, dose parity)

| Model | Dose key (`rho`) | Mean clean KL HF vs vLLM | Mean excess | Max excess | Mean BvS excess | Max BvS excess | Max `pert_bvs_kl` | Mean `KL(0)` HF | Mean `KL(0)` vLLM | `abs_mean_kl_diff` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `qwen35_9b` | `const_kl15` (`0.914062`) | `0.000745` | `0.00048` | `0.002882` | `0.000441` | `0.00521` | `0.005349` | `0.112366` | `0.113165` | `0.000799` |
| `qwen35_9b` | `const_kl35` (`1.215775`) | `0.000745` | `0.00034` | `0.002516` | `0.000388` | `0.006021` | `0.008048` | `0.294233` | `0.293635` | `0.000597` |
| `qwen35_9b` | `const_kl55` (`1.367746`) | `0.000745` | `0.000888` | `0.008501` | `0.000796` | `0.007683` | `0.008685` | `0.480036` | `0.478998` | `0.001038` |
| `qwen25_7b` | `const_kl35` (`7.311035`) | `0.002164` | `-0.000104` | `0.009666` | `0.000658` | `0.018371` | `0.018462` | `0.349946` | `0.344491` | `0.005455` |
| `qwen3_8b` | `const_kl35` (`5.291565`) | `0.002218` | `-0.000633` | `0.010948` | `0.001029` | `0.021681` | `0.023235` | `0.316595` | `0.319223` | `0.002628` |
| `olmo3_7b` | `const_kl35` (`1.377686`) | `0.000606` | `5.6e-05` | `0.002054` | `-1.5e-05` | `0.016714` | `0.016824` | `0.326764` | `0.32157` | `0.005193` |
| `nemotron_nano_9b_v2` | `const_kl35` (`0.950661`) | `0.001043` | `0.000166` | `0.006312` | `9.9e-05` | `0.004256` | `0.00426` | `0.322549` | `0.319369` | `0.00318` |

- Parity gates: every row above satisfies all six thresholds (asserted at generation time); no `(model, hook)` pair hits the dose-parity stop rule, so Stage 0 clears all 5 residual hooks for Lock #2
- `qwen35_9b` is the only model with all three doses (`const_kl15`, `const_kl35`, `const_kl55`) parity-checked; the other 4 are checked at `const_kl35` only

### `qwen35_9b` Suffix-RSP Parity (the only vLLM suffix-RSP arm)

| Dose key | `L` | `alpha` | RSP tokens injected = expected | Mean excess | Max excess | Max BvS lp diff | Mean `KL(0)` HF | Mean `KL(0)` vLLM | `abs_mean_kl_diff` | Max `abs_kl_diff` |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `rsp_kl35` | `20` | `0.000332` | `640` | `0.001918` | `0.019236` | `0.617995` | `0.370774` | `0.365641` | `0.005133` | `0.181554` |

- Other 4 models: `rsp_suffix_parity.tested_in_vllm = false` (no vLLM suffix-RSP arm; Stage D `KL(t)` RSP runs in HF)
- Per-prompt `kl_hf_nats` / `kl_vllm_nats` log draw `r = 0` only; dose-parity `mean_kl_hf_nats` / `mean_kl_vllm_nats` average `32` prompts x `4` draws (`DOSE_PARITY_K_DRAWS = 4`, `run_preflight.py`; HF from `kl_hf_k4`), so `mean(per_prompt) != mean_kl` for constant-radius doses is expected, not an error. The suffix-RSP parity mean is a single draw per prompt and equals the mean of its per-prompt values
- Largest dose-parity gaps (`abs_mean_kl_diff`): `qwen25_7b` `0.005455`, `olmo3_7b` `0.005193`, `qwen35_9b` suffix RSP `0.005133` nats, all below the `0.01` gate

### Chunk-Invariant and Mixed Prefill+Decode Token Conservation

| Model | Chunked prompt_len / `max_num_batched_tokens` | Injected = expected | Inject events (min expected) | Mixed batch `prompt_lens` | Mixed injected = expected | `decode_tokens_injected` | Decode steps |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-9B` | `4096` / `1024` | `16384` | `16` (`16`) | `[41, 18]` | `236` | `0` / `0` | `6` |
| `Qwen/Qwen2.5-7B-Instruct` | `4096` / `1024` | `16384` | `16` (`16`) | `[58, 36]` | `376` | `0` / `0` | `6` |
| `Qwen/Qwen3-8B` | `4096` / `1024` | `20480` | `20` (`20`) | `[41, 19]` | `300` | `0` / `0` | `6` |
| `allenai/Olmo-3-7B-Instruct` | `4096` / `1024` | `16384` | `16` (`16`) | `[65, 43]` | `432` | `0` / `0` | `6` |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `4096` / `1024` | `28672` | `28` (`28`) | `[43, 21]` | `448` | `0` / `0` | `6` |

### APC (Automatic Prefix Caching) Probes

| Model | `kv_coordinator` | `hash_block_size` | Probe prompt tokens | Two-wave hits / queries (rate) | 10 x `n=1` staged hits / queries (rate) | 10 x `n=1` queued hits / queries (rate) | Probe `execution_mode` (`enforce_eager`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `Qwen/Qwen3.5-9B` | `HybridKVCacheCoordinator` | `576` | `1065` | `576` / `1065` (`0.540845`) | `5184` / `10710` (`0.484034`) | `5184` / `10720` (`0.483582`) | `default_compiled` (`False`) |
| `Qwen/Qwen2.5-7B-Instruct` | `UnitaryKVCacheCoordinator` | `64` | `420` | `384` / `420` (`0.914286`) | `3456` / `4260` (`0.811268`) | `3456` / `4270` (`0.809368`) | `default_compiled` (`False`) |
| `Qwen/Qwen3-8B` | `UnitaryKVCacheCoordinator` | `64` | `403` | `384` / `403` (`0.952854`) | `3456` / `4090` (`0.844988`) | `3456` / `4100` (`0.842927`) | `default_compiled` (`False`) |
| `allenai/Olmo-3-7B-Instruct` | `HybridKVCacheCoordinator` | `64` | `427` | `384` / `427` (`0.899297`) | `3456` / `4330` (`0.798152`) | `3456` / `4340` (`0.796313`) | `default_compiled` (`False`) |
| `nvidia/NVIDIA-Nemotron-Nano-9B-v2` | `HybridKVCacheCoordinator` | `1344` | `2226` | `1344` / `2226` (`0.603774`) | `12096` / `22320` (`0.541935`) | `12096` / `22330` (`0.541693`) | `default_compiled` (`False`) |

- `hash_block_size`: `64` on the dense and sliding-window models (`qwen25_7b`, `qwen3_8b` with `UnitaryKVCacheCoordinator`; `olmo3_7b` with `HybridKVCacheCoordinator`), `576` on `qwen35_9b`, `1344` on `nemotron_nano_9b_v2` (both `HybridKVCacheCoordinator`)
- Stage D Systems consequence: the Systems grid prompt length `128` is below `576` and `1344`, so hybrid models `qwen35_9b` and `nemotron_nano_9b_v2` cache `0` blocks at `prompt_len = 128` (`trial_apc_hit_rate == 0` with `apc_below_block_alignment = True`); dense and SWA models (`hash_block_size = 64`) cache at `prompt_len = 128`. Prompt lengths `1024` and `4096` clear every `hash_block_size` except Nemotron at `1024` (`1024 < 1344`: `0` cached blocks).
- Probe execution mode: every APC probe ran in `default_compiled` (`enforce_eager = False`), including the 4 models whose locked mode is eager (`qwen25_7b`, `qwen3_8b`, `olmo3_7b`, `nemotron_nano_9b_v2`); the probes verify coordinator type, `hash_block_size`, and cache hits, and do not verify eager-mode caching (the Systems `trial_apc_hit_rate` assertions do, on every timed trial)

## 7. Stage A: Official NoveltyBench v1.0 Scorer Parity and Budget Projection

Verification corpus (`dev` only): 25 prompts (`curated[0:13] + wildchat[100:112]`) x 4 arms (`stock_pp0`, `voronoi_kl35`, `min_p(0.10, T=1.5, pp=0)`, `gaussian_rho55`) x `k = 10` = `1,000` generations (`100` prompt-arm rows). Official reference: `novelty-bench` repo commit `64a23be6b18ec1dacc298830aab276061b6e143c`, `--version 1.0`. `stage_a_gate_passed = true`; `selected_skywork_backend = "vllm"`.

### DeBERTa Partition Parity

| Metric | Value |
| --- | --- |
| Total prompt-arm rows | `100` |
| Exact row matches | `100` / `100` (`0` mismatches) |
| `empty_mismatches` / `boundary_flips` / `cascaded_diffs` / `non_boundary_mismatches` | `0` / `0` / `0` / `0` |
| Batched scorer elapsed | `0.033` s (`0.000331` s per prompt-run) |
| Official `partition` / `score` elapsed | `19.76` s / `4.83` s |
| Mean distinct classes per prompt | `stock_pp0_s0` `2.6`, `voronoi_kl35_s0` `3.8`, `min_p_0p10_t1p5_pp0_s0` `5.2`, `gaussian_rho55_s0` `4.64` |

### Skywork-Reward-Gemma-2-27B-v0.2 Backend Comparison

| Backend | Status | Elapsed (s) | Unique pairs | Pairs/s | `abs_util_diff` | Exact matches | Exact rate | `within_1` rate | Empty mismatches | Prompt-format mismatches | Boundary flips | Non-boundary mismatches | Parity passed |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `eager` | `ok` | `78.546` | `946` | `12.044` | `0.006859` | `958` / `1000` | `0.958` | `1.0` | `0` | `0` | `42` (max margin `0.15625`) | `0` | `True` |
| `sdpa` | `failed` |  |  |  |  |  |  |  |  |  |  |  | `False` |
| `vllm` | `ok` | `77.632` | `946` | `12.186` | `3.1e-05` | `958` / `1000` | `0.958` | `1.0` | `0` | `0` | `42` (max margin `0.14137`) | `0` | `True` |

- `sdpa` failure: `ValueError`, `Gemma2ForSequenceClassification does not support an attention implementation through torch.nn.functional.scaled_dot_product_attention yet` (unsupported; no throughput or parity measured)
- Selection: `SKYWORK_REWARD_BACKEND = "vllm"` (`12.186` pairs/s vs `12.044` for `eager`; `abs_util_diff` `3.1e-05` vs `0.006859`). Both parity-passing backends have identical integer-score agreement (`958` / `1,000`), so the selection rests on `abs_util_diff`. The `1.2%` pairs/s margin is not a measured throughput edge: each backend ran once over `946` unique pairs and the `vllm` figure (`elapsed_s = 77.632`) includes the cold 27B engine load
- Gate reading: all `42` flips per backend are 1-point flips within `SKYWORK_BOUNDARY_MARGIN = 0.30` of a `REWARD_THRESHOLDS` entry, each logged with `root_cause = skywork_bf16_batching_or_kernel_boundary_flip`; `100%` of generations fall within `+/- 1`; `0` empty, `0` prompt-format, `0` non-boundary mismatches; aggregate `|utility_batched - utility_official| = 3.1e-05` `< 0.01`
- Per-arm `abs_diff` under `vllm` (not gated; the gate is aggregate): `stock_pp0_s0` `0.010608`, `voronoi_kl35_s0` `0.001448`, `min_p_0p10_t1p5_pp0_s0` `0.011731`, `gaussian_rho55_s0` `0.00045`; two arms exceed `0.01` while the aggregate does not

### Measured Generation Throughput and Budget Projection

| Probe | Model | `enforce_eager` | `cudagraph_mode` | Load (s) | Mean s per generation | Projected 300-prompt run (s) | Mean bytes per generation | Projected 300-prompt run (MB gz) |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| CUDA-graph | `Qwen/Qwen3.5-9B` | `False` | `FULL_DECODE_ONLY` | `38.71` | `0.055921` | `167.76` | `451.27` | `1.291` |
| eager | `Qwen/Qwen3-8B` | `True` | `None` | `19.06` | `0.041162` | `123.48` | `362.99` | `1.039` |

| Arm (per run, 250 generations) | `qwen35_9b` tok/s (s per gen) | `qwen3_8b` eager tok/s (s per gen) |
| --- | --- | --- |
| `stock_pp0` | `5320.45` (`0.056776`) | `7048.52` (`0.040832`) |
| `voronoi_kl35` | `5317.73` (`0.055927`) | `7144.53` (`0.041491`) |
| `min_p_0p10_t1p5_pp0` | `5368.9` (`0.056453`) | not probed |
| `gaussian_rho55` | `5281.77` (`0.054527`) | not probed |

- Eager probe covers `qwen3_8b` only (`stock_pp0`, `voronoi_kl35`); `allenai/Olmo-3-7B-Instruct` and `nvidia/NVIDIA-Nemotron-Nano-9B-v2` have no measured generation rate, and the Stage C projection applies the `qwen3_8b` eager rate to all 3 models (see summary key `eager_rate_source = "measured_eager_probe"`)
- `gaussian_rho55` on `qwen35_9b` produced `2` empty generations (`empty_count = 2`, `zero_token_eos_count = 2`) of `250`; the other 3 arms produced `0`

| Item | Value |
| --- | --- |
| Measured burn rate (`cu_per_hour`, source `cli_measured`) | `11.20` CU/hr |
| Stage B / MBPP+ / XSTest runs | `152` / `33` / `80` |
| Stage C models / prompts per model | `['qwen3_8b', 'olmo3_7b', 'nemotron_nano_9b_v2']` / `300` |
| `stage_b_gen_h` | `7.083` h |
| `stage_c_gen_h` | `4.837` h |
| `mbpp_gen_h` | `2.48` h |
| `xstest_gen_and_judge_h` | `2.217` h |
| `klt_h` | `1.5` h |
| `systems_h` | `1.0` h |
| `deberta_h` | `0.008` h |
| `skywork_h` | `20.037` h |
| Projected total hours | `39.162` h |
| Projected total CU | `438.62` CU |
| Projected disk | `1.071` GB |
| `within_soft_cap_1200` / `within_hard_envelope` (`1,365.53` CU) | `true` / `true` |
| `triggered_contingency_steps` / `stop_and_ask_evan` | `[]` / `false` |
| `CONTINGENCY_STEPS_APPLIED` (`protocol_config.py`) | `()` |

- `skywork_h = 20.037` h is `51.2%` of projected hours; the projection holds `438.62` CU against the `1,200` CU soft cap (`761.38` CU headroom) and the `1,365.53` CU envelope
- Warm-cache and cold-load reading (`STAGEA_OFFICIAL_PARITY.json`, `STAGEA_SKYWORK_BENCHMARK.json`): the Stage A rerun hit warm artifact caches for DeBERTa (`deberta_batched.elapsed_s = 0.033`, so `deberta_h = 0.008` h is not a real rate) and official `score` (`score_elapsed_s = 4.83`); the Skywork `12.186` pairs/s includes cold 27B engine load over only `946` pairs, so `skywork_h` is an overestimate. The projection is conservative overall; the contingency decision (`triggered_contingency_steps = []`) stands. Raw per-run timing for these steps is not archived under `runs/rev2_preflight_runs/`; the figures exist only in the summary JSONs
- The projection rests on one 25-prompt, `S = 1` timing probe per engine mode and the 11.20 CU/hr rate from the CLI; Stage B / C / D actual burn is reported against it after the runs

## 8. Lock #2 Commit Contents and Open Items

- Commit together, by path (`git add <files>`, never `git add -A`): this file, `foamy_pilot/colab/rev2/protocol_config.py`, `foamy_pilot/colab/rev2/__init__.py`, `calibrate.py`, `common.py`, `pack_rev2.py`, `run_code_safety_klt_sys.py`, `run_nb_confirmatory.py`, `run_preflight.py`, `stats.py`, `foamy_pilot/tests/test_rev2_common.py`, `foamy_pilot/tests/test_rev2_stats.py`
- Not part of Lock #2 and not in the commit: `src/lab/jobrunner.py` and `tests/test_jobrunner.py` (modified in the working tree)
- Explicit disclosures carried into every report: Nemotron RSP dose confound for `KL(t)` (§4); APC probes ran `default_compiled` (§6); Skywork `vllm` over `eager` rests on `abs_util_diff` alone, with per-arm `abs_diff` `0.010608` and `0.011731` ungated and the throughput margin not a measured edge (§7); eager generation timing measured only on `qwen3_8b` (§7); `KL(t)` RSP disclosures: no `L = 20` vs `L = 3` contrast on `qwen35_9b`, deterministic `alpha = 0` RSP on `qwen25_7b` and Nemotron, `alpha0_kl_floor = 0.265714` of `rsp_kl35` (§4)
- Freeze: once the first Stage B, C, or D evaluation run starts, this file, Lock #1, and `protocol_config.py` are immutable (protocol §1)
- Operational: `--phase all` (`run_nb_confirmatory.py`) and `--substage all` (`run_code_safety_klt_sys.py --task xstest`) run each phase as its own child process, so no two vLLM engines share a process; multi-VM sharding uses a disjoint `--out-dir` per VM, merged before unsharded scoring
- Stage B Family 1 (`P1`-`P6`) evaluator: `evaluate_stage_b_family1` is added to `foamy_pilot/colab/rev2/stats.py` with unit tests and committed after Lock #2 and before any Stage B `partition` or `reward` phase runs, so no Stage B metric exists when it is frozen; its commit SHA and timestamp are recorded against the first Stage B scoring run
- Amendment A1 (post-Lock-#2, pre-data): sampled `<think>` text in NoveltyBench, MBPP+, and XSTest generations is recorded and analyzed as generated, not asserted absent; see `REV2_CONFIRMATORY_PROTOCOL.md` §13 (trigger: Stage B B1 `generate` abort at 2026-11-27T08:02:43Z; no Stage B metric exists). Lock #2 `protocol_config_sha256` is unchanged
- Post-Lock-#2 dose-transfer measurements (protocol §5; Stage B `wildchat[200:264]`, `qwen35_9b`, realized `KL(0)` in nats; values supplied by the coordinator from rev2-stage0 `/content/rev2_stage_b/logs/dose_transfer_all.log`, not re-read from that log by the writer):

| Arm | Calibrated target | Realized `KL(0)` |
|---|---|---|
| `voronoi` `const_kl35` | 0.35 | `0.46901` |
| `sphere` `const_kl35` | 0.35 | `0.45631` |
| `rsp_kl35` | 0.35 | `0.39964` |
| `voronoi` `const_kl55` | 0.55 | `0.69424` |
| `sphere` `const_kl55` | 0.55 | `0.66726` |
| `gaussian` `gauss_kl55` | 0.55 | `0.63947` |
| `gaussian_rho55` (uncalibrated, `rho = rho_const_kl55`) | N/A (fixed `rho_const_kl55`) | `0.78036` |

- Reading: P5's "matched KL = 0.35" ran at realized `0.469` (prefill) versus `0.400` (RSP) on this split; P4 ran at `0.667` (sphere) versus `0.639` (Gaussian). Radii were calibrated on `wildchat[0:32]` and are not re-tuned
