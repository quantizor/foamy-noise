# Foamy Noise Rev2 Amendment A2: Dev-Informed Architectural Replication Tier and Stage 0 Record

Standalone protocol and Stage 0 record for Amendment A2 of the Foamy Noise Rev2 study under `specs/experiment-rigor.md`, paired with `foamy_pilot/colab/rev2/protocol_config_a2.py` and `foamy_pilot/colab/rev2/run_a2.py`. Every hash, model revision, calibration dose, parity metric, and execution flag below is verified directly against the committed config files, raw Stage 0 artifacts under `foamy_pilot/colab/runs/rev2_a2_stage0_runs/`, and diagnostic logs under `data/rev2_code/`.

## 1. Strict Quarantine and Tiering

Amendment A2 was enacted after `nvidia/NVIDIA-Nemotron-Nano-9B-v2` completed Stage C on `wildchat[200:500]` (`foamy_pilot/colab/runs/rev2_stage_c_runs/nemotron_nano_9b_v2/`, 47 runs archived locally; `responsive = False`, falsifying Lock #2's `0/1` decisive out-of-sample diagnostic prediction). Under `specs/experiment-rigor.md` §1, every Amendment A2 run is strictly quarantined from Lock #2 confirmatory inference:

- Tier classification: all 3 Amendment A2 models carry `role = "dev_informed_arch_replication"` in `foamy_pilot/colab/rev2/protocol_config_a2.py` and belong exclusively to the **Dev-Informed Architectural Replication Tier**.
- Tally isolation: no Amendment A2 model ever enters Lock #2's confirmatory out-of-sample diagnostic tally (`3` out-of-sample models in `foamy_pilot/colab/REV2_N4_PREDICTIONS.md` §3, `1` decisive prediction).
- Prior dev exposure (verified via `uv run python foamy_pilot/exposure_ledger.py --model <model_id>` across 40 run folders):
  - `google/gemma-4-26b-a4b-it`: prior 4-bit MLX `curated` pilots (`bench_9b/runs/gemma4_diag20`, `gemma4_diag20_kl35`) and Stage 0 `wildchat[0:32]`.
  - `tiiuae/Falcon3-Mamba-7B-Instruct`: prior 4-bit MLX `curated` pilots (`bench_9b/runs/falcon_mamba_diag20`, `falcon_mamba_diag20_late`), Phase 3 `KL(t)` (`colab/runs/phase3_runs/SUMMARY_PHASE3_KLT.json`, `wildchat[0:64]`), Lock #2 Stage 0 (`cal_falcon3_mamba_7b`, `wildchat[0:32]`), and A2 Stage 0 (`wildchat[0:32]`).
  - `thinkingmachines/Inkling-2-Mini`: prior 4-bit MLX `curated` pilot (`bench_9b/runs/inkling2_mini_diag20`, `curated[0:80]` plus 4 prompts), Lock #2 Stage 0 (`cal_inkling2_mini`, `parity_inkling2_mini`, `wildchat[0:32]`), and A2 Stage 0 (`wildchat[0:32]`).
- Disjoint experiment families (`A2_EXP_FAMILIES` in `protocol_config_a2.py`): `cal = "cal_a2"`, `stage_c = "rev2_a2_stage_c"`, `klt = "rev2_a2_klt"`, isolating all projection matrices `W`, perturbation draws `z`, and sampler seeds from Lock #2's `cal`, `rev2_stage_c`, and `rev2_klt`.
- Parent Lock #2 immutability: `foamy_pilot/colab/rev2/protocol_config.py` has zero edits. Every A2 runner calls `protocol_config_a2.assert_parent_lock2()` before loading models or writing metadata, aborting if `protocol_config.py` deviates from Lock #2.

## 2. Cryptographic Record and Zero-Exposure Verification

### Config Hashes

| Artifact / Stage | `protocol_version` | SHA-256 | Notes |
| --- | --- | --- | --- |
| Parent Lock #2 (`foamy_pilot/colab/rev2/protocol_config.py`) | `"rev2-lock2"` | `1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3` | Untouched; asserted on every A2 run via `PARENT_LOCK2_SHA256` |
| Amendment A2 Lock (`foamy_pilot/colab/rev2/protocol_config_a2.py`) | `"rev2-amend-a2-lock"` | `923b183fccb466164014cb24add48728a773eff6258775e3668e78ff0d42e8d4` | Required by `validate_a2_run_meta` on all Stage C and `KL(t)` runs |
| Pre-lock Stage 0 `v034` artifacts (`cal_*`, `hook_parity_*`) | `"rev2-amend-a2-precal"` | `156b24f6521dcd849dd74b4bd8f6d1cb9baf45f2e6758eda5208658fb34ea046` | Recorded in `rev2_a2_stage0_runs/v034/*.json` before locking doses |
| Pre-lock Stage 0 `inkling` calibration (`cal_inkling2_mini.*`) | `"rev2-amend-a2-precal"` | `f412bc4884bd91375ef5eaab2eaf5116ee3b95b0f2d20dee08021f82f87ab146` | Recorded in `rev2_a2_stage0_runs/inkling/cal_inkling2_mini.meta.json` |
| Pre-lock Stage 0 `inkling` hook parity (`hook_parity_inkling2_mini.*`) | `"rev2-amend-a2-precal"` | `627f27258d78fd2aeb37af204a85a6a228b16d570eb677d6a55afc82f56a75ba` | Recorded in `rev2_a2_stage0_runs/inkling/hook_parity_inkling2_mini.json` and `.meta.json` |

Stage 0 `v034` provenance note: `v034` ran under `156b24f6521dcd849dd74b4bd8f6d1cb9baf45f2e6758eda5208658fb34ea046` before `hook_parity_*.meta.json` sidecars and `A2_STAGE0_CALIBRATION_SUMMARY.json` multi-run merging were added to `run_a2.py`; both `cal_*.json` and `cal_*.meta.json` files are intact.

### HF Model Revisions and `wildchat[200:500]` Zero-Exposure Audit

Verified live with `uv run python foamy_pilot/exposure_ledger.py --check-untouched <model_id> noveltybench "wildchat[200:500]"` (40 run folders scanned):

| `model_key` | HF `model_id` | HF `model_revision` (from `cal_*.json`) | `wildchat[200:500]` Ledger Exit & Output |
| --- | --- | --- | --- |
| `gemma4_26b_a4b` | `google/gemma-4-26b-a4b-it` | `4d7ae4984b7db7de8f8457170b3f1a419ee76d52` | `0`: `untouched` (no exposure recorded in 40 run folders) |
| `falcon3_mamba_7b` | `tiiuae/Falcon3-Mamba-7B-Instruct` | `79268d5c8e650ec0ec24aad2729bfc906f569580` | `0`: `untouched` (no exposure recorded in 40 run folders) |
| `inkling2_mini` | `thinkingmachines/Inkling-2-Mini` | `c9d028302cd0f035fdf8e7e91f089a4ce94d2195` | `0`: `untouched` (no exposure recorded in 40 run folders) |

## 3. Architectural Matrix and Stack / Precision Exceptions

| `model_key` | HF `model_id` | Architecture | Layers / Band (`D`) | Precision (`dtype`) | Thinking Disable & Stop Tokens | RSP Delimiter | Execution & Stack Tier | Evaluation Scope |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma4_26b_a4b` | `google/gemma-4-26b-a4b-it` | Sparse MoE + 5:1 SWA-1024/Global (`sparse_moe_swa1024_global`) | 30L / `layers[0..3]` (`4/30 = 13.3%`, `D = 2816`) | BF16 (`bfloat16`) | `enable_thinking=False` (suffix `<\|turn>model\n<\|channel>thought\n<channel\|>`); stops: `<turn\|>` | `<turn\|>` | `vllm_034` (`vllm==0.34.0`, `transformers==5.22.1`); `enforce_eager=True`, `language_model_only=True`, `max_num_seqs=128` | Stage C (47 runs) + `KL(t)` (20 runs) |
| `falcon3_mamba_7b` | `tiiuae/Falcon3-Mamba-7B-Instruct` | Pure SSM Mamba-1 (`pure_ssm_instruct`) | 64L / `layers[0..7]` (`8/64 = 12.5%`, `D = 4096`) | BF16 (`bfloat16`) | None; stops: `<\|im_end\|>`, `<\|end_of_text\|>`, `<\|endoftext\|>` | `chat_template_turn_end` | `vllm_034` (`vllm==0.34.0`, `transformers==5.22.1`); `enforce_eager=True`, `language_model_only=False`, `max_num_seqs=256` | Stage C (47 runs) ONLY (`KL(t)` stays exclusively in Lock #2 `rev2_klt`) |
| `inkling2_mini` | `thinkingmachines/Inkling-2-Mini` | Looped Sparse MoE Prelude/Core/Coda (`looped_sparse_moe_prelude_core_coda`) | 24 physical / 48 effective; Prelude `layers[0..3]` (`4/24 = 16.7%` phys, `4/48 = 8.3%` eff, `D = 2304`) | Native `NVFP4+MXFP8` (`nvfp4_mxfp8`, `dtype="auto"`) | `reasoning_effort="none"` + manual suffix `<\|message_model\|><\|content_text\|>`; stops: `<\|end_message\|>` | `<\|end_message\|>` | `vllm_nightly_tf524` (Stage 0: `vllm 0.34.1rc1.dev319+g70b67cf80`; Stage C & `KL(t)`: `vllm 0.34.1rc1.dev333+g6cddaa4dd`; `torch 2.14.0`, `transformers 5.24.1`); `enforce_eager=True`, `language_model_only=True`, `max_num_seqs=128` | Stage C (47 runs) + `KL(t)` (20 runs) |

### Explicit Exceptions and Scope Boundaries

- `falcon3_mamba_7b` `KL(t)` exclusion: `A2_KLT_MODELS = ("gemma4_26b_a4b", "inkling2_mini")`. `run_a2.require_a2_klt_lock` rejects `falcon3_mamba_7b` so its `KL(t)` trajectories execute once under Lock #2 `rev2_klt` with zero duplicate evaluation.
- `inkling2_mini` stack and precision exception vs Lock #1 BF16:
  - Lock #1 excluded `thinkingmachines/Inkling-2-Mini` because `transformers==5.22.1` lacked `inkling2_loop` support (`REV2_N4_PREDICTIONS.md` §5).
  - Under Amendment A2, `inkling2_mini` runs calibration, hook parity, Stage C `dose_transfer` / `generate`, and `KL(t)` in an isolated `vllm_nightly_tf524` environment. Two `vllm` nightly builds are recorded in the archived logs: Stage 0 used `vllm 0.34.1rc1.dev319+g70b67cf80` (`data/rev2_code/versions_inkling.txt`: `torch 2.14.0`, `transformers 5.24.1`, `datasets 5.2.0`, `huggingface_hub 2.5.0`, `compressed-tensors 0.20.1`), and Stage C `dose_transfer` / `generate` and `KL(t)` used `vllm 0.34.1rc1.dev333+g6cddaa4dd` (`data/rev2_archives/rev2_a2_stage_c_inkling2_mini_logs.tar.gz` and `data/rev2_archives/rev2_a2_klt_inkling2_mini_logs.tar.gz`: `datasets 5.2.0`, `huggingface_hub 2.5.0`; `transformers 5.24.1` and `torch 2.14.0` unchanged).
  - Precision split: the published Hugging Face checkpoint uses NVIDIA ModelOpt `NVFP4+MXFP8` weights. In `transformers 5.24.1`, `AutoModelForMultimodalLM` logs `"Unknown quantization type, got modelopt"` (`diag_inkling.log` line 4) while its `Inkling2Loop` loader dequantizes weights into BF16 compute (`embed_dtype: torch.bfloat16`, single-prompt `CLEAN_KL = 0.000780` nats), whereas vLLM executes the checkpoint's native `NVFP4+MXFP8` quantized kernels (`dtype="auto"`). Every Inkling-2-Mini result carries this precision disclosure alongside `A2_NVFP4_PARITY_POLICY` (§5).
  - Scorer stack isolation: DeBERTa partitioning (`--phase partition`) and Skywork-27B reward scoring (`--phase reward`) for all 3 models, including `inkling2_mini`, run strictly on the pinned Lock #2 scorer stack (`A2_PINNED_SCORER_VERSIONS = {"vllm": "0.34.0", "transformers": "5.22.1"}`, `SKYWORK_REWARD_BACKEND = "vllm"`). `run_a2_stage_c_scoring` enforces these versions at runtime via `assert_a2_scorer_stack()` (`run_a2.py` lines 2452-2483), and `run_a2_stage_c` refuses `--phase all` when `stack_tier != "vllm_034"` (`run_a2.py` lines 2540-2547), requiring `--phase dose_transfer` and `--phase generate` on `vllm_nightly_tf524` followed by `--phase partition` and `--phase reward` on `vllm_034`.

## 4. Stage 0 Calibration Record (`wildchat[0:32]`)

Calibration constants: `wildchat[0:32]` (`n = 32`), `S_cal = 10` seeds (`exp_family = "cal_a2"`), `k_cal = 8` draws, `P_perp = False`, `d = 16`, constant-radius `S^{15}(4)`. Source files: `foamy_pilot/colab/runs/rev2_a2_stage0_runs/v034/cal_gemma4_26b_a4b.json`, `cal_falcon3_mamba_7b.json`, and `foamy_pilot/colab/runs/rev2_a2_stage0_runs/inkling/cal_inkling2_mini.json`. All locked values match `A2_CALIBRATED_DOSES` in `protocol_config_a2.py`.

### Constant-Radius Doses (`const_kl15`, `const_kl35`, `const_kl55`) and Diagnostic Cell

| `model_key` | `const_kl15` (`rho` / `KL(0)` / `delta_H0`) | `const_kl35` (`rho` / `KL(0)` / `delta_H0`) | `const_kl55` (`rho` / `KL(0)` / `delta_H0`) | `delta_H0(0.35)` (bits) | `beta(0.35 -> 0.55)` | Diagnostic Cell (Descriptive Only) |
| --- | --- | --- | --- | --- | --- | --- |
| `gemma4_26b_a4b` | `0.171387` / `0.149691` / `+0.052271` | `0.299109` / `0.350735` / `+0.098949` | `0.372718` / `0.549052` / `+0.115885` | `+0.098949` | `2.036971` | `Mixed / off-diagonal` (`delta_H0 > +0.05`, `beta <= 2.8`) |
| `falcon3_mamba_7b` | `0.277344` / `0.149277` / `-0.049608` | `0.448517` / `0.349359` / `-0.034572` | `0.575976` / `0.549355` / `+0.135786` | `-0.034572` | `1.809715` | `Predicted non-responsive` (`delta_H0 <= 0.0`, `beta <= 2.8`) |
| `inkling2_mini` | `16.0` / `0.149745` / `-0.020889` | `23.0` / `0.349458` / `-0.050790` | `27.155273` / `0.549142` / `-0.010689` | `-0.050790` | `2.721470` | `Predicted non-responsive` (`delta_H0 <= 0.0`, `beta <= 2.8`) |

Every constant-radius `kl_fwd_nats` sits within `0.000948` nats of target (maximum error: `gemma4_26b_a4b` `const_kl55`, `0.549052` vs `0.55`), inside the `< 0.001` nats tolerance.

### Suffix RSP Calibration (`rsp_kl15_L20`)

| `model_key` | `alpha` | Active `L` (req.) | `alpha = 0` Floor at `L = 20` | `alpha = 0` Floor at Active `L` | Realized `KL(0)` (nats) | `embed_mean` | `embed_std` | Flags |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `gemma4_26b_a4b` | `0.000763` | `16` (`20`) | `0.177609` | `0.136083` | `0.151416` | `0.00844409` | `1.52669919` | `L` stepped down |
| `falcon3_mamba_7b` | `0.125` | `2` (`20`) | `0.194814` | `0.129064` | `0.149551` | `-2.465e-05` | `0.03982465` | `L` stepped down |
| `inkling2_mini` | `0.0` | `1` (`20`) | `0.331443` | `0.186821` | `0.186821` | `0.00947673` | `0.9391591` | `saturated = True` (`alpha0_floor_above_target_at_L1`) |

- `inkling2_mini` RSP saturation disclosure: inserting even a single mean-embedding token (`L = 1`, `alpha = 0.0`) before `<|end_message|>` produces `KL(0) = 0.186821` nats (`abs_err_nats = 0.036821` above the `0.15` target; `alpha0_kl_floor = 0.331443` at `L = 20`). Because `alpha = 0.0`, all `S = 10` seeds and `k = 8` rollouts are identical (`std_kl_fwd_nats = 0.0`, `delta_h0_bits = +0.176`). `inkling2_mini` `KL(t)` `rsp_cal_kl15_L20` therefore measures a deterministic prompt shift at `0.186821` nats rather than a KL-matched `0.15`-nat stochastic perturbation; every report discloses `0.186821` nats vs `0.149745` nats (`const_kl15`).

## 5. Stage 0 Hook Parity Disclosures

### BF16 Models (`gemma4_26b_a4b` and `falcon3_mamba_7b`, Strict BF16 Gate)

Source files: `foamy_pilot/colab/runs/rev2_a2_stage0_runs/v034/hook_parity_gemma4_26b_a4b.json`, `hook_parity_falcon3_mamba_7b.json`, `data/rev2_code/vm_rev2-a2-s0-v034.log`, and `vm_rev2-a2-s0-v034_v2.log`. Provenance: `v034` ran under `156b24f6521dcd849dd74b4bd8f6d1cb9baf45f2e6758eda5208658fb34ea046` before `hook_parity_*.meta.json` sidecars and `A2_STAGE0_CALIBRATION_SUMMARY.json` multi-run merging were added to `run_a2.py` (both `cal_*.json` and `cal_*.meta.json` are intact).

| Metric (`const_kl35`, `n = 32` dose parity, `n = 8` excess/BvS) | `gemma4_26b_a4b` (`rho = 0.299109`) | `falcon3_mamba_7b` (`rho = 0.448517`) | Strict BF16 Gate |
| --- | --- | --- | --- |
| Resolved `vllm_model_class` | `vllm.model_executor.models.gemma4_mm.Gemma4ForConditionalGeneration` | `vllm.model_executor.models.mamba.MambaForCausalLM` | Native vLLM |
| Resolved `vllm_layer0_class` | `vllm.model_executor.models.gemma4.Gemma4DecoderLayer` | `vllm.model_executor.models.mamba.MambaDecoderLayer` | Native vLLM |
| `live_z0` `max_abs_logit_diff` / `vs_unpert` / `hf_z0` | `0.0` / `0.0` / `0.0` (`920 / 920` tok, `0` decode) | `0.0` / `0.0` / `0.0` (`1624 / 1624` tok, `0` decode) | `== 0.0` |
| `mean_excess_kl_nats` / `max_excess_kl_nats` | `+0.001643` / `0.013547` | `-0.000302` / `0.001741` | `< 0.01` / `< 0.05` |
| `mean_bvs_excess_kl_nats` / `max_bvs_excess_kl_nats` | `-0.000743` / `0.004455` | `-0.001533` / `0.001577` | `< 0.01` / `< 0.05` |
| `max_pert_bvs_kl_nats` (`n = 8`, from `per_prompt`) | `0.008683` | `0.007839` | `< 0.05` |
| `mean_kl_hf_nats` / `mean_kl_vllm_nats` (`n = 32`, `k = 4`) | `0.277529` / `0.271425` | `0.359828` / `0.364308` | Logged |
| `abs_mean_kl_diff_nats` / `median_kl_diff_nats` | `0.006104` / `+0.000109` | `0.004481` / `+0.001727` | `< 0.01` (mean) |
| Chunked prefill (`prompt_len = 4096`, `max_batched = 1024`) | `16384 / 16384` (`16` events, `0` decode) | `32768 / 32768` (`32` events, `0` decode) | Exact, `decode == 0` |
| Mixed prefill+decode conservation | `[42, 19]`: `244 / 244` (`0` decode) | `[38, 16]`: `432 / 432` (`0` decode) | Exact, `decode == 0` |
| Overall strict BF16 gate | `passed = True` | `passed = True` | Pass |

- `gemma4_26b_a4b` initial `n = 8` dose-parity failure disclosure: the first Stage 0 parity run (`vm_rev2-a2-s0-v034.log`, 2026-11-28T04:20:40Z) evaluated dose parity on only `n = 8` prompts and failed with `abs_mean_kl_diff = 0.035325 >= 0.01`. Expanding dose parity to the full `PARITY_N_PROMPTS = 32` (`DOSE_PARITY_K_DRAWS = 4`, matching Lock #2 `run_preflight.py`) passed the strict BF16 gate (`hook_parity_gemma4_26b_a4b.json`: `abs_mean_kl_diff = 0.006104 < 0.01`, `median_kl_diff = +0.000109`, `mean_excess_kl = +0.001643`, `z0 = 0.0`, with the largest single-prompt discrepancy among the 8 logged prompts at `prompt_idx = 3`, `abs_kl_diff = 0.050423`).

### `inkling2_mini` (`NVFP4+MXFP8`, `Inkling2VLLMPrefillInjector`, and `A2_NVFP4_PARITY_POLICY`)

Source files: `foamy_pilot/colab/runs/rev2_a2_stage0_runs/inkling/hook_parity_inkling2_mini.json`, `hook_parity_inkling2_mini.meta.json`, `foamy_pilot/colab/rev2/run_a2.py`, `protocol_config_a2.py`, `data/rev2_code/probe_inkling.log`, `parity_inkling2_mini.log`, `diag_inkling.log`, and `diag_inkling2_mini.json`.

- Custom injector (`Inkling2VLLMPrefillInjector`, `run_a2.py` lines 320-445): vLLM's `Inkling2LoopForConditionalGeneration` (`Inkling2LoopModel`) leaves `forward()` unimplemented on `Inkling2DecoderLayer` and `Inkling2LoopDecoderLayer` (`probe_inkling.log` lines 3-33) and executes layers inside `Inkling2LoopModel._run_layer(...) -> (new_num_blocks, next_inputs)`. After an initial pre-fix failure on the tuple's integer first element (`AttributeError: 'int' object has no attribute 'is_contiguous'`, `parity_inkling2_mini.log`), `Inkling2VLLMPrefillInjector` wraps `_run_layer` (`uses_run_layer_wrapper = true`), restricts injection to `pass_idx == 0` (Prelude `layers[0..3]`), adds `delta` in-place to `stack[new_num_blocks]`, and recomputes the fused `attn_res(stack[:new_num_blocks], stack[new_num_blocks], None, next_query, norm_weight, norm_eps, normalize_values)` output for the next visit.
- Completed Stage 0 hook parity archive (`hook_parity_inkling2_mini.json`, `hook_parity_inkling2_mini.meta.json`, `const_kl35`, `rho = 23.0`, `passed = true`):
  - Resolved classes: `vllm_model_class = vllm.models.inkling2.nvidia.loop.Inkling2LoopForConditionalGeneration`, `vllm_layer0_class = vllm.models.inkling2.nvidia.model.Inkling2DecoderLayer`, `uses_run_layer_wrapper = true`, `enforce_eager = true`, `language_model_only = true`, `cudagraph_mode = null`.
  - `live_z0_parity`: `1052 / 1052` prefill tokens injected, `0` decode tokens injected, `0.0` `max_abs_logit_diff`, `0.0` `max_abs_logprob_diff_vs_vllm_unperturbed`, `0.0` `hf_z0_max_logit_diff`.
  - Clean single-prompt HF-vs-vLLM parity (`probe_inkling.log` line 190): `KL(HF || vLLM) = 0.000780` nats (`KL(vLLM || HF) = 0.000964` nats).
  - W4A4 unperturbed noise floor (`hook_parity_inkling2_mini.json`, `diag_inkling2_mini.json`): under vLLM's native `NVFP4+MXFP8` dynamic activation quantization, unperturbed batch-vs-single KL on `n = 8` prompts averages `mean_clean_bvs_kl_nats = 0.059553` (`max_clean_bvs_kl_nats = 0.204610`), exceeding the BF16 `0.05` cap with zero hook active. Unperturbed HF(BF16)-vs-vLLM(NVFP4) averages `mean_clean_hv = 0.043348` nats (`max = 0.073693`, `diag_inkling2_mini.json`).
  - Perturbed dose measurements (`hook_parity_inkling2_mini.json`, `n = 32`, `k = 4`): `mean_kl_hf_nats = 0.364287`, `mean_kl_vllm_nats = 0.424149`, `abs_mean_kl_diff_nats = 0.059862`, `median_kl_diff_nats = +0.007400`.
  - Token conservation: `chunk_invariant_conservation` (`prompt_len = 4096`, `max_num_batched_tokens = 1024`): `16384 / 16384` prefill tokens injected, `0` decode tokens injected, `16` inject events; `mixed_prefill_decode_conservation` (`prompt_lens = [46, 22]`): `272 / 272` prefill tokens injected, `0` decode tokens injected.
- Locked `A2_NVFP4_PARITY_POLICY` (`protocol_config_a2.py` lines 36-42, enforced in `run_a2.py` lines 1626-1656):

| Gate | Threshold (`A2_NVFP4_PARITY_POLICY`) | Archived Value (`hook_parity_inkling2_mini.json`) | Status |
| --- | --- | --- | --- |
| `mean_excess_kl_nats` (`n = 8`) | `< 0.01` nats (`mean_excess_hv_tol_nats`) | `+0.003576` nats | Pass |
| `max_excess_kl_nats` (`n = 8`) | `< 0.10` nats (`max_excess_hv_tol_nats`) | `0.051305` nats | Pass |
| `abs(median_kl_diff_nats)` (`n = 32`, `k = 4`) | `< 0.01` nats (`abs_median_kl_diff_tol_nats`) | `0.007400` nats | Pass |
| `abs_mean_kl_diff_nats` (`n = 32`, `k = 4`) | `< 0.10` nats (`abs_mean_kl_diff_tol_nats`) | `0.059862` nats | Pass |
| `mean_pert_bvs_kl_nats` (`n = 8`) | `<= 2.0 * max(mean_clean_bvs, 0.01)` (`0.119106`) | `0.085961` nats | Pass |
| `max_pert_bvs_kl_nats` (`n = 8`) | `<= 2.0 * max(max_clean_bvs, 0.05)` (`0.409220`) | `0.309898` nats | Pass |

## 6. Evaluation Protocol and Decision Rules

- Stage C arm manifest (47 runs per model on `wildchat[200:500]`, `n = 300`, `k = 10`, `max_tokens = 512`, `pp = 0`, imported directly from `protocol_config.STAGE_C_ARMS`): `stock_pp0` (1), 20-cell `min_p` grid (20), 6 two-phase clipped opening schedules (6), `voronoi_kl35` (`S = 10`, 10), and `voronoi_kl35_minp0p10_t1p2` (`S = 10`, 10).
- Startup dose-transfer check (`run_a2_stage_c_dose_transfer`, `run_a2.py` lines 2045-2155): before Stage C generation on each model, measure and archive realized forward `KL(0)` on `wildchat[200:264]` (`n = 64`, `dose_transfer_a2_<model_key>.json`) without re-tuning calibrated radii. For `inkling2_mini` (`dtype == "nvfp4_mxfp8"`), `run_a2_stage_c_dose_transfer` measures both `hf_bf16_mean_kl0` and vLLM NVFP4 run-engine step-0 `mean_kl0` (`dose_engine = "vllm_nvfp4"`) on `wildchat[200:264]` and records vLLM's run-engine `mean_kl0` as `realized_kl0` in run metadata (`run_a2.py` line 2389) so run-engine dose is not understated.
- Responsiveness evaluation (descriptive per architecture): reuse frozen `foamy_pilot/colab/rev2/stats.py:evaluate_stage_c_responsiveness` (`S = 10`, `c_inflate = 1.06`, `n_boot = 10,000`, `seed = 42`, base arm `min_p_0p10_t1p2_pp0`, `GenScr` NI lower `>= -0.05`, `Utility@10` NI lower `>= -0.10`) applying the exact 3-criterion frontier-lift definition from Lock #1 §10. Outcomes are reported strictly under the quarantined Dev-Informed Architectural Replication Tier and never combined with Lock #2's out-of-sample tally.
- Standalone prefill contrast: report `voronoi_kl35` (`S = 10`) vs `stock_pp0` (`S = 1`, asymmetric `c = 1.06`) on `Utility@10`, `Distinct@10`, `GenScr`, `empty_rate`, and `gen_fail` for every model.
- `KL(t)` persistence (`gemma4_26b_a4b` and `inkling2_mini` only, `wildchat[32:64]`, `n = 32`, `S = 10`, `k = 8`, `T = 65` covering `t = 0..64`, milestones `(0, 1, 2, 4, 8, 16, 32, 64)`, greedy continuation `KLT_GREEDY_CONTINUATION`): report persistence ratios `KL(t) / KL(0)` for `prefill_voronoi_kl15` vs `rsp_cal_kl15_L20`, disclosing Inkling-2-Mini's saturated `alpha = 0, L = 1, KL(0) = 0.186821` deterministic RSP floor.
- `<think>` token handling (carrying forward Amendment A1): Stage C verifies disabled thinking at template level once per engine load (`assert_a2_thinking_disabled_in_template`) and records sampled think tokens as data (`contains_think_token`, `think_token_generations`). `KL(t)` retains the strict zero-think-token assertion on first-turn greedy continuations (stripping post-turn-end rollover via `_strip_after_turn_end` and logging `post_turn_rollover_think_count`).
- Per-run metadata and deterministic reproduction (`A2_REQUIRED_META_KEYS`, 21 keys): all 19 Lock #2 `REQUIRED_META_KEYS` plus `parent_lock2_sha256` and `protocol_config_a2_sha256`, validated on every run by `validate_a2_run_meta` (which enforces `A2_MODELS` and `A2_KLT_MODELS` `model_id` allowlists in `protocol_config_a2.py` lines 260-270) and archived 100% locally with raw generations, partitions, scores, and trajectories. Deterministic reproduction via `foamy_pilot/paper/reproduce_all_tables.py --check` (when extended for rev2 tables per Lock #1 §12) validates every A2 run via `validate_a2_run_meta` while keeping A2 tables strictly separated from Lock #2 tables.
- Stage C `gemma4_26b_a4b` cold-cache resume provenance note: after a Colab CLI disconnect (`vm_rev2-a2-gemma4.log`), the resumed run (`vm_rev2-a2-gemma4-r2.log`, cached `dose_transfer`) called `cm.get_hf_model_revision(model_id)` (`run_a2.py:2201`) before `LLM(**vllm_kw)` populated the cold Hugging Face cache, recording `"model_revision": "unknown"` on `3/47` Stage C metadata sidecars (`voronoi_kl35_minp0p10_t1p2_s7.meta.json`, `s8`, and `s9`). All `44/47` sibling Stage C metas, `dose_transfer_a2_gemma4_26b_a4b.json`, and all `20/20` `KL(t)` metas record `4d7ae4984b7db7de8f8457170b3f1a419ee76d52`, and `s7..s9` metrics are consistent with `s0..s6`.
