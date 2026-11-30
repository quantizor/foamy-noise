# Foamy Noise Rev2 Amendment A3: Looped Dense Transformer Control (`ByteDance/Ouro-2.6B-Thinking`)

Standalone pre-calibration protocol specification for Amendment A3 of the Foamy Noise Rev2 study under `specs/experiment-rigor.md`, paired with `foamy_pilot/colab/rev2/protocol_config_a3.py` and `foamy_pilot/colab/rev2/run_a3_ouro.py`.

## 1. Mechanistic Hypothesis

Amendment A3 evaluates `ByteDance/Ouro-2.6B-Thinking` as a looped dense Universal Transformer architectural control alongside Amendment A2's `thinkingmachines/Inkling-2-Mini` (looped sparse MoE with explicit prelude-core-coda separation):

- **Question**: Does recurrent latent depth in general (repeating all 48 dense transformer layers across `total_ut_steps = 4`, 192 effective layers, with fixed `early_exit_threshold = 1.0`) preserve or damp early-band prefill residual perturbations injected before recurrent refinement (`current_ut == 0`, physical `layers[0..5]`, `6/48 = 12.5%` physical layers, `6/192 = 3.125%` effective layers), and how does its Stage C frontier lift and `KL(t)` persistence compare against Inkling-2-Mini's prelude-core-coda sparse MoE?
- **Locked status**: Stage 0 calibration (`precal` SHA `1761aad8d9d425525511184ecc39033ee1abc046c1b6eb6ab69475e3f6366941`), Amendment A3 lock (`protocol_config_a3.py` SHA `13bd77c70c0025cac9014e3556eabbed11994cebdd1e00d1660f362d252505cc`, committed prior to evaluation), Stage C (`47` runs), and `KL(t)` (`20` runs) are complete and locally archived. All outcomes are reported strictly as a quarantined exploratory architectural boundary.
- **Prior dev exposure disclosure**: Prior exploratory work (`bench_9b/runs/ouro_loop_sweep`) exposed `ByteDance/Ouro-2.6B-Thinking` to `curated[0:12]` and `gsm_0-11` (recorded in `foamy_pilot/exposure_ledger_overrides.json`); `wildchat[200:500]` and `wildchat[0:64]` were verified untouched prior to A3.

## 2. Strict Quarantine and Cryptographic Integrity

Under `specs/experiment-rigor.md`, Amendment A3 is strictly isolated from Lock 2 confirmatory inference and from Amendment A2:

- **Parent immutability**: Neither `foamy_pilot/colab/rev2/protocol_config.py` nor `foamy_pilot/colab/rev2/protocol_config_a2.py` is modified. Every A3 runner call verifies both parent SHA-256 hashes before loading models or writing artifacts:
  - `PARENT_LOCK2_SHA256 = "1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3"`
  - `PARENT_A2_SHA256 = "923b183fccb466164014cb24add48728a773eff6258775e3668e78ff0d42e8d4"`
- **Disjoint experiment families**: `A3_EXP_FAMILIES = {"cal": "cal_a3", "stage_c": "rev2_a3_stage_c", "klt": "rev2_a3_klt"}`, disjoint from both Lock 2 (`cal`, `rev2_stage_c`, `rev2_klt`) and Amendment A2 (`cal_a2`, `rev2_a2_stage_c`, `rev2_a2_klt`), isolating all projection matrices `W`, latent draws `z`, and sampler seeds.
- **Tally isolation**: `ouro_2p6b_thinking` carries `role = "dev_informed_arch_control"` and never enters Lock 2's confirmatory out-of-sample diagnostic tally or Amendment A2's architectural replication tally.
- **Zero-exposure audit**: Verified live via `uv run python foamy_pilot/exposure_ledger.py --check-untouched "ByteDance/Ouro-2.6B-Thinking" noveltybench "wildchat[200:500]"`: exit `0`, `untouched` (no exposure recorded in 47 run folders).

## 3. Model Specification and Stack Isolation

| Field | Locked Value |
| --- | --- |
| `model_key` | `ouro_2p6b_thinking` |
| `model_id` | `ByteDance/Ouro-2.6B-Thinking` |
| `model_revision` | `f1edd81e7ac41355db670500ceaf204e0f73af68` |
| `architecture` | `looped_dense_universal_transformer` |
| `num_layers` / `total_ut_steps` / `effective_layers` | `48` / `4` / `192` |
| `early_exit_threshold` | `1.0` (fixed full 4-step recurrence) |
| `layer_indices` | `(0, 1, 2, 3, 4, 5)` (`6/48 = 12.5%` physical, `6/192 = 3.125%` effective) |
| `hidden_size` / `dtype` | `2048` / `bfloat16` |
| `trust_remote_code` | `True` (pinned to `model_revision`) |
| Generation stack (`--stage cal`, `klt`, and Stage C dose transfer) | PyTorch HF `generate()` / forward pass in BF16 on pinned `transformers==4.54.1` |
| Stage C generation stack (`--stage stage_c_gen --engine vllm`) | `vllm==0.26.0` (`VllmOuroLoop0PrefillHook`, `max_num_seqs=48` on G4, exact `926,040/926,040` prefill token conservation, `0` non-UT0 firings, `0` decode firings). Post-lock engine switch disclosure: `dose_transfer_a3_ouro_2p6b_thinking.json` measured `realized_kl0 = 0.333105` nats on `hf_bf16` and verified 4-prompt greedy `z=0` token parity on vLLM; `z != 0` vLLM-vs-HF logit parity was not directly measured. |
| Scorer stack (`--stage stage_c_score`) | Pinned Lock 2 scorer stack: `vllm==0.34.0`, `transformers==5.22.1` (DeBERTa-v3-large partitioning + Skywork-Reward-Gemma-2-27B-v0.2 via `vllm`, identical to Lock 2 and A2) |

## 4. `current_ut == 0` Prefill Hook Contract (`Loop0PrefillHook`)

`Loop0PrefillHook` in `foamy_pilot/colab/rev2/run_a3_ouro.py` attaches to `model.model.layers[0..5]` via `register_forward_hook(..., with_kwargs=True)` and enforces:

1. **Loop-0 gating**: Checks `kwargs.get("current_ut") == 0`. If `current_ut` is absent from `kwargs`, falls back to a per-layer call counter modulo `total_ut_steps` (`count % 4 == 0`), reset at the start of every prompt batch. Injections never fire on `current_ut in {1, 2, 3}`.
2. **Prefill-only gating**: Injects strictly during prefill (`seq_len > 1`, or explicit prefill flag when `seq_len == 1`, auto-clearing after all 6 target layers complete loop 0). Decode steps (`seq_len == 1` with `use_cache=True`) have zero firings and zero injected tokens.
3. **Runtime assertions**: Every perturbed forward pass and `generate()` batch calls `assert_batch_invariants()`, verifying `batch_prefill_firings == 6`, `batch_non_ut0_firings == 0`, `batch_decode_firings == 0`, `batch_decode_tokens_injected == 0`, and exact token conservation (`prefill_tokens_injected == expected_prefill_tokens`).
4. **Teacher-forced `KL(t)` slicing**: For `prefill_voronoi_kl15`, `prompt_len_override = p_len` restricts loop-0 injection strictly to prompt positions `[:, :p_len, :]` while leaving continuation positions `[:, p_len:, :]` unperturbed.
5. **Exact `z = 0` parity**: Stage 0 calibration verifies `max_abs_logit_diff == 0.0` on `wildchat[0:8]` with `Loop0PrefillHook` active at `z = 0`.

## 5. Thinking-Disable and `<think>` Telemetry

- **Template disable & post-audit `<think>` confound disclosure**: Prompt rendering passes `enable_thinking=False` to `tokenizer.apply_chat_template(..., tokenize=False, add_generation_prompt=True)`. Post-run raw-artifact auditing established that Ouro's chat template does not suppress `<think>` (`id=3`, `special=true`) or `</think>` (`id=4`, `special=true`), and `comp.text` / `skip_special_tokens=True` stripped those special tokens before string-based `contains_think_token` checks ran. From saved `token_lens`, `non_eos_token_lens`, `finish_reasons`, and `continuation_token_ids`:
  - **Stage C**: `72,615 / 141,000` (`51.50%`) generations emitted stripped `<think>`/`</think>` special tokens (`68.20%` `stock_pp0`, `65.81%` `voronoi_kl35`, `53.57%` `min_p(0.10, T=1.2)`, `50.16%` `voronoi_kl35_minp0p10_t1p2`, `40.07%` `min_p(0.10, T=1.8)`), driving a `r = -0.800` correlation between 512-token truncation and `GenScr`. Consequently, A3 is confounded by unclosed CoT truncation and does not cleanly isolate dense vs. sparse MoE recurrence.
  - **`KL(t)`**: `26 / 32` (`81.25%`) greedy continuations start with `continuation_token_ids[0] == 3` (`<think>`) and `0 / 32` close `</think>` within `T = 65`.

## 6. Two-Stage Lock Workflow and Evaluation Scope

1. **Stage 0 (Pre-Calibration, `A3_PROTOCOL_VERSION = "rev2-amend-a3-precal"`)**:
   - `A3_CALIBRATED_DOSES = {}` and `A3_STAGE_C_ADMITTED["ouro_2p6b_thinking"] = None`.
   - `run_a3_ouro.py --stage stage_c_gen`, `--stage stage_c_score`, and `--stage klt` refuse to execute while in pre-calibration state.
   - Run `run_a3_ouro.py --stage cal --out-dir <cal_dir>` on `wildchat[0:32]` (`n = 32`, `S = 10`, `k = 8`, `P_perp = False`, `d = 16`) to bisect `const_kl15`, `const_kl35`, `const_kl55`, and `rsp_kl15_L20`, and verify `z = 0` exact logit parity.
2. **Amendment A3 Lock (`A3_PROTOCOL_VERSION = "rev2-amend-a3-lock"`)**:
   - Populate `A3_CALIBRATED_DOSES["ouro_2p6b_thinking"]`, set `A3_STAGE_C_ADMITTED["ouro_2p6b_thinking"] = True`, flip `A3_PROTOCOL_VERSION = A3_LOCK_VERSION`, and commit `protocol_config_a3.py` before any Stage C or `KL(t)` run.
3. **Locked Evaluation Scope**:
   - **Dose transfer**: `dose_transfer_a3_ouro_2p6b_thinking.json` on `wildchat[200:264]` (`n = 64`, `S = 10`, `k = 10`), computed prior to Stage C generation without re-tuning calibrated radii.
   - **Stage C (47 runs on `wildchat[200:500]`, `n = 300`, `k = 10`, `max_new_tokens = 512`)**: Exact Lock 2 Stage C arm manifest (`stock_pp0` [1], 20 `min_p` grid arms [20], 6 two-phase `open16`/`open32` arms [6], `voronoi_kl35` [`S = 10`], `voronoi_kl35_minp0p10_t1p2` [`S = 10`]). Outputs save in exact Lock 2 `.jsonl.gz` + `.meta.json` format (22 required keys in `A3_REQUIRED_META_KEYS`: 19 Lock 2 keys plus `parent_lock2_sha256`, `parent_a2_sha256`, `protocol_config_a3_sha256`).
   - **Stage C scoring**: Run `--stage stage_c_score` on pinned `vllm==0.34.0` + `transformers==5.22.1`, reusing Lock 2 / A2 DeBERTa partitioning and Skywork-27B reward scoring.
   - **`KL(t)` persistence (20 runs on `wildchat[32:64]`, `n = 32`, `k = 8`, `T = 65`)**: `prefill_voronoi_kl15` (`S = 10`) and `rsp_cal_kl15_L20` (`S = 10`).
