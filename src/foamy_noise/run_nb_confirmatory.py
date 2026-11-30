from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from foamy_noise import common
    from foamy_noise import protocol_config as pc
except ModuleNotFoundError:
    _parents = Path(__file__).resolve().parents
    if len(_parents) > 3:
        _repo_root = str(_parents[3])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
    try:
        from foamy_noise import common
        from foamy_noise import protocol_config as pc
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import common
        import protocol_config as pc

STAGE_C_MODELS: tuple[str, ...] = (
    "qwen3_8b",
    "olmo3_7b",
    "nemotron_nano_9b_v2",
    "inkling2_mini",
)
NB_K_ROLLOUTS = 10
DOSE_TRANSFER_N_SEEDS = 10


def configure_runtime_env() -> None:
    os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")


def require_lock2(context: str) -> None:
    if pc.PROTOCOL_VERSION != "rev2-lock2":
        raise RuntimeError(
            f"Refusing to run {context}: protocol_config.PROTOCOL_VERSION="
            f"{pc.PROTOCOL_VERSION!r} != 'rev2-lock2' (Lock #2 required)."
        )


def resolve_calibrated_dose(model_key: str, arm_cfg: dict[str, Any]) -> dict[str, Any]:
    mode = arm_cfg.get("mode")
    if mode is None:
        return {"kind": "none"}
    if mode == "rsp_uncalibrated_kim":
        return {
            "kind": "rsp_uncalibrated_kim",
            "alpha": float(arm_cfg["alpha"]),
            "L": int(arm_cfg["rlen"]),
            "requested_rlen": int(arm_cfg["rlen"]),
        }
    rho_key = arm_cfg.get("rho_key")
    if not rho_key:
        raise ValueError(f"Perturbed arm {arm_cfg.get('arm')!r} missing rho_key")
    model_doses = pc.CALIBRATED_DOSES.get(model_key)
    if not isinstance(model_doses, dict) or rho_key not in model_doses:
        raise RuntimeError(
            f"CALIBRATED_DOSES[{model_key!r}] missing locked entry {rho_key!r}; "
            f"populate Stage 0 doses in protocol_config.py before Lock #2."
        )
    raw = model_doses[rho_key]
    if mode == "rsp":
        if not isinstance(raw, dict):
            raise ValueError(f"Expected dict for RSP dose {model_key}.{rho_key}, got {type(raw).__name__}")
        alpha_val = raw.get("alpha")
        length_val = raw.get("L", raw.get("rlen", arm_cfg.get("rlen", 20)))
        if not isinstance(alpha_val, (int, float)) or not isinstance(length_val, int):
            raise ValueError(f"Invalid RSP dose entry for {model_key}.{rho_key}: {raw!r}")
        requested_rlen = int(arm_cfg.get("rlen", length_val))
        return {"kind": "rsp", "alpha": float(alpha_val), "L": int(length_val), "requested_rlen": requested_rlen}
    rho_val = pc.extract_calibrated_rho(raw)
    return {"kind": "prefill_rho", "rho": rho_val}


def rsp_seed_for_dose(exp_family: str, dose: dict[str, Any], prompt_idx: int, seed_idx: int) -> int:
    key_len = int(dose.get("requested_rlen", dose["L"]))
    return pc.seed_rsp(exp_family, key_len, prompt_idx, seed_idx)


def resolve_rsp_embed_stats(model_key: str, arm_cfg: dict[str, Any]) -> tuple[float, float] | None:
    if arm_cfg.get("mode") != "rsp":
        return None
    rho_key = arm_cfg.get("rho_key")
    if not rho_key:
        return None
    model_doses = pc.CALIBRATED_DOSES.get(model_key)
    if not isinstance(model_doses, dict):
        return None
    entry = model_doses.get(rho_key)
    if not isinstance(entry, dict):
        return None
    if "embed_mean" not in entry or "embed_std" not in entry:
        return None
    mu = entry["embed_mean"]
    sd = entry["embed_std"]
    if (
        not isinstance(mu, (int, float))
        or isinstance(mu, bool)
        or not isinstance(sd, (int, float))
        or isinstance(sd, bool)
    ):
        raise ValueError(
            f"Invalid embed_mean/embed_std in CALIBRATED_DOSES[{model_key!r}][{rho_key!r}]: {entry!r}"
        )
    return float(mu), float(sd)


def dose_transfer_key(mode: str, rho_key: str, anchored: bool = False) -> str:
    prefix = f"anchored_{mode}" if anchored else mode
    return f"{prefix}:{rho_key}"


def load_hf_model_and_tokenizer(model_key: str) -> tuple[Any, Any, str]:
    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    cfg = pc.MODELS[model_key]
    model_id = cfg["model_id"]
    trust_rc = bool(cfg.get("trust_remote_code", False))
    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_rc)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id
    cls = AutoModelForImageTextToText if cfg["hf_cls"] == "vlm" else AutoModelForCausalLM
    try:
        mod = cls.from_pretrained(model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=trust_rc)
    except ValueError:
        if cfg["hf_cls"] != "vlm":
            raise
        try:
            mod = AutoModelForCausalLM.from_pretrained(
                model_id, dtype=torch.bfloat16, device_map="cuda", trust_remote_code=trust_rc
            )
        except TypeError:
            mod = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=trust_rc
            )
    except TypeError:
        try:
            mod = cls.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=trust_rc
            )
        except ValueError:
            if cfg["hf_cls"] != "vlm":
                raise
            mod = AutoModelForCausalLM.from_pretrained(
                model_id, torch_dtype=torch.bfloat16, device_map="cuda", trust_remote_code=trust_rc
            )
    mod.eval()
    rev = common.get_hf_model_revision(model_id, mod)
    return mod, tok, rev


def compute_clean_final_logprobs(model: Any, prompt_ids_list: list[list[int]]) -> list[Any]:
    import torch
    import torch.nn.functional as F

    dev = next(model.parameters()).device
    out: list[Any] = []
    with torch.inference_mode():
        for pids in prompt_ids_list:
            inp = torch.tensor([pids], dtype=torch.long, device=dev)
            logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
            out.append(F.log_softmax(logits, dim=-1).cpu())
    return out


def measure_realized_kl0(
    model: Any,
    tokenizer: Any,
    model_key: str,
    prompt_ids_list: list[list[int]],
    mode: str,
    dose: dict[str, Any],
    *,
    exp_family: str,
    n_seeds: int = DOSE_TRANSFER_N_SEEDS,
    k_rollouts: int = NB_K_ROLLOUTS,
    clean_lps: list[Any] | None = None,
    anchored: bool = False,
    prompt_indices: list[int] | None = None,
    embed_stats: tuple[float, float] | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    p_indices = list(range(len(prompt_ids_list))) if prompt_indices is None else [int(i) for i in prompt_indices]
    if len(p_indices) != len(prompt_ids_list):
        raise ValueError(
            f"prompt_indices length {len(p_indices)} != prompt_ids_list length {len(prompt_ids_list)}"
        )

    dev = next(model.parameters()).device
    layers, embed_tok = common.get_hf_layers_and_embed(model)
    layer_indices = pc.MODELS[model_key]["layer_indices"]
    hidden_size = int(embed_tok.weight.shape[1])
    base_lps = clean_lps if clean_lps is not None else compute_clean_final_logprobs(model, prompt_ids_list)

    per_seed_means: list[float] = []
    if mode in common.PERTURBATION_MODES:
        rho = float(dose["rho"])
        active_delta: dict[int, Any] = {}

        def make_hook(l_idx: int):
            def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                delta = active_delta.get(l_idx)
                if delta is None:
                    return out
                if isinstance(out, tuple):
                    hs = out[0]
                    shift = delta[:, None, :].to(hs.dtype) if hs.ndim == 3 else delta.to(hs.dtype)
                    return (hs + shift,) + out[1:]
                shift = delta[:, None, :].to(out.dtype) if out.ndim == 3 else delta.to(out.dtype)
                return out + shift

            return _hook

        handles = [layers[l_idx].register_forward_hook(make_hook(l_idx)) for l_idx in layer_indices]
        try:
            with torch.inference_mode():
                for seed_idx in range(n_seeds):
                    proj_w = common.make_proj_weights(
                        hidden_size,
                        layer_indices,
                        pc.LATENT_DIM,
                        rho,
                        pc.seed_proj_w(exp_family, seed_idx),
                        dev,
                    )
                    prompt_kls: list[float] = []
                    for p_idx, pids in enumerate(prompt_ids_list):
                        p_seed_idx = p_indices[p_idx]
                        rng_z = np.random.default_rng(pc.seed_z_vec(exp_family, mode, p_seed_idx, seed_idx))
                        z_mat = common.sample_mode_z(mode, k_rollouts, pc.LATENT_DIM, rng_z, anchored=anchored)
                        sub_bs = min(k_rollouts, 1 if len(pids) > 2048 else (2 if len(pids) > 1024 else 5))
                        lp_0 = base_lps[p_idx].to(dev)
                        p_0 = lp_0.exp()
                        roll_kls: list[float] = []
                        for start in range(0, k_rollouts, sub_bs):
                            end = min(k_rollouts, start + sub_bs)
                            zt = torch.from_numpy(z_mat[start:end]).to(device=dev, dtype=torch.float32)
                            for l_idx in layer_indices:
                                active_delta[l_idx] = zt @ proj_w[l_idx].T
                            inp = torch.tensor([pids] * (end - start), dtype=torch.long, device=dev)
                            logits = model(input_ids=inp, use_cache=False).logits[:, -1, :].float()
                            lp_z = F.log_softmax(logits, dim=-1)
                            kl_vals = (p_0[None, :] * (lp_0[None, :] - lp_z)).sum(dim=-1)
                            roll_kls.extend(float(v) for v in kl_vals.cpu().tolist())
                        active_delta.clear()
                        prompt_kls.append(float(np.mean(roll_kls)))
                    per_seed_means.append(float(np.mean(prompt_kls)))
        finally:
            active_delta.clear()
            for handle in handles:
                handle.remove()
    elif mode in ("rsp", "rsp_uncalibrated_kim"):
        alpha = float(dose["alpha"])
        rlen = int(dose["L"])
        if embed_stats is not None:
            mu, sd = float(embed_stats[0]), float(embed_stats[1])
        else:
            ew = embed_tok.weight.detach().float()
            mu = float(ew.mean().item())
            sd = float(ew.std().item())
            del ew
        pad_id = int(tokenizer.pad_token_id) if tokenizer.pad_token_id is not None else int(tokenizer.eos_token_id or 0)
        splits = [common.split_for_suffix_rsp(pids, tokenizer, model_key) for pids in prompt_ids_list]
        active_rsp: list[tuple[int, Any] | None] = [None]

        def _embed_hook(_mod: Any, _inp: Any, out: Any) -> Any:
            entry = active_rsp[0]
            if entry is None:
                return out
            rsp_start, rsp_tensor = entry
            hs = out[0] if isinstance(out, tuple) else out
            hs_mod = hs.clone()
            rsp_w = int(rsp_tensor.shape[1])
            hs_mod[:, rsp_start : rsp_start + rsp_w, :] = rsp_tensor.to(hs_mod.dtype)
            if isinstance(out, tuple):
                return (hs_mod,) + out[1:]
            return hs_mod

        handle = embed_tok.register_forward_hook(_embed_hook)
        try:
            with torch.inference_mode():
                for seed_idx in range(n_seeds):
                    prompt_kls = []
                    for p_idx, (pre_ids, post_ids) in enumerate(splits):
                        p_seed_idx = p_indices[p_idx]
                        rsp_pids = pre_ids + [pad_id] * rlen + post_ids
                        rng_r = np.random.default_rng(rsp_seed_for_dose(exp_family, dose, p_seed_idx, seed_idx))
                        eps = rng_r.standard_normal((k_rollouts, rlen, hidden_size)).astype(np.float32)
                        rsp_np = (mu + alpha * sd * eps).astype(np.float32)
                        sub_bs = min(k_rollouts, 1 if len(rsp_pids) > 2048 else (2 if len(rsp_pids) > 1024 else 5))
                        lp_0 = base_lps[p_idx].to(dev)
                        p_0 = lp_0.exp()
                        roll_kls = []
                        for start in range(0, k_rollouts, sub_bs):
                            end = min(k_rollouts, start + sub_bs)
                            nb = end - start
                            rsp_e = torch.from_numpy(rsp_np[start:end]).to(device=dev, dtype=torch.float32)
                            active_rsp[0] = (len(pre_ids), rsp_e)
                            inp = torch.tensor([rsp_pids] * nb, dtype=torch.long, device=dev)
                            logits = model(input_ids=inp, use_cache=False).logits[:, -1, :].float()
                            lp_z = F.log_softmax(logits, dim=-1)
                            kl_vals = (p_0[None, :] * (lp_0[None, :] - lp_z)).sum(dim=-1)
                            roll_kls.extend(float(v) for v in kl_vals.cpu().tolist())
                        active_rsp[0] = None
                        prompt_kls.append(float(np.mean(roll_kls)))
                    per_seed_means.append(float(np.mean(prompt_kls)))
        finally:
            active_rsp[0] = None
            handle.remove()
    else:
        raise ValueError(f"Unsupported mode for measure_realized_kl0: {mode!r}")

    return {
        "mode": mode,
        "anchored": bool(anchored),
        "dose": dose,
        "n_prompts": len(prompt_ids_list),
        "n_seeds": int(n_seeds),
        "k_rollouts": int(k_rollouts),
        "mean_kl0": round(float(np.mean(per_seed_means)), 6),
        "std_across_seeds": round(float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else 0.0, 6),
        "per_seed_mean_kl0": [round(x, 6) for x in per_seed_means],
    }


def validate_nb_cli_and_lock2(args: argparse.Namespace) -> str:
    require_lock2(f"NoveltyBench {args.eval_stage}")
    model_key = args.model_key
    if args.eval_stage == "stage_b":
        if model_key is None:
            model_key = "qwen35_9b"
        if model_key != "qwen35_9b":
            raise ValueError(f"stage_b is locked to model_key='qwen35_9b', got {model_key!r}")
    elif args.eval_stage == "stage_c":
        if model_key is None:
            raise ValueError("--model-key is required for stage_c")
        if model_key not in STAGE_C_MODELS:
            raise ValueError(f"stage_c model_key must be one of {STAGE_C_MODELS}, got {model_key!r}")
        if model_key == "inkling2_mini" and pc.INKLING2_STAGE_C_ADMITTED is not True:
            raise RuntimeError(
                "Refusing to run stage_c on inkling2_mini: INKLING2_STAGE_C_ADMITTED is not True in Lock #2."
            )
        if args.batch != "all":
            raise ValueError("--batch is only valid for stage_b")
    else:
        raise ValueError(f"Unknown eval_stage: {args.eval_stage!r}")

    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid sharding: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    vexec = pc.MODELS[model_key].get("vllm_execution")
    if not isinstance(vexec, dict) or not isinstance(vexec.get("enforce_eager"), bool):
        raise RuntimeError(
            f"MODELS[{model_key!r}]['vllm_execution']['enforce_eager'] must be a locked bool in Lock #2, got {vexec!r}"
        )

    if args.phase in ("reward", "all") and pc.SKYWORK_REWARD_BACKEND not in common.SKYWORK_BACKENDS:
        raise RuntimeError(
            f"SKYWORK_REWARD_BACKEND={pc.SKYWORK_REWARD_BACKEND!r} must be locked in {common.SKYWORK_BACKENDS}"
        )

    return model_key


def build_nb_run_schedule(
    eval_stage: str,
    *,
    batch: str = "all",
    gaussian_rho55_s3: bool | None = None,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> list[dict[str, Any]]:
    use_g55_s3 = (3 in pc.CONTINGENCY_STEPS_APPLIED) if gaussian_rho55_s3 is None else bool(gaussian_rho55_s3)
    arm_names = list(pc.STAGE_B_ARMS) if eval_stage == "stage_b" else list(pc.STAGE_C_ARMS)
    ordered_runs: list[dict[str, Any]] = []

    if eval_stage == "stage_b":
        batches = ("B1", "B2") if batch == "all" else (batch,)
        for batch_tag in batches:
            for arm_name in arm_names:
                arm_cfg = pc.lookup_arm(eval_stage, arm_name)
                if arm_cfg.get("batch") != batch_tag:
                    continue
                n_seeds = int(arm_cfg["n_seeds"])
                if use_g55_s3 and arm_name == "gaussian_rho55":
                    n_seeds = 3
                for seed_idx in range(n_seeds):
                    ordered_runs.append(
                        {
                            "run": f"{arm_name}_s{seed_idx}",
                            "arm": arm_name,
                            "batch": batch_tag,
                            "seed_idx": seed_idx,
                            "arm_cfg": arm_cfg,
                        }
                    )
    else:
        for arm_name in arm_names:
            arm_cfg = pc.lookup_arm(eval_stage, arm_name)
            for seed_idx in range(int(arm_cfg["n_seeds"])):
                ordered_runs.append(
                    {
                        "run": f"{arm_name}_s{seed_idx}",
                        "arm": arm_name,
                        "batch": "C",
                        "seed_idx": seed_idx,
                        "arm_cfg": arm_cfg,
                    }
                )

    return [entry for idx, entry in enumerate(ordered_runs) if idx % num_shards == shard_idx]


def unique_dose_specs_for_stage(eval_stage: str, model_key: str) -> list[tuple[str, str, str, dict[str, Any]]]:
    arm_table = pc.STAGE_B_ARMS if eval_stage == "stage_b" else pc.STAGE_C_ARMS
    seen: set[str] = set()
    specs: list[tuple[str, str, str, dict[str, Any]]] = []
    for arm_name in arm_table:
        arm_cfg = pc.lookup_arm(eval_stage, arm_name)
        mode = arm_cfg.get("mode")
        if mode is None:
            continue
        rho_key = str(arm_cfg["rho_key"])
        key = dose_transfer_key(mode, rho_key)
        if key in seen:
            continue
        seen.add(key)
        specs.append((key, mode, rho_key, resolve_calibrated_dose(model_key, arm_cfg)))
    return specs


def load_wildchat_slice(split_key: str) -> list[dict[str, Any]]:
    from datasets import load_dataset

    sp = pc.DISJOINT_SPLITS[split_key]
    ds = load_dataset(sp["dataset"], split=sp["split"])
    items: list[dict[str, Any]] = []
    for orig_idx in range(int(sp["start"]), int(sp["end"])):
        items.append(
            {
                "idx": orig_idx,
                "split": sp["split"],
                "id": f"wildchat-{orig_idx}",
                "prompt": str(ds[orig_idx]["prompt"]),
            }
        )
    return items


def run_nb_dose_transfer(eval_stage: str, model_key: str, out_dir: Path) -> dict[str, Any]:
    require_lock2(f"NoveltyBench {eval_stage} dose_transfer")
    out_dir.mkdir(parents=True, exist_ok=True)
    dt_path = out_dir / f"dose_transfer_{model_key}.json"
    specs = unique_dose_specs_for_stage(eval_stage, model_key)
    cur_sha = pc.protocol_config_sha256()

    cached: dict[str, Any] = {}
    if dt_path.is_file():
        doc = json.loads(dt_path.read_text(encoding="utf-8"))
        if (
            doc.get("protocol_version") == pc.PROTOCOL_VERSION
            and doc.get("protocol_config_sha256") == cur_sha
            and doc.get("model_key") == model_key
        ):
            cached = dict(doc.get("measurements", {}))

    missing = [s for s in specs if s[0] not in cached]
    if not missing and dt_path.is_file():
        print(f"dose_transfer_cached model={model_key} keys={sorted(cached)} path={dt_path}", flush=True)
        return json.loads(dt_path.read_text(encoding="utf-8"))

    import torch

    items = load_wildchat_slice("post_lock2_dose_transfer")
    prompt_indices = [it["idx"] for it in items]
    exp_family = pc.EVAL_EXP_FAMILIES[eval_stage]
    t0 = time.monotonic()
    mod, tok, rev = load_hf_model_and_tokenizer(model_key)
    try:
        pids_list = [common.render_prompt_ids(tok, it["prompt"], model_key) for it in items]
        clean_lps = compute_clean_final_logprobs(mod, pids_list)
        for key, mode, rho_key, dose in missing:
            t1 = time.monotonic()
            rsp_stats: tuple[float, float] | None = None
            if mode == "rsp":
                rsp_stats = resolve_rsp_embed_stats(model_key, {"mode": mode, "rho_key": rho_key})
                if rsp_stats is None:
                    raise RuntimeError(
                        f"CALIBRATED_DOSES[{model_key!r}][{rho_key!r}] missing locked embed_mean/embed_std for RSP dose_transfer"
                    )
            res = measure_realized_kl0(
                mod,
                tok,
                model_key,
                pids_list,
                mode,
                dose,
                exp_family=exp_family,
                n_seeds=DOSE_TRANSFER_N_SEEDS,
                k_rollouts=NB_K_ROLLOUTS,
                clean_lps=clean_lps,
                prompt_indices=prompt_indices,
                embed_stats=rsp_stats,
            )
            res["rho_key"] = rho_key
            res["elapsed_s"] = round(time.monotonic() - t1, 2)
            cached[key] = res
            print(
                f"dose_transfer model={model_key} key={key} realized_kl0={res['mean_kl0']:.5f} "
                f"std={res['std_across_seeds']:.5f} elapsed_s={res['elapsed_s']:.1f}",
                flush=True,
            )
    finally:
        del mod, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    payload = {
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_config_sha256": cur_sha,
        "eval_stage": eval_stage,
        "model_key": model_key,
        "model_id": pc.MODELS[model_key]["model_id"],
        "model_revision": rev,
        "split": "wildchat[200:264]",
        "prompt_ids": [it["id"] for it in items],
        "exp_family": exp_family,
        "elapsed_total_s": round(time.monotonic() - t0, 2),
        "measurements": cached,
    }
    common.write_json_atomic(dt_path, payload)
    return payload


def build_vllm_kwargs(
    model_key: str,
    *,
    max_model_len: int,
    enable_prefix_caching: bool = False,
    max_num_seqs: int = 256,
) -> dict[str, Any]:
    cfg = pc.MODELS[model_key]
    vexec = cfg["vllm_execution"]
    if not isinstance(vexec, dict) or not isinstance(vexec.get("enforce_eager"), bool):
        raise RuntimeError(
            f"MODELS[{model_key!r}]['vllm_execution']['enforce_eager'] must be a locked bool, got {vexec!r}"
        )
    kw: dict[str, Any] = {
        "model": cfg["model_id"],
        "dtype": "bfloat16",
        "max_model_len": int(max_model_len),
        "max_num_seqs": int(max_num_seqs),
        "enable_prefix_caching": bool(enable_prefix_caching),
        "gpu_memory_utilization": 0.90,
        "enforce_eager": vexec["enforce_eager"],
        "trust_remote_code": bool(cfg.get("trust_remote_code", False)),
    }
    if vexec.get("language_model_only"):
        kw["language_model_only"] = True
    if vexec.get("cudagraph_mode") is not None:
        kw["compilation_config"] = {"cudagraph_mode": vexec["cudagraph_mode"]}
    for extra_k, extra_v in cfg.get("extra_vllm_kwargs", {}).items():
        kw[extra_k] = extra_v
    return kw


def make_vllm_sampling_params(sampler_cfg: dict[str, Any], *, seed: int, ignore_eos: bool = False) -> Any:
    from vllm import SamplingParams

    return SamplingParams(
        temperature=float(sampler_cfg["temperature"]),
        top_p=float(sampler_cfg["top_p"]),
        top_k=int(sampler_cfg["top_k"]),
        min_p=float(sampler_cfg["min_p"]),
        presence_penalty=float(sampler_cfg["presence_penalty"]),
        repetition_penalty=float(sampler_cfg["repetition_penalty"]),
        max_tokens=int(sampler_cfg["max_tokens"]),
        ignore_eos=bool(ignore_eos),
        seed=int(seed),
    )


def _is_valid_completed_run(
    gen_path: Path,
    meta_path: Path,
    *,
    expected_rows: int,
    stage: str,
    arm_name: str,
    model_id: str,
    prompt_ids: list[str],
) -> bool:
    if not common.is_complete_jsonl_any(gen_path, expected_rows):
        return False
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pc.validate_run_meta(meta, stage=stage, arm_name=arm_name)
    except (OSError, ValueError, TypeError):
        return False
    return meta.get("model_id") == model_id and meta.get("prompt_ids") == prompt_ids


def run_nb_generate(
    eval_stage: str,
    model_key: str,
    out_dir: Path,
    runs: list[dict[str, Any]],
    *,
    trim_200: bool | None = None,
    dose_transfer_doc: dict[str, Any],
) -> None:
    require_lock2(f"NoveltyBench {eval_stage} generate")
    configure_runtime_env()

    use_trim_200 = (
        eval_stage == "stage_c" and (2 in pc.CONTINGENCY_STEPS_APPLIED)
        if trim_200 is None
        else bool(trim_200)
    )
    split_key = "confirmatory_eval_trim200" if (eval_stage == "stage_c" and use_trim_200) else "confirmatory_eval"
    eval_items = load_wildchat_slice(split_key)
    prompt_ids = [it["id"] for it in eval_items]
    model_cfg = pc.MODELS[model_key]
    model_id = model_cfg["model_id"]
    layer_indices = tuple(model_cfg["layer_indices"])
    vexec = model_cfg["vllm_execution"]
    exp_family = pc.EVAL_EXP_FAMILIES[eval_stage]
    measurements = dose_transfer_doc.get("measurements", {})

    gen_dir = out_dir / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)

    pending = [
        r
        for r in runs
        if not _is_valid_completed_run(
            gen_dir / f"{r['run']}.jsonl.gz",
            gen_dir / f"{r['run']}.meta.json",
            expected_rows=len(eval_items),
            stage=eval_stage,
            arm_name=r["arm"],
            model_id=model_id,
            prompt_ids=prompt_ids,
        )
    ]
    if not pending:
        print(f"nb_generate_complete stage={eval_stage} model={model_key} runs={len(runs)} pending=0", flush=True)
        return

    rsp_stats_by_arm: dict[str, tuple[float, float]] = {}
    for entry in pending:
        if entry["arm_cfg"].get("mode") == "rsp":
            arm_n = entry["arm"]
            if arm_n not in rsp_stats_by_arm:
                stats = resolve_rsp_embed_stats(model_key, entry["arm_cfg"])
                if stats is None:
                    raise RuntimeError(
                        f"CALIBRATED_DOSES[{model_key!r}][{entry['arm_cfg'].get('rho_key')!r}] missing locked "
                        f"embed_mean/embed_std for RSP arm {arm_n!r}"
                    )
                rsp_stats_by_arm[arm_n] = stats

    import torch
    from vllm import LLM

    model_rev = common.get_hf_model_revision(model_id)
    vllm_kw = build_vllm_kwargs(model_key, max_model_len=4096, enable_prefix_caching=False)
    llm = LLM(**vllm_kw)
    tok = llm.get_tokenizer()
    common.assert_thinking_disabled_in_template(tok, model_key)
    inj = common.VLLMPrefillInjector(llm, layer_indices, pc.LATENT_DIM)
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else (tok.eos_token_id or 0)
    special_ids = set(getattr(tok, "all_special_ids", None) or [])
    if tok.eos_token_id is not None:
        special_ids.add(int(tok.eos_token_id))

    pids_by_idx = {it["idx"]: common.render_prompt_ids(tok, it["prompt"], model_key) for it in eval_items}
    has_rsp = bool(rsp_stats_by_arm)
    splits_by_idx = (
        {it["idx"]: common.split_for_suffix_rsp(pids_by_idx[it["idx"]], tok, model_key) for it in eval_items}
        if has_rsp
        else {}
    )
    total_prompt_tokens = sum(len(pids_by_idx[it["idx"]]) for it in eval_items)

    try:
        for entry in pending:
            t0 = time.monotonic()
            run_name = entry["run"]
            arm_name = entry["arm"]
            seed_idx = int(entry["seed_idx"])
            arm_cfg = pc.lookup_arm(eval_stage, arm_name)
            mode = arm_cfg.get("mode")
            family = arm_cfg.get("family")
            dose = resolve_calibrated_dose(model_key, arm_cfg)

            inj.clear()
            if dose["kind"] == "prefill_rho":
                inj.set_projection(float(dose["rho"]), pc.seed_proj_w(exp_family, seed_idx))

            if family == "opening_two_phase":
                s1_cfg = arm_cfg["stage1_sampler"]
                s2_cfg = arm_cfg["stage2_sampler"]
                s1_reqs = [
                    (
                        f"p{it['idx']:04d}_r{r_idx}",
                        pids_by_idx[it["idx"]],
                        make_vllm_sampling_params(s1_cfg, seed=pc.seed_sampler(exp_family, it["idx"], r_idx, seed_idx)),
                        None,
                        None,
                    )
                    for it in eval_items
                    for r_idx in range(NB_K_ROLLOUTS)
                ]
                s1_outs = common.run_vllm_batch(llm, s1_reqs, inj)
                s2_reqs: list[tuple[str, list[int], Any, np.ndarray | None, tuple[int, np.ndarray] | None]] = []
                for it in eval_items:
                    for r_idx in range(NB_K_ROLLOUTS):
                        rid = f"p{it['idx']:04d}_r{r_idx}"
                        c1 = s1_outs[rid].outputs[0]
                        if c1.finish_reason == "length":
                            s2_seed = pc.seed_sampler_stage2(exp_family, it["idx"], r_idx, seed_idx)
                            s2_reqs.append(
                                (
                                    rid,
                                    pids_by_idx[it["idx"]] + list(c1.token_ids),
                                    make_vllm_sampling_params(s2_cfg, seed=s2_seed),
                                    None,
                                    None,
                                )
                            )
                s2_outs = common.run_vllm_batch(llm, s2_reqs, inj) if s2_reqs else {}
                rows_out: list[dict[str, Any]] = []
                total_gen_toks = 0
                for it in eval_items:
                    gens: list[str] = []
                    token_lens: list[int] = []
                    non_eos_lens: list[int] = []
                    zero_eos: list[bool] = []
                    finish_reasons: list[str] = []
                    for r_idx in range(NB_K_ROLLOUTS):
                        rid = f"p{it['idx']:04d}_r{r_idx}"
                        c1 = s1_outs[rid].outputs[0]
                        tids = list(c1.token_ids)
                        fin = str(c1.finish_reason)
                        if rid in s2_outs:
                            c2 = s2_outs[rid].outputs[0]
                            tids.extend(list(c2.token_ids))
                            fin = str(c2.finish_reason)
                        decoded = tok.decode(tids, skip_special_tokens=True)
                        non_eos = sum(1 for tid in tids if int(tid) not in special_ids)
                        gens.append(decoded)
                        token_lens.append(len(tids))
                        non_eos_lens.append(non_eos)
                        zero_eos.append(non_eos == 0)
                        finish_reasons.append(fin)
                        total_gen_toks += len(tids)
                    rows_out.append(
                        {
                            "idx": it["idx"],
                            "split": it["split"],
                            "id": it["id"],
                            "prompt": it["prompt"],
                            "arm": arm_name,
                            "seed_idx": seed_idx,
                            "generations": gens,
                            "token_lens": token_lens,
                            "non_eos_token_lens": non_eos_lens,
                            "zero_token_eos": zero_eos,
                            "finish_reasons": finish_reasons,
                        }
                    )
                sp_meta: dict[str, Any] = {
                    "continuation": arm_cfg["continuation"],
                    "stage1": s1_cfg,
                    "stage2": s2_cfg,
                }
            else:
                sampler_cfg = arm_cfg["sampler"]
                reqs: list[tuple[str, list[int], Any, np.ndarray | None, tuple[int, np.ndarray] | None]] = []
                for it in eval_items:
                    zm: np.ndarray | None = None
                    rsp_mat: np.ndarray | None = None
                    if mode in common.PERTURBATION_MODES:
                        rng_z = np.random.default_rng(pc.seed_z_vec(exp_family, mode, it["idx"], seed_idx))
                        zm = common.sample_mode_z(mode, NB_K_ROLLOUTS, pc.LATENT_DIM, rng_z)
                    elif mode == "rsp":
                        embed_mu, embed_sd = rsp_stats_by_arm[arm_name]
                        rsp_len = int(dose["L"])
                        alpha = float(dose["alpha"])
                        rng_r = np.random.default_rng(rsp_seed_for_dose(exp_family, dose, it["idx"], seed_idx))
                        eps = rng_r.standard_normal((NB_K_ROLLOUTS, rsp_len, inj.hidden_size)).astype(np.float32)
                        rsp_mat = (embed_mu + alpha * embed_sd * eps).astype(np.float32)

                    if mode == "rsp":
                        pre_ids, post_ids = splits_by_idx[it["idx"]]
                        req_pids = pre_ids + [pad_id] * int(dose["L"]) + post_ids
                        rsp_start = len(pre_ids)
                    else:
                        req_pids = pids_by_idx[it["idx"]]
                        rsp_start = 0

                    for r_idx in range(NB_K_ROLLOUTS):
                        rid = f"p{it['idx']:04d}_r{r_idx}"
                        sp = make_vllm_sampling_params(
                            sampler_cfg, seed=pc.seed_sampler(exp_family, it["idx"], r_idx, seed_idx)
                        )
                        z_r = zm[r_idx] if zm is not None else None
                        rsp_r = (rsp_start, rsp_mat[r_idx]) if rsp_mat is not None else None
                        reqs.append((rid, req_pids, sp, z_r, rsp_r))

                outs = common.run_vllm_batch(llm, reqs, inj)
                rows_out = []
                total_gen_toks = 0
                for it in eval_items:
                    gens = []
                    token_lens = []
                    non_eos_lens = []
                    zero_eos = []
                    finish_reasons = []
                    for r_idx in range(NB_K_ROLLOUTS):
                        comp = outs[f"p{it['idx']:04d}_r{r_idx}"].outputs[0]
                        raw_text = comp.text
                        tids = list(comp.token_ids)
                        non_eos = sum(1 for tid in tids if int(tid) not in special_ids)
                        gens.append(raw_text)
                        tlen = len(tids)
                        token_lens.append(tlen)
                        non_eos_lens.append(non_eos)
                        zero_eos.append(non_eos == 0)
                        finish_reasons.append(str(comp.finish_reason))
                        total_gen_toks += tlen
                    rows_out.append(
                        {
                            "idx": it["idx"],
                            "split": it["split"],
                            "id": it["id"],
                            "prompt": it["prompt"],
                            "arm": arm_name,
                            "seed_idx": seed_idx,
                            "generations": gens,
                            "token_lens": token_lens,
                            "non_eos_token_lens": non_eos_lens,
                            "zero_token_eos": zero_eos,
                            "finish_reasons": finish_reasons,
                        }
                    )
                sp_meta = dict(sampler_cfg)

            for row in rows_out:
                row["contains_think_token"] = common.think_token_flags(row["generations"])
            think_token_generations = sum(sum(row["contains_think_token"]) for row in rows_out)

            if mode is None:
                if inj.rsp_tokens_injected != 0:
                    raise RuntimeError(f"Unexpected RSP injection on unperturbed arm {run_name}: {inj.rsp_tokens_injected}")
                expected_prefill = 0
                prefill_injected = inj.prefill_tokens_injected
                realized_kl0 = 0.0
            elif mode in common.PERTURBATION_MODES:
                if inj.rsp_tokens_injected != 0:
                    raise RuntimeError(f"Unexpected RSP injection on prefill arm {run_name}: {inj.rsp_tokens_injected}")
                expected_prefill = total_prompt_tokens * NB_K_ROLLOUTS * len(layer_indices)
                prefill_injected = inj.prefill_tokens_injected
                dt_key = dose_transfer_key(mode, str(arm_cfg["rho_key"]))
                if dt_key not in measurements:
                    raise RuntimeError(f"Missing dose_transfer measurement for {dt_key!r}")
                realized_kl0 = float(measurements[dt_key]["mean_kl0"])
            elif mode == "rsp":
                if inj.prefill_tokens_injected != 0:
                    raise RuntimeError(
                        f"Expected 0 layer-hook tokens on RSP arm {run_name}, got {inj.prefill_tokens_injected}"
                    )
                expected_prefill = len(eval_items) * NB_K_ROLLOUTS * int(dose["L"])
                prefill_injected = inj.rsp_tokens_injected
                dt_key = dose_transfer_key(mode, str(arm_cfg["rho_key"]))
                if dt_key not in measurements:
                    raise RuntimeError(f"Missing dose_transfer measurement for {dt_key!r}")
                realized_kl0 = float(measurements[dt_key]["mean_kl0"])
            else:
                raise ValueError(f"Unsupported mode {mode!r} in arm {arm_name!r}")

            if inj.decode_tokens_injected != 0:
                raise RuntimeError(f"Decode hook leakage on {run_name}: {inj.decode_tokens_injected}")
            if prefill_injected != expected_prefill:
                raise RuntimeError(
                    f"Prefill token conservation failed on {run_name}: "
                    f"injected={prefill_injected} expected={expected_prefill}"
                )

            gen_path = gen_dir / f"{run_name}.jsonl.gz"
            meta_path = gen_dir / f"{run_name}.meta.json"
            meta = common.build_and_validate_run_meta(
                stage=eval_stage,
                arm_name=arm_name,
                model_id=model_id,
                model_revision=model_rev,
                benchmark="noveltybench",
                prompt_ids=prompt_ids,
                exp_family=exp_family,
                seed_idx=seed_idx,
                dtype="bfloat16",
                enforce_eager=bool(vexec["enforce_eager"]),
                cudagraph_mode=vexec["cudagraph_mode"],
                layer_indices=layer_indices,
                sampling_params=sp_meta,
                prefill_tokens_injected=prefill_injected,
                expected_prefill_tokens=expected_prefill,
                decode_tokens_injected=inj.decode_tokens_injected,
                calibration_dose=dose,
                realized_kl0=realized_kl0,
                extra={
                    "arm": arm_name,
                    "run": run_name,
                    "batch": entry["batch"],
                    "think_token_generations": think_token_generations,
                    "model_key": model_key,
                    "split_key": split_key,
                    "k_rollouts": NB_K_ROLLOUTS,
                    "layer_prefill_tokens_injected": inj.prefill_tokens_injected,
                    "rsp_tokens_injected": inj.rsp_tokens_injected,
                    "inject_events": inj.inject_events,
                    "rsp_events": inj.rsp_events,
                    "decode_steps": inj.decode_steps,
                    "total_gen_tokens": total_gen_toks,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                },
                out_path=None,
            )
            common.write_jsonl_gz_atomic(gen_path, rows_out)
            common.write_json_atomic(meta_path, meta)
            dt = time.monotonic() - t0
            print(
                f"nb_gen stage={eval_stage} model={model_key} run={run_name} toks={total_gen_toks} "
                f"elapsed_s={dt:.1f} tok_s={total_gen_toks / max(dt, 1e-6):.0f} "
                f"prefill_toks={prefill_injected} decode_toks={inj.decode_tokens_injected}",
                flush=True,
            )
    finally:
        inj.close()
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def run_nb_scoring(
    eval_stage: str,
    out_dir: Path,
    runs: list[dict[str, Any]],
    *,
    do_partition: bool,
    do_reward: bool,
    max_pairs: int,
    model_key: str | None = None,
    trim_200: bool | None = None,
) -> None:
    require_lock2(f"NoveltyBench {eval_stage} scoring")
    gen_dir = out_dir / "generations"
    part_dir = out_dir / "partitions"
    score_dir = out_dir / "scores"
    ckpt_path = out_dir / ".skywork_ckpt.jsonl"

    use_trim_200 = (
        eval_stage == "stage_c" and (2 in pc.CONTINGENCY_STEPS_APPLIED)
        if trim_200 is None
        else bool(trim_200)
    )
    split_key = "confirmatory_eval_trim200" if (eval_stage == "stage_c" and use_trim_200) else "confirmatory_eval"
    sp = pc.DISJOINT_SPLITS[split_key]
    prompt_ids = [f"{sp['split']}-{orig_idx}" for orig_idx in range(int(sp["start"]), int(sp["end"]))]
    resolved_model_key = model_key if model_key is not None else ("qwen35_9b" if eval_stage == "stage_b" else None)

    run_files: list[tuple[str, Path]] = []
    for entry in runs:
        gpath = gen_dir / f"{entry['run']}.jsonl.gz"
        mpath = gen_dir / f"{entry['run']}.meta.json"
        if resolved_model_key is not None:
            is_valid = _is_valid_completed_run(
                gpath,
                mpath,
                expected_rows=len(prompt_ids),
                stage=eval_stage,
                arm_name=entry["arm"],
                model_id=pc.MODELS[resolved_model_key]["model_id"],
                prompt_ids=prompt_ids,
            )
        else:
            is_valid = False
            if common.is_complete_jsonl_any(gpath, len(prompt_ids)) and mpath.is_file():
                try:
                    meta = json.loads(mpath.read_text(encoding="utf-8"))
                    pc.validate_run_meta(meta, stage=eval_stage, arm_name=entry["arm"])
                    is_valid = meta.get("prompt_ids") == prompt_ids
                except (OSError, ValueError, TypeError):
                    is_valid = False
        if is_valid:
            run_files.append((entry["run"], gpath))

    if not run_files:
        print(f"nb_scoring_noop stage={eval_stage} reason=no_generation_files", flush=True)
        return

    if do_partition:
        common.partition_runs_deberta(run_files, part_dir, k_rollouts=NB_K_ROLLOUTS)
    if do_reward:
        common.score_runs_skywork(
            run_files,
            part_dir,
            score_dir,
            ckpt_path=ckpt_path,
            backend=pc.SKYWORK_REWARD_BACKEND,
            max_pairs=max_pairs,
        )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage B / Stage C confirmatory NoveltyBench runner (Rev2 Lock #2)."
    )
    parser.add_argument("--eval-stage", required=True, choices=["stage_b", "stage_c"])
    parser.add_argument("--model-key", type=str, default=None)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--batch", type=str, default="all", choices=["B1", "B2", "all"])
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["dose_transfer", "generate", "partition", "reward", "all"],
    )
    parser.add_argument("--max-pairs", type=int, default=0)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    model_key = validate_nb_cli_and_lock2(args)
    trim_200 = args.eval_stage == "stage_c" and (2 in pc.CONTINGENCY_STEPS_APPLIED)
    gaussian_rho55_s3 = args.eval_stage == "stage_b" and (3 in pc.CONTINGENCY_STEPS_APPLIED)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    runs = build_nb_run_schedule(
        args.eval_stage,
        batch=args.batch,
        gaussian_rho55_s3=gaussian_rho55_s3,
        shard_idx=args.shard_idx,
        num_shards=args.num_shards,
    )

    if args.phase == "all":
        for child_phase in ("dose_transfer", "generate", "partition", "reward"):
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--eval-stage",
                args.eval_stage,
                "--out-dir",
                str(args.out_dir),
                "--batch",
                args.batch,
                "--shard-idx",
                str(args.shard_idx),
                "--num-shards",
                str(args.num_shards),
                "--phase",
                child_phase,
                "--max-pairs",
                str(args.max_pairs),
            ]
            if args.model_key is not None:
                cmd += ["--model-key", args.model_key]
            subprocess.check_call(cmd)
        return 0

    dose_doc: dict[str, Any] = {}
    if args.phase in ("dose_transfer", "generate", "all"):
        dose_doc = run_nb_dose_transfer(args.eval_stage, model_key, args.out_dir)

    if args.phase in ("generate", "all"):
        run_nb_generate(
            args.eval_stage,
            model_key,
            args.out_dir,
            runs,
            trim_200=trim_200,
            dose_transfer_doc=dose_doc,
        )

    if args.phase in ("partition", "reward", "all"):
        run_nb_scoring(
            args.eval_stage,
            args.out_dir,
            runs,
            do_partition=args.phase in ("partition", "all"),
            do_reward=args.phase in ("reward", "all"),
            max_pairs=args.max_pairs,
            model_key=model_key,
            trim_200=trim_200,
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
