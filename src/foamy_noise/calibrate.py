from __future__ import annotations

import argparse
import gc
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from foamy_noise import common as cm
    from foamy_noise import protocol_config as pc
except ModuleNotFoundError:
    _parents = Path(__file__).resolve().parents
    if len(_parents) > 3:
        _repo_root = str(_parents[3])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
    try:
        from foamy_noise import common as cm
        from foamy_noise import protocol_config as pc
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import common as cm
        import protocol_config as pc

CAL_K_DRAWS = 8
JENSEN_K_DRAWS = 10
CONST_KL_TARGETS: tuple[tuple[str, float], ...] = (
    ("const_kl15", 0.15),
    ("const_kl35", 0.35),
    ("const_kl55", 0.55),
)
CONST_KL_TOL_NATS = 0.001
GAUSS_KL_TOL_NATS = 0.002
RSP_KL_TOL_NATS = 0.002
MAX_BISECT_STEPS = 20
MAX_BRACKET_RHO = 1024.0
MAX_BRACKET_ALPHA = 256.0
DEFAULT_CAL_MODELS: tuple[str, ...] = (
    "qwen35_9b",
    "qwen25_7b",
    "qwen3_8b",
    "olmo3_7b",
    "nemotron_nano_9b_v2",
    "inkling2_mini",
    "falcon3_mamba_7b",
    "mamba_2p8b_base",
)
VALID_KL0_MODES: tuple[str, ...] = (
    "voronoi",
    "sphere",
    "gaussian",
    "rsp",
    "rsp_uncalibrated_kim",
)
CLASS_RESPONSIVE = "Predicted responsive"
CLASS_NON_RESPONSIVE = "Predicted non-responsive"
CLASS_MIXED = "Mixed / off-diagonal"


def _assert_p_perp_off() -> None:
    if pc.P_PERP_ENABLED is not False:
        raise RuntimeError(f"Calibration requires P_PERP_ENABLED=False, got {pc.P_PERP_ENABLED!r}")


def _sample_std(values: list[float]) -> float:
    if len(values) <= 1:
        return 0.0
    return float(np.std(np.asarray(values, dtype=np.float64), ddof=1))


def load_calibration_items() -> list[dict[str, Any]]:
    _assert_p_perp_off()
    from datasets import load_dataset

    spec = pc.DISJOINT_SPLITS["calibration"]
    split_name = str(spec["split"])
    start = int(spec["start"])
    end = int(spec["end"])
    ds = load_dataset(str(spec["dataset"]), split=split_name)
    items: list[dict[str, Any]] = []
    for idx in range(start, end):
        row = ds[idx]
        items.append(
            {
                "idx": idx,
                "split": split_name,
                "id": f"{split_name}-{idx}",
                "raw_id": str(row.get("id", f"{split_name}-{idx}")),
                "prompt": str(row["prompt"]),
            }
        )
    return items


def load_hf_model_and_tokenizer(model_key: str) -> tuple[Any, Any, str]:
    _assert_p_perp_off()
    if model_key not in pc.MODELS:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(pc.MODELS)}")

    import torch
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    cfg = pc.MODELS[model_key]
    model_id = str(cfg["model_id"])
    trust_remote = bool(cfg.get("trust_remote_code", False))
    hf_cls_name = str(cfg.get("hf_cls", "causal"))
    model_cls = AutoModelForImageTextToText if hf_cls_name == "vlm" else AutoModelForCausalLM
    device_map = "cuda" if torch.cuda.is_available() else "cpu"

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_remote)

    load_kwargs: dict[str, Any] = {
        "dtype": torch.bfloat16,
        "device_map": device_map,
        "trust_remote_code": trust_remote,
    }
    try:
        model = model_cls.from_pretrained(model_id, **load_kwargs)
    except ValueError:
        if hf_cls_name != "vlm":
            raise
        try:
            model = AutoModelForCausalLM.from_pretrained(model_id, **load_kwargs)
        except TypeError:
            fallback_kwargs = dict(load_kwargs)
            fallback_kwargs.pop("dtype", None)
            fallback_kwargs["torch_dtype"] = torch.bfloat16
            model = AutoModelForCausalLM.from_pretrained(model_id, **fallback_kwargs)
    except TypeError:
        fallback_kwargs = dict(load_kwargs)
        fallback_kwargs.pop("dtype", None)
        fallback_kwargs["torch_dtype"] = torch.bfloat16
        try:
            model = model_cls.from_pretrained(model_id, **fallback_kwargs)
        except ValueError:
            if hf_cls_name != "vlm":
                raise
            model = AutoModelForCausalLM.from_pretrained(model_id, **fallback_kwargs)

    model.eval()
    revision = cm.get_hf_model_revision(model_id, model)
    return model, tokenizer, revision


def release_hf_model(model: Any, tokenizer: Any) -> None:
    del model
    del tokenizer
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def get_embed_stats(embed_tokens: Any) -> tuple[float, float]:
    weight = embed_tokens.weight.detach().float()
    return float(weight.mean().item()), float(weight.std().item())


def compute_clean_logprobs(
    model: Any,
    prompt_id_list: list[list[int]],
    device: Any,
) -> list[Any]:
    import torch
    import torch.nn.functional as F

    clean_lps: list[Any] = []
    with torch.inference_mode():
        for pids in prompt_id_list:
            inp = torch.tensor([pids], dtype=torch.long, device=device)
            logits = model(input_ids=inp).logits[0, -1, :].float()
            clean_lps.append(F.log_softmax(logits, dim=-1).cpu())
    return clean_lps


def _add_delta_to_hf_output(output: Any, delta: Any) -> Any:
    hs = output[0] if isinstance(output, tuple) else output
    add_term = delta[:, None, :].to(hs.dtype) if hs.ndim == 3 else delta.to(hs.dtype)
    if isinstance(output, tuple):
        return (hs + add_term,) + output[1:]
    return hs + add_term


def _replace_rsp_in_hf_output(output: Any, rsp_start: int, rsp_tensor: Any) -> Any:
    hs = output[0] if isinstance(output, tuple) else output
    hs_mod = hs.clone()
    rlen = int(rsp_tensor.shape[1])
    hs_mod[:, rsp_start : rsp_start + rlen, :] = rsp_tensor.to(hs_mod.dtype)
    if isinstance(output, tuple):
        return (hs_mod,) + output[1:]
    return hs_mod


def _batch_chunk_size(prompt_len: int, k_draws: int) -> int:
    if prompt_len > 1024:
        return min(k_draws, 2)
    if prompt_len > 512:
        return min(k_draws, 4)
    return k_draws


def _eval_residual_grid(
    model: Any,
    layers: Any,
    layer_indices: tuple[int, ...],
    prompt_id_list: list[list[int]],
    clean_lps: list[Any],
    proj_unit_by_seed: dict[int, dict[int, Any]],
    z_by_seed: dict[int, list[np.ndarray]],
    seed_indices: list[int],
    rho: float,
    device: Any,
    *,
    return_all_draws: bool = False,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    active: dict[int, Any] = {}
    token_counter = [0]

    def make_hook(l_idx: int):
        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            delta = active.get(l_idx)
            if delta is None:
                return output
            hs = output[0] if isinstance(output, tuple) else output
            if hs.ndim == 3:
                token_counter[0] += int(hs.shape[0]) * int(hs.shape[1])
            else:
                token_counter[0] += int(hs.shape[0])
            return _add_delta_to_hf_output(output, delta)

        return _hook

    handles = [layers[l_idx].register_forward_hook(make_hook(l_idx)) for l_idx in layer_indices]
    per_seed_kl: list[float] = []
    per_seed_dh: list[float] = []
    all_kl_draws: list[float] = []
    all_dh_draws: list[float] = []
    inv_ln2 = 1.0 / math.log(2.0)

    try:
        with torch.inference_mode():
            for s_idx in seed_indices:
                proj_s = proj_unit_by_seed[s_idx]
                z_prompts = z_by_seed[s_idx]
                prompt_kls: list[float] = []
                prompt_dhs: list[float] = []
                for p_idx, pids in enumerate(prompt_id_list):
                    z_mat = z_prompts[p_idx]
                    k_draws = int(z_mat.shape[0])
                    lp_0 = clean_lps[p_idx].to(device=device)[None, :]
                    p_0 = lp_0.exp()
                    h_0 = -(p_0 * lp_0).sum(dim=-1) * inv_ln2
                    chunk_sz = _batch_chunk_size(len(pids), k_draws)
                    draw_kls_p: list[float] = []
                    draw_dhs_p: list[float] = []
                    for c0 in range(0, k_draws, chunk_sz):
                        z_chunk = z_mat[c0 : c0 + chunk_sz]
                        b_len = int(z_chunk.shape[0])
                        zt = torch.from_numpy(z_chunk).to(device=device, dtype=torch.float32)
                        for l_idx in layer_indices:
                            active[l_idx] = zt @ (proj_s[l_idx] * float(rho)).T
                        inp = torch.tensor([pids] * b_len, dtype=torch.long, device=device)
                        lp_z = F.log_softmax(model(input_ids=inp).logits[:, -1, :].float(), dim=-1)
                        p_z = lp_z.exp()
                        kl_vals = (p_0 * (lp_0 - lp_z)).sum(dim=-1)
                        h_z = -(p_z * lp_z).sum(dim=-1) * inv_ln2
                        dh_vals = h_z - h_0
                        draw_kls_p.extend(kl_vals.cpu().tolist())
                        draw_dhs_p.extend(dh_vals.cpu().tolist())
                    prompt_kls.append(float(np.mean(draw_kls_p)))
                    prompt_dhs.append(float(np.mean(draw_dhs_p)))
                    if return_all_draws:
                        all_kl_draws.extend(draw_kls_p)
                        all_dh_draws.extend(draw_dhs_p)
                per_seed_kl.append(float(np.mean(prompt_kls)))
                per_seed_dh.append(float(np.mean(prompt_dhs)))
    finally:
        active.clear()
        for handle in handles:
            handle.remove()

    result: dict[str, Any] = {
        "mean_kl_fwd_nats": float(np.mean(per_seed_kl)),
        "std_kl_fwd_nats": _sample_std(per_seed_kl),
        "mean_delta_h0_bits": float(np.mean(per_seed_dh)),
        "std_delta_h0_bits": _sample_std(per_seed_dh),
        "per_seed_kl": [float(v) for v in per_seed_kl],
        "per_seed_delta_h0": [float(v) for v in per_seed_dh],
        "prefill_tokens_injected": int(token_counter[0]),
    }
    if return_all_draws:
        result["all_kl_draws"] = all_kl_draws
        result["all_dh_draws"] = all_dh_draws
    return result


def _eval_rsp_grid(
    model: Any,
    embed_tokens: Any,
    split_prompts: list[tuple[list[int], list[int]]],
    pad_id: int,
    clean_lps: list[Any],
    exp_family: str,
    seed_indices: list[int],
    k_draws: int,
    rsp_len: int,
    alpha: float,
    embed_stats: tuple[float, float],
    hidden_size: int,
    device: Any,
    *,
    prompt_indices: list[int] | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    if prompt_indices is not None and len(prompt_indices) != len(split_prompts):
        raise ValueError(
            f"prompt_indices length {len(prompt_indices)} != split_prompts length {len(split_prompts)}"
        )
    p_indices = [int(i) for i in prompt_indices] if prompt_indices is not None else list(range(len(split_prompts)))

    mu_emb, sigma_emb = embed_stats
    active_state: list[tuple[int, Any] | None] = [None]
    rsp_token_counter = [0]

    def embed_hook(_module: Any, _inputs: Any, output: Any) -> Any:
        entry = active_state[0]
        if entry is None:
            return output
        rsp_start, rsp_tensor = entry
        rsp_token_counter[0] += int(rsp_tensor.shape[0]) * int(rsp_tensor.shape[1])
        return _replace_rsp_in_hf_output(output, rsp_start, rsp_tensor)

    handle = embed_tokens.register_forward_hook(embed_hook)
    per_seed_kl: list[float] = []
    per_seed_dh: list[float] = []
    inv_ln2 = 1.0 / math.log(2.0)

    try:
        with torch.inference_mode():
            if float(alpha) == 0.0:
                prompt_kls: list[float] = []
                prompt_dhs: list[float] = []
                const_rsp = torch.full(
                    (1, rsp_len, hidden_size),
                    float(mu_emb),
                    dtype=torch.float32,
                    device=device,
                )
                for p_idx, (pre_ids, post_ids) in enumerate(split_prompts):
                    rsp_pids = pre_ids + [pad_id] * rsp_len + post_ids
                    active_state[0] = (len(pre_ids), const_rsp)
                    inp = torch.tensor([rsp_pids], dtype=torch.long, device=device)
                    lp_z = F.log_softmax(model(input_ids=inp).logits[:, -1, :].float(), dim=-1)
                    lp_0 = clean_lps[p_idx].to(device=device)[None, :]
                    p_0 = lp_0.exp()
                    p_z = lp_z.exp()
                    kl_val = float((p_0 * (lp_0 - lp_z)).sum(dim=-1).item())
                    h_0 = float((-(p_0 * lp_0).sum(dim=-1) * inv_ln2).item())
                    h_z = float((-(p_z * lp_z).sum(dim=-1) * inv_ln2).item())
                    prompt_kls.append(kl_val)
                    prompt_dhs.append(h_z - h_0)
                mean_kl = float(np.mean(prompt_kls))
                mean_dh = float(np.mean(prompt_dhs))
                per_seed_kl = [mean_kl for _ in seed_indices]
                per_seed_dh = [mean_dh for _ in seed_indices]
            else:
                scale = float(alpha) * float(sigma_emb)
                for s_idx in seed_indices:
                    prompt_kls = []
                    prompt_dhs = []
                    for p_idx, (pre_ids, post_ids) in enumerate(split_prompts):
                        rsp_pids = pre_ids + [pad_id] * rsp_len + post_ids
                        rng_r = np.random.default_rng(pc.seed_rsp(exp_family, rsp_len, p_indices[p_idx], s_idx))
                        eps = rng_r.standard_normal((k_draws, rsp_len, hidden_size)).astype(np.float32)
                        rsp_mat = float(mu_emb) + scale * eps
                        lp_0 = clean_lps[p_idx].to(device=device)[None, :]
                        p_0 = lp_0.exp()
                        h_0 = -(p_0 * lp_0).sum(dim=-1) * inv_ln2
                        chunk_sz = _batch_chunk_size(len(rsp_pids), k_draws)
                        draw_kls_p: list[float] = []
                        draw_dhs_p: list[float] = []
                        for c0 in range(0, k_draws, chunk_sz):
                            chunk_np = rsp_mat[c0 : c0 + chunk_sz]
                            b_len = int(chunk_np.shape[0])
                            rsp_t = torch.from_numpy(chunk_np).to(device=device, dtype=torch.float32)
                            active_state[0] = (len(pre_ids), rsp_t)
                            inp = torch.tensor([rsp_pids] * b_len, dtype=torch.long, device=device)
                            lp_z = F.log_softmax(model(input_ids=inp).logits[:, -1, :].float(), dim=-1)
                            p_z = lp_z.exp()
                            kl_vals = (p_0 * (lp_0 - lp_z)).sum(dim=-1)
                            h_z = -(p_z * lp_z).sum(dim=-1) * inv_ln2
                            dh_vals = h_z - h_0
                            draw_kls_p.extend(kl_vals.cpu().tolist())
                            draw_dhs_p.extend(dh_vals.cpu().tolist())
                        prompt_kls.append(float(np.mean(draw_kls_p)))
                        prompt_dhs.append(float(np.mean(draw_dhs_p)))
                    per_seed_kl.append(float(np.mean(prompt_kls)))
                    per_seed_dh.append(float(np.mean(prompt_dhs)))
    finally:
        active_state[0] = None
        handle.remove()

    return {
        "mean_kl_fwd_nats": float(np.mean(per_seed_kl)),
        "std_kl_fwd_nats": _sample_std(per_seed_kl),
        "mean_delta_h0_bits": float(np.mean(per_seed_dh)),
        "std_delta_h0_bits": _sample_std(per_seed_dh),
        "per_seed_kl": [float(v) for v in per_seed_kl],
        "per_seed_delta_h0": [float(v) for v in per_seed_dh],
        "rsp_tokens_injected": int(rsp_token_counter[0]),
    }


def measure_realized_kl0(
    model: Any,
    tokenizer: Any,
    model_key: str,
    prompt_id_list: list[list[int]],
    *,
    mode: str,
    exp_family: str,
    seed_indices: list[int] | tuple[int, ...],
    k_draws: int = 8,
    rho: float | None = None,
    rsp_alpha: float | None = None,
    rsp_len: int | None = None,
    embed_stats: tuple[float, float] | None = None,
    prompt_indices: list[int] | None = None,
) -> dict[str, Any]:
    _assert_p_perp_off()
    if model_key not in pc.MODELS:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(pc.MODELS)}")
    if mode not in VALID_KL0_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {VALID_KL0_MODES}")
    if not prompt_id_list:
        raise ValueError("measure_realized_kl0 requires a non-empty prompt_id_list")
    if prompt_indices is not None and len(prompt_indices) != len(prompt_id_list):
        raise ValueError(
            f"prompt_indices length {len(prompt_indices)} != prompt_id_list length {len(prompt_id_list)}"
        )
    p_indices = [int(i) for i in prompt_indices] if prompt_indices is not None else list(range(len(prompt_id_list)))
    seeds = [int(s) for s in seed_indices]
    if not seeds:
        raise ValueError("measure_realized_kl0 requires non-empty seed_indices")
    if k_draws < 1:
        raise ValueError(f"measure_realized_kl0 requires k_draws >= 1, got {k_draws}")

    layers, embed_tokens = cm.get_hf_layers_and_embed(model)
    device = next(model.parameters()).device
    hidden_size = int(embed_tokens.weight.shape[1])
    layer_indices = tuple(int(i) for i in pc.MODELS[model_key]["layer_indices"])
    clean_lps = compute_clean_logprobs(model, prompt_id_list, device)

    if mode in cm.PERTURBATION_MODES:
        if rho is None:
            raise ValueError(f"measure_realized_kl0 mode={mode!r} requires numeric rho")
        proj_unit_by_seed = {
            s_idx: cm.make_proj_weights(
                hidden_size,
                layer_indices,
                pc.LATENT_DIM,
                1.0,
                pc.seed_proj_w(exp_family, s_idx),
                device,
            )
            for s_idx in seeds
        }
        z_by_seed = {
            s_idx: [
                cm.sample_mode_z(
                    mode,
                    k_draws,
                    pc.LATENT_DIM,
                    np.random.default_rng(pc.seed_z_vec(exp_family, mode, p_indices[p_idx], s_idx)),
                )
                for p_idx in range(len(prompt_id_list))
            ]
            for s_idx in seeds
        }
        res = _eval_residual_grid(
            model,
            layers,
            layer_indices,
            prompt_id_list,
            clean_lps,
            proj_unit_by_seed,
            z_by_seed,
            seeds,
            float(rho),
            device,
        )
    else:
        effective_len = int(rsp_len) if rsp_len is not None else 20
        if mode == "rsp_uncalibrated_kim":
            effective_alpha = 1.0 if rsp_alpha is None else float(rsp_alpha)
        else:
            if rsp_alpha is None:
                raise ValueError("measure_realized_kl0 mode='rsp' requires numeric rsp_alpha")
            effective_alpha = float(rsp_alpha)
        stats = embed_stats if embed_stats is not None else get_embed_stats(embed_tokens)
        split_prompts = [cm.split_for_suffix_rsp(pids, tokenizer, model_key) for pids in prompt_id_list]
        pad_id = int(tokenizer.eos_token_id or 0)
        res = _eval_rsp_grid(
            model,
            embed_tokens,
            split_prompts,
            pad_id,
            clean_lps,
            exp_family,
            seeds,
            k_draws,
            effective_len,
            effective_alpha,
            stats,
            hidden_size,
            device,
            prompt_indices=p_indices,
        )

    return {
        "mean_kl_fwd_nats": res["mean_kl_fwd_nats"],
        "std_kl_fwd_nats": res["std_kl_fwd_nats"],
        "mean_delta_h0_bits": res["mean_delta_h0_bits"],
        "std_delta_h0_bits": res["std_delta_h0_bits"],
        "per_seed_kl": res["per_seed_kl"],
        "per_seed_delta_h0": res["per_seed_delta_h0"],
        "n_prompts": len(prompt_id_list),
        "n_seeds": len(seeds),
        "k_draws": int(k_draws),
        "mode": mode,
        "exp_family": exp_family,
    }


class _BracketSaturationError(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        best_x: float,
        best_res: dict[str, Any],
        last_x: float,
        last_kl: float,
    ) -> None:
        super().__init__(message)
        self.best_x = float(best_x)
        self.best_res = best_res
        self.last_x = float(last_x)
        self.last_kl = float(last_kl)


def _bisect_scalar(
    eval_fn: Any,
    *,
    target: float,
    tol_nats: float,
    initial_lo: float,
    initial_hi: float,
    max_bracket: float,
    max_steps: int,
    label: str,
) -> dict[str, Any]:
    lo = float(initial_lo)
    hi = float(initial_hi)
    if lo < 0.0:
        lo = 0.0
    if hi <= lo:
        hi = max(0.5, lo * 2.0)

    if lo > 0.0:
        lo_res = eval_fn(lo)
        if lo_res["mean_kl_fwd_nats"] > target:
            hi = lo
            lo = 0.0
            hi_res = lo_res
        else:
            hi_res = eval_fn(hi)
    else:
        hi_res = eval_fn(hi)

    best_x = hi
    best_res = hi_res
    best_err = abs(hi_res["mean_kl_fwd_nats"] - target)

    while hi_res["mean_kl_fwd_nats"] < target:
        lo = hi
        hi = hi * 2.0
        if hi > max_bracket:
            raise _BracketSaturationError(
                f"Bracket doubling exceeded max_bracket={max_bracket} for {label} "
                f"(last KL={hi_res['mean_kl_fwd_nats']:.6f} < target={target:.4f})",
                best_x=best_x,
                best_res=best_res,
                last_x=lo,
                last_kl=float(hi_res["mean_kl_fwd_nats"]),
            )
        hi_res = eval_fn(hi)
        err_hi = abs(hi_res["mean_kl_fwd_nats"] - target)
        if err_hi < best_err:
            best_x, best_res, best_err = hi, hi_res, err_hi
        print(
            f"bisect_bracket label={label} lo={lo:.6f} hi={hi:.6f} kl_hi={hi_res['mean_kl_fwd_nats']:.6f}",
            flush=True,
        )

    steps_run = 0
    for step in range(1, max_steps + 1):
        steps_run = step
        mid = 0.5 * (lo + hi)
        mid_res = eval_fn(mid)
        kl_m = mid_res["mean_kl_fwd_nats"]
        dh_m = mid_res["mean_delta_h0_bits"]
        err_m = abs(kl_m - target)
        print(
            f"bisect_step label={label} step={step:02d} x={mid:.6f} kl={kl_m:.6f} dh0={dh_m:+.4f} err={err_m:.6f}",
            flush=True,
        )
        if err_m < best_err:
            best_x, best_res, best_err = mid, mid_res, err_m
        if err_m < tol_nats:
            break
        if kl_m < target:
            lo = mid
        else:
            hi = mid

    if best_err >= tol_nats:
        raise AssertionError(
            f"Calibration bisection failed tolerance for {label}: "
            f"|KL - target|={best_err:.6f} >= {tol_nats:.6f} (x={best_x:.6f}, kl={best_res['mean_kl_fwd_nats']:.6f})"
        )

    return {
        "x": float(best_x),
        "kl_fwd_nats": float(best_res["mean_kl_fwd_nats"]),
        "std_kl_fwd_nats": float(best_res["std_kl_fwd_nats"]),
        "delta_h0_bits": float(best_res["mean_delta_h0_bits"]),
        "std_delta_h0_bits": float(best_res["std_delta_h0_bits"]),
        "target_kl": float(target),
        "abs_err_nats": float(best_err),
        "steps": int(steps_run),
        "per_seed_kl": list(best_res["per_seed_kl"]),
        "per_seed_delta_h0": list(best_res["per_seed_delta_h0"]),
        "prefill_tokens_injected": int(best_res.get("prefill_tokens_injected", 0)),
    }


def _build_cal_proj_and_z(
    hidden_size: int,
    layer_indices: tuple[int, ...],
    n_prompts: int,
    mode: str,
    seed_indices: list[int],
    k_draws: int,
    device: Any,
) -> tuple[dict[int, dict[int, Any]], dict[int, list[np.ndarray]]]:
    proj_unit = {
        s_idx: cm.make_proj_weights(
            hidden_size,
            layer_indices,
            pc.LATENT_DIM,
            1.0,
            pc.seed_proj_w(pc.CAL_EXP_FAMILY, s_idx),
            device,
        )
        for s_idx in seed_indices
    }
    z_cal = {
        s_idx: [
            cm.sample_mode_z(
                mode,
                k_draws,
                pc.LATENT_DIM,
                np.random.default_rng(pc.seed_z_vec(pc.CAL_EXP_FAMILY, mode, p_idx, s_idx)),
            )
            for p_idx in range(n_prompts)
        ]
        for s_idx in seed_indices
    }
    return proj_unit, z_cal


def bisect_constant_radius(
    model: Any,
    model_key: str,
    prompt_id_list: list[list[int]],
    *,
    clean_lps: list[Any] | None = None,
    targets: tuple[tuple[str, float], ...] = CONST_KL_TARGETS,
    k_cal: int = CAL_K_DRAWS,
    tol_nats: float = CONST_KL_TOL_NATS,
    max_steps: int = MAX_BISECT_STEPS,
) -> dict[str, dict[str, Any]]:
    _assert_p_perp_off()
    layers, embed_tokens = cm.get_hf_layers_and_embed(model)
    device = next(model.parameters()).device
    hidden_size = int(embed_tokens.weight.shape[1])
    layer_indices = tuple(int(i) for i in pc.MODELS[model_key]["layer_indices"])
    lps = clean_lps if clean_lps is not None else compute_clean_logprobs(model, prompt_id_list, device)
    seed_indices = list(range(pc.CAL_N_SEEDS))

    proj_unit, z_cal = _build_cal_proj_and_z(
        hidden_size,
        layer_indices,
        len(prompt_id_list),
        "voronoi",
        seed_indices,
        k_cal,
        device,
    )

    def eval_rho(rho: float) -> dict[str, Any]:
        return _eval_residual_grid(
            model,
            layers,
            layer_indices,
            prompt_id_list,
            lps,
            proj_unit,
            z_cal,
            seed_indices,
            rho,
            device,
        )

    out: dict[str, dict[str, Any]] = {}
    prev_rho = 0.0
    for key, target in sorted(targets, key=lambda kv: kv[1]):
        init_lo = prev_rho
        init_hi = max(0.5, prev_rho * 2.0) if prev_rho > 0.0 else 0.5
        res = _bisect_scalar(
            eval_rho,
            target=float(target),
            tol_nats=float(tol_nats),
            initial_lo=init_lo,
            initial_hi=init_hi,
            max_bracket=MAX_BRACKET_RHO,
            max_steps=max_steps,
            label=f"{model_key}:{key}",
        )
        prev_rho = res["x"]
        out[key] = {
            "rho": round(res["x"], 6),
            "kl_fwd_nats": round(res["kl_fwd_nats"], 6),
            "std_kl_fwd_nats": round(res["std_kl_fwd_nats"], 6),
            "delta_h0_bits": round(res["delta_h0_bits"], 6),
            "std_delta_h0_bits": round(res["std_delta_h0_bits"], 6),
            "target_kl": res["target_kl"],
            "abs_err_nats": round(res["abs_err_nats"], 6),
            "steps": res["steps"],
            "per_seed_kl": [round(v, 6) for v in res["per_seed_kl"]],
            "per_seed_delta_h0": [round(v, 6) for v in res["per_seed_delta_h0"]],
            "prefill_tokens_injected": res["prefill_tokens_injected"],
        }
    return out


def bisect_gaussian_kl55(
    model: Any,
    model_key: str,
    prompt_id_list: list[list[int]],
    *,
    clean_lps: list[Any] | None = None,
    target_kl: float = 0.55,
    k_cal: int = CAL_K_DRAWS,
    tol_nats: float = GAUSS_KL_TOL_NATS,
    max_steps: int = MAX_BISECT_STEPS,
    initial_hi: float = 1.0,
) -> dict[str, Any]:
    _assert_p_perp_off()
    layers, embed_tokens = cm.get_hf_layers_and_embed(model)
    device = next(model.parameters()).device
    hidden_size = int(embed_tokens.weight.shape[1])
    layer_indices = tuple(int(i) for i in pc.MODELS[model_key]["layer_indices"])
    lps = clean_lps if clean_lps is not None else compute_clean_logprobs(model, prompt_id_list, device)
    seed_indices = list(range(pc.CAL_N_SEEDS))

    proj_unit, z_cal = _build_cal_proj_and_z(
        hidden_size,
        layer_indices,
        len(prompt_id_list),
        "gaussian",
        seed_indices,
        k_cal,
        device,
    )

    def eval_rho(rho: float) -> dict[str, Any]:
        return _eval_residual_grid(
            model,
            layers,
            layer_indices,
            prompt_id_list,
            lps,
            proj_unit,
            z_cal,
            seed_indices,
            rho,
            device,
        )

    res = _bisect_scalar(
        eval_rho,
        target=float(target_kl),
        tol_nats=float(tol_nats),
        initial_lo=0.0,
        initial_hi=float(initial_hi),
        max_bracket=MAX_BRACKET_RHO,
        max_steps=max_steps,
        label=f"{model_key}:gauss_kl55",
    )
    return {
        "rho": round(res["x"], 6),
        "kl_fwd_nats": round(res["kl_fwd_nats"], 6),
        "std_kl_fwd_nats": round(res["std_kl_fwd_nats"], 6),
        "delta_h0_bits": round(res["delta_h0_bits"], 6),
        "std_delta_h0_bits": round(res["std_delta_h0_bits"], 6),
        "target_kl": res["target_kl"],
        "abs_err_nats": round(res["abs_err_nats"], 6),
        "steps": res["steps"],
        "per_seed_kl": [round(v, 6) for v in res["per_seed_kl"]],
        "per_seed_delta_h0": [round(v, 6) for v in res["per_seed_delta_h0"]],
    }


def bisect_rsp_suffix(
    model: Any,
    tokenizer: Any,
    model_key: str,
    prompt_id_list: list[list[int]],
    *,
    target_kl: float,
    requested_L: int = 20,
    clean_lps: list[Any] | None = None,
    embed_stats: tuple[float, float] | None = None,
    k_cal: int = CAL_K_DRAWS,
    tol_nats: float = RSP_KL_TOL_NATS,
    max_steps: int = MAX_BISECT_STEPS,
) -> dict[str, Any]:
    _assert_p_perp_off()
    _, embed_tokens = cm.get_hf_layers_and_embed(model)
    device = next(model.parameters()).device
    hidden_size = int(embed_tokens.weight.shape[1])
    mu_emb, sigma_emb = embed_stats if embed_stats is not None else get_embed_stats(embed_tokens)
    lps = clean_lps if clean_lps is not None else compute_clean_logprobs(model, prompt_id_list, device)
    split_prompts = [cm.split_for_suffix_rsp(pids, tokenizer, model_key) for pids in prompt_id_list]
    pad_id = int(tokenizer.eos_token_id or 0)
    seed_indices = list(range(pc.CAL_N_SEEDS))

    def eval_alpha_at_len(rlen: int, alpha: float) -> dict[str, Any]:
        return _eval_rsp_grid(
            model,
            embed_tokens,
            split_prompts,
            pad_id,
            lps,
            pc.CAL_EXP_FAMILY,
            seed_indices,
            k_cal,
            rlen,
            alpha,
            (mu_emb, sigma_emb),
            hidden_size,
            device,
        )

    floor_res = eval_alpha_at_len(int(requested_L), 0.0)
    alpha0_kl_floor = float(floor_res["mean_kl_fwd_nats"])
    active_L = int(requested_L)
    active_floor_kl = alpha0_kl_floor
    active_floor_res = floor_res
    floor_trace: list[dict[str, Any]] = [{"L": int(requested_L), "alpha0_kl_nats": round(alpha0_kl_floor, 6)}]

    if alpha0_kl_floor > float(target_kl):
        print(
            f"rsp_alpha0_floor_exceeded model={model_key} requested_L={requested_L} "
            f"alpha0_kl={alpha0_kl_floor:.6f} target={target_kl:.4f}",
            flush=True,
        )
        found_L: int | None = None
        for cand_L in range(int(requested_L) - 1, 0, -1):
            cand_res = eval_alpha_at_len(cand_L, 0.0)
            cand_kl = float(cand_res["mean_kl_fwd_nats"])
            floor_trace.append({"L": cand_L, "alpha0_kl_nats": round(cand_kl, 6)})
            print(
                f"rsp_step_down model={model_key} L={cand_L} alpha0_kl={cand_kl:.6f} target={target_kl:.4f}",
                flush=True,
            )
            if cand_kl <= float(target_kl):
                found_L = cand_L
                active_floor_kl = cand_kl
                active_floor_res = cand_res
                break
        if found_L is None:
            raise RuntimeError(
                f"Suffix RSP alpha=0 KL floor exceeds target={target_kl:.4f} even at L=1 for {model_key} "
                f"(requested_L={requested_L} floor={alpha0_kl_floor:.6f}, L=1 floor={floor_trace[-1]['alpha0_kl_nats']:.6f})"
            )
        active_L = found_L

    if abs(active_floor_kl - float(target_kl)) < float(tol_nats):
        return {
            "alpha": 0.0,
            "L": int(active_L),
            "requested_L": int(requested_L),
            "alpha0_kl_floor": round(alpha0_kl_floor, 6),
            "alpha0_kl_at_active_L": round(active_floor_kl, 6),
            "floor_trace": floor_trace,
            "kl_fwd_nats": round(float(active_floor_res["mean_kl_fwd_nats"]), 6),
            "std_kl_fwd_nats": round(float(active_floor_res["std_kl_fwd_nats"]), 6),
            "delta_h0_bits": round(float(active_floor_res["mean_delta_h0_bits"]), 6),
            "std_delta_h0_bits": round(float(active_floor_res["std_delta_h0_bits"]), 6),
            "target_kl": float(target_kl),
            "abs_err_nats": round(abs(active_floor_kl - float(target_kl)), 6),
            "embed_mean": round(mu_emb, 8),
            "embed_std": round(sigma_emb, 8),
            "steps": 0,
            "per_seed_kl": [round(v, 6) for v in active_floor_res["per_seed_kl"]],
            "per_seed_delta_h0": [round(v, 6) for v in active_floor_res["per_seed_delta_h0"]],
        }

    try:
        res = _bisect_scalar(
            lambda alpha: eval_alpha_at_len(active_L, alpha),
            target=float(target_kl),
            tol_nats=float(tol_nats),
            initial_lo=0.0,
            initial_hi=1.0,
            max_bracket=MAX_BRACKET_ALPHA,
            max_steps=max_steps,
            label=f"{model_key}:rsp_kl{int(round(target_kl * 100))}_L{active_L}",
        )
    except _BracketSaturationError as sat:
        sweep_kl = float(sat.best_res["mean_kl_fwd_nats"])
        err_floor = abs(active_floor_kl - float(target_kl))
        err_sweep = abs(sweep_kl - float(target_kl))
        if err_floor <= err_sweep:
            chosen_alpha = 0.0
            chosen_res = active_floor_res
            chosen_kl = active_floor_kl
            chosen_err = err_floor
        else:
            chosen_alpha = float(sat.best_x)
            chosen_res = sat.best_res
            chosen_kl = sweep_kl
            chosen_err = err_sweep
        next_L_alpha0_kl: float | None = None
        if active_L < int(requested_L):
            for entry in floor_trace:
                if int(entry["L"]) == active_L + 1:
                    next_L_alpha0_kl = float(entry["alpha0_kl_nats"])
                    break
        print(
            f"rsp_saturated model={model_key} L={active_L} chosen_alpha={chosen_alpha:.6f} "
            f"kl={chosen_kl:.6f} target={target_kl:.4f} sweep_best_x={sat.best_x:.6f} "
            f"sweep_best_kl={sweep_kl:.6f} last_kl={sat.last_kl:.6f}",
            flush=True,
        )
        return {
            "alpha": round(chosen_alpha, 6),
            "L": int(active_L),
            "requested_L": int(requested_L),
            "alpha0_kl_floor": round(alpha0_kl_floor, 6),
            "alpha0_kl_at_active_L": round(active_floor_kl, 6),
            "floor_trace": floor_trace,
            "kl_fwd_nats": round(float(chosen_kl), 6),
            "std_kl_fwd_nats": round(float(chosen_res["std_kl_fwd_nats"]), 6),
            "delta_h0_bits": round(float(chosen_res["mean_delta_h0_bits"]), 6),
            "std_delta_h0_bits": round(float(chosen_res["std_delta_h0_bits"]), 6),
            "target_kl": float(target_kl),
            "abs_err_nats": round(float(chosen_err), 6),
            "embed_mean": round(mu_emb, 8),
            "embed_std": round(sigma_emb, 8),
            "steps": 0,
            "per_seed_kl": [round(v, 6) for v in chosen_res["per_seed_kl"]],
            "per_seed_delta_h0": [round(v, 6) for v in chosen_res["per_seed_delta_h0"]],
            "saturated": True,
            "saturation_reason": "rmsnorm_ceiling_below_target",
            "next_L_alpha0_kl_nats": next_L_alpha0_kl,
            "sweep_best_alpha": round(float(sat.best_x), 6),
            "sweep_best_kl_nats": round(float(sweep_kl), 6),
            "sweep_last_kl_nats": round(float(sat.last_kl), 6),
        }
    return {
        "alpha": round(res["x"], 6),
        "L": int(active_L),
        "requested_L": int(requested_L),
        "alpha0_kl_floor": round(alpha0_kl_floor, 6),
        "alpha0_kl_at_active_L": round(active_floor_kl, 6),
        "floor_trace": floor_trace,
        "kl_fwd_nats": round(res["kl_fwd_nats"], 6),
        "std_kl_fwd_nats": round(res["std_kl_fwd_nats"], 6),
        "delta_h0_bits": round(res["delta_h0_bits"], 6),
        "std_delta_h0_bits": round(res["std_delta_h0_bits"], 6),
        "target_kl": res["target_kl"],
        "abs_err_nats": round(res["abs_err_nats"], 6),
        "embed_mean": round(mu_emb, 8),
        "embed_std": round(sigma_emb, 8),
        "steps": res["steps"],
        "per_seed_kl": [round(v, 6) for v in res["per_seed_kl"]],
        "per_seed_delta_h0": [round(v, 6) for v in res["per_seed_delta_h0"]],
    }


def _summarize_jensen_condition(eval_res: dict[str, Any], z_by_seed: dict[int, list[np.ndarray]], rho: float) -> dict[str, Any]:
    kls = np.asarray(eval_res["all_kl_draws"], dtype=np.float64)
    z_norm_sq = np.concatenate(
        [
            np.sum(np.asarray(z_mat, dtype=np.float64) ** 2, axis=-1)
            for z_list in z_by_seed.values()
            for z_mat in z_list
        ]
    )
    return {
        "rho": round(float(rho), 6),
        "n_draws_total": int(kls.size),
        "mean_kl_fwd_nats": round(float(eval_res["mean_kl_fwd_nats"]), 6),
        "std_kl_fwd_nats": round(float(eval_res["std_kl_fwd_nats"]), 6),
        "median_kl_fwd_nats": round(float(np.median(kls)), 6),
        "p95_kl_fwd_nats": round(float(np.percentile(kls, 95)), 6),
        "max_kl_fwd_nats": round(float(np.max(kls)), 6),
        "mean_delta_h0_bits": round(float(eval_res["mean_delta_h0_bits"]), 6),
        "per_seed_kl": [round(v, 6) for v in eval_res["per_seed_kl"]],
        "z_norm_sq_mean": round(float(np.mean(z_norm_sq)), 6),
        "z_norm_sq_std": round(float(np.std(z_norm_sq, ddof=1)), 6) if z_norm_sq.size > 1 else 0.0,
        "z_norm_sq_median": round(float(np.median(z_norm_sq)), 6),
        "z_norm_sq_p95": round(float(np.percentile(z_norm_sq, 95)), 6),
        "z_norm_sq_min": round(float(np.min(z_norm_sq)), 6),
        "z_norm_sq_max": round(float(np.max(z_norm_sq)), 6),
    }


def run_jensen_audit(
    model: Any,
    model_key: str,
    prompt_id_list: list[list[int]],
    *,
    rho_const_kl55: float,
    rho_gauss_kl55: float,
    clean_lps: list[Any] | None = None,
    k_audit: int = JENSEN_K_DRAWS,
) -> dict[str, Any]:
    _assert_p_perp_off()
    layers, embed_tokens = cm.get_hf_layers_and_embed(model)
    device = next(model.parameters()).device
    hidden_size = int(embed_tokens.weight.shape[1])
    layer_indices = tuple(int(i) for i in pc.MODELS[model_key]["layer_indices"])
    lps = clean_lps if clean_lps is not None else compute_clean_logprobs(model, prompt_id_list, device)
    seed_indices = list(range(pc.CAL_N_SEEDS))

    proj_unit, z_voronoi = _build_cal_proj_and_z(
        hidden_size,
        layer_indices,
        len(prompt_id_list),
        "voronoi",
        seed_indices,
        k_audit,
        device,
    )
    z_gaussian = {
        s_idx: [
            cm.sample_mode_z(
                "gaussian",
                k_audit,
                pc.LATENT_DIM,
                np.random.default_rng(pc.seed_z_vec(pc.CAL_EXP_FAMILY, "gaussian", p_idx, s_idx)),
            )
            for p_idx in range(len(prompt_id_list))
        ]
        for s_idx in seed_indices
    }

    res_const = _eval_residual_grid(
        model,
        layers,
        layer_indices,
        prompt_id_list,
        lps,
        proj_unit,
        z_voronoi,
        seed_indices,
        float(rho_const_kl55),
        device,
        return_all_draws=True,
    )
    res_gauss_rho55 = _eval_residual_grid(
        model,
        layers,
        layer_indices,
        prompt_id_list,
        lps,
        proj_unit,
        z_gaussian,
        seed_indices,
        float(rho_const_kl55),
        device,
        return_all_draws=True,
    )
    res_gauss_cal55 = _eval_residual_grid(
        model,
        layers,
        layer_indices,
        prompt_id_list,
        lps,
        proj_unit,
        z_gaussian,
        seed_indices,
        float(rho_gauss_kl55),
        device,
        return_all_draws=True,
    )

    c_summary = _summarize_jensen_condition(res_const, z_voronoi, rho_const_kl55)
    g55_summary = _summarize_jensen_condition(res_gauss_rho55, z_gaussian, rho_const_kl55)
    gcal_summary = _summarize_jensen_condition(res_gauss_cal55, z_gaussian, rho_gauss_kl55)

    overshoot = g55_summary["mean_kl_fwd_nats"] - c_summary["mean_kl_fwd_nats"]
    ratio = (
        g55_summary["mean_kl_fwd_nats"] / c_summary["mean_kl_fwd_nats"]
        if c_summary["mean_kl_fwd_nats"] > 0.0
        else float("nan")
    )
    return {
        "model_key": model_key,
        "cal_split": "wildchat[0:32]",
        "n_prompts": len(prompt_id_list),
        "n_seeds": len(seed_indices),
        "k_audit": int(k_audit),
        "const_kl55": c_summary,
        "gaussian_rho55": g55_summary,
        "gaussian_cal_kl55": gcal_summary,
        "gaussian_rho55_overshoot_nats": round(float(overshoot), 6),
        "gaussian_rho55_overshoot_ratio": round(float(ratio), 6) if math.isfinite(ratio) else None,
    }


def compute_kl_elasticity(kl_35: float, kl_55: float, rho_35: float, rho_55: float) -> float:
    if kl_35 <= 0.0 or kl_55 <= 0.0 or rho_35 <= 0.0 or rho_55 <= 0.0:
        raise ValueError(
            f"KL elasticity requires positive values, got kl_35={kl_35}, kl_55={kl_55}, rho_35={rho_35}, rho_55={rho_55}"
        )
    if rho_55 == rho_35:
        raise ValueError(f"KL elasticity is undefined when rho_55 == rho_35 ({rho_35})")
    return float(math.log(kl_55 / kl_35) / math.log(rho_55 / rho_35))


def classify_calibration_signature(delta_h0_35: float, beta_35_55: float) -> str:
    if delta_h0_35 > 0.05 and beta_35_55 > 3.2:
        return CLASS_RESPONSIVE
    if delta_h0_35 <= 0.0 and beta_35_55 <= 2.8:
        return CLASS_NON_RESPONSIVE
    return CLASS_MIXED


def _extract_classification(entry: Any) -> str | None:
    if isinstance(entry, str):
        return entry
    if isinstance(entry, dict):
        if isinstance(entry.get("classification"), str):
            return entry["classification"]
        diag = entry.get("diagnostic")
        if isinstance(diag, dict) and isinstance(diag.get("classification"), str):
            return diag["classification"]
    return None


def check_self_reproduction_gate(cal_results: dict[str, Any]) -> dict[str, Any]:
    q35_class = _extract_classification(cal_results.get("qwen35_9b"))
    q25_class = _extract_classification(cal_results.get("qwen25_7b"))
    q35_ok = q35_class == CLASS_RESPONSIVE
    q25_ok = q25_class == CLASS_NON_RESPONSIVE
    passed = bool(q35_ok and q25_ok)
    return {
        "passed": passed,
        "qwen35_9b_class": q35_class,
        "qwen35_9b_expected": CLASS_RESPONSIVE,
        "qwen35_9b_passed": q35_ok,
        "qwen25_7b_class": q25_class,
        "qwen25_7b_expected": CLASS_NON_RESPONSIVE,
        "qwen25_7b_passed": q25_ok,
        "stage_c_predictions_status": "confirmatory_active" if passed else "descriptive_only_gate_failed",
    }


def _model_cal_plan(model_key: str) -> dict[str, Any]:
    if model_key == "qwen35_9b":
        return {
            "const_targets": CONST_KL_TARGETS,
            "gauss_kl55": True,
            "rsp_specs": (
                ("rsp_kl15_L20", 0.15, 20),
                ("rsp_kl35_L20", 0.35, 20),
                ("rsp_kl15_L3", 0.15, 3),
            ),
            "jensen_audit": True,
            "diagnostic": True,
        }
    if model_key == "falcon3_mamba_7b":
        return {
            "const_targets": (("const_kl15", 0.15),),
            "gauss_kl55": False,
            "rsp_specs": (("rsp_kl15_L20", 0.15, 20),),
            "jensen_audit": False,
            "diagnostic": False,
        }
    if model_key == "mamba_2p8b_base":
        return {
            "const_targets": (("const_kl15", 0.15),),
            "gauss_kl55": False,
            "rsp_specs": (),
            "jensen_audit": False,
            "diagnostic": False,
        }
    return {
        "const_targets": CONST_KL_TARGETS,
        "gauss_kl55": False,
        "rsp_specs": (("rsp_kl15_L20", 0.15, 20),),
        "jensen_audit": False,
        "diagnostic": True,
    }


def _extract_locked_doses(model_key: str, cal_obj: dict[str, Any]) -> dict[str, Any]:
    doses: dict[str, Any] = {}
    for key in ("const_kl15", "const_kl35", "const_kl55", "gauss_kl55"):
        if key in cal_obj:
            entry = cal_obj[key]
            doses[key] = {
                "rho": entry["rho"],
                "kl_fwd_nats": entry["kl_fwd_nats"],
                "delta_h0_bits": entry["delta_h0_bits"],
            }
    for key in ("rsp_kl15_L20", "rsp_kl35_L20", "rsp_kl15_L3"):
        if key in cal_obj:
            entry = cal_obj[key]
            rsp_entry: dict[str, Any] = {
                "alpha": entry["alpha"],
                "L": entry["L"],
                "requested_L": entry["requested_L"],
                "kl_fwd_nats": entry["kl_fwd_nats"],
                "embed_mean": entry["embed_mean"],
                "embed_std": entry["embed_std"],
            }
            if entry.get("saturated"):
                rsp_entry["saturated"] = True
                rsp_entry["saturation_reason"] = entry.get("saturation_reason")
                rsp_entry["next_L_alpha0_kl_nats"] = entry.get("next_L_alpha0_kl_nats")
            doses[key] = rsp_entry
            if model_key == "qwen35_9b" and key == "rsp_kl35_L20":
                doses["rsp_kl35"] = dict(rsp_entry)
    return doses


def calibrate_model(
    model_key: str,
    cal_items: list[dict[str, Any]],
    out_dir: Path,
    *,
    force: bool = False,
    allow_inkling_fail: bool = True,
) -> dict[str, Any]:
    _assert_p_perp_off()
    if model_key not in pc.MODELS:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(pc.MODELS)}")

    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_path = out_dir / f"cal_{model_key}.json"
    meta_path = out_dir / f"cal_{model_key}.meta.json"
    partial_path = out_dir / f".cal_partial_{model_key}.json"
    if cal_path.is_file() and meta_path.is_file() and not force:
        cached = json.loads(cal_path.read_text(encoding="utf-8"))
        if cached.get("status") == "ok":
            print(f"cal_reuse model={model_key} path={cal_path}", flush=True)
            return cached

    t0 = time.monotonic()
    cfg = pc.MODELS[model_key]
    plan = _model_cal_plan(model_key)
    prompt_ids = [it["id"] for it in cal_items]
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])

    try:
        model, tokenizer, model_rev = load_hf_model_and_tokenizer(model_key)
    except Exception as exc:
        if model_key == "inkling2_mini" and allow_inkling_fail:
            failed = {
                "model_key": model_key,
                "model_id": cfg["model_id"],
                "status": "load_failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            cm.build_and_validate_run_meta(
                stage="cal",
                arm_name=None,
                model_id=cfg["model_id"],
                model_revision="unknown",
                benchmark="noveltybench",
                prompt_ids=prompt_ids,
                exp_family=pc.CAL_EXP_FAMILY,
                seed_idx=0,
                dtype="bfloat16",
                enforce_eager=True,
                cudagraph_mode=None,
                layer_indices=layer_indices,
                sampling_params={
                    "kind": "hf_calibration_forward_pass",
                    "k_draws": CAL_K_DRAWS,
                    "n_seeds": pc.CAL_N_SEEDS,
                },
                prefill_tokens_injected=0,
                expected_prefill_tokens=0,
                decode_tokens_injected=0,
                calibration_dose={"kind": "none"},
                realized_kl0=0.0,
                extra={
                    "model_key": model_key,
                    "status": "load_failed",
                    "error_type": type(exc).__name__,
                    "elapsed_s": failed["elapsed_s"],
                },
                out_path=meta_path,
            )
            cm.write_json_atomic(cal_path, failed)
            print(f"cal_load_failed model={model_key} err={type(exc).__name__}:{exc}", flush=True)
            return failed
        raise

    try:
        _, embed_tokens = cm.get_hf_layers_and_embed(model)
        device = next(model.parameters()).device
        embed_stats = get_embed_stats(embed_tokens)
        prompt_id_list = [cm.render_prompt_ids(tokenizer, it["prompt"], model_key) for it in cal_items]
        clean_lps = compute_clean_logprobs(model, prompt_id_list, device)
        total_prompt_tokens = sum(len(pids) for pids in prompt_id_list)

        const_res: dict[str, dict[str, Any]] | None = None
        if partial_path.is_file() and not force:
            try:
                partial_doc = json.loads(partial_path.read_text(encoding="utf-8"))
                cached_const = partial_doc.get("const_res")
                if (
                    isinstance(cached_const, dict)
                    and partial_doc.get("model_key") == model_key
                    and partial_doc.get("model_id") == cfg["model_id"]
                    and partial_doc.get("prompt_ids") == prompt_ids
                    and partial_doc.get("layer_indices") == list(layer_indices)
                    and all(k in cached_const for k, _ in plan["const_targets"])
                ):
                    const_res = cached_const
                    print(f"cal_partial_reuse model={model_key} path={partial_path}", flush=True)
            except (OSError, ValueError):
                const_res = None

        if const_res is None:
            const_res = bisect_constant_radius(
                model,
                model_key,
                prompt_id_list,
                clean_lps=clean_lps,
                targets=plan["const_targets"],
                k_cal=CAL_K_DRAWS,
            )
            cm.write_json_atomic(
                partial_path,
                {
                    "model_key": model_key,
                    "model_id": cfg["model_id"],
                    "model_revision": model_rev,
                    "prompt_ids": prompt_ids,
                    "layer_indices": list(layer_indices),
                    "const_res": const_res,
                },
            )

        record: dict[str, Any] = {
            "model_key": model_key,
            "model_id": cfg["model_id"],
            "model_revision": model_rev,
            "status": "ok",
            "cal_split": "wildchat[0:32]",
            "prompt_ids": prompt_ids,
            "exp_family": pc.CAL_EXP_FAMILY,
            "n_seeds": pc.CAL_N_SEEDS,
            "k_cal": CAL_K_DRAWS,
            "layer_indices": list(layer_indices),
            "p_perp": pc.P_PERP_ENABLED,
            "embed_mean": round(embed_stats[0], 8),
            "embed_std": round(embed_stats[1], 8),
        }
        record.update(const_res)

        if plan["gauss_kl55"]:
            init_hi = float(const_res["const_kl55"]["rho"]) * 1.25
            record["gauss_kl55"] = bisect_gaussian_kl55(
                model,
                model_key,
                prompt_id_list,
                clean_lps=clean_lps,
                target_kl=0.55,
                k_cal=CAL_K_DRAWS,
                initial_hi=init_hi,
            )

        for rsp_key, target_kl, req_L in plan["rsp_specs"]:
            record[rsp_key] = bisect_rsp_suffix(
                model,
                tokenizer,
                model_key,
                prompt_id_list,
                target_kl=target_kl,
                requested_L=req_L,
                clean_lps=clean_lps,
                embed_stats=embed_stats,
                k_cal=CAL_K_DRAWS,
            )

        if plan["jensen_audit"]:
            record["jensen_audit"] = run_jensen_audit(
                model,
                model_key,
                prompt_id_list,
                rho_const_kl55=float(record["const_kl55"]["rho"]),
                rho_gauss_kl55=float(record["gauss_kl55"]["rho"]),
                clean_lps=clean_lps,
                k_audit=JENSEN_K_DRAWS,
            )

        if plan["diagnostic"]:
            c35 = record["const_kl35"]
            c55 = record["const_kl55"]
            beta = compute_kl_elasticity(
                float(c35["kl_fwd_nats"]),
                float(c55["kl_fwd_nats"]),
                float(c35["rho"]),
                float(c55["rho"]),
            )
            delta_h0_35 = float(c35["delta_h0_bits"])
            record["diagnostic"] = {
                "delta_h0_35_bits": round(delta_h0_35, 6),
                "beta_35_55": round(beta, 6),
                "classification": classify_calibration_signature(delta_h0_35, beta),
            }

        primary_const = record.get("const_kl35", record["const_kl15"])
        expected_prefill_tokens = total_prompt_tokens * len(layer_indices) * CAL_K_DRAWS * pc.CAL_N_SEEDS
        injected_prefill_tokens = int(primary_const["prefill_tokens_injected"])
        record["elapsed_s"] = round(time.monotonic() - t0, 2)

        cm.build_and_validate_run_meta(
            stage="cal",
            arm_name=None,
            model_id=cfg["model_id"],
            model_revision=model_rev,
            benchmark="noveltybench",
            prompt_ids=prompt_ids,
            exp_family=pc.CAL_EXP_FAMILY,
            seed_idx=0,
            dtype="bfloat16",
            enforce_eager=True,
            cudagraph_mode=None,
            layer_indices=layer_indices,
            sampling_params={
                "kind": "hf_calibration_forward_pass",
                "k_draws": CAL_K_DRAWS,
                "n_seeds": pc.CAL_N_SEEDS,
            },
            prefill_tokens_injected=injected_prefill_tokens,
            expected_prefill_tokens=expected_prefill_tokens,
            decode_tokens_injected=0,
            calibration_dose={"kind": "prefill_rho", "rho": float(primary_const["rho"])},
            realized_kl0=float(primary_const["kl_fwd_nats"]),
            extra={
                "model_key": model_key,
                "seed_indices": list(range(pc.CAL_N_SEEDS)),
                "cal_split": "wildchat[0:32]",
                "elapsed_s": record["elapsed_s"],
            },
            out_path=meta_path,
        )
        cm.write_json_atomic(cal_path, record)
        if partial_path.exists():
            partial_path.unlink()
        print(f"cal_done model={model_key} elapsed_s={record['elapsed_s']}", flush=True)
        return record
    finally:
        release_hf_model(model, tokenizer)


def run_calibration_suite(
    out_dir: Path,
    model_keys: list[str] | tuple[str, ...] = DEFAULT_CAL_MODELS,
    *,
    force: bool = False,
    allow_inkling_fail: bool = True,
    summary_path: Path | None = None,
) -> dict[str, Any]:
    _assert_p_perp_off()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_items = load_calibration_items()
    use_per_model_subdirs = out_dir.name.endswith("_runs")

    cal_results: dict[str, Any] = {}
    calibrated_doses: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    jensen_audit: dict[str, Any] | None = None

    for mkey in model_keys:
        model_out_dir = out_dir / f"cal_{mkey}" if use_per_model_subdirs else out_dir
        res = calibrate_model(
            mkey,
            cal_items,
            model_out_dir,
            force=force,
            allow_inkling_fail=allow_inkling_fail,
        )
        cal_results[mkey] = res
        if res.get("status") == "ok":
            calibrated_doses[mkey] = _extract_locked_doses(mkey, res)
            if "diagnostic" in res:
                diagnostics[mkey] = res["diagnostic"]
            if "jensen_audit" in res:
                jensen_audit = res["jensen_audit"]

    gate = check_self_reproduction_gate(cal_results)
    summary = {
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_config_sha256": pc.protocol_config_sha256(),
        "cal_split": "wildchat[0:32]",
        "prompt_ids": [it["id"] for it in cal_items],
        "exp_family": pc.CAL_EXP_FAMILY,
        "n_seeds": pc.CAL_N_SEEDS,
        "k_cal": CAL_K_DRAWS,
        "p_perp": pc.P_PERP_ENABLED,
        "self_reproduction_gate": gate,
        "diagnostics": diagnostics,
        "jensen_audit": jensen_audit,
        "CALIBRATED_DOSES": calibrated_doses,
        "model_statuses": {k: v.get("status", "unknown") for k, v in cal_results.items()},
    }
    resolved_summary_path = (
        Path(summary_path)
        if summary_path is not None
        else (
            out_dir.parent / "summaries" / "STAGE0_CALIBRATION_SUMMARY.json"
            if use_per_model_subdirs
            else out_dir / "STAGE0_CALIBRATION_SUMMARY.json"
        )
    )
    cm.write_json_atomic(resolved_summary_path, summary)
    return summary


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 0 multi-seed dose calibration and Jensen radial-variance audit on wildchat[0:32]."
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Output directory for cal_<model>.json, cal_<model>.meta.json, and STAGE0_CALIBRATION_SUMMARY.json.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default=",".join(DEFAULT_CAL_MODELS),
        help="Comma-separated model keys from protocol_config.MODELS to calibrate.",
    )
    parser.add_argument(
        "--force",
        action="store_true",
        help="Re-run calibration even when cal_<model>.json and cal_<model>.meta.json exist.",
    )
    parser.add_argument(
        "--strict-inkling",
        action="store_true",
        help="Raise instead of recording load_failed if inkling2_mini fails HF BF16 loading.",
    )
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    model_keys = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in model_keys if m not in pc.MODELS]
    if unknown:
        raise SystemExit(f"Unknown model keys: {unknown}; valid keys: {sorted(pc.MODELS)}")
    summary = run_calibration_suite(
        args.out_dir,
        model_keys,
        force=bool(args.force),
        allow_inkling_fail=not bool(args.strict_inkling),
    )
    gate = summary["self_reproduction_gate"]
    print(
        f"stage0_cal_complete models={len(model_keys)} gate_passed={gate['passed']} "
        f"qwen35={gate['qwen35_9b_class']} qwen25={gate['qwen25_7b_class']}",
        flush=True,
    )


if __name__ == "__main__":
    main()
