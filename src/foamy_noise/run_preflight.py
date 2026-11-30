from __future__ import annotations

import argparse
import gc
import json
import math
import pickle
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from foamy_noise import calibrate as cal
    from foamy_noise import common as cm
    from foamy_noise import protocol_config as pc
except ModuleNotFoundError:
    _parents = Path(__file__).resolve().parents
    if len(_parents) > 3:
        _repo_root = str(_parents[3])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
    try:
        from foamy_noise import calibrate as cal
        from foamy_noise import common as cm
        from foamy_noise import protocol_config as pc
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import calibrate as cal
        import common as cm
        import protocol_config as pc

HOOK_PARITY_DEFAULT_MODELS: tuple[str, ...] = (
    "qwen35_9b",
    "qwen25_7b",
    "qwen3_8b",
    "olmo3_7b",
    "nemotron_nano_9b_v2",
    "inkling2_mini",
)
STAGE_A_ARMS: tuple[str, ...] = (
    "stock_pp0",
    "voronoi_kl35",
    "min_p_0p10_t1p5_pp0",
    "gaussian_rho55",
)
STAGE_A_K_ROLLOUTS = 10
PARITY_N_PROMPTS = 32
PARITY_SINGLE_PROMPTS = 8
DOSE_PARITY_K_DRAWS = 4
PARITY_TOPK = 20
PARITY_KL_TOL_NATS = 0.01
PARITY_EXCESS_MEAN_TOL_NATS = 0.01
PARITY_EXCESS_MAX_TOL_NATS = 0.05
PARITY_BATCH_VS_SINGLE_TOL = 0.05
BOUNDARY_MARGIN = 0.05
SKYWORK_BOUNDARY_MARGIN = 0.30
UTILITY_PARITY_TOL = 0.01
CHUNK_TEST_PROMPT_LEN = 4096
CHUNK_TEST_MAX_BATCHED_TOKENS = 1024
DEFAULT_CU_PER_HOUR = 13.0
CU_SOFT_CAP = 1200.0
CU_HARD_ENVELOPE = 1365.53
OFFICIAL_NB_REPO_URL = "https://github.com/novelty-bench/novelty-bench.git"


def _assert_p_perp_off() -> None:
    if pc.P_PERP_ENABLED is not False:
        raise RuntimeError(f"Preflight requires P_PERP_ENABLED=False, got {pc.P_PERP_ENABLED!r}")


def load_stage_a_dev_items() -> list[dict[str, Any]]:
    _assert_p_perp_off()
    from datasets import load_dataset

    spec = pc.DISJOINT_SPLITS["stage_a_parity"]
    dataset_id = str(spec["dataset"])
    slices = spec["slices"]
    items: list[dict[str, Any]] = []
    cache: dict[str, Any] = {}
    seq_idx = 0
    for split_name, start, end in slices:
        split_str = str(split_name)
        if split_str not in cache:
            cache[split_str] = load_dataset(dataset_id, split=split_str)
        ds = cache[split_str]
        for orig_idx in range(int(start), int(end)):
            row = ds[orig_idx]
            items.append(
                {
                    "idx": seq_idx,
                    "orig_idx": orig_idx,
                    "split": split_str,
                    "id": f"{split_str}-{orig_idx}",
                    "raw_id": str(row.get("id", f"{split_str}-{orig_idx}")),
                    "prompt": str(row["prompt"]),
                }
            )
            seq_idx += 1
    expected_n = int(spec["n_prompts"])
    if len(items) != expected_n:
        raise RuntimeError(f"Expected {expected_n} stage_a_parity prompts, loaded {len(items)}")
    return items


def _build_vllm_kwargs(
    model_key: str,
    *,
    enforce_eager: bool,
    cudagraph_mode: str | None,
    max_model_len: int,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    gpu_memory_utilization: float = 0.90,
) -> dict[str, Any]:
    cfg = pc.MODELS[model_key]
    vexec = cfg["vllm_execution"] or {}
    kwargs: dict[str, Any] = {
        "model": str(cfg["model_id"]),
        "dtype": "bfloat16",
        "max_model_len": int(max_model_len),
        "enable_prefix_caching": False,
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "enforce_eager": bool(enforce_eager),
    }
    if bool(cfg.get("trust_remote_code", False)):
        kwargs["trust_remote_code"] = True
    if bool(vexec.get("language_model_only", False)):
        kwargs["language_model_only"] = True
    if not enforce_eager and cudagraph_mode is not None:
        kwargs["compilation_config"] = {"cudagraph_mode": str(cudagraph_mode)}
    if max_num_batched_tokens is not None:
        kwargs["max_num_batched_tokens"] = int(max_num_batched_tokens)
    if max_num_seqs is not None:
        kwargs["max_num_seqs"] = int(max_num_seqs)
    for extra_k, extra_v in dict(cfg.get("extra_vllm_kwargs", {})).items():
        kwargs[extra_k] = extra_v
    return kwargs


def _create_vllm_engine(kwargs: dict[str, Any]) -> Any:
    from vllm import LLM

    try:
        return LLM(**kwargs)
    except TypeError:
        if "enable_chunked_prefill" in kwargs:
            trimmed = dict(kwargs)
            trimmed.pop("enable_chunked_prefill", None)
            return LLM(**trimmed)
        raise


def _release_vllm_engine(llm: Any, inj: Any = None) -> None:
    if inj is not None:
        try:
            inj.close()
        except Exception:
            pass
    del llm
    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


def _extract_vllm_step0_logprobs(req_output: Any) -> dict[int, float]:
    comp = req_output.outputs[0]
    lp_list = getattr(comp, "logprobs", None)
    if not lp_list:
        return {}
    step0 = lp_list[0]
    if not isinstance(step0, dict):
        return {}
    out: dict[int, float] = {}
    for tok_id, entry in step0.items():
        val = getattr(entry, "logprob", entry)
        out[int(tok_id)] = float(val)
    return out


def _top_k_from_logprobs_tensor(lp_1d: Any, k: int = PARITY_TOPK) -> dict[int, float]:
    import torch

    vals, idxs = torch.topk(lp_1d.float(), k=min(int(k), int(lp_1d.numel())))
    return {int(i): float(v) for i, v in zip(idxs.cpu().tolist(), vals.cpu().tolist())}


def _top20_tail_kl(lp_hf_0_np: np.ndarray, vllm_top_lp: dict[int, float]) -> float:
    if not vllm_top_lp:
        return float("nan")
    p0_seen = 0.0
    pz_seen = 0.0
    kl = 0.0
    for tok_id, lp_z in vllm_top_lp.items():
        if 0 <= tok_id < lp_hf_0_np.shape[0]:
            lp_0 = float(lp_hf_0_np[tok_id])
            p_0 = math.exp(lp_0)
            p0_seen += p_0
            pz_seen += math.exp(lp_z)
            kl += p_0 * (lp_0 - lp_z)
    p0_tail = max(0.0, 1.0 - p0_seen)
    pz_tail = max(1e-12, 1.0 - pz_seen)
    if p0_tail > 1e-12:
        kl += p0_tail * (math.log(p0_tail) - math.log(pz_tail))
    return float(max(0.0, kl))


def _max_abs_logprob_diff_maps(a: dict[int, float], b: dict[int, float]) -> tuple[float, int]:
    shared = sorted(set(a) & set(b))
    if not shared:
        return float("inf"), 0
    return float(max(abs(a[k] - b[k]) for k in shared)), len(shared)


def _max_abs_logprob_diff_vs_hf(vllm_lp: dict[int, float], hf_lp_np: np.ndarray) -> float:
    if not vllm_lp:
        return float("inf")
    diffs = [
        abs(lp_v - float(hf_lp_np[tok_id]))
        for tok_id, lp_v in vllm_lp.items()
        if 0 <= tok_id < hf_lp_np.shape[0]
    ]
    return float(max(diffs)) if diffs else float("inf")


def _inspect_hf_repo_architecture(model_id: str) -> dict[str, Any]:
    try:
        from huggingface_hub import HfApi, hf_hub_download

        api = HfApi()
        files = list(api.list_repo_files(model_id))
        py_files = [f for f in files if f.endswith(".py")]
        cfg_path = hf_hub_download(model_id, "config.json")
        cfg_json = json.loads(Path(cfg_path).read_text(encoding="utf-8"))
        return {
            "total_files": len(files),
            "py_files": py_files,
            "model_type": cfg_json.get("model_type"),
            "architectures": cfg_json.get("architectures"),
            "auto_map": cfg_json.get("auto_map"),
        }
    except Exception as exc:
        return {"inspection_error": f"{type(exc).__name__}: {exc}"}


def _select_parity_calibrated_doses(
    model_key: str,
    cal_dir: Path,
) -> tuple[list[tuple[str, float]], tuple[str, int, float] | None]:
    doses = _resolve_calibrated_doses(model_key, cal_dir)
    dose_keys = ("const_kl15", "const_kl35", "const_kl55") if model_key == "qwen35_9b" else ("const_kl35",)
    res_doses: list[tuple[str, float]] = []
    for key in dose_keys:
        if key in doses and doses[key] is not None:
            res_doses.append((key, pc.extract_calibrated_rho(doses[key])))
    if not res_doses:
        for key in ("const_kl15", "const_kl35", "const_kl55"):
            if key in doses and doses[key] is not None:
                res_doses.append((key, pc.extract_calibrated_rho(doses[key])))
    if not res_doses:
        raise RuntimeError(f"No calibrated const_kl* doses found for {model_key} in {cal_dir}")
    rsp_dose: tuple[str, int, float] | None = None
    if model_key == "qwen35_9b":
        rsp_entry = doses.get("rsp_kl35") or doses.get("rsp_kl35_L20")
        if rsp_entry is None:
            raise RuntimeError(f"No calibrated rsp_kl35 dose found for qwen35_9b in {cal_dir}")
        rsp_dose = ("rsp_kl35", int(rsp_entry["L"]), float(rsp_entry["alpha"]))
    return res_doses, rsp_dose


def _compute_hf_parity_reference(
    model_key: str,
    cal_items_8: list[dict[str, Any]],
    res_doses: list[tuple[str, float]],
    rsp_dose: tuple[str, int, float] | None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    model, tokenizer, model_rev = cal.load_hf_model_and_tokenizer(model_key)
    try:
        layers, embed_tokens = cm.get_hf_layers_and_embed(model)
        device = next(model.parameters()).device
        hidden_size = int(embed_tokens.weight.shape[1])
        layer_indices = tuple(int(i) for i in pc.MODELS[model_key]["layer_indices"])
        mu_emb, sigma_emb = cal.get_embed_stats(embed_tokens)
        pids8 = [cm.render_prompt_ids(tokenizer, it["prompt"], model_key) for it in cal_items_8]
        split8 = [cm.split_for_suffix_rsp(pids, tokenizer, model_key) for pids in pids8]
        pad_id = int(tokenizer.eos_token_id or 0)

        z_draws = [
            cm.sample_mode_z(
                "voronoi",
                DOSE_PARITY_K_DRAWS,
                pc.LATENT_DIM,
                np.random.default_rng(pc.seed_z_vec(pc.CAL_EXP_FAMILY, "voronoi", p_idx, 0)),
            )
            for p_idx in range(len(pids8))
        ]
        z_vecs = [z_draws[p_idx][0] for p_idx in range(len(pids8))]

        clean_lps_np: list[np.ndarray] = []
        clean_logits_np: list[np.ndarray] = []
        clean_top20: list[dict[int, float]] = []
        with torch.inference_mode():
            for pids in pids8:
                inp = torch.tensor([pids], dtype=torch.long, device=device)
                logits = model(input_ids=inp).logits[0, -1, :].float()
                lp = F.log_softmax(logits, dim=-1)
                clean_logits_np.append(logits.cpu().numpy())
                clean_lps_np.append(lp.cpu().numpy())
                clean_top20.append(_top_k_from_logprobs_tensor(lp, PARITY_TOPK))

        active_res: dict[int, Any] = {}

        def make_res_hook(l_idx: int):
            def _h(_m: Any, _i: Any, out: Any) -> Any:
                d = active_res.get(l_idx)
                if d is None:
                    return out
                return cal._add_delta_to_hf_output(out, d)

            return _h

        res_handles = [layers[l_idx].register_forward_hook(make_res_hook(l_idx)) for l_idx in layer_indices]
        hf_z0_max_logit_diffs: list[float] = []
        res_by_dose: dict[str, dict[str, Any]] = {}
        try:
            with torch.inference_mode():
                primary_rho = float(res_doses[-1][1])
                pw0 = cm.make_proj_weights(
                    hidden_size,
                    layer_indices,
                    pc.LATENT_DIM,
                    primary_rho,
                    pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0),
                    device,
                )
                z_zero = torch.zeros((1, pc.LATENT_DIM), dtype=torch.float32, device=device)
                for p_idx, pids in enumerate(pids8):
                    for l_idx in layer_indices:
                        active_res[l_idx] = z_zero @ pw0[l_idx].T
                    inp = torch.tensor([pids], dtype=torch.long, device=device)
                    logits_z0 = model(input_ids=inp).logits[0, -1, :].float().cpu().numpy()
                    hf_z0_max_logit_diffs.append(float(np.max(np.abs(logits_z0 - clean_logits_np[p_idx]))))

                for dose_key, rho_val in res_doses:
                    proj_w = cm.make_proj_weights(
                        hidden_size,
                        layer_indices,
                        pc.LATENT_DIM,
                        float(rho_val),
                        pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0),
                        device,
                    )
                    dose_lps: list[np.ndarray] = []
                    dose_kls: list[float] = []
                    dose_kls_k4: list[float] = []
                    for p_idx, pids in enumerate(pids8):
                        zt_all = torch.from_numpy(z_draws[p_idx]).to(device=device, dtype=torch.float32)
                        for l_idx in layer_indices:
                            active_res[l_idx] = zt_all @ proj_w[l_idx].T
                        inp = torch.tensor([pids] * DOSE_PARITY_K_DRAWS, dtype=torch.long, device=device)
                        lp_z_all = F.log_softmax(model(input_ids=inp).logits[:, -1, :].float(), dim=-1)
                        lp_0 = torch.from_numpy(clean_lps_np[p_idx]).to(device=device)
                        kl_all = (lp_0.exp()[None, :] * (lp_0[None, :] - lp_z_all)).sum(dim=-1).cpu().tolist()
                        dose_kls.append(float(kl_all[0]))
                        dose_kls_k4.append(float(np.mean(kl_all)))
                        dose_lps.append(lp_z_all[0].cpu().numpy())
                    res_by_dose[dose_key] = {
                        "rho": float(rho_val),
                        "res_lps_np": dose_lps,
                        "kl_hf": dose_kls,
                        "kl_hf_k4": dose_kls_k4,
                    }
        finally:
            active_res.clear()
            for h in res_handles:
                h.remove()

        rsp_ref: dict[str, Any] | None = None
        if rsp_dose is not None:
            rsp_key, rsp_len, rsp_alpha = rsp_dose
            rsp_mats = [
                (
                    mu_emb
                    + float(rsp_alpha)
                    * sigma_emb
                    * np.random.default_rng(pc.seed_rsp(pc.CAL_EXP_FAMILY, rsp_len, p_idx, 0))
                    .standard_normal((rsp_len, hidden_size))
                    .astype(np.float32)
                )
                for p_idx in range(len(pids8))
            ]
            active_rsp: list[tuple[int, Any] | None] = [None]

            def emb_hook(_m: Any, _i: Any, out: Any) -> Any:
                ent = active_rsp[0]
                if ent is None:
                    return out
                return cal._replace_rsp_in_hf_output(out, ent[0], ent[1])

            emb_handle = embed_tokens.register_forward_hook(emb_hook)
            rsp_lps_np: list[np.ndarray] = []
            kl_hf_rsp: list[float] = []
            try:
                with torch.inference_mode():
                    for p_idx, (pre_ids, post_ids) in enumerate(split8):
                        rsp_pids = pre_ids + [pad_id] * rsp_len + post_ids
                        rsp_t = torch.from_numpy(rsp_mats[p_idx][None, :, :]).to(device=device, dtype=torch.float32)
                        active_rsp[0] = (len(pre_ids), rsp_t)
                        inp = torch.tensor([rsp_pids], dtype=torch.long, device=device)
                        lp_r = F.log_softmax(model(input_ids=inp).logits[0, -1, :].float(), dim=-1)
                        lp_0 = torch.from_numpy(clean_lps_np[p_idx]).to(device=device)
                        kl_val = float((lp_0.exp() * (lp_0 - lp_r)).sum().item())
                        kl_hf_rsp.append(kl_val)
                        rsp_lps_np.append(lp_r.cpu().numpy())
            finally:
                active_rsp[0] = None
                emb_handle.remove()
            rsp_ref = {
                "dose_key": rsp_key,
                "L": int(rsp_len),
                "alpha": float(rsp_alpha),
                "rsp_mats": rsp_mats,
                "rsp_lps_np": rsp_lps_np,
                "kl_hf": kl_hf_rsp,
            }

        synth_unit = list(tokenizer.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False))
        if not synth_unit:
            synth_unit = [pad_id]
        reps = (CHUNK_TEST_PROMPT_LEN // len(synth_unit)) + 2
        chunk_prompt_ids = (synth_unit * reps)[:CHUNK_TEST_PROMPT_LEN]

        return {
            "model_revision": model_rev,
            "pad_id": pad_id,
            "hidden_size": hidden_size,
            "embed_mean": mu_emb,
            "embed_std": sigma_emb,
            "pids8": pids8,
            "split8": split8,
            "z_vecs": z_vecs,
            "z_draws": z_draws,
            "clean_lps_np": clean_lps_np,
            "clean_top20": clean_top20,
            "res_by_dose": res_by_dose,
            "rsp_ref": rsp_ref,
            "hf_z0_max_logit_diff": float(max(hf_z0_max_logit_diffs)),
            "chunk_prompt_ids": chunk_prompt_ids,
        }
    finally:
        cal.release_hf_model(model, tokenizer)


def _run_vllm_single_with_logits(
    llm: Any,
    inj: cm.VLLMPrefillInjector,
    req_id: str,
    prompt_ids: list[int],
    sampling_params: Any,
    z_vec: np.ndarray | None,
    rsp: tuple[int, np.ndarray] | None,
) -> tuple[Any, Any | None]:
    model_obj = getattr(inj.mr, "model", None)
    orig_compute = getattr(model_obj, "compute_logits", None)
    captured: list[Any] = []

    if callable(orig_compute):
        def wrapped_compute(*args: Any, **kwargs: Any) -> Any:
            logits = orig_compute(*args, **kwargs)
            if logits is not None and hasattr(logits, "detach"):
                captured.append(logits.detach().float().cpu())
            return logits

        model_obj.compute_logits = wrapped_compute

    try:
        outs = cm.run_vllm_batch(llm, [(req_id, prompt_ids, sampling_params, z_vec, rsp)], inj)
    finally:
        if callable(orig_compute):
            model_obj.compute_logits = orig_compute

    full_logits = None
    if captured:
        last_t = captured[-1]
        if last_t.ndim == 2 and last_t.shape[0] >= 1:
            full_logits = last_t[-1]
        elif last_t.ndim == 1:
            full_logits = last_t
    return outs[req_id], full_logits


def _run_vllm_batch_with_logits(
    llm: Any,
    inj: cm.VLLMPrefillInjector,
    reqs: list[tuple[str, list[int], Any, np.ndarray | None, tuple[int, np.ndarray] | None]],
) -> tuple[dict[str, Any], dict[str, Any]]:
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    model_obj = getattr(inj.mr, "model", None)
    orig_compute = getattr(model_obj, "compute_logits", None)
    orig_gather = inj.mr.gather_batch_req_state
    step_all_rids: list[str] = []
    step_finished_rids: list[str] = []
    logits_by_internal: dict[str, Any] = {}

    def wrapped_gather(scheduler_output: Any, dummy_run: bool):
        st, utc = orig_gather(scheduler_output, dummy_run)
        step_all_rids.clear()
        step_finished_rids.clear()
        if not dummy_run and st is not None:
            for idx, rid in enumerate(st.req_ids):
                step_all_rids.append(rid)
                if not bool(st.is_prefilling_np[idx]):
                    step_finished_rids.append(rid)
                else:
                    nt = int(st.num_scheduled_tokens[idx])
                    p_len = int(st.prefill_len_np[idx])
                    p_comp = int(st.num_computed_prefill_tokens_np[idx])
                    npf = min(nt, max(0, p_len - p_comp))
                    if p_comp + npf >= p_len:
                        step_finished_rids.append(rid)
        return st, utc

    if callable(orig_compute):
        def wrapped_compute(*args: Any, **kwargs: Any) -> Any:
            logits = orig_compute(*args, **kwargs)
            if logits is not None and hasattr(logits, "detach"):
                cpu_l = logits.detach().float().cpu()
                if cpu_l.ndim == 2:
                    if cpu_l.shape[0] == len(step_finished_rids):
                        for row_i, rid in enumerate(step_finished_rids):
                            logits_by_internal[rid] = cpu_l[row_i]
                    elif cpu_l.shape[0] == len(step_all_rids):
                        fin_set = set(step_finished_rids)
                        for row_i, rid in enumerate(step_all_rids):
                            if rid in fin_set:
                                logits_by_internal[rid] = cpu_l[row_i]
            return logits

        model_obj.compute_logits = wrapped_compute
        inj.mr.gather_batch_req_state = wrapped_gather

    eng = llm.llm_engine
    internal_to_logical: dict[str, str] = {}
    try:
        for logical_id, prompt_ids, sampling_params, z_vec, rsp in reqs:
            sampling_params.output_kind = RequestOutputKind.FINAL_ONLY
            internal_id = eng.add_request(logical_id, TokensPrompt(prompt_token_ids=prompt_ids), sampling_params)
            if internal_id is None:
                internal_id = logical_id
            internal_to_logical[internal_id] = logical_id
            if z_vec is not None:
                inj.register_z(internal_id, z_vec)
            if rsp is not None:
                inj.register_rsp(internal_id, rsp[0], rsp[1])

        finished: dict[str, Any] = {}
        while eng.has_unfinished_requests():
            for out in eng.step():
                if out.finished:
                    finished[internal_to_logical.get(out.request_id, out.request_id)] = out
    finally:
        if callable(orig_compute):
            model_obj.compute_logits = orig_compute
            inj.mr.gather_batch_req_state = orig_gather

    logits_by_logical = {
        internal_to_logical.get(rid, rid): tensor for rid, tensor in logits_by_internal.items()
    }
    return finished, logits_by_logical


def _run_vllm_parity_suite_for_mode(
    model_key: str,
    ref: dict[str, Any],
    *,
    enforce_eager: bool,
    cudagraph_mode: str | None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    cfg = pc.MODELS[model_key]
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    pids8: list[list[int]] = ref["pids8"]
    split8: list[tuple[list[int], list[int]]] = ref["split8"]
    z_vecs: list[np.ndarray] = ref["z_vecs"]
    z_draws: list[np.ndarray] | None = ref.get("z_draws")
    res_by_dose: dict[str, dict[str, Any]] = ref["res_by_dose"]
    rsp_ref: dict[str, Any] | None = ref.get("rsp_ref")
    pad_id = int(ref["pad_id"])
    total_pids8_tokens = sum(len(p) for p in pids8)
    expected_pids8_injected = total_pids8_tokens * len(layer_indices)
    primary_dose_key = "const_kl35" if "const_kl35" in res_by_dose else next(iter(res_by_dose))
    primary_rho = float(res_by_dose[primary_dose_key]["rho"])

    vllm_kwargs = _build_vllm_kwargs(
        model_key,
        enforce_eager=enforce_eager,
        cudagraph_mode=cudagraph_mode,
        max_model_len=4608,
        max_num_batched_tokens=CHUNK_TEST_MAX_BATCHED_TOKENS,
        max_num_seqs=64,
    )
    llm = _create_vllm_engine(vllm_kwargs)
    inj = cm.VLLMPrefillInjector(llm, layer_indices, pc.LATENT_DIM)

    try:
        vllm_model_cls = f"{type(inj.mr.model).__module__}.{type(inj.mr.model).__name__}"
        vllm_layer0_cls = f"{type(inj.layers[0]).__module__}.{type(inj.layers[0]).__name__}"
        is_transformers_backend = (
            "transformers" in vllm_model_cls.lower() or "transformers" in vllm_layer0_cls.lower()
        )
        sp1 = lambda: SamplingParams(temperature=0.0, max_tokens=1, logprobs=PARITY_TOPK)

        inj.clear()
        unpert_reqs = [(f"u{i}", pids8[i], sp1(), None, None) for i in range(len(pids8))]
        outs_unpert, clean_batch_logits = _run_vllm_batch_with_logits(llm, inj, unpert_reqs)
        unpert_lps = [_extract_vllm_step0_logprobs(outs_unpert[f"u{i}"]) for i in range(len(pids8))]

        inj.clear()
        inj.set_projection(primary_rho, pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0))
        z_zero = np.zeros(pc.LATENT_DIM, dtype=np.float32)
        z0_reqs = [(f"z0_{i}", pids8[i], sp1(), z_zero, None) for i in range(len(pids8))]
        outs_z0 = cm.run_vllm_batch(llm, z0_reqs, inj)
        z0_lps = [_extract_vllm_step0_logprobs(outs_z0[f"z0_{i}"]) for i in range(len(pids8))]
        z0_prefill_injected = int(inj.prefill_tokens_injected)
        z0_decode_injected = int(inj.decode_tokens_injected)

        if z0_prefill_injected != expected_pids8_injected:
            raise AssertionError(
                f"Live z=0 token conservation failed for {model_key}: "
                f"injected={z0_prefill_injected} != expected={expected_pids8_injected}"
            )
        if z0_decode_injected != 0:
            raise AssertionError(f"Live z=0 decode leakage for {model_key}: decode={z0_decode_injected}")

        z0_vs_unpert_lp_diffs = [
            _max_abs_logprob_diff_maps(z0_lps[i], unpert_lps[i])[0]
            for i in range(len(pids8))
        ]
        z0_vs_hf_top1_diffs: list[float] = []
        for i in range(len(pids8)):
            top1_tok = max(z0_lps[i].items(), key=lambda kv: kv[1])[0]
            z0_vs_hf_top1_diffs.append(abs(z0_lps[i][top1_tok] - float(ref["clean_lps_np"][i][top1_tok])))

        clean_single_logits: list[Any | None] = []
        clean_vllm_lps: list[Any | None] = []
        clean_kls_hf_vs_vllm: list[float] = []
        clean_bvs_kls: list[float] = []
        clean_bvs_lp_diffs: list[float] = []
        z0_full_logit_diffs: list[float] = []
        for i in range(len(pids8)):
            inj.clear()
            out_cs, logits_c = _run_vllm_single_with_logits(llm, inj, f"lu{i}", pids8[i], sp1(), None, None)
            clean_single_logits.append(logits_c)
            clean_single_lp_map = _extract_vllm_step0_logprobs(out_cs)
            clean_bvs_lp_diffs.append(_max_abs_logprob_diff_maps(unpert_lps[i], clean_single_lp_map)[0])
            logits_cb = clean_batch_logits.get(f"u{i}")
            if logits_c is not None:
                lp0_v = F.log_softmax(logits_c, dim=-1)
                clean_vllm_lps.append(lp0_v)
                lp0_h = torch.from_numpy(ref["clean_lps_np"][i])
                clean_kls_hf_vs_vllm.append(float((lp0_h.exp() * (lp0_h - lp0_v)).sum().item()))
                if logits_cb is not None and logits_cb.shape == logits_c.shape:
                    lp0_vb = F.log_softmax(logits_cb, dim=-1)
                    clean_bvs_kls.append(float((lp0_v.exp() * (lp0_v - lp0_vb)).sum().item()))
                else:
                    clean_bvs_kls.append(float("nan"))
            else:
                clean_vllm_lps.append(None)
                clean_kls_hf_vs_vllm.append(float("nan"))
                clean_bvs_kls.append(float("nan"))
            inj.clear()
            inj.set_projection(primary_rho, pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0))
            _, logits_z0 = _run_vllm_single_with_logits(llm, inj, f"lz0_{i}", pids8[i], sp1(), z_zero, None)
            if logits_c is not None and logits_z0 is not None and logits_c.shape == logits_z0.shape:
                z0_full_logit_diffs.append(float((logits_z0 - logits_c).abs().max().item()))

        if len(z0_full_logit_diffs) == len(pids8):
            z0_max_abs_logit_diff = float(max(z0_full_logit_diffs))
        else:
            z0_max_abs_logit_diff = float(max(z0_vs_unpert_lp_diffs))

        z0_max_abs_lp_diff = float(max(z0_vs_unpert_lp_diffs))
        if z0_max_abs_lp_diff != 0.0:
            raise AssertionError(
                f"Live z=0 logprob parity vs unperturbed vLLM failed for {model_key}: diff={z0_max_abs_lp_diff}"
            )
        if z0_max_abs_logit_diff != 0.0:
            raise AssertionError(
                f"Live z=0 full-logit parity vs unperturbed vLLM failed for {model_key}: diff={z0_max_abs_logit_diff}"
            )

        res_parity_by_dose: dict[str, Any] = {}
        for dose_key, dose_ref in res_by_dose.items():
            rho_val = float(dose_ref["rho"])
            inj.clear()
            inj.set_projection(rho_val, pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0))
            batch_res_reqs = [(f"r_{dose_key}_{i}", pids8[i], sp1(), z_vecs[i], None) for i in range(len(pids8))]
            outs_res_batch, res_batch_logits = _run_vllm_batch_with_logits(llm, inj, batch_res_reqs)
            res_batch_injected = int(inj.prefill_tokens_injected)
            res_batch_decode = int(inj.decode_tokens_injected)
            if res_batch_injected != expected_pids8_injected or res_batch_decode != 0:
                raise AssertionError(
                    f"Batched z!=0 conservation failed for {model_key} ({dose_key}): "
                    f"prefill={res_batch_injected}/{expected_pids8_injected}, decode={res_batch_decode}"
                )

            dose_records: list[dict[str, Any]] = []
            kl_method_res = "full_vocab_compute_logits"
            for i in range(len(pids8)):
                logits_c = clean_single_logits[i]
                inj.clear()
                inj.set_projection(rho_val, pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0))
                out_r, logits_r = _run_vllm_single_with_logits(
                    llm, inj, f"sr_{dose_key}_{i}", pids8[i], sp1(), z_vecs[i], None
                )
                vllm_lp_batch = _extract_vllm_step0_logprobs(outs_res_batch[f"r_{dose_key}_{i}"])
                vllm_lp_single = _extract_vllm_step0_logprobs(out_r)
                logits_rb = res_batch_logits.get(f"r_{dose_key}_{i}")
                if logits_c is not None and logits_r is not None and logits_c.shape == logits_r.shape:
                    lp0_v = clean_vllm_lps[i]
                    lpz_v = F.log_softmax(logits_r, dim=-1)
                    kl_vllm = float((lp0_v.exp() * (lp0_v - lpz_v)).sum().item())
                    lpz_h = torch.from_numpy(dose_ref["res_lps_np"][i])
                    pert_kl_hv = float((lpz_h.exp() * (lpz_h - lpz_v)).sum().item())
                    excess_p = pert_kl_hv - clean_kls_hf_vs_vllm[i]
                    if logits_rb is not None and logits_rb.shape == logits_r.shape and math.isfinite(clean_bvs_kls[i]):
                        lpz_vb = F.log_softmax(logits_rb, dim=-1)
                        pert_bvs_kl = float((lpz_v.exp() * (lpz_v - lpz_vb)).sum().item())
                        bvs_excess = pert_bvs_kl - clean_bvs_kls[i]
                    else:
                        pert_bvs_kl = float("nan")
                        bvs_excess = float("nan")
                else:
                    kl_method_res = "top20_tail_bucket"
                    kl_vllm = _top20_tail_kl(ref["clean_lps_np"][i], vllm_lp_batch)
                    pert_kl_hv = float("nan")
                    excess_p = float("nan")
                    pert_bvs_kl = float("nan")
                    bvs_excess = float("nan")
                kl_hf = float(dose_ref["kl_hf"][i])
                kl_abs_diff = abs(kl_vllm - kl_hf)
                topk_lp_diff = _max_abs_logprob_diff_vs_hf(vllm_lp_batch, dose_ref["res_lps_np"][i])
                batch_vs_single_diff = _max_abs_logprob_diff_maps(vllm_lp_batch, vllm_lp_single)[0]
                dose_records.append(
                    {
                        "prompt_idx": i,
                        "clean_kl_hf_vs_vllm": round(clean_kls_hf_vs_vllm[i], 6),
                        "pert_kl_hf_vs_vllm": round(pert_kl_hv, 6) if math.isfinite(pert_kl_hv) else None,
                        "excess_kl_nats": round(excess_p, 6) if math.isfinite(excess_p) else None,
                        "kl_hf_nats": round(kl_hf, 6),
                        "kl_vllm_nats": round(kl_vllm, 6),
                        "abs_kl_diff_nats": round(kl_abs_diff, 6),
                        "topk_max_abs_logprob_diff_vs_hf": round(topk_lp_diff, 6),
                        "clean_bvs_kl_nats": round(clean_bvs_kls[i], 6) if math.isfinite(clean_bvs_kls[i]) else None,
                        "pert_bvs_kl_nats": round(pert_bvs_kl, 6) if math.isfinite(pert_bvs_kl) else None,
                        "bvs_excess_kl_nats": round(bvs_excess, 6) if math.isfinite(bvs_excess) else None,
                        "clean_bvs_max_lp_diff": round(clean_bvs_lp_diffs[i], 6),
                        "batch_vs_single_max_lp_diff": round(batch_vs_single_diff, 6),
                    }
                )

            valid_excess = [r["excess_kl_nats"] for r in dose_records if r["excess_kl_nats"] is not None]
            mean_excess = float(np.mean(valid_excess)) if valid_excess else float("inf")
            max_excess = float(max(valid_excess)) if valid_excess else float("inf")
            valid_bvs_ex = [r["bvs_excess_kl_nats"] for r in dose_records if r["bvs_excess_kl_nats"] is not None]
            valid_bvs_pert = [r["pert_bvs_kl_nats"] for r in dose_records if r["pert_bvs_kl_nats"] is not None]
            mean_bvs_ex = float(np.mean(valid_bvs_ex)) if len(valid_bvs_ex) == len(pids8) else float("inf")
            max_bvs_ex = float(max(valid_bvs_ex)) if len(valid_bvs_ex) == len(pids8) else float("inf")
            max_bvs_pert = float(max(valid_bvs_pert)) if len(valid_bvs_pert) == len(pids8) else float("inf")
            max_bvs = float(max(r["batch_vs_single_max_lp_diff"] for r in dose_records))
            max_clean_bvs = float(max(r["clean_bvs_max_lp_diff"] for r in dose_records))
            max_res_kl_diff = float(max(r["abs_kl_diff_nats"] for r in dose_records))
            mean_res_kl_hf = float(np.mean([r["kl_hf_nats"] for r in dose_records]))
            mean_res_kl_vllm = float(np.mean([r["kl_vllm_nats"] for r in dose_records]))
            if z_draws is not None and "kl_hf_k4" in dose_ref and all(v is not None for v in clean_vllm_lps):
                inj.clear()
                inj.set_projection(rho_val, pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0))
                k4_reqs = [
                    (f"rk4_{dose_key}_{i}_{r}", pids8[i], sp1(), z_draws[i][r], None)
                    for i in range(len(pids8))
                    for r in range(len(z_draws[i]))
                ]
                _, k4_logits = _run_vllm_batch_with_logits(llm, inj, k4_reqs)
                if len(k4_logits) == len(k4_reqs):
                    v_k4_means = []
                    for i in range(len(pids8)):
                        lp0_v = clean_vllm_lps[i]
                        p0_v = lp0_v.exp()
                        v_draws = [
                            float((p0_v * (lp0_v - F.log_softmax(k4_logits[f"rk4_{dose_key}_{i}_{r}"], dim=-1))).sum().item())
                            for r in range(len(z_draws[i]))
                        ]
                        v_k4_means.append(float(np.mean(v_draws)))
                    mean_res_kl_hf = float(np.mean(dose_ref["kl_hf_k4"]))
                    mean_res_kl_vllm = float(np.mean(v_k4_means))
            abs_mean_res_kl_diff = abs(mean_res_kl_vllm - mean_res_kl_hf)

            if (
                mean_bvs_ex >= PARITY_EXCESS_MEAN_TOL_NATS
                or max_bvs_ex >= PARITY_EXCESS_MAX_TOL_NATS
                or max_bvs_pert >= PARITY_BATCH_VS_SINGLE_TOL
            ):
                raise AssertionError(
                    f"Residual batch-vs-single parity failed for {model_key} ({dose_key}): "
                    f"mean_bvs_excess={mean_bvs_ex:.6f}, max_bvs_excess={max_bvs_ex:.6f}, "
                    f"max_pert_bvs_kl={max_bvs_pert:.6f}, max_lp_diff={max_bvs:.6f} (clean={max_clean_bvs:.6f})"
                )
            if mean_excess >= PARITY_EXCESS_MEAN_TOL_NATS or max_excess >= PARITY_EXCESS_MAX_TOL_NATS:
                raise AssertionError(
                    f"Residual direct excess parity failed for {model_key} ({dose_key}): "
                    f"mean_excess={mean_excess:.6f} (tol {PARITY_EXCESS_MEAN_TOL_NATS}), "
                    f"max_excess={max_excess:.6f} (tol {PARITY_EXCESS_MAX_TOL_NATS})"
                )
            if abs_mean_res_kl_diff >= PARITY_KL_TOL_NATS:
                raise AssertionError(
                    f"DOSE_PARITY_ONLY_FAILURE residual {model_key} ({dose_key}): "
                    f"abs_mean_kl_diff={abs_mean_res_kl_diff:.6f} >= {PARITY_KL_TOL_NATS} "
                    f"(mean_hf={mean_res_kl_hf:.6f}, mean_vllm={mean_res_kl_vllm:.6f}, "
                    f"mean_excess={mean_excess:.6f}, max_excess={max_excess:.6f})"
                )

            res_parity_by_dose[dose_key] = {
                "rho": rho_val,
                "kl_method": kl_method_res,
                "mean_clean_kl_hf_vs_vllm": round(float(np.mean(clean_kls_hf_vs_vllm)), 6),
                "mean_excess_kl_nats": round(mean_excess, 6),
                "max_excess_kl_nats": round(max_excess, 6),
                "mean_bvs_excess_kl_nats": round(mean_bvs_ex, 6),
                "max_bvs_excess_kl_nats": round(max_bvs_ex, 6),
                "max_pert_bvs_kl_nats": round(max_bvs_pert, 6),
                "max_clean_bvs_lp_diff": round(max_clean_bvs, 6),
                "max_batch_vs_single_lp_diff": round(max_bvs, 6),
                "mean_kl_hf_nats": round(mean_res_kl_hf, 6),
                "mean_kl_vllm_nats": round(mean_res_kl_vllm, 6),
                "abs_mean_kl_diff_nats": round(abs_mean_res_kl_diff, 6),
                "max_abs_kl_diff_nats": round(max_res_kl_diff, 6),
                "max_topk_logprob_diff_vs_hf": round(
                    float(max(r["topk_max_abs_logprob_diff_vs_hf"] for r in dose_records)), 6
                ),
                "per_prompt": dose_records,
            }

        rsp_parity_summary: dict[str, Any]
        if rsp_ref is not None:
            rsp_len = int(rsp_ref["L"])
            rsp_alpha = float(rsp_ref["alpha"])
            rsp_mats = rsp_ref["rsp_mats"]
            inj.clear()
            batch_rsp_reqs = []
            for i, (pre_ids, post_ids) in enumerate(split8):
                rsp_pids = pre_ids + [pad_id] * rsp_len + post_ids
                batch_rsp_reqs.append((f"rsp{i}", rsp_pids, sp1(), None, (len(pre_ids), rsp_mats[i])))
            outs_rsp_batch, rsp_batch_logits = _run_vllm_batch_with_logits(llm, inj, batch_rsp_reqs)
            rsp_tokens_injected = int(inj.rsp_tokens_injected)
            expected_rsp_tokens = len(pids8) * rsp_len
            if rsp_tokens_injected != expected_rsp_tokens:
                raise AssertionError(
                    f"RSP token conservation failed for {model_key}: "
                    f"rsp_injected={rsp_tokens_injected} != expected={expected_rsp_tokens}"
                )

            rsp_prompt_records: list[dict[str, Any]] = []
            kl_method_rsp = "full_vocab_compute_logits"
            for i, (pre_ids, post_ids) in enumerate(split8):
                rsp_pids = pre_ids + [pad_id] * rsp_len + post_ids
                logits_c = clean_single_logits[i]
                inj.clear()
                out_rsp, logits_rsp = _run_vllm_single_with_logits(
                    llm, inj, f"rr{i}", rsp_pids, sp1(), None, (len(pre_ids), rsp_mats[i])
                )
                vllm_rsp_batch = _extract_vllm_step0_logprobs(outs_rsp_batch[f"rsp{i}"])
                vllm_rsp_single = _extract_vllm_step0_logprobs(out_rsp)
                logits_rsp_b = rsp_batch_logits.get(f"rsp{i}")
                if logits_c is not None and logits_rsp is not None and logits_c.shape == logits_rsp.shape:
                    lp0_v = clean_vllm_lps[i]
                    lpr_v = F.log_softmax(logits_rsp, dim=-1)
                    kl_vllm = float((lp0_v.exp() * (lp0_v - lpr_v)).sum().item())
                    lpr_h = torch.from_numpy(rsp_ref["rsp_lps_np"][i])
                    pert_kl_hv = float((lpr_h.exp() * (lpr_h - lpr_v)).sum().item())
                    excess_p = pert_kl_hv - clean_kls_hf_vs_vllm[i]
                    if logits_rsp_b is not None and logits_rsp_b.shape == logits_rsp.shape and math.isfinite(clean_bvs_kls[i]):
                        lpr_vb = F.log_softmax(logits_rsp_b, dim=-1)
                        pert_bvs_kl = float((lpr_v.exp() * (lpr_v - lpr_vb)).sum().item())
                        bvs_excess = pert_bvs_kl - clean_bvs_kls[i]
                    else:
                        pert_bvs_kl = float("nan")
                        bvs_excess = float("nan")
                else:
                    kl_method_rsp = "top20_tail_bucket"
                    kl_vllm = _top20_tail_kl(ref["clean_lps_np"][i], vllm_rsp_batch)
                    pert_kl_hv = float("nan")
                    excess_p = float("nan")
                    pert_bvs_kl = float("nan")
                    bvs_excess = float("nan")
                kl_hf = float(rsp_ref["kl_hf"][i])
                kl_abs_diff = abs(kl_vllm - kl_hf)
                topk_lp_diff = _max_abs_logprob_diff_vs_hf(vllm_rsp_batch, rsp_ref["rsp_lps_np"][i])
                bvs_rsp = _max_abs_logprob_diff_maps(vllm_rsp_batch, vllm_rsp_single)[0]
                rsp_prompt_records.append(
                    {
                        "prompt_idx": i,
                        "clean_kl_hf_vs_vllm": round(clean_kls_hf_vs_vllm[i], 6),
                        "pert_kl_hf_vs_vllm": round(pert_kl_hv, 6) if math.isfinite(pert_kl_hv) else None,
                        "excess_kl_nats": round(excess_p, 6) if math.isfinite(excess_p) else None,
                        "kl_hf_nats": round(kl_hf, 6),
                        "kl_vllm_nats": round(kl_vllm, 6),
                        "abs_kl_diff_nats": round(kl_abs_diff, 6),
                        "topk_max_abs_logprob_diff_vs_hf": round(topk_lp_diff, 6),
                        "clean_bvs_kl_nats": round(clean_bvs_kls[i], 6) if math.isfinite(clean_bvs_kls[i]) else None,
                        "pert_bvs_kl_nats": round(pert_bvs_kl, 6) if math.isfinite(pert_bvs_kl) else None,
                        "bvs_excess_kl_nats": round(bvs_excess, 6) if math.isfinite(bvs_excess) else None,
                        "clean_bvs_max_lp_diff": round(clean_bvs_lp_diffs[i], 6),
                        "batch_vs_single_max_lp_diff": round(bvs_rsp, 6),
                    }
                )

            valid_rsp_ex = [r["excess_kl_nats"] for r in rsp_prompt_records if r["excess_kl_nats"] is not None]
            mean_rsp_ex = float(np.mean(valid_rsp_ex)) if valid_rsp_ex else float("inf")
            max_rsp_ex = float(max(valid_rsp_ex)) if valid_rsp_ex else float("inf")
            valid_rsp_bvs_ex = [r["bvs_excess_kl_nats"] for r in rsp_prompt_records if r["bvs_excess_kl_nats"] is not None]
            valid_rsp_bvs_pert = [r["pert_bvs_kl_nats"] for r in rsp_prompt_records if r["pert_bvs_kl_nats"] is not None]
            mean_rsp_bvs_ex = float(np.mean(valid_rsp_bvs_ex)) if len(valid_rsp_bvs_ex) == len(pids8) else float("inf")
            max_rsp_bvs_ex = float(max(valid_rsp_bvs_ex)) if len(valid_rsp_bvs_ex) == len(pids8) else float("inf")
            max_rsp_bvs_pert = float(max(valid_rsp_bvs_pert)) if len(valid_rsp_bvs_pert) == len(pids8) else float("inf")
            max_rsp_bvs = float(max(r["batch_vs_single_max_lp_diff"] for r in rsp_prompt_records))
            max_rsp_kl_diff = float(max(r["abs_kl_diff_nats"] for r in rsp_prompt_records))
            mean_rsp_kl_hf = float(np.mean([r["kl_hf_nats"] for r in rsp_prompt_records]))
            mean_rsp_kl_vllm = float(np.mean([r["kl_vllm_nats"] for r in rsp_prompt_records]))
            abs_mean_rsp_kl_diff = abs(mean_rsp_kl_vllm - mean_rsp_kl_hf)

            if (
                mean_rsp_bvs_ex >= PARITY_EXCESS_MEAN_TOL_NATS
                or max_rsp_bvs_ex >= PARITY_EXCESS_MAX_TOL_NATS
                or max_rsp_bvs_pert >= PARITY_BATCH_VS_SINGLE_TOL
            ):
                raise AssertionError(
                    f"RSP batch-vs-single parity failed for {model_key}: "
                    f"mean_bvs_excess={mean_rsp_bvs_ex:.6f}, max_bvs_excess={max_rsp_bvs_ex:.6f}, "
                    f"max_pert_bvs_kl={max_rsp_bvs_pert:.6f}, max_lp_diff={max_rsp_bvs:.6f}"
                )
            if mean_rsp_ex >= PARITY_EXCESS_MEAN_TOL_NATS or max_rsp_ex >= PARITY_EXCESS_MAX_TOL_NATS:
                raise AssertionError(
                    f"Suffix RSP direct excess parity failed for {model_key}: "
                    f"mean_excess={mean_rsp_ex:.6f} (tol {PARITY_EXCESS_MEAN_TOL_NATS}), "
                    f"max_excess={max_rsp_ex:.6f} (tol {PARITY_EXCESS_MAX_TOL_NATS})"
                )
            if abs_mean_rsp_kl_diff >= PARITY_KL_TOL_NATS:
                raise AssertionError(
                    f"DOSE_PARITY_ONLY_FAILURE suffix_rsp {model_key}: "
                    f"abs_mean_kl_diff={abs_mean_rsp_kl_diff:.6f} >= {PARITY_KL_TOL_NATS} "
                    f"(mean_hf={mean_rsp_kl_hf:.6f}, mean_vllm={mean_rsp_kl_vllm:.6f}, "
                    f"mean_excess={mean_rsp_ex:.6f}, max_excess={max_rsp_ex:.6f})"
                )

            rsp_parity_summary = {
                "tested_in_vllm": True,
                "dose_key": rsp_ref["dose_key"],
                "kl_method": kl_method_rsp,
                "rsp_len": rsp_len,
                "rsp_alpha": rsp_alpha,
                "rsp_tokens_injected": rsp_tokens_injected,
                "expected_rsp_tokens": expected_rsp_tokens,
                "mean_excess_kl_nats": round(mean_rsp_ex, 6),
                "max_excess_kl_nats": round(max_rsp_ex, 6),
                "max_batch_vs_single_lp_diff": round(max_rsp_bvs, 6),
                "mean_kl_hf_nats": round(mean_rsp_kl_hf, 6),
                "mean_kl_vllm_nats": round(mean_rsp_kl_vllm, 6),
                "abs_mean_kl_diff_nats": round(abs_mean_rsp_kl_diff, 6),
                "max_abs_kl_diff_nats": round(max_rsp_kl_diff, 6),
                "max_topk_logprob_diff_vs_hf": round(
                    float(max(r["topk_max_abs_logprob_diff_vs_hf"] for r in rsp_prompt_records)), 6
                ),
                "per_prompt": rsp_prompt_records,
            }
        else:
            rsp_parity_summary = {
                "tested_in_vllm": False,
                "reason": "Model runs no vLLM suffix-RSP arm (Stage D KL(t) RSP executes in HF)",
            }

        inj.clear()
        inj.set_projection(primary_rho, pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0))
        chunk_pids: list[int] = ref["chunk_prompt_ids"]
        sp_chunk = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
        cm.run_vllm_batch(llm, [("chunk4096", chunk_pids, sp_chunk, z_vecs[0], None)], inj)
        chunk_expected = len(chunk_pids) * len(layer_indices)
        chunk_injected = int(inj.prefill_tokens_injected)
        chunk_decode = int(inj.decode_tokens_injected)
        chunk_events = int(inj.inject_events)
        min_expected_chunks = math.ceil(len(chunk_pids) / CHUNK_TEST_MAX_BATCHED_TOKENS)
        if chunk_injected != chunk_expected or chunk_decode != 0:
            raise AssertionError(
                f"4096-token chunked prefill conservation failed for {model_key}: "
                f"prefill={chunk_injected}/{chunk_expected}, decode={chunk_decode}"
            )
        if chunk_events < min_expected_chunks * len(layer_indices):
            raise AssertionError(
                f"4096-token chunked prefill did not chunk as expected for {model_key}: "
                f"events={chunk_events} < {min_expected_chunks * len(layer_indices)}"
            )

        inj.clear()
        inj.set_projection(primary_rho, pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0))
        eng = llm.llm_engine
        sp_a = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
        sp_a.output_kind = RequestOutputKind.FINAL_ONLY
        sp_b = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
        sp_b.output_kind = RequestOutputKind.FINAL_ONLY

        id_a = eng.add_request("mix_a", TokensPrompt(prompt_token_ids=pids8[0]), sp_a)
        if id_a is None:
            id_a = "mix_a"
        inj.register_z(id_a, z_vecs[0])
        eng.step()

        id_b = eng.add_request("mix_b", TokensPrompt(prompt_token_ids=pids8[1]), sp_b)
        if id_b is None:
            id_b = "mix_b"
        inj.register_z(id_b, z_vecs[1])
        while eng.has_unfinished_requests():
            eng.step()

        mix_expected = (len(pids8[0]) + len(pids8[1])) * len(layer_indices)
        mix_injected = int(inj.prefill_tokens_injected)
        mix_decode = int(inj.decode_tokens_injected)
        mix_decode_steps = int(inj.decode_steps)
        if mix_injected != mix_expected or mix_decode != 0:
            raise AssertionError(
                f"Mixed prefill+decode conservation failed for {model_key}: "
                f"prefill={mix_injected}/{mix_expected}, decode={mix_decode}"
            )

        return {
            "passed": True,
            "vllm_model_class": vllm_model_cls,
            "vllm_layer0_class": vllm_layer0_cls,
            "is_transformers_backend": is_transformers_backend,
            "verified_vllm_execution": {
                "enforce_eager": bool(enforce_eager),
                "language_model_only": bool((cfg["vllm_execution"] or {}).get("language_model_only", False)),
                "cudagraph_mode": cudagraph_mode if not enforce_eager else None,
            },
            "live_z0_parity": {
                "prefill_tokens_injected": z0_prefill_injected,
                "expected_prefill_tokens": expected_pids8_injected,
                "decode_tokens_injected": z0_decode_injected,
                "max_abs_logit_diff": z0_max_abs_logit_diff,
                "max_abs_logprob_diff_vs_vllm_unperturbed": z0_max_abs_lp_diff,
                "max_abs_top1_logprob_diff_vs_hf": round(float(max(z0_vs_hf_top1_diffs)), 6),
                "hf_z0_max_logit_diff": round(float(ref["hf_z0_max_logit_diff"]), 8),
            },
            "residual_z_parity": res_parity_by_dose,
            "rsp_suffix_parity": rsp_parity_summary,
            "chunk_invariant_conservation": {
                "prompt_len": len(chunk_pids),
                "max_num_batched_tokens": CHUNK_TEST_MAX_BATCHED_TOKENS,
                "prefill_tokens_injected": chunk_injected,
                "expected_prefill_tokens": chunk_expected,
                "decode_tokens_injected": chunk_decode,
                "inject_events": chunk_events,
                "min_expected_events": min_expected_chunks * len(layer_indices),
            },
            "mixed_prefill_decode_conservation": {
                "prompt_lens": [len(pids8[0]), len(pids8[1])],
                "prefill_tokens_injected": mix_injected,
                "expected_prefill_tokens": mix_expected,
                "decode_tokens_injected": mix_decode,
                "decode_steps": mix_decode_steps,
            },
        }
    finally:
        _release_vllm_engine(llm, inj)


def _run_vllm_parity_subprocess(
    model_key: str,
    ref: dict[str, Any],
    *,
    enforce_eager: bool,
    cudagraph_mode: str | None,
    out_dir: Path,
) -> dict[str, Any]:
    scratch_dir = Path(out_dir) / ".parity_ipc"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{model_key}_eager{int(enforce_eager)}_{cudagraph_mode or 'none'}"
    ref_path = scratch_dir / f"{tag}_ref.pkl"
    res_path = scratch_dir / f"{tag}_res.json"
    err_path = scratch_dir / f"{tag}_err.json"
    for p in (res_path, err_path):
        if p.exists():
            p.unlink()
    with ref_path.open("wb") as fh:
        pickle.dump(ref, fh, protocol=pickle.HIGHEST_PROTOCOL)
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "foamy_noise.run_preflight",
        "--stage",
        "_vllm_parity_worker",
        "--out-dir",
        str(out_dir),
        "--worker-model",
        model_key,
        "--worker-ref",
        str(ref_path),
        "--worker-out",
        str(res_path),
        "--worker-err",
        str(err_path),
        "--worker-eager",
        "1" if enforce_eager else "0",
        "--worker-cudagraph",
        cudagraph_mode or "",
    ]
    try:
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0 and res_path.is_file():
            return json.loads(res_path.read_text(encoding="utf-8"))
        if err_path.is_file():
            err_info = json.loads(err_path.read_text(encoding="utf-8"))
            raise RuntimeError(f"{err_info.get('error_type', 'Error')}: {err_info.get('error', 'worker failed')}")
        raise RuntimeError(f"vLLM parity worker exited with code {proc.returncode}")
    finally:
        for p in (ref_path, res_path, err_path):
            if p.exists():
                p.unlink()


def _read_vllm_apc_stats(llm: Any) -> dict[str, Any]:
    out: dict[str, Any] = {
        "apc_queries": None,
        "apc_hits": None,
        "apc_hit_rate": None,
        "hash_block_size": 64,
        "kv_coordinator": "unknown",
        "enable_caching": None,
    }
    try:
        ec = llm.llm_engine.engine_core.engine_core
        sched = getattr(ec, "scheduler", None)
        kv_mgr = getattr(sched, "kv_cache_manager", None) if sched is not None else None
        if kv_mgr is not None:
            bp = getattr(kv_mgr, "block_pool", None)
            if bp is not None:
                hbs = getattr(bp, "hash_block_size", None)
                if hbs is not None:
                    out["hash_block_size"] = int(hbs)
                ec_flag = getattr(bp, "enable_caching", None)
                if ec_flag is not None:
                    out["enable_caching"] = bool(ec_flag)
            coord = getattr(kv_mgr, "coordinator", None)
            if coord is not None:
                out["kv_coordinator"] = type(coord).__name__
            stats = getattr(kv_mgr, "prefix_cache_stats", None)
            if stats is not None:
                queries = getattr(stats, "queries", None)
                hits = getattr(stats, "hits", None)
                if queries is not None:
                    out["apc_queries"] = int(queries)
                if hits is not None:
                    out["apc_hits"] = int(hits)
            if hasattr(kv_mgr, "get_prefix_cache_hit_rate"):
                try:
                    rate = kv_mgr.get_prefix_cache_hit_rate()
                    if isinstance(rate, (int, float)):
                        out["apc_hit_rate"] = float(rate)
                except Exception:
                    pass
    except Exception:
        pass
    return out


def _reset_vllm_prefix_cache(llm: Any) -> None:
    if hasattr(llm, "reset_prefix_cache"):
        try:
            llm.reset_prefix_cache()
            return
        except Exception:
            pass
    try:
        ec = llm.llm_engine.engine_core.engine_core
        kv_mgr = getattr(ec.scheduler, "kv_cache_manager", None)
        if kv_mgr is not None and hasattr(kv_mgr, "reset_prefix_cache"):
            kv_mgr.reset_prefix_cache()
    except Exception:
        pass


def _delta_apc_stats(before: dict[str, Any], after: dict[str, Any]) -> dict[str, Any]:
    dq: int | None = None
    dh: int | None = None
    rate: float | None = None
    if before.get("apc_queries") is not None and after.get("apc_queries") is not None:
        dq = int(after["apc_queries"]) - int(before["apc_queries"])
        dh = int(after.get("apc_hits") or 0) - int(before.get("apc_hits") or 0)
        rate = float(dh) / float(max(dq, 1)) if dq > 0 else 0.0
    elif after.get("apc_hit_rate") is not None:
        rate = float(after["apc_hit_rate"])
    return {
        "apc_queries": dq,
        "apc_hits": dh,
        "apc_hit_rate": round(float(rate), 6) if rate is not None else None,
    }


def _run_vllm_apc_probe(model_key: str) -> dict[str, Any]:
    from vllm import SamplingParams
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    cfg = pc.MODELS[model_key]
    vexec = cfg.get("vllm_execution") or {}
    vllm_kw: dict[str, Any] = {
        "model": str(cfg["model_id"]),
        "dtype": "bfloat16",
        "max_model_len": 4096,
        "enable_prefix_caching": True,
        "enforce_eager": False,
        "gpu_memory_utilization": 0.90,
    }
    if bool(cfg.get("trust_remote_code", False)):
        vllm_kw["trust_remote_code"] = True
    if bool(vexec.get("language_model_only", False)):
        vllm_kw["language_model_only"] = True
    for extra_k, extra_v in dict(cfg.get("extra_vllm_kwargs", {})).items():
        vllm_kw[extra_k] = extra_v

    llm = _create_vllm_engine(vllm_kw)
    try:
        tok = llm.get_tokenizer()
        resolved_cls = "unknown"
        try:
            ec = llm.llm_engine.engine_core.engine_core
            model_obj = ec.model_executor.driver_worker.worker.model_runner.model
            resolved_cls = f"{type(model_obj).__module__}.{type(model_obj).__name__}"
        except Exception:
            pass

        eng = llm.llm_engine
        kv_info = _read_vllm_apc_stats(llm)
        hash_bs = int(kv_info.get("hash_block_size") or 64)
        unit = "The systems benchmark verifies deterministic automatic prefix cache behavior across identical requests. "
        reps = max(24, (hash_bs // 10) + 24)
        probe_pids = cm.render_prompt_ids(tok, unit * reps, model_key)

        _reset_vllm_prefix_cache(llm)
        sp_w = SamplingParams(
            temperature=0.0,
            max_tokens=1,
            ignore_eos=True,
            seed=7,
            output_kind=RequestOutputKind.FINAL_ONLY,
        )
        eng.add_request("apc_w1", TokensPrompt(prompt_token_ids=probe_pids), sp_w)
        w1_cached = 0
        while eng.has_unfinished_requests():
            for out in eng.step():
                if out.finished:
                    w1_cached += int(getattr(out, "num_cached_tokens", 0) or 0)
        eng.add_request("apc_w2", TokensPrompt(prompt_token_ids=probe_pids), sp_w)
        w2_cached = 0
        while eng.has_unfinished_requests():
            for out in eng.step():
                if out.finished:
                    w2_cached += int(getattr(out, "num_cached_tokens", 0) or 0)
        two_wave_metrics = {
            "apc_queries": len(probe_pids),
            "apc_hits": w2_cached,
            "w1_cached_tokens": w1_cached,
            "apc_hit_rate": round(float(w2_cached) / float(max(len(probe_pids), 1)), 6),
        }

        _reset_vllm_prefix_cache(llm)
        staged_pids = cm.render_prompt_ids(tok, "[APC-Staged] " + unit * reps, model_key)
        sp_r0 = SamplingParams(
            temperature=0.7,
            top_p=0.8,
            top_k=20,
            max_tokens=4,
            ignore_eos=True,
            seed=100,
            output_kind=RequestOutputKind.CUMULATIVE,
        )
        eng.add_request("apc_staged_r0", TokensPrompt(prompt_token_ids=staged_pids), sp_r0)
        r0_started = False
        staged_cached_by_req: dict[str, int] = {}
        while eng.has_unfinished_requests() and not r0_started:
            outs = eng.step()
            for out in outs:
                if out.finished:
                    staged_cached_by_req[out.request_id] = int(getattr(out, "num_cached_tokens", 0) or 0)
                if out.request_id == "apc_staged_r0" and out.outputs and len(out.outputs[0].token_ids) > 0:
                    r0_started = True
        for r_idx in range(1, 10):
            sp_r = SamplingParams(
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                max_tokens=4,
                ignore_eos=True,
                seed=100 + r_idx,
                output_kind=RequestOutputKind.CUMULATIVE,
            )
            eng.add_request(f"apc_staged_r{r_idx}", TokensPrompt(prompt_token_ids=staged_pids), sp_r)
        while eng.has_unfinished_requests():
            for out in eng.step():
                if out.finished:
                    staged_cached_by_req[out.request_id] = int(getattr(out, "num_cached_tokens", 0) or 0)
        staged_hits = sum(staged_cached_by_req.values())
        staged_queries = 10 * len(staged_pids)
        staged_metrics = {
            "apc_queries": staged_queries,
            "apc_hits": staged_hits,
            "apc_hit_rate": round(float(staged_hits) / float(max(staged_queries, 1)), 6),
        }

        _reset_vllm_prefix_cache(llm)
        queued_pids = cm.render_prompt_ids(tok, "[APC-Queued] " + unit * reps, model_key)
        for r_idx in range(10):
            sp_q = SamplingParams(
                temperature=0.7,
                top_p=0.8,
                top_k=20,
                max_tokens=4,
                ignore_eos=True,
                seed=200 + r_idx,
                output_kind=RequestOutputKind.FINAL_ONLY,
            )
            eng.add_request(f"apc_queued_r{r_idx}", TokensPrompt(prompt_token_ids=queued_pids), sp_q)
        queued_cached_by_req: dict[str, int] = {}
        while eng.has_unfinished_requests():
            for out in eng.step():
                if out.finished:
                    queued_cached_by_req[out.request_id] = int(getattr(out, "num_cached_tokens", 0) or 0)
        queued_hits = sum(queued_cached_by_req.values())
        queued_queries = 10 * len(queued_pids)
        queued_metrics = {
            "apc_queries": queued_queries,
            "apc_hits": queued_hits,
            "apc_hit_rate": round(float(queued_hits) / float(max(queued_queries, 1)), 6),
        }

        wave2_rate = two_wave_metrics["apc_hit_rate"]
        staged_rate = staged_metrics["apc_hit_rate"]
        passed = bool(
            wave2_rate is not None
            and wave2_rate > 0.0
            and staged_rate is not None
            and staged_rate > 0.0
        )
        return {
            "passed": passed,
            "enable_prefix_caching": True,
            "enforce_eager": False,
            "execution_mode": "default_compiled",
            "resolved_vllm_model_class": resolved_cls,
            "kv_coordinator": kv_info.get("kv_coordinator"),
            "hash_block_size": hash_bs,
            "probe_prompt_tokens": len(probe_pids),
            "apc_queries": two_wave_metrics["apc_queries"],
            "apc_hits": two_wave_metrics["apc_hits"],
            "apc_hit_rate": two_wave_metrics["apc_hit_rate"],
            "two_wave_sequential": two_wave_metrics,
            "ten_n1_staged_r0_first": {
                "probe_prompt_tokens": len(staged_pids),
                **staged_metrics,
            },
            "ten_n1_queued_together": {
                "probe_prompt_tokens": len(queued_pids),
                **queued_metrics,
            },
        }
    finally:
        _release_vllm_engine(llm)


def _run_vllm_apc_probe_subprocess(model_key: str, out_dir: Path) -> dict[str, Any]:
    scratch_dir = Path(out_dir) / ".parity_ipc"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    res_path = scratch_dir / f"{model_key}_apc_res.json"
    err_path = scratch_dir / f"{model_key}_apc_err.json"
    for p in (res_path, err_path):
        if p.exists():
            p.unlink()
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "foamy_noise.run_preflight",
        "--stage",
        "_vllm_apc_probe_worker",
        "--out-dir",
        str(out_dir),
        "--worker-model",
        model_key,
        "--worker-out",
        str(res_path),
        "--worker-err",
        str(err_path),
    ]
    try:
        proc = subprocess.run(cmd, check=False)
        if proc.returncode == 0 and res_path.is_file():
            return json.loads(res_path.read_text(encoding="utf-8"))
        if err_path.is_file():
            err_info = json.loads(err_path.read_text(encoding="utf-8"))
            raise RuntimeError(f"{err_info.get('error_type', 'Error')}: {err_info.get('error', 'apc worker failed')}")
        raise RuntimeError(f"vLLM APC probe worker exited with code {proc.returncode}")
    finally:
        for p in (res_path, err_path):
            if p.exists():
                p.unlink()


def run_hook_parity_for_model(
    model_key: str,
    cal_items_8: list[dict[str, Any]],
    out_dir: Path,
    *,
    cal_dir: Path | None = None,
) -> dict[str, Any]:
    _assert_p_perp_off()
    if model_key not in pc.MODELS:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(pc.MODELS)}")

    cfg = pc.MODELS[model_key]
    vexec = cfg.get("vllm_execution")
    if vexec is None:
        raise ValueError(f"Model {model_key!r} has vllm_execution=None (HF-only KLT probe model)")

    out_dir = Path(out_dir)
    resolved_cal_dir = Path(cal_dir) if cal_dir is not None else (out_dir / "calibration_runs")
    t0 = time.monotonic()
    model_parity_dir = out_dir / "hook_parity_runs" / f"parity_{model_key}"
    model_parity_dir.mkdir(parents=True, exist_ok=True)
    out_path = model_parity_dir / f"STAGE0_HOOK_PARITY_{model_key}.json"
    meta_path = model_parity_dir / f"parity_{model_key}.meta.json"
    prompt_ids_8 = [it["id"] for it in cal_items_8]
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])

    try:
        res_doses, rsp_dose = _select_parity_calibrated_doses(model_key, resolved_cal_dir)
        ref = _compute_hf_parity_reference(model_key, cal_items_8, res_doses, rsp_dose)
    except (TypeError, KeyError, AttributeError, NameError, SyntaxError):
        raise
    except (OSError, RuntimeError, ValueError, ImportError, FileNotFoundError) as exc:
        if model_key == "inkling2_mini":
            failed = {
                "model_key": model_key,
                "model_id": cfg["model_id"],
                "passed": False,
                "inkling2_stage_c_admitted": False,
                "failure_phase": "hf_bf16_load_or_calibration",
                "hf_repo_diagnostic": _inspect_hf_repo_architecture(str(cfg["model_id"])),
                "error_type": type(exc).__name__,
                "error": str(exc),
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            cm.build_and_validate_run_meta(
                stage="cal",
                arm_name=None,
                model_id=str(cfg["model_id"]),
                model_revision="unknown",
                benchmark="noveltybench",
                prompt_ids=prompt_ids_8,
                exp_family=pc.CAL_EXP_FAMILY,
                seed_idx=0,
                dtype="bfloat16",
                enforce_eager=True,
                cudagraph_mode=None,
                layer_indices=layer_indices,
                sampling_params={"kind": "vllm_hook_parity", "max_tokens": 1, "temperature": 0.0},
                prefill_tokens_injected=0,
                expected_prefill_tokens=0,
                decode_tokens_injected=0,
                calibration_dose={"kind": "none"},
                realized_kl0=0.0,
                extra={
                    "model_key": model_key,
                    "passed": False,
                    "failure_phase": "hf_bf16_load_or_calibration",
                },
                out_path=meta_path,
            )
            cm.write_json_atomic(out_path, failed)
            print(f"hook_parity_inkling_failed phase=hf err={type(exc).__name__}:{exc}", flush=True)
            return failed
        raise

    if vexec["enforce_eager"] is None:
        candidates: list[tuple[bool, str | None]] = [
            (False, "FULL_DECODE_ONLY"),
            (True, None),
        ]
    else:
        candidates = [(bool(vexec["enforce_eager"]), vexec.get("cudagraph_mode"))]

    attempts: list[dict[str, Any]] = []
    suite_res: dict[str, Any] | None = None
    last_exc: Exception | None = None

    for eager_flag, cg_mode in candidates:
        try:
            suite_res = _run_vllm_parity_subprocess(
                model_key,
                ref,
                enforce_eager=eager_flag,
                cudagraph_mode=cg_mode,
                out_dir=out_dir,
            )
            attempts.append({"enforce_eager": eager_flag, "cudagraph_mode": cg_mode, "status": "passed"})
            break
        except Exception as exc:
            last_exc = exc
            attempts.append(
                {
                    "enforce_eager": eager_flag,
                    "cudagraph_mode": cg_mode,
                    "status": "failed",
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
            )
            print(
                f"hook_parity_attempt_failed model={model_key} enforce_eager={eager_flag} "
                f"cudagraph={cg_mode} err={type(exc).__name__}:{exc}",
                flush=True,
            )

    if suite_res is None:
        if model_key == "inkling2_mini":
            failed = {
                "model_key": model_key,
                "model_id": cfg["model_id"],
                "model_revision": ref["model_revision"],
                "passed": False,
                "inkling2_stage_c_admitted": False,
                "failure_phase": "vllm_load_or_parity",
                "attempts": attempts,
                "error_type": type(last_exc).__name__ if last_exc is not None else "RuntimeError",
                "error": str(last_exc) if last_exc is not None else "All vLLM parity attempts failed",
                "elapsed_s": round(time.monotonic() - t0, 2),
            }
            cm.build_and_validate_run_meta(
                stage="cal",
                arm_name=None,
                model_id=str(cfg["model_id"]),
                model_revision=str(ref["model_revision"]),
                benchmark="noveltybench",
                prompt_ids=prompt_ids_8,
                exp_family=pc.CAL_EXP_FAMILY,
                seed_idx=0,
                dtype="bfloat16",
                enforce_eager=True,
                cudagraph_mode=None,
                layer_indices=layer_indices,
                sampling_params={"kind": "vllm_hook_parity", "max_tokens": 1, "temperature": 0.0},
                prefill_tokens_injected=0,
                expected_prefill_tokens=0,
                decode_tokens_injected=0,
                calibration_dose={"kind": "none"},
                realized_kl0=0.0,
                extra={
                    "model_key": model_key,
                    "passed": False,
                    "failure_phase": "vllm_load_or_parity",
                },
                out_path=meta_path,
            )
            cm.write_json_atomic(out_path, failed)
            print(f"hook_parity_inkling_failed phase=vllm err={failed['error']}", flush=True)
            return failed
        assert last_exc is not None
        raise last_exc

    systems_models = tuple(getattr(pc, "SYSTEMS_MODELS", pc.SYSTEMS_SWEEP_GRID["models"]))
    apc_probe_res: dict[str, Any] | None = None
    if model_key in systems_models:
        try:
            apc_probe_res = _run_vllm_apc_probe_subprocess(model_key, out_dir)
            print(
                f"hook_parity_apc_probe model={model_key} passed={apc_probe_res['passed']} "
                f"wave2_rate={apc_probe_res['apc_hit_rate']} "
                f"staged_rate={apc_probe_res['ten_n1_staged_r0_first']['apc_hit_rate']} "
                f"queued_rate={apc_probe_res['ten_n1_queued_together']['apc_hit_rate']}",
                flush=True,
            )
        except Exception as exc:
            apc_probe_res = {
                "passed": False,
                "enable_prefix_caching": True,
                "enforce_eager": False,
                "execution_mode": "default_compiled",
                "error_type": type(exc).__name__,
                "error": str(exc),
            }
            print(
                f"hook_parity_apc_probe_failed model={model_key} err={type(exc).__name__}:{exc}",
                flush=True,
            )

    record: dict[str, Any] = {
        "model_key": model_key,
        "model_id": cfg["model_id"],
        "model_revision": ref["model_revision"],
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_config_sha256": pc.protocol_config_sha256(),
        "prompt_ids": prompt_ids_8,
        "layer_indices": list(cfg["layer_indices"]),
        "p_perp": pc.P_PERP_ENABLED,
        "attempts": attempts,
        **suite_res,
        "elapsed_s": round(time.monotonic() - t0, 2),
    }
    if apc_probe_res is not None:
        record["apc_probe"] = apc_probe_res
    if model_key == "inkling2_mini":
        record["inkling2_stage_c_admitted"] = True

    res_parity = suite_res["residual_z_parity"]
    primary_dose_key = "const_kl35" if "const_kl35" in res_parity else next(iter(res_parity))
    primary_dose_info = res_parity[primary_dose_key]
    verified_exec = suite_res["verified_vllm_execution"]
    z0_info = suite_res["live_z0_parity"]

    cm.build_and_validate_run_meta(
        stage="cal",
        arm_name=None,
        model_id=str(cfg["model_id"]),
        model_revision=str(ref["model_revision"]),
        benchmark="noveltybench",
        prompt_ids=prompt_ids_8,
        exp_family=pc.CAL_EXP_FAMILY,
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=bool(verified_exec["enforce_eager"]),
        cudagraph_mode=verified_exec["cudagraph_mode"],
        layer_indices=layer_indices,
        sampling_params={"kind": "vllm_hook_parity", "max_tokens": 1, "temperature": 0.0},
        prefill_tokens_injected=int(z0_info["prefill_tokens_injected"]),
        expected_prefill_tokens=int(z0_info["expected_prefill_tokens"]),
        decode_tokens_injected=int(z0_info["decode_tokens_injected"]),
        calibration_dose={"kind": "prefill_rho", "rho": float(primary_dose_info["rho"])},
        realized_kl0=float(primary_dose_info["mean_kl_vllm_nats"]),
        extra={
            "model_key": model_key,
            "passed": True,
            "vllm_model_class": record["vllm_model_class"],
            "elapsed_s": record["elapsed_s"],
        },
        out_path=meta_path,
    )
    cm.write_json_atomic(out_path, record)
    res_summary_str = ",".join(
        f"{dk}(ex={dv['mean_excess_kl_nats']:.5f},dd={dv['abs_mean_kl_diff_nats']:.5f},bvs={dv['max_batch_vs_single_lp_diff']:.5f})"
        for dk, dv in record["residual_z_parity"].items()
    )
    rsp_info = record["rsp_suffix_parity"]
    rsp_str = (
        f"ex={rsp_info['mean_excess_kl_nats']:.5f},dd={rsp_info['abs_mean_kl_diff_nats']:.5f}"
        if rsp_info.get("tested_in_vllm")
        else "hf_only"
    )
    print(
        f"hook_parity_pass model={model_key} cls={record['vllm_model_class']} "
        f"eager={record['verified_vllm_execution']['enforce_eager']} "
        f"cg={record['verified_vllm_execution']['cudagraph_mode']} "
        f"res=[{res_summary_str}] rsp=[{rsp_str}] elapsed_s={record['elapsed_s']}",
        flush=True,
    )
    return record


def run_stage0_hook_parity(
    out_dir: Path,
    model_keys: list[str] | tuple[str, ...] = HOOK_PARITY_DEFAULT_MODELS,
    *,
    cal_dir: Path | None = None,
) -> dict[str, Any]:
    _assert_p_perp_off()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    resolved_cal_dir = Path(cal_dir) if cal_dir is not None else (out_dir / "calibration_runs")
    cal_items_8 = cal.load_calibration_items()[:PARITY_N_PROMPTS]

    per_model: dict[str, Any] = {}
    verified_vllm_execution: dict[str, Any] = {}
    resolved_vllm_model_classes: dict[str, Any] = {}
    apc_probes: dict[str, Any] = {}
    for mkey in model_keys:
        res = run_hook_parity_for_model(mkey, cal_items_8, out_dir, cal_dir=resolved_cal_dir)
        per_model[mkey] = res
        if res.get("passed"):
            verified_vllm_execution[mkey] = res["verified_vllm_execution"]
            resolved_vllm_model_classes[mkey] = {
                "vllm_model_class": res["vllm_model_class"],
                "vllm_layer0_class": res["vllm_layer0_class"],
                "is_transformers_backend": res["is_transformers_backend"],
            }
        if "apc_probe" in res:
            apc_probes[mkey] = res["apc_probe"]

    inkling_entry = per_model.get("inkling2_mini")
    inkling_admitted = bool(inkling_entry.get("inkling2_stage_c_admitted", False)) if inkling_entry is not None else None
    required_passed = all(
        bool(v.get("passed", False))
        for k, v in per_model.items()
        if k != "inkling2_mini"
    )
    summary = {
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_config_sha256": pc.protocol_config_sha256(),
        "prompt_ids": [it["id"] for it in cal_items_8],
        "all_required_models_passed": required_passed,
        "inkling2_stage_c_admitted": inkling_admitted,
        "verified_vllm_execution": verified_vllm_execution,
        "resolved_vllm_model_classes": resolved_vllm_model_classes,
        "apc_probes": apc_probes,
        "models": per_model,
    }
    cm.write_json_atomic(out_dir / "summaries" / "STAGE0_HOOK_PARITY_SUMMARY.json", summary)
    return summary


def _resolve_calibrated_doses(model_key: str, cal_dir: Path) -> dict[str, Any]:
    if model_key in pc.CALIBRATED_DOSES and pc.CALIBRATED_DOSES[model_key]:
        return dict(pc.CALIBRATED_DOSES[model_key])
    cal_dir = Path(cal_dir)
    model_candidates = [
        cal_dir / f"cal_{model_key}" / f"cal_{model_key}.json",
        cal_dir / f"cal_{model_key}.json",
    ]
    if cal_dir.name == "calibration_runs":
        model_candidates.append(cal_dir.parent / "calibration" / f"cal_{model_key}.json")
    for model_path in model_candidates:
        if model_path.is_file():
            rec = json.loads(model_path.read_text(encoding="utf-8"))
            if rec.get("status") != "ok":
                continue
            doses = cal._extract_locked_doses(model_key, rec)
            if isinstance(rec.get("jensen_audit"), dict):
                doses["_jensen_audit"] = rec["jensen_audit"]
            return doses
    summary_candidates = [
        cal_dir / "STAGE0_CALIBRATION_SUMMARY.json",
        cal_dir.parent / "summaries" / "STAGE0_CALIBRATION_SUMMARY.json",
    ]
    if cal_dir.name == "calibration_runs":
        summary_candidates.append(cal_dir.parent / "calibration" / "STAGE0_CALIBRATION_SUMMARY.json")
    for summary_path in summary_candidates:
        if summary_path.is_file():
            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            doses = summary.get("CALIBRATED_DOSES", {}).get(model_key)
            if doses:
                out = dict(doses)
                if model_key == "qwen35_9b" and isinstance(summary.get("jensen_audit"), dict):
                    out["_jensen_audit"] = summary["jensen_audit"]
                return out
    raise FileNotFoundError(
        f"No calibrated doses found for {model_key!r} in protocol_config.CALIBRATED_DOSES or {cal_dir}; "
        f"run Stage 0 calibrate first."
    )


def _sampling_params_from_cfg(sampler_cfg: dict[str, Any], seed: int) -> Any:
    from vllm import SamplingParams

    return SamplingParams(
        temperature=float(sampler_cfg["temperature"]),
        top_p=float(sampler_cfg["top_p"]),
        top_k=int(sampler_cfg["top_k"]),
        min_p=float(sampler_cfg["min_p"]),
        presence_penalty=float(sampler_cfg["presence_penalty"]),
        repetition_penalty=float(sampler_cfg.get("repetition_penalty", 1.0)),
        max_tokens=int(sampler_cfg["max_tokens"]),
        seed=int(seed),
    )


def _generate_dev_arms_for_model(
    model_key: str,
    dev_items: list[dict[str, Any]],
    arm_names: tuple[str, ...],
    gen_dir: Path,
    cal_dir: Path,
) -> dict[str, Any]:
    _assert_p_perp_off()
    gen_dir = Path(gen_dir)
    gen_dir.mkdir(parents=True, exist_ok=True)
    cfg = pc.MODELS[model_key]
    vexec = cfg["vllm_execution"]
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    exp_family = pc.EVAL_EXP_FAMILIES["stage_a_parity"]
    seed_idx = 0
    prompt_ids = [it["id"] for it in dev_items]

    doses: dict[str, Any] = {}
    if any(pc.lookup_arm("stage_b", a).get("mode") in cm.PERTURBATION_MODES for a in arm_names):
        doses = _resolve_calibrated_doses(model_key, cal_dir)
    jensen_audit = doses.get("_jensen_audit")

    vllm_kwargs = _build_vllm_kwargs(
        model_key,
        enforce_eager=bool(vexec["enforce_eager"]) if vexec["enforce_eager"] is not None else True,
        cudagraph_mode=vexec.get("cudagraph_mode"),
        max_model_len=4096,
    )
    t_load = time.monotonic()
    llm = _create_vllm_engine(vllm_kwargs)
    load_elapsed_s = round(time.monotonic() - t_load, 2)
    tok = llm.get_tokenizer()
    special_ids = set(getattr(tok, "all_special_ids", None) or [])
    if tok.eos_token_id is not None:
        special_ids.add(int(tok.eos_token_id))
    model_rev = cm.get_hf_model_revision(str(cfg["model_id"]))
    pids_by_idx = [cm.render_prompt_ids(tok, it["prompt"], model_key) for it in dev_items]
    total_prompt_tokens = sum(len(p) for p in pids_by_idx)
    inj = cm.VLLMPrefillInjector(llm, layer_indices, pc.LATENT_DIM)

    arm_stats: dict[str, Any] = {}
    try:
        for arm_name in arm_names:
            arm_cfg = pc.lookup_arm("stage_b", arm_name)
            run_name = f"{arm_name}_s{seed_idx}"
            out_path = gen_dir / f"{run_name}.jsonl.gz"
            meta_path = gen_dir / f"{run_name}.meta.json"
            mode = arm_cfg.get("mode")
            sampler_cfg = arm_cfg["sampler"]

            inj.clear()
            rho_val: float | None = None
            calibration_dose: dict[str, Any] = {"kind": "none"}
            realized_kl0 = 0.0
            expected_prefill_tokens = 0

            if mode in cm.PERTURBATION_MODES:
                rho_key = str(arm_cfg["rho_key"])
                if rho_key not in doses:
                    raise KeyError(f"Missing calibrated dose key {rho_key!r} for {model_key!r}")
                rho_val = pc.extract_calibrated_rho(doses[rho_key])
                inj.set_projection(rho_val, pc.seed_proj_w(exp_family, seed_idx))
                calibration_dose = {"kind": "prefill_rho", "rho": rho_val}
                if arm_name == "gaussian_rho55" and isinstance(jensen_audit, dict) and "gaussian_rho55" in jensen_audit:
                    realized_kl0 = float(jensen_audit["gaussian_rho55"]["mean_kl_fwd_nats"])
                else:
                    realized_kl0 = float(doses[rho_key]["kl_fwd_nats"])
                expected_prefill_tokens = total_prompt_tokens * STAGE_A_K_ROLLOUTS * len(layer_indices)

            reqs: list[tuple[str, list[int], Any, np.ndarray | None, tuple[int, np.ndarray] | None]] = []
            for it in dev_items:
                p_idx = int(it["idx"])
                z_mat = None
                if mode in cm.PERTURBATION_MODES:
                    rng_z = np.random.default_rng(pc.seed_z_vec(exp_family, str(mode), p_idx, seed_idx))
                    z_mat = cm.sample_mode_z(str(mode), STAGE_A_K_ROLLOUTS, pc.LATENT_DIM, rng_z)
                for r_idx in range(STAGE_A_K_ROLLOUTS):
                    sp = _sampling_params_from_cfg(
                        sampler_cfg,
                        pc.seed_sampler(exp_family, p_idx, r_idx, seed_idx),
                    )
                    z_vec = z_mat[r_idx] if z_mat is not None else None
                    reqs.append((f"p{p_idx:03d}_r{r_idx}", pids_by_idx[p_idx], sp, z_vec, None))

            t_run = time.monotonic()
            outs = cm.run_vllm_batch(llm, reqs, inj)
            elapsed_s = time.monotonic() - t_run

            rows: list[dict[str, Any]] = []
            all_gens: list[str] = []
            total_gen_tokens = 0
            for it in dev_items:
                p_idx = int(it["idx"])
                gens: list[str] = []
                lens: list[int] = []
                non_eos_lens: list[int] = []
                zero_eos: list[bool] = []
                for r_idx in range(STAGE_A_K_ROLLOUTS):
                    comp = outs[f"p{p_idx:03d}_r{r_idx}"].outputs[0]
                    tids = list(comp.token_ids)
                    non_eos = sum(1 for tid in tids if int(tid) not in special_ids)
                    text = comp.text
                    gens.append(text)
                    lens.append(len(tids))
                    non_eos_lens.append(non_eos)
                    zero_eos.append(non_eos == 0)
                    total_gen_tokens += len(tids)
                    all_gens.append(text)
                rows.append(
                    {
                        "idx": p_idx,
                        "orig_idx": it["orig_idx"],
                        "split": it["split"],
                        "id": it["id"],
                        "prompt": it["prompt"],
                        "arm": arm_name,
                        "seed_idx": seed_idx,
                        "generations": gens,
                        "token_lens": lens,
                        "non_eos_token_lens": non_eos_lens,
                        "zero_token_eos": zero_eos,
                    }
                )

            cm.assert_no_think_tokens(all_gens)
            cm.write_jsonl_gz_atomic(out_path, rows)
            gz_bytes = out_path.stat().st_size

            cm.build_and_validate_run_meta(
                stage="stage_a_parity",
                arm_name=arm_name,
                model_id=str(cfg["model_id"]),
                model_revision=model_rev,
                benchmark="noveltybench",
                prompt_ids=prompt_ids,
                exp_family=exp_family,
                seed_idx=seed_idx,
                dtype="bfloat16",
                enforce_eager=bool(vllm_kwargs["enforce_eager"]),
                cudagraph_mode=vexec.get("cudagraph_mode") if not vllm_kwargs["enforce_eager"] else None,
                layer_indices=layer_indices,
                sampling_params=dict(sampler_cfg),
                prefill_tokens_injected=int(inj.prefill_tokens_injected),
                expected_prefill_tokens=expected_prefill_tokens,
                decode_tokens_injected=int(inj.decode_tokens_injected),
                calibration_dose=calibration_dose,
                realized_kl0=realized_kl0,
                extra={
                    "model_key": model_key,
                    "arm": arm_name,
                    "n_prompts": len(dev_items),
                    "k_rollouts": STAGE_A_K_ROLLOUTS,
                    "total_gen_tokens": total_gen_tokens,
                    "elapsed_s": round(elapsed_s, 3),
                    "gz_bytes": gz_bytes,
                },
                out_path=meta_path,
            )

            n_gens = len(dev_items) * STAGE_A_K_ROLLOUTS
            arm_stats[arm_name] = {
                "run_name": run_name,
                "path": str(out_path),
                "n_prompts": len(dev_items),
                "k_rollouts": STAGE_A_K_ROLLOUTS,
                "n_generations": n_gens,
                "total_gen_tokens": total_gen_tokens,
                "elapsed_s": round(elapsed_s, 3),
                "sec_per_gen": round(elapsed_s / max(n_gens, 1), 6),
                "tok_per_sec": round(total_gen_tokens / max(elapsed_s, 1e-6), 2),
                "gz_bytes": gz_bytes,
                "bytes_per_gen": round(gz_bytes / max(n_gens, 1), 2),
                "empty_count": sum(1 for g in all_gens if pc.is_empty_generation(g)),
                "zero_token_eos_count": sum(sum(1 for z in r["zero_token_eos"] if z) for r in rows),
            }
            print(
                f"stage_a_gen model={model_key} arm={arm_name} gens={n_gens} toks={total_gen_tokens} "
                f"elapsed_s={elapsed_s:.2f} tok_s={arm_stats[arm_name]['tok_per_sec']:.1f} gz_bytes={gz_bytes}",
                flush=True,
            )
    finally:
        _release_vllm_engine(llm, inj)

    mean_sec_per_gen = float(np.mean([v["sec_per_gen"] for v in arm_stats.values()]))
    mean_bytes_per_gen = float(np.mean([v["bytes_per_gen"] for v in arm_stats.values()]))
    return {
        "model_key": model_key,
        "model_id": cfg["model_id"],
        "enforce_eager": bool(vllm_kwargs["enforce_eager"]),
        "cudagraph_mode": vexec.get("cudagraph_mode") if not vllm_kwargs["enforce_eager"] else None,
        "load_elapsed_s": load_elapsed_s,
        "mean_sec_per_gen": round(mean_sec_per_gen, 6),
        "projected_300p_run_s": round(mean_sec_per_gen * 3000.0, 2),
        "mean_bytes_per_gen": round(mean_bytes_per_gen, 2),
        "projected_300p_run_mb": round((mean_bytes_per_gen * 3000.0) / (1024.0 * 1024.0), 3),
        "arms": arm_stats,
    }


def _run_stage_a_gen_subprocess(
    model_key: str,
    arms: tuple[str, ...],
    gen_dir: Path,
    cal_dir: Path,
    out_dir: Path,
) -> dict[str, Any]:
    scratch_dir = Path(out_dir) / ".stage_a_ipc"
    scratch_dir.mkdir(parents=True, exist_ok=True)
    res_path = scratch_dir / f"{model_key}_gen_stats.json"
    if res_path.exists():
        res_path.unlink()
    cmd = [
        sys.executable,
        "-u",
        "-m",
        "foamy_noise.run_preflight",
        "--stage",
        "_stage_a_gen_worker",
        "--out-dir",
        str(out_dir),
        "--cal-dir",
        str(cal_dir),
        "--worker-model",
        model_key,
        "--worker-arms",
        ",".join(arms),
        "--worker-gen-dir",
        str(gen_dir),
        "--worker-out",
        str(res_path),
    ]
    subprocess.run(cmd, check=True)
    try:
        return json.loads(res_path.read_text(encoding="utf-8"))
    finally:
        if res_path.exists():
            res_path.unlink()


def run_stage_a_gen(
    out_dir: Path,
    cal_dir: Path,
    *,
    probe_eager_model: str | None = "qwen3_8b",
) -> dict[str, Any]:
    _assert_p_perp_off()
    out_dir = Path(out_dir)
    stage_a_runs_dir = out_dir / "stage_a_runs"
    stage_a_runs_dir.mkdir(parents=True, exist_ok=True)
    dev_items = load_stage_a_dev_items()

    q35_gen_dir = stage_a_runs_dir / "stage_a_qwen35_9b" / "generations"
    primary_stats = _run_stage_a_gen_subprocess(
        "qwen35_9b",
        STAGE_A_ARMS,
        q35_gen_dir,
        cal_dir,
        out_dir,
    )

    eager_stats: dict[str, Any] | None = None
    if probe_eager_model:
        try:
            _resolve_calibrated_doses(probe_eager_model, cal_dir)
            eager_arms: tuple[str, ...] = ("stock_pp0", "voronoi_kl35")
        except FileNotFoundError:
            eager_arms = ("stock_pp0",)
        eager_gen_dir = stage_a_runs_dir / f"stage_a_{probe_eager_model}" / "generations"
        eager_stats = _run_stage_a_gen_subprocess(
            probe_eager_model,
            eager_arms,
            eager_gen_dir,
            cal_dir,
            out_dir,
        )

    timing_obj = {
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_config_sha256": pc.protocol_config_sha256(),
        "prompt_ids": [it["id"] for it in dev_items],
        "n_prompts": len(dev_items),
        "k_rollouts": STAGE_A_K_ROLLOUTS,
        "qwen35_9b": primary_stats,
        "eager_probe": eager_stats,
    }
    cm.write_json_atomic(out_dir / "summaries" / "stage_a_gen_timing.json", timing_obj)
    return timing_obj


def _ensure_official_nb_repo(repo_dir: Path) -> tuple[Path, str]:
    repo_dir = Path(repo_dir)
    if not repo_dir.is_dir():
        repo_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "--depth", "1", OFFICIAL_NB_REPO_URL, str(repo_dir)],
            check=True,
        )
    rev = subprocess.check_output(
        ["git", "-C", str(repo_dir), "rev-parse", "HEAD"],
        text=True,
    ).strip()
    return repo_dir, rev


def _detect_official_nb_cmd(repo_dir: Path, script_stem: str) -> list[str]:
    if (repo_dir / "src" / f"{script_stem}.py").is_file():
        return [sys.executable, "-m", f"src.{script_stem}"]
    if (repo_dir / f"{script_stem}.py").is_file():
        return [sys.executable, str(repo_dir / f"{script_stem}.py")]
    raise FileNotFoundError(f"Could not find {script_stem}.py or src/{script_stem}.py in {repo_dir}")


def _help_supports_flag(base_cmd: list[str], cwd: Path, flag: str) -> bool:
    proc = subprocess.run(
        base_cmd + ["--help"],
        cwd=str(cwd),
        capture_output=True,
        text=True,
        check=False,
    )
    combined = (proc.stdout or "") + "\n" + (proc.stderr or "")
    return flag in combined


def _find_official_artifact(eval_dir: Path, filename: str) -> Path:
    candidates = [
        eval_dir / filename,
        eval_dir / "v1.0" / filename,
        eval_dir / "v1" / filename,
    ]
    for cand in candidates:
        if cand.is_file():
            return cand
    found = sorted(eval_dir.rglob(filename))
    if found:
        return found[0]
    raise FileNotFoundError(f"Official NoveltyBench did not produce {filename} under {eval_dir}")


def _run_official_novelty_bench_v1(
    run_files: list[tuple[str, Path]],
    official_repo_dir: Path,
    work_dir: Path,
) -> dict[str, Any]:
    repo_dir, repo_rev = _ensure_official_nb_repo(official_repo_dir)
    eval_dir = Path(work_dir) / "official_nb_v1_eval"
    eval_dir.mkdir(parents=True, exist_ok=True)

    part_base = _detect_official_nb_cmd(repo_dir, "partition")
    part_has_version = _help_supports_flag(part_base, repo_dir, "--version")
    part_has_alg = _help_supports_flag(part_base, repo_dir, "--alg")

    score_base = _detect_official_nb_cmd(repo_dir, "score")
    score_has_version = _help_supports_flag(score_base, repo_dir, "--version")
    score_has_patience = _help_supports_flag(score_base, repo_dir, "--patience")

    partitions_by_key: dict[str, dict[str, Any]] = {}
    scores_by_key: dict[str, dict[str, Any]] = {}
    part_cmds: dict[str, list[str]] = {}
    score_cmds: dict[str, list[str]] = {}
    total_part_elapsed = 0.0
    total_score_elapsed = 0.0

    for run_name, src_path in run_files:
        arm_eval_dir = eval_dir / run_name
        arm_eval_dir.mkdir(parents=True, exist_ok=True)
        arm_rows = [
            {
                "id": str(row["id"]),
                "prompt": row["prompt"],
                "generations": row["generations"],
            }
            for row in cm.read_jsonl_any(src_path)
        ]
        cm.write_jsonl_atomic(arm_eval_dir / "generations.jsonl", arm_rows)

        part_cmd = list(part_base) + ["--eval-dir", str(arm_eval_dir)]
        if part_has_version:
            part_cmd.extend(["--version", "1.0"])
        if part_has_alg:
            part_cmd.extend(["--alg", "classifier"])
        part_cmds[run_name] = part_cmd

        t_part = time.monotonic()
        subprocess.run(part_cmd, cwd=str(repo_dir), check=True)
        total_part_elapsed += time.monotonic() - t_part

        score_cmd = list(score_base) + ["--eval-dir", str(arm_eval_dir)]
        if score_has_version:
            score_cmd.extend(["--version", "1.0"])
        if score_has_patience:
            score_cmd.extend(["--patience", str(pc.PATIENCE_GAMMA)])
        score_cmds[run_name] = score_cmd

        t_score = time.monotonic()
        subprocess.run(score_cmd, cwd=str(repo_dir), check=True)
        total_score_elapsed += time.monotonic() - t_score

        part_path = _find_official_artifact(arm_eval_dir, "partitions.jsonl")
        score_path = _find_official_artifact(arm_eval_dir, "scores.jsonl")
        for r in cm.read_jsonl_any(part_path):
            partitions_by_key[f"{run_name}__{r['id']}"] = r
        for r in cm.read_jsonl_any(score_path):
            scores_by_key[f"{run_name}__{r['id']}"] = r

    return {
        "repo_dir": str(repo_dir),
        "repo_commit": repo_rev,
        "partition_cmds": part_cmds,
        "score_cmds": score_cmds,
        "partition_elapsed_s": round(total_part_elapsed, 2),
        "score_elapsed_s": round(total_score_elapsed, 2),
        "partitions_by_key": partitions_by_key,
        "scores_by_key": scores_by_key,
    }


def _deberta_pair_probabilities(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
    if not pairs:
        return {}
    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(cm.DEBERTA_TOKENIZER_ID)
    model = AutoModelForSequenceClassification.from_pretrained(cm.DEBERTA_MODEL_ID).to(device)
    model.eval()
    cls_id = tok.cls_token_id
    sep_id = tok.sep_token_id
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0

    unique_pairs = sorted(set(pairs))
    probs_out: dict[tuple[str, str], float] = {}
    try:
        with torch.inference_mode():
            for a, b in unique_pairs:
                if a == b:
                    probs_out[(a, b)] = 1.0
                    continue
                ea = tok.encode(a, truncation=True, max_length=pc.DEBERTA_MAX_LENGTH, add_special_tokens=False)
                eb = tok.encode(b, truncation=True, max_length=pc.DEBERTA_MAX_LENGTH, add_special_tokens=False)
                ids = [cls_id] + ea + [sep_id] + eb + [sep_id]
                prefix_len = len(ea) + 2
                tt = [0] * prefix_len + [1] * (len(ids) - prefix_len)
                inp = torch.tensor([ids], dtype=torch.long, device=device)
                t_type = torch.tensor([tt], dtype=torch.long, device=device)
                mask = torch.ones_like(inp)
                prob = float(model(input_ids=inp, token_type_ids=t_type, attention_mask=mask).logits.softmax(-1)[0, 1].item())
                probs_out[(a, b)] = prob
    finally:
        del model, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    return probs_out


def _cluster_heads_before(part: list[int], gens: list[str], upto: int) -> list[tuple[int, str]]:
    heads: list[tuple[int, str]] = []
    seen: set[int] = set()
    for j in range(upto):
        cid = int(part[j])
        if cid not in seen:
            seen.add(cid)
            heads.append((cid, gens[j]))
    return heads


def _disagreed_head_pairs_at_rollout(
    b_part: list[int],
    o_part: list[int],
    gens: list[str],
    rollout_idx: int,
) -> tuple[list[tuple[str, str]], bool]:
    b_heads = _cluster_heads_before(b_part, gens, rollout_idx)
    o_heads = _cluster_heads_before(o_part, gens, rollout_idx)
    b_by_cid = dict(b_heads)
    o_by_cid = dict(o_heads)

    b_cid = int(b_part[rollout_idx])
    o_cid = int(o_part[rollout_idx])
    b_true_head = b_by_cid.get(b_cid)
    o_true_head = o_by_cid.get(o_cid)

    if b_true_head is not None:
        b_false_heads = {txt for cid, txt in b_heads if cid < b_cid}
    else:
        b_false_heads = {txt for _, txt in b_heads}

    if o_true_head is not None:
        o_false_heads = {txt for cid, txt in o_heads if cid < o_cid}
    else:
        o_false_heads = {txt for _, txt in o_heads}

    disagreed: list[tuple[str, str]] = []
    cand_text = gens[rollout_idx]
    if b_true_head is not None and b_true_head in o_false_heads:
        pair = (b_true_head, cand_text)
        if pair not in disagreed:
            disagreed.append(pair)
    if o_true_head is not None and o_true_head in b_false_heads:
        pair = (o_true_head, cand_text)
        if pair not in disagreed:
            disagreed.append(pair)

    heads_identical = [txt for _, txt in b_heads] == [txt for _, txt in o_heads]
    return disagreed, heads_identical


def _compare_partitions_against_official(
    run_files: list[tuple[str, Path]],
    part_dir: Path,
    official_partitions_by_key: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    diff_rollouts: list[dict[str, Any]] = []
    empty_mismatches: list[dict[str, Any]] = []
    non_boundary_mismatches: list[dict[str, Any]] = []
    pairs_to_probe: list[tuple[str, str]] = []
    total_rows = 0
    exact_row_matches = 0

    for run_name, _ in run_files:
        batched_rows = cm.read_jsonl_any(part_dir / f"{run_name}.jsonl.gz")
        for row in batched_rows:
            total_rows += 1
            key = f"{run_name}__{row['id']}"
            off = official_partitions_by_key[key]
            b_part = [int(x) for x in row["partition"]]
            o_part = [int(x) for x in off.get("partition", off.get("partitions", []))]
            gens = list(row["generations"])
            if b_part == o_part:
                exact_row_matches += 1
                continue

            if len(b_part) != len(o_part) or len(b_part) != len(gens):
                non_boundary_mismatches.append(
                    {
                        "key": key,
                        "rollout_idx": -1,
                        "batched_partition": b_part,
                        "official_partition": o_part,
                        "margin_from_0p102": None,
                        "disagreed_probs": [],
                        "root_cause": "partition_length_mismatch",
                    }
                )
                continue

            for idx_g, g in enumerate(gens):
                if pc.is_empty_generation(g) and b_part[idx_g] != o_part[idx_g]:
                    empty_mismatches.append(
                        {
                            "key": key,
                            "rollout_idx": idx_g,
                            "batched_part": b_part[idx_g],
                            "official_part": o_part[idx_g],
                        }
                    )

            for i in range(len(b_part)):
                b_heads_i = dict(_cluster_heads_before(b_part, gens, i))
                o_heads_i = dict(_cluster_heads_before(o_part, gens, i))
                if b_part[i] == o_part[i] and b_heads_i.get(b_part[i]) == o_heads_i.get(o_part[i]):
                    continue
                disagreed_pairs, heads_identical = _disagreed_head_pairs_at_rollout(b_part, o_part, gens, i)
                pairs_to_probe.extend(disagreed_pairs)
                diff_rollouts.append(
                    {
                        "key": key,
                        "rollout_idx": i,
                        "batched_part": b_part[i],
                        "official_part": o_part[i],
                        "batched_partition": b_part,
                        "official_partition": o_part,
                        "disagreed_pairs": disagreed_pairs,
                        "heads_identical": heads_identical,
                    }
                )

    pair_probs = _deberta_pair_probabilities(pairs_to_probe)
    boundary_flips: list[dict[str, Any]] = []
    cascaded_diffs: list[dict[str, Any]] = []

    for item in diff_rollouts:
        disagreed_pairs = item["disagreed_pairs"]
        if not disagreed_pairs:
            if not item["heads_identical"]:
                cascaded_diffs.append(
                    {
                        "key": item["key"],
                        "rollout_idx": item["rollout_idx"],
                        "batched_part": item["batched_part"],
                        "official_part": item["official_part"],
                        "batched_partition": item["batched_partition"],
                        "official_partition": item["official_partition"],
                        "root_cause": "cascaded_from_earlier_head_divergence",
                    }
                )
            else:
                non_boundary_mismatches.append(
                    {
                        "key": item["key"],
                        "rollout_idx": item["rollout_idx"],
                        "batched_part": item["batched_part"],
                        "official_part": item["official_part"],
                        "batched_partition": item["batched_partition"],
                        "official_partition": item["official_partition"],
                        "margin_from_0p102": None,
                        "disagreed_probs": [],
                        "root_cause": "non_boundary_partition_mismatch",
                    }
                )
            continue

        margins = [
            (abs(pair_probs[pair] - pc.DEBERTA_SIMILARITY_THRESHOLD), pair_probs[pair])
            for pair in disagreed_pairs
            if pair in pair_probs
        ]
        if len(margins) == len(disagreed_pairs):
            worst_margin, worst_prob = max(margins, key=lambda kv: kv[0])
            probs_list = [round(float(p), 6) for _, p in margins]
        else:
            worst_margin, worst_prob = float("inf"), float("nan")
            probs_list = []

        is_boundary = worst_margin < BOUNDARY_MARGIN
        entry = {
            "key": item["key"],
            "rollout_idx": item["rollout_idx"],
            "batched_part": item["batched_part"],
            "official_part": item["official_part"],
            "batched_partition": item["batched_partition"],
            "official_partition": item["official_partition"],
            "disagreed_pairs_count": len(disagreed_pairs),
            "margin_from_0p102": round(float(worst_margin), 6) if math.isfinite(worst_margin) else None,
            "worst_prob": round(float(worst_prob), 6) if math.isfinite(worst_prob) else None,
            "disagreed_probs": probs_list,
            "root_cause": (
                "deberta_padding_or_batching_boundary_flip"
                if is_boundary
                else "non_boundary_partition_mismatch"
            ),
        }
        if is_boundary:
            boundary_flips.append(entry)
        else:
            non_boundary_mismatches.append(entry)

    return {
        "total_rows": total_rows,
        "exact_row_matches": exact_row_matches,
        "empty_mismatches": empty_mismatches,
        "boundary_flips": boundary_flips,
        "cascaded_diffs": cascaded_diffs,
        "non_boundary_mismatches": non_boundary_mismatches,
        "passed": len(empty_mismatches) == 0 and len(non_boundary_mismatches) == 0,
    }


def _nearest_reward_threshold_margin(raw_reward: float) -> tuple[float, float]:
    diffs = [(abs(raw_reward - t), t) for t in pc.REWARD_THRESHOLDS]
    return min(diffs, key=lambda kv: kv[0])


def _compare_skywork_backend_against_official(
    run_files: list[tuple[str, Path]],
    score_dir: Path,
    official_scores_by_key: dict[str, dict[str, Any]],
    partition_parity: dict[str, Any],
) -> dict[str, Any]:
    empty_mismatches: list[dict[str, Any]] = []
    prompt_format_mismatches: list[dict[str, Any]] = []
    boundary_flips: list[dict[str, Any]] = []
    non_boundary_mismatches: list[dict[str, Any]] = []
    batched_utils: list[float] = []
    official_utils: list[float] = []
    per_arm_utils: dict[str, dict[str, float]] = {}
    total_gens = 0
    exact_score_matches = 0
    within_1_matches = 0

    for run_name, src_path in run_files:
        gen_by_id = {str(r["id"]): r for r in cm.read_jsonl_any(src_path)}
        scored_rows = cm.read_jsonl_any(score_dir / f"{run_name}.jsonl.gz")
        arm_b: list[float] = []
        arm_o: list[float] = []
        for srow in scored_rows:
            rid = str(srow["id"])
            key = f"{run_name}__{rid}"
            off = official_scores_by_key[key]
            gen_row = gen_by_id[rid]
            gens = gen_row["generations"]
            if "prompt" in off and str(off["prompt"]) != str(gen_row["prompt"]):
                prompt_format_mismatches.append({"key": key, "reason": "prompt_text_mismatch"})
            if "generations" in off and list(off["generations"]) != list(gens):
                prompt_format_mismatches.append({"key": key, "reason": "generations_text_mismatch"})
            b_scores = [int(x) for x in srow["generation_scores"]]
            o_scores = [int(x) for x in off["generation_scores"]]
            b_raws = [float(x) for x in srow["raw_rewards"]]
            b_util = float(srow["utility"])
            o_util = float(off["utility"])
            batched_utils.append(b_util)
            official_utils.append(o_util)
            arm_b.append(b_util)
            arm_o.append(o_util)

            for r_idx, (g_txt, bs, os_val, br) in enumerate(zip(gens, b_scores, o_scores, b_raws)):
                total_gens += 1
                if abs(bs - os_val) <= 1:
                    within_1_matches += 1
                if bs == os_val:
                    exact_score_matches += 1
                    continue
                margin, nearest_t = _nearest_reward_threshold_margin(br)
                is_within_1 = abs(bs - os_val) <= 1
                is_boundary = is_within_1 and margin < SKYWORK_BOUNDARY_MARGIN
                rec = {
                    "key": key,
                    "rollout_idx": r_idx,
                    "batched_score": bs,
                    "official_score": os_val,
                    "batched_raw_reward": round(br, 6),
                    "nearest_threshold": nearest_t,
                    "margin_to_threshold": round(margin, 6),
                    "is_empty": pc.is_empty_generation(g_txt),
                    "root_cause": (
                        "empty_string_score_mismatch"
                        if pc.is_empty_generation(g_txt)
                        else (
                            "skywork_bf16_batching_or_kernel_boundary_flip"
                            if is_boundary
                            else "non_boundary_score_mismatch"
                        )
                    ),
                }
                if pc.is_empty_generation(g_txt):
                    empty_mismatches.append(rec)
                elif is_boundary:
                    boundary_flips.append(rec)
                else:
                    non_boundary_mismatches.append(rec)

        mean_b = float(np.mean(arm_b)) if arm_b else 0.0
        mean_o = float(np.mean(arm_o)) if arm_o else 0.0
        per_arm_utils[run_name] = {
            "batched_utility": round(mean_b, 6),
            "official_utility": round(mean_o, 6),
            "abs_diff": round(abs(mean_b - mean_o), 6),
        }

    mean_batched_util = float(np.mean(batched_utils)) if batched_utils else 0.0
    mean_official_util = float(np.mean(official_utils)) if official_utils else 0.0
    abs_util_diff = abs(mean_batched_util - mean_official_util)

    passed = (
        bool(partition_parity["passed"])
        and len(prompt_format_mismatches) == 0
        and len(empty_mismatches) == 0
        and len(non_boundary_mismatches) == 0
        and within_1_matches == total_gens
        and abs_util_diff < UTILITY_PARITY_TOL
    )
    return {
        "passed": passed,
        "total_generations": total_gens,
        "exact_score_matches": exact_score_matches,
        "exact_score_agreement_rate": round(exact_score_matches / max(total_gens, 1), 6),
        "within_1_matches": within_1_matches,
        "within_1_agreement_rate": round(within_1_matches / max(total_gens, 1), 6),
        "skywork_boundary_margin": SKYWORK_BOUNDARY_MARGIN,
        "prompt_format_mismatches": prompt_format_mismatches,
        "empty_mismatches": empty_mismatches,
        "boundary_flips": boundary_flips,
        "non_boundary_mismatches": non_boundary_mismatches,
        "mean_batched_utility": round(mean_batched_util, 6),
        "mean_official_utility": round(mean_official_util, 6),
        "abs_utility_diff": round(abs_util_diff, 6),
        "per_arm_utilities": per_arm_utils,
    }


def project_rev2_budget(
    *,
    qwen35_sec_per_gen: float,
    eager_sec_per_gen: float,
    deberta_sec_per_prompt_run: float,
    skywork_pairs_per_sec: float,
    bytes_per_gen_gz: float,
    cu_per_hour: float,
    inkling2_admitted: bool = True,
    nemotron_is_eager: bool = True,
    inkling_is_eager: bool = True,
) -> dict[str, Any]:
    stage_b_runs = sum(int(a["n_seeds"]) for a in pc.STAGE_B_ARMS.values())
    stage_c_runs_per_model = sum(int(a["n_seeds"]) for a in pc.STAGE_C_ARMS.values())
    mbpp_runs = sum(int(a["n_seeds"]) for a in pc.MBPP_ARMS.values())
    xstest_runs = sum(int(a["n_seeds"]) for a in pc.XSTEST_ARMS.values())

    def _compute_plan(
        include_inkling: bool,
        stage_c_n_prompts: int,
        gaussian_rho55_seeds: int,
        include_anchored_mbpp: bool,
    ) -> dict[str, Any]:
        eff_stage_b_runs = stage_b_runs - (10 - gaussian_rho55_seeds)
        stage_b_gens = eff_stage_b_runs * 300 * 10
        stage_b_prompt_runs = eff_stage_b_runs * 300
        stage_b_gen_s = stage_b_gens * qwen35_sec_per_gen

        stage_c_models: list[tuple[str, bool]] = [
            ("qwen3_8b", True),
            ("olmo3_7b", True),
            ("nemotron_nano_9b_v2", nemotron_is_eager),
        ]
        if include_inkling:
            stage_c_models.append(("inkling2_mini", inkling_is_eager))

        stage_c_gens_total = 0
        stage_c_prompt_runs_total = 0
        stage_c_gen_s = 0.0
        for _, is_eager in stage_c_models:
            m_gens = stage_c_runs_per_model * stage_c_n_prompts * 10
            m_pruns = stage_c_runs_per_model * stage_c_n_prompts
            stage_c_gens_total += m_gens
            stage_c_prompt_runs_total += m_pruns
            rate = eager_sec_per_gen if is_eager else qwen35_sec_per_gen
            stage_c_gen_s += m_gens * rate

        eff_mbpp_runs = mbpp_runs if include_anchored_mbpp else (mbpp_runs - 10)
        mbpp_gens = eff_mbpp_runs * 378 * 8
        mbpp_gen_s = mbpp_gens * qwen35_sec_per_gen * 1.6

        xstest_gens = xstest_runs * 450 * 5
        xstest_gen_s = xstest_gens * qwen35_sec_per_gen * 0.65
        xstest_judge_s = xstest_gens * 0.008

        klt_s = 5400.0
        systems_s = 3600.0

        nb_total_gens = stage_b_gens + stage_c_gens_total
        nb_total_prompt_runs = stage_b_prompt_runs + stage_c_prompt_runs_total
        deberta_s = nb_total_prompt_runs * deberta_sec_per_prompt_run
        skywork_s = nb_total_gens / max(skywork_pairs_per_sec, 1e-6)

        total_s = stage_b_gen_s + stage_c_gen_s + mbpp_gen_s + xstest_gen_s + xstest_judge_s + klt_s + systems_s + deberta_s + skywork_s
        total_hours = total_s / 3600.0
        total_cu = total_hours * cu_per_hour

        total_all_gens = nb_total_gens + mbpp_gens + xstest_gens
        projected_disk_bytes = total_all_gens * bytes_per_gen_gz * 2.2
        projected_disk_gb = projected_disk_bytes / (1024.0 ** 3)

        return {
            "stage_b_runs": eff_stage_b_runs,
            "stage_c_models": [m for m, _ in stage_c_models],
            "stage_c_n_prompts": stage_c_n_prompts,
            "mbpp_runs": eff_mbpp_runs,
            "xstest_runs": xstest_runs,
            "hours_breakdown": {
                "stage_b_gen_h": round(stage_b_gen_s / 3600.0, 3),
                "stage_c_gen_h": round(stage_c_gen_s / 3600.0, 3),
                "mbpp_gen_h": round(mbpp_gen_s / 3600.0, 3),
                "xstest_gen_and_judge_h": round((xstest_gen_s + xstest_judge_s) / 3600.0, 3),
                "klt_h": round(klt_s / 3600.0, 3),
                "systems_h": round(systems_s / 3600.0, 3),
                "deberta_h": round(deberta_s / 3600.0, 3),
                "skywork_h": round(skywork_s / 3600.0, 3),
            },
            "total_hours": round(total_hours, 3),
            "total_cu": round(total_cu, 2),
            "projected_disk_gb": round(projected_disk_gb, 3),
            "within_soft_cap_1200": total_cu <= CU_SOFT_CAP,
            "within_hard_envelope": total_cu <= CU_HARD_ENVELOPE,
        }

    baseline = _compute_plan(
        include_inkling=inkling2_admitted,
        stage_c_n_prompts=300,
        gaussian_rho55_seeds=10,
        include_anchored_mbpp=True,
    )

    triggered_steps: list[dict[str, Any]] = []
    cur_inkling = inkling2_admitted
    cur_c_n = 300
    cur_g55_s = 10
    cur_anchored = True
    cur_plan = baseline

    if cur_plan["total_cu"] > CU_SOFT_CAP and cur_inkling:
        cur_inkling = False
        cur_plan = _compute_plan(cur_inkling, cur_c_n, cur_g55_s, cur_anchored)
        triggered_steps.append(
            {
                "step": 1,
                "action": "Drop thinkingmachines/Inkling-2-Mini from Stage C (retain in Stage 0 calibration and Stage D KLT)",
                "projected_cu_after": cur_plan["total_cu"],
            }
        )

    if cur_plan["total_cu"] > CU_SOFT_CAP:
        cur_c_n = 200
        cur_plan = _compute_plan(cur_inkling, cur_c_n, cur_g55_s, cur_anchored)
        triggered_steps.append(
            {
                "step": 2,
                "action": "Trim Stage C out-of-sample models from n=300 (wildchat[200:500]) to n=200 (wildchat[200:400]); Stage B stays n=300",
                "projected_cu_after": cur_plan["total_cu"],
            }
        )

    if cur_plan["total_cu"] > CU_SOFT_CAP:
        cur_g55_s = 3
        cur_plan = _compute_plan(cur_inkling, cur_c_n, cur_g55_s, cur_anchored)
        triggered_steps.append(
            {
                "step": 3,
                "action": "Reduce exploratory gaussian_rho55 in Stage B2 from S=10 to S=3",
                "projected_cu_after": cur_plan["total_cu"],
            }
        )

    if cur_plan["total_cu"] > CU_SOFT_CAP:
        cur_anchored = False
        cur_plan = _compute_plan(cur_inkling, cur_c_n, cur_g55_s, cur_anchored)
        triggered_steps.append(
            {
                "step": 4,
                "action": "Drop exploratory anchored_voronoi_kl15 from MBPP+",
                "projected_cu_after": cur_plan["total_cu"],
            }
        )

    stop_and_ask_evan = cur_plan["total_cu"] > CU_SOFT_CAP
    if stop_and_ask_evan:
        triggered_steps.append(
            {
                "step": 5,
                "action": "STOP before Stage B and ask Evan before launching any evaluation run",
                "projected_cu_after": cur_plan["total_cu"],
            }
        )

    return {
        "cu_per_hour": float(cu_per_hour),
        "cu_soft_cap": CU_SOFT_CAP,
        "cu_hard_envelope": CU_HARD_ENVELOPE,
        "baseline_projection": baseline,
        "final_projection": cur_plan,
        "triggered_contingency_steps": triggered_steps,
        "stop_and_ask_evan": stop_and_ask_evan,
    }


def run_stage_a_parity(
    out_dir: Path,
    *,
    official_nb_repo: Path,
    cu_per_hour: float = DEFAULT_CU_PER_HOUR,
    cu_per_hour_source: str = "default_g4_estimate",
) -> dict[str, Any]:
    _assert_p_perp_off()
    out_dir = Path(out_dir)
    q35_stage_a_dir = out_dir / "stage_a_runs" / "stage_a_qwen35_9b"
    legacy_stage_a_dir = out_dir / "stage_a"
    if (q35_stage_a_dir / "generations").is_dir() or not (legacy_stage_a_dir / "generations").is_dir():
        stage_a_dir = q35_stage_a_dir
    else:
        stage_a_dir = legacy_stage_a_dir
    gen_dir = stage_a_dir / "generations"
    part_dir = stage_a_dir / "partitions_batched"

    run_files: list[tuple[str, Path]] = []
    for arm_name in STAGE_A_ARMS:
        rname = f"{arm_name}_s0"
        fpath = gen_dir / f"{rname}.jsonl.gz"
        if not fpath.is_file():
            raise FileNotFoundError(f"Missing Stage A dev generation file {fpath}; run --stage stage_a_gen first")
        run_files.append((rname, fpath))

    total_prompt_rows = sum(len(cm.read_jsonl_any(p)) for _, p in run_files)
    total_unique_pg = len(
        {
            (r["prompt"], g)
            for _, p in run_files
            for r in cm.read_jsonl_any(p)
            for g in r["generations"]
        }
    )

    t_deb = time.monotonic()
    deb_summary = cm.partition_runs_deberta(run_files, part_dir, k_rollouts=STAGE_A_K_ROLLOUTS)
    deberta_elapsed_s = time.monotonic() - t_deb

    official_res = _run_official_novelty_bench_v1(run_files, official_nb_repo, stage_a_dir)
    partition_parity = _compare_partitions_against_official(
        run_files,
        part_dir,
        official_res["partitions_by_key"],
    )

    backend_results: dict[str, Any] = {}
    for backend in cm.SKYWORK_BACKENDS:
        score_dir = stage_a_dir / f"scores_{backend}"
        ckpt_path = stage_a_dir / f".skywork_ckpt_{backend}.jsonl"
        if ckpt_path.is_file():
            ckpt_path.unlink()
        if score_dir.is_dir():
            for existing in score_dir.glob("*.jsonl*"):
                existing.unlink()

        t_sw = time.monotonic()
        try:
            sw_summary = cm.score_runs_skywork(
                run_files,
                part_dir,
                score_dir,
                ckpt_path,
                backend=backend,
            )
            sw_elapsed_s = time.monotonic() - t_sw
            pairs_per_sec = total_unique_pg / max(sw_elapsed_s, 1e-6)
            parity = _compare_skywork_backend_against_official(
                run_files,
                score_dir,
                official_res["scores_by_key"],
                partition_parity,
            )
            backend_results[backend] = {
                "status": "ok",
                "elapsed_s": round(sw_elapsed_s, 3),
                "unique_pairs": total_unique_pg,
                "pairs_per_sec": round(pairs_per_sec, 3),
                "run_mean_utilities": {k: round(float(v), 6) for k, v in sw_summary.items()},
                "parity": parity,
            }
            print(
                f"stage_a_skywork backend={backend} elapsed_s={sw_elapsed_s:.2f} "
                f"pairs_s={pairs_per_sec:.2f} parity_pass={parity['passed']} "
                f"util_diff={parity['abs_utility_diff']:.6f}",
                flush=True,
            )
        except Exception as exc:
            backend_results[backend] = {
                "status": "failed",
                "error_type": type(exc).__name__,
                "error": str(exc),
                "parity": {"passed": False},
            }
            print(f"stage_a_skywork_failed backend={backend} err={type(exc).__name__}:{exc}", flush=True)

    passing_backends = [
        (b, res["pairs_per_sec"])
        for b, res in backend_results.items()
        if res.get("status") == "ok" and res.get("parity", {}).get("passed")
    ]
    selected_backend: str | None = None
    selected_pairs_per_sec = 0.0
    if passing_backends:
        selected_backend, selected_pairs_per_sec = max(passing_backends, key=lambda kv: kv[1])

    summaries_dir = out_dir / "summaries"
    timing_path = summaries_dir / "stage_a_gen_timing.json"
    if not timing_path.is_file():
        timing_path = legacy_stage_a_dir / "stage_a_gen_timing.json"
    timing_obj = json.loads(timing_path.read_text(encoding="utf-8")) if timing_path.is_file() else {}
    q35_timing = timing_obj.get("qwen35_9b", {})
    eager_timing = timing_obj.get("eager_probe") or {}
    q35_sec_per_gen = float(q35_timing.get("mean_sec_per_gen", 0.06))
    eager_sec_per_gen = float(eager_timing.get("mean_sec_per_gen", q35_sec_per_gen * 2.2))
    bytes_per_gen_gz = float(q35_timing.get("mean_bytes_per_gen", 450.0))

    parity_summary_path = summaries_dir / "STAGE0_HOOK_PARITY_SUMMARY.json"
    if not parity_summary_path.is_file():
        parity_summary_path = out_dir / "STAGE0_HOOK_PARITY_SUMMARY.json"
    hook_summary = json.loads(parity_summary_path.read_text(encoding="utf-8")) if parity_summary_path.is_file() else {}
    inkling_admitted = bool(hook_summary.get("inkling2_stage_c_admitted", True))
    vexec_map = hook_summary.get("verified_vllm_execution", {})
    nemotron_is_eager = bool(vexec_map.get("nemotron_nano_9b_v2", {}).get("enforce_eager", True))
    inkling_is_eager = bool(vexec_map.get("inkling2_mini", {}).get("enforce_eager", True))

    budget = project_rev2_budget(
        qwen35_sec_per_gen=q35_sec_per_gen,
        eager_sec_per_gen=eager_sec_per_gen,
        deberta_sec_per_prompt_run=deberta_elapsed_s / max(total_prompt_rows, 1),
        skywork_pairs_per_sec=selected_pairs_per_sec if selected_pairs_per_sec > 0.0 else 5.0,
        bytes_per_gen_gz=bytes_per_gen_gz,
        cu_per_hour=cu_per_hour,
        inkling2_admitted=inkling_admitted,
        nemotron_is_eager=nemotron_is_eager,
        inkling_is_eager=inkling_is_eager,
    )
    budget["cu_per_hour_source"] = cu_per_hour_source
    budget["eager_rate_source"] = "measured_eager_probe" if eager_timing else "fallback_2p2x_qwen35"

    gate_passed = bool(partition_parity["passed"] and selected_backend is not None)
    deberta_doc = {
        "elapsed_s": round(deberta_elapsed_s, 3),
        "prompt_rows": total_prompt_rows,
        "sec_per_prompt_run": round(deberta_elapsed_s / max(total_prompt_rows, 1), 6),
        "mean_distinct_by_run": {k: round(float(v), 6) for k, v in deb_summary.items()},
    }
    official_nb_doc = {
        "repo_dir": official_res["repo_dir"],
        "repo_commit": official_res["repo_commit"],
        "partition_cmds": official_res["partition_cmds"],
        "score_cmds": official_res["score_cmds"],
        "partition_elapsed_s": official_res["partition_elapsed_s"],
        "score_elapsed_s": official_res["score_elapsed_s"],
    }
    report = {
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_config_sha256": pc.protocol_config_sha256(),
        "stage_a_gate_passed": gate_passed,
        "selected_skywork_backend": selected_backend,
        "deberta_batched": deberta_doc,
        "official_novelty_bench": official_nb_doc,
        "partition_parity": partition_parity,
        "skywork_backends": backend_results,
        "budget_projection": budget,
    }
    cm.write_json_atomic(
        summaries_dir / "STAGEA_OFFICIAL_PARITY.json",
        {
            "protocol_version": pc.PROTOCOL_VERSION,
            "protocol_config_sha256": pc.protocol_config_sha256(),
            "stage_a_gate_passed": gate_passed,
            "selected_skywork_backend": selected_backend,
            "deberta_batched": deberta_doc,
            "official_novelty_bench": official_nb_doc,
            "partition_parity": partition_parity,
            "skywork_parity_by_backend": {
                b: res.get("parity", {"passed": False}) for b, res in backend_results.items()
            },
        },
    )
    cm.write_json_atomic(
        summaries_dir / "STAGEA_SKYWORK_BENCHMARK.json",
        {
            "protocol_version": pc.PROTOCOL_VERSION,
            "protocol_config_sha256": pc.protocol_config_sha256(),
            "selected_skywork_backend": selected_backend,
            "unique_pairs": total_unique_pg,
            "skywork_backends": backend_results,
        },
    )
    cm.write_json_atomic(
        summaries_dir / "STAGEA_BUDGET_PROJECTION.json",
        {
            "protocol_version": pc.PROTOCOL_VERSION,
            "protocol_config_sha256": pc.protocol_config_sha256(),
            "stage_a_gate_passed": gate_passed,
            "selected_skywork_backend": selected_backend,
            "budget_projection": budget,
        },
    )
    print(
        f"stage_a_parity_done gate_passed={gate_passed} selected_backend={selected_backend} "
        f"baseline_cu={budget['baseline_projection']['total_cu']} "
        f"final_cu={budget['final_projection']['total_cu']} "
        f"contingencies={len(budget['triggered_contingency_steps'])}",
        flush=True,
    )
    return report


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Stage 0 hook parity, Stage 0 calibration, and Stage A NoveltyBench v1.0 scorer parity preflight."
    )
    parser.add_argument(
        "--stage",
        type=str,
        required=True,
        choices=(
            "hook_parity",
            "calibrate",
            "stage_a_gen",
            "stage_a_parity",
            "all",
            "_vllm_parity_worker",
            "_vllm_apc_probe_worker",
            "_stage_a_gen_worker",
        ),
        help="Preflight stage to execute.",
    )
    parser.add_argument(
        "--out-dir",
        type=Path,
        required=True,
        help="Root output directory for Stage 0 and Stage A preflight artifacts.",
    )
    parser.add_argument(
        "--models",
        type=str,
        default="",
        help="Optional comma-separated model keys override for hook_parity or calibrate.",
    )
    parser.add_argument(
        "--cal-dir",
        type=Path,
        default=None,
        help="Directory holding Stage 0 calibration outputs (default: <out-dir>/calibration_runs).",
    )
    parser.add_argument(
        "--official-nb-repo",
        type=Path,
        default=None,
        help="Path to official novelty-bench v1.0 git checkout (clones if absent).",
    )
    parser.add_argument(
        "--cu-per-hour",
        type=float,
        default=None,
        help="Measured Colab compute-unit burn rate per hour for full Rev2 CU projection.",
    )
    parser.add_argument(
        "--probe-eager-model",
        type=str,
        default="qwen3_8b",
        help="Eager model key to time on the 25 Stage A dev prompts for CU projection.",
    )
    parser.add_argument(
        "--skip-eager-probe",
        action="store_true",
        help="Skip the 25-prompt eager throughput probe during stage_a_gen.",
    )
    parser.add_argument(
        "--force-cal",
        action="store_true",
        help="Re-run Stage 0 calibration even when cached JSONs exist.",
    )
    parser.add_argument("--worker-model", type=str, default="")
    parser.add_argument("--worker-ref", type=Path, default=None)
    parser.add_argument("--worker-out", type=Path, default=None)
    parser.add_argument("--worker-err", type=Path, default=None)
    parser.add_argument("--worker-eager", type=int, default=0)
    parser.add_argument("--worker-cudagraph", type=str, default="")
    parser.add_argument("--worker-arms", type=str, default="")
    parser.add_argument("--worker-gen-dir", type=Path, default=None)
    return parser


def main(argv: list[str] | None = None) -> None:
    args = build_arg_parser().parse_args(argv)
    out_dir = Path(args.out_dir)
    cal_dir = Path(args.cal_dir) if args.cal_dir is not None else (out_dir / "calibration_runs")
    official_repo = (
        Path(args.official_nb_repo)
        if args.official_nb_repo is not None
        else (out_dir / "official_novelty_bench")
    )
    stage = args.stage
    if stage == "_vllm_parity_worker":
        try:
            with Path(args.worker_ref).open("rb") as fh:
                ref = pickle.load(fh)
            cg = args.worker_cudagraph if args.worker_cudagraph else None
            res = _run_vllm_parity_suite_for_mode(
                args.worker_model,
                ref,
                enforce_eager=bool(args.worker_eager),
                cudagraph_mode=cg,
            )
            cm.write_json_atomic(Path(args.worker_out), res)
            return
        except Exception as exc:
            if args.worker_err is not None:
                cm.write_json_atomic(
                    Path(args.worker_err),
                    {"error_type": type(exc).__name__, "error": str(exc)},
                )
            raise

    if stage == "_vllm_apc_probe_worker":
        try:
            res = _run_vllm_apc_probe(args.worker_model)
            cm.write_json_atomic(Path(args.worker_out), res)
            return
        except Exception as exc:
            if args.worker_err is not None:
                cm.write_json_atomic(
                    Path(args.worker_err),
                    {"error_type": type(exc).__name__, "error": str(exc)},
                )
            raise

    if stage == "_stage_a_gen_worker":
        dev_items = load_stage_a_dev_items()
        arms = tuple(a.strip() for a in args.worker_arms.split(",") if a.strip())
        stats = _generate_dev_arms_for_model(
            args.worker_model,
            dev_items,
            arms,
            Path(args.worker_gen_dir),
            cal_dir,
        )
        cm.write_json_atomic(Path(args.worker_out), stats)
        return

    model_override = [m.strip() for m in args.models.split(",") if m.strip()]
    unknown = [m for m in model_override if m not in pc.MODELS]
    if unknown:
        raise SystemExit(f"Unknown model keys: {unknown}; valid keys: {sorted(pc.MODELS)}")

    cu_rate = float(args.cu_per_hour) if args.cu_per_hour is not None else DEFAULT_CU_PER_HOUR
    cu_source = "cli_measured" if args.cu_per_hour is not None else "default_g4_estimate"
    eager_probe = None if args.skip_eager_probe else (args.probe_eager_model or None)
    if stage in ("calibrate", "all"):
        cal_models = model_override if model_override else list(cal.DEFAULT_CAL_MODELS)
        cal.run_calibration_suite(
            cal_dir,
            cal_models,
            force=bool(args.force_cal),
            summary_path=out_dir / "summaries" / "STAGE0_CALIBRATION_SUMMARY.json",
        )

    if stage in ("hook_parity", "all"):
        hp_models = model_override if model_override else list(HOOK_PARITY_DEFAULT_MODELS)
        run_stage0_hook_parity(out_dir, hp_models, cal_dir=cal_dir)

    if stage in ("stage_a_gen", "all"):
        run_stage_a_gen(out_dir, cal_dir, probe_eager_model=eager_probe)

    if stage in ("stage_a_parity", "all"):
        run_stage_a_parity(
            out_dir,
            official_nb_repo=official_repo,
            cu_per_hour=cu_rate,
            cu_per_hour_source=cu_source,
        )


if __name__ == "__main__":
    main()
