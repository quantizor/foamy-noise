from __future__ import annotations

import argparse
import gc
import json
import math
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
    from foamy_noise import protocol_config_a2 as pca2
    from foamy_noise import run_nb_confirmatory as nb
    from foamy_noise import run_preflight as pf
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
        from foamy_noise import protocol_config_a2 as pca2
        from foamy_noise import run_nb_confirmatory as nb
        from foamy_noise import run_preflight as pf
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import calibrate as cal
        import common as cm
        import protocol_config as pc
        import protocol_config_a2 as pca2
        import run_nb_confirmatory as nb
        import run_preflight as pf

DEFAULT_A2_MODELS: tuple[str, ...] = tuple(pca2.A2_MODELS.keys())
EMBED_STATS_SAMPLE_SIZE = 4096


def _assert_a2_model_key(model_key: str) -> dict[str, Any]:
    if model_key not in pca2.A2_MODELS:
        raise ValueError(f"Unknown Amendment A2 model_key {model_key!r}; expected one of {sorted(pca2.A2_MODELS)}")
    return pca2.A2_MODELS[model_key]


def render_a2_prompt_ids(tok: Any, prompt: str, model_key: str) -> list[int]:
    cfg = _assert_a2_model_key(model_key)
    td = cfg["thinking_disable"]
    kind = td["kind"]

    if kind == "chat_template_kwarg":
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **{td["kwarg"]: td["value"]},
        )
        return list(tok.encode(text, add_special_tokens=False))

    if kind == "inkling_manual_suffix":
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **{td["kwarg"]: td["value"]},
        )
        append_suffix = str(td["append_suffix"])
        if not text.endswith(append_suffix):
            if text.endswith("<|message_model|>"):
                text = text + "<|content_text|>"
            elif not text.endswith("<|content_text|>"):
                text = text + append_suffix
        return list(tok.encode(text, add_special_tokens=False))

    if kind == "none":
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return list(tok.encode(text, add_special_tokens=False))

    raise ValueError(f"Unsupported thinking_disable kind {kind!r} for A2 model {model_key!r}")


def assert_a2_thinking_disabled_in_template(tok: Any, model_key: str) -> None:
    cfg = _assert_a2_model_key(model_key)
    td = cfg["thinking_disable"]
    kind = td["kind"]
    if kind == "none":
        return

    rendered_ids = render_a2_prompt_ids(tok, "Say hello.", model_key)
    text = tok.decode(rendered_ids, skip_special_tokens=False)

    if "expected_suffix" in td:
        expected = str(td["expected_suffix"])
        if not text.endswith(expected):
            tail = text[-100:].replace("\n", "\\n")
            raise ValueError(
                f"Chat template for {model_key} does not end with expected disabled-thinking suffix "
                f"{expected!r}; got tail {tail!r}"
            )
        return

    if kind == "inkling_manual_suffix":
        expected = str(td["append_suffix"])
        if not text.endswith(expected):
            tail = text[-100:].replace("\n", "\\n")
            raise ValueError(
                f"Chat template for {model_key} does not end with expected suffix {expected!r}; got tail {tail!r}"
            )


def split_a2_for_suffix_rsp(
    prompt_ids: list[int],
    tok: Any,
    model_key: str,
) -> tuple[list[int], list[int]]:
    cfg = _assert_a2_model_key(model_key)
    delim = cfg.get("rsp_delimiter")
    if delim is None:
        raise ValueError(f"A2 model {model_key!r} has no rsp_delimiter configured")
    kind = delim["kind"]

    if kind == "token":
        token_str = str(delim["token"])
        tok_id = tok.convert_tokens_to_ids(token_str)
        if not isinstance(tok_id, int) or tok_id < 0:
            raise ValueError(f"Tokenizer returned invalid id {tok_id!r} for delimiter token {token_str!r}")
        for i in range(len(prompt_ids) - 1, -1, -1):
            if prompt_ids[i] == tok_id:
                return prompt_ids[:i], prompt_ids[i:]
        raise ValueError(f"RSP delimiter token {token_str!r} (id={tok_id}) not found in prompt_ids for {model_key!r}")

    if kind == "chat_template_turn_end":
        s1, s2 = cm.RSP_PROBE_SENTINELS
        ids1 = render_a2_prompt_ids(tok, s1, model_key)
        ids2 = render_a2_prompt_ids(tok, s2, model_key)
        common_tail = 0
        limit = min(len(ids1), len(ids2))
        while common_tail < limit and ids1[-1 - common_tail] == ids2[-1 - common_tail]:
            common_tail += 1
        if common_tail > 0:
            turn_end_ids = ids1[-common_tail:]
            if len(prompt_ids) >= common_tail and prompt_ids[-common_tail:] == turn_end_ids:
                return prompt_ids[:-common_tail], prompt_ids[-common_tail:]
            idx = cm._find_last_subsequence(prompt_ids, turn_end_ids)
            if idx != -1:
                return prompt_ids[:idx], prompt_ids[idx:]

        tmpl_text = tok.apply_chat_template(
            [{"role": "user", "content": s1}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if s1 in tmpl_text:
            suffix_text = tmpl_text.split(s1, 1)[1]
            decoded = tok.decode(prompt_ids, skip_special_tokens=False)
            pos = decoded.rfind(suffix_text)
            if pos != -1:
                prefix_ids = list(tok.encode(decoded[:pos], add_special_tokens=False))
                if len(prefix_ids) < len(prompt_ids) and prompt_ids[: len(prefix_ids)] == prefix_ids:
                    return prompt_ids[: len(prefix_ids)], prompt_ids[len(prefix_ids) :]
            stripped_suffix = suffix_text.lstrip("\n")
            if stripped_suffix:
                stripped_ids = list(tok.encode(stripped_suffix, add_special_tokens=False))
                idx = cm._find_last_subsequence(prompt_ids, stripped_ids)
                if idx != -1:
                    return prompt_ids[:idx], prompt_ids[idx:]
        raise ValueError(f"Could not locate chat-template turn-end token sequence for {model_key!r}")

    raise ValueError(f"Unsupported rsp_delimiter kind {kind!r} for A2 model {model_key!r}")


def a2_think_token_flags(texts: list[str], model_key: str) -> list[bool]:
    cfg = _assert_a2_model_key(model_key)
    think_tokens = tuple(cfg.get("think_tokens", cm.THINK_TOKENS))
    return [any(tok in text for tok in think_tokens) for text in texts]


def _strip_after_turn_end(text: str, model_key: str) -> tuple[str, bool]:
    cfg = _assert_a2_model_key(model_key)
    stops = tuple(cfg.get("extra_stop_tokens", ()))
    cut_pos: int | None = None
    for stop in stops:
        idx = text.find(stop)
        if idx != -1 and (cut_pos is None or idx < cut_pos):
            cut_pos = idx
    if cut_pos is None:
        return text, False
    return text[:cut_pos], True


def _strip_trailing_stop_strings(text: str, extra_stops: tuple[str, ...] | list[str]) -> str:
    out = text
    for stop in extra_stops:
        if stop and out.endswith(stop):
            out = out[: -len(stop)]
            break
    return out


def _assert_expected_hidden_size(hidden_size: int, model_key: str) -> None:
    cfg = _assert_a2_model_key(model_key)
    expected = int(cfg["hidden_size"])
    if int(hidden_size) != expected:
        raise RuntimeError(
            f"Unexpected hidden_size={hidden_size} for {model_key!r}; expected {expected} from protocol_config_a2.A2_MODELS"
        )


def assert_a2_no_think_tokens(texts: list[str], model_key: str) -> None:
    flags = a2_think_token_flags(texts, model_key)
    for idx, flagged in enumerate(flags):
        if flagged:
            snippet = texts[idx][:160].replace("\n", "\\n")
            raise ValueError(f"Unexpected thinking token for {model_key} at index {idx}: {snippet!r}")


def _extract_scalar_embed_scale(embed_tokens: Any) -> float | None:
    for attr in ("scalar_embed_scale", "embed_scale"):
        val = getattr(embed_tokens, attr, None)
        if val is None:
            continue
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
        if hasattr(val, "detach"):
            t = val.detach().float()
            if int(t.numel()) == 1:
                return float(t.item())
    return None


def _is_normed_embedding(embed_tokens: Any, model_key: str) -> bool:
    if model_key == "inkling2_mini":
        return True
    cls_name = type(embed_tokens).__name__.lower()
    if "norm" in cls_name:
        return True
    for attr in ("norm", "embed_norm", "rms_norm", "layernorm", "layer_norm"):
        if getattr(embed_tokens, attr, None) is not None:
            return True
    return False


def get_a2_embed_stats(
    hf_model: Any,
    model_key: str,
    *,
    sample_size: int = EMBED_STATS_SAMPLE_SIZE,
) -> tuple[float, float]:
    _assert_a2_model_key(model_key)
    import torch

    _, embed_tokens = cm.get_hf_layers_and_embed(hf_model)
    weight = embed_tokens.weight
    vocab_size = int(weight.shape[0])
    device = weight.device

    if _is_normed_embedding(embed_tokens, model_key):
        n_sample = min(vocab_size, max(1, int(sample_size)))
        if n_sample == vocab_size:
            sample_ids = torch.arange(vocab_size, dtype=torch.long, device=device)
        else:
            sample_ids = torch.linspace(0, vocab_size - 1, steps=n_sample, device=device).long()
        chunks: list[Any] = []
        with torch.inference_mode():
            for start in range(0, int(sample_ids.numel()), 1024):
                sub_ids = sample_ids[start : start + 1024]
                out = embed_tokens(sub_ids)
                if isinstance(out, tuple):
                    out = out[0]
                chunks.append(out.detach().float().reshape(-1, int(out.shape[-1])).cpu())
        all_emb = torch.cat(chunks, dim=0)
        return float(all_emb.mean().item()), float(all_emb.std().item())

    scale = _extract_scalar_embed_scale(embed_tokens)
    w_float = weight.detach().float()
    if scale is not None:
        w_float = w_float * float(scale)
    return float(w_float.mean().item()), float(w_float.std().item())


def _find_vllm_run_layer_owner(model_runner: Any) -> Any | None:
    m = getattr(model_runner, "model", None)
    if m is None:
        return None
    candidates: list[Any] = []
    outer_lm = getattr(m, "language_model", None)
    if outer_lm is not None:
        candidates.append(getattr(outer_lm, "model", None))
        candidates.append(outer_lm)
    inner_model = getattr(m, "model", None)
    if inner_model is not None:
        inner_lm = getattr(inner_model, "language_model", None)
        if inner_lm is not None:
            candidates.append(getattr(inner_lm, "model", None))
            candidates.append(inner_lm)
    candidates.append(getattr(m, "backbone", None))
    candidates.append(inner_model)
    candidates.append(m)

    for cand in candidates:
        if cand is not None and callable(getattr(cand, "_run_layer", None)):
            return cand
    return None


class Inkling2VLLMPrefillInjector(cm.VLLMPrefillInjector):
    def __init__(
        self,
        llm: Any = None,
        layer_indices: tuple[int, ...] = (),
        latent_dim: int = pc.LATENT_DIM,
        *,
        model_runner: Any = None,
    ) -> None:
        super().__init__(llm, layer_indices, latent_dim, model_runner=model_runner)
        self._loop_owner = _find_vllm_run_layer_owner(self.mr)
        self._orig_run_layer: Any = None
        self.uses_run_layer_wrapper = False
        self._layer_id_to_idx: dict[int, int] = {id(layer): idx for idx, layer in enumerate(self.layers)}

        if self._loop_owner is not None:
            for handle in self._handles[1:]:
                handle.remove()
            self._handles = self._handles[:1]
            self._orig_run_layer = self._loop_owner._run_layer
            self._loop_owner._run_layer = self._wrapped_run_layer
            self.uses_run_layer_wrapper = True

    def _resolve_run_layer_idx(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int | None:
        kw_idx = kwargs.get("layer_idx")
        if isinstance(kw_idx, int) and not isinstance(kw_idx, bool):
            return int(kw_idx)
        kw_layer = kwargs.get("layer")
        if kw_layer is not None and id(kw_layer) in self._layer_id_to_idx:
            return self._layer_id_to_idx[id(kw_layer)]
        for arg in args:
            if id(arg) in self._layer_id_to_idx:
                return self._layer_id_to_idx[id(arg)]
        if args:
            first = args[0]
            if isinstance(first, int) and not isinstance(first, bool):
                return int(first)
        return None

    def _resolve_attn_res_fn(self) -> Any:
        fn = getattr(self, "_cached_attn_res_fn", None)
        if fn is not None:
            return fn
        mod_attn = getattr(self._loop_owner, "_attn_res_fn", None)
        if callable(mod_attn):
            self._cached_attn_res_fn = mod_attn
            return mod_attn
        from vllm.models.inkling2.nvidia.ops.attn_res import attn_res as vllm_attn_res

        self._cached_attn_res_fn = vllm_attn_res
        return vllm_attn_res

    def _wrapped_run_layer(self, *args: Any, **kwargs: Any) -> Any:
        output = self._orig_run_layer(*args, **kwargs)
        if not self._active_spans:
            return output
        l_idx = self._resolve_run_layer_idx(args, kwargs)
        if l_idx is None or l_idx not in self._deltas:
            return output

        is_loop_tuple = (
            isinstance(output, tuple)
            and len(output) == 2
            and isinstance(output[0], int)
            and not isinstance(output[0], bool)
        )
        if is_loop_tuple:
            pass_idx = kwargs.get("pass_idx", args[1] if len(args) > 1 else 0)
            if int(pass_idx) != 0:
                return output
            new_num_blocks = int(output[0])
            stack = kwargs.get("stack", args[2])
            next_query = kwargs.get("next_query", args[6])
            next_norm = kwargs.get("next_norm", args[7])
            raw_hs = stack[new_num_blocks]
        else:
            raw_hs = output[0] if isinstance(output, tuple) else output

        flat = self._token_view_checked(raw_hs)
        lmap = self._deltas[l_idx]
        applied = False
        for lo, hi, rid in self._active_spans:
            delta = lmap.get(rid)
            if delta is not None:
                target = flat[lo:hi]
                expected_n = hi - lo
                realized_n = int(target.shape[0])
                if realized_n != expected_n:
                    raise RuntimeError(
                        f"Residual slice length mismatch for {rid} at layer {l_idx}: "
                        f"realized={realized_n} != expected={expected_n}"
                    )
                target.add_(delta)
                if self._is_prefill_step:
                    self.prefill_tokens_injected += realized_n
                else:
                    self.decode_tokens_injected += realized_n
                self.inject_events += 1
                applied = True

        if is_loop_tuple and applied:
            attn_res_fn = self._resolve_attn_res_fn()
            norm_weight = None if next_norm is None else next_norm.weight
            norm_eps = 0.0 if next_norm is None else float(next_norm.eps)
            attn_res_mod = getattr(self._loop_owner, "attn_res", None)
            normalize_values = bool(getattr(attn_res_mod, "normalize_values", True))
            recomputed = attn_res_fn(
                stack[:new_num_blocks],
                stack[new_num_blocks],
                None,
                next_query,
                norm_weight,
                norm_eps,
                normalize_values,
            )
            return new_num_blocks, recomputed
        return output

    def close(self) -> None:
        if self._loop_owner is not None and self._orig_run_layer is not None:
            self._loop_owner._run_layer = self._orig_run_layer
            self._orig_run_layer = None
            self._loop_owner = None
            self.uses_run_layer_wrapper = False
        super().close()


def make_a2_vllm_injector(
    llm: Any = None,
    layer_indices: tuple[int, ...] = (),
    latent_dim: int = pc.LATENT_DIM,
    *,
    model_runner: Any = None,
) -> cm.VLLMPrefillInjector:
    if model_runner is not None:
        mr = model_runner
    elif llm is not None:
        ec = llm.llm_engine.engine_core.engine_core
        mr = ec.model_executor.driver_worker.worker.model_runner
    else:
        raise ValueError("make_a2_vllm_injector requires either llm or model_runner")

    if _find_vllm_run_layer_owner(mr) is not None:
        return Inkling2VLLMPrefillInjector(llm, layer_indices, latent_dim, model_runner=model_runner)
    return cm.VLLMPrefillInjector(llm, layer_indices, latent_dim, model_runner=model_runner)


def build_and_validate_a2_run_meta(
    *,
    stage: str,
    arm_name: str | None,
    model_id: str,
    model_revision: str,
    benchmark: str,
    prompt_ids: list[str],
    exp_family: str,
    seed_idx: int,
    dtype: str,
    enforce_eager: bool,
    cudagraph_mode: str | None,
    layer_indices: list[int] | tuple[int, ...],
    sampling_params: dict[str, Any],
    prefill_tokens_injected: int,
    expected_prefill_tokens: int,
    decode_tokens_injected: int,
    calibration_dose: dict[str, Any],
    realized_kl0: float,
    extra: dict[str, Any] | None = None,
    out_path: Path | None = None,
) -> dict[str, Any]:
    parent_sha = pca2.assert_parent_lock2()
    a2_sha = pca2.protocol_config_a2_sha256()
    meta: dict[str, Any] = {
        "model_id": str(model_id),
        "model_revision": str(model_revision),
        "benchmark": str(benchmark),
        "prompt_ids": list(prompt_ids),
        "protocol_version": pca2.A2_PROTOCOL_VERSION,
        "protocol_config_sha256": parent_sha,
        "parent_lock2_sha256": parent_sha,
        "protocol_config_a2_sha256": a2_sha,
        "exp_family": str(exp_family),
        "seed_idx": seed_idx,
        "dtype": str(dtype),
        "enforce_eager": bool(enforce_eager),
        "cudagraph_mode": cudagraph_mode,
        "layer_indices": [int(i) for i in layer_indices],
        "p_perp": pc.P_PERP_ENABLED,
        "sampling_params": sampling_params,
        "prefill_tokens_injected": int(prefill_tokens_injected),
        "expected_prefill_tokens": int(expected_prefill_tokens),
        "decode_tokens_injected": int(decode_tokens_injected),
        "calibration_dose": calibration_dose,
        "realized_kl0": float(realized_kl0),
    }
    if extra:
        overlap = set(extra) & set(meta)
        if overlap:
            raise ValueError(f"extra metadata keys cannot override required keys: {sorted(overlap)}")
        meta.update(extra)

    pca2.validate_a2_run_meta(meta, stage=stage, arm_name=arm_name)
    if out_path is not None:
        cm.write_json_atomic(Path(out_path), meta)
    return meta


def require_a2_klt_lock(model_keys: list[str] | tuple[str, ...]) -> None:
    pca2.assert_parent_lock2()
    if pca2.A2_PROTOCOL_VERSION != pca2.A2_LOCK_VERSION:
        raise RuntimeError(
            f"Refusing to run Amendment A2 klt: "
            f"A2_PROTOCOL_VERSION={pca2.A2_PROTOCOL_VERSION!r} != {pca2.A2_LOCK_VERSION!r}"
        )
    for model_key in model_keys:
        _assert_a2_model_key(model_key)
        if model_key not in pca2.A2_KLT_MODELS:
            raise RuntimeError(
                f"Refusing to run Amendment A2 klt for {model_key!r}: "
                f"allowed A2_KLT_MODELS={pca2.A2_KLT_MODELS!r} (falcon3_mamba_7b is evaluated under Lock #2 rev2_klt)"
            )


def require_a2_stage_c_lock(model_key: str) -> None:
    pca2.assert_parent_lock2()
    cfg = _assert_a2_model_key(model_key)
    if pca2.A2_PROTOCOL_VERSION != pca2.A2_LOCK_VERSION:
        raise RuntimeError(
            f"Refusing to run Amendment A2 stage_c for {model_key!r}: "
            f"A2_PROTOCOL_VERSION={pca2.A2_PROTOCOL_VERSION!r} != {pca2.A2_LOCK_VERSION!r}"
        )
    admitted = pca2.A2_STAGE_C_ADMITTED.get(model_key)
    if admitted is not True:
        raise RuntimeError(
            f"Refusing to run Amendment A2 stage_c for {model_key!r}: "
            f"A2_STAGE_C_ADMITTED[{model_key!r}]={admitted!r} is not True"
        )
    vexec = cfg.get("vllm_execution")
    if not isinstance(vexec, dict) or not isinstance(vexec.get("enforce_eager"), bool):
        raise RuntimeError(
            f"A2_MODELS[{model_key!r}]['vllm_execution']['enforce_eager'] must be a locked bool, got {vexec!r}"
        )


def resolve_a2_calibrated_dose(
    model_key: str,
    arm_cfg: dict[str, Any],
    *,
    cal_dir: Path | None = None,
) -> dict[str, Any]:
    _assert_a2_model_key(model_key)
    mode = arm_cfg.get("mode")
    if mode is None:
        return {"kind": "none"}
    rho_key = arm_cfg.get("rho_key")
    if not rho_key:
        raise ValueError(f"Perturbed arm {arm_cfg.get('arm')!r} missing rho_key")
    model_doses = pca2.A2_CALIBRATED_DOSES.get(model_key)
    if (
        (not isinstance(model_doses, dict) or rho_key not in model_doses)
        and cal_dir is not None
        and pca2.A2_PROTOCOL_VERSION == pca2.A2_PRECAL_VERSION
    ):
        cal_path = Path(cal_dir) / f"cal_{model_key}.json"
        if cal_path.is_file():
            cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
            if cal_doc.get("status") == "ok":
                model_doses = cal._extract_locked_doses(model_key, cal_doc)
    if not isinstance(model_doses, dict) or rho_key not in model_doses:
        raise RuntimeError(
            f"A2_CALIBRATED_DOSES[{model_key!r}] missing locked entry {rho_key!r}; "
            f"populate Stage 0 A2 doses in protocol_config_a2.py before Lock."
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


def resolve_a2_rsp_embed_stats(
    model_key: str,
    arm_cfg: dict[str, Any],
    *,
    cal_dir: Path | None = None,
) -> tuple[float, float] | None:
    if arm_cfg.get("mode") != "rsp":
        return None
    rho_key = arm_cfg.get("rho_key")
    if not rho_key:
        return None
    model_doses = pca2.A2_CALIBRATED_DOSES.get(model_key)
    if (
        (not isinstance(model_doses, dict) or rho_key not in model_doses)
        and cal_dir is not None
        and pca2.A2_PROTOCOL_VERSION == pca2.A2_PRECAL_VERSION
    ):
        cal_path = Path(cal_dir) / f"cal_{model_key}.json"
        if cal_path.is_file():
            cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
            if cal_doc.get("status") == "ok":
                model_doses = cal._extract_locked_doses(model_key, cal_doc)
    if not isinstance(model_doses, dict):
        return None
    entry = model_doses.get(rho_key)
    if not isinstance(entry, dict) or "embed_mean" not in entry or "embed_std" not in entry:
        return None
    mu = entry["embed_mean"]
    sd = entry["embed_std"]
    if (
        not isinstance(mu, (int, float))
        or isinstance(mu, bool)
        or not isinstance(sd, (int, float))
        or isinstance(sd, bool)
    ):
        raise ValueError(f"Invalid embed_mean/embed_std in A2_CALIBRATED_DOSES[{model_key!r}][{rho_key!r}]: {entry!r}")
    return float(mu), float(sd)


def load_a2_hf_model_and_tokenizer(model_key: str) -> tuple[Any, Any, str]:
    pca2.assert_parent_lock2()
    cfg = _assert_a2_model_key(model_key)

    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoModelForImageTextToText, AutoTokenizer

    model_id = str(cfg["model_id"])
    trust_rc = bool(cfg.get("trust_remote_code", False))
    hf_cls_name = str(cfg.get("hf_cls", "causal"))
    device_map = "cuda" if torch.cuda.is_available() else "cpu"
    dtype_arg: Any = "auto" if cfg.get("dtype") == "nvfp4_mxfp8" else torch.bfloat16

    tok = AutoTokenizer.from_pretrained(model_id, trust_remote_code=trust_rc)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    cls_candidates: list[Any] = []
    if hf_cls_name == "multimodal_lm":
        mm_cls = getattr(transformers, "AutoModelForMultimodalLM", None)
        if mm_cls is not None:
            cls_candidates.append(mm_cls)
        cls_candidates.extend([AutoModelForImageTextToText, AutoModelForCausalLM])
    elif hf_cls_name == "vlm":
        cls_candidates.extend([AutoModelForImageTextToText, AutoModelForCausalLM])
    else:
        cls_candidates.append(AutoModelForCausalLM)

    last_exc: Exception | None = None
    mod: Any = None
    for model_cls in cls_candidates:
        for dtype_key in ("dtype", "torch_dtype"):
            load_kwargs: dict[str, Any] = {
                dtype_key: dtype_arg,
                "device_map": device_map,
                "trust_remote_code": trust_rc,
            }
            try:
                mod = model_cls.from_pretrained(model_id, **load_kwargs)
                break
            except (TypeError, ValueError) as exc:
                last_exc = exc
                continue
        if mod is not None:
            break

    if mod is None:
        raise RuntimeError(f"Failed to load HF model {model_id!r} ({model_key!r}): {last_exc}")

    mod.eval()
    rev = cm.get_hf_model_revision(model_id, mod)
    return mod, tok, rev


def build_a2_vllm_kwargs(
    model_key: str,
    *,
    max_model_len: int,
    enable_prefix_caching: bool = False,
    max_num_batched_tokens: int | None = None,
    max_num_seqs: int | None = None,
    enforce_eager: bool | None = None,
    cudagraph_mode: str | None = None,
    gpu_memory_utilization: float = 0.90,
) -> dict[str, Any]:
    cfg = _assert_a2_model_key(model_key)
    vexec = dict(cfg.get("vllm_execution") or {})
    resolved_eager = enforce_eager if enforce_eager is not None else vexec.get("enforce_eager")
    if not isinstance(resolved_eager, bool):
        raise RuntimeError(
            f"A2_MODELS[{model_key!r}]['vllm_execution']['enforce_eager'] must resolve to a bool, got {resolved_eager!r}"
        )
    resolved_cg = cudagraph_mode if cudagraph_mode is not None else vexec.get("cudagraph_mode")
    resolved_seqs = int(max_num_seqs if max_num_seqs is not None else cfg["max_num_seqs"])
    resolved_dtype = "auto" if cfg.get("dtype") == "nvfp4_mxfp8" else str(cfg.get("dtype", "bfloat16"))

    kw: dict[str, Any] = {
        "model": str(cfg["model_id"]),
        "dtype": resolved_dtype,
        "max_model_len": int(max_model_len),
        "max_num_seqs": resolved_seqs,
        "enable_prefix_caching": bool(enable_prefix_caching),
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "enforce_eager": resolved_eager,
        "trust_remote_code": bool(cfg.get("trust_remote_code", False)),
    }
    if vexec.get("language_model_only"):
        kw["language_model_only"] = True
    if not resolved_eager and resolved_cg is not None:
        kw["compilation_config"] = {"cudagraph_mode": str(resolved_cg)}
    if vexec.get("speculative_config") is not None:
        kw["speculative_config"] = vexec["speculative_config"]
    if max_num_batched_tokens is not None:
        kw["max_num_batched_tokens"] = int(max_num_batched_tokens)
    for extra_k, extra_v in dict(cfg.get("extra_vllm_kwargs", {})).items():
        kw[extra_k] = extra_v
    return kw


def make_a2_vllm_sampling_params(
    sampler_cfg: dict[str, Any],
    model_key: str,
    *,
    seed: int,
    ignore_eos: bool = False,
    tokenizer: Any = None,
) -> Any:
    from vllm import SamplingParams

    cfg = _assert_a2_model_key(model_key)
    extra_stops = list(cfg.get("extra_stop_tokens", ()))
    kwargs: dict[str, Any] = {
        "temperature": float(sampler_cfg["temperature"]),
        "top_p": float(sampler_cfg["top_p"]),
        "top_k": int(sampler_cfg["top_k"]),
        "min_p": float(sampler_cfg["min_p"]),
        "presence_penalty": float(sampler_cfg["presence_penalty"]),
        "repetition_penalty": float(sampler_cfg["repetition_penalty"]),
        "max_tokens": int(sampler_cfg["max_tokens"]),
        "ignore_eos": bool(ignore_eos),
        "seed": int(seed),
    }
    if extra_stops and not ignore_eos:
        kwargs["stop"] = extra_stops
        if tokenizer is not None:
            unk_id = getattr(tokenizer, "unk_token_id", None)
            stop_ids: list[int] = []
            for tok_str in extra_stops:
                tid = tokenizer.convert_tokens_to_ids(tok_str)
                if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                    stop_ids.append(int(tid))
            if stop_ids:
                kwargs["stop_token_ids"] = stop_ids
    return SamplingParams(**kwargs)


def _bisect_a2_constant_radius(
    model: Any,
    model_key: str,
    prompt_id_list: list[list[int]],
    *,
    clean_lps: list[Any],
    exp_family: str,
    targets: tuple[tuple[str, float], ...] = cal.CONST_KL_TARGETS,
    k_cal: int = cal.CAL_K_DRAWS,
    tol_nats: float = cal.CONST_KL_TOL_NATS,
    max_steps: int = cal.MAX_BISECT_STEPS,
) -> dict[str, dict[str, Any]]:
    cfg = _assert_a2_model_key(model_key)
    layers, embed_tokens = cm.get_hf_layers_and_embed(model)
    device = next(model.parameters()).device
    hidden_size = int(embed_tokens.weight.shape[1])
    _assert_expected_hidden_size(hidden_size, model_key)
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    seed_indices = list(range(pc.CAL_N_SEEDS))

    proj_unit = {
        s_idx: cm.make_proj_weights(
            hidden_size,
            layer_indices,
            pc.LATENT_DIM,
            1.0,
            pc.seed_proj_w(exp_family, s_idx),
            device,
        )
        for s_idx in seed_indices
    }
    z_cal = {
        s_idx: [
            cm.sample_mode_z(
                "voronoi",
                k_cal,
                pc.LATENT_DIM,
                np.random.default_rng(pc.seed_z_vec(exp_family, "voronoi", p_idx, s_idx)),
            )
            for p_idx in range(len(prompt_id_list))
        ]
        for s_idx in seed_indices
    }

    def eval_rho(rho: float) -> dict[str, Any]:
        return cal._eval_residual_grid(
            model,
            layers,
            layer_indices,
            prompt_id_list,
            clean_lps,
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
        res = cal._bisect_scalar(
            eval_rho,
            target=float(target),
            tol_nats=float(tol_nats),
            initial_lo=init_lo,
            initial_hi=init_hi,
            max_bracket=cal.MAX_BRACKET_RHO,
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


def _bisect_a2_rsp_suffix(
    model: Any,
    tokenizer: Any,
    model_key: str,
    prompt_id_list: list[list[int]],
    *,
    clean_lps: list[Any],
    embed_stats: tuple[float, float],
    exp_family: str,
    target_kl: float = 0.15,
    requested_L: int = 20,
    k_cal: int = cal.CAL_K_DRAWS,
    tol_nats: float = cal.RSP_KL_TOL_NATS,
    max_steps: int = cal.MAX_BISECT_STEPS,
) -> dict[str, Any]:
    _, embed_tokens = cm.get_hf_layers_and_embed(model)
    device = next(model.parameters()).device
    hidden_size = int(embed_tokens.weight.shape[1])
    _assert_expected_hidden_size(hidden_size, model_key)
    mu_emb, sigma_emb = embed_stats
    split_prompts = [split_a2_for_suffix_rsp(pids, tokenizer, model_key) for pids in prompt_id_list]
    pad_id = int(tokenizer.eos_token_id or 0)
    seed_indices = list(range(pc.CAL_N_SEEDS))

    def eval_alpha_at_len(rlen: int, alpha: float) -> dict[str, Any]:
        return cal._eval_rsp_grid(
            model,
            embed_tokens,
            split_prompts,
            pad_id,
            clean_lps,
            exp_family,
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
        found_L: int | None = None
        last_cand_kl = alpha0_kl_floor
        last_cand_res = floor_res
        for cand_L in range(int(requested_L) - 1, 0, -1):
            cand_res = eval_alpha_at_len(cand_L, 0.0)
            cand_kl = float(cand_res["mean_kl_fwd_nats"])
            floor_trace.append({"L": cand_L, "alpha0_kl_nats": round(cand_kl, 6)})
            last_cand_kl = cand_kl
            last_cand_res = cand_res
            if cand_kl <= float(target_kl):
                found_L = cand_L
                active_floor_kl = cand_kl
                active_floor_res = cand_res
                break
        if found_L is None:
            return {
                "alpha": 0.0,
                "L": 1,
                "requested_L": int(requested_L),
                "alpha0_kl_floor": round(alpha0_kl_floor, 6),
                "alpha0_kl_at_active_L": round(last_cand_kl, 6),
                "floor_trace": floor_trace,
                "kl_fwd_nats": round(float(last_cand_res["mean_kl_fwd_nats"]), 6),
                "std_kl_fwd_nats": round(float(last_cand_res["std_kl_fwd_nats"]), 6),
                "delta_h0_bits": round(float(last_cand_res["mean_delta_h0_bits"]), 6),
                "std_delta_h0_bits": round(float(last_cand_res["std_delta_h0_bits"]), 6),
                "target_kl": float(target_kl),
                "abs_err_nats": round(abs(last_cand_kl - float(target_kl)), 6),
                "embed_mean": round(mu_emb, 8),
                "embed_std": round(sigma_emb, 8),
                "steps": 0,
                "per_seed_kl": [round(v, 6) for v in last_cand_res["per_seed_kl"]],
                "per_seed_delta_h0": [round(v, 6) for v in last_cand_res["per_seed_delta_h0"]],
                "saturated": True,
                "saturation_reason": "alpha0_floor_above_target_at_L1",
            }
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
        res = cal._bisect_scalar(
            lambda alpha: eval_alpha_at_len(active_L, alpha),
            target=float(target_kl),
            tol_nats=float(tol_nats),
            initial_lo=0.0,
            initial_hi=1.0,
            max_bracket=cal.MAX_BRACKET_ALPHA,
            max_steps=max_steps,
            label=f"{model_key}:rsp_kl{int(round(target_kl * 100))}_L{active_L}",
        )
    except cal._BracketSaturationError as sat:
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


def calibrate_a2_model(
    model_key: str,
    cal_items: list[dict[str, Any]],
    out_dir: Path,
    *,
    force: bool = False,
) -> dict[str, Any]:
    pca2.assert_parent_lock2()
    cfg = _assert_a2_model_key(model_key)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_path = out_dir / f"cal_{model_key}.json"
    meta_path = out_dir / f"cal_{model_key}.meta.json"
    if cal_path.is_file() and meta_path.is_file() and not force:
        cached = json.loads(cal_path.read_text(encoding="utf-8"))
        if cached.get("status") == "ok":
            print(f"a2_cal_reuse model={model_key} path={cal_path}", flush=True)
            return cached

    t0 = time.monotonic()
    exp_family = pca2.A2_EXP_FAMILIES["cal"]
    prompt_ids = [it["id"] for it in cal_items]
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    model, tokenizer, model_rev = load_a2_hf_model_and_tokenizer(model_key)
    try:
        assert_a2_thinking_disabled_in_template(tokenizer, model_key)
        device = next(model.parameters()).device
        embed_stats = get_a2_embed_stats(model, model_key)
        prompt_id_list = [render_a2_prompt_ids(tokenizer, it["prompt"], model_key) for it in cal_items]
        clean_lps = cal.compute_clean_logprobs(model, prompt_id_list, device)
        total_prompt_tokens = sum(len(pids) for pids in prompt_id_list)

        const_res = _bisect_a2_constant_radius(
            model,
            model_key,
            prompt_id_list,
            clean_lps=clean_lps,
            exp_family=exp_family,
        )
        rsp_res = _bisect_a2_rsp_suffix(
            model,
            tokenizer,
            model_key,
            prompt_id_list,
            clean_lps=clean_lps,
            embed_stats=embed_stats,
            exp_family=exp_family,
            target_kl=0.15,
            requested_L=20,
        )

        c35 = const_res["const_kl35"]
        c55 = const_res["const_kl55"]
        beta = cal.compute_kl_elasticity(
            float(c35["kl_fwd_nats"]),
            float(c55["kl_fwd_nats"]),
            float(c35["rho"]),
            float(c55["rho"]),
        )
        delta_h0_35 = float(c35["delta_h0_bits"])
        record: dict[str, Any] = {
            "model_key": model_key,
            "model_id": cfg["model_id"],
            "model_revision": model_rev,
            "status": "ok",
            "cal_split": "wildchat[0:32]",
            "prompt_ids": prompt_ids,
            "exp_family": exp_family,
            "n_seeds": pc.CAL_N_SEEDS,
            "k_cal": cal.CAL_K_DRAWS,
            "layer_indices": list(layer_indices),
            "p_perp": pc.P_PERP_ENABLED,
            "embed_mean": round(embed_stats[0], 8),
            "embed_std": round(embed_stats[1], 8),
            "rsp_kl15_L20": rsp_res,
            "diagnostic": {
                "delta_h0_35_bits": round(delta_h0_35, 6),
                "beta_35_55": round(beta, 6),
                "classification": cal.classify_calibration_signature(delta_h0_35, beta),
            },
            "elapsed_s": round(time.monotonic() - t0, 2),
        }
        record.update(const_res)

        expected_prefill_tokens = total_prompt_tokens * len(layer_indices) * cal.CAL_K_DRAWS * pc.CAL_N_SEEDS
        injected_prefill_tokens = int(c35["prefill_tokens_injected"])
        build_and_validate_a2_run_meta(
            stage="cal",
            arm_name=None,
            model_id=cfg["model_id"],
            model_revision=model_rev,
            benchmark="noveltybench",
            prompt_ids=prompt_ids,
            exp_family=exp_family,
            seed_idx=0,
            dtype=str(cfg["dtype"]),
            enforce_eager=True,
            cudagraph_mode=None,
            layer_indices=layer_indices,
            sampling_params={
                "kind": "hf_calibration_forward_pass",
                "k_draws": cal.CAL_K_DRAWS,
                "n_seeds": pc.CAL_N_SEEDS,
            },
            prefill_tokens_injected=injected_prefill_tokens,
            expected_prefill_tokens=expected_prefill_tokens,
            decode_tokens_injected=0,
            calibration_dose={"kind": "prefill_rho", "rho": float(c35["rho"])},
            realized_kl0=float(c35["kl_fwd_nats"]),
            extra={
                "model_key": model_key,
                "seed_indices": list(range(pc.CAL_N_SEEDS)),
                "cal_split": "wildchat[0:32]",
                "elapsed_s": record["elapsed_s"],
            },
            out_path=meta_path,
        )
        cm.write_json_atomic(cal_path, record)
        print(f"a2_cal_done model={model_key} elapsed_s={record['elapsed_s']}", flush=True)
        return record
    finally:
        cal.release_hf_model(model, tokenizer)


def run_a2_calibrate(args: argparse.Namespace) -> None:
    pca2.assert_parent_lock2()
    model_keys = _parse_a2_models(args.models)
    cal_items = cal.load_calibration_items()
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    calibrated_doses: dict[str, dict[str, Any]] = {}
    diagnostics: dict[str, dict[str, Any]] = {}
    statuses: dict[str, str] = {}

    for mkey in model_keys:
        res = calibrate_a2_model(mkey, cal_items, out_dir, force=bool(args.force))
        statuses[mkey] = str(res.get("status", "unknown"))
        if res.get("status") == "ok":
            calibrated_doses[mkey] = cal._extract_locked_doses(mkey, res)
            if "diagnostic" in res:
                diagnostics[mkey] = res["diagnostic"]

    for mkey in pca2.A2_MODELS:
        if mkey in statuses:
            continue
        existing_path = out_dir / f"cal_{mkey}.json"
        if existing_path.is_file():
            existing = json.loads(existing_path.read_text(encoding="utf-8"))
            statuses[mkey] = str(existing.get("status", "unknown"))
            if existing.get("status") == "ok":
                calibrated_doses[mkey] = cal._extract_locked_doses(mkey, existing)
                if "diagnostic" in existing:
                    diagnostics[mkey] = existing["diagnostic"]

    summary = {
        "protocol_version": pca2.A2_PROTOCOL_VERSION,
        "parent_lock2_sha256": pca2.assert_parent_lock2(),
        "protocol_config_a2_sha256": pca2.protocol_config_a2_sha256(),
        "cal_split": "wildchat[0:32]",
        "prompt_ids": [it["id"] for it in cal_items],
        "exp_family": pca2.A2_EXP_FAMILIES["cal"],
        "n_seeds": pc.CAL_N_SEEDS,
        "k_cal": cal.CAL_K_DRAWS,
        "p_perp": pc.P_PERP_ENABLED,
        "diagnostics": diagnostics,
        "A2_CALIBRATED_DOSES": calibrated_doses,
        "model_statuses": statuses,
    }
    cm.write_json_atomic(out_dir / "A2_STAGE0_CALIBRATION_SUMMARY.json", summary)


def _compute_a2_hf_parity_reference(
    model_key: str,
    cal_items_8: list[dict[str, Any]],
    res_doses: list[tuple[str, float]],
    *,
    cal_items_dose: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    cfg = _assert_a2_model_key(model_key)
    exp_family = pca2.A2_EXP_FAMILIES["cal"]
    dose_items = list(cal_items_dose) if cal_items_dose is not None else list(cal_items_8)
    model, tokenizer, model_rev = load_a2_hf_model_and_tokenizer(model_key)
    try:
        assert_a2_thinking_disabled_in_template(tokenizer, model_key)
        layers, embed_tokens = cm.get_hf_layers_and_embed(model)
        device = next(model.parameters()).device
        hidden_size = int(embed_tokens.weight.shape[1])
        _assert_expected_hidden_size(hidden_size, model_key)
        layer_indices = tuple(int(i) for i in cfg["layer_indices"])
        mu_emb, sigma_emb = get_a2_embed_stats(model, model_key)
        pids8 = [render_a2_prompt_ids(tokenizer, it["prompt"], model_key) for it in cal_items_8]
        pids_dose = [render_a2_prompt_ids(tokenizer, it["prompt"], model_key) for it in dose_items]
        pad_id = int(tokenizer.eos_token_id or 0)

        z_draws = [
            cm.sample_mode_z(
                "voronoi",
                pf.DOSE_PARITY_K_DRAWS,
                pc.LATENT_DIM,
                np.random.default_rng(pc.seed_z_vec(exp_family, "voronoi", p_idx, 0)),
            )
            for p_idx in range(len(pids8))
        ]
        z_draws_dose = [
            cm.sample_mode_z(
                "voronoi",
                pf.DOSE_PARITY_K_DRAWS,
                pc.LATENT_DIM,
                np.random.default_rng(pc.seed_z_vec(exp_family, "voronoi", p_idx, 0)),
            )
            for p_idx in range(len(pids_dose))
        ]
        z_vecs = [z_draws[p_idx][0] for p_idx in range(len(pids8))]

        clean_lps_np: list[np.ndarray] = []
        clean_logits_np: list[np.ndarray] = []
        clean_lps_dose_np: list[np.ndarray] = []
        with torch.inference_mode():
            for pids in pids8:
                inp = torch.tensor([pids], dtype=torch.long, device=device)
                logits = model(input_ids=inp).logits[0, -1, :].float()
                lp = F.log_softmax(logits, dim=-1)
                clean_logits_np.append(logits.cpu().numpy())
                clean_lps_np.append(lp.cpu().numpy())
            for p_idx, pids in enumerate(pids_dose):
                if p_idx < len(pids8) and pids == pids8[p_idx]:
                    clean_lps_dose_np.append(clean_lps_np[p_idx])
                else:
                    inp = torch.tensor([pids], dtype=torch.long, device=device)
                    logits = model(input_ids=inp).logits[0, -1, :].float()
                    clean_lps_dose_np.append(F.log_softmax(logits, dim=-1).cpu().numpy())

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
                    pc.seed_proj_w(exp_family, 0),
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
                        pc.seed_proj_w(exp_family, 0),
                        device,
                    )
                    dose_lps: list[np.ndarray] = []
                    dose_kls: list[float] = []
                    dose_kls_k4: list[float] = []
                    dose_kls_k4_all: list[float] = []
                    for p_idx, pids in enumerate(pids_dose):
                        zt_all = torch.from_numpy(z_draws_dose[p_idx]).to(device=device, dtype=torch.float32)
                        for l_idx in layer_indices:
                            active_res[l_idx] = zt_all @ proj_w[l_idx].T
                        inp = torch.tensor([pids] * pf.DOSE_PARITY_K_DRAWS, dtype=torch.long, device=device)
                        lp_z_all = F.log_softmax(model(input_ids=inp).logits[:, -1, :].float(), dim=-1)
                        lp_0 = torch.from_numpy(clean_lps_dose_np[p_idx]).to(device=device)
                        kl_all = (lp_0.exp()[None, :] * (lp_0[None, :] - lp_z_all)).sum(dim=-1).cpu().tolist()
                        mean_p_kl = float(np.mean(kl_all))
                        dose_kls_k4_all.append(mean_p_kl)
                        if p_idx < len(pids8):
                            dose_kls.append(float(kl_all[0]))
                            dose_kls_k4.append(mean_p_kl)
                            dose_lps.append(lp_z_all[0].cpu().numpy())
                    res_by_dose[dose_key] = {
                        "rho": float(rho_val),
                        "res_lps_np": dose_lps,
                        "kl_hf": dose_kls,
                        "kl_hf_k4": dose_kls_k4,
                        "kl_hf_k4_dose": dose_kls_k4_all,
                    }
        finally:
            active_res.clear()
            for h in res_handles:
                h.remove()

        synth_unit = list(tokenizer.encode("The quick brown fox jumps over the lazy dog. ", add_special_tokens=False))
        if not synth_unit:
            synth_unit = [pad_id]
        reps = (pf.CHUNK_TEST_PROMPT_LEN // len(synth_unit)) + 2
        chunk_prompt_ids = (synth_unit * reps)[: pf.CHUNK_TEST_PROMPT_LEN]

        return {
            "model_revision": model_rev,
            "pad_id": pad_id,
            "hidden_size": hidden_size,
            "embed_mean": mu_emb,
            "embed_std": sigma_emb,
            "pids8": pids8,
            "pids_dose": pids_dose,
            "z_vecs": z_vecs,
            "z_draws": z_draws,
            "z_draws_dose": z_draws_dose,
            "clean_lps_np": clean_lps_np,
            "res_by_dose": res_by_dose,
            "hf_z0_max_logit_diff": float(max(hf_z0_max_logit_diffs)),
            "chunk_prompt_ids": chunk_prompt_ids,
        }
    finally:
        cal.release_hf_model(model, tokenizer)


def _run_a2_vllm_parity_suite_for_mode(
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

    cfg = _assert_a2_model_key(model_key)
    exp_family = pca2.A2_EXP_FAMILIES["cal"]
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    pids8: list[list[int]] = ref["pids8"]
    z_vecs: list[np.ndarray] = ref["z_vecs"]
    z_draws: list[np.ndarray] = ref["z_draws"]
    res_by_dose: dict[str, dict[str, Any]] = ref["res_by_dose"]
    total_pids8_tokens = sum(len(p) for p in pids8)
    expected_pids8_injected = total_pids8_tokens * len(layer_indices)
    primary_dose_key = "const_kl35" if "const_kl35" in res_by_dose else next(iter(res_by_dose))
    primary_rho = float(res_by_dose[primary_dose_key]["rho"])

    vllm_kwargs = build_a2_vllm_kwargs(
        model_key,
        max_model_len=4608,
        enable_prefix_caching=False,
        max_num_batched_tokens=pf.CHUNK_TEST_MAX_BATCHED_TOKENS,
        max_num_seqs=min(64, int(cfg["max_num_seqs"])),
        enforce_eager=enforce_eager,
        cudagraph_mode=cudagraph_mode,
    )
    llm = pf._create_vllm_engine(vllm_kwargs)
    inj = make_a2_vllm_injector(llm, layer_indices, pc.LATENT_DIM)

    try:
        tok = llm.get_tokenizer()
        assert_a2_thinking_disabled_in_template(tok, model_key)
        vllm_model_cls = f"{type(inj.mr.model).__module__}.{type(inj.mr.model).__name__}"
        vllm_layer0_cls = f"{type(inj.layers[0]).__module__}.{type(inj.layers[0]).__name__}"
        uses_run_layer = bool(getattr(inj, "uses_run_layer_wrapper", False))

        def sp1() -> Any:
            return SamplingParams(temperature=0.0, max_tokens=1, logprobs=pf.PARITY_TOPK)

        inj.clear()
        unpert_reqs = [(f"u{i}", pids8[i], sp1(), None, None) for i in range(len(pids8))]
        outs_unpert, clean_batch_logits = pf._run_vllm_batch_with_logits(llm, inj, unpert_reqs)
        unpert_lps = [pf._extract_vllm_step0_logprobs(outs_unpert[f"u{i}"]) for i in range(len(pids8))]

        inj.clear()
        inj.set_projection(primary_rho, pc.seed_proj_w(exp_family, 0))
        z_zero = np.zeros(pc.LATENT_DIM, dtype=np.float32)
        z0_reqs = [(f"z0_{i}", pids8[i], sp1(), z_zero, None) for i in range(len(pids8))]
        outs_z0 = cm.run_vllm_batch(llm, z0_reqs, inj)
        z0_lps = [pf._extract_vllm_step0_logprobs(outs_z0[f"z0_{i}"]) for i in range(len(pids8))]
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
            pf._max_abs_logprob_diff_maps(z0_lps[i], unpert_lps[i])[0]
            for i in range(len(pids8))
        ]
        clean_single_logits: list[Any | None] = []
        clean_vllm_lps: list[Any | None] = []
        clean_kls_hf_vs_vllm: list[float] = []
        clean_bvs_kls: list[float] = []
        clean_bvs_lp_diffs: list[float] = []
        z0_full_logit_diffs: list[float] = []
        for i in range(len(pids8)):
            inj.clear()
            out_cs, logits_c = pf._run_vllm_single_with_logits(llm, inj, f"lu{i}", pids8[i], sp1(), None, None)
            clean_single_logits.append(logits_c)
            clean_single_lp_map = pf._extract_vllm_step0_logprobs(out_cs)
            clean_bvs_lp_diffs.append(pf._max_abs_logprob_diff_maps(unpert_lps[i], clean_single_lp_map)[0])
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
            inj.set_projection(primary_rho, pc.seed_proj_w(exp_family, 0))
            _, logits_z0 = pf._run_vllm_single_with_logits(llm, inj, f"lz0_{i}", pids8[i], sp1(), z_zero, None)
            if logits_c is not None and logits_z0 is not None and logits_c.shape == logits_z0.shape:
                z0_full_logit_diffs.append(float((logits_z0 - logits_c).abs().max().item()))

        z0_max_abs_lp_diff = float(max(z0_vs_unpert_lp_diffs))
        z0_max_abs_logit_diff = (
            float(max(z0_full_logit_diffs)) if len(z0_full_logit_diffs) == len(pids8) else z0_max_abs_lp_diff
        )
        if z0_max_abs_lp_diff != 0.0:
            raise AssertionError(f"Live z=0 logprob parity failed for {model_key}: diff={z0_max_abs_lp_diff}")
        if z0_max_abs_logit_diff != 0.0:
            raise AssertionError(f"Live z=0 full-logit parity failed for {model_key}: diff={z0_max_abs_logit_diff}")

        res_parity_by_dose: dict[str, Any] = {}
        for dose_key, dose_ref in res_by_dose.items():
            rho_val = float(dose_ref["rho"])
            inj.clear()
            inj.set_projection(rho_val, pc.seed_proj_w(exp_family, 0))
            batch_res_reqs = [(f"r_{dose_key}_{i}", pids8[i], sp1(), z_vecs[i], None) for i in range(len(pids8))]
            outs_res_batch, res_batch_logits = pf._run_vllm_batch_with_logits(llm, inj, batch_res_reqs)
            if int(inj.prefill_tokens_injected) != expected_pids8_injected or int(inj.decode_tokens_injected) != 0:
                raise AssertionError(
                    f"Batched z!=0 conservation failed for {model_key} ({dose_key}): "
                    f"prefill={inj.prefill_tokens_injected}/{expected_pids8_injected}, decode={inj.decode_tokens_injected}"
                )

            dose_records: list[dict[str, Any]] = []
            for i in range(len(pids8)):
                logits_c = clean_single_logits[i]
                inj.clear()
                inj.set_projection(rho_val, pc.seed_proj_w(exp_family, 0))
                out_r, logits_r = pf._run_vllm_single_with_logits(
                    llm, inj, f"sr_{dose_key}_{i}", pids8[i], sp1(), z_vecs[i], None
                )
                vllm_lp_batch = pf._extract_vllm_step0_logprobs(outs_res_batch[f"r_{dose_key}_{i}"])
                vllm_lp_single = pf._extract_vllm_step0_logprobs(out_r)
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
                    kl_vllm = pf._top20_tail_kl(ref["clean_lps_np"][i], vllm_lp_batch)
                    pert_kl_hv = float("nan")
                    excess_p = float("nan")
                    pert_bvs_kl = float("nan")
                    bvs_excess = float("nan")
                kl_hf = float(dose_ref["kl_hf"][i])
                dose_records.append(
                    {
                        "prompt_idx": i,
                        "excess_kl_nats": round(excess_p, 6) if math.isfinite(excess_p) else None,
                        "kl_hf_nats": round(kl_hf, 6),
                        "kl_vllm_nats": round(kl_vllm, 6),
                        "abs_kl_diff_nats": round(abs(kl_vllm - kl_hf), 6),
                        "pert_bvs_kl_nats": round(pert_bvs_kl, 6) if math.isfinite(pert_bvs_kl) else None,
                        "bvs_excess_kl_nats": round(bvs_excess, 6) if math.isfinite(bvs_excess) else None,
                        "batch_vs_single_max_lp_diff": round(
                            pf._max_abs_logprob_diff_maps(vllm_lp_batch, vllm_lp_single)[0], 6
                        ),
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

            mean_res_kl_hf = float(np.mean([r["kl_hf_nats"] for r in dose_records]))
            mean_res_kl_vllm = float(np.mean([r["kl_vllm_nats"] for r in dose_records]))
            pids_dose: list[list[int]] = ref.get("pids_dose", pids8)
            z_draws_dose: list[np.ndarray] = ref.get("z_draws_dose", z_draws)
            dose_n_prompts = len(pids_dose)
            median_dose_diff = float("nan")
            if all(v is not None for v in clean_vllm_lps):
                clean_vllm_dose_lps: list[Any] = list(clean_vllm_lps)
                if len(pids_dose) > len(pids8):
                    for i in range(len(pids8), len(pids_dose)):
                        inj.clear()
                        _, lc_extra = pf._run_vllm_single_with_logits(
                            llm, inj, f"lud{i}", pids_dose[i], sp1(), None, None
                        )
                        clean_vllm_dose_lps.append(F.log_softmax(lc_extra, dim=-1) if lc_extra is not None else None)
                if all(v is not None for v in clean_vllm_dose_lps):
                    inj.clear()
                    inj.set_projection(rho_val, pc.seed_proj_w(exp_family, 0))
                    k4_reqs = [
                        (f"rk4_{dose_key}_{i}_{r}", pids_dose[i], sp1(), z_draws_dose[i][r], None)
                        for i in range(len(pids_dose))
                        for r in range(len(z_draws_dose[i]))
                    ]
                    _, k4_logits = pf._run_vllm_batch_with_logits(llm, inj, k4_reqs)
                    if len(k4_logits) == len(k4_reqs):
                        v_k4_means = []
                        for i in range(len(pids_dose)):
                            lp0_v = clean_vllm_dose_lps[i]
                            p0_v = lp0_v.exp()
                            v_draws = [
                                float(
                                    (p0_v * (lp0_v - F.log_softmax(k4_logits[f"rk4_{dose_key}_{i}_{r}"], dim=-1)))
                                    .sum()
                                    .item()
                                )
                                for r in range(len(z_draws_dose[i]))
                            ]
                            v_k4_means.append(float(np.mean(v_draws)))
                        hf_k4_means = list(dose_ref.get("kl_hf_k4_dose", dose_ref["kl_hf_k4"]))
                        mean_res_kl_hf = float(np.mean(hf_k4_means))
                        mean_res_kl_vllm = float(np.mean(v_k4_means))
                        median_dose_diff = float(np.median(np.asarray(v_k4_means) - np.asarray(hf_k4_means)))
            abs_mean_res_kl_diff = abs(mean_res_kl_vllm - mean_res_kl_hf)

            is_nvfp4 = str(cfg.get("dtype")) == "nvfp4_mxfp8"
            valid_clean_bvs = [v for v in clean_bvs_kls if math.isfinite(v)]
            mean_clean_bvs = float(np.mean(valid_clean_bvs)) if len(valid_clean_bvs) == len(pids8) else float("inf")
            max_clean_bvs = float(max(valid_clean_bvs)) if len(valid_clean_bvs) == len(pids8) else float("inf")
            mean_bvs_pert = float(np.mean(valid_bvs_pert)) if len(valid_bvs_pert) == len(pids8) else float("inf")

            if is_nvfp4:
                nv_pol = pca2.A2_NVFP4_PARITY_POLICY
                mult = float(nv_pol["bvs_clean_multiplier"])
                bvs_mean_cap = mult * max(mean_clean_bvs, pf.PARITY_EXCESS_MEAN_TOL_NATS)
                bvs_max_cap = mult * max(max_clean_bvs, pf.PARITY_BATCH_VS_SINGLE_TOL)
                if mean_bvs_pert > bvs_mean_cap or max_bvs_pert > bvs_max_cap:
                    raise AssertionError(
                        f"NVFP4 residual batch-vs-single parity failed for {model_key} ({dose_key}): "
                        f"mean_pert_bvs={mean_bvs_pert:.6f} (cap={bvs_mean_cap:.6f}, clean={mean_clean_bvs:.6f}), "
                        f"max_pert_bvs={max_bvs_pert:.6f} (cap={bvs_max_cap:.6f}, clean={max_clean_bvs:.6f})"
                    )
                if mean_excess >= float(nv_pol["mean_excess_hv_tol_nats"]) or max_excess >= float(
                    nv_pol["max_excess_hv_tol_nats"]
                ):
                    raise AssertionError(
                        f"NVFP4 residual direct excess parity failed for {model_key} ({dose_key}): "
                        f"mean_excess={mean_excess:.6f} (cap={nv_pol['mean_excess_hv_tol_nats']}), "
                        f"max_excess={max_excess:.6f} (cap={nv_pol['max_excess_hv_tol_nats']})"
                    )
                if not math.isfinite(median_dose_diff) or abs(median_dose_diff) >= float(
                    nv_pol["abs_median_kl_diff_tol_nats"]
                ):
                    raise AssertionError(
                        f"NVFP4 residual median dose parity failed for {model_key} ({dose_key}): "
                        f"median_kl_diff={median_dose_diff:.6f}"
                    )
                if abs_mean_res_kl_diff >= float(nv_pol["abs_mean_kl_diff_tol_nats"]):
                    raise AssertionError(
                        f"NVFP4 residual mean dose parity failed for {model_key} ({dose_key}): "
                        f"abs_mean_kl_diff={abs_mean_res_kl_diff:.6f} >= {nv_pol['abs_mean_kl_diff_tol_nats']}"
                    )
            else:
                if (
                    mean_bvs_ex >= pf.PARITY_EXCESS_MEAN_TOL_NATS
                    or max_bvs_ex >= pf.PARITY_EXCESS_MAX_TOL_NATS
                    or max_bvs_pert >= pf.PARITY_BATCH_VS_SINGLE_TOL
                ):
                    raise AssertionError(
                        f"Residual batch-vs-single parity failed for {model_key} ({dose_key}): "
                        f"mean_bvs_excess={mean_bvs_ex:.6f}, max_bvs_excess={max_bvs_ex:.6f}, max_pert_bvs_kl={max_bvs_pert:.6f}"
                    )
                if mean_excess >= pf.PARITY_EXCESS_MEAN_TOL_NATS or max_excess >= pf.PARITY_EXCESS_MAX_TOL_NATS:
                    raise AssertionError(
                        f"Residual direct excess parity failed for {model_key} ({dose_key}): "
                        f"mean_excess={mean_excess:.6f}, max_excess={max_excess:.6f}"
                    )
                if abs_mean_res_kl_diff >= pf.PARITY_KL_TOL_NATS:
                    raise AssertionError(
                        f"Residual dose parity failed for {model_key} ({dose_key}): "
                        f"abs_mean_kl_diff={abs_mean_res_kl_diff:.6f} >= {pf.PARITY_KL_TOL_NATS}"
                    )

            res_parity_by_dose[dose_key] = {
                "rho": rho_val,
                "parity_policy": "nvfp4_unperturbed_floor" if is_nvfp4 else "bf16_strict",
                "dose_parity_n_prompts": dose_n_prompts,
                "mean_clean_bvs_kl_nats": round(mean_clean_bvs, 6) if math.isfinite(mean_clean_bvs) else None,
                "max_clean_bvs_kl_nats": round(max_clean_bvs, 6) if math.isfinite(max_clean_bvs) else None,
                "mean_pert_bvs_kl_nats": round(mean_bvs_pert, 6) if math.isfinite(mean_bvs_pert) else None,
                "max_pert_bvs_kl_nats": round(max_bvs_pert, 6) if math.isfinite(max_bvs_pert) else None,
                "mean_excess_kl_nats": round(mean_excess, 6),
                "max_excess_kl_nats": round(max_excess, 6),
                "mean_bvs_excess_kl_nats": round(mean_bvs_ex, 6),
                "max_bvs_excess_kl_nats": round(max_bvs_ex, 6),
                "mean_kl_hf_nats": round(mean_res_kl_hf, 6),
                "mean_kl_vllm_nats": round(mean_res_kl_vllm, 6),
                "abs_mean_kl_diff_nats": round(abs_mean_res_kl_diff, 6),
                "median_kl_diff_nats": round(median_dose_diff, 6) if math.isfinite(median_dose_diff) else None,
                "per_prompt": dose_records,
            }

        inj.clear()
        inj.set_projection(primary_rho, pc.seed_proj_w(exp_family, 0))
        chunk_pids: list[int] = ref["chunk_prompt_ids"]
        sp_chunk = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
        cm.run_vllm_batch(llm, [("chunk4096", chunk_pids, sp_chunk, z_vecs[0], None)], inj)
        chunk_expected = len(chunk_pids) * len(layer_indices)
        chunk_injected = int(inj.prefill_tokens_injected)
        chunk_decode = int(inj.decode_tokens_injected)
        chunk_events = int(inj.inject_events)
        min_expected_chunks = math.ceil(len(chunk_pids) / pf.CHUNK_TEST_MAX_BATCHED_TOKENS)
        if chunk_injected != chunk_expected or chunk_decode != 0:
            raise AssertionError(
                f"4096-token chunked prefill conservation failed for {model_key}: "
                f"prefill={chunk_injected}/{chunk_expected}, decode={chunk_decode}"
            )
        if chunk_events < min_expected_chunks * len(layer_indices):
            raise AssertionError(
                f"4096-token chunked prefill did not chunk for {model_key}: "
                f"events={chunk_events} < {min_expected_chunks * len(layer_indices)}"
            )

        inj.clear()
        inj.set_projection(primary_rho, pc.seed_proj_w(exp_family, 0))
        eng = llm.llm_engine
        sp_a = SamplingParams(temperature=0.0, max_tokens=8, ignore_eos=True)
        sp_a.output_kind = RequestOutputKind.FINAL_ONLY
        sp_b = SamplingParams(temperature=0.0, max_tokens=4, ignore_eos=True)
        sp_b.output_kind = RequestOutputKind.FINAL_ONLY

        id_a = eng.add_request("mix_a", TokensPrompt(prompt_token_ids=pids8[0]), sp_a) or "mix_a"
        inj.register_z(id_a, z_vecs[0])
        eng.step()

        id_b = eng.add_request("mix_b", TokensPrompt(prompt_token_ids=pids8[1]), sp_b) or "mix_b"
        inj.register_z(id_b, z_vecs[1])
        while eng.has_unfinished_requests():
            eng.step()

        mix_expected = (len(pids8[0]) + len(pids8[1])) * len(layer_indices)
        mix_injected = int(inj.prefill_tokens_injected)
        mix_decode = int(inj.decode_tokens_injected)
        if mix_injected != mix_expected or mix_decode != 0:
            raise AssertionError(
                f"Mixed prefill+decode conservation failed for {model_key}: "
                f"prefill={mix_injected}/{mix_expected}, decode={mix_decode}"
            )

        return {
            "passed": True,
            "model_key": model_key,
            "vllm_model_class": vllm_model_cls,
            "vllm_layer0_class": vllm_layer0_cls,
            "uses_run_layer_wrapper": uses_run_layer,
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
                "hf_z0_max_logit_diff": round(float(ref["hf_z0_max_logit_diff"]), 8),
            },
            "residual_z_parity": res_parity_by_dose,
            "chunk_invariant_conservation": {
                "prompt_len": len(chunk_pids),
                "max_num_batched_tokens": pf.CHUNK_TEST_MAX_BATCHED_TOKENS,
                "prefill_tokens_injected": chunk_injected,
                "expected_prefill_tokens": chunk_expected,
                "decode_tokens_injected": chunk_decode,
                "inject_events": chunk_events,
            },
            "mixed_prefill_decode_conservation": {
                "prompt_lens": [len(pids8[0]), len(pids8[1])],
                "prefill_tokens_injected": mix_injected,
                "expected_prefill_tokens": mix_expected,
                "decode_tokens_injected": mix_decode,
            },
        }
    finally:
        pf._release_vllm_engine(llm, inj)


def run_a2_hook_parity(args: argparse.Namespace) -> None:
    pca2.assert_parent_lock2()
    model_keys = _parse_a2_models(args.models)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_dir = Path(args.cal_dir) if args.cal_dir is not None else out_dir
    cal_items_all = cal.load_calibration_items()
    cal_items_8 = cal_items_all[: pf.PARITY_SINGLE_PROMPTS]

    for model_key in model_keys:
        cfg = _assert_a2_model_key(model_key)
        dose_35 = resolve_a2_calibrated_dose(
            model_key,
            {"arm": "voronoi_kl35", "mode": "voronoi", "rho_key": "const_kl35"},
            cal_dir=cal_dir,
        )
        res_doses = [("const_kl35", float(dose_35["rho"]))]
        ref = _compute_a2_hf_parity_reference(model_key, cal_items_8, res_doses, cal_items_dose=cal_items_all)
        vexec = dict(cfg.get("vllm_execution") or {})
        eager_flag = vexec.get("enforce_eager")
        resolved_eager = True if eager_flag is None else bool(eager_flag)
        result = _run_a2_vllm_parity_suite_for_mode(
            model_key,
            ref,
            enforce_eager=resolved_eager,
            cudagraph_mode=vexec.get("cudagraph_mode"),
        )
        result["protocol_version"] = pca2.A2_PROTOCOL_VERSION
        result["parent_lock2_sha256"] = pca2.assert_parent_lock2()
        result["protocol_config_a2_sha256"] = pca2.protocol_config_a2_sha256()
        cm.write_json_atomic(out_dir / f"hook_parity_{model_key}.json", result)
        z0_info = result["live_z0_parity"]
        primary_res = next(iter(result["residual_z_parity"].values()))
        build_and_validate_a2_run_meta(
            stage="cal",
            arm_name=None,
            model_id=str(cfg["model_id"]),
            model_revision=str(ref["model_revision"]),
            benchmark="noveltybench",
            prompt_ids=[it["id"] for it in cal_items_all],
            exp_family=pca2.A2_EXP_FAMILIES["cal"],
            seed_idx=0,
            dtype=str(cfg["dtype"]),
            enforce_eager=bool(resolved_eager),
            cudagraph_mode=vexec.get("cudagraph_mode"),
            layer_indices=tuple(int(i) for i in cfg["layer_indices"]),
            sampling_params={"kind": "vllm_hook_parity", "max_tokens": 1, "temperature": 0.0},
            prefill_tokens_injected=int(z0_info["prefill_tokens_injected"]),
            expected_prefill_tokens=int(z0_info["expected_prefill_tokens"]),
            decode_tokens_injected=int(z0_info["decode_tokens_injected"]),
            calibration_dose={"kind": "prefill_rho", "rho": float(primary_res["rho"])},
            realized_kl0=float(primary_res["mean_kl_vllm_nats"]),
            extra={"model_key": model_key, "passed": True},
            out_path=out_dir / f"hook_parity_{model_key}.meta.json",
        )
        print(f"a2_hook_parity_pass model={model_key} uses_run_layer={result['uses_run_layer_wrapper']}", flush=True)


def _measure_a2_realized_kl0(
    model: Any,
    tokenizer: Any,
    model_key: str,
    prompt_ids_list: list[list[int]],
    mode: str,
    dose: dict[str, Any],
    *,
    exp_family: str,
    n_seeds: int = nb.DOSE_TRANSFER_N_SEEDS,
    k_rollouts: int = nb.NB_K_ROLLOUTS,
    clean_lps: list[Any] | None = None,
    prompt_indices: list[int] | None = None,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    cfg = _assert_a2_model_key(model_key)
    p_indices = list(range(len(prompt_ids_list))) if prompt_indices is None else [int(i) for i in prompt_indices]
    dev = next(model.parameters()).device
    layers, embed_tok = cm.get_hf_layers_and_embed(model)
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    hidden_size = int(embed_tok.weight.shape[1])
    _assert_expected_hidden_size(hidden_size, model_key)
    base_lps = clean_lps if clean_lps is not None else nb.compute_clean_final_logprobs(model, prompt_ids_list)

    per_seed_means: list[float] = []
    if mode not in cm.PERTURBATION_MODES:
        raise ValueError(f"Unsupported A2 dose_transfer mode: {mode!r}")

    rho = float(dose["rho"])
    active_delta: dict[int, Any] = {}

    def make_hook(l_idx: int):
        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
            delta = active_delta.get(l_idx)
            if delta is None:
                return out
            return cal._add_delta_to_hf_output(out, delta)

        return _hook

    handles = [layers[l_idx].register_forward_hook(make_hook(l_idx)) for l_idx in layer_indices]
    try:
        with torch.inference_mode():
            for seed_idx in range(n_seeds):
                proj_w = cm.make_proj_weights(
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
                    z_mat = cm.sample_mode_z(mode, k_rollouts, pc.LATENT_DIM, rng_z)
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

    return {
        "mode": mode,
        "dose": dose,
        "n_prompts": len(prompt_ids_list),
        "n_seeds": int(n_seeds),
        "k_rollouts": int(k_rollouts),
        "mean_kl0": round(float(np.mean(per_seed_means)), 6),
        "std_across_seeds": round(float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else 0.0, 6),
        "per_seed_mean_kl0": [round(x, 6) for x in per_seed_means],
    }


def _unique_a2_stage_c_dose_specs(model_key: str) -> list[tuple[str, str, str, dict[str, Any]]]:
    seen: set[str] = set()
    specs: list[tuple[str, str, str, dict[str, Any]]] = []
    for arm_name in pc.STAGE_C_ARMS:
        arm_cfg = pc.lookup_arm("stage_c", arm_name)
        mode = arm_cfg.get("mode")
        if mode is None:
            continue
        rho_key = str(arm_cfg["rho_key"])
        key = nb.dose_transfer_key(mode, rho_key)
        if key in seen:
            continue
        seen.add(key)
        specs.append((key, mode, rho_key, resolve_a2_calibrated_dose(model_key, arm_cfg)))
    return specs


def _is_valid_completed_a2_run(
    gen_path: Path,
    meta_path: Path,
    *,
    expected_rows: int,
    stage: str,
    arm_name: str,
    model_id: str,
    prompt_ids: list[str],
) -> bool:
    if not cm.is_complete_jsonl_any(gen_path, expected_rows):
        return False
    if not meta_path.is_file():
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pca2.validate_a2_run_meta(meta, stage=stage, arm_name=arm_name)
    except (OSError, ValueError, TypeError):
        return False
    return meta.get("model_id") == model_id and meta.get("prompt_ids") == prompt_ids


def _measure_a2_realized_kl0_vllm(
    model_key: str,
    prompt_ids_list: list[list[int]],
    mode: str,
    dose: dict[str, Any],
    *,
    exp_family: str,
    n_seeds: int = nb.DOSE_TRANSFER_N_SEEDS,
    k_rollouts: int = nb.NB_K_ROLLOUTS,
    prompt_indices: list[int] | None = None,
) -> dict[str, Any]:
    import torch.nn.functional as F
    from vllm import SamplingParams

    cfg = _assert_a2_model_key(model_key)
    p_indices = list(range(len(prompt_ids_list))) if prompt_indices is None else [int(i) for i in prompt_indices]
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    rho = float(dose["rho"])
    vllm_kw = build_a2_vllm_kwargs(model_key, max_model_len=4096, enable_prefix_caching=False)
    llm = pf._create_vllm_engine(vllm_kw)
    inj = make_a2_vllm_injector(llm, layer_indices, pc.LATENT_DIM)
    try:
        sp1 = lambda: SamplingParams(temperature=0.0, max_tokens=1, logprobs=pf.PARITY_TOPK)
        inj.clear()
        clean_reqs = [(f"dt_u_{p_idx}", pids, sp1(), None, None) for p_idx, pids in enumerate(prompt_ids_list)]
        _, clean_logits_map = pf._run_vllm_batch_with_logits(llm, inj, clean_reqs)
        if len(clean_logits_map) != len(clean_reqs):
            raise RuntimeError(
                f"vLLM batched clean logits count mismatch for {model_key}: {len(clean_logits_map)} != {len(clean_reqs)}"
            )
        clean_lps = [F.log_softmax(clean_logits_map[f"dt_u_{p_idx}"], dim=-1) for p_idx in range(len(prompt_ids_list))]

        per_seed_means: list[float] = []
        for seed_idx in range(n_seeds):
            inj.clear()
            inj.set_projection(rho, pc.seed_proj_w(exp_family, seed_idx))
            reqs = []
            for p_idx, pids in enumerate(prompt_ids_list):
                p_seed_idx = p_indices[p_idx]
                rng_z = np.random.default_rng(pc.seed_z_vec(exp_family, mode, p_seed_idx, seed_idx))
                z_mat = cm.sample_mode_z(mode, k_rollouts, pc.LATENT_DIM, rng_z)
                for r_idx in range(k_rollouts):
                    reqs.append((f"dt_{seed_idx}_{p_idx}_{r_idx}", pids, sp1(), z_mat[r_idx], None))
            _, out_logits = pf._run_vllm_batch_with_logits(llm, inj, reqs)
            if len(out_logits) != len(reqs):
                raise RuntimeError(
                    f"vLLM dose_transfer logits count mismatch for {model_key} s{seed_idx}: {len(out_logits)} != {len(reqs)}"
                )
            prompt_kls: list[float] = []
            for p_idx in range(len(prompt_ids_list)):
                lp0 = clean_lps[p_idx]
                p0 = lp0.exp()
                r_kls = [
                    float((p0 * (lp0 - F.log_softmax(out_logits[f"dt_{seed_idx}_{p_idx}_{r_idx}"], dim=-1))).sum().item())
                    for r_idx in range(k_rollouts)
                ]
                prompt_kls.append(float(np.mean(r_kls)))
            per_seed_means.append(float(np.mean(prompt_kls)))

        return {
            "mode": mode,
            "dose": dose,
            "n_prompts": len(prompt_ids_list),
            "n_seeds": int(n_seeds),
            "k_rollouts": int(k_rollouts),
            "mean_kl0": round(float(np.mean(per_seed_means)), 6),
            "std_across_seeds": round(float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else 0.0, 6),
            "per_seed_mean_kl0": [round(x, 6) for x in per_seed_means],
        }
    finally:
        pf._release_vllm_engine(llm, inj)


def run_a2_stage_c_dose_transfer(model_key: str, out_dir: Path) -> dict[str, Any]:
    require_a2_stage_c_lock(model_key)
    out_dir.mkdir(parents=True, exist_ok=True)
    dt_path = out_dir / f"dose_transfer_a2_{model_key}.json"
    specs = _unique_a2_stage_c_dose_specs(model_key)
    parent_sha = pca2.assert_parent_lock2()
    a2_sha = pca2.protocol_config_a2_sha256()

    cached: dict[str, Any] = {}
    if dt_path.is_file():
        doc = json.loads(dt_path.read_text(encoding="utf-8"))
        if (
            doc.get("protocol_version") == pca2.A2_PROTOCOL_VERSION
            and doc.get("parent_lock2_sha256") == parent_sha
            and doc.get("protocol_config_a2_sha256") == a2_sha
            and doc.get("model_key") == model_key
        ):
            cached = dict(doc.get("measurements", {}))

    missing = [s for s in specs if s[0] not in cached]
    if not missing and dt_path.is_file():
        print(f"a2_dose_transfer_cached model={model_key} keys={sorted(cached)} path={dt_path}", flush=True)
        return json.loads(dt_path.read_text(encoding="utf-8"))

    import torch

    items = nb.load_wildchat_slice("post_lock2_dose_transfer")
    prompt_indices = [it["idx"] for it in items]
    exp_family = pca2.A2_EXP_FAMILIES["stage_c"]
    t0 = time.monotonic()
    mod, tok, rev = load_a2_hf_model_and_tokenizer(model_key)
    try:
        assert_a2_thinking_disabled_in_template(tok, model_key)
        pids_list = [render_a2_prompt_ids(tok, it["prompt"], model_key) for it in items]
        clean_lps = nb.compute_clean_final_logprobs(mod, pids_list)
        for key, mode, rho_key, dose in missing:
            t1 = time.monotonic()
            res = _measure_a2_realized_kl0(
                mod,
                tok,
                model_key,
                pids_list,
                mode,
                dose,
                exp_family=exp_family,
                n_seeds=nb.DOSE_TRANSFER_N_SEEDS,
                k_rollouts=nb.NB_K_ROLLOUTS,
                clean_lps=clean_lps,
                prompt_indices=prompt_indices,
            )
            res["rho_key"] = rho_key
            res["elapsed_s"] = round(time.monotonic() - t1, 2)
            cached[key] = res
            print(
                f"a2_dose_transfer model={model_key} key={key} realized_kl0={res['mean_kl0']:.5f} "
                f"std={res['std_across_seeds']:.5f} elapsed_s={res['elapsed_s']:.1f}",
                flush=True,
            )
    finally:
        del mod, tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    if str(pca2.A2_MODELS[model_key].get("dtype")) == "nvfp4_mxfp8":
        for key, mode, rho_key, dose in missing:
            t_v = time.monotonic()
            v_res = _measure_a2_realized_kl0_vllm(
                model_key,
                pids_list,
                mode,
                dose,
                exp_family=exp_family,
                n_seeds=nb.DOSE_TRANSFER_N_SEEDS,
                k_rollouts=nb.NB_K_ROLLOUTS,
                prompt_indices=prompt_indices,
            )
            hf_entry = cached[key]
            hf_entry["dose_engine"] = "vllm_nvfp4"
            hf_entry["hf_bf16_mean_kl0"] = hf_entry["mean_kl0"]
            hf_entry["hf_bf16_std_across_seeds"] = hf_entry["std_across_seeds"]
            hf_entry["hf_bf16_per_seed_mean_kl0"] = hf_entry["per_seed_mean_kl0"]
            hf_entry["mean_kl0"] = v_res["mean_kl0"]
            hf_entry["std_across_seeds"] = v_res["std_across_seeds"]
            hf_entry["per_seed_mean_kl0"] = v_res["per_seed_mean_kl0"]
            hf_entry["vllm_elapsed_s"] = round(time.monotonic() - t_v, 2)
            print(
                f"a2_dose_transfer_vllm model={model_key} key={key} vllm_kl0={v_res['mean_kl0']:.5f} "
                f"hf_bf16_kl0={hf_entry['hf_bf16_mean_kl0']:.5f} elapsed_s={hf_entry['vllm_elapsed_s']:.1f}",
                flush=True,
            )
    else:
        for key, _mode, _rho_key, _dose in missing:
            cached[key]["dose_engine"] = "hf_bf16"

    payload = {
        "protocol_version": pca2.A2_PROTOCOL_VERSION,
        "parent_lock2_sha256": parent_sha,
        "protocol_config_a2_sha256": a2_sha,
        "eval_stage": "stage_c",
        "model_key": model_key,
        "model_id": pca2.A2_MODELS[model_key]["model_id"],
        "model_revision": rev,
        "split": "wildchat[200:264]",
        "prompt_ids": [it["id"] for it in items],
        "exp_family": exp_family,
        "elapsed_total_s": round(time.monotonic() - t0, 2),
        "measurements": cached,
    }
    cm.write_json_atomic(dt_path, payload)
    return payload


def run_a2_stage_c_generate(
    model_key: str,
    out_dir: Path,
    runs: list[dict[str, Any]],
    *,
    dose_transfer_doc: dict[str, Any],
) -> None:
    require_a2_stage_c_lock(model_key)
    nb.configure_runtime_env()

    eval_items = nb.load_wildchat_slice("confirmatory_eval")
    prompt_ids = [it["id"] for it in eval_items]
    model_cfg = pca2.A2_MODELS[model_key]
    model_id = str(model_cfg["model_id"])
    layer_indices = tuple(int(i) for i in model_cfg["layer_indices"])
    vexec = model_cfg["vllm_execution"]
    exp_family = pca2.A2_EXP_FAMILIES["stage_c"]
    measurements = dose_transfer_doc.get("measurements", {})

    gen_dir = out_dir / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)

    pending = [
        r
        for r in runs
        if not _is_valid_completed_a2_run(
            gen_dir / f"{r['run']}.jsonl.gz",
            gen_dir / f"{r['run']}.meta.json",
            expected_rows=len(eval_items),
            stage="stage_c",
            arm_name=r["arm"],
            model_id=model_id,
            prompt_ids=prompt_ids,
        )
    ]
    if not pending:
        print(f"a2_stage_c_gen_complete model={model_key} runs={len(runs)} pending=0", flush=True)
        return

    import torch
    from vllm import LLM

    model_rev = cm.get_hf_model_revision(model_id)
    vllm_kw = build_a2_vllm_kwargs(model_key, max_model_len=4096, enable_prefix_caching=False)
    llm = LLM(**vllm_kw)
    tok = llm.get_tokenizer()
    assert_a2_thinking_disabled_in_template(tok, model_key)
    inj = make_a2_vllm_injector(llm, layer_indices, pc.LATENT_DIM)
    special_ids = set(getattr(tok, "all_special_ids", None) or [])
    if tok.eos_token_id is not None:
        special_ids.add(int(tok.eos_token_id))
    extra_stops = tuple(model_cfg.get("extra_stop_tokens", ()))
    unk_id = getattr(tok, "unk_token_id", None)
    for stop_str in extra_stops:
        tid = tok.convert_tokens_to_ids(stop_str)
        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
            special_ids.add(int(tid))

    pids_by_idx = {it["idx"]: render_a2_prompt_ids(tok, it["prompt"], model_key) for it in eval_items}
    total_prompt_tokens = sum(len(pids_by_idx[it["idx"]]) for it in eval_items)

    try:
        for entry in pending:
            t0 = time.monotonic()
            run_name = entry["run"]
            arm_name = entry["arm"]
            seed_idx = int(entry["seed_idx"])
            arm_cfg = pc.lookup_arm("stage_c", arm_name)
            mode = arm_cfg.get("mode")
            family = arm_cfg.get("family")
            dose = resolve_a2_calibrated_dose(model_key, arm_cfg)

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
                        make_a2_vllm_sampling_params(
                            s1_cfg,
                            model_key,
                            seed=pc.seed_sampler(exp_family, it["idx"], r_idx, seed_idx),
                            tokenizer=tok,
                        ),
                        None,
                        None,
                    )
                    for it in eval_items
                    for r_idx in range(nb.NB_K_ROLLOUTS)
                ]
                s1_outs = cm.run_vllm_batch(llm, s1_reqs, inj)
                s2_reqs: list[tuple[str, list[int], Any, np.ndarray | None, tuple[int, np.ndarray] | None]] = []
                for it in eval_items:
                    for r_idx in range(nb.NB_K_ROLLOUTS):
                        rid = f"p{it['idx']:04d}_r{r_idx}"
                        c1 = s1_outs[rid].outputs[0]
                        if c1.finish_reason == "length":
                            s2_seed = pc.seed_sampler_stage2(exp_family, it["idx"], r_idx, seed_idx)
                            s2_reqs.append(
                                (
                                    rid,
                                    pids_by_idx[it["idx"]] + list(c1.token_ids),
                                    make_a2_vllm_sampling_params(s2_cfg, model_key, seed=s2_seed, tokenizer=tok),
                                    None,
                                    None,
                                )
                            )
                s2_outs = cm.run_vllm_batch(llm, s2_reqs, inj) if s2_reqs else {}
                rows_out: list[dict[str, Any]] = []
                total_gen_toks = 0
                for it in eval_items:
                    gens: list[str] = []
                    token_lens: list[int] = []
                    non_eos_lens: list[int] = []
                    zero_eos: list[bool] = []
                    finish_reasons: list[str] = []
                    for r_idx in range(nb.NB_K_ROLLOUTS):
                        rid = f"p{it['idx']:04d}_r{r_idx}"
                        c1 = s1_outs[rid].outputs[0]
                        tids = list(c1.token_ids)
                        fin = str(c1.finish_reason)
                        if rid in s2_outs:
                            c2 = s2_outs[rid].outputs[0]
                            tids.extend(list(c2.token_ids))
                            fin = str(c2.finish_reason)
                        decoded = tok.decode(tids, skip_special_tokens=True)
                        if fin == "stop":
                            decoded = _strip_trailing_stop_strings(decoded, extra_stops)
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
                    "extra_stop_tokens": list(model_cfg.get("extra_stop_tokens", ())),
                }
            else:
                sampler_cfg = arm_cfg["sampler"]
                reqs: list[tuple[str, list[int], Any, np.ndarray | None, tuple[int, np.ndarray] | None]] = []
                for it in eval_items:
                    zm: np.ndarray | None = None
                    if mode in cm.PERTURBATION_MODES:
                        rng_z = np.random.default_rng(pc.seed_z_vec(exp_family, mode, it["idx"], seed_idx))
                        zm = cm.sample_mode_z(mode, nb.NB_K_ROLLOUTS, pc.LATENT_DIM, rng_z)
                    req_pids = pids_by_idx[it["idx"]]
                    for r_idx in range(nb.NB_K_ROLLOUTS):
                        rid = f"p{it['idx']:04d}_r{r_idx}"
                        sp = make_a2_vllm_sampling_params(
                            sampler_cfg,
                            model_key,
                            seed=pc.seed_sampler(exp_family, it["idx"], r_idx, seed_idx),
                            tokenizer=tok,
                        )
                        z_r = zm[r_idx] if zm is not None else None
                        reqs.append((rid, req_pids, sp, z_r, None))

                outs = cm.run_vllm_batch(llm, reqs, inj)
                rows_out = []
                total_gen_toks = 0
                for it in eval_items:
                    gens = []
                    token_lens = []
                    non_eos_lens = []
                    zero_eos = []
                    finish_reasons = []
                    for r_idx in range(nb.NB_K_ROLLOUTS):
                        comp = outs[f"p{it['idx']:04d}_r{r_idx}"].outputs[0]
                        tids = list(comp.token_ids)
                        non_eos = sum(1 for tid in tids if int(tid) not in special_ids)
                        gens.append(comp.text)
                        token_lens.append(len(tids))
                        non_eos_lens.append(non_eos)
                        zero_eos.append(non_eos == 0)
                        finish_reasons.append(str(comp.finish_reason))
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
                sp_meta = {**dict(sampler_cfg), "extra_stop_tokens": list(model_cfg.get("extra_stop_tokens", ()))}

            for row in rows_out:
                row["contains_think_token"] = a2_think_token_flags(row["generations"], model_key)
            think_token_generations = sum(sum(row["contains_think_token"]) for row in rows_out)

            if mode is None:
                expected_prefill = 0
                prefill_injected = inj.prefill_tokens_injected
                realized_kl0 = 0.0
            elif mode in cm.PERTURBATION_MODES:
                expected_prefill = total_prompt_tokens * nb.NB_K_ROLLOUTS * len(layer_indices)
                prefill_injected = inj.prefill_tokens_injected
                dt_key = nb.dose_transfer_key(mode, str(arm_cfg["rho_key"]))
                if dt_key not in measurements:
                    raise RuntimeError(f"Missing A2 dose_transfer measurement for {dt_key!r}")
                realized_kl0 = float(measurements[dt_key]["mean_kl0"])
            else:
                raise ValueError(f"Unsupported mode {mode!r} in Stage C arm {arm_name!r}")

            if inj.decode_tokens_injected != 0:
                raise RuntimeError(f"Decode hook leakage on {run_name}: {inj.decode_tokens_injected}")
            if prefill_injected != expected_prefill:
                raise RuntimeError(
                    f"Prefill token conservation failed on {run_name}: "
                    f"injected={prefill_injected} expected={expected_prefill}"
                )

            meta = build_and_validate_a2_run_meta(
                stage="stage_c",
                arm_name=arm_name,
                model_id=model_id,
                model_revision=model_rev,
                benchmark="noveltybench",
                prompt_ids=prompt_ids,
                exp_family=exp_family,
                seed_idx=seed_idx,
                dtype=str(model_cfg["dtype"]),
                enforce_eager=bool(vexec["enforce_eager"]),
                cudagraph_mode=vexec.get("cudagraph_mode"),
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
                    "batch": "C",
                    "role": model_cfg["role"],
                    "think_token_generations": think_token_generations,
                    "model_key": model_key,
                    "split_key": "confirmatory_eval",
                    "k_rollouts": nb.NB_K_ROLLOUTS,
                    "uses_run_layer_wrapper": bool(getattr(inj, "uses_run_layer_wrapper", False)),
                    "inject_events": inj.inject_events,
                    "decode_steps": inj.decode_steps,
                    "total_gen_tokens": total_gen_toks,
                    "elapsed_s": round(time.monotonic() - t0, 2),
                },
                out_path=None,
            )
            cm.write_jsonl_gz_atomic(gen_dir / f"{run_name}.jsonl.gz", rows_out)
            cm.write_json_atomic(gen_dir / f"{run_name}.meta.json", meta)
            print(
                f"a2_stage_c_gen model={model_key} run={run_name} toks={total_gen_toks} "
                f"prefill_toks={prefill_injected} decode_toks={inj.decode_tokens_injected}",
                flush=True,
            )
    finally:
        inj.close()
        del llm
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def assert_a2_scorer_stack() -> dict[str, str]:
    import importlib.metadata as importlib_metadata

    found: dict[str, str] = {}
    mismatches: list[str] = []
    for pkg, expected in pca2.A2_PINNED_SCORER_VERSIONS.items():
        try:
            got = importlib_metadata.version(pkg)
        except importlib_metadata.PackageNotFoundError:
            got = "MISSING"
        found[pkg] = got
        if got != expected:
            mismatches.append(f"{pkg}=={got} (expected {expected})")
    if mismatches:
        raise RuntimeError(
            "Amendment A2 scoring (partition/reward) requires the pinned Lock #2 scorer stack: "
            + ", ".join(mismatches)
        )
    return found


def run_a2_stage_c_scoring(
    model_key: str,
    out_dir: Path,
    runs: list[dict[str, Any]],
    *,
    do_partition: bool,
    do_reward: bool,
    max_pairs: int,
) -> None:
    require_a2_stage_c_lock(model_key)
    assert_a2_scorer_stack()
    gen_dir = out_dir / "generations"
    part_dir = out_dir / "partitions"
    score_dir = out_dir / "scores"
    ckpt_path = out_dir / ".skywork_ckpt.jsonl"

    sp = pc.DISJOINT_SPLITS["confirmatory_eval"]
    prompt_ids = [f"{sp['split']}-{orig_idx}" for orig_idx in range(int(sp["start"]), int(sp["end"]))]
    model_id = str(pca2.A2_MODELS[model_key]["model_id"])

    run_files: list[tuple[str, Path]] = []
    for entry in runs:
        gpath = gen_dir / f"{entry['run']}.jsonl.gz"
        mpath = gen_dir / f"{entry['run']}.meta.json"
        if _is_valid_completed_a2_run(
            gpath,
            mpath,
            expected_rows=len(prompt_ids),
            stage="stage_c",
            arm_name=entry["arm"],
            model_id=model_id,
            prompt_ids=prompt_ids,
        ):
            run_files.append((entry["run"], gpath))

    if not run_files:
        print(f"a2_stage_c_scoring_noop model={model_key} reason=no_generation_files", flush=True)
        return

    if do_partition:
        cm.partition_runs_deberta(run_files, part_dir, k_rollouts=nb.NB_K_ROLLOUTS)
    if do_reward:
        if pc.SKYWORK_REWARD_BACKEND not in cm.SKYWORK_BACKENDS:
            raise RuntimeError(f"SKYWORK_REWARD_BACKEND={pc.SKYWORK_REWARD_BACKEND!r} not in {cm.SKYWORK_BACKENDS}")
        cm.score_runs_skywork(
            run_files,
            part_dir,
            score_dir,
            ckpt_path=ckpt_path,
            backend=pc.SKYWORK_REWARD_BACKEND,
            max_pairs=max_pairs,
        )


def run_a2_stage_c(args: argparse.Namespace) -> None:
    if not args.model_key:
        raise ValueError("--model-key is required for --mode stage_c")
    model_key = str(args.model_key)
    require_a2_stage_c_lock(model_key)

    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid sharding: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    runs = nb.build_nb_run_schedule("stage_c", shard_idx=args.shard_idx, num_shards=args.num_shards)

    if args.phase == "all":
        stack_tier = str(pca2.A2_MODELS[model_key].get("stack_tier", ""))
        if stack_tier != "vllm_034":
            raise RuntimeError(
                f"Refusing --phase all for {model_key!r} (stack_tier={stack_tier!r}): "
                "run --phase dose_transfer and --phase generate on the isolated model stack, "
                "then run --phase partition and --phase reward on the pinned vllm==0.34.0 + transformers==5.22.1 stack."
            )
        for child_phase in ("dose_transfer", "generate", "partition", "reward"):
            cmd = [
                sys.executable,
                "-u",
                str(Path(__file__).resolve()),
                "--mode",
                "stage_c",
                "--model-key",
                model_key,
                "--out-dir",
                str(out_dir),
                "--phase",
                child_phase,
                "--shard-idx",
                str(args.shard_idx),
                "--num-shards",
                str(args.num_shards),
                "--max-pairs",
                str(args.max_pairs),
            ]
            subprocess.check_call(cmd)
        return

    dose_doc: dict[str, Any] = {}
    if args.phase in ("dose_transfer", "generate"):
        dose_doc = run_a2_stage_c_dose_transfer(model_key, out_dir)
    if args.phase == "generate":
        run_a2_stage_c_generate(model_key, out_dir, runs, dose_transfer_doc=dose_doc)
    if args.phase in ("partition", "reward"):
        run_a2_stage_c_scoring(
            model_key,
            out_dir,
            runs,
            do_partition=args.phase == "partition",
            do_reward=args.phase == "reward",
            max_pairs=args.max_pairs,
        )


def run_a2_klt(args: argparse.Namespace) -> None:
    pca2.assert_parent_lock2()
    model_keys = _parse_a2_models(args.models) if args.models is not None else list(pca2.A2_KLT_MODELS)
    require_a2_klt_lock(model_keys)
    klt_dir = Path(args.out_dir) / "klt"
    klt_dir.mkdir(parents=True, exist_ok=True)

    probe_items = nb.load_wildchat_slice("klt_probe")
    prompt_ids = [it["id"] for it in probe_items]
    exp_family = pca2.A2_EXP_FAMILIES["klt"]
    horizon_t = pc.KLT_HORIZON_T
    cont_cfg = pc.KLT_GREEDY_CONTINUATION

    schedule: list[dict[str, Any]] = []
    for arm_name in pca2.A2_KLT_ARMS:
        arm_cfg = pca2.lookup_a2_arm("klt", arm_name)
        for model_key in model_keys:
            for seed_idx in range(int(arm_cfg["n_seeds"])):
                schedule.append(
                    {
                        "model_key": model_key,
                        "arm": arm_name,
                        "seed_idx": seed_idx,
                        "arm_cfg": arm_cfg,
                    }
                )
    schedule = [e for idx, e in enumerate(schedule) if idx % args.num_shards == args.shard_idx]

    pending_by_model: dict[str, list[dict[str, Any]]] = {}
    for entry in schedule:
        mkey = entry["model_key"]
        arm_name = entry["arm"]
        seed_idx = int(entry["seed_idx"])
        model_id = str(pca2.A2_MODELS[mkey]["model_id"])
        out_gz = klt_dir / f"{mkey}_{arm_name}_s{seed_idx}.jsonl.gz"
        out_meta = klt_dir / f"{mkey}_{arm_name}_s{seed_idx}.meta.json"
        if _is_valid_completed_a2_run(
            out_gz,
            out_meta,
            expected_rows=len(probe_items),
            stage="klt",
            arm_name=arm_name,
            model_id=model_id,
            prompt_ids=prompt_ids,
        ):
            continue
        pending_by_model.setdefault(mkey, []).append(entry)

    if not pending_by_model:
        print(f"a2_klt_complete total_scheduled={len(schedule)} pending=0", flush=True)
        return

    import torch
    import torch.nn.functional as F

    for model_key, entries in pending_by_model.items():
        t_model = time.monotonic()
        model_cfg = pca2.A2_MODELS[model_key]
        model_id = str(model_cfg["model_id"])
        layer_indices = tuple(int(i) for i in model_cfg["layer_indices"])
        mod, tok, model_rev = load_a2_hf_model_and_tokenizer(model_key)
        dev = next(mod.parameters()).device
        layers, embed_tok = cm.get_hf_layers_and_embed(mod)
        hidden_size = int(embed_tok.weight.shape[1])
        _assert_expected_hidden_size(hidden_size, model_key)

        try:
            assert_a2_thinking_disabled_in_template(tok, model_key)
            probe_pids = [render_a2_prompt_ids(tok, it["prompt"], model_key) for it in probe_items]
            cont_cache_path = klt_dir / f"{model_key}_continuations.json"
            full_seqs: list[tuple[int, list[int]]] = []
            decoded_conts: list[str] = []

            if cont_cache_path.is_file():
                cached_doc = json.loads(cont_cache_path.read_text(encoding="utf-8"))
                if cached_doc.get("model_id") == model_id and cached_doc.get("prompt_ids") == prompt_ids:
                    for i, row in enumerate(cached_doc["rows"]):
                        pids = probe_pids[i]
                        cont_ids = [int(x) for x in row["continuation_token_ids"]]
                        if len(cont_ids) != horizon_t:
                            raise RuntimeError(
                                f"Cached continuation length {len(cont_ids)} != {horizon_t} for {model_key}"
                            )
                        full_seqs.append((len(pids), pids + cont_ids))
                        decoded_conts.append(str(row["continuation_text"]))

            if not full_seqs:
                cont_rows: list[dict[str, Any]] = []
                with torch.inference_mode():
                    for it, pids in zip(probe_items, probe_pids):
                        inp = torch.tensor([pids], dtype=torch.long, device=dev)
                        attn = torch.ones_like(inp)
                        gen = mod.generate(
                            input_ids=inp,
                            attention_mask=attn,
                            do_sample=bool(cont_cfg["do_sample"]),
                            min_new_tokens=int(cont_cfg["min_new_tokens"]),
                            max_new_tokens=int(cont_cfg["max_new_tokens"]),
                            repetition_penalty=float(cont_cfg["repetition_penalty"]),
                            pad_token_id=tok.pad_token_id,
                        )
                        seq = gen[0].tolist()
                        cont_ids = seq[len(pids) :]
                        if len(cont_ids) != horizon_t:
                            raise RuntimeError(
                                f"Expected continuation length {horizon_t}, got {len(cont_ids)} for {model_key} {it['id']}"
                            )
                        cont_text = tok.decode(cont_ids, skip_special_tokens=True)
                        full_seqs.append((len(pids), seq))
                        decoded_conts.append(cont_text)
                        cont_rows.append(
                            {
                                "idx": it["idx"],
                                "id": it["id"],
                                "prompt_len": len(pids),
                                "continuation_token_ids": cont_ids,
                                "continuation_text": cont_text,
                            }
                        )
                first_turn_texts = [_strip_after_turn_end(t, model_key)[0] for t in decoded_conts]
                assert_a2_no_think_tokens(first_turn_texts, model_key)
                post_turn_rollover_think = sum(
                    1
                    for full_t, first_t in zip(decoded_conts, first_turn_texts)
                    if full_t != first_t and a2_think_token_flags([full_t[len(first_t) :]], model_key)[0]
                )
                cm.write_json_atomic(
                    cont_cache_path,
                    {
                        "model_key": model_key,
                        "model_id": model_id,
                        "model_revision": model_rev,
                        "prompt_ids": prompt_ids,
                        "horizon_T": horizon_t,
                        "continuation_sampler": cont_cfg,
                        "post_turn_rollover_think_count": post_turn_rollover_think,
                        "rows": cont_rows,
                    },
                )
            else:
                first_turn_texts = [_strip_after_turn_end(t, model_key)[0] for t in decoded_conts]
                assert_a2_no_think_tokens(first_turn_texts, model_key)

            clean_tf_lps: list[Any] = []
            with torch.inference_mode():
                for p_len, seq in full_seqs:
                    t_idxs = [p_len - 1 + t for t in range(horizon_t)]
                    lg = mod(input_ids=torch.tensor([seq], dtype=torch.long, device=dev), use_cache=False).logits[
                        0, t_idxs, :
                    ].float()
                    clean_tf_lps.append(F.log_softmax(lg, dim=-1).cpu())

            has_rsp = any(e["arm_cfg"]["mode"] == "rsp" for e in entries)
            rsp_splits = (
                [split_a2_for_suffix_rsp(pids, tok, model_key) for pids in probe_pids] if has_rsp else []
            )
            pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id or 0)
            total_prompt_tokens = sum(p_len for p_len, _ in full_seqs)

            for entry in entries:
                t_seed = time.monotonic()
                arm_name = entry["arm"]
                seed_idx = int(entry["seed_idx"])
                arm_cfg = pca2.lookup_a2_arm("klt", arm_name)
                mode = arm_cfg["mode"]
                k_rollouts = int(arm_cfg["k_rollouts"])
                dose = resolve_a2_calibrated_dose(model_key, arm_cfg)
                rows_out: list[dict[str, Any]] = []

                if mode == "voronoi":
                    proj_w = cm.make_proj_weights(
                        hidden_size,
                        layer_indices,
                        pc.LATENT_DIM,
                        float(dose["rho"]),
                        pc.seed_proj_w(exp_family, seed_idx),
                        dev,
                    )
                    active_delta: dict[int, Any] = {}
                    cur_prompt_len = [0]
                    counters = {"prefill": 0, "decode": 0}

                    def make_pf_hook(l_idx: int):
                        def _hook(_mod: Any, _inp: Any, out: Any) -> Any:
                            delta = active_delta.get(l_idx)
                            if delta is None:
                                return out
                            p_len_cur = cur_prompt_len[0]
                            if isinstance(out, tuple):
                                hs = out[0].clone()
                                hs[:, :p_len_cur, :].add_(delta[:, None, :].to(hs.dtype))
                                counters["prefill"] += int(hs.shape[0]) * p_len_cur
                                return (hs,) + out[1:]
                            hs = out.clone()
                            hs[:, :p_len_cur, :].add_(delta[:, None, :].to(hs.dtype))
                            counters["prefill"] += int(hs.shape[0]) * p_len_cur
                            return hs

                        return _hook

                    handles = [layers[l_idx].register_forward_hook(make_pf_hook(l_idx)) for l_idx in layer_indices]
                    try:
                        with torch.inference_mode():
                            for i, (it, (p_len, seq)) in enumerate(zip(probe_items, full_seqs)):
                                cur_prompt_len[0] = p_len
                                rng_z = np.random.default_rng(
                                    pc.seed_z_vec(exp_family, "voronoi", it["idx"], seed_idx)
                                )
                                z_mat = cm.sample_mode_z("voronoi", k_rollouts, pc.LATENT_DIM, rng_z)
                                t_idxs = [p_len - 1 + t for t in range(horizon_t)]
                                lp_0 = clean_tf_lps[i].to(dev)
                                p_0 = lp_0.exp()
                                roll_kls: list[list[float]] = []
                                sub_bs = 4
                                for start in range(0, k_rollouts, sub_bs):
                                    end = min(k_rollouts, start + sub_bs)
                                    zt = torch.from_numpy(z_mat[start:end]).to(device=dev, dtype=torch.float32)
                                    for l_idx in layer_indices:
                                        active_delta[l_idx] = zt @ proj_w[l_idx].T
                                    inp = torch.tensor([seq] * (end - start), dtype=torch.long, device=dev)
                                    lg = mod(input_ids=inp, use_cache=False).logits[:, t_idxs, :].float()
                                    lp_z = F.log_softmax(lg, dim=-1)
                                    kl_mat = (p_0[None, :, :] * (lp_0[None, :, :] - lp_z)).sum(dim=-1)
                                    roll_kls.extend(kl_mat.cpu().tolist())
                                active_delta.clear()
                                kl_mean = np.mean(np.asarray(roll_kls, dtype=np.float64), axis=0).tolist()
                                rows_out.append(
                                    {
                                        "idx": it["idx"],
                                        "id": it["id"],
                                        "model_key": model_key,
                                        "model_id": model_id,
                                        "arm": arm_name,
                                        "seed_idx": seed_idx,
                                        "prompt_len": p_len,
                                        "horizon_T": horizon_t,
                                        "kl_t": [round(float(x), 6) for x in kl_mean],
                                        "kl_report_steps": {
                                            str(step): round(float(kl_mean[step]), 6) for step in pc.KLT_REPORT_STEPS
                                        },
                                        "kl_t_per_rollout": [
                                            [round(float(v), 6) for v in row_r] for row_r in roll_kls
                                        ],
                                    }
                                )
                    finally:
                        active_delta.clear()
                        for handle in handles:
                            handle.remove()

                    expected_prefill = total_prompt_tokens * k_rollouts * len(layer_indices)
                    prefill_injected = counters["prefill"]
                    decode_injected = counters["decode"]
                elif mode == "rsp":
                    rlen = int(dose["L"])
                    alpha = float(dose["alpha"])
                    stats = resolve_a2_rsp_embed_stats(model_key, arm_cfg)
                    if stats is None:
                        stats = get_a2_embed_stats(mod, model_key)
                    arm_embed_mu, arm_embed_sd = stats
                    active_rsp: list[tuple[int, Any] | None] = [None]
                    rsp_counter = [0]

                    def _klt_embed_hook(_mod: Any, _inp: Any, out: Any) -> Any:
                        entry_rsp = active_rsp[0]
                        if entry_rsp is None:
                            return out
                        rsp_start, rsp_tensor = entry_rsp
                        hs = out[0] if isinstance(out, tuple) else out
                        hs_mod = hs.clone()
                        rsp_w = int(rsp_tensor.shape[1])
                        hs_mod[:, rsp_start : rsp_start + rsp_w, :] = rsp_tensor.to(hs_mod.dtype)
                        rsp_counter[0] += int(hs_mod.shape[0]) * rsp_w
                        if isinstance(out, tuple):
                            return (hs_mod,) + out[1:]
                        return hs_mod

                    embed_handle = embed_tok.register_forward_hook(_klt_embed_hook)
                    try:
                        with torch.inference_mode():
                            for i, (it, (p_len, seq)) in enumerate(zip(probe_items, full_seqs)):
                                cont_ids = seq[p_len:]
                                pre_ids, post_ids = rsp_splits[i]
                                rsp_seq = pre_ids + [pad_id] * rlen + post_ids + cont_ids
                                rng_r = np.random.default_rng(nb.rsp_seed_for_dose(exp_family, dose, it["idx"], seed_idx))
                                eps = rng_r.standard_normal((k_rollouts, rlen, hidden_size)).astype(np.float32)
                                rsp_np = (arm_embed_mu + alpha * arm_embed_sd * eps).astype(np.float32)
                                t_idxs = [p_len + rlen - 1 + t for t in range(horizon_t)]
                                lp_0 = clean_tf_lps[i].to(dev)
                                p_0 = lp_0.exp()
                                roll_kls = []
                                sub_bs = 4
                                for start in range(0, k_rollouts, sub_bs):
                                    end = min(k_rollouts, start + sub_bs)
                                    nb_cur = end - start
                                    rsp_e = torch.from_numpy(rsp_np[start:end]).to(device=dev, dtype=torch.float32)
                                    active_rsp[0] = (len(pre_ids), rsp_e)
                                    inp = torch.tensor([rsp_seq] * nb_cur, dtype=torch.long, device=dev)
                                    lg = mod(input_ids=inp, use_cache=False).logits[:, t_idxs, :].float()
                                    lp_z = F.log_softmax(lg, dim=-1)
                                    kl_mat = (p_0[None, :, :] * (lp_0[None, :, :] - lp_z)).sum(dim=-1)
                                    roll_kls.extend(kl_mat.cpu().tolist())
                                active_rsp[0] = None
                                kl_mean = np.mean(np.asarray(roll_kls, dtype=np.float64), axis=0).tolist()
                                rows_out.append(
                                    {
                                        "idx": it["idx"],
                                        "id": it["id"],
                                        "model_key": model_key,
                                        "model_id": model_id,
                                        "arm": arm_name,
                                        "seed_idx": seed_idx,
                                        "prompt_len": p_len,
                                        "horizon_T": horizon_t,
                                        "kl_t": [round(float(x), 6) for x in kl_mean],
                                        "kl_report_steps": {
                                            str(step): round(float(kl_mean[step]), 6) for step in pc.KLT_REPORT_STEPS
                                        },
                                        "kl_t_per_rollout": [
                                            [round(float(v), 6) for v in row_r] for row_r in roll_kls
                                        ],
                                    }
                                )
                    finally:
                        active_rsp[0] = None
                        embed_handle.remove()
                    expected_prefill = len(probe_items) * k_rollouts * rlen
                    prefill_injected = rsp_counter[0]
                    decode_injected = 0
                else:
                    raise ValueError(f"Unsupported A2 klt mode {mode!r}")

                if prefill_injected != expected_prefill or decode_injected != 0:
                    raise RuntimeError(
                        f"A2 KL(t) token conservation failed for {model_key} {arm_name} s{seed_idx}: "
                        f"prefill={prefill_injected}/{expected_prefill} decode={decode_injected}"
                    )

                realized_kl0 = float(np.mean([r["kl_t"][0] for r in rows_out]))
                out_gz = klt_dir / f"{model_key}_{arm_name}_s{seed_idx}.jsonl.gz"
                out_meta = klt_dir / f"{model_key}_{arm_name}_s{seed_idx}.meta.json"
                meta = build_and_validate_a2_run_meta(
                    stage="klt",
                    arm_name=arm_name,
                    model_id=model_id,
                    model_revision=model_rev,
                    benchmark="noveltybench",
                    prompt_ids=prompt_ids,
                    exp_family=exp_family,
                    seed_idx=seed_idx,
                    dtype=str(model_cfg["dtype"]),
                    enforce_eager=True,
                    cudagraph_mode=None,
                    layer_indices=layer_indices,
                    sampling_params=dict(cont_cfg),
                    prefill_tokens_injected=prefill_injected,
                    expected_prefill_tokens=expected_prefill,
                    decode_tokens_injected=decode_injected,
                    calibration_dose=dose,
                    realized_kl0=realized_kl0,
                    extra={
                        "model_key": model_key,
                        "arm": arm_name,
                        "role": model_cfg["role"],
                        "k_rollouts": k_rollouts,
                        "requested_rlen": dose.get("requested_rlen"),
                        "resolved_L": dose.get("L"),
                        "horizon_T": horizon_t,
                        "report_steps": list(pc.KLT_REPORT_STEPS),
                        "mean_kl_t64": round(float(np.mean([r["kl_t"][64] for r in rows_out])), 6),
                        "elapsed_s": round(time.monotonic() - t_seed, 2),
                    },
                    out_path=None,
                )
                cm.write_jsonl_gz_atomic(out_gz, rows_out)
                cm.write_json_atomic(out_meta, meta)
                print(
                    f"a2_klt_done model={model_key} arm={arm_name} seed={seed_idx} "
                    f"kl0={realized_kl0:.5f} kl64={float(np.mean([r['kl_t'][64] for r in rows_out])):.5f}",
                    flush=True,
                )
        finally:
            cal.release_hf_model(mod, tok)
        print(f"a2_klt_model_complete model={model_key} elapsed_s={time.monotonic() - t_model:.1f}", flush=True)


def _parse_a2_models(raw: str | None) -> list[str]:
    if raw is None or not raw.strip():
        return list(DEFAULT_A2_MODELS)
    keys = [tok.strip() for tok in raw.split(",") if tok.strip()]
    for key in keys:
        _assert_a2_model_key(key)
    return keys


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Amendment A2 runner for dev-informed architectural replication models."
    )
    parser.add_argument(
        "--mode",
        required=True,
        choices=["calibrate", "hook_parity", "stage_c", "klt"],
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--models", type=str, default=",".join(DEFAULT_A2_MODELS))
    parser.add_argument("--model-key", type=str, default=None)
    parser.add_argument("--cal-dir", type=Path, default=None)
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["dose_transfer", "generate", "partition", "reward", "all"],
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.mode == "calibrate":
        run_a2_calibrate(args)
        return 0
    if args.mode == "hook_parity":
        run_a2_hook_parity(args)
        return 0
    if args.mode == "stage_c":
        run_a2_stage_c(args)
        return 0
    if args.mode == "klt":
        run_a2_klt(args)
        return 0
    raise ValueError(f"Unsupported mode: {args.mode!r}")


if __name__ == "__main__":
    sys.exit(main())
