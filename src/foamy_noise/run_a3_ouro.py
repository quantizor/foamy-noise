from __future__ import annotations

import argparse
import gc
import importlib.metadata as importlib_metadata
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

try:
    from foamy_noise import calibrate as cal
    from foamy_noise import common as cm
    from foamy_noise import protocol_config as pc
    from foamy_noise import protocol_config_a3 as pca3
    from foamy_noise import run_a2
    from foamy_noise import run_nb_confirmatory as nb
    from foamy_noise import run_preflight as pf
except ModuleNotFoundError:
    _parents = Path(__file__).resolve().parents
    if len(_parents) > 2:
        _repo_root = str(_parents[1])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
    try:
        from foamy_noise import calibrate as cal
        from foamy_noise import common as cm
        from foamy_noise import protocol_config as pc
        from foamy_noise import protocol_config_a3 as pca3
        from foamy_noise import run_a2
        from foamy_noise import run_nb_confirmatory as nb
        from foamy_noise import run_preflight as pf
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import calibrate as cal
        import common as cm
        import protocol_config as pc
        import protocol_config_a3 as pca3
        import run_a2
        import run_nb_confirmatory as nb
        import run_preflight as pf

MODEL_KEY = "ouro_2p6b_thinking"
A3_PINNED_VLLM_GEN_VERSION = "0.26.0"
DEFAULT_GEN_BATCH_SIZE = 10
DEFAULT_PROMPTS_PER_BATCH = 25


def _get_a3_model_cfg(model_key: str = MODEL_KEY) -> dict[str, Any]:
    if model_key not in pca3.A3_MODELS:
        raise ValueError(f"Unknown Amendment A3 model_key {model_key!r}; expected one of {sorted(pca3.A3_MODELS)}")
    return pca3.A3_MODELS[model_key]


def render_a3_prompt_ids(tok: Any, prompt: str, model_key: str = MODEL_KEY) -> list[int]:
    cfg = _get_a3_model_cfg(model_key)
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
    if kind == "none":
        text = tok.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return list(tok.encode(text, add_special_tokens=False))
    raise ValueError(f"Unsupported thinking_disable kind {kind!r} for A3 model {model_key!r}")


def assert_a3_thinking_disabled_in_template(tok: Any, model_key: str = MODEL_KEY) -> None:
    cfg = _get_a3_model_cfg(model_key)
    td = cfg["thinking_disable"]
    if td["kind"] == "none":
        return
    rendered_ids = render_a3_prompt_ids(tok, "Say hello.", model_key)
    if not rendered_ids:
        raise ValueError(f"Empty prompt token rendering for {model_key!r}")
    if "expected_suffix" in td:
        text = tok.decode(rendered_ids, skip_special_tokens=False)
        expected = str(td["expected_suffix"])
        if not text.endswith(expected):
            tail = text[-100:].replace("\n", "\\n")
            raise ValueError(
                f"Chat template for {model_key} does not end with expected suffix {expected!r}; got {tail!r}"
            )


def split_a3_for_suffix_rsp(
    prompt_ids: list[int],
    tok: Any,
    model_key: str = MODEL_KEY,
) -> tuple[list[int], list[int]]:
    cfg = _get_a3_model_cfg(model_key)
    delim = cfg.get("rsp_delimiter")
    if delim is None:
        raise ValueError(f"A3 model {model_key!r} has no rsp_delimiter configured")
    kind = delim["kind"]
    if kind == "token":
        token_str = str(delim["token"])
        tok_id = tok.convert_tokens_to_ids(token_str)
        if not isinstance(tok_id, int) or tok_id < 0:
            raise ValueError(f"Invalid delimiter token id {tok_id!r} for {token_str!r}")
        for i in range(len(prompt_ids) - 1, -1, -1):
            if prompt_ids[i] == tok_id:
                return prompt_ids[:i], prompt_ids[i:]
        raise ValueError(f"RSP delimiter token {token_str!r} not found in prompt_ids for {model_key!r}")

    if kind == "chat_template_turn_end":
        s1, s2 = cm.RSP_PROBE_SENTINELS
        ids1 = render_a3_prompt_ids(tok, s1, model_key)
        ids2 = render_a3_prompt_ids(tok, s2, model_key)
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
        raise ValueError(f"Could not locate chat-template turn-end token sequence for {model_key!r}")

    raise ValueError(f"Unsupported rsp_delimiter kind {kind!r} for A3 model {model_key!r}")


def a3_think_token_flags(texts: list[str], model_key: str = MODEL_KEY) -> list[bool]:
    cfg = _get_a3_model_cfg(model_key)
    think_tokens = tuple(cfg.get("think_tokens", cm.THINK_TOKENS))
    return [any(tok in text for tok in think_tokens) for text in texts]


def assert_a3_no_think_tokens(texts: list[str], model_key: str = MODEL_KEY) -> None:
    flags = a3_think_token_flags(texts, model_key)
    for idx, flagged in enumerate(flags):
        if flagged:
            snippet = texts[idx][:160].replace("\n", "\\n")
            raise ValueError(f"Unexpected thinking token for {model_key} at index {idx}: {snippet!r}")


def _strip_after_turn_end(text: str, model_key: str = MODEL_KEY) -> tuple[str, bool]:
    cfg = _get_a3_model_cfg(model_key)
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


def _assert_expected_hidden_size(hidden_size: int, model_key: str = MODEL_KEY) -> None:
    cfg = _get_a3_model_cfg(model_key)
    expected = int(cfg["hidden_size"])
    if int(hidden_size) != expected:
        raise RuntimeError(
            f"Unexpected hidden_size={hidden_size} for {model_key!r}; expected {expected} from protocol_config_a3.A3_MODELS"
        )


def assert_a3_gen_stack(model_key: str = MODEL_KEY) -> dict[str, str]:
    cfg = _get_a3_model_cfg(model_key)
    expected = str(cfg["pinned_gen_transformers"])
    try:
        got = importlib_metadata.version("transformers")
    except importlib_metadata.PackageNotFoundError:
        got = "MISSING"
    if got != expected:
        raise RuntimeError(
            f"Amendment A3 Ouro generation requires pinned transformers=={expected}; found transformers=={got}"
        )
    return {"transformers": got}


def assert_a3_vllm_gen_stack() -> dict[str, str]:
    if os.environ.get("VLLM_ENABLE_V1_MULTIPROCESSING") != "0":
        raise RuntimeError(
            f"Amendment A3 Ouro vLLM generation requires VLLM_ENABLE_V1_MULTIPROCESSING='0'; "
            f"got {os.environ.get('VLLM_ENABLE_V1_MULTIPROCESSING')!r}"
        )
    try:
        import vllm

        got_vllm = str(getattr(vllm, "__version__", ""))
    except ImportError:
        got_vllm = "MISSING"
    if not got_vllm or got_vllm == "MISSING":
        try:
            got_vllm = importlib_metadata.version("vllm")
        except importlib_metadata.PackageNotFoundError:
            got_vllm = "MISSING"
    if got_vllm != A3_PINNED_VLLM_GEN_VERSION:
        raise RuntimeError(
            f"Amendment A3 Ouro vLLM generation requires pinned vllm=={A3_PINNED_VLLM_GEN_VERSION}; "
            f"found vllm=={got_vllm}"
        )
    return {"vllm": got_vllm}


def build_a3_vllm_kwargs(
    model_key: str = MODEL_KEY,
    *,
    max_model_len: int = 4096,
    enable_prefix_caching: bool = False,
    gpu_memory_utilization: float = 0.90,
    max_num_seqs: int | None = None,
) -> dict[str, Any]:
    cfg = _get_a3_model_cfg(model_key)
    kw: dict[str, Any] = {
        "model": str(cfg["model_id"]),
        "revision": str(cfg["model_revision"]),
        "dtype": str(cfg["dtype"]),
        "trust_remote_code": bool(cfg["trust_remote_code"]),
        "enforce_eager": True,
        "enable_prefix_caching": bool(enable_prefix_caching),
        "max_model_len": int(max_model_len),
        "gpu_memory_utilization": float(gpu_memory_utilization),
    }
    if max_num_seqs is not None and int(max_num_seqs) > 0:
        kw["max_num_seqs"] = int(max_num_seqs)
    return kw


def make_a3_vllm_sampling_params(
    sampler_cfg: dict[str, Any],
    *,
    seed: int,
    ignore_eos: bool = False,
    tokenizer: Any = None,
    model_key: str = MODEL_KEY,
) -> Any:
    from vllm import SamplingParams

    cfg = _get_a3_model_cfg(model_key)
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


def assert_a3_scorer_stack() -> dict[str, str]:
    found = run_a2.assert_a2_scorer_stack()
    for pkg, expected in pca3.A3_PINNED_SCORER_VERSIONS.items():
        if found.get(pkg) != expected:
            raise RuntimeError(
                f"Amendment A3 scorer stack mismatch for {pkg}: got {found.get(pkg)!r}, expected {expected!r}"
            )
    return found


class Loop0PrefillHook:
    def __init__(
        self,
        model: Any,
        layer_indices: tuple[int, ...],
        *,
        total_ut_steps: int = 4,
    ) -> None:
        if total_ut_steps < 1:
            raise ValueError(f"total_ut_steps must be >= 1, got {total_ut_steps}")
        self.layers, _ = cm.get_hf_layers_and_embed(model)
        self.layer_indices: tuple[int, ...] = tuple(int(i) for i in layer_indices)
        self.total_ut_steps: int = int(total_ut_steps)
        self._active_deltas: dict[int, Any] = {}
        self._explicit_prefill: bool = False
        self._explicit_prefill_done: set[int] = set()
        self._prompt_len_override: int | None = None
        self._token_mask: Any = None
        self._token_mask_count: int | None = None
        self._handles: list[Any] = []
        self._layer_call_counts: dict[int, int] = {l_idx: 0 for l_idx in self.layer_indices}

        self.n_prefill_firings: int = 0
        self.n_non_ut0_firings: int = 0
        self.n_decode_firings: int = 0
        self.n_non_ut0_calls: int = 0
        self.n_decode_calls: int = 0
        self.prefill_tokens_injected: int = 0
        self.decode_tokens_injected: int = 0
        self.firings_by_ut: dict[int, int] = {u: 0 for u in range(self.total_ut_steps)}

        self.batch_prefill_firings: int = 0
        self.batch_non_ut0_firings: int = 0
        self.batch_decode_firings: int = 0
        self.batch_non_ut0_calls: int = 0
        self.batch_decode_calls: int = 0
        self.batch_prefill_tokens_injected: int = 0
        self.batch_decode_tokens_injected: int = 0

        for l_idx in self.layer_indices:
            handle = self.layers[l_idx].register_forward_hook(self._make_hook(l_idx), with_kwargs=True)
            self._handles.append(handle)

    def _resolve_ut_step(self, l_idx: int, kwargs: dict[str, Any]) -> int:
        raw_ut = kwargs.get("current_ut")
        if isinstance(raw_ut, int) and not isinstance(raw_ut, bool):
            return int(raw_ut)
        count = self._layer_call_counts[l_idx]
        self._layer_call_counts[l_idx] = count + 1
        return count % self.total_ut_steps

    def _make_hook(self, l_idx: int):
        def _hook(_module: Any, _args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
            ut_step = self._resolve_ut_step(l_idx, kwargs)
            hs = output[0] if isinstance(output, tuple) else output
            if hs.ndim == 3:
                batch_size = int(hs.shape[0])
                seq_len = int(hs.shape[1])
            elif hs.ndim == 2:
                batch_size = 1
                seq_len = int(hs.shape[0])
            else:
                raise RuntimeError(f"Loop0PrefillHook expected 2D or 3D hidden states, got shape {tuple(hs.shape)}")

            is_prefill = seq_len > 1 or self._explicit_prefill
            if not is_prefill:
                self.n_decode_calls += 1
                self.batch_decode_calls += 1
                return output

            if ut_step != 0:
                self.n_non_ut0_calls += 1
                self.batch_non_ut0_calls += 1
                return output

            if self._explicit_prefill:
                self._explicit_prefill_done.add(l_idx)
                if len(self._explicit_prefill_done) == len(self.layer_indices):
                    self._explicit_prefill = False
                    self._explicit_prefill_done.clear()

            delta = self._active_deltas.get(l_idx)
            if delta is None:
                return output

            if self._token_mask is not None:
                if hs.ndim != 3:
                    raise RuntimeError(
                        f"Loop0PrefillHook token_mask requires 3D hidden states, got shape {tuple(hs.shape)}"
                    )
                if tuple(self._token_mask.shape) != (batch_size, seq_len):
                    raise RuntimeError(
                        f"Loop0PrefillHook token_mask shape {tuple(self._token_mask.shape)} != {(batch_size, seq_len)}"
                    )
                mask = self._token_mask.to(device=hs.device, dtype=hs.dtype)
                hs_mod = hs + delta[:, None, :].to(hs.dtype) * mask[:, :, None]
                injected_tokens = (
                    int(self._token_mask_count)
                    if self._token_mask_count is not None
                    else int(self._token_mask.sum().item())
                )
            else:
                inject_len = seq_len if self._prompt_len_override is None else int(self._prompt_len_override)
                if inject_len < 0 or inject_len > seq_len:
                    raise RuntimeError(
                        f"Loop0PrefillHook prompt_len_override={inject_len} out of bounds for seq_len={seq_len}"
                    )

                if hs.ndim == 3:
                    if inject_len == seq_len:
                        hs_mod = hs + delta[:, None, :].to(hs.dtype)
                    else:
                        hs_mod = hs.clone()
                        hs_mod[:, :inject_len, :].add_(delta[:, None, :].to(hs.dtype))
                else:
                    d_2d = delta[0:1, :].to(hs.dtype) if delta.ndim == 2 else delta.to(hs.dtype)
                    if inject_len == seq_len:
                        hs_mod = hs + d_2d
                    else:
                        hs_mod = hs.clone()
                        hs_mod[:inject_len, :].add_(d_2d)
                injected_tokens = batch_size * inject_len

            self.n_prefill_firings += 1
            self.batch_prefill_firings += 1
            self.prefill_tokens_injected += injected_tokens
            self.batch_prefill_tokens_injected += injected_tokens
            self.firings_by_ut[ut_step] = self.firings_by_ut.get(ut_step, 0) + 1

            if isinstance(output, tuple):
                return (hs_mod,) + output[1:]
            return hs_mod

        return _hook

    def set_deltas(
        self,
        deltas: dict[int, Any],
        *,
        explicit_prefill: bool = False,
        prompt_len_override: int | None = None,
        token_mask: Any = None,
    ) -> None:
        if token_mask is not None and prompt_len_override is not None:
            raise ValueError("Loop0PrefillHook cannot combine token_mask and prompt_len_override")
        self._active_deltas = {int(k): v for k, v in deltas.items()}
        self._explicit_prefill = bool(explicit_prefill)
        self._explicit_prefill_done.clear()
        self._prompt_len_override = prompt_len_override
        self._token_mask = token_mask
        self._token_mask_count = int(token_mask.sum().item()) if token_mask is not None else None
        self.reset_batch_counters()

    def clear_deltas(self) -> None:
        self._active_deltas.clear()
        self._explicit_prefill = False
        self._explicit_prefill_done.clear()
        self._prompt_len_override = None
        self._token_mask = None
        self._token_mask_count = None
        self.reset_batch_counters()

    def snapshot_counters(self) -> dict[str, Any]:
        return {
            "n_prefill_firings": self.n_prefill_firings,
            "n_non_ut0_firings": self.n_non_ut0_firings,
            "n_decode_firings": self.n_decode_firings,
            "n_non_ut0_calls": self.n_non_ut0_calls,
            "n_decode_calls": self.n_decode_calls,
            "prefill_tokens_injected": self.prefill_tokens_injected,
            "decode_tokens_injected": self.decode_tokens_injected,
            "firings_by_ut": dict(self.firings_by_ut),
        }

    def restore_counters(self, snap: dict[str, Any]) -> None:
        self.n_prefill_firings = int(snap["n_prefill_firings"])
        self.n_non_ut0_firings = int(snap["n_non_ut0_firings"])
        self.n_decode_firings = int(snap["n_decode_firings"])
        self.n_non_ut0_calls = int(snap["n_non_ut0_calls"])
        self.n_decode_calls = int(snap["n_decode_calls"])
        self.prefill_tokens_injected = int(snap["prefill_tokens_injected"])
        self.decode_tokens_injected = int(snap["decode_tokens_injected"])
        self.firings_by_ut = dict(snap["firings_by_ut"])
        self.reset_batch_counters()

    def reset_batch_counters(self) -> None:
        self._layer_call_counts = {l_idx: 0 for l_idx in self.layer_indices}
        self.batch_prefill_firings = 0
        self.batch_non_ut0_firings = 0
        self.batch_decode_firings = 0
        self.batch_non_ut0_calls = 0
        self.batch_decode_calls = 0
        self.batch_prefill_tokens_injected = 0
        self.batch_decode_tokens_injected = 0

    def reset_all_counters(self) -> None:
        self.reset_batch_counters()
        self.n_prefill_firings = 0
        self.n_non_ut0_firings = 0
        self.n_decode_firings = 0
        self.n_non_ut0_calls = 0
        self.n_decode_calls = 0
        self.prefill_tokens_injected = 0
        self.decode_tokens_injected = 0
        self.firings_by_ut = {u: 0 for u in range(self.total_ut_steps)}

    def assert_batch_invariants(
        self,
        *,
        expect_active: bool = True,
        expected_prefill_tokens: int | None = None,
    ) -> None:
        expected_firings = len(self.layer_indices) if expect_active else 0
        if self.batch_prefill_firings != expected_firings:
            raise AssertionError(
                f"Loop0PrefillHook batch_prefill_firings={self.batch_prefill_firings} != expected {expected_firings}"
            )
        if self.batch_non_ut0_firings != 0:
            raise AssertionError(
                f"Loop0PrefillHook fired on non-ut0 loop step: {self.batch_non_ut0_firings}"
            )
        if self.batch_decode_firings != 0 or self.batch_decode_tokens_injected != 0:
            raise AssertionError(
                f"Loop0PrefillHook decode leakage: firings={self.batch_decode_firings}, "
                f"tokens={self.batch_decode_tokens_injected}"
            )
        for ut_idx, count in self.firings_by_ut.items():
            if ut_idx != 0 and count != 0:
                raise AssertionError(f"Loop0PrefillHook fired on current_ut={ut_idx}: count={count}")
        if expected_prefill_tokens is not None and self.batch_prefill_tokens_injected != int(expected_prefill_tokens):
            raise AssertionError(
                f"Loop0PrefillHook batch token conservation failed: "
                f"injected={self.batch_prefill_tokens_injected} != expected={expected_prefill_tokens}"
            )

    def close(self) -> None:
        self._active_deltas.clear()
        self._token_mask = None
        self._token_mask_count = None
        for handle in self._handles:
            handle.remove()
        self._handles.clear()

    def __enter__(self) -> Loop0PrefillHook:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


class VllmOuroLoop0PrefillHook(cm.VLLMPrefillInjector):
    def __init__(
        self,
        llm: Any = None,
        layer_indices: tuple[int, ...] = (),
        latent_dim: int = pc.LATENT_DIM,
        *,
        model_runner: Any = None,
        total_ut_steps: int = 4,
    ) -> None:
        if total_ut_steps < 1:
            raise ValueError(f"total_ut_steps must be >= 1, got {total_ut_steps}")
        self.total_ut_steps: int = int(total_ut_steps)
        self.n_prefill_firings: int = 0
        self.n_non_ut0_firings: int = 0
        self.n_non_ut0_calls: int = 0
        self.n_decode_calls: int = 0
        self.firings_by_ut: dict[int, int] = {u: 0 for u in range(self.total_ut_steps)}
        self._orig_prepare_inputs: Any = None
        if model_runner is not None:
            mr_probe = model_runner
        elif llm is not None:
            ec = llm.llm_engine.engine_core.engine_core
            mr_probe = ec.model_executor.driver_worker.worker.model_runner
        else:
            raise ValueError("VllmOuroLoop0PrefillHook requires either llm or model_runner")
        if hasattr(mr_probe, "gather_batch_req_state"):
            super().__init__(llm, layer_indices, latent_dim, model_runner=model_runner)
            for handle in self._handles[1:]:
                handle.remove()
            self._handles = self._handles[:1]
        else:
            self.mr = mr_probe
            self.layers, self.embed_tokens = cm.get_vllm_layers_and_embed(self.mr)
            self.layer_indices = tuple(int(i) for i in layer_indices)
            self.latent_dim = int(latent_dim)
            p0 = next(self.layers[self.layer_indices[0]].parameters())
            self.device = p0.device
            self.dtype = p0.dtype
            self.hidden_size = int(self.mr.model_config.get_hidden_size())
            self.proj_weights = {}
            self._deltas = {i: {} for i in self.layer_indices}
            self._rsp = {}
            self._active_spans = []
            self._active_rsp = []
            self._expected_batch_tokens = 0
            self._is_prefill_step = False
            self.prefill_tokens_injected = 0
            self.rsp_tokens_injected = 0
            self.decode_tokens_injected = 0
            self.inject_events = 0
            self.rsp_events = 0
            self.decode_steps = 0
            self._orig_gather = None
            self._orig_prepare_inputs = self.mr.prepare_inputs
            self._orig_execute = self.mr.execute_model
            self.mr.prepare_inputs = self._wrapped_prepare_inputs
            self.mr.execute_model = self._wrapped_execute
            self._handles = [self.embed_tokens.register_forward_hook(self._embed_hook)]
        self._handles.extend(
            self.layers[i].register_forward_hook(self._make_loop0_hook(i), with_kwargs=True)
            for i in self.layer_indices
        )

    def _wrapped_prepare_inputs(self, scheduler_output: Any, batch_desc: Any):
        ib = self._orig_prepare_inputs(scheduler_output, batch_desc)
        self._active_spans = []
        self._active_rsp = []
        self._expected_batch_tokens = 0
        self._is_prefill_step = False
        if ib is None:
            return ib
        has_prefill = bool(np.any(ib.is_prefilling_np))
        if has_prefill:
            self._is_prefill_step = True
            off = 0
            spans: list[tuple[int, int, str]] = []
            fmap = self._deltas[self.layer_indices[0]]
            for i, rid in enumerate(ib.req_ids):
                nt = int(ib.num_scheduled_tokens[i])
                if bool(ib.is_prefilling_np[i]):
                    p_len = int(ib.prefill_len_np[i])
                    p_comp = int(ib.num_computed_prefill_tokens_np[i])
                    npf = min(nt, max(0, p_len - p_comp))
                    if npf > 0 and rid in fmap:
                        spans.append((off, off + npf, rid))
                off += nt
            self._active_spans = spans
            self._expected_batch_tokens = int(getattr(ib, "num_tokens_after_padding", off))
        else:
            self.decode_steps += 1
        return ib

    def remove(self) -> None:
        if self._orig_prepare_inputs is not None:
            for handle in self._handles:
                handle.remove()
            self._handles.clear()
            self.mr.prepare_inputs = self._orig_prepare_inputs
            self.mr.execute_model = self._orig_execute
            self.clear()
            return
        super().remove()

    def clear(self) -> None:
        super().clear()
        self.n_prefill_firings = 0
        self.n_non_ut0_firings = 0
        self.n_non_ut0_calls = 0
        self.n_decode_calls = 0
        self.firings_by_ut = {u: 0 for u in range(self.total_ut_steps)}

    def _resolve_ut_step(self, args: tuple[Any, ...], kwargs: dict[str, Any]) -> int:
        raw_ut = kwargs.get("current_ut")
        if raw_ut is None and len(args) >= 3:
            raw_ut = args[2]
        if isinstance(raw_ut, int) and not isinstance(raw_ut, bool):
            return int(raw_ut)
        raise RuntimeError(
            f"VllmOuroLoop0PrefillHook expected int current_ut in args[2] or kwargs['current_ut'], "
            f"got args_len={len(args)} raw_ut={raw_ut!r}"
        )

    def _make_loop0_hook(self, l_idx: int):
        def _hook(_module: Any, args: tuple[Any, ...], kwargs: dict[str, Any], output: Any) -> Any:
            current_ut = self._resolve_ut_step(args, kwargs)
            if current_ut != 0:
                self.n_non_ut0_calls += 1
                return output
            if not self._active_spans:
                if not self._is_prefill_step:
                    self.n_decode_calls += 1
                return output
            raw_hs = output[0] if isinstance(output, tuple) else output
            flat = self._token_view_checked(raw_hs)
            if args and hasattr(args[0], "shape"):
                pos_tensor = args[0]
                if pos_tensor.ndim >= 1 and int(pos_tensor.shape[-1]) != int(flat.shape[0]):
                    raise RuntimeError(
                        f"VllmOuroLoop0PrefillHook positions length mismatch at layer {l_idx}: "
                        f"positions.shape={tuple(pos_tensor.shape)} vs flat_tokens={int(flat.shape[0])}"
                    )
            lmap = self._deltas[l_idx]
            fired = False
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
                    fired = True
            if fired:
                self.n_prefill_firings += 1
                self.firings_by_ut[current_ut] = self.firings_by_ut.get(current_ut, 0) + 1
            return output

        return _hook

    def __enter__(self) -> VllmOuroLoop0PrefillHook:
        return self

    def __exit__(self, _exc_type: Any, _exc: Any, _tb: Any) -> None:
        self.close()


def build_and_validate_a3_run_meta(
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
    lock2_sha, a2_sha = pca3.assert_parents()
    a3_sha = pca3.protocol_config_a3_sha256()
    meta: dict[str, Any] = {
        "model_id": str(model_id),
        "model_revision": str(model_revision),
        "benchmark": str(benchmark),
        "prompt_ids": list(prompt_ids),
        "protocol_version": pca3.A3_PROTOCOL_VERSION,
        "protocol_config_sha256": lock2_sha,
        "parent_lock2_sha256": lock2_sha,
        "parent_a2_sha256": a2_sha,
        "protocol_config_a3_sha256": a3_sha,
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

    pca3.validate_a3_run_meta(meta, stage=stage, arm_name=arm_name)
    if out_path is not None:
        cm.write_json_atomic(Path(out_path), meta)
    return meta


def require_a3_stage_c_lock(model_key: str = MODEL_KEY) -> None:
    pca3.assert_parents()
    _get_a3_model_cfg(model_key)
    if pca3.A3_PROTOCOL_VERSION != pca3.A3_LOCK_VERSION:
        raise RuntimeError(
            f"Refusing to run Amendment A3 stage_c for {model_key!r}: "
            f"A3_PROTOCOL_VERSION={pca3.A3_PROTOCOL_VERSION!r} != {pca3.A3_LOCK_VERSION!r}"
        )
    admitted = pca3.A3_STAGE_C_ADMITTED.get(model_key)
    if admitted is not True:
        raise RuntimeError(
            f"Refusing to run Amendment A3 stage_c for {model_key!r}: "
            f"A3_STAGE_C_ADMITTED[{model_key!r}]={admitted!r} is not True"
        )


def require_a3_klt_lock(model_key: str = MODEL_KEY) -> None:
    pca3.assert_parents()
    _get_a3_model_cfg(model_key)
    if pca3.A3_PROTOCOL_VERSION != pca3.A3_LOCK_VERSION:
        raise RuntimeError(
            f"Refusing to run Amendment A3 klt for {model_key!r}: "
            f"A3_PROTOCOL_VERSION={pca3.A3_PROTOCOL_VERSION!r} != {pca3.A3_LOCK_VERSION!r}"
        )
    if model_key not in pca3.A3_KLT_MODELS:
        raise RuntimeError(
            f"Refusing to run Amendment A3 klt for {model_key!r}: allowed A3_KLT_MODELS={pca3.A3_KLT_MODELS!r}"
        )


def resolve_a3_calibrated_dose(
    model_key: str,
    arm_cfg: dict[str, Any],
    *,
    cal_dir: Path | None = None,
) -> dict[str, Any]:
    _get_a3_model_cfg(model_key)
    mode = arm_cfg.get("mode")
    if mode is None:
        return {"kind": "none"}
    rho_key = arm_cfg.get("rho_key")
    if not rho_key:
        raise ValueError(f"Perturbed arm {arm_cfg.get('arm')!r} missing rho_key")
    model_doses = pca3.A3_CALIBRATED_DOSES.get(model_key)
    if (
        (not isinstance(model_doses, dict) or rho_key not in model_doses)
        and cal_dir is not None
        and pca3.A3_PROTOCOL_VERSION == pca3.A3_PRECAL_VERSION
    ):
        cal_path = Path(cal_dir) / f"cal_{model_key}.json"
        if cal_path.is_file():
            cal_doc = json.loads(cal_path.read_text(encoding="utf-8"))
            if cal_doc.get("status") == "ok":
                model_doses = cal._extract_locked_doses(model_key, cal_doc)
    if not isinstance(model_doses, dict) or rho_key not in model_doses:
        raise RuntimeError(
            f"A3_CALIBRATED_DOSES[{model_key!r}] missing locked entry {rho_key!r}; "
            "populate Stage 0 A3 doses in protocol_config_a3.py before Lock."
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


def resolve_a3_rsp_embed_stats(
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
    model_doses = pca3.A3_CALIBRATED_DOSES.get(model_key)
    if (
        (not isinstance(model_doses, dict) or rho_key not in model_doses)
        and cal_dir is not None
        and pca3.A3_PROTOCOL_VERSION == pca3.A3_PRECAL_VERSION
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
        raise ValueError(f"Invalid embed_mean/embed_std in A3_CALIBRATED_DOSES[{model_key!r}][{rho_key!r}]: {entry!r}")
    return float(mu), float(sd)


def load_a3_hf_model_and_tokenizer(model_key: str = MODEL_KEY) -> tuple[Any, Any, str]:
    pca3.assert_parents()
    cfg = _get_a3_model_cfg(model_key)
    assert_a3_gen_stack(model_key)

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    model_id = str(cfg["model_id"])
    pinned_rev = str(cfg["model_revision"])
    trust_rc = bool(cfg["trust_remote_code"])
    device_map = "cuda" if torch.cuda.is_available() else "cpu"

    tok = AutoTokenizer.from_pretrained(model_id, revision=pinned_rev, trust_remote_code=trust_rc)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    mod: Any = None
    last_exc: Exception | None = None
    for dtype_key in ("dtype", "torch_dtype"):
        try:
            mod = AutoModelForCausalLM.from_pretrained(
                model_id,
                revision=pinned_rev,
                device_map=device_map,
                trust_remote_code=trust_rc,
                **{dtype_key: torch.bfloat16},
            )
            break
        except (TypeError, ValueError) as exc:
            last_exc = exc
            continue
    if mod is None:
        raise RuntimeError(f"Failed to load HF model {model_id!r}@{pinned_rev}: {last_exc}")

    ouro_mod = sys.modules.get(type(mod).__module__)
    ut_cache_cls = getattr(ouro_mod, "UniversalTransformerCache", None) if ouro_mod is not None else None
    if ut_cache_cls is not None:
        for _attr in ("key_cache", "value_cache"):
            if isinstance(getattr(ut_cache_cls, _attr, None), property):
                setattr(
                    ut_cache_cls,
                    _attr,
                    property(
                        lambda self, a=_attr: self.__dict__[a],
                        lambda self, val, a=_attr: self.__dict__.__setitem__(a, val),
                    ),
                )

    mod_cfg = getattr(mod, "config", None)
    if mod_cfg is not None:
        setattr(mod_cfg, "total_ut_steps", int(cfg["total_ut_steps"]))
        setattr(mod_cfg, "early_exit_threshold", float(cfg["early_exit_threshold"]))
    gen_cfg = getattr(mod, "generation_config", None)
    if gen_cfg is not None:
        if hasattr(gen_cfg, "total_ut_steps"):
            setattr(gen_cfg, "total_ut_steps", int(cfg["total_ut_steps"]))
        if hasattr(gen_cfg, "early_exit_threshold"):
            setattr(gen_cfg, "early_exit_threshold", float(cfg["early_exit_threshold"]))

    mod.eval()
    rev = cm.get_hf_model_revision(model_id, mod)
    if not rev or rev == "unknown":
        rev = pinned_rev
    return mod, tok, rev


def _build_hf_generate_kwargs(
    sampler_cfg: dict[str, Any],
    tok: Any,
    model_key: str = MODEL_KEY,
) -> dict[str, Any]:
    cfg = _get_a3_model_cfg(model_key)
    pp = float(sampler_cfg.get("presence_penalty", 0.0))
    if pp != 0.0:
        raise ValueError(f"HF generate does not support non-zero presence_penalty={pp}")

    temp = float(sampler_cfg["temperature"])
    top_p = float(sampler_cfg["top_p"])
    top_k = int(sampler_cfg["top_k"])
    min_p = float(sampler_cfg["min_p"])
    rep_pen = float(sampler_cfg.get("repetition_penalty", 1.0))
    max_tokens = int(sampler_cfg["max_tokens"])

    eos_ids: list[int] = []
    if tok.eos_token_id is not None:
        if isinstance(tok.eos_token_id, int):
            eos_ids.append(int(tok.eos_token_id))
        else:
            eos_ids.extend(int(x) for x in tok.eos_token_id)
    unk_id = getattr(tok, "unk_token_id", None)
    for stop_str in cfg.get("extra_stop_tokens", ()):
        tid = tok.convert_tokens_to_ids(stop_str)
        if isinstance(tid, int) and tid >= 0 and tid != unk_id and tid not in eos_ids:
            eos_ids.append(int(tid))

    kw: dict[str, Any] = {
        "max_new_tokens": max_tokens,
        "pad_token_id": int(tok.pad_token_id if tok.pad_token_id is not None else (eos_ids[0] if eos_ids else 0)),
        "use_cache": True,
    }
    if eos_ids:
        kw["eos_token_id"] = eos_ids if len(eos_ids) > 1 else eos_ids[0]
    if rep_pen != 1.0:
        kw["repetition_penalty"] = rep_pen
    if temp > 0.0:
        kw["do_sample"] = True
        kw["temperature"] = temp
        kw["top_p"] = top_p
        kw["top_k"] = 0 if top_k <= 0 else top_k
        if min_p > 0.0:
            kw["min_p"] = min_p
    else:
        kw["do_sample"] = False
    return kw


def _seed_torch_for_batch(seed_val: int) -> None:
    import torch

    torch.manual_seed(int(seed_val))
    if torch.cuda.is_available():
        torch.cuda.manual_seed(int(seed_val))


def _eval_a3_residual_grid(
    model: Any,
    hook: Loop0PrefillHook,
    layer_indices: tuple[int, ...],
    prompt_id_list: list[list[int]],
    clean_lps: list[Any],
    proj_unit_by_seed: dict[int, dict[int, Any]],
    z_by_seed: dict[int, list[np.ndarray]],
    seed_indices: list[int],
    rho: float,
    device: Any,
) -> dict[str, Any]:
    import torch
    import torch.nn.functional as F

    hook.reset_all_counters()
    per_seed_kl: list[float] = []
    per_seed_dh: list[float] = []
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
                    chunk_sz = cal._batch_chunk_size(len(pids), k_draws)
                    draw_kls_p: list[float] = []
                    draw_dhs_p: list[float] = []
                    for c0 in range(0, k_draws, chunk_sz):
                        z_chunk = z_mat[c0 : c0 + chunk_sz]
                        b_len = int(z_chunk.shape[0])
                        zt = torch.from_numpy(z_chunk).to(device=device, dtype=torch.float32)
                        deltas = {l_idx: zt @ (proj_s[l_idx] * float(rho)).T for l_idx in layer_indices}
                        hook.set_deltas(deltas, explicit_prefill=(len(pids) == 1))
                        inp = torch.tensor([pids] * b_len, dtype=torch.long, device=device)
                        lp_z = F.log_softmax(model(input_ids=inp, use_cache=False).logits[:, -1, :].float(), dim=-1)
                        hook.assert_batch_invariants(
                            expect_active=True,
                            expected_prefill_tokens=b_len * len(pids) * len(layer_indices),
                        )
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
        hook.clear_deltas()

    return {
        "mean_kl_fwd_nats": float(np.mean(per_seed_kl)),
        "std_kl_fwd_nats": cal._sample_std(per_seed_kl),
        "mean_delta_h0_bits": float(np.mean(per_seed_dh)),
        "std_delta_h0_bits": cal._sample_std(per_seed_dh),
        "per_seed_kl": per_seed_kl,
        "per_seed_delta_h0": per_seed_dh,
        "prefill_tokens_injected": int(hook.prefill_tokens_injected),
        "decode_tokens_injected": int(hook.decode_tokens_injected),
        "n_prefill_firings": int(hook.n_prefill_firings),
        "n_non_ut0_calls": int(hook.n_non_ut0_calls),
    }


def _bisect_a3_constant_radius(
    model: Any,
    hook: Loop0PrefillHook,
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
    cfg = _get_a3_model_cfg(model_key)
    _, embed_tokens = cm.get_hf_layers_and_embed(model)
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
        return _eval_a3_residual_grid(
            model,
            hook,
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


def _bisect_a3_rsp_suffix(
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
    split_prompts = [split_a3_for_suffix_rsp(pids, tokenizer, model_key) for pids in prompt_id_list]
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


def run_a3_z0_parity_check(
    model: Any,
    hook: Loop0PrefillHook,
    prompt_id_list: list[list[int]],
    *,
    layer_indices: tuple[int, ...],
    hidden_size: int,
    rho: float,
    exp_family: str,
) -> dict[str, Any]:
    import torch

    device = next(model.parameters()).device
    proj_w = cm.make_proj_weights(
        hidden_size,
        layer_indices,
        pc.LATENT_DIM,
        float(rho),
        pc.seed_proj_w(exp_family, 0),
        device,
    )
    z_zero = torch.zeros((1, pc.LATENT_DIM), dtype=torch.float32, device=device)
    max_diffs: list[float] = []
    hook.reset_all_counters()
    try:
        with torch.inference_mode():
            for pids in prompt_id_list:
                inp = torch.tensor([pids], dtype=torch.long, device=device)
                hook.clear_deltas()
                clean_logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                deltas = {l_idx: z_zero @ proj_w[l_idx].T for l_idx in layer_indices}
                hook.set_deltas(deltas, explicit_prefill=(len(pids) == 1))
                z0_logits = model(input_ids=inp, use_cache=False).logits[0, -1, :].float()
                hook.assert_batch_invariants(
                    expect_active=True,
                    expected_prefill_tokens=len(pids) * len(layer_indices),
                )
                max_diffs.append(float((z0_logits - clean_logits).abs().max().item()))
    finally:
        hook.clear_deltas()

    max_diff = float(max(max_diffs)) if max_diffs else 0.0
    if max_diff != 0.0:
        raise AssertionError(f"A3 z=0 exact logit parity failed: max_abs_logit_diff={max_diff}")
    return {
        "n_prompts": len(prompt_id_list),
        "max_abs_logit_diff": max_diff,
        "prefill_tokens_injected": int(hook.prefill_tokens_injected),
        "decode_tokens_injected": int(hook.decode_tokens_injected),
        "n_prefill_firings": int(hook.n_prefill_firings),
        "n_non_ut0_calls": int(hook.n_non_ut0_calls),
    }


def run_a3_calibrate(args: argparse.Namespace) -> dict[str, Any]:
    pca3.assert_parents()
    cfg = _get_a3_model_cfg(MODEL_KEY)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cal_path = out_dir / f"cal_{MODEL_KEY}.json"
    meta_path = out_dir / f"cal_{MODEL_KEY}.meta.json"
    if cal_path.is_file() and meta_path.is_file() and not args.force:
        cached = json.loads(cal_path.read_text(encoding="utf-8"))
        if cached.get("status") == "ok":
            print(f"a3_cal_reuse model={MODEL_KEY} path={cal_path}", flush=True)
            return cached

    t0 = time.monotonic()
    cal_items = cal.load_calibration_items()
    exp_family = pca3.A3_EXP_FAMILIES["cal"]
    prompt_ids = [it["id"] for it in cal_items]
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    total_ut_steps = int(cfg["total_ut_steps"])

    model, tokenizer, model_rev = load_a3_hf_model_and_tokenizer(MODEL_KEY)
    try:
        assert_a3_thinking_disabled_in_template(tokenizer, MODEL_KEY)
        device = next(model.parameters()).device
        _, embed_tokens = cm.get_hf_layers_and_embed(model)
        hidden_size = int(embed_tokens.weight.shape[1])
        _assert_expected_hidden_size(hidden_size, MODEL_KEY)
        embed_stats = cal.get_embed_stats(embed_tokens)
        prompt_id_list = [render_a3_prompt_ids(tokenizer, it["prompt"], MODEL_KEY) for it in cal_items]
        clean_lps = cal.compute_clean_logprobs(model, prompt_id_list, device)
        total_prompt_tokens = sum(len(pids) for pids in prompt_id_list)

        with Loop0PrefillHook(model, layer_indices, total_ut_steps=total_ut_steps) as hook:
            const_res = _bisect_a3_constant_radius(
                model,
                hook,
                MODEL_KEY,
                prompt_id_list,
                clean_lps=clean_lps,
                exp_family=exp_family,
            )
            z0_parity = run_a3_z0_parity_check(
                model,
                hook,
                prompt_id_list[:8],
                layer_indices=layer_indices,
                hidden_size=hidden_size,
                rho=float(const_res["const_kl35"]["rho"]),
                exp_family=exp_family,
            )

        rsp_res = _bisect_a3_rsp_suffix(
            model,
            tokenizer,
            MODEL_KEY,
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
            "model_key": MODEL_KEY,
            "model_id": cfg["model_id"],
            "model_revision": model_rev,
            "status": "ok",
            "cal_split": "wildchat[0:32]",
            "prompt_ids": prompt_ids,
            "exp_family": exp_family,
            "n_seeds": pc.CAL_N_SEEDS,
            "k_cal": cal.CAL_K_DRAWS,
            "layer_indices": list(layer_indices),
            "total_ut_steps": total_ut_steps,
            "early_exit_threshold": float(cfg["early_exit_threshold"]),
            "p_perp": pc.P_PERP_ENABLED,
            "embed_mean": round(embed_stats[0], 8),
            "embed_std": round(embed_stats[1], 8),
            "rsp_kl15_L20": rsp_res,
            "z0_parity": z0_parity,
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
        build_and_validate_a3_run_meta(
            stage="cal",
            arm_name=None,
            model_id=str(cfg["model_id"]),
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
                "total_ut_steps": total_ut_steps,
                "early_exit_threshold": float(cfg["early_exit_threshold"]),
            },
            prefill_tokens_injected=injected_prefill_tokens,
            expected_prefill_tokens=expected_prefill_tokens,
            decode_tokens_injected=0,
            calibration_dose={"kind": "prefill_rho", "rho": float(c35["rho"])},
            realized_kl0=float(c35["kl_fwd_nats"]),
            extra={
                "model_key": MODEL_KEY,
                "seed_indices": list(range(pc.CAL_N_SEEDS)),
                "cal_split": "wildchat[0:32]",
                "z0_max_abs_logit_diff": z0_parity["max_abs_logit_diff"],
                "elapsed_s": record["elapsed_s"],
            },
            out_path=meta_path,
        )
        cm.write_json_atomic(cal_path, record)

        lock2_sha, a2_sha = pca3.assert_parents()
        summary = {
            "protocol_version": pca3.A3_PROTOCOL_VERSION,
            "parent_lock2_sha256": lock2_sha,
            "parent_a2_sha256": a2_sha,
            "protocol_config_a3_sha256": pca3.protocol_config_a3_sha256(),
            "cal_split": "wildchat[0:32]",
            "prompt_ids": prompt_ids,
            "exp_family": exp_family,
            "n_seeds": pc.CAL_N_SEEDS,
            "k_cal": cal.CAL_K_DRAWS,
            "p_perp": pc.P_PERP_ENABLED,
            "diagnostics": {MODEL_KEY: record["diagnostic"]},
            "A3_CALIBRATED_DOSES": {MODEL_KEY: cal._extract_locked_doses(MODEL_KEY, record)},
            "model_statuses": {MODEL_KEY: "ok"},
        }
        cm.write_json_atomic(out_dir / "A3_STAGE0_CALIBRATION_SUMMARY.json", summary)
        print(f"a3_cal_done model={MODEL_KEY} elapsed_s={record['elapsed_s']}", flush=True)
        return record
    finally:
        cal.release_hf_model(model, tokenizer)


def _unique_a3_stage_c_dose_specs(model_key: str = MODEL_KEY) -> list[tuple[str, str, str, dict[str, Any]]]:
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
        specs.append((key, mode, rho_key, resolve_a3_calibrated_dose(model_key, arm_cfg)))
    return specs


def _measure_a3_realized_kl0(
    model: Any,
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

    cfg = _get_a3_model_cfg(model_key)
    p_indices = list(range(len(prompt_ids_list))) if prompt_indices is None else [int(i) for i in prompt_indices]
    dev = next(model.parameters()).device
    _, embed_tok = cm.get_hf_layers_and_embed(model)
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    total_ut_steps = int(cfg["total_ut_steps"])
    hidden_size = int(embed_tok.weight.shape[1])
    _assert_expected_hidden_size(hidden_size, model_key)
    base_lps = clean_lps if clean_lps is not None else nb.compute_clean_final_logprobs(model, prompt_ids_list)

    if mode not in cm.PERTURBATION_MODES:
        raise ValueError(f"Unsupported A3 dose_transfer mode: {mode!r}")

    rho = float(dose["rho"])
    per_seed_means: list[float] = []
    with Loop0PrefillHook(model, layer_indices, total_ut_steps=total_ut_steps) as hook:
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
                    sub_bs = min(k_rollouts, 2 if len(pids) > 1024 else 5)
                    lp_0 = base_lps[p_idx].to(dev)
                    p_0 = lp_0.exp()
                    roll_kls: list[float] = []
                    for start in range(0, k_rollouts, sub_bs):
                        end = min(k_rollouts, start + sub_bs)
                        b_len = end - start
                        zt = torch.from_numpy(z_mat[start:end]).to(device=dev, dtype=torch.float32)
                        deltas = {l_idx: zt @ proj_w[l_idx].T for l_idx in layer_indices}
                        hook.set_deltas(deltas, explicit_prefill=(len(pids) == 1))
                        inp = torch.tensor([pids] * b_len, dtype=torch.long, device=dev)
                        logits = model(input_ids=inp, use_cache=False).logits[:, -1, :].float()
                        hook.assert_batch_invariants(
                            expect_active=True,
                            expected_prefill_tokens=b_len * len(pids) * len(layer_indices),
                        )
                        lp_z = F.log_softmax(logits, dim=-1)
                        kl_vals = (p_0[None, :] * (lp_0[None, :] - lp_z)).sum(dim=-1)
                        roll_kls.extend(float(v) for v in kl_vals.cpu().tolist())
                    hook.clear_deltas()
                    prompt_kls.append(float(np.mean(roll_kls)))
                per_seed_means.append(float(np.mean(prompt_kls)))

    return {
        "mode": mode,
        "dose": dose,
        "dose_engine": "hf_bf16",
        "n_prompts": len(prompt_ids_list),
        "n_seeds": int(n_seeds),
        "k_rollouts": int(k_rollouts),
        "mean_kl0": round(float(np.mean(per_seed_means)), 6),
        "std_across_seeds": round(float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else 0.0, 6),
        "per_seed_mean_kl0": [round(x, 6) for x in per_seed_means],
    }


def run_a3_stage_c_dose_transfer(
    out_dir: Path,
    *,
    model: Any = None,
    tokenizer: Any = None,
    model_rev: str | None = None,
) -> dict[str, Any]:
    require_a3_stage_c_lock(MODEL_KEY)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dt_path = out_dir / f"dose_transfer_a3_{MODEL_KEY}.json"
    specs = _unique_a3_stage_c_dose_specs(MODEL_KEY)
    lock2_sha, a2_sha = pca3.assert_parents()
    a3_sha = pca3.protocol_config_a3_sha256()

    cached: dict[str, Any] = {}
    if dt_path.is_file():
        doc = json.loads(dt_path.read_text(encoding="utf-8"))
        if (
            doc.get("protocol_version") == pca3.A3_PROTOCOL_VERSION
            and doc.get("parent_lock2_sha256") == lock2_sha
            and doc.get("parent_a2_sha256") == a2_sha
            and doc.get("protocol_config_a3_sha256") == a3_sha
            and doc.get("model_key") == MODEL_KEY
        ):
            cached = dict(doc.get("measurements", {}))

    missing = [s for s in specs if s[0] not in cached]
    if not missing and dt_path.is_file():
        print(f"a3_dose_transfer_cached model={MODEL_KEY} keys={sorted(cached)} path={dt_path}", flush=True)
        return json.loads(dt_path.read_text(encoding="utf-8"))

    items = nb.load_wildchat_slice("post_lock2_dose_transfer")
    prompt_indices = [it["idx"] for it in items]
    exp_family = pca3.A3_EXP_FAMILIES["stage_c"]
    t0 = time.monotonic()
    owns_model = model is None or tokenizer is None
    if owns_model:
        mod, tok, rev = load_a3_hf_model_and_tokenizer(MODEL_KEY)
    else:
        mod, tok, rev = model, tokenizer, (model_rev or str(_get_a3_model_cfg(MODEL_KEY)["model_revision"]))

    try:
        assert_a3_thinking_disabled_in_template(tok, MODEL_KEY)
        pids_list = [render_a3_prompt_ids(tok, it["prompt"], MODEL_KEY) for it in items]
        clean_lps = nb.compute_clean_final_logprobs(mod, pids_list)
        for key, mode, rho_key, dose in missing:
            t1 = time.monotonic()
            res = _measure_a3_realized_kl0(
                mod,
                MODEL_KEY,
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
                f"a3_dose_transfer model={MODEL_KEY} key={key} realized_kl0={res['mean_kl0']:.5f} "
                f"std={res['std_across_seeds']:.5f} elapsed_s={res['elapsed_s']:.1f}",
                flush=True,
            )
    finally:
        if owns_model:
            cal.release_hf_model(mod, tok)

    payload = {
        "protocol_version": pca3.A3_PROTOCOL_VERSION,
        "parent_lock2_sha256": lock2_sha,
        "parent_a2_sha256": a2_sha,
        "protocol_config_a3_sha256": a3_sha,
        "eval_stage": "stage_c",
        "model_key": MODEL_KEY,
        "model_id": pca3.A3_MODELS[MODEL_KEY]["model_id"],
        "model_revision": rev,
        "split": "wildchat[200:264]",
        "prompt_ids": [it["id"] for it in items],
        "exp_family": exp_family,
        "elapsed_total_s": round(time.monotonic() - t0, 2),
        "measurements": cached,
    }
    cm.write_json_atomic(dt_path, payload)
    return payload


def _run_a3_vllm_z0_parity_check(
    llm: Any,
    inj: VllmOuroLoop0PrefillHook,
    prompt_id_list: list[list[int]],
    *,
    rho: float,
    exp_family: str,
) -> dict[str, Any]:
    from vllm import SamplingParams

    sp1 = lambda: SamplingParams(temperature=0.0, max_tokens=1, logprobs=pf.PARITY_TOPK)

    inj.clear()
    clean_reqs = [(f"z0_clean_{idx}", pids, sp1(), None, None) for idx, pids in enumerate(prompt_id_list)]
    _, clean_logits = pf._run_vllm_batch_with_logits(llm, inj, clean_reqs)
    if len(clean_logits) != len(clean_reqs):
        raise RuntimeError(f"vLLM z0 parity clean logits count mismatch: {len(clean_logits)} != {len(clean_reqs)}")
    if inj.prefill_tokens_injected != 0 or inj.decode_tokens_injected != 0:
        raise RuntimeError(
            f"vLLM z0 parity clean pass injected tokens: "
            f"prefill={inj.prefill_tokens_injected} decode={inj.decode_tokens_injected}"
        )

    inj.clear()
    inj.set_projection(float(rho), pc.seed_proj_w(exp_family, 0))
    z_zero = np.zeros((pc.LATENT_DIM,), dtype=np.float32)
    z0_reqs = [(f"z0_pert_{idx}", pids, sp1(), z_zero, None) for idx, pids in enumerate(prompt_id_list)]
    _, z0_logits = pf._run_vllm_batch_with_logits(llm, inj, z0_reqs)
    if len(z0_logits) != len(z0_reqs):
        raise RuntimeError(f"vLLM z0 parity perturbed logits count mismatch: {len(z0_logits)} != {len(z0_reqs)}")

    expected_prefill = sum(len(pids) for pids in prompt_id_list) * len(inj.layer_indices)
    if inj.prefill_tokens_injected != expected_prefill:
        raise RuntimeError(
            f"vLLM z0 parity prefill token conservation failed: "
            f"injected={inj.prefill_tokens_injected} != expected={expected_prefill}"
        )
    if inj.decode_tokens_injected != 0:
        raise RuntimeError(f"vLLM z0 parity decode leakage: {inj.decode_tokens_injected}")
    if inj.n_non_ut0_firings != 0:
        raise RuntimeError(f"vLLM z0 parity non-ut0 firing: {inj.n_non_ut0_firings}")
    if inj.n_non_ut0_calls <= 0:
        raise RuntimeError("vLLM z0 parity observed zero non-ut0 calls; expected looped UT steps 1..3")

    max_abs_diff = 0.0
    for idx in range(len(prompt_id_list)):
        diff = float((z0_logits[f"z0_pert_{idx}"] - clean_logits[f"z0_clean_{idx}"]).abs().max().item())
        if diff > max_abs_diff:
            max_abs_diff = diff

    if max_abs_diff > 1e-5:
        raise AssertionError(f"vLLM Ouro z=0 parity failed: max_abs_logit_diff={max_abs_diff:.8f} > 1e-5")

    return {
        "n_prompts": len(prompt_id_list),
        "max_abs_logit_diff": round(max_abs_diff, 8),
        "prefill_tokens_injected": int(inj.prefill_tokens_injected),
        "expected_prefill_tokens": int(expected_prefill),
        "decode_tokens_injected": int(inj.decode_tokens_injected),
        "n_prefill_firings": int(inj.n_prefill_firings),
        "n_non_ut0_calls": int(inj.n_non_ut0_calls),
        "firings_by_ut": dict(inj.firings_by_ut),
    }


def _measure_a3_realized_kl0_vllm(
    llm: Any,
    inj: VllmOuroLoop0PrefillHook,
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

    if mode not in cm.PERTURBATION_MODES:
        raise ValueError(f"Unsupported A3 vLLM dose_transfer mode: {mode!r}")

    p_indices = list(range(len(prompt_ids_list))) if prompt_indices is None else [int(i) for i in prompt_indices]
    rho = float(dose["rho"])
    sp1 = lambda: SamplingParams(temperature=0.0, max_tokens=1, logprobs=pf.PARITY_TOPK)

    inj.clear()
    clean_reqs = [(f"dt_u_{p_idx}", pids, sp1(), None, None) for p_idx, pids in enumerate(prompt_ids_list)]
    _, clean_logits_map = pf._run_vllm_batch_with_logits(llm, inj, clean_reqs)
    if len(clean_logits_map) != len(clean_reqs):
        raise RuntimeError(
            f"vLLM batched clean logits count mismatch for {MODEL_KEY}: {len(clean_logits_map)} != {len(clean_reqs)}"
        )
    clean_lps = [F.log_softmax(clean_logits_map[f"dt_u_{p_idx}"], dim=-1) for p_idx in range(len(prompt_ids_list))]

    expected_seed_prefill = sum(len(pids) for pids in prompt_ids_list) * int(k_rollouts) * len(inj.layer_indices)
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
                f"vLLM dose_transfer logits count mismatch for {MODEL_KEY} s{seed_idx}: {len(out_logits)} != {len(reqs)}"
            )
        if inj.prefill_tokens_injected != expected_seed_prefill or inj.decode_tokens_injected != 0:
            raise RuntimeError(
                f"vLLM dose_transfer token conservation failed for {MODEL_KEY} s{seed_idx}: "
                f"prefill={inj.prefill_tokens_injected}/{expected_seed_prefill} decode={inj.decode_tokens_injected}"
            )
        if inj.n_non_ut0_firings != 0 or inj.n_non_ut0_calls <= 0:
            raise RuntimeError(
                f"vLLM dose_transfer loop-0 invariant failed for {MODEL_KEY} s{seed_idx}: "
                f"non_ut0_firings={inj.n_non_ut0_firings} non_ut0_calls={inj.n_non_ut0_calls}"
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
        "dose_engine": "vllm_bf16",
        "vllm_version": A3_PINNED_VLLM_GEN_VERSION,
        "n_prompts": len(prompt_ids_list),
        "n_seeds": int(n_seeds),
        "k_rollouts": int(k_rollouts),
        "mean_kl0": round(float(np.mean(per_seed_means)), 6),
        "std_across_seeds": round(float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else 0.0, 6),
        "per_seed_mean_kl0": [round(x, 6) for x in per_seed_means],
    }


def run_a3_stage_c_dose_transfer_vllm(
    out_dir: Path,
    llm: Any,
    tokenizer: Any,
    inj: VllmOuroLoop0PrefillHook,
    *,
    model_rev: str,
) -> dict[str, Any]:
    require_a3_stage_c_lock(MODEL_KEY)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    dt_path = out_dir / f"dose_transfer_a3_{MODEL_KEY}.json"
    specs = _unique_a3_stage_c_dose_specs(MODEL_KEY)
    lock2_sha, a2_sha = pca3.assert_parents()
    a3_sha = pca3.protocol_config_a3_sha256()

    cached: dict[str, Any] = {}
    if dt_path.is_file():
        doc = json.loads(dt_path.read_text(encoding="utf-8"))
        if (
            doc.get("protocol_version") == pca3.A3_PROTOCOL_VERSION
            and doc.get("parent_lock2_sha256") == lock2_sha
            and doc.get("parent_a2_sha256") == a2_sha
            and doc.get("protocol_config_a3_sha256") == a3_sha
            and doc.get("model_key") == MODEL_KEY
        ):
            cached = dict(doc.get("measurements", {}))

    missing = [s for s in specs if s[0] not in cached or "vllm_mean_kl0" not in cached[s[0]]]
    if not missing and dt_path.is_file():
        print(f"a3_dose_transfer_vllm_cached model={MODEL_KEY} keys={sorted(cached)} path={dt_path}", flush=True)
        return json.loads(dt_path.read_text(encoding="utf-8"))

    items = nb.load_wildchat_slice("post_lock2_dose_transfer")
    prompt_indices = [it["idx"] for it in items]
    exp_family = pca3.A3_EXP_FAMILIES["stage_c"]
    t0 = time.monotonic()
    pids_list = [render_a3_prompt_ids(tokenizer, it["prompt"], MODEL_KEY) for it in items]

    for key, mode, rho_key, dose in missing:
        t1 = time.monotonic()
        if not hasattr(inj.mr, "gather_batch_req_state") and key in cached:
            from vllm import SamplingParams

            sp = SamplingParams(temperature=0.0, max_tokens=8, seed=pc.BOOT_SEED)
            probe_pids = pids_list[: min(4, len(pids_list))]
            inj.clear()
            clean_reqs = [(f"z0c_{i}", p, sp, None, None) for i, p in enumerate(probe_pids)]
            clean_out = cm.run_vllm_batch(llm, clean_reqs, inj)
            inj.clear()
            inj.set_projection(float(dose["rho"]), pc.seed_proj_w(exp_family, 0))
            zero_vec = np.zeros(pc.LATENT_DIM, dtype=np.float32)
            z0_reqs = [(f"z0z_{i}", p, sp, zero_vec, None) for i, p in enumerate(probe_pids)]
            z0_out = cm.run_vllm_batch(llm, z0_reqs, inj)
            for i in range(len(probe_pids)):
                if list(clean_out[f"z0c_{i}"].outputs[0].token_ids) != list(z0_out[f"z0z_{i}"].outputs[0].token_ids):
                    raise RuntimeError(f"vLLM z=0 token parity mismatch on prompt {i}")
            if inj.n_prefill_firings <= 0 or inj.decode_tokens_injected != 0 or inj.n_non_ut0_calls <= 0:
                raise RuntimeError(
                    f"vLLM z=0 hook invariant failed: prefill={inj.n_prefill_firings} "
                    f"decode={inj.decode_tokens_injected} non_ut0={inj.n_non_ut0_calls}"
                )
            inj.clear()
            entry = dict(cached[key])
            entry["vllm_version"] = A3_PINNED_VLLM_GEN_VERSION
            entry["vllm_z0_token_parity"] = {
                "n_prompts": len(probe_pids),
                "exact_token_match": True,
            }
            cached[key] = entry
            print(
                f"a3_vllm_z0_token_parity_ok model={MODEL_KEY} n_prompts={len(probe_pids)} "
                f"hf_kl0={float(entry['mean_kl0']):.5f}",
                flush=True,
            )
            continue
        z0_res = _run_a3_vllm_z0_parity_check(
            llm,
            inj,
            pids_list[: min(8, len(pids_list))],
            rho=float(dose["rho"]),
            exp_family=exp_family,
        )
        v_res = _measure_a3_realized_kl0_vllm(
            llm,
            inj,
            pids_list,
            mode,
            dose,
            exp_family=exp_family,
            n_seeds=nb.DOSE_TRANSFER_N_SEEDS,
            k_rollouts=nb.NB_K_ROLLOUTS,
            prompt_indices=prompt_indices,
        )
        v_elapsed = round(time.monotonic() - t1, 2)
        if key in cached:
            entry = dict(cached[key])
            if "hf_mean_kl0" not in entry and "mean_kl0" in entry:
                entry["hf_mean_kl0"] = entry["mean_kl0"]
                entry["hf_std_across_seeds"] = entry.get("std_across_seeds", 0.0)
                entry["hf_per_seed_mean_kl0"] = entry.get("per_seed_mean_kl0", [])
            entry["dose_engine"] = "vllm_bf16"
            entry["vllm_version"] = A3_PINNED_VLLM_GEN_VERSION
            entry["vllm_mean_kl0"] = v_res["mean_kl0"]
            entry["vllm_std_across_seeds"] = v_res["std_across_seeds"]
            entry["vllm_per_seed_mean_kl0"] = v_res["per_seed_mean_kl0"]
            entry["mean_kl0"] = v_res["mean_kl0"]
            entry["std_across_seeds"] = v_res["std_across_seeds"]
            entry["per_seed_mean_kl0"] = v_res["per_seed_mean_kl0"]
            entry["vllm_z0_parity"] = z0_res
            entry["vllm_elapsed_s"] = v_elapsed
            cached[key] = entry
            hf_str = f"{float(entry['hf_mean_kl0']):.5f}" if "hf_mean_kl0" in entry else "none"
        else:
            v_res["rho_key"] = rho_key
            v_res["vllm_mean_kl0"] = v_res["mean_kl0"]
            v_res["vllm_std_across_seeds"] = v_res["std_across_seeds"]
            v_res["vllm_per_seed_mean_kl0"] = v_res["per_seed_mean_kl0"]
            v_res["vllm_z0_parity"] = z0_res
            v_res["elapsed_s"] = v_elapsed
            v_res["vllm_elapsed_s"] = v_elapsed
            cached[key] = v_res
            hf_str = "none"
        print(
            f"a3_dose_transfer_vllm model={MODEL_KEY} key={key} vllm_kl0={v_res['mean_kl0']:.5f} "
            f"hf_kl0={hf_str} z0_max_diff={z0_res['max_abs_logit_diff']:.8f} elapsed_s={v_elapsed:.1f}",
            flush=True,
        )

    payload = {
        "protocol_version": pca3.A3_PROTOCOL_VERSION,
        "parent_lock2_sha256": lock2_sha,
        "parent_a2_sha256": a2_sha,
        "protocol_config_a3_sha256": a3_sha,
        "eval_stage": "stage_c",
        "model_key": MODEL_KEY,
        "model_id": pca3.A3_MODELS[MODEL_KEY]["model_id"],
        "model_revision": model_rev,
        "vllm_version": A3_PINNED_VLLM_GEN_VERSION,
        "split": "wildchat[200:264]",
        "prompt_ids": [it["id"] for it in items],
        "exp_family": exp_family,
        "elapsed_total_s": round(time.monotonic() - t0, 2),
        "measurements": cached,
    }
    cm.write_json_atomic(dt_path, payload)
    return payload


def _is_valid_completed_a3_run(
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
        pca3.validate_a3_run_meta(meta, stage=stage, arm_name=arm_name)
    except (OSError, ValueError, TypeError):
        return False
    return meta.get("model_id") == model_id and meta.get("prompt_ids") == prompt_ids


def _trim_eos_and_finish_reason(
    gen_token_ids: list[int],
    *,
    max_new_tokens: int,
    stop_id_set: set[int],
) -> tuple[list[int], str]:
    for idx, tid in enumerate(gen_token_ids):
        if int(tid) in stop_id_set:
            return gen_token_ids[: idx + 1], "stop"
    if len(gen_token_ids) >= max_new_tokens:
        return gen_token_ids[:max_new_tokens], "length"
    return gen_token_ids, "stop"


def _generate_prompt_rollouts_hf(
    model: Any,
    tok: Any,
    hook: Loop0PrefillHook,
    pids: list[int],
    *,
    sampler_cfg: dict[str, Any],
    k_rollouts: int,
    batch_size: int,
    seed_fn: Any,
    stop_id_set: set[int],
    proj_w: dict[int, Any] | None,
    z_mat: np.ndarray | None,
    layer_indices: tuple[int, ...],
    device: Any,
) -> list[tuple[list[int], str]]:
    import torch

    gen_kw = _build_hf_generate_kwargs(sampler_cfg, tok, MODEL_KEY)
    max_new = int(gen_kw["max_new_tokens"])
    p_len = len(pids)
    results: list[tuple[list[int], str]] = []
    sub_bs = max(1, min(int(batch_size), int(k_rollouts)))

    with torch.inference_mode():
        for start in range(0, k_rollouts, sub_bs):
            end = min(k_rollouts, start + sub_bs)
            b_len = end - start
            _seed_torch_for_batch(int(seed_fn(start)))
            inp = torch.tensor([pids] * b_len, dtype=torch.long, device=device)
            attn = torch.ones_like(inp)
            if proj_w is not None and z_mat is not None:
                zt = torch.from_numpy(z_mat[start:end]).to(device=device, dtype=torch.float32)
                deltas = {l_idx: zt @ proj_w[l_idx].T for l_idx in layer_indices}
                hook.set_deltas(deltas, explicit_prefill=(p_len == 1))
                expect_active = True
                expected_toks = b_len * p_len * len(layer_indices)
            else:
                hook.clear_deltas()
                expect_active = False
                expected_toks = 0

            seqs = model.generate(input_ids=inp, attention_mask=attn, **gen_kw)
            hook.assert_batch_invariants(expect_active=expect_active, expected_prefill_tokens=expected_toks)
            hook.clear_deltas()

            for b_idx in range(b_len):
                cont = [int(x) for x in seqs[b_idx, p_len:].tolist()]
                tids, fin = _trim_eos_and_finish_reason(cont, max_new_tokens=max_new, stop_id_set=stop_id_set)
                results.append((tids, fin))
    return results


def _is_oom_error(exc: BaseException) -> bool:
    import torch

    oom_cls = getattr(torch.cuda, "OutOfMemoryError", None)
    if oom_cls is not None and isinstance(exc, oom_cls):
        return True
    if isinstance(exc, RuntimeError):
        msg = str(exc).lower()
        return "out of memory" in msg or "cuda error: out of memory" in msg
    return False


def _clear_cuda_cache() -> None:
    import torch

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def _left_pad_sequences(
    seqs: list[list[int]],
    pad_id: int,
    device: Any,
) -> tuple[Any, Any, int]:
    import torch

    if not seqs:
        raise ValueError("_left_pad_sequences requires a non-empty sequence list")
    max_len = max(len(s) for s in seqs)
    padded: list[list[int]] = []
    masks: list[list[int]] = []
    for s in seqs:
        pad_len = max_len - len(s)
        padded.append([pad_id] * pad_len + list(s))
        masks.append([0] * pad_len + [1] * len(s))
    inp = torch.tensor(padded, dtype=torch.long, device=device)
    attn = torch.tensor(masks, dtype=torch.long, device=device)
    return inp, attn, max_len


def _generate_multi_prompt_single_phase_hf(
    model: Any,
    tok: Any,
    hook: Loop0PrefillHook,
    eval_items: list[dict[str, Any]],
    pids_by_idx: dict[int, list[int]],
    *,
    sampler_cfg: dict[str, Any],
    k_rollouts: int,
    prompts_per_batch: int,
    exp_family: str,
    seed_idx: int,
    stop_id_set: set[int],
    pad_id: int,
    mode: str | None,
    proj_w: dict[int, Any] | None,
    layer_indices: tuple[int, ...],
    device: Any,
) -> tuple[list[list[tuple[list[int], str]]], int]:
    import torch

    gen_kw = _build_hf_generate_kwargs(sampler_cfg, tok, MODEL_KEY)
    max_new = int(gen_kw["max_new_tokens"])
    n_prompts = len(eval_items)
    sorted_order = sorted(range(n_prompts), key=lambda i: (len(pids_by_idx[eval_items[i]["idx"]]), i))
    results_by_pos: list[list[tuple[list[int], str]] | None] = [None] * n_prompts

    cur_ppb = max(1, int(prompts_per_batch))
    pos = 0
    with torch.inference_mode():
        while pos < n_prompts:
            batch_positions = sorted_order[pos : pos + cur_ppb]
            p_count = len(batch_positions)
            snap = hook.snapshot_counters()
            try:
                batch_seqs: list[list[int]] = []
                batch_real_tokens = 0
                z_blocks: list[np.ndarray] = []
                for p_pos in batch_positions:
                    it = eval_items[p_pos]
                    pids = pids_by_idx[it["idx"]]
                    batch_seqs.extend([pids] * k_rollouts)
                    batch_real_tokens += len(pids) * k_rollouts
                    if proj_w is not None and mode in cm.PERTURBATION_MODES:
                        rng_z = np.random.default_rng(pc.seed_z_vec(exp_family, mode, it["idx"], seed_idx))
                        z_blocks.append(cm.sample_mode_z(mode, k_rollouts, pc.LATENT_DIM, rng_z))

                inp, attn, max_len = _left_pad_sequences(batch_seqs, pad_id, device)
                _seed_torch_for_batch(pc.seed_sampler(exp_family, eval_items[batch_positions[0]]["idx"], 0, seed_idx))

                if proj_w is not None and z_blocks:
                    z_all = np.concatenate(z_blocks, axis=0)
                    zt = torch.from_numpy(z_all).to(device=device, dtype=torch.float32)
                    deltas = {l_idx: zt @ proj_w[l_idx].T for l_idx in layer_indices}
                    hook.set_deltas(deltas, explicit_prefill=(max_len == 1), token_mask=attn)
                    expect_active = True
                    expected_toks = batch_real_tokens * len(layer_indices)
                else:
                    hook.clear_deltas()
                    expect_active = False
                    expected_toks = 0

                seqs = model.generate(input_ids=inp, attention_mask=attn, **gen_kw)
                hook.assert_batch_invariants(expect_active=expect_active, expected_prefill_tokens=expected_toks)
                hook.clear_deltas()

                for p_local, p_pos in enumerate(batch_positions):
                    p_res: list[tuple[list[int], str]] = []
                    for r_idx in range(k_rollouts):
                        b_idx = p_local * k_rollouts + r_idx
                        cont = [int(x) for x in seqs[b_idx, max_len:].tolist()]
                        tids, fin = _trim_eos_and_finish_reason(cont, max_new_tokens=max_new, stop_id_set=stop_id_set)
                        p_res.append((tids, fin))
                    results_by_pos[p_pos] = p_res
                pos += p_count
            except Exception as exc:
                hook.restore_counters(snap)
                hook.clear_deltas()
                _clear_cuda_cache()
                if not _is_oom_error(exc) or cur_ppb <= 1:
                    raise
                next_ppb = max(1, cur_ppb // 2)
                print(
                    f"a3_stage_c_oom_backoff prev_prompts_per_batch={cur_ppb} next_prompts_per_batch={next_ppb} pos={pos}",
                    flush=True,
                )
                cur_ppb = next_ppb

    out = [r for r in results_by_pos if r is not None]
    if len(out) != n_prompts:
        raise RuntimeError(f"Missing prompt results after multi-prompt batching: got {len(out)} != {n_prompts}")
    return out, cur_ppb


def _generate_multi_prompt_two_phase_hf(
    model: Any,
    tok: Any,
    hook: Loop0PrefillHook,
    eval_items: list[dict[str, Any]],
    pids_by_idx: dict[int, list[int]],
    *,
    stage1_sampler: dict[str, Any],
    stage2_sampler: dict[str, Any],
    k_rollouts: int,
    prompts_per_batch: int,
    exp_family: str,
    seed_idx: int,
    stop_id_set: set[int],
    pad_id: int,
    device: Any,
) -> tuple[list[list[tuple[list[int], str]]], int]:
    import torch

    gen_kw1 = _build_hf_generate_kwargs(stage1_sampler, tok, MODEL_KEY)
    gen_kw2 = _build_hf_generate_kwargs(stage2_sampler, tok, MODEL_KEY)
    max_new1 = int(gen_kw1["max_new_tokens"])
    max_new2 = int(gen_kw2["max_new_tokens"])
    n_prompts = len(eval_items)
    sorted_order = sorted(range(n_prompts), key=lambda i: (len(pids_by_idx[eval_items[i]["idx"]]), i))
    results_by_pos: list[list[tuple[list[int], str]] | None] = [None] * n_prompts

    cur_ppb = max(1, int(prompts_per_batch))
    pos = 0
    with torch.inference_mode():
        while pos < n_prompts:
            batch_positions = sorted_order[pos : pos + cur_ppb]
            p_count = len(batch_positions)
            snap = hook.snapshot_counters()
            try:
                batch_seqs1: list[list[int]] = []
                for p_pos in batch_positions:
                    pids = pids_by_idx[eval_items[p_pos]["idx"]]
                    batch_seqs1.extend([pids] * k_rollouts)

                inp1, attn1, max_len1 = _left_pad_sequences(batch_seqs1, pad_id, device)
                _seed_torch_for_batch(pc.seed_sampler(exp_family, eval_items[batch_positions[0]]["idx"], 0, seed_idx))
                hook.clear_deltas()
                seqs1 = model.generate(input_ids=inp1, attention_mask=attn1, **gen_kw1)
                hook.assert_batch_invariants(expect_active=False, expected_prefill_tokens=0)

                s1_tids: list[list[int]] = []
                s1_fins: list[str] = []
                active_indices: list[int] = []
                phase2_seqs: list[list[int]] = []
                for b_idx in range(p_count * k_rollouts):
                    cont1 = [int(x) for x in seqs1[b_idx, max_len1:].tolist()]
                    tids1, fin1 = _trim_eos_and_finish_reason(cont1, max_new_tokens=max_new1, stop_id_set=stop_id_set)
                    s1_tids.append(tids1)
                    s1_fins.append(fin1)
                    if fin1 == "length":
                        active_indices.append(b_idx)
                        phase2_seqs.append(batch_seqs1[b_idx] + tids1)

                final_tids = [list(t) for t in s1_tids]
                final_fins = list(s1_fins)
                if active_indices:
                    inp2, attn2, max_len2 = _left_pad_sequences(phase2_seqs, pad_id, device)
                    _seed_torch_for_batch(
                        pc.seed_sampler_stage2(exp_family, eval_items[batch_positions[0]]["idx"], 0, seed_idx)
                    )
                    hook.clear_deltas()
                    seqs2 = model.generate(input_ids=inp2, attention_mask=attn2, **gen_kw2)
                    hook.assert_batch_invariants(expect_active=False, expected_prefill_tokens=0)
                    for a_idx, b_idx in enumerate(active_indices):
                        cont2 = [int(x) for x in seqs2[a_idx, max_len2:].tolist()]
                        tids2, fin2 = _trim_eos_and_finish_reason(
                            cont2, max_new_tokens=max_new2, stop_id_set=stop_id_set
                        )
                        final_tids[b_idx].extend(tids2)
                        final_fins[b_idx] = fin2

                for p_local, p_pos in enumerate(batch_positions):
                    p_res: list[tuple[list[int], str]] = []
                    for r_idx in range(k_rollouts):
                        b_idx = p_local * k_rollouts + r_idx
                        p_res.append((final_tids[b_idx], final_fins[b_idx]))
                    results_by_pos[p_pos] = p_res
                pos += p_count
            except Exception as exc:
                hook.restore_counters(snap)
                hook.clear_deltas()
                _clear_cuda_cache()
                if not _is_oom_error(exc) or cur_ppb <= 1:
                    raise
                next_ppb = max(1, cur_ppb // 2)
                print(
                    f"a3_stage_c_oom_backoff prev_prompts_per_batch={cur_ppb} next_prompts_per_batch={next_ppb} pos={pos}",
                    flush=True,
                )
                cur_ppb = next_ppb

    out = [r for r in results_by_pos if r is not None]
    if len(out) != n_prompts:
        raise RuntimeError(f"Missing prompt results after two-phase batching: got {len(out)} != {n_prompts}")
    return out, cur_ppb


def _run_a3_stage_c_gen_vllm(
    out_dir: Path,
    gen_dir: Path,
    runs: list[dict[str, Any]],
    pending: list[dict[str, Any]],
    eval_items: list[dict[str, Any]],
    prompt_ids: list[str],
) -> None:
    nb.configure_runtime_env()
    assert_a3_vllm_gen_stack()

    cfg = _get_a3_model_cfg(MODEL_KEY)
    model_id = str(cfg["model_id"])
    model_rev = str(cfg["model_revision"])
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    total_ut_steps = int(cfg["total_ut_steps"])
    exp_family = pca3.A3_EXP_FAMILIES["stage_c"]

    import torch
    from vllm import LLM

    total_vram_gib = (
        torch.cuda.get_device_properties(0).total_memory / (1024**3)
        if torch.cuda.is_available()
        else 96.0
    )
    auto_max_seqs = 16 if total_vram_gib < 64.0 else 48
    vllm_kw = build_a3_vllm_kwargs(
        MODEL_KEY,
        max_model_len=4096,
        enable_prefix_caching=False,
        gpu_memory_utilization=0.90,
        max_num_seqs=auto_max_seqs,
    )
    llm = LLM(**vllm_kw)
    inj: VllmOuroLoop0PrefillHook | None = None
    try:
        tok = llm.get_tokenizer()
        assert_a3_thinking_disabled_in_template(tok, MODEL_KEY)
        inj = VllmOuroLoop0PrefillHook(
            llm,
            layer_indices,
            pc.LATENT_DIM,
            total_ut_steps=total_ut_steps,
        )
        _assert_expected_hidden_size(inj.hidden_size, MODEL_KEY)

        dose_doc = run_a3_stage_c_dose_transfer_vllm(out_dir, llm, tok, inj, model_rev=model_rev)
        if not pending:
            print(f"a3_stage_c_gen_complete model={MODEL_KEY} engine=vllm runs={len(runs)} pending=0", flush=True)
            return

        measurements = dose_doc.get("measurements", {})
        special_ids = set(getattr(tok, "all_special_ids", None) or [])
        if tok.eos_token_id is not None:
            if isinstance(tok.eos_token_id, int):
                special_ids.add(int(tok.eos_token_id))
            else:
                for eid in tok.eos_token_id:
                    special_ids.add(int(eid))
        extra_stops = tuple(cfg.get("extra_stop_tokens", ()))
        unk_id = getattr(tok, "unk_token_id", None)
        for stop_str in extra_stops:
            tid = tok.convert_tokens_to_ids(stop_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                special_ids.add(int(tid))

        pids_by_idx = {it["idx"]: render_a3_prompt_ids(tok, it["prompt"], MODEL_KEY) for it in eval_items}
        total_prompt_tokens = sum(len(pids_by_idx[it["idx"]]) for it in eval_items)

        for entry in pending:
            t0 = time.monotonic()
            run_name = entry["run"]
            arm_name = entry["arm"]
            seed_idx = int(entry["seed_idx"])
            arm_cfg = pca3.lookup_a3_arm("stage_c", arm_name)
            mode = arm_cfg.get("mode")
            family = arm_cfg.get("family")
            dose = resolve_a3_calibrated_dose(MODEL_KEY, arm_cfg)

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
                        make_a3_vllm_sampling_params(
                            s1_cfg,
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
                                    make_a3_vllm_sampling_params(s2_cfg, seed=s2_seed, tokenizer=tok),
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
                    "extra_stop_tokens": list(extra_stops),
                    "total_ut_steps": total_ut_steps,
                    "early_exit_threshold": float(cfg["early_exit_threshold"]),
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
                        sp = make_a3_vllm_sampling_params(
                            sampler_cfg,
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
                sp_meta = {
                    **dict(sampler_cfg),
                    "extra_stop_tokens": list(extra_stops),
                    "total_ut_steps": total_ut_steps,
                    "early_exit_threshold": float(cfg["early_exit_threshold"]),
                }

            for row in rows_out:
                row["contains_think_token"] = a3_think_token_flags(row["generations"], MODEL_KEY)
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
                    raise RuntimeError(f"Missing A3 vLLM dose_transfer measurement for {dt_key!r}")
                realized_kl0 = float(measurements[dt_key].get("vllm_mean_kl0", measurements[dt_key]["mean_kl0"]))
            else:
                raise ValueError(f"Unsupported mode {mode!r} in Stage C arm {arm_name!r}")

            if inj.decode_tokens_injected != 0:
                raise RuntimeError(f"Decode hook leakage on {run_name}: tokens={inj.decode_tokens_injected}")
            if inj.n_non_ut0_firings != 0:
                raise RuntimeError(f"Non-ut0 hook firing on {run_name}: {inj.n_non_ut0_firings}")
            if prefill_injected != expected_prefill:
                raise RuntimeError(
                    f"Prefill token conservation failed on {run_name}: injected={prefill_injected} expected={expected_prefill}"
                )
            if expected_prefill > 0 and inj.n_non_ut0_calls <= 0:
                raise RuntimeError(f"Expected non-ut0 calls > 0 on looped Ouro run {run_name}")

            meta = build_and_validate_a3_run_meta(
                stage="stage_c",
                arm_name=arm_name,
                model_id=model_id,
                model_revision=model_rev,
                benchmark="noveltybench",
                prompt_ids=prompt_ids,
                exp_family=exp_family,
                seed_idx=seed_idx,
                dtype=str(cfg["dtype"]),
                enforce_eager=True,
                cudagraph_mode=None,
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
                    "role": cfg["role"],
                    "think_token_generations": think_token_generations,
                    "model_key": MODEL_KEY,
                    "split_key": "confirmatory_eval",
                    "k_rollouts": nb.NB_K_ROLLOUTS,
                    "gen_backend": "vllm_bf16",
                    "engine": "vllm",
                    "vllm_version": A3_PINNED_VLLM_GEN_VERSION,
                    "n_prefill_firings": inj.n_prefill_firings,
                    "n_non_ut0_calls": inj.n_non_ut0_calls,
                    "n_decode_calls": inj.n_decode_calls,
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
                f"a3_stage_c_gen model={MODEL_KEY} engine=vllm run={run_name} toks={total_gen_toks} "
                f"prefill_toks={prefill_injected} decode_toks={inj.decode_tokens_injected} "
                f"think_gens={think_token_generations}",
                flush=True,
            )
    finally:
        pf._release_vllm_engine(llm, inj)


def run_a3_stage_c_gen(args: argparse.Namespace) -> None:
    require_a3_stage_c_lock(MODEL_KEY)
    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid sharding: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    gen_dir = out_dir / "generations"
    gen_dir.mkdir(parents=True, exist_ok=True)

    runs = nb.build_nb_run_schedule("stage_c", shard_idx=args.shard_idx, num_shards=args.num_shards)
    run_slice = str(getattr(args, "run_slice", "") or "").strip()
    if run_slice:
        parts = run_slice.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid --run-slice {run_slice!r}; expected START:END")
        s_idx = int(parts[0]) if parts[0] else 0
        e_idx = int(parts[1]) if parts[1] else len(runs)
        runs = runs[s_idx:e_idx]
    eval_items = nb.load_wildchat_slice("confirmatory_eval")
    prompt_ids = [it["id"] for it in eval_items]
    cfg = _get_a3_model_cfg(MODEL_KEY)
    model_id = str(cfg["model_id"])
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    total_ut_steps = int(cfg["total_ut_steps"])
    exp_family = pca3.A3_EXP_FAMILIES["stage_c"]
    prompts_per_batch = max(1, int(getattr(args, "prompts_per_batch", DEFAULT_PROMPTS_PER_BATCH)))

    pending = [
        r
        for r in runs
        if not _is_valid_completed_a3_run(
            gen_dir / f"{r['run']}.jsonl.gz",
            gen_dir / f"{r['run']}.meta.json",
            expected_rows=len(eval_items),
            stage="stage_c",
            arm_name=r["arm"],
            model_id=model_id,
            prompt_ids=prompt_ids,
        )
    ]

    engine = str(getattr(args, "engine", "hf"))
    if engine == "vllm":
        _run_a3_stage_c_gen_vllm(out_dir, gen_dir, runs, pending, eval_items, prompt_ids)
        return
    if engine != "hf":
        raise ValueError(f"Unsupported engine {engine!r}; expected 'hf' or 'vllm'")

    mod, tok, model_rev = load_a3_hf_model_and_tokenizer(MODEL_KEY)
    try:
        assert_a3_thinking_disabled_in_template(tok, MODEL_KEY)
        dose_doc = run_a3_stage_c_dose_transfer(out_dir, model=mod, tokenizer=tok, model_rev=model_rev)
        if not pending:
            print(f"a3_stage_c_gen_complete model={MODEL_KEY} runs={len(runs)} pending=0", flush=True)
            return

        measurements = dose_doc.get("measurements", {})
        dev = next(mod.parameters()).device
        _, embed_tok = cm.get_hf_layers_and_embed(mod)
        hidden_size = int(embed_tok.weight.shape[1])
        _assert_expected_hidden_size(hidden_size, MODEL_KEY)

        special_ids = set(getattr(tok, "all_special_ids", None) or [])
        stop_id_set: set[int] = set()
        if tok.eos_token_id is not None:
            if isinstance(tok.eos_token_id, int):
                special_ids.add(int(tok.eos_token_id))
                stop_id_set.add(int(tok.eos_token_id))
            else:
                for eid in tok.eos_token_id:
                    special_ids.add(int(eid))
                    stop_id_set.add(int(eid))
        extra_stops = tuple(cfg.get("extra_stop_tokens", ()))
        unk_id = getattr(tok, "unk_token_id", None)
        for stop_str in extra_stops:
            tid = tok.convert_tokens_to_ids(stop_str)
            if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                special_ids.add(int(tid))
                stop_id_set.add(int(tid))

        if tok.pad_token_id is not None:
            pad_id = int(tok.pad_token_id)
        elif isinstance(tok.eos_token_id, (list, tuple)) and tok.eos_token_id:
            pad_id = int(tok.eos_token_id[0])
        elif tok.eos_token_id is not None:
            pad_id = int(tok.eos_token_id)
        else:
            pad_id = 0

        pids_by_idx = {it["idx"]: render_a3_prompt_ids(tok, it["prompt"], MODEL_KEY) for it in eval_items}
        total_prompt_tokens = sum(len(pids_by_idx[it["idx"]]) for it in eval_items)
        active_ppb = prompts_per_batch

        with Loop0PrefillHook(mod, layer_indices, total_ut_steps=total_ut_steps) as hook:
            for entry in pending:
                t0 = time.monotonic()
                run_name = entry["run"]
                arm_name = entry["arm"]
                seed_idx = int(entry["seed_idx"])
                arm_cfg = pca3.lookup_a3_arm("stage_c", arm_name)
                mode = arm_cfg.get("mode")
                family = arm_cfg.get("family")
                dose = resolve_a3_calibrated_dose(MODEL_KEY, arm_cfg)

                hook.reset_all_counters()
                proj_w: dict[int, Any] | None = None
                if dose["kind"] == "prefill_rho":
                    proj_w = cm.make_proj_weights(
                        hidden_size,
                        layer_indices,
                        pc.LATENT_DIM,
                        float(dose["rho"]),
                        pc.seed_proj_w(exp_family, seed_idx),
                        dev,
                    )

                if family == "opening_two_phase":
                    s1_cfg = arm_cfg["stage1_sampler"]
                    s2_cfg = arm_cfg["stage2_sampler"]
                    all_results, active_ppb = _generate_multi_prompt_two_phase_hf(
                        mod,
                        tok,
                        hook,
                        eval_items,
                        pids_by_idx,
                        stage1_sampler=s1_cfg,
                        stage2_sampler=s2_cfg,
                        k_rollouts=nb.NB_K_ROLLOUTS,
                        prompts_per_batch=active_ppb,
                        exp_family=exp_family,
                        seed_idx=seed_idx,
                        stop_id_set=stop_id_set,
                        pad_id=pad_id,
                        device=dev,
                    )
                    sp_meta: dict[str, Any] = {
                        "continuation": arm_cfg["continuation"],
                        "stage1": s1_cfg,
                        "stage2": s2_cfg,
                        "extra_stop_tokens": list(extra_stops),
                        "total_ut_steps": total_ut_steps,
                        "early_exit_threshold": float(cfg["early_exit_threshold"]),
                    }
                else:
                    sampler_cfg = arm_cfg["sampler"]
                    all_results, active_ppb = _generate_multi_prompt_single_phase_hf(
                        mod,
                        tok,
                        hook,
                        eval_items,
                        pids_by_idx,
                        sampler_cfg=sampler_cfg,
                        k_rollouts=nb.NB_K_ROLLOUTS,
                        prompts_per_batch=active_ppb,
                        exp_family=exp_family,
                        seed_idx=seed_idx,
                        stop_id_set=stop_id_set,
                        pad_id=pad_id,
                        mode=mode,
                        proj_w=proj_w,
                        layer_indices=layer_indices,
                        device=dev,
                    )
                    sp_meta = {
                        **dict(sampler_cfg),
                        "extra_stop_tokens": list(extra_stops),
                        "total_ut_steps": total_ut_steps,
                        "early_exit_threshold": float(cfg["early_exit_threshold"]),
                    }

                rows_out: list[dict[str, Any]] = []
                total_gen_toks = 0
                for it, roll_res in zip(eval_items, all_results):
                    gens: list[str] = []
                    token_lens: list[int] = []
                    non_eos_lens: list[int] = []
                    zero_eos: list[bool] = []
                    finish_reasons: list[str] = []
                    for tids, fin in roll_res:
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

                for row in rows_out:
                    row["contains_think_token"] = a3_think_token_flags(row["generations"], MODEL_KEY)
                think_token_generations = sum(sum(row["contains_think_token"]) for row in rows_out)

                if mode is None:
                    expected_prefill = 0
                    prefill_injected = hook.prefill_tokens_injected
                    realized_kl0 = 0.0
                elif mode in cm.PERTURBATION_MODES:
                    expected_prefill = total_prompt_tokens * nb.NB_K_ROLLOUTS * len(layer_indices)
                    prefill_injected = hook.prefill_tokens_injected
                    dt_key = nb.dose_transfer_key(mode, str(arm_cfg["rho_key"]))
                    if dt_key not in measurements:
                        raise RuntimeError(f"Missing A3 dose_transfer measurement for {dt_key!r}")
                    realized_kl0 = float(measurements[dt_key]["mean_kl0"])
                else:
                    raise ValueError(f"Unsupported mode {mode!r} in Stage C arm {arm_name!r}")

                if hook.decode_tokens_injected != 0 or hook.n_decode_firings != 0:
                    raise RuntimeError(
                        f"Decode hook leakage on {run_name}: tokens={hook.decode_tokens_injected}, firings={hook.n_decode_firings}"
                    )
                if hook.n_non_ut0_firings != 0:
                    raise RuntimeError(f"Non-ut0 hook firing on {run_name}: {hook.n_non_ut0_firings}")
                if prefill_injected != expected_prefill:
                    raise RuntimeError(
                        f"Prefill token conservation failed on {run_name}: injected={prefill_injected} expected={expected_prefill}"
                    )

                meta = build_and_validate_a3_run_meta(
                    stage="stage_c",
                    arm_name=arm_name,
                    model_id=model_id,
                    model_revision=model_rev,
                    benchmark="noveltybench",
                    prompt_ids=prompt_ids,
                    exp_family=exp_family,
                    seed_idx=seed_idx,
                    dtype=str(cfg["dtype"]),
                    enforce_eager=True,
                    cudagraph_mode=None,
                    layer_indices=layer_indices,
                    sampling_params=sp_meta,
                    prefill_tokens_injected=prefill_injected,
                    expected_prefill_tokens=expected_prefill,
                    decode_tokens_injected=hook.decode_tokens_injected,
                    calibration_dose=dose,
                    realized_kl0=realized_kl0,
                    extra={
                        "arm": arm_name,
                        "run": run_name,
                        "batch": "C",
                        "role": cfg["role"],
                        "think_token_generations": think_token_generations,
                        "model_key": MODEL_KEY,
                        "split_key": "confirmatory_eval",
                        "k_rollouts": nb.NB_K_ROLLOUTS,
                        "prompts_per_batch": active_ppb,
                        "gen_backend": cfg["gen_backend"],
                        "n_prefill_firings": hook.n_prefill_firings,
                        "n_non_ut0_calls": hook.n_non_ut0_calls,
                        "n_decode_calls": hook.n_decode_calls,
                        "total_gen_tokens": total_gen_toks,
                        "elapsed_s": round(time.monotonic() - t0, 2),
                    },
                    out_path=None,
                )
                cm.write_jsonl_gz_atomic(gen_dir / f"{run_name}.jsonl.gz", rows_out)
                cm.write_json_atomic(gen_dir / f"{run_name}.meta.json", meta)
                print(
                    f"a3_stage_c_gen model={MODEL_KEY} run={run_name} toks={total_gen_toks} "
                    f"prefill_toks={prefill_injected} think_gens={think_token_generations} ppb={active_ppb}",
                    flush=True,
                )
                proj_w = None
                _clear_cuda_cache()
    finally:
        cal.release_hf_model(mod, tok)


def run_a3_stage_c_score(args: argparse.Namespace) -> None:
    require_a3_stage_c_lock(MODEL_KEY)
    assert_a3_scorer_stack()
    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid sharding: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    out_dir = Path(args.out_dir)
    gen_dir = out_dir / "generations"
    part_dir = out_dir / "partitions"
    score_dir = out_dir / "scores"
    ckpt_path = out_dir / ".skywork_ckpt.jsonl"

    runs = nb.build_nb_run_schedule("stage_c", shard_idx=args.shard_idx, num_shards=args.num_shards)
    run_slice = str(getattr(args, "run_slice", "") or "").strip()
    if run_slice:
        parts = run_slice.split(":")
        if len(parts) != 2:
            raise ValueError(f"Invalid --run-slice {run_slice!r}; expected START:END")
        s_idx = int(parts[0]) if parts[0] else 0
        e_idx = int(parts[1]) if parts[1] else len(runs)
        runs = runs[s_idx:e_idx]
    sp = pc.DISJOINT_SPLITS["confirmatory_eval"]
    prompt_ids = [f"{sp['split']}-{orig_idx}" for orig_idx in range(int(sp["start"]), int(sp["end"]))]
    model_id = str(pca3.A3_MODELS[MODEL_KEY]["model_id"])

    run_files: list[tuple[str, Path]] = []
    for entry in runs:
        gpath = gen_dir / f"{entry['run']}.jsonl.gz"
        mpath = gen_dir / f"{entry['run']}.meta.json"
        if _is_valid_completed_a3_run(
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
        print(f"a3_stage_c_score_noop model={MODEL_KEY} reason=no_generation_files", flush=True)
        return

    do_partition = args.phase in ("partition", "all")
    do_reward = args.phase in ("reward", "all")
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
            max_pairs=int(args.max_pairs),
        )


def run_a3_klt(args: argparse.Namespace) -> None:
    require_a3_klt_lock(MODEL_KEY)
    if args.num_shards < 1 or not (0 <= args.shard_idx < args.num_shards):
        raise ValueError(f"Invalid sharding: shard_idx={args.shard_idx}, num_shards={args.num_shards}")

    klt_dir = Path(args.out_dir) / "klt"
    klt_dir.mkdir(parents=True, exist_ok=True)
    probe_items = nb.load_wildchat_slice("klt_probe")
    prompt_ids = [it["id"] for it in probe_items]
    exp_family = pca3.A3_EXP_FAMILIES["klt"]
    horizon_t = pc.KLT_HORIZON_T
    cont_cfg = pc.KLT_GREEDY_CONTINUATION
    cfg = _get_a3_model_cfg(MODEL_KEY)
    model_id = str(cfg["model_id"])
    layer_indices = tuple(int(i) for i in cfg["layer_indices"])
    total_ut_steps = int(cfg["total_ut_steps"])

    schedule: list[dict[str, Any]] = []
    for arm_name in pca3.A3_KLT_ARMS:
        arm_cfg = pca3.lookup_a3_arm("klt", arm_name)
        for seed_idx in range(int(arm_cfg["n_seeds"])):
            schedule.append({"arm": arm_name, "seed_idx": seed_idx, "arm_cfg": arm_cfg})
    schedule = [e for idx, e in enumerate(schedule) if idx % args.num_shards == args.shard_idx]

    pending: list[dict[str, Any]] = []
    for entry in schedule:
        arm_name = entry["arm"]
        seed_idx = int(entry["seed_idx"])
        out_gz = klt_dir / f"{MODEL_KEY}_{arm_name}_s{seed_idx}.jsonl.gz"
        out_meta = klt_dir / f"{MODEL_KEY}_{arm_name}_s{seed_idx}.meta.json"
        if _is_valid_completed_a3_run(
            out_gz,
            out_meta,
            expected_rows=len(probe_items),
            stage="klt",
            arm_name=arm_name,
            model_id=model_id,
            prompt_ids=prompt_ids,
        ):
            continue
        pending.append(entry)

    if not pending:
        print(f"a3_klt_complete total_scheduled={len(schedule)} pending=0", flush=True)
        return

    import torch
    import torch.nn.functional as F

    mod, tok, model_rev = load_a3_hf_model_and_tokenizer(MODEL_KEY)
    try:
        assert_a3_thinking_disabled_in_template(tok, MODEL_KEY)
        dev = next(mod.parameters()).device
        _, embed_tok = cm.get_hf_layers_and_embed(mod)
        hidden_size = int(embed_tok.weight.shape[1])
        _assert_expected_hidden_size(hidden_size, MODEL_KEY)

        probe_pids = [render_a3_prompt_ids(tok, it["prompt"], MODEL_KEY) for it in probe_items]
        cont_cache_path = klt_dir / f"{MODEL_KEY}_continuations.json"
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
                            f"Cached continuation length {len(cont_ids)} != {horizon_t} for {MODEL_KEY}"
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
                            f"Expected continuation length {horizon_t}, got {len(cont_ids)} for {MODEL_KEY} {it['id']}"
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
            first_turn_texts = [_strip_after_turn_end(t, MODEL_KEY)[0] for t in decoded_conts]
            assert_a3_no_think_tokens(first_turn_texts, MODEL_KEY)
            post_turn_rollover_think = sum(
                1
                for full_t, first_t in zip(decoded_conts, first_turn_texts)
                if full_t != first_t and a3_think_token_flags([full_t[len(first_t) :]], MODEL_KEY)[0]
            )
            cm.write_json_atomic(
                cont_cache_path,
                {
                    "model_key": MODEL_KEY,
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
            first_turn_texts = [_strip_after_turn_end(t, MODEL_KEY)[0] for t in decoded_conts]
            assert_a3_no_think_tokens(first_turn_texts, MODEL_KEY)

        clean_tf_lps: list[Any] = []
        with torch.inference_mode():
            for p_len, seq in full_seqs:
                t_idxs = [p_len - 1 + t for t in range(horizon_t)]
                lg = mod(input_ids=torch.tensor([seq], dtype=torch.long, device=dev), use_cache=False).logits[
                    0, t_idxs, :
                ].float()
                clean_tf_lps.append(F.log_softmax(lg, dim=-1).cpu())

        has_rsp = any(e["arm_cfg"]["mode"] == "rsp" for e in pending)
        rsp_splits = [split_a3_for_suffix_rsp(pids, tok, MODEL_KEY) for pids in probe_pids] if has_rsp else []
        pad_id = int(tok.pad_token_id) if tok.pad_token_id is not None else int(tok.eos_token_id or 0)
        total_prompt_tokens = sum(p_len for p_len, _ in full_seqs)

        for entry in pending:
            t_seed = time.monotonic()
            arm_name = entry["arm"]
            seed_idx = int(entry["seed_idx"])
            arm_cfg = pca3.lookup_a3_arm("klt", arm_name)
            mode = arm_cfg["mode"]
            k_rollouts = int(arm_cfg["k_rollouts"])
            dose = resolve_a3_calibrated_dose(MODEL_KEY, arm_cfg)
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
                with Loop0PrefillHook(mod, layer_indices, total_ut_steps=total_ut_steps) as hook:
                    with torch.inference_mode():
                        for i, (it, (p_len, seq)) in enumerate(zip(probe_items, full_seqs)):
                            rng_z = np.random.default_rng(pc.seed_z_vec(exp_family, "voronoi", it["idx"], seed_idx))
                            z_mat = cm.sample_mode_z("voronoi", k_rollouts, pc.LATENT_DIM, rng_z)
                            t_idxs = [p_len - 1 + t for t in range(horizon_t)]
                            lp_0 = clean_tf_lps[i].to(dev)
                            p_0 = lp_0.exp()
                            roll_kls: list[list[float]] = []
                            sub_bs = 4
                            for start in range(0, k_rollouts, sub_bs):
                                end = min(k_rollouts, start + sub_bs)
                                b_len = end - start
                                zt = torch.from_numpy(z_mat[start:end]).to(device=dev, dtype=torch.float32)
                                deltas = {l_idx: zt @ proj_w[l_idx].T for l_idx in layer_indices}
                                hook.set_deltas(deltas, prompt_len_override=p_len)
                                inp = torch.tensor([seq] * b_len, dtype=torch.long, device=dev)
                                lg = mod(input_ids=inp, use_cache=False).logits[:, t_idxs, :].float()
                                hook.assert_batch_invariants(
                                    expect_active=True,
                                    expected_prefill_tokens=b_len * p_len * len(layer_indices),
                                )
                                lp_z = F.log_softmax(lg, dim=-1)
                                kl_mat = (p_0[None, :, :] * (lp_0[None, :, :] - lp_z)).sum(dim=-1)
                                roll_kls.extend(kl_mat.cpu().tolist())
                            hook.clear_deltas()
                            kl_mean = np.mean(np.asarray(roll_kls, dtype=np.float64), axis=0).tolist()
                            rows_out.append(
                                {
                                    "idx": it["idx"],
                                    "id": it["id"],
                                    "model_key": MODEL_KEY,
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
                    expected_prefill = total_prompt_tokens * k_rollouts * len(layer_indices)
                    prefill_injected = hook.prefill_tokens_injected
                    decode_injected = hook.decode_tokens_injected
            elif mode == "rsp":
                rlen = int(dose["L"])
                alpha = float(dose["alpha"])
                stats = resolve_a3_rsp_embed_stats(MODEL_KEY, arm_cfg)
                if stats is None:
                    stats = cal.get_embed_stats(embed_tok)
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
                                    "model_key": MODEL_KEY,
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
                raise ValueError(f"Unsupported A3 klt mode {mode!r}")

            if prefill_injected != expected_prefill or decode_injected != 0:
                raise RuntimeError(
                    f"A3 KL(t) token conservation failed for {MODEL_KEY} {arm_name} s{seed_idx}: "
                    f"prefill={prefill_injected}/{expected_prefill} decode={decode_injected}"
                )

            realized_kl0 = float(np.mean([r["kl_t"][0] for r in rows_out]))
            out_gz = klt_dir / f"{MODEL_KEY}_{arm_name}_s{seed_idx}.jsonl.gz"
            out_meta = klt_dir / f"{MODEL_KEY}_{arm_name}_s{seed_idx}.meta.json"
            meta = build_and_validate_a3_run_meta(
                stage="klt",
                arm_name=arm_name,
                model_id=model_id,
                model_revision=model_rev,
                benchmark="noveltybench",
                prompt_ids=prompt_ids,
                exp_family=exp_family,
                seed_idx=seed_idx,
                dtype=str(cfg["dtype"]),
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
                    "model_key": MODEL_KEY,
                    "arm": arm_name,
                    "role": cfg["role"],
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
                f"a3_klt_done model={MODEL_KEY} arm={arm_name} seed={seed_idx} "
                f"kl0={realized_kl0:.5f} kl64={float(np.mean([r['kl_t'][64] for r in rows_out])):.5f}",
                flush=True,
            )
    finally:
        cal.release_hf_model(mod, tok)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Amendment A3 runner for ByteDance/Ouro-2.6B-Thinking looped dense control."
    )
    parser.add_argument(
        "--stage",
        required=True,
        choices=["cal", "stage_c_gen", "stage_c_score", "klt"],
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument(
        "--phase",
        type=str,
        default="all",
        choices=["partition", "reward", "all"],
    )
    parser.add_argument(
        "--engine",
        type=str,
        default="hf",
        choices=["hf", "vllm"],
    )
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--run-slice", type=str, default="")
    parser.add_argument("--batch-size", type=int, default=DEFAULT_GEN_BATCH_SIZE)
    parser.add_argument("--prompts-per-batch", type=int, default=DEFAULT_PROMPTS_PER_BATCH)
    parser.add_argument("--max-pairs", type=int, default=0)
    parser.add_argument("--force", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.stage == "cal":
        run_a3_calibrate(args)
        return 0
    if args.stage == "stage_c_gen":
        run_a3_stage_c_gen(args)
        return 0
    if args.stage == "stage_c_score":
        run_a3_stage_c_score(args)
        return 0
    if args.stage == "klt":
        run_a3_klt(args)
        return 0
    raise ValueError(f"Unsupported stage: {args.stage!r}")


if __name__ == "__main__":
    sys.exit(main())
