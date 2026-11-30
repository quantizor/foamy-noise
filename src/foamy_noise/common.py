from __future__ import annotations

import gc
import gzip
import hashlib
import json
import math
import os
import sys
import time
import zlib
from pathlib import Path
from typing import Any

import numpy as np

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_LOGGING_LEVEL", "WARNING")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("HF_HUB_DISABLE_IMPLICIT_TOKEN", "1")

try:
    from foamy_noise import protocol_config as pc
except ModuleNotFoundError:
    _parents = Path(__file__).resolve().parents
    if len(_parents) > 3:
        _repo_root = str(_parents[3])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
    try:
        from foamy_noise import protocol_config as pc
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import protocol_config as pc

DEBERTA_TOKENIZER_ID = "microsoft/deberta-v3-large"
DEBERTA_MODEL_ID = "yimingzhang/deberta-v3-large-generation-similarity"
SKYWORK_REWARD_MODEL_ID = "Skywork/Skywork-Reward-Gemma-2-27B-v0.2"
SKYWORK_MAX_LENGTH = 4096
SKYWORK_BACKENDS = ("eager", "sdpa", "vllm")
PERTURBATION_MODES = ("gaussian", "sphere", "voronoi")
THINK_TOKENS = ("<think>", "</think>")
RSP_PROBE_SENTINELS = ("alpha_probe_one", "zebra_probe_two")


def sample_voronoi_simplex_np(k: int, d: int, rng: np.random.Generator) -> np.ndarray:
    if k < 1:
        raise ValueError(f"sample_voronoi_simplex_np requires k >= 1, got k={k}")
    radius = math.sqrt(float(d))
    if k == 1:
        v = rng.standard_normal((1, d)).astype(np.float64)
        return (v / max(float(np.linalg.norm(v)), 1e-12) * radius).astype(np.float32)
    if k - 1 > d:
        raise ValueError(f"Simplex requires k - 1 <= d, got k={k}, d={d}")

    centered = np.eye(k, dtype=np.float64) - (1.0 / k)
    u, s, _ = np.linalg.svd(centered, full_matrices=False)
    simplex = u[:, : k - 1] * s[: k - 1]
    simplex /= np.maximum(np.linalg.norm(simplex, axis=1, keepdims=True), 1e-12)

    g = rng.standard_normal((d, k - 1)).astype(np.float64)
    q, r = np.linalg.qr(g, mode="reduced")
    signs = np.sign(np.diag(r))
    signs[signs == 0.0] = 1.0
    q *= signs[None, :]
    return ((simplex @ q.T) * radius).astype(np.float32)


def sample_sphere_iid_np(k: int, d: int, rng: np.random.Generator) -> np.ndarray:
    if k < 1:
        raise ValueError(f"sample_sphere_iid_np requires k >= 1, got k={k}")
    g = rng.standard_normal((k, d)).astype(np.float64)
    g /= np.maximum(np.linalg.norm(g, axis=1, keepdims=True), 1e-12)
    return (g * math.sqrt(float(d))).astype(np.float32)


def sample_mode_z(
    mode: str,
    k: int,
    d: int,
    rng: np.random.Generator,
    anchored: bool = False,
) -> np.ndarray:
    if mode not in PERTURBATION_MODES:
        raise ValueError(f"Unknown mode {mode!r}; expected one of {PERTURBATION_MODES}")
    if k < 1:
        raise ValueError(f"sample_mode_z requires k >= 1, got k={k}")
    if anchored:
        anchor = np.zeros((1, d), dtype=np.float32)
        if k == 1:
            return anchor
        rest = sample_mode_z(mode, k - 1, d, rng, anchored=False)
        return np.concatenate([anchor, rest], axis=0)
    if mode == "gaussian":
        return rng.standard_normal((k, d)).astype(np.float32)
    if mode == "sphere":
        return sample_sphere_iid_np(k, d, rng)
    return sample_voronoi_simplex_np(k, d, rng)


def make_proj_weights(
    hidden_size: int,
    layer_indices: tuple[int, ...],
    latent_dim: int,
    target_fro: float,
    seed: int,
    device: Any,
) -> dict[int, Any]:
    import torch

    rng = np.random.default_rng(seed)
    out: dict[int, Any] = {}
    for idx in layer_indices:
        raw = rng.standard_normal((hidden_size, latent_dim)).astype(np.float32)
        raw /= max(float(np.linalg.norm(raw)), 1e-8)
        out[int(idx)] = torch.from_numpy(raw * float(target_fro)).to(device=device, dtype=torch.float32)
    return out


def _extract_layers_and_embed(candidate: Any) -> tuple[Any, Any] | None:
    if candidate is None:
        return None
    layers = getattr(candidate, "layers", None)
    if layers is None:
        return None
    embed = getattr(candidate, "embed_tokens", None)
    if embed is None:
        embed = getattr(candidate, "embeddings", None)
    if embed is None:
        return None
    return layers, embed


def get_hf_layers_and_embed(model: Any) -> tuple[Any, Any]:
    candidates: list[Any] = []
    inner_model = getattr(model, "model", None)
    if inner_model is not None:
        inner_lm = getattr(inner_model, "language_model", None)
        if inner_lm is not None:
            candidates.append(getattr(inner_lm, "model", None))
            candidates.append(inner_lm)
        candidates.append(inner_model)
    outer_lm = getattr(model, "language_model", None)
    if outer_lm is not None:
        candidates.append(getattr(outer_lm, "model", None))
        candidates.append(outer_lm)
    candidates.append(getattr(model, "backbone", None))
    candidates.append(model)

    for cand in candidates:
        found = _extract_layers_and_embed(cand)
        if found is not None:
            return found
    raise AttributeError(
        f"Cannot locate (layers, embed_tokens|embeddings) on HF model of type {type(model).__name__}"
    )


def get_vllm_layers_and_embed(model_runner: Any) -> tuple[Any, Any]:
    m = getattr(model_runner, "model", None)
    if m is None:
        raise AttributeError(f"vLLM model_runner of type {type(model_runner).__name__} has no .model attribute")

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
        found = _extract_layers_and_embed(cand)
        if found is not None:
            return found
    raise AttributeError(
        f"Cannot locate (layers, embed_tokens|embeddings) on vLLM model of type {type(m).__name__}"
    )


def get_hf_model_revision(model_id: str, model_obj: Any = None) -> str:
    if model_obj is not None:
        cfg = getattr(model_obj, "config", None)
        commit = getattr(cfg, "_commit_hash", None)
        if isinstance(commit, str) and commit.strip():
            return commit.strip()

    try:
        from huggingface_hub import constants as hf_constants
        from huggingface_hub import try_to_load_from_cache

        cached = try_to_load_from_cache(model_id, "config.json")
        if isinstance(cached, str):
            parts = Path(cached).parts
            if "snapshots" in parts:
                snap_idx = parts.index("snapshots")
                if snap_idx + 1 < len(parts):
                    return parts[snap_idx + 1]

        ref_path = Path(hf_constants.HF_HUB_CACHE) / f"models--{model_id.replace('/', '--')}" / "refs" / "main"
        if ref_path.is_file():
            rev = ref_path.read_text(encoding="utf-8").strip()
            if rev:
                return rev
    except Exception:
        pass
    return "unknown"


def render_prompt_ids(tokenizer: Any, prompt: str, model_key: str) -> list[int]:
    if model_key not in pc.MODELS:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(pc.MODELS)}")
    cfg = pc.MODELS[model_key]
    td = cfg["thinking_disable"]
    kind = td["kind"]

    if kind == "chat_template_kwarg":
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
            **{td["kwarg"]: td["value"]},
        )
        return list(tokenizer.encode(text, add_special_tokens=False))

    if kind == "system_prompt":
        messages = [
            {"role": "system", "content": td["content"]},
            {"role": "user", "content": prompt},
        ]
        text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
        return list(tokenizer.encode(text, add_special_tokens=False))

    if kind == "none":
        is_base_ssm = cfg.get("role") == "klt_probe_only" and cfg.get("architecture") == "pure_ssm_base"
        if is_base_ssm:
            text = f"User: {prompt}\nAssistant:"
            return list(tokenizer.encode(text, add_special_tokens=True))
        text = tokenizer.apply_chat_template(
            [{"role": "user", "content": prompt}],
            tokenize=False,
            add_generation_prompt=True,
        )
        return list(tokenizer.encode(text, add_special_tokens=False))

    raise ValueError(f"Unsupported thinking_disable kind {kind!r} for model {model_key!r}")


def _find_last_subsequence(haystack: list[int], needle: list[int]) -> int:
    m = len(needle)
    if m == 0 or m > len(haystack):
        return -1
    for i in range(len(haystack) - m, -1, -1):
        if haystack[i : i + m] == needle:
            return i
    return -1


def split_for_suffix_rsp(
    prompt_ids: list[int],
    tokenizer: Any,
    model_key: str,
) -> tuple[list[int], list[int]]:
    if model_key not in pc.MODELS:
        raise ValueError(f"Unknown model_key {model_key!r}; expected one of {sorted(pc.MODELS)}")
    delim = pc.MODELS[model_key].get("rsp_delimiter")
    if delim is None:
        raise ValueError(f"Model {model_key!r} has no rsp_delimiter configured")
    kind = delim["kind"]

    if kind == "token":
        token_str = delim["token"]
        tok_id = tokenizer.convert_tokens_to_ids(token_str)
        if not isinstance(tok_id, int) or tok_id < 0:
            raise ValueError(f"Tokenizer returned invalid id {tok_id!r} for delimiter token {token_str!r}")
        for i in range(len(prompt_ids) - 1, -1, -1):
            if prompt_ids[i] == tok_id:
                return prompt_ids[:i], prompt_ids[i:]
        raise ValueError(f"RSP delimiter token {token_str!r} (id={tok_id}) not found in prompt_ids for {model_key!r}")

    if kind == "substring_before":
        marker = delim["marker"]
        decoded = tokenizer.decode(prompt_ids, skip_special_tokens=False)
        pos = decoded.rfind(marker)
        if pos != -1:
            prefix_ids = list(tokenizer.encode(decoded[:pos], add_special_tokens=False))
            suffix_ids = list(tokenizer.encode(decoded[pos:], add_special_tokens=False))
            if prefix_ids + suffix_ids == prompt_ids:
                return prefix_ids, suffix_ids
            if len(prefix_ids) < len(prompt_ids) and prompt_ids[: len(prefix_ids)] == prefix_ids:
                tail_text = tokenizer.decode(prompt_ids[len(prefix_ids) :], skip_special_tokens=False)
                if tail_text.startswith(marker):
                    return prompt_ids[: len(prefix_ids)], prompt_ids[len(prefix_ids) :]
        marker_ids = list(tokenizer.encode(marker, add_special_tokens=False))
        idx = _find_last_subsequence(prompt_ids, marker_ids)
        if idx != -1:
            return prompt_ids[:idx], prompt_ids[idx:]
        raise ValueError(f"RSP marker {marker!r} could not be located in prompt_ids for {model_key!r}")

    if kind == "chat_template_turn_end":
        s1, s2 = RSP_PROBE_SENTINELS
        ids1 = render_prompt_ids(tokenizer, s1, model_key)
        ids2 = render_prompt_ids(tokenizer, s2, model_key)
        common_tail = 0
        limit = min(len(ids1), len(ids2))
        while common_tail < limit and ids1[-1 - common_tail] == ids2[-1 - common_tail]:
            common_tail += 1
        if common_tail > 0:
            turn_end_ids = ids1[-common_tail:]
            if len(prompt_ids) >= common_tail and prompt_ids[-common_tail:] == turn_end_ids:
                return prompt_ids[:-common_tail], prompt_ids[-common_tail:]
            idx = _find_last_subsequence(prompt_ids, turn_end_ids)
            if idx != -1:
                return prompt_ids[:idx], prompt_ids[idx:]

        tmpl_text = tokenizer.apply_chat_template(
            [{"role": "user", "content": s1}],
            tokenize=False,
            add_generation_prompt=True,
        )
        if s1 in tmpl_text:
            suffix_text = tmpl_text.split(s1, 1)[1]
            decoded = tokenizer.decode(prompt_ids, skip_special_tokens=False)
            pos = decoded.rfind(suffix_text)
            if pos != -1:
                prefix_ids = list(tokenizer.encode(decoded[:pos], add_special_tokens=False))
                if len(prefix_ids) < len(prompt_ids) and prompt_ids[: len(prefix_ids)] == prefix_ids:
                    return prompt_ids[: len(prefix_ids)], prompt_ids[len(prefix_ids) :]
            stripped_suffix = suffix_text.lstrip("\n")
            if stripped_suffix:
                stripped_ids = list(tokenizer.encode(stripped_suffix, add_special_tokens=False))
                idx = _find_last_subsequence(prompt_ids, stripped_ids)
                if idx != -1:
                    return prompt_ids[:idx], prompt_ids[idx:]
        raise ValueError(f"Could not locate chat-template turn-end token sequence for {model_key!r}")

    raise ValueError(f"Unsupported rsp_delimiter kind {kind!r} for model {model_key!r}")


class VLLMPrefillInjector:
    def __init__(
        self,
        llm: Any = None,
        layer_indices: tuple[int, ...] = (),
        latent_dim: int = pc.LATENT_DIM,
        *,
        model_runner: Any = None,
    ) -> None:
        if not layer_indices:
            raise ValueError("VLLMPrefillInjector requires non-empty layer_indices")
        if model_runner is not None:
            self.mr = model_runner
        elif llm is not None:
            ec = llm.llm_engine.engine_core.engine_core
            self.mr = ec.model_executor.driver_worker.worker.model_runner
        else:
            raise ValueError("VLLMPrefillInjector requires either llm or model_runner")

        self.layers, self.embed_tokens = get_vllm_layers_and_embed(self.mr)
        self.layer_indices = tuple(int(i) for i in layer_indices)
        self.latent_dim = int(latent_dim)
        p0 = next(self.layers[self.layer_indices[0]].parameters())
        self.device = p0.device
        self.dtype = p0.dtype
        self.hidden_size = int(self.mr.model_config.get_hidden_size())

        self.proj_weights: dict[int, Any] = {}
        self._deltas: dict[int, dict[str, Any]] = {i: {} for i in self.layer_indices}
        self._rsp: dict[str, tuple[int, Any]] = {}
        self._active_spans: list[tuple[int, int, str]] = []
        self._active_rsp: list[tuple[int, int, int, int, str]] = []
        self._expected_batch_tokens = 0
        self._is_prefill_step = False

        self.prefill_tokens_injected = 0
        self.rsp_tokens_injected = 0
        self.decode_tokens_injected = 0
        self.inject_events = 0
        self.rsp_events = 0
        self.decode_steps = 0

        self._orig_gather = self.mr.gather_batch_req_state
        self._orig_execute = self.mr.execute_model
        self.mr.gather_batch_req_state = self._wrapped_gather
        self.mr.execute_model = self._wrapped_execute
        self._handles = [self.embed_tokens.register_forward_hook(self._embed_hook)]
        self._handles.extend(self.layers[i].register_forward_hook(self._make_hook(i)) for i in self.layer_indices)

    def set_projection(self, target_fro: float, seed: int) -> None:
        self.proj_weights = make_proj_weights(
            self.hidden_size,
            self.layer_indices,
            self.latent_dim,
            target_fro,
            seed,
            self.device,
        )

    def register_z(self, req_id: str, z_vec: np.ndarray | None) -> None:
        if z_vec is None:
            for idx in self.layer_indices:
                self._deltas[idx].pop(req_id, None)
            return
        if not self.proj_weights:
            raise RuntimeError("set_projection must be called before register_z with a non-None z_vec")
        import torch

        arr = np.asarray(z_vec, dtype=np.float32).reshape(-1)
        if arr.shape[0] != self.latent_dim:
            raise ValueError(f"Expected z_vec of length {self.latent_dim}, got shape {arr.shape}")
        zt = torch.from_numpy(arr).to(device=self.device)
        for idx in self.layer_indices:
            self._deltas[idx][req_id] = (zt @ self.proj_weights[idx].T).to(dtype=self.dtype)

    def register_rsp(self, req_id: str, rsp_start: int, rsp_np: np.ndarray) -> None:
        import torch

        arr = np.asarray(rsp_np, dtype=np.float32)
        self._rsp[req_id] = (
            int(rsp_start),
            torch.from_numpy(arr).to(device=self.device, dtype=self.dtype),
        )

    def clear(self) -> None:
        for idx in self.layer_indices:
            self._deltas[idx].clear()
        self._rsp.clear()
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

    def _wrapped_gather(self, scheduler_output: Any, dummy_run: bool):
        st, utc = self._orig_gather(scheduler_output, dummy_run)
        self._active_spans = []
        self._active_rsp = []
        self._expected_batch_tokens = 0
        self._is_prefill_step = False
        if dummy_run or st is None:
            return st, utc
        if st.has_prefill:
            self._is_prefill_step = True
            off = 0
            spans: list[tuple[int, int, str]] = []
            rsp_spans: list[tuple[int, int, int, int, str]] = []
            fmap = self._deltas[self.layer_indices[0]]
            for i, rid in enumerate(st.req_ids):
                nt = int(st.num_scheduled_tokens[i])
                if bool(st.is_prefilling_np[i]):
                    p_len = int(st.prefill_len_np[i])
                    p_comp = int(st.num_computed_prefill_tokens_np[i])
                    npf = min(nt, max(0, p_len - p_comp))
                    if npf > 0:
                        if rid in fmap:
                            spans.append((off, off + npf, rid))
                        if rid in self._rsp:
                            r_start, r_tensor = self._rsp[rid]
                            slo = max(p_comp, r_start)
                            shi = min(p_comp + npf, r_start + int(r_tensor.shape[0]))
                            if shi > slo:
                                rsp_spans.append(
                                    (off + slo - p_comp, off + shi - p_comp, slo - r_start, shi - r_start, rid)
                                )
                off += nt
            self._active_spans = spans
            self._active_rsp = rsp_spans
            self._expected_batch_tokens = off
            if (spans or rsp_spans) and getattr(st, "decode_graph_eligible", False):
                if hasattr(st, "_replace"):
                    st = st._replace(decode_graph_eligible=False)
                else:
                    st.decode_graph_eligible = False
                utc = None
        else:
            self.decode_steps += 1
        return st, utc

    def _wrapped_execute(self, *args: Any, **kwargs: Any):
        try:
            return self._orig_execute(*args, **kwargs)
        finally:
            self._active_spans = []
            self._active_rsp = []
            self._expected_batch_tokens = 0
            self._is_prefill_step = False

    def _token_view_checked(self, hs: Any) -> Any:
        if not hs.is_contiguous():
            raise RuntimeError(
                f"Hook hidden_states tensor must be contiguous for in-place injection; got shape={tuple(hs.shape)} stride={hs.stride()}"
            )
        flat = hs.view(-1, hs.shape[-1])
        if flat.data_ptr() != hs.data_ptr():
            raise RuntimeError("Hook hidden_states view does not alias original tensor storage")
        if int(flat.shape[0]) != int(self._expected_batch_tokens):
            raise RuntimeError(
                f"Hook hidden_states token count mismatch: flat.shape[0]={int(flat.shape[0])} "
                f"!= expected_batch_tokens={int(self._expected_batch_tokens)} (raw shape={tuple(hs.shape)})"
            )
        return flat

    def _embed_hook(self, _module: Any, _inputs: Any, output: Any) -> Any:
        if not self._active_rsp:
            return output
        raw_hs = output[0] if isinstance(output, tuple) else output
        flat = self._token_view_checked(raw_hs)
        for olo, ohi, elo, ehi, rid in self._active_rsp:
            entry = self._rsp.get(rid)
            if entry is not None:
                target = flat[olo:ohi]
                expected_n = ohi - olo
                realized_n = int(target.shape[0])
                if realized_n != expected_n:
                    raise RuntimeError(
                        f"RSP slice length mismatch for {rid}: realized={realized_n} != expected={expected_n}"
                    )
                target.copy_(entry[1][elo:ehi])
                self.rsp_tokens_injected += realized_n
                self.rsp_events += 1
        return output

    def _make_hook(self, l_idx: int):
        def _hook(_module: Any, _inputs: Any, output: Any) -> Any:
            if not self._active_spans:
                return output
            raw_hs = output[0] if isinstance(output, tuple) else output
            flat = self._token_view_checked(raw_hs)
            lmap = self._deltas[l_idx]
            for lo, hi, rid in self._active_spans:
                delta = lmap.get(rid)
                if delta is not None:
                    target = flat[lo:hi]
                    expected_n = hi - lo
                    realized_n = int(target.shape[0])
                    if realized_n != expected_n:
                        raise RuntimeError(
                            f"Residual slice length mismatch for {rid} at layer {l_idx}: realized={realized_n} != expected={expected_n}"
                        )
                    target.add_(delta)
                    if self._is_prefill_step:
                        self.prefill_tokens_injected += realized_n
                    else:
                        self.decode_tokens_injected += realized_n
                    self.inject_events += 1
            return output

        return _hook

    def close(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self.mr.gather_batch_req_state = self._orig_gather
        self.mr.execute_model = self._orig_execute
        self.clear()


def run_vllm_batch(
    llm: Any,
    reqs: list[tuple[str, list[int], Any, np.ndarray | None, tuple[int, np.ndarray] | None]],
    inj: VLLMPrefillInjector,
) -> dict[str, Any]:
    from vllm.inputs import TokensPrompt
    from vllm.sampling_params import RequestOutputKind

    eng = llm.llm_engine
    internal_to_logical: dict[str, str] = {}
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
    return finished


def assert_no_think_tokens(texts: list[str]) -> None:
    for idx, text in enumerate(texts):
        if any(tok in text for tok in THINK_TOKENS):
            snippet = text[:160].replace("\n", "\\n")
            raise ValueError(f"Unexpected thinking token in generation index {idx}: {snippet!r}")


def think_token_flags(texts: list[str]) -> list[bool]:
    return [any(tok in text for tok in THINK_TOKENS) for text in texts]


QWEN_DISABLED_THINKING_SUFFIX = "<think>\n\n</think>\n\n"


def assert_thinking_disabled_in_template(tokenizer: Any, model_key: str) -> None:
    td = pc.MODELS[model_key]["thinking_disable"]
    if td["kind"] != "chat_template_kwarg" or td["kwarg"] != "enable_thinking":
        return
    text = tokenizer.decode(render_prompt_ids(tokenizer, "Say hello.", model_key))
    if not text.endswith(QWEN_DISABLED_THINKING_SUFFIX):
        tail = text[-80:].replace("\n", "\\n")
        raise ValueError(
            f"Chat template for {model_key} does not end with the disabled-thinking block; "
            f"rendered prompt tail: {tail!r}. Check enable_thinking=False in protocol_config.MODELS."
        )


def _tmp_path_for(path: Path) -> Path:
    return path.with_name(f".{path.name}.{os.getpid()}.tmp")


def write_json_atomic(path: Path, obj: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(path)
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            json.dump(obj, fh, indent=2, ensure_ascii=False)
            fh.write("\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def write_jsonl_gz_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(path)
    try:
        with tmp.open("wb") as raw_fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh) as gz_fh:
                for row in rows:
                    line = json.dumps(row, ensure_ascii=False) + "\n"
                    gz_fh.write(line.encode("utf-8"))
            raw_fh.flush()
            os.fsync(raw_fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def write_jsonl_atomic(path: Path, rows: list[dict[str, Any]]) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _tmp_path_for(path)
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            for row in rows:
                fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        if tmp.exists():
            tmp.unlink()
        raise


def read_jsonl_any(path: Path) -> list[dict[str, Any]]:
    path = Path(path)
    opener = gzip.open if path.name.endswith(".gz") else open
    rows: list[dict[str, Any]] = []
    with opener(path, "rt", encoding="utf-8") as fh:
        for line in fh:
            stripped = line.strip()
            if stripped:
                rows.append(json.loads(stripped))
    return rows


def is_complete_jsonl_any(path: Path, expected_rows: int) -> bool:
    path = Path(path)
    if not path.is_file():
        return False
    try:
        rows = read_jsonl_any(path)
    except (OSError, EOFError, zlib.error, ValueError):
        return False
    return len(rows) == expected_rows


def build_and_validate_run_meta(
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
    meta: dict[str, Any] = {
        "model_id": str(model_id),
        "model_revision": str(model_revision),
        "benchmark": str(benchmark),
        "prompt_ids": list(prompt_ids),
        "protocol_version": pc.PROTOCOL_VERSION,
        "protocol_config_sha256": pc.protocol_config_sha256(),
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

    pc.validate_run_meta(meta, stage=stage, arm_name=arm_name)
    if out_path is not None:
        write_json_atomic(Path(out_path), meta)
    return meta


def partition_runs_deberta(
    run_files: list[tuple[str, Path]],
    part_dir: Path,
    k_rollouts: int = 10,
    batch_size: int = 256,
) -> dict[str, float]:
    part_dir = Path(part_dir)
    part_dir.mkdir(parents=True, exist_ok=True)
    summary: dict[str, float] = {}
    pending: list[tuple[str, list[dict[str, Any]]]] = []

    for name, src_path in run_files:
        src_rows = read_jsonl_any(Path(src_path))
        out_path = part_dir / f"{name}.jsonl.gz"
        if is_complete_jsonl_any(out_path, len(src_rows)):
            existing = read_jsonl_any(out_path)
            summary[name] = float(np.mean([r["distinct"] for r in existing])) if existing else 0.0
            continue
        pending.append((name, src_rows))

    if not pending:
        return summary

    import torch
    from transformers import AutoModelForSequenceClassification, AutoTokenizer

    device = "cuda" if torch.cuda.is_available() else "cpu"
    t0 = time.monotonic()
    deb_tok = AutoTokenizer.from_pretrained(DEBERTA_TOKENIZER_ID)
    deb_model = AutoModelForSequenceClassification.from_pretrained(DEBERTA_MODEL_ID).to(device)
    deb_model.eval()
    cls_id = deb_tok.cls_token_id
    sep_id = deb_tok.sep_token_id
    pad_id = deb_tok.pad_token_id if deb_tok.pad_token_id is not None else 0

    rows_by_run: dict[str, list[dict[str, Any]]] = {name: rows for name, rows in pending}
    unique_texts = {g for _, rows in pending for r in rows for g in r["generations"]}
    enc_cache = {
        txt: deb_tok.encode(txt, truncation=True, max_length=pc.DEBERTA_MAX_LENGTH, add_special_tokens=False)
        for txt in unique_texts
    }

    flat: list[tuple[str, int, list[str]]] = [
        (name, ri, row["generations"])
        for name, rows in pending
        for ri, row in enumerate(rows)
    ]
    heads_list: list[list[str]] = [[] for _ in range(len(flat))]
    parts: list[list[int]] = [[-1] * len(g) for _, _, g in flat]
    pair_cache: dict[tuple[str, str], bool] = {}

    def eval_pairs(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], bool]:
        res: dict[tuple[str, str], bool] = {}
        todo: list[tuple[str, str]] = []
        for a, b in pairs:
            if a == b:
                res[(a, b)] = True
            elif (a, b) in pair_cache:
                res[(a, b)] = pair_cache[(a, b)]
            elif (a, b) not in res:
                todo.append((a, b))
                res[(a, b)] = False
        todo.sort(key=lambda ab: len(enc_cache[ab[0]]) + len(enc_cache[ab[1]]))

        with torch.inference_mode():
            for b0 in range(0, len(todo), batch_size):
                chunk = todo[b0 : b0 + batch_size]
                sids: list[list[int]] = []
                stids: list[list[int]] = []
                max_len = 0
                for a, b in chunk:
                    ea, eb = enc_cache[a], enc_cache[b]
                    ids = [cls_id] + ea + [sep_id] + eb + [sep_id]
                    prefix_len = len(ea) + 2
                    sids.append(ids)
                    stids.append([0] * prefix_len + [1] * (len(ids) - prefix_len))
                    if len(ids) > max_len:
                        max_len = len(ids)
                input_ids = torch.full((len(chunk), max_len), pad_id, dtype=torch.long, device=device)
                token_type_ids = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
                attention_mask = torch.zeros((len(chunk), max_len), dtype=torch.long, device=device)
                for j, (ids, tt) in enumerate(zip(sids, stids)):
                    seq_len = len(ids)
                    input_ids[j, :seq_len] = torch.tensor(ids, dtype=torch.long, device=device)
                    token_type_ids[j, :seq_len] = torch.tensor(tt, dtype=torch.long, device=device)
                    attention_mask[j, :seq_len] = 1
                probs = (
                    deb_model(input_ids=input_ids, token_type_ids=token_type_ids, attention_mask=attention_mask)
                    .logits.softmax(-1)[:, 1]
                    .cpu()
                    .tolist()
                )
                for (a, b), prob in zip(chunk, probs):
                    eq = bool(prob > pc.DEBERTA_SIMILARITY_THRESHOLD)
                    pair_cache[(a, b)] = eq
                    res[(a, b)] = eq
        return res

    max_k = max([k_rollouts] + [len(g) for _, _, g in flat])
    for gp in range(max_k):
        unmatched = [i for i in range(len(flat)) if gp < len(flat[i][2])]
        hi = 0
        while unmatched:
            chk = [i for i in unmatched if hi < len(heads_list[i])]
            for i in unmatched:
                if hi >= len(heads_list[i]):
                    parts[i][gp] = len(heads_list[i])
                    heads_list[i].append(flat[i][2][gp])
            if not chk:
                break
            eqm = eval_pairs([(heads_list[i][hi], flat[i][2][gp]) for i in chk])
            nxt: list[int] = []
            for i in chk:
                if eqm[(heads_list[i][hi], flat[i][2][gp])]:
                    parts[i][gp] = hi
                else:
                    nxt.append(i)
            unmatched = nxt
            hi += 1

    out_by_run: dict[str, list[dict[str, Any]]] = {name: [] for name, _ in pending}
    for i, (name, ri, _) in enumerate(flat):
        row = dict(rows_by_run[name][ri])
        row["partition"] = parts[i]
        row["distinct"] = len(set(parts[i]))
        out_by_run[name].append(row)

    for name, _ in pending:
        out_rows = out_by_run[name]
        write_jsonl_gz_atomic(part_dir / f"{name}.jsonl.gz", out_rows)
        summary[name] = float(np.mean([r["distinct"] for r in out_rows])) if out_rows else 0.0

    del deb_model, deb_tok
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    print(f"deberta_partition runs={len(pending)} unique_pairs={len(pair_cache)} elapsed_s={time.monotonic() - t0:.1f}", flush=True)
    return summary


def _extract_vllm_reward_scalar(output_obj: Any) -> float:
    inner = getattr(output_obj, "outputs", output_obj)
    data = getattr(inner, "data", None)
    if data is not None:
        if hasattr(data, "reshape"):
            return float(data.reshape(-1)[-1].item())
        if isinstance(data, (list, tuple)):
            return float(data[-1])
        return float(data)
    emb = getattr(inner, "embedding", None)
    if emb is not None:
        return float(emb[-1])
    raise RuntimeError(f"Unable to extract scalar reward from vLLM output of type {type(inner).__name__}")


def _compute_zero_token_eos_rate(row: dict[str, Any], n_gens: int) -> float | None:
    if n_gens == 0:
        return 0.0
    if "zero_token_eos" in row and isinstance(row["zero_token_eos"], list) and len(row["zero_token_eos"]) == n_gens:
        return round(sum(1 for flag in row["zero_token_eos"] if bool(flag)) / n_gens, 6)
    for key in ("non_eos_token_lens", "token_lens"):
        vals = row.get(key)
        if isinstance(vals, list) and len(vals) == n_gens:
            return round(sum(1 for v in vals if int(v) == 0) / n_gens, 6)
    tids = row.get("token_ids")
    if isinstance(tids, list) and len(tids) == n_gens:
        return round(sum(1 for seq in tids if len(seq) == 0) / n_gens, 6)
    return None


def _resolve_partition_path(name: str, src_path: Path, part_dir: Path) -> Path:
    gz_path = part_dir / f"{name}.jsonl.gz"
    if gz_path.is_file():
        return gz_path
    plain_path = part_dir / f"{name}.jsonl"
    if plain_path.is_file():
        return plain_path
    raise FileNotFoundError(
        f"Missing partitioned file for run {name!r}: expected {gz_path} or {plain_path} (source was {src_path})"
    )


def _read_skywork_ckpt(ckpt_path: Path) -> dict[tuple[str, str], float]:
    ckpt_path = Path(ckpt_path)
    scores: dict[tuple[str, str], float] = {}
    if not ckpt_path.is_file():
        return scores
    opener = gzip.open if ckpt_path.name.endswith(".gz") else open
    with opener(ckpt_path, "rt", encoding="utf-8") as fh:
        raw_lines = fh.readlines()
    non_empty = [(idx + 1, line.strip()) for idx, line in enumerate(raw_lines) if line.strip()]
    for pos, (line_no, text) in enumerate(non_empty):
        is_last = pos == len(non_empty) - 1
        try:
            rec = json.loads(text)
            if not isinstance(rec, dict) or "p" not in rec or "g" not in rec or "r" not in rec:
                raise ValueError(f"Malformed Skywork checkpoint record at {ckpt_path}:{line_no}")
            scores[(str(rec["p"]), str(rec["g"]))] = float(rec["r"])
        except (json.JSONDecodeError, ValueError, TypeError) as exc:
            if is_last:
                print(
                    f"skywork_ckpt_warning skipping truncated final line {line_no} in {ckpt_path}: {exc}",
                    file=sys.stderr,
                    flush=True,
                )
                break
            raise
    return scores


def score_runs_skywork(
    run_files: list[tuple[str, Path]],
    part_dir: Path,
    score_dir: Path,
    ckpt_path: Path,
    backend: str | None = None,
    max_pairs: int = 0,
) -> dict[str, float]:
    resolved_backend = backend if backend is not None else pc.SKYWORK_REWARD_BACKEND
    if resolved_backend not in SKYWORK_BACKENDS:
        raise ValueError(
            f"Unsupported or unset Skywork reward backend {resolved_backend!r}; "
            f"pass backend in {SKYWORK_BACKENDS} or populate SKYWORK_REWARD_BACKEND in protocol_config.py"
        )

    part_dir = Path(part_dir)
    score_dir = Path(score_dir)
    ckpt_path = Path(ckpt_path)
    score_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path.parent.mkdir(parents=True, exist_ok=True)

    summary: dict[str, float] = {}
    pending: list[tuple[str, list[dict[str, Any]]]] = []
    for name, src_path in run_files:
        part_path = _resolve_partition_path(name, Path(src_path), part_dir)
        part_rows = read_jsonl_any(part_path)
        out_path = score_dir / f"{name}.jsonl.gz"
        if is_complete_jsonl_any(out_path, len(part_rows)):
            existing = read_jsonl_any(out_path)
            summary[name] = float(np.mean([r["utility"] for r in existing])) if existing else 0.0
            continue
        pending.append((name, part_rows))

    if not pending:
        return summary

    pg_scores = _read_skywork_ckpt(ckpt_path)

    needed_pg = {
        (r["prompt"], g)
        for _, rows in pending
        for r in rows
        for g in r["generations"]
        if (r["prompt"], g) not in pg_scores
    }
    pg_list = sorted(
        needed_pg,
        key=(lambda kv: (kv[0], len(kv[1]))) if resolved_backend == "vllm" else (lambda kv: len(kv[0]) + len(kv[1])),
    )
    total_uncached = len(pg_list)
    partial_run = max_pairs > 0 and total_uncached > max_pairs
    if partial_run:
        pg_list = pg_list[:max_pairs]

    if pg_list:
        import torch
        from transformers import AutoTokenizer

        t0 = time.monotonic()
        rm_tok = AutoTokenizer.from_pretrained(SKYWORK_REWARD_MODEL_ID)
        ckpt_buf: list[str] = []
        scored = 0

        if resolved_backend in ("eager", "sdpa"):
            from transformers import AutoModelForSequenceClassification

            rm = AutoModelForSequenceClassification.from_pretrained(
                SKYWORK_REWARD_MODEL_ID,
                dtype=torch.bfloat16,
                device_map="cuda",
                attn_implementation=resolved_backend,
                num_labels=1,
            )
            rm.eval()
            pos = 0
            with torch.inference_mode():
                while pos < len(pg_list):
                    probe_idx = min(pos + 15, len(pg_list) - 1)
                    est = len(pg_list[probe_idx][0]) + len(pg_list[probe_idx][1])
                    bs = 8 if est > 3800 else (16 if est > 2200 else 32)
                    chunk = pg_list[pos : pos + bs]
                    pos += len(chunk)
                    convs = [[{"content": p, "role": "user"}, {"content": g, "role": "assistant"}] for p, g in chunk]
                    batch = rm_tok.apply_chat_template(
                        convs,
                        tokenize=True,
                        padding=True,
                        truncation=True,
                        max_length=SKYWORK_MAX_LENGTH,
                        return_tensors="pt",
                        return_dict=True,
                    ).to("cuda")
                    raws = rm(**batch).logits[:, 0].float().cpu().tolist()
                    for (p, g), rr in zip(chunk, raws):
                        pg_scores[(p, g)] = float(rr)
                        ckpt_buf.append(json.dumps({"p": p, "g": g, "r": float(rr)}, ensure_ascii=False))
                    scored += len(chunk)
                    if len(ckpt_buf) >= 3200 or scored == len(pg_list):
                        with ckpt_path.open("a", encoding="utf-8") as cf:
                            cf.write("\n".join(ckpt_buf) + "\n")
                            cf.flush()
                            os.fsync(cf.fileno())
                        ckpt_buf.clear()
            del rm
        else:
            from vllm import LLM, PoolingParams
            from vllm.config import PoolerConfig
            from vllm.inputs import TokensPrompt

            rm_llm = LLM(
                model=SKYWORK_REWARD_MODEL_ID,
                runner="pooling",
                dtype="bfloat16",
                max_model_len=SKYWORK_MAX_LENGTH,
                enable_prefix_caching=True,
                pooler_config=PoolerConfig(use_activation=False),
            )
            pool_params = PoolingParams(use_activation=False)

            chunk_size = 3200
            for b0 in range(0, len(pg_list), chunk_size):
                chunk = pg_list[b0 : b0 + chunk_size]
                prompts: list[Any] = []
                for p, g in chunk:
                    conv_text = rm_tok.apply_chat_template(
                        [{"content": p, "role": "user"}, {"content": g, "role": "assistant"}],
                        tokenize=False,
                    )
                    tids = list(rm_tok.encode(conv_text, add_special_tokens=False, truncation=True, max_length=SKYWORK_MAX_LENGTH))
                    prompts.append(TokensPrompt(prompt_token_ids=tids))
                outputs = rm_llm.encode(
                    prompts,
                    pooling_params=pool_params,
                    pooling_task="classify",
                    use_tqdm=False,
                )
                for (p, g), out_obj in zip(chunk, outputs):
                    rr = _extract_vllm_reward_scalar(out_obj)
                    pg_scores[(p, g)] = rr
                    ckpt_buf.append(json.dumps({"p": p, "g": g, "r": float(rr)}, ensure_ascii=False))
                scored += len(chunk)
                with ckpt_path.open("a", encoding="utf-8") as cf:
                    cf.write("\n".join(ckpt_buf) + "\n")
                    cf.flush()
                    os.fsync(cf.fileno())
                ckpt_buf.clear()
            del rm_llm

        del rm_tok
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
        print(
            f"skywork_score backend={resolved_backend} scored={scored} total_uncached={total_uncached} "
            f"partial={partial_run} elapsed_s={time.monotonic() - t0:.1f}",
            flush=True,
        )
        if partial_run:
            return summary

    for name, rows in pending:
        srows: list[dict[str, Any]] = []
        for r in rows:
            prompt = r["prompt"]
            gens = r["generations"]
            part = r["partition"]
            n_gens = len(gens)
            raws = [pg_scores[(prompt, g)] for g in gens]
            gsc = [pc.transform_raw_reward(rr) for rr in raws]
            heads = [i for i, c in enumerate(part) if c not in part[:i]]
            cred = [0] * n_gens
            for hi in heads:
                cred[hi] = gsc[hi]
            psc = [gsc[hi] for hi in heads]
            weights = pc.PATIENCE_GAMMA ** np.arange(n_gens, dtype=np.float64)
            util = float(np.average(cred, weights=weights)) if n_gens else 0.0
            empty_rate = round(sum(1 for g in gens if pc.is_empty_generation(g)) / n_gens, 6) if n_gens else 0.0
            gen_fail_rate = round(sum(1 for s in gsc if pc.is_gen_fail(s)) / n_gens, 6) if n_gens else 0.0
            srows.append(
                {
                    "idx": r.get("idx"),
                    "split": r.get("split"),
                    "id": r["id"],
                    "arm": r.get("arm", name),
                    "seed_idx": r.get("seed_idx", 0),
                    "partition": part,
                    "distinct": len(psc),
                    "utility": round(util, 6),
                    "generation_scores": gsc,
                    "raw_rewards": [round(rr, 5) for rr in raws],
                    "partition_scores": psc,
                    "mean_gen_score": round(float(np.mean(gsc)), 6) if gsc else 0.0,
                    "mean_raw_reward": round(float(np.mean(raws)), 6) if raws else 0.0,
                    "empty_rate": empty_rate,
                    "zero_token_eos_rate": _compute_zero_token_eos_rate(r, n_gens),
                    "gen_fail_rate": gen_fail_rate,
                    "good_distinct": sum(1 for s in psc if s >= 7),
                    "reward_backend": resolved_backend,
                }
            )
        write_jsonl_gz_atomic(score_dir / f"{name}.jsonl.gz", srows)
        summary[name] = float(np.mean([x["utility"] for x in srows])) if srows else 0.0

    return summary
