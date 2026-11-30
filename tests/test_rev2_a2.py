from __future__ import annotations

import math
import sys
import types
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch

from foamy_noise import common as cm
from foamy_noise import protocol_config as pc
from foamy_noise import protocol_config_a2 as pca2
from foamy_noise import run_a2
from foamy_noise import run_nb_confirmatory as nb


class _BatchState(NamedTuple):
    has_prefill: bool
    req_ids: list[str]
    num_scheduled_tokens: list[int]
    is_prefilling_np: np.ndarray
    prefill_len_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    decode_graph_eligible: bool = False


class _MockTokenizer:
    def __init__(self, mode: str) -> None:
        self.mode = mode
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.unk_token_id = 3
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<unk>": 3,
            "<turn|>": 10,
            "<|turn>model\n<|channel>thought\n<channel|>": 11,
            "<|end_message|>": 12,
            "<|message_model|>": 13,
            "<|content_text|>": 14,
            "<|im_end|>": 15,
            "<|endoftext|>": 16,
        }
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._vocab.items()}

    def _intern(self, piece: str) -> int:
        if piece not in self._vocab:
            new_id = len(self._vocab) + 100
            self._vocab[piece] = new_id
            self._id_to_tok[new_id] = piece
        return self._vocab[piece]

    def convert_tokens_to_ids(self, tok: str) -> int:
        return self._vocab.get(tok, -1)

    def apply_chat_template(
        self,
        messages: list[dict[str, str]],
        *,
        tokenize: bool = False,
        add_generation_prompt: bool = True,
        **kwargs: Any,
    ) -> str:
        assert tokenize is False
        assert add_generation_prompt is True
        user_msg = messages[-1]["content"]
        if self.mode == "gemma4_ok":
            assert kwargs.get("enable_thinking") is False
            return f"<|turn>user\n{user_msg}<turn|>\n<|turn>model\n<|channel>thought\n<channel|>"
        if self.mode == "gemma4_bad":
            return f"<|turn>user\n{user_msg}<turn|>\n<|turn>model\n"
        if self.mode == "falcon3":
            return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"
        if self.mode == "inkling_missing_suffix":
            assert kwargs.get("reasoning_effort") == "none"
            return f"<|message_user|>{user_msg}<|end_message|>"
        if self.mode == "inkling_partial_suffix":
            assert kwargs.get("reasoning_effort") == "none"
            return f"<|message_user|>{user_msg}<|end_message|><|message_model|>"
        if self.mode == "inkling_full_suffix":
            assert kwargs.get("reasoning_effort") == "none"
            return f"<|message_user|>{user_msg}<|end_message|><|message_model|><|content_text|>"
        raise ValueError(f"Unknown mock tokenizer mode {self.mode!r}")

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        specials = sorted(
            [k for k in self._vocab if k.startswith("<")],
            key=len,
            reverse=True,
        )
        out: list[int] = []
        pos = 0
        while pos < len(text):
            matched = None
            for sp in specials:
                if text.startswith(sp, pos):
                    matched = sp
                    break
            if matched is not None:
                out.append(self._vocab[matched])
                pos += len(matched)
            else:
                next_pos = len(text)
                for sp in specials:
                    idx = text.find(sp, pos)
                    if idx != -1 and idx < next_pos:
                        next_pos = idx
                chunk = text[pos:next_pos]
                for word in chunk.split(" "):
                    if word:
                        out.append(self._intern(word))
                    out.append(self._intern(" "))
                if out and self._id_to_tok.get(out[-1]) == " ":
                    out.pop()
                pos = next_pos
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        pieces: list[str] = []
        for tid in ids:
            tok = self._id_to_tok.get(int(tid), "")
            if skip_special_tokens and tok.startswith("<") and tok.endswith(">"):
                continue
            pieces.append(tok)
        return "".join(pieces)


class _Gemma4TextScaledWordEmbedding(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, scale: float) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.02)
        self.scalar_embed_scale = scale

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        return torch.nn.functional.embedding(input_ids, self.weight) * self.scalar_embed_scale


class _Inkling2LoopNormedEmbedding(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, norm_scale: float = 3.5) -> None:
        super().__init__()
        self.weight = torch.nn.Parameter(torch.randn(vocab_size, hidden_size, dtype=torch.float32) * 0.01)
        self.rms_weight = torch.nn.Parameter(torch.full((hidden_size,), norm_scale, dtype=torch.float32))

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        x = torch.nn.functional.embedding(input_ids, self.weight)
        rms = torch.sqrt(x.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
        return (x / rms) * self.rms_weight


class _MockHFModel(torch.nn.Module):
    def __init__(self, embed_tokens: torch.nn.Module) -> None:
        super().__init__()
        self.model = torch.nn.Module()
        self.model.embed_tokens = embed_tokens
        self.model.layers = torch.nn.ModuleList([torch.nn.Identity()])


class _BypassCallLayer(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

    def forward(self, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return hs + self.bias, torch.zeros_like(hs)


class _MockInkling2LoopModel(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int, num_layers: int = 8) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.layers = torch.nn.ModuleList([_BypassCallLayer(hidden_size) for _ in range(num_layers)])
        self.loop_core_indices = (4, 5, 6, 7)

    def _run_layer(self, layer_idx: int, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.layers[layer_idx].forward(hs)

    def forward_tokens(self, token_ids: torch.Tensor) -> tuple[torch.Tensor, dict[int, torch.Tensor]]:
        hs = self.embed_tokens(token_ids)
        snapshots: dict[int, torch.Tensor] = {}
        for idx in range(4):
            out = self._run_layer(idx, hs)
            hs = out[0]
            snapshots[idx] = hs.detach().clone()
        for _pass in range(3):
            for idx in self.loop_core_indices:
                out = self._run_layer(idx, hs)
                hs = out[0]
                snapshots[idx] = hs.detach().clone()
        return hs, snapshots


class _MockLoopModelConfig:
    def __init__(self, hidden_size: int) -> None:
        self._hidden_size = hidden_size

    def get_hidden_size(self) -> int:
        return self._hidden_size


class _MockInkling2ModelRunner:
    def __init__(self, hidden_size: int = 24, vocab_size: int = 64) -> None:
        self.model = torch.nn.Module()
        self.model.language_model = _MockInkling2LoopModel(vocab_size, hidden_size)
        self.model_config = _MockLoopModelConfig(hidden_size)
        self.last_snapshots: dict[int, torch.Tensor] = {}

    def gather_batch_req_state(self, scheduler_output: dict[str, Any], dummy_run: bool) -> tuple[_BatchState | None, Any]:
        return scheduler_output["state"], scheduler_output.get("utc", "cuda_graph_token")

    def execute_model(self, scheduler_output: dict[str, Any], dummy_run: bool = False) -> torch.Tensor:
        self.gather_batch_req_state(scheduler_output, dummy_run)
        hs, snaps = self.model.language_model.forward_tokens(scheduler_output["token_ids"])
        self.last_snapshots = snaps
        return hs


class _MockStandardModelRunner:
    def __init__(self, hidden_size: int = 24, vocab_size: int = 64) -> None:
        self.model = torch.nn.Module()
        self.model.model = torch.nn.Module()
        self.model.model.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.model.model.layers = torch.nn.ModuleList([_BypassCallLayer(hidden_size) for _ in range(4)])
        self.model_config = _MockLoopModelConfig(hidden_size)

    def gather_batch_req_state(self, scheduler_output: dict[str, Any], dummy_run: bool) -> tuple[_BatchState | None, Any]:
        return scheduler_output["state"], scheduler_output.get("utc", "cuda_graph_token")

    def execute_model(self, scheduler_output: dict[str, Any], dummy_run: bool = False) -> torch.Tensor:
        self.gather_batch_req_state(scheduler_output, dummy_run)
        hs = self.model.model.embed_tokens(scheduler_output["token_ids"])
        for layer in self.model.model.layers:
            hs = layer(hs)[0]
        return hs


def _make_valid_a2_meta(stage: str, arm_name: str | None = None, **overrides: Any) -> dict[str, Any]:
    parent_sha = pca2.assert_parent_lock2()
    a2_sha = pca2.protocol_config_a2_sha256()
    version = pca2.A2_LOCK_VERSION if stage in ("stage_c", "klt") else pca2.A2_PRECAL_VERSION
    meta: dict[str, Any] = {
        "model_id": pca2.A2_MODELS["gemma4_26b_a4b"]["model_id"],
        "model_revision": "rev-a2-test",
        "benchmark": "noveltybench",
        "prompt_ids": ["wildchat-200", "wildchat-201"],
        "protocol_version": version,
        "protocol_config_sha256": parent_sha,
        "parent_lock2_sha256": parent_sha,
        "protocol_config_a2_sha256": a2_sha,
        "exp_family": pca2.A2_EXP_FAMILIES[stage],
        "seed_idx": 0,
        "dtype": "bfloat16",
        "enforce_eager": True,
        "cudagraph_mode": None,
        "layer_indices": [0, 1, 2, 3],
        "p_perp": False,
        "sampling_params": dict(pc.STOCK_PP0_512),
        "prefill_tokens_injected": 160,
        "expected_prefill_tokens": 160,
        "decode_tokens_injected": 0,
        "calibration_dose": {"kind": "prefill_rho", "rho": 2.5},
        "realized_kl0": 0.35,
    }
    if arm_name == "rsp_cal_kl15_L20":
        meta["calibration_dose"] = {"kind": "rsp", "alpha": 0.25, "L": 20}
    meta.update(overrides)
    return meta


def test_parent_lock2_sha256_unchanged_and_asserted(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = "1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3"
    assert pc.protocol_config_sha256() == expected
    assert pca2.PARENT_LOCK2_SHA256 == expected
    assert pca2.assert_parent_lock2() == expected

    monkeypatch.setattr(pc, "protocol_config_sha256", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="SHA256 mismatch"):
        pca2.assert_parent_lock2()


def test_a2_exp_families_strictly_disjoint_from_lock1_and_lock2() -> None:
    lock_families = {pc.CAL_EXP_FAMILY, *pc.EVAL_EXP_FAMILIES.values()}
    a2_families = set(pca2.A2_EXP_FAMILIES.values())
    assert len(a2_families) == len(pca2.A2_EXP_FAMILIES) == 3
    assert lock_families.isdisjoint(a2_families)


def test_a2_models_quarantine_and_schema() -> None:
    assert pca2.A2_PROTOCOL_VERSION == pca2.A2_LOCK_VERSION
    assert pca2.protocol_config_a2_sha256() == "923b183fccb466164014cb24add48728a773eff6258775e3668e78ff0d42e8d4"
    assert set(pca2.A2_MODELS) == {"gemma4_26b_a4b", "falcon3_mamba_7b", "inkling2_mini"}
    for mkey, cfg in pca2.A2_MODELS.items():
        assert cfg["role"] == "dev_informed_arch_replication"
        assert cfg["trust_remote_code"] is False
        assert len(cfg["extra_stop_tokens"]) >= 1
        assert len(cfg["think_tokens"]) >= 2
        assert set(pca2.A2_CALIBRATED_DOSES[mkey]) >= {"const_kl15", "const_kl35", "const_kl55", "rsp_kl15_L20"}
        assert isinstance(cfg["vllm_execution"]["enforce_eager"], bool)

    assert pca2.A2_STAGE_C_ADMITTED["gemma4_26b_a4b"] is True
    assert pca2.A2_STAGE_C_ADMITTED["falcon3_mamba_7b"] is True
    assert pca2.A2_STAGE_C_ADMITTED["inkling2_mini"] is True
    assert pca2.A2_NVFP4_PARITY_POLICY["max_excess_hv_tol_nats"] == 0.10
    assert pca2.A2_PINNED_SCORER_VERSIONS == {"vllm": "0.34.0", "transformers": "5.22.1"}

    assert pca2.A2_MODELS["gemma4_26b_a4b"]["layer_indices"] == (0, 1, 2, 3)
    assert pca2.A2_MODELS["gemma4_26b_a4b"]["hidden_size"] == 2816
    assert pca2.A2_MODELS["gemma4_26b_a4b"]["max_num_seqs"] == 128
    assert pca2.A2_MODELS["falcon3_mamba_7b"]["layer_indices"] == (0, 1, 2, 3, 4, 5, 6, 7)
    assert pca2.A2_MODELS["falcon3_mamba_7b"]["max_num_seqs"] == 256
    assert pca2.A2_MODELS["inkling2_mini"]["layer_indices"] == (0, 1, 2, 3)
    assert pca2.A2_MODELS["inkling2_mini"]["effective_layers"] == 48
    assert pca2.A2_MODELS["inkling2_mini"]["dtype"] == "nvfp4_mxfp8"
    assert pca2.A2_MODELS["inkling2_mini"]["stack_tier"] == "vllm_nightly_tf524"


def test_render_and_assert_thinking_disabled_for_all_three_a2_models() -> None:
    gemma_ok = _MockTokenizer("gemma4_ok")
    gemma_ids = run_a2.render_a2_prompt_ids(gemma_ok, "Write a poem.", "gemma4_26b_a4b")
    assert gemma_ok.decode(gemma_ids).endswith("<|turn>model\n<|channel>thought\n<channel|>")
    run_a2.assert_a2_thinking_disabled_in_template(gemma_ok, "gemma4_26b_a4b")

    gemma_bad = _MockTokenizer("gemma4_bad")
    with pytest.raises(ValueError, match="expected disabled-thinking suffix"):
        run_a2.assert_a2_thinking_disabled_in_template(gemma_bad, "gemma4_26b_a4b")

    falcon_tok = _MockTokenizer("falcon3")
    falcon_ids = run_a2.render_a2_prompt_ids(falcon_tok, "Write a poem.", "falcon3_mamba_7b")
    assert len(falcon_ids) > 0
    run_a2.assert_a2_thinking_disabled_in_template(falcon_tok, "falcon3_mamba_7b")

    for mode in ("inkling_missing_suffix", "inkling_partial_suffix", "inkling_full_suffix"):
        ink_tok = _MockTokenizer(mode)
        ink_ids = run_a2.render_a2_prompt_ids(ink_tok, "Write a poem.", "inkling2_mini")
        decoded = ink_tok.decode(ink_ids)
        assert decoded.endswith("<|message_model|><|content_text|>")
        assert decoded.count("<|message_model|><|content_text|>") == 1
        run_a2.assert_a2_thinking_disabled_in_template(ink_tok, "inkling2_mini")


def test_split_a2_for_suffix_rsp_handles_all_three_models() -> None:
    gemma_tok = _MockTokenizer("gemma4_ok")
    g_ids = run_a2.render_a2_prompt_ids(gemma_tok, "Hello world", "gemma4_26b_a4b")
    g_pre, g_post = run_a2.split_a2_for_suffix_rsp(g_ids, gemma_tok, "gemma4_26b_a4b")
    assert g_pre + g_post == g_ids
    assert g_post[0] == gemma_tok.convert_tokens_to_ids("<turn|>")

    ink_tok = _MockTokenizer("inkling_missing_suffix")
    i_ids = run_a2.render_a2_prompt_ids(ink_tok, "Hello world", "inkling2_mini")
    i_pre, i_post = run_a2.split_a2_for_suffix_rsp(i_ids, ink_tok, "inkling2_mini")
    assert i_pre + i_post == i_ids
    assert i_post[0] == ink_tok.convert_tokens_to_ids("<|end_message|>")

    fal_tok = _MockTokenizer("falcon3")
    f_ids = run_a2.render_a2_prompt_ids(fal_tok, "Hello world", "falcon3_mamba_7b")
    f_pre, f_post = run_a2.split_a2_for_suffix_rsp(f_ids, fal_tok, "falcon3_mamba_7b")
    assert f_pre + f_post == f_ids
    assert len(f_pre) > 0 and len(f_post) > 0


def test_get_a2_embed_stats_handles_gemma4_scale_and_inkling2_norm() -> None:
    torch.manual_seed(7)
    scale = math.sqrt(2816.0)
    gemma_emb = _Gemma4TextScaledWordEmbedding(vocab_size=64, hidden_size=32, scale=scale)
    gemma_model = _MockHFModel(gemma_emb)
    raw_mean = float(gemma_emb.weight.detach().float().mean().item())
    raw_std = float(gemma_emb.weight.detach().float().std().item())
    mu_g, sd_g = run_a2.get_a2_embed_stats(gemma_model, "gemma4_26b_a4b")
    assert math.isclose(mu_g, raw_mean * scale, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(sd_g, raw_std * scale, rel_tol=1e-5, abs_tol=1e-6)

    torch.manual_seed(11)
    ink_emb = _Inkling2LoopNormedEmbedding(vocab_size=64, hidden_size=32, norm_scale=3.5)
    ink_model = _MockHFModel(ink_emb)
    with torch.inference_mode():
        ref_out = ink_emb(torch.arange(64, dtype=torch.long)).float()
        ref_mu = float(ref_out.mean().item())
        ref_sd = float(ref_out.std().item())
    raw_ink_sd = float(ink_emb.weight.detach().float().std().item())
    mu_i, sd_i = run_a2.get_a2_embed_stats(ink_model, "inkling2_mini")
    assert abs(sd_i - raw_ink_sd) > 0.5
    assert math.isclose(mu_i, ref_mu, rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(sd_i, ref_sd, rel_tol=1e-5, abs_tol=1e-6)

    torch.manual_seed(13)
    fal_emb = torch.nn.Embedding(64, 32)
    fal_model = _MockHFModel(fal_emb)
    mu_f, sd_f = run_a2.get_a2_embed_stats(fal_model, "falcon3_mamba_7b")
    assert math.isclose(mu_f, float(fal_emb.weight.detach().float().mean().item()), rel_tol=1e-5, abs_tol=1e-6)
    assert math.isclose(sd_f, float(fal_emb.weight.detach().float().std().item()), rel_tol=1e-5, abs_tol=1e-6)


def test_inkling2_vllm_injector_wraps_run_layer_and_conserves_prefill_only() -> None:
    runner = _MockInkling2ModelRunner(hidden_size=24, vocab_size=64)
    orig_run_layer = runner.model.language_model._run_layer
    inj = run_a2.make_a2_vllm_injector(layer_indices=(0, 1, 2, 3), latent_dim=16, model_runner=runner)
    assert isinstance(inj, run_a2.Inkling2VLLMPrefillInjector)
    assert inj.uses_run_layer_wrapper is True

    inj.set_projection(target_fro=1.0, seed=42)
    z_a = np.ones(16, dtype=np.float32)
    z_b = np.full(16, -0.5, dtype=np.float32)
    inj.register_z("req_a", z_a)
    inj.register_z("req_b", z_b)

    st_chunk1 = _BatchState(
        has_prefill=True,
        req_ids=["req_a"],
        num_scheduled_tokens=[3],
        is_prefilling_np=np.array([True]),
        prefill_len_np=np.array([5]),
        num_computed_prefill_tokens_np=np.array([0]),
    )
    runner.execute_model({"state": st_chunk1, "token_ids": torch.tensor([1, 2, 3], dtype=torch.long)})
    assert inj.prefill_tokens_injected == 3 * 4
    assert inj.decode_tokens_injected == 0

    st_mixed = _BatchState(
        has_prefill=True,
        req_ids=["req_a", "req_b"],
        num_scheduled_tokens=[2, 4],
        is_prefilling_np=np.array([True, True]),
        prefill_len_np=np.array([5, 4]),
        num_computed_prefill_tokens_np=np.array([3, 0]),
    )
    runner.execute_model({"state": st_mixed, "token_ids": torch.tensor([4, 5, 6, 7, 8, 9], dtype=torch.long)})
    assert inj.prefill_tokens_injected == (3 + 2 + 4) * 4
    assert inj.decode_tokens_injected == 0

    st_decode = _BatchState(
        has_prefill=False,
        req_ids=["req_a", "req_b"],
        num_scheduled_tokens=[1, 1],
        is_prefilling_np=np.array([False, False]),
        prefill_len_np=np.array([5, 4]),
        num_computed_prefill_tokens_np=np.array([5, 4]),
    )
    runner.execute_model({"state": st_decode, "token_ids": torch.tensor([10, 11], dtype=torch.long)})
    assert inj.prefill_tokens_injected == 9 * 4
    assert inj.decode_tokens_injected == 0
    assert inj.decode_steps == 1

    inj.close()
    assert runner.model.language_model._run_layer == orig_run_layer

    std_runner = _MockStandardModelRunner(hidden_size=24, vocab_size=64)
    std_inj = run_a2.make_a2_vllm_injector(layer_indices=(0, 1, 2, 3), latent_dim=16, model_runner=std_runner)
    assert type(std_inj) is cm.VLLMPrefillInjector
    std_inj.close()


def test_stage_c_refuses_precal_and_unadmitted_before_reading_wildchat(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    read_called = False

    def _fail_if_read(_split_key: str) -> list[dict[str, Any]]:
        nonlocal read_called
        read_called = True
        raise AssertionError("wildchat slice must not be read when Stage C gate refuses")

    monkeypatch.setattr(nb, "load_wildchat_slice", _fail_if_read)

    monkeypatch.setattr(pca2, "A2_PROTOCOL_VERSION", pca2.A2_PRECAL_VERSION)
    with pytest.raises(RuntimeError, match="A2_PROTOCOL_VERSION"):
        run_a2.main(["--mode", "stage_c", "--model-key", "gemma4_26b_a4b", "--out-dir", str(tmp_path)])
    assert read_called is False

    monkeypatch.setattr(pca2, "A2_PROTOCOL_VERSION", pca2.A2_LOCK_VERSION)
    monkeypatch.setitem(pca2.A2_STAGE_C_ADMITTED, "gemma4_26b_a4b", None)
    with pytest.raises(RuntimeError, match="A2_STAGE_C_ADMITTED"):
        run_a2.main(["--mode", "stage_c", "--model-key", "gemma4_26b_a4b", "--out-dir", str(tmp_path)])
    assert read_called is False

    monkeypatch.setitem(pca2.A2_STAGE_C_ADMITTED, "gemma4_26b_a4b", False)
    with pytest.raises(RuntimeError, match="A2_STAGE_C_ADMITTED"):
        run_a2.main(["--mode", "stage_c", "--model-key", "gemma4_26b_a4b", "--out-dir", str(tmp_path)])
    assert read_called is False

    monkeypatch.setitem(pca2.A2_STAGE_C_ADMITTED, "inkling2_mini", True)
    monkeypatch.setitem(pca2.A2_MODELS["inkling2_mini"]["vllm_execution"], "enforce_eager", None)
    with pytest.raises(RuntimeError, match="enforce_eager"):
        run_a2.main(["--mode", "stage_c", "--model-key", "inkling2_mini", "--out-dir", str(tmp_path)])
    assert read_called is False


def test_a2_think_tokens_and_sampling_params_and_vllm_kwargs(monkeypatch: pytest.MonkeyPatch) -> None:
    assert run_a2.a2_think_token_flags(["normal text", "<|channel>thought hidden"], "gemma4_26b_a4b") == [False, True]
    assert run_a2.a2_think_token_flags(["clean", "<|content_thinking|>abc"], "inkling2_mini") == [False, True]
    assert run_a2.a2_think_token_flags(["clean", "<think>x</think>"], "falcon3_mamba_7b") == [False, True]

    captured: dict[str, Any] = {}

    class _FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            captured.update(kwargs)

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.SamplingParams = _FakeSamplingParams
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)

    tok = _MockTokenizer("gemma4_ok")
    run_a2.make_a2_vllm_sampling_params(pc.STOCK_PP0_512, "gemma4_26b_a4b", seed=7, tokenizer=tok)
    assert captured["stop"] == ["<turn|>"]
    assert captured["stop_token_ids"] == [10]

    kw_gemma = run_a2.build_a2_vllm_kwargs("gemma4_26b_a4b", max_model_len=4096)
    assert kw_gemma["max_num_seqs"] == 128
    assert kw_gemma["language_model_only"] is True
    assert kw_gemma["dtype"] == "bfloat16"

    kw_ink = run_a2.build_a2_vllm_kwargs("inkling2_mini", max_model_len=4096, enforce_eager=True)
    assert kw_ink["max_num_seqs"] == 128
    assert kw_ink["dtype"] == "auto"
    assert kw_ink["language_model_only"] is True


def test_validate_a2_run_meta_passing_and_failing_cases() -> None:
    pca2.validate_a2_run_meta(_make_valid_a2_meta("cal"), stage="cal")
    pca2.validate_a2_run_meta(_make_valid_a2_meta("stage_c", "voronoi_kl35"), stage="stage_c", arm_name="voronoi_kl35")
    pca2.validate_a2_run_meta(
        _make_valid_a2_meta("klt", "rsp_cal_kl15_L20"),
        stage="klt",
        arm_name="rsp_cal_kl15_L20",
    )

    for key in pca2.A2_REQUIRED_META_KEYS:
        bad = _make_valid_a2_meta("stage_c", "voronoi_kl35")
        bad.pop(key)
        with pytest.raises(ValueError, match="missing required keys"):
            pca2.validate_a2_run_meta(bad, stage="stage_c", arm_name="voronoi_kl35")

    with pytest.raises(ValueError, match="protocol_version"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("stage_c", "voronoi_kl35", protocol_version=pca2.A2_PRECAL_VERSION),
            stage="stage_c",
            arm_name="voronoi_kl35",
        )

    with pytest.raises(ValueError, match="parent_lock2_sha256"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("cal", parent_lock2_sha256="deadbeef"),
            stage="cal",
        )

    with pytest.raises(ValueError, match="protocol_config_a2_sha256"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("cal", protocol_config_a2_sha256="deadbeef"),
            stage="cal",
        )

    with pytest.raises(ValueError, match="Token conservation failed"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("stage_c", "voronoi_kl35", prefill_tokens_injected=159),
            stage="stage_c",
            arm_name="voronoi_kl35",
        )

    with pytest.raises(ValueError, match="Decode hook leakage"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("stage_c", "voronoi_kl35", decode_tokens_injected=1),
            stage="stage_c",
            arm_name="voronoi_kl35",
        )

    with pytest.raises(ValueError, match="realized_kl0"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("cal", realized_kl0=float("nan")),
            stage="cal",
        )

    with pytest.raises(ValueError, match="exp_family"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("stage_c", "voronoi_kl35", exp_family="rev2_stage_c"),
            stage="stage_c",
            arm_name="voronoi_kl35",
        )

    with pytest.raises(ValueError, match="protocol_version"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("klt", "prefill_voronoi_kl15", protocol_version=pca2.A2_PRECAL_VERSION),
            stage="klt",
            arm_name="prefill_voronoi_kl15",
        )


def test_klt_lock_gate_and_falcon3_exclusion_and_positional_layer_resolution(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    monkeypatch.setattr(pca2, "A2_PROTOCOL_VERSION", pca2.A2_PRECAL_VERSION)
    with pytest.raises(RuntimeError, match="A2_PROTOCOL_VERSION"):
        run_a2.main(["--mode", "klt", "--out-dir", str(tmp_path)])

    monkeypatch.setattr(pca2, "A2_PROTOCOL_VERSION", pca2.A2_LOCK_VERSION)
    with pytest.raises(RuntimeError, match="A2_KLT_MODELS"):
        run_a2.main(["--mode", "klt", "--models", "falcon3_mamba_7b", "--out-dir", str(tmp_path)])

    assert pca2.A2_KLT_MODELS == ("gemma4_26b_a4b", "inkling2_mini")
    assert "<|end_of_text|>" in pca2.A2_MODELS["falcon3_mamba_7b"]["extra_stop_tokens"]

    runner = _MockInkling2ModelRunner(hidden_size=24, vocab_size=64)
    inj = run_a2.make_a2_vllm_injector(layer_indices=(0, 1, 2, 3), latent_dim=16, model_runner=runner)
    try:
        layer2 = runner.model.language_model.layers[2]
        assert inj._resolve_run_layer_idx(("positions", "hidden", layer2), {}) == 2
        assert inj._resolve_run_layer_idx((), {"layer": layer2}) == 2
        assert inj._resolve_run_layer_idx((3, "hidden"), {}) == 3
    finally:
        inj.close()

    trimmed, rolled = run_a2._strip_after_turn_end(
        "Hello world<turn|>\n<|turn>model\n<|channel>thought\nsecret<channel|>",
        "gemma4_26b_a4b",
    )
    assert rolled is True
    assert trimmed == "Hello world"
    run_a2.assert_a2_no_think_tokens([trimmed], "gemma4_26b_a4b")
    assert run_a2._strip_trailing_stop_strings("Answer text<turn|>", ("<turn|>",)) == "Answer text"

    with pytest.raises(RuntimeError, match="hidden_size"):
        run_a2._assert_expected_hidden_size(1408, "gemma4_26b_a4b")


def test_inkling2_vllm_injector_handles_real_loop_tuple_and_recomputes_attn_res() -> None:
    runner = _MockInkling2ModelRunner(hidden_size=24, vocab_size=64)
    lm = runner.model.language_model
    recompute_calls: list[tuple[int, torch.Tensor]] = []

    def _fake_attn_res(stack, last, addend, query, norm_w, norm_eps, normalize_values):
        recompute_calls.append((int(stack.shape[0]), last.detach().clone()))
        return (last + 0.0).unsqueeze(0)

    lm._attn_res_fn = _fake_attn_res
    lm.attn_res = types.SimpleNamespace(normalize_values=True)

    def _real_style_run_layer(i, pass_idx, stack, num_blocks, inputs, bank, next_query, next_norm, positions, tau, plan):
        new_nb = num_blocks + 1 if i == 0 else num_blocks
        stack[new_nb].copy_(stack[num_blocks] + 1.0)
        return new_nb, stack[new_nb].unsqueeze(0)

    lm._run_layer = _real_style_run_layer
    inj = run_a2.make_a2_vllm_injector(layer_indices=(0, 1, 2, 3), latent_dim=16, model_runner=runner)
    try:
        inj.set_projection(target_fro=1.0, seed=42)
        z_a = np.ones(16, dtype=np.float32)
        inj.register_z("req_a", z_a)
        st = _BatchState(
            has_prefill=True,
            req_ids=["req_a"],
            num_scheduled_tokens=[3],
            is_prefilling_np=np.array([True]),
            prefill_len_np=np.array([3]),
            num_computed_prefill_tokens_np=np.array([0]),
        )
        runner.gather_batch_req_state({"state": st}, False)
        stack = torch.zeros((3, 3, 24), dtype=torch.float32)
        dummy_norm = types.SimpleNamespace(weight=torch.ones((1, 24)), eps=1e-6)
        nb0, out0 = lm._run_layer(0, 0, stack, 0, None, None, torch.zeros((1, 24)), dummy_norm, None, None, [])
        assert nb0 == 1
        assert len(recompute_calls) == 1
        assert torch.allclose(out0[0], stack[1])
        assert not torch.allclose(stack[1], torch.ones((3, 24)))
        assert inj.prefill_tokens_injected == 3
        nb_loop, _ = lm._run_layer(0, 1, stack, 1, out0, None, torch.zeros((1, 24)), dummy_norm, None, None, [])
        assert nb_loop == 2
        assert len(recompute_calls) == 1
        assert inj.prefill_tokens_injected == 3
    finally:
        inj.close()


def test_scorer_stack_guard_phase_all_refusal_and_meta_allowlists(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    import importlib.metadata as importlib_metadata

    monkeypatch.setattr(pca2, "A2_PROTOCOL_VERSION", pca2.A2_LOCK_VERSION)
    monkeypatch.setitem(pca2.A2_STAGE_C_ADMITTED, "inkling2_mini", True)

    with pytest.raises(RuntimeError, match="Refusing --phase all"):
        run_a2.main(["--mode", "stage_c", "--model-key", "inkling2_mini", "--phase", "all", "--out-dir", str(tmp_path)])

    monkeypatch.setattr(importlib_metadata, "version", lambda pkg: "0.34.1rc1" if pkg == "vllm" else "5.24.1")
    with pytest.raises(RuntimeError, match="pinned Lock #2 scorer stack"):
        run_a2.assert_a2_scorer_stack()

    monkeypatch.setattr(importlib_metadata, "version", lambda pkg: pca2.A2_PINNED_SCORER_VERSIONS[pkg])
    assert run_a2.assert_a2_scorer_stack() == {"vllm": "0.34.0", "transformers": "5.22.1"}

    with pytest.raises(ValueError, match="not in A2_MODELS"):
        pca2.validate_a2_run_meta(_make_valid_a2_meta("cal", model_id="Qwen/Qwen3-8B"), stage="cal")

    with pytest.raises(ValueError, match="not in A2_KLT_MODELS"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("klt", "prefill_voronoi_kl15", model_id="tiiuae/Falcon3-Mamba-7B-Instruct"),
            stage="klt",
            arm_name="prefill_voronoi_kl15",
        )

    with pytest.raises(ValueError, match="Invalid calibration_dose schema"):
        pca2.validate_a2_run_meta(
            _make_valid_a2_meta("klt", "rsp_cal_kl15_L20", calibration_dose={"kind": "rsp_uncalibrated_kim", "alpha": 1.0, "L": 20}),
            stage="klt",
            arm_name="rsp_cal_kl15_L20",
        )


def test_run_a2_klt_end_to_end_both_arms_on_mock_hf(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    hidden = 2816
    vocab = 64

    class _TinyLayer(torch.nn.Module):
        def forward(self, hs: torch.Tensor) -> torch.Tensor:
            return hs * 0.99

    class _TinyLM(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(vocab, hidden)
            self.model.layers = torch.nn.ModuleList([_TinyLayer() for _ in range(4)])
            self.lm_head = torch.nn.Linear(hidden, vocab, bias=False)

        def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> types.SimpleNamespace:
            hs = self.model.embed_tokens(input_ids.clamp(0, vocab - 1))
            for layer in self.model.layers:
                hs = layer(hs)
            return types.SimpleNamespace(logits=self.lm_head(hs))

        def generate(self, input_ids: torch.Tensor, max_new_tokens: int = 4, **_kw: Any) -> torch.Tensor:
            cont = torch.full((input_ids.shape[0], max_new_tokens), 5, dtype=torch.long, device=input_ids.device)
            return torch.cat([input_ids, cont], dim=1)

    tiny_mod = _TinyLM()
    tiny_tok = _MockTokenizer("gemma4_ok")
    monkeypatch.setattr(pca2, "A2_PROTOCOL_VERSION", pca2.A2_LOCK_VERSION)
    monkeypatch.setattr(
        pca2,
        "lookup_a2_arm",
        lambda stage, arm_name: (
            {"arm": arm_name, "mode": "voronoi", "rho_key": "const_kl15", "n_seeds": 1, "k_rollouts": 2}
            if arm_name == "prefill_voronoi_kl15"
            else {"arm": arm_name, "mode": "rsp", "rho_key": "rsp_kl15_L20", "rlen": 20, "n_seeds": 1, "k_rollouts": 2}
        ),
    )
    monkeypatch.setattr(
        nb,
        "load_wildchat_slice",
        lambda _split: [
            {"idx": 32, "split": "wildchat", "id": "wildchat-32", "prompt": "Hello world"},
            {"idx": 33, "split": "wildchat", "id": "wildchat-33", "prompt": "Write a haiku"},
        ],
    )
    monkeypatch.setattr(
        run_a2,
        "load_a2_hf_model_and_tokenizer",
        lambda _mkey: (tiny_mod, tiny_tok, "rev-klt-mock"),
    )

    run_a2.main(["--mode", "klt", "--models", "gemma4_26b_a4b", "--out-dir", str(tmp_path)])
    klt_dir = tmp_path / "klt"
    assert (klt_dir / "gemma4_26b_a4b_prefill_voronoi_kl15_s0.jsonl.gz").is_file()
    assert (klt_dir / "gemma4_26b_a4b_rsp_cal_kl15_L20_s0.jsonl.gz").is_file()


def test_no_undefined_names_in_rev2_a2_modules() -> None:
    import ast
    import builtins

    builtin_names = set(dir(builtins))
    for path in (Path(pca2.__file__), Path(run_a2.__file__)):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        module_defs: set[str] = set()
        for node in tree.body:
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                module_defs.add(node.name)
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    module_defs.add(alias.asname or alias.name.split(".")[0])
            elif isinstance(node, ast.ImportFrom):
                for alias in node.names:
                    module_defs.add(alias.asname or alias.name)
            elif isinstance(node, ast.Assign):
                for tgt in node.targets:
                    if isinstance(tgt, ast.Name):
                        module_defs.add(tgt.id)
            elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
                module_defs.add(node.target.id)
            elif isinstance(node, ast.Try):
                for stmt in node.body + node.handlers[0].body if node.handlers else node.body:
                    if isinstance(stmt, ast.ImportFrom):
                        for alias in stmt.names:
                            module_defs.add(alias.asname or alias.name)
                    elif isinstance(stmt, ast.Import):
                        for alias in stmt.names:
                            module_defs.add(alias.asname or alias.name.split(".")[0])

        def _collect_local_bound(nodes: list[ast.stmt]) -> set[str]:
            bound: set[str] = set()
            stack: list[ast.AST] = list(nodes)
            while stack:
                n = stack.pop()
                if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                    bound.add(n.name)
                    continue
                if isinstance(n, ast.Name) and isinstance(n.ctx, (ast.Store, ast.Del)):
                    bound.add(n.id)
                elif isinstance(n, ast.arg):
                    bound.add(n.arg)
                elif isinstance(n, ast.ExceptHandler) and n.name:
                    bound.add(n.name)
                elif isinstance(n, ast.Import):
                    for alias in n.names:
                        bound.add(alias.asname or alias.name.split(".")[0])
                elif isinstance(n, ast.ImportFrom):
                    for alias in n.names:
                        bound.add(alias.asname or alias.name)
                elif isinstance(n, ast.comprehension):
                    for sub in ast.walk(n.target):
                        if isinstance(sub, ast.Name):
                            bound.add(sub.id)
                stack.extend(ast.iter_child_nodes(n))
            return bound

        def _check_func(fn: ast.FunctionDef, enclosing: set[str]) -> list[str]:
            local = set(enclosing) | _collect_local_bound(fn.body)
            for a in fn.args.posonlyargs + fn.args.args + fn.args.kwonlyargs:
                local.add(a.arg)
            if fn.args.vararg:
                local.add(fn.args.vararg.arg)
            if fn.args.kwarg:
                local.add(fn.args.kwarg.arg)
            errs: list[str] = []

            def _walk_body(node: ast.AST, scope: set[str]) -> None:
                if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    errs.extend(_check_func(node, scope))
                    return
                if isinstance(node, ast.Lambda):
                    lam_scope = set(scope) | {a.arg for a in node.args.args + node.args.kwonlyargs}
                    _walk_body(node.body, lam_scope)
                    return
                if isinstance(node, (ast.ListComp, ast.SetComp, ast.GeneratorExp, ast.DictComp)):
                    comp_scope = set(scope)
                    for gen in node.generators:
                        for sub in ast.walk(gen.target):
                            if isinstance(sub, ast.Name):
                                comp_scope.add(sub.id)
                    for child in ast.iter_child_nodes(node):
                        _walk_body(child, comp_scope)
                    return
                if isinstance(node, ast.Name) and isinstance(node.ctx, ast.Load):
                    if node.id not in scope and node.id not in builtin_names:
                        errs.append(f"{path.name}:{node.lineno} undefined name {node.id!r} in {fn.name}")
                    return
                for child in ast.iter_child_nodes(node):
                    _walk_body(child, scope)

            for stmt in fn.body:
                _walk_body(stmt, local)
            return errs

        errors: list[str] = []
        base_scope = module_defs | {"__file__", "__name__"}
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                errors.extend(_check_func(node, base_scope))
            elif isinstance(node, ast.ClassDef):
                for item in node.body:
                    if isinstance(item, ast.FunctionDef):
                        errors.extend(_check_func(item, base_scope))
        assert errors == [], "\n".join(errors)
