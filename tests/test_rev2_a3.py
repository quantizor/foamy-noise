from __future__ import annotations

import ast
import builtins
import io
import tokenize
import types
from pathlib import Path
from typing import Any

import numpy as np
import pytest
import torch

from foamy_noise import protocol_config as pc
from foamy_noise import protocol_config_a2 as pca2
from foamy_noise import protocol_config_a3 as pca3
from foamy_noise import run_a3_ouro
from foamy_noise import run_nb_confirmatory as nb


class _ToyOuroLayer(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
        with torch.no_grad():
            self.proj.weight.copy_(torch.eye(hidden_size) * 0.95)

    def forward(
        self,
        hidden_states: torch.Tensor,
        current_ut: int | None = None,
    ) -> tuple[torch.Tensor]:
        return (self.proj(hidden_states),)


class _ToyOuroModel(torch.nn.Module):
    def __init__(
        self,
        vocab_size: int = 64,
        hidden_size: int = 32,
        num_layers: int = 8,
        total_ut_steps: int = 4,
        pass_current_ut_kwarg: bool = True,
    ) -> None:
        super().__init__()
        self.total_ut_steps = total_ut_steps
        self.pass_current_ut_kwarg = pass_current_ut_kwarg
        self.model = torch.nn.Module()
        self.model.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.model.layers = torch.nn.ModuleList([_ToyOuroLayer(hidden_size) for _ in range(num_layers)])
        self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)
        self.ut_history: list[tuple[int, int, int]] = []

    def forward(
        self,
        input_ids: torch.Tensor,
        use_cache: bool = False,
        **_kwargs: Any,
    ) -> types.SimpleNamespace:
        hs = self.model.embed_tokens(input_ids)
        seq_len = int(input_ids.shape[1])
        for ut_step in range(self.total_ut_steps):
            for l_idx, layer in enumerate(self.model.layers):
                self.ut_history.append((ut_step, l_idx, seq_len))
                if self.pass_current_ut_kwarg:
                    hs = layer(hs, current_ut=ut_step)[0]
                else:
                    hs = layer(hs)[0]
        return types.SimpleNamespace(logits=self.lm_head(hs))

    def generate(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor | None = None,
        max_new_tokens: int = 3,
        **_kwargs: Any,
    ) -> torch.Tensor:
        out = self.forward(input_ids, use_cache=True)
        next_tok = out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
        seq = torch.cat([input_ids, next_tok], dim=1)
        for _ in range(max_new_tokens - 1):
            step_out = self.forward(next_tok, use_cache=True)
            next_tok = step_out.logits[:, -1, :].argmax(dim=-1, keepdim=True)
            seq = torch.cat([seq, next_tok], dim=1)
        return seq


class _MockOuroTokenizer:
    def __init__(self) -> None:
        self.eos_token_id = 2
        self.pad_token_id = 0
        self.unk_token_id = 3
        self._vocab: dict[str, int] = {
            "<pad>": 0,
            "<bos>": 1,
            "<eos>": 2,
            "<unk>": 3,
            "<|im_end|>": 10,
            "<|endoftext|>": 11,
        }
        self._id_to_tok: dict[int, str] = {v: k for k, v in self._vocab.items()}

    def _intern(self, piece: str) -> int:
        if piece not in self._vocab:
            nid = len(self._vocab) + 100
            self._vocab[piece] = nid
            self._id_to_tok[nid] = piece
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
        assert kwargs.get("enable_thinking") is False
        user_msg = messages[-1]["content"]
        return f"<|im_start|>user\n{user_msg}<|im_end|>\n<|im_start|>assistant\n"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        out: list[int] = []
        for token in text.split(" "):
            if token:
                out.append(self._intern(token))
        return out

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        pieces = []
        for tid in ids:
            tok = self._id_to_tok.get(int(tid), "")
            if skip_special_tokens and tok.startswith("<") and tok.endswith(">"):
                continue
            pieces.append(tok)
        return " ".join(pieces)


def _make_valid_a3_meta(stage: str, arm_name: str | None = None, **overrides: Any) -> dict[str, Any]:
    lock2_sha, a2_sha = pca3.assert_parents()
    a3_sha = pca3.protocol_config_a3_sha256()
    version = pca3.A3_LOCK_VERSION if stage in ("stage_c", "klt") else pca3.A3_PRECAL_VERSION
    meta: dict[str, Any] = {
        "model_id": pca3.A3_MODELS["ouro_2p6b_thinking"]["model_id"],
        "model_revision": pca3.A3_MODELS["ouro_2p6b_thinking"]["model_revision"],
        "benchmark": "noveltybench",
        "prompt_ids": ["wildchat-200", "wildchat-201"],
        "protocol_version": version,
        "protocol_config_sha256": lock2_sha,
        "parent_lock2_sha256": lock2_sha,
        "parent_a2_sha256": a2_sha,
        "protocol_config_a3_sha256": a3_sha,
        "exp_family": pca3.A3_EXP_FAMILIES[stage],
        "seed_idx": 0,
        "dtype": "bfloat16",
        "enforce_eager": True,
        "cudagraph_mode": None,
        "layer_indices": [0, 1, 2, 3, 4, 5],
        "p_perp": False,
        "sampling_params": dict(pc.STOCK_PP0_512),
        "prefill_tokens_injected": 240,
        "expected_prefill_tokens": 240,
        "decode_tokens_injected": 0,
        "calibration_dose": {"kind": "prefill_rho", "rho": 1.25},
        "realized_kl0": 0.35,
    }
    if arm_name == "rsp_cal_kl15_L20":
        meta["calibration_dose"] = {"kind": "rsp", "alpha": 0.1, "L": 20}
    meta.update(overrides)
    return meta


def test_parent_lock2_and_a2_shas_untouched_and_asserted(monkeypatch: pytest.MonkeyPatch) -> None:
    expected_lock2 = "1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3"
    expected_a2 = "923b183fccb466164014cb24add48728a773eff6258775e3668e78ff0d42e8d4"

    assert pc.protocol_config_sha256() == expected_lock2
    assert pca2.protocol_config_a2_sha256() == expected_a2
    assert pca3.PARENT_LOCK2_SHA256 == expected_lock2
    assert pca3.PARENT_A2_SHA256 == expected_a2
    assert pca3.assert_parents() == (expected_lock2, expected_a2)

    monkeypatch.setattr(pca3.pc, "protocol_config_sha256", lambda: "0" * 64)
    with pytest.raises(RuntimeError, match="Lock 2"):
        pca3.assert_parent_lock2()

    monkeypatch.setattr(pca3.pc, "protocol_config_sha256", lambda: expected_lock2)
    monkeypatch.setattr(pca3.pca2, "protocol_config_a2_sha256", lambda: "1" * 64)
    with pytest.raises(RuntimeError, match="A2"):
        pca3.assert_parent_a2()


def test_a3_config_quarantine_and_run_counts() -> None:
    assert pca3.A3_PROTOCOL_VERSION == pca3.A3_LOCK_VERSION == "rev2-amend-a3-lock"
    assert "ouro_2p6b_thinking" in pca3.A3_CALIBRATED_DOSES
    assert pca3.A3_STAGE_C_ADMITTED == {"ouro_2p6b_thinking": True}

    lock_families = {pc.CAL_EXP_FAMILY, *pc.EVAL_EXP_FAMILIES.values()}
    a2_families = set(pca2.A2_EXP_FAMILIES.values())
    a3_families = set(pca3.A3_EXP_FAMILIES.values())
    assert len(a3_families) == 3
    assert a3_families.isdisjoint(lock_families)
    assert a3_families.isdisjoint(a2_families)

    cfg = pca3.A3_MODELS["ouro_2p6b_thinking"]
    assert cfg["model_id"] == "ByteDance/Ouro-2.6B-Thinking"
    assert cfg["model_revision"] == "f1edd81e7ac41355db670500ceaf204e0f73af68"
    assert cfg["architecture"] == "looped_dense_universal_transformer"
    assert cfg["num_layers"] == 48
    assert cfg["total_ut_steps"] == 4
    assert cfg["effective_layers"] == 192
    assert cfg["early_exit_threshold"] == 1.0
    assert cfg["layer_indices"] == (0, 1, 2, 3, 4, 5)
    assert cfg["hidden_size"] == 2048
    assert cfg["dtype"] == "bfloat16"
    assert cfg["trust_remote_code"] is True
    assert cfg["thinking_disable"] == {"kind": "chat_template_kwarg", "kwarg": "enable_thinking", "value": False}
    assert cfg["pinned_gen_transformers"] == "4.54.1"
    assert cfg["pinned_scorer_versions"] == {"vllm": "0.34.0", "transformers": "5.22.1"}

    assert pca3.stage_c_run_count() == 47
    assert len(nb.build_nb_run_schedule("stage_c")) == 47
    assert pca3.klt_run_count() == 20
    assert pca3.A3_KLT_ARMS == ("prefill_voronoi_kl15", "rsp_cal_kl15_L20")


@pytest.mark.parametrize("pass_current_ut_kwarg", [True, False])
def test_loop0_prefill_hook_fires_only_on_ut0_prefill_and_zero_on_ut123_or_decode(
    pass_current_ut_kwarg: bool,
) -> None:
    torch.manual_seed(7)
    model = _ToyOuroModel(
        vocab_size=64,
        hidden_size=32,
        num_layers=8,
        total_ut_steps=4,
        pass_current_ut_kwarg=pass_current_ut_kwarg,
    )
    layer_indices = (0, 1, 2, 3, 4, 5)
    inp = torch.tensor([[1, 2, 3, 4, 5], [6, 7, 8, 9, 10]], dtype=torch.long)

    with run_a3_ouro.Loop0PrefillHook(model, layer_indices, total_ut_steps=4) as hook:
        deltas = {l_idx: torch.ones((2, 32), dtype=torch.float32) * 0.25 for l_idx in layer_indices}
        hook.set_deltas(deltas)
        seq = model.generate(input_ids=inp, max_new_tokens=4)
        assert seq.shape == (2, 9)

        hook.assert_batch_invariants(expect_active=True, expected_prefill_tokens=2 * 5 * 6)
        assert hook.n_prefill_firings == 6
        assert hook.n_non_ut0_firings == 0
        assert hook.n_decode_firings == 0
        assert hook.decode_tokens_injected == 0
        assert hook.firings_by_ut == {0: 6, 1: 0, 2: 0, 3: 0}
        assert hook.n_non_ut0_calls == 3 * 6
        assert hook.n_decode_calls == 3 * 4 * 6

    single_tok_inp = torch.tensor([[4]], dtype=torch.long)
    with run_a3_ouro.Loop0PrefillHook(model, layer_indices, total_ut_steps=4) as hook:
        deltas = {l_idx: torch.ones((1, 32), dtype=torch.float32) * 0.25 for l_idx in layer_indices}
        hook.set_deltas(deltas, explicit_prefill=True)
        model.generate(input_ids=single_tok_inp, max_new_tokens=3)
        hook.assert_batch_invariants(expect_active=True, expected_prefill_tokens=1 * 1 * 6)
        assert hook.n_prefill_firings == 6
        assert hook.decode_tokens_injected == 0

    with run_a3_ouro.Loop0PrefillHook(model, layer_indices, total_ut_steps=4) as hook:
        deltas = {l_idx: torch.ones((2, 32), dtype=torch.float32) * 0.5 for l_idx in layer_indices}
        hook.set_deltas(deltas, prompt_len_override=3)
        model(input_ids=inp, use_cache=False)
        hook.assert_batch_invariants(expect_active=True, expected_prefill_tokens=2 * 3 * 6)


def test_z0_exact_logit_parity_on_toy_looped_module() -> None:
    torch.manual_seed(13)
    model = _ToyOuroModel(vocab_size=64, hidden_size=32, num_layers=8, total_ut_steps=4)
    layer_indices = (0, 1, 2, 3, 4, 5)
    prompts = [[1, 2, 3, 4], [5, 6, 7, 8, 9], [10, 11, 12]]

    with run_a3_ouro.Loop0PrefillHook(model, layer_indices, total_ut_steps=4) as hook:
        res = run_a3_ouro.run_a3_z0_parity_check(
            model,
            hook,
            prompts,
            layer_indices=layer_indices,
            hidden_size=32,
            rho=2.5,
            exp_family=pca3.A3_EXP_FAMILIES["cal"],
        )
        assert res["max_abs_logit_diff"] == 0.0
        assert res["n_prefill_firings"] == len(prompts) * len(layer_indices)
        assert res["prefill_tokens_injected"] == sum(len(p) for p in prompts) * len(layer_indices)
        assert res["decode_tokens_injected"] == 0
        assert res["n_non_ut0_calls"] == 2 * len(prompts) * 3 * len(layer_indices)

        inp = torch.tensor([prompts[0]], dtype=torch.long)
        hook.clear_deltas()
        clean_logits = model(input_ids=inp, use_cache=False).logits[0, -1, :]
        hook.set_deltas({l_idx: torch.ones((1, 32), dtype=torch.float32) for l_idx in layer_indices})
        pert_logits = model(input_ids=inp, use_cache=False).logits[0, -1, :]
        assert float((pert_logits - clean_logits).abs().max().item()) > 0.0


def test_validate_a3_run_meta_and_lock_gates(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    pca3.validate_a3_run_meta(_make_valid_a3_meta("cal"), stage="cal")
    pca3.validate_a3_run_meta(_make_valid_a3_meta("stage_c", "voronoi_kl35"), stage="stage_c", arm_name="voronoi_kl35")
    pca3.validate_a3_run_meta(
        _make_valid_a3_meta("klt", "rsp_cal_kl15_L20"),
        stage="klt",
        arm_name="rsp_cal_kl15_L20",
    )

    for key in pca3.A3_REQUIRED_META_KEYS:
        bad = _make_valid_a3_meta("stage_c", "voronoi_kl35")
        bad.pop(key)
        with pytest.raises(ValueError, match="missing required keys"):
            pca3.validate_a3_run_meta(bad, stage="stage_c", arm_name="voronoi_kl35")

    with pytest.raises(ValueError, match="protocol_version"):
        pca3.validate_a3_run_meta(
            _make_valid_a3_meta("stage_c", "voronoi_kl35", protocol_version=pca3.A3_PRECAL_VERSION),
            stage="stage_c",
            arm_name="voronoi_kl35",
        )

    with pytest.raises(ValueError, match="parent_a2_sha256"):
        pca3.validate_a3_run_meta(_make_valid_a3_meta("cal", parent_a2_sha256="deadbeef"), stage="cal")

    with pytest.raises(ValueError, match="not in A3_MODELS"):
        pca3.validate_a3_run_meta(_make_valid_a3_meta("cal", model_id="Qwen/Qwen3-8B"), stage="cal")

    with pytest.raises(ValueError, match="Decode hook leakage"):
        pca3.validate_a3_run_meta(
            _make_valid_a3_meta("stage_c", "voronoi_kl35", decode_tokens_injected=1),
            stage="stage_c",
            arm_name="voronoi_kl35",
        )

    monkeypatch.setattr(pca3, "A3_PROTOCOL_VERSION", pca3.A3_PRECAL_VERSION)
    with pytest.raises(RuntimeError, match="A3_PROTOCOL_VERSION"):
        run_a3_ouro.main(["--stage", "stage_c_gen", "--out-dir", str(tmp_path)])
    with pytest.raises(RuntimeError, match="A3_PROTOCOL_VERSION"):
        run_a3_ouro.main(["--stage", "stage_c_score", "--out-dir", str(tmp_path)])
    with pytest.raises(RuntimeError, match="A3_PROTOCOL_VERSION"):
        run_a3_ouro.main(["--stage", "klt", "--out-dir", str(tmp_path)])

    monkeypatch.setattr(pca3, "A3_PROTOCOL_VERSION", pca3.A3_LOCK_VERSION)
    monkeypatch.setitem(pca3.A3_STAGE_C_ADMITTED, "ouro_2p6b_thinking", False)
    with pytest.raises(RuntimeError, match="A3_STAGE_C_ADMITTED"):
        run_a3_ouro.main(["--stage", "stage_c_gen", "--out-dir", str(tmp_path)])

    tok = _MockOuroTokenizer()
    kw_stock = run_a3_ouro._build_hf_generate_kwargs(pc.STOCK_PP0_512, tok)
    assert kw_stock["do_sample"] is True
    assert kw_stock["temperature"] == 0.7
    assert kw_stock["top_p"] == 0.8
    assert kw_stock["top_k"] == 20
    assert "min_p" not in kw_stock
    assert kw_stock["max_new_tokens"] == 512

    kw_minp = run_a3_ouro._build_hf_generate_kwargs(pc.MINP_0P10_T1P2_512, tok)
    assert kw_minp["do_sample"] is True
    assert kw_minp["temperature"] == 1.2
    assert kw_minp["top_p"] == 1.0
    assert kw_minp["top_k"] == 0
    assert kw_minp["min_p"] == 0.10

    parsed_default = run_a3_ouro.build_parser().parse_args(["--stage", "stage_c_gen", "--out-dir", str(tmp_path)])
    assert parsed_default.prompts_per_batch == 25
    parsed_custom = run_a3_ouro.build_parser().parse_args(
        ["--stage", "stage_c_gen", "--out-dir", str(tmp_path), "--prompts-per-batch", "12"]
    )
    assert parsed_custom.prompts_per_batch == 12


def test_multi_prompt_left_padded_batching_order_hook_invariants_z0_parity_and_oom() -> None:
    torch.manual_seed(19)
    model = _ToyOuroModel(vocab_size=64, hidden_size=32, num_layers=8, total_ut_steps=4)
    tok = _MockOuroTokenizer()
    layer_indices = (0, 1, 2, 3, 4, 5)
    k_rollouts = 3
    eval_items = [
        {"idx": 200 + i, "split": "wildchat", "id": f"wildchat-{200 + i}", "prompt": f"p{i}"}
        for i in range(6)
    ]
    raw_pids = [
        [11, 12, 13, 14, 15, 16, 17],
        [21, 22],
        [31, 32, 33, 34, 35],
        [41, 42, 43],
        [51, 52, 53, 54, 55, 56, 57, 58, 59],
        [60, 61, 62, 63],
    ]
    pids_by_idx = {it["idx"]: pids for it, pids in zip(eval_items, raw_pids)}
    expected_total_prefill = sum(len(p) for p in raw_pids) * k_rollouts * len(layer_indices)
    stop_id_set = {tok.eos_token_id}
    sampler_cfg = pc.make_sampler(
        temperature=0.0,
        top_p=1.0,
        top_k=-1,
        min_p=0.0,
        presence_penalty=0.0,
        max_tokens=4,
    )
    dev = next(model.parameters()).device

    with run_a3_ouro.Loop0PrefillHook(model, layer_indices, total_ut_steps=4) as hook:
        unpert_res, ppb_u = run_a3_ouro._generate_multi_prompt_single_phase_hf(
            model,
            tok,
            hook,
            eval_items,
            pids_by_idx,
            sampler_cfg=sampler_cfg,
            k_rollouts=k_rollouts,
            prompts_per_batch=3,
            exp_family=pca3.A3_EXP_FAMILIES["stage_c"],
            seed_idx=0,
            stop_id_set=stop_id_set,
            pad_id=tok.pad_token_id,
            mode=None,
            proj_w=None,
            layer_indices=layer_indices,
            device=dev,
        )
        assert ppb_u == 3
        assert len(unpert_res) == len(eval_items)
        assert hook.prefill_tokens_injected == 0
        assert hook.decode_tokens_injected == 0
        assert hook.n_non_ut0_firings == 0

        hook.reset_all_counters()
        single_res, _ = run_a3_ouro._generate_multi_prompt_single_phase_hf(
            model,
            tok,
            hook,
            eval_items,
            pids_by_idx,
            sampler_cfg=sampler_cfg,
            k_rollouts=k_rollouts,
            prompts_per_batch=1,
            exp_family=pca3.A3_EXP_FAMILIES["stage_c"],
            seed_idx=0,
            stop_id_set=stop_id_set,
            pad_id=tok.pad_token_id,
            mode=None,
            proj_w=None,
            layer_indices=layer_indices,
            device=dev,
        )
        assert unpert_res == single_res

        hook.reset_all_counters()
        proj_zero = {
            l_idx: torch.zeros((32, pc.LATENT_DIM), dtype=torch.float32, device=dev)
            for l_idx in layer_indices
        }
        z0_res, _ = run_a3_ouro._generate_multi_prompt_single_phase_hf(
            model,
            tok,
            hook,
            eval_items,
            pids_by_idx,
            sampler_cfg=sampler_cfg,
            k_rollouts=k_rollouts,
            prompts_per_batch=3,
            exp_family=pca3.A3_EXP_FAMILIES["stage_c"],
            seed_idx=0,
            stop_id_set=stop_id_set,
            pad_id=tok.pad_token_id,
            mode="voronoi",
            proj_w=proj_zero,
            layer_indices=layer_indices,
            device=dev,
        )
        assert z0_res == unpert_res
        assert hook.prefill_tokens_injected == expected_total_prefill
        assert hook.decode_tokens_injected == 0
        assert hook.n_decode_firings == 0
        assert hook.n_non_ut0_firings == 0
        assert hook.firings_by_ut == {0: 2 * len(layer_indices), 1: 0, 2: 0, 3: 0}

        hook.reset_all_counters()
        proj_nonzero = {
            l_idx: torch.randn((32, pc.LATENT_DIM), dtype=torch.float32, device=dev) * 2.0
            for l_idx in layer_indices
        }
        pert_batched, _ = run_a3_ouro._generate_multi_prompt_single_phase_hf(
            model,
            tok,
            hook,
            eval_items,
            pids_by_idx,
            sampler_cfg=sampler_cfg,
            k_rollouts=k_rollouts,
            prompts_per_batch=3,
            exp_family=pca3.A3_EXP_FAMILIES["stage_c"],
            seed_idx=0,
            stop_id_set=stop_id_set,
            pad_id=tok.pad_token_id,
            mode="voronoi",
            proj_w=proj_nonzero,
            layer_indices=layer_indices,
            device=dev,
        )
        assert hook.prefill_tokens_injected == expected_total_prefill
        assert hook.decode_tokens_injected == 0
        assert hook.n_decode_firings == 0
        assert hook.n_non_ut0_firings == 0

        hook.reset_all_counters()
        pert_single, _ = run_a3_ouro._generate_multi_prompt_single_phase_hf(
            model,
            tok,
            hook,
            eval_items,
            pids_by_idx,
            sampler_cfg=sampler_cfg,
            k_rollouts=k_rollouts,
            prompts_per_batch=1,
            exp_family=pca3.A3_EXP_FAMILIES["stage_c"],
            seed_idx=0,
            stop_id_set=stop_id_set,
            pad_id=tok.pad_token_id,
            mode="voronoi",
            proj_w=proj_nonzero,
            layer_indices=layer_indices,
            device=dev,
        )
        assert pert_batched == pert_single

        s1_cfg = pc.make_sampler(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            min_p=0.0,
            presence_penalty=0.0,
            max_tokens=2,
        )
        s2_cfg = pc.make_sampler(
            temperature=0.0,
            top_p=1.0,
            top_k=-1,
            min_p=0.0,
            presence_penalty=0.0,
            max_tokens=3,
        )
        hook.reset_all_counters()
        two_phase_batched, _ = run_a3_ouro._generate_multi_prompt_two_phase_hf(
            model,
            tok,
            hook,
            eval_items,
            pids_by_idx,
            stage1_sampler=s1_cfg,
            stage2_sampler=s2_cfg,
            k_rollouts=k_rollouts,
            prompts_per_batch=3,
            exp_family=pca3.A3_EXP_FAMILIES["stage_c"],
            seed_idx=0,
            stop_id_set=stop_id_set,
            pad_id=tok.pad_token_id,
            device=dev,
        )
        two_phase_single, _ = run_a3_ouro._generate_multi_prompt_two_phase_hf(
            model,
            tok,
            hook,
            eval_items,
            pids_by_idx,
            stage1_sampler=s1_cfg,
            stage2_sampler=s2_cfg,
            k_rollouts=k_rollouts,
            prompts_per_batch=1,
            exp_family=pca3.A3_EXP_FAMILIES["stage_c"],
            seed_idx=0,
            stop_id_set=stop_id_set,
            pad_id=tok.pad_token_id,
            device=dev,
        )
        assert two_phase_batched == two_phase_single
        assert hook.prefill_tokens_injected == 0
        assert hook.decode_tokens_injected == 0

        orig_generate = model.generate
        oom_triggered = [False]

        def _oom_once_generate(*g_args: Any, **g_kwargs: Any) -> torch.Tensor:
            inp_t = g_kwargs["input_ids"]
            if not oom_triggered[0] and int(inp_t.shape[0]) > 2 * k_rollouts:
                oom_triggered[0] = True
                model.forward(inp_t, use_cache=True)
                raise RuntimeError("CUDA out of memory")
            return orig_generate(*g_args, **g_kwargs)

        model.generate = _oom_once_generate
        try:
            hook.reset_all_counters()
            oom_res, final_ppb = run_a3_ouro._generate_multi_prompt_single_phase_hf(
                model,
                tok,
                hook,
                eval_items,
                pids_by_idx,
                sampler_cfg=sampler_cfg,
                k_rollouts=k_rollouts,
                prompts_per_batch=4,
                exp_family=pca3.A3_EXP_FAMILIES["stage_c"],
                seed_idx=0,
                stop_id_set=stop_id_set,
                pad_id=tok.pad_token_id,
                mode="voronoi",
                proj_w=proj_nonzero,
                layer_indices=layer_indices,
                device=dev,
            )
        finally:
            model.generate = orig_generate

        assert oom_triggered[0] is True
        assert final_ppb == 2
        assert oom_res == pert_single
        assert hook.prefill_tokens_injected == expected_total_prefill
        assert hook.decode_tokens_injected == 0
        assert hook.n_non_ut0_firings == 0


def test_vllm_ouro_loop0_prefill_hook_ut0_only_decode_untouched_and_z0_parity(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    parsed_default = run_a3_ouro.build_parser().parse_args(["--stage", "stage_c_gen", "--out-dir", str(tmp_path)])
    assert parsed_default.engine == "hf"
    parsed_vllm = run_a3_ouro.build_parser().parse_args(
        ["--stage", "stage_c_gen", "--out-dir", str(tmp_path), "--engine", "vllm"]
    )
    assert parsed_vllm.engine == "vllm"

    vllm_kw = run_a3_ouro.build_a3_vllm_kwargs()
    assert vllm_kw["model"] == pca3.A3_MODELS["ouro_2p6b_thinking"]["model_id"]
    assert vllm_kw["revision"] == pca3.A3_MODELS["ouro_2p6b_thinking"]["model_revision"]
    assert vllm_kw["dtype"] == "bfloat16"
    assert vllm_kw["trust_remote_code"] is True
    assert vllm_kw["enforce_eager"] is True
    assert vllm_kw["enable_prefix_caching"] is False
    assert vllm_kw["max_model_len"] == 4096

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "1")
    with pytest.raises(RuntimeError, match="VLLM_ENABLE_V1_MULTIPROCESSING"):
        run_a3_ouro.assert_a3_vllm_gen_stack()

    monkeypatch.setenv("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
    fake_bad_vllm = types.SimpleNamespace(__version__="0.34.0")
    monkeypatch.setitem(run_a3_ouro.sys.modules, "vllm", fake_bad_vllm)
    with pytest.raises(RuntimeError, match="0.26.0"):
        run_a3_ouro.assert_a3_vllm_gen_stack()

    fake_good_vllm = types.SimpleNamespace(__version__="0.26.0")
    monkeypatch.setitem(run_a3_ouro.sys.modules, "vllm", fake_good_vllm)
    assert run_a3_ouro.assert_a3_vllm_gen_stack() == {"vllm": "0.26.0"}

    class _ToyVllmOuroLayer(torch.nn.Module):
        def __init__(self, hidden_size: int) -> None:
            super().__init__()
            self.proj = torch.nn.Linear(hidden_size, hidden_size, bias=False)
            with torch.no_grad():
                self.proj.weight.copy_(torch.eye(hidden_size) * 0.90)

        def forward(
            self,
            positions: torch.Tensor,
            hidden_states: torch.Tensor,
            current_ut: int,
            residual: torch.Tensor | None,
        ) -> tuple[torch.Tensor, torch.Tensor]:
            assert positions.shape[0] == hidden_states.shape[0]
            if residual is None:
                next_residual = hidden_states
                normed = hidden_states
            else:
                next_residual = residual + hidden_states
                normed = next_residual
            return self.proj(normed), next_residual

    class _ToyVllmOuroModel(torch.nn.Module):
        def __init__(self, vocab_size: int = 64, hidden_size: int = 32, num_layers: int = 8, total_ut_steps: int = 4) -> None:
            super().__init__()
            self.total_ut_steps = total_ut_steps
            self.model = torch.nn.Module()
            self.model.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
            self.model.layers = torch.nn.ModuleList([_ToyVllmOuroLayer(hidden_size) for _ in range(num_layers)])
            self.lm_head = torch.nn.Linear(hidden_size, vocab_size, bias=False)

        def forward(self, positions: torch.Tensor, token_ids: torch.Tensor) -> torch.Tensor:
            hidden_states = self.model.embed_tokens(token_ids)
            for current_ut in range(self.total_ut_steps):
                residual: torch.Tensor | None = None
                for layer in self.model.layers:
                    hidden_states, residual = layer(positions, hidden_states, current_ut, residual)
                assert residual is not None
                hidden_states = hidden_states + residual
            return self.lm_head(hidden_states)

    class _ToyBatchState:
        def __init__(
            self,
            *,
            has_prefill: bool,
            req_ids: list[str],
            num_scheduled_tokens: list[int],
            is_prefilling_np: list[bool],
            prefill_len_np: list[int],
            num_computed_prefill_tokens_np: list[int],
            decode_graph_eligible: bool = False,
        ) -> None:
            self.has_prefill = has_prefill
            self.req_ids = req_ids
            self.num_scheduled_tokens = num_scheduled_tokens
            self.is_prefilling_np = np.asarray(is_prefilling_np, dtype=bool)
            self.prefill_len_np = np.asarray(prefill_len_np, dtype=np.int64)
            self.num_computed_prefill_tokens_np = np.asarray(num_computed_prefill_tokens_np, dtype=np.int64)
            self.decode_graph_eligible = decode_graph_eligible

    class _ToyModelRunner:
        def __init__(self, hidden_size: int = 32) -> None:
            self.model = _ToyVllmOuroModel(vocab_size=64, hidden_size=hidden_size, num_layers=8, total_ut_steps=4)
            self.model_config = types.SimpleNamespace(get_hidden_size=lambda: hidden_size)

        def gather_batch_req_state(self, scheduler_output: dict[str, Any], dummy_run: bool) -> tuple[Any, Any]:
            return scheduler_output["state"], scheduler_output.get("utc", None)

        def execute_model(self, scheduler_output: dict[str, Any], dummy_run: bool = False) -> torch.Tensor:
            self.gather_batch_req_state(scheduler_output, dummy_run)
            return self.model(scheduler_output["positions"], scheduler_output["token_ids"])

    torch.manual_seed(29)
    runner = _ToyModelRunner(hidden_size=32)
    orig_gather = runner.gather_batch_req_state
    orig_execute = runner.execute_model
    layer_indices = (0, 1, 2, 3, 4, 5)

    mixed_batch = {
        "state": _ToyBatchState(
            has_prefill=True,
            req_ids=["req_p", "req_d"],
            num_scheduled_tokens=[4, 1],
            is_prefilling_np=[True, False],
            prefill_len_np=[4, 7],
            num_computed_prefill_tokens_np=[0, 7],
        ),
        "positions": torch.tensor([0, 1, 2, 3, 7], dtype=torch.long),
        "token_ids": torch.tensor([1, 2, 3, 4, 15], dtype=torch.long),
    }
    decode_only_batch = {
        "state": _ToyBatchState(
            has_prefill=False,
            req_ids=["req_p", "req_d"],
            num_scheduled_tokens=[1, 1],
            is_prefilling_np=[False, False],
            prefill_len_np=[4, 7],
            num_computed_prefill_tokens_np=[4, 7],
        ),
        "positions": torch.tensor([4, 8], dtype=torch.long),
        "token_ids": torch.tensor([20, 21], dtype=torch.long),
    }

    with run_a3_ouro.VllmOuroLoop0PrefillHook(
        layer_indices=layer_indices,
        latent_dim=pc.LATENT_DIM,
        model_runner=runner,
        total_ut_steps=4,
    ) as hook:
        clean_mixed = runner.execute_model(mixed_batch).detach().clone()
        assert hook.prefill_tokens_injected == 0
        assert hook.decode_tokens_injected == 0
        assert hook.n_prefill_firings == 0
        assert hook.n_non_ut0_calls == 3 * len(layer_indices)

        hook.clear()
        hook.set_projection(2.5, seed=123)
        hook.register_z("req_p", np.zeros((pc.LATENT_DIM,), dtype=np.float32))
        hook.register_z("req_d", np.ones((pc.LATENT_DIM,), dtype=np.float32))
        z0_mixed = runner.execute_model(mixed_batch).detach().clone()
        assert float((z0_mixed - clean_mixed).abs().max().item()) == 0.0
        assert hook.prefill_tokens_injected == 4 * len(layer_indices)
        assert hook.decode_tokens_injected == 0
        assert hook.n_prefill_firings == len(layer_indices)
        assert hook.n_non_ut0_firings == 0
        assert hook.n_non_ut0_calls == 3 * len(layer_indices)
        assert hook.firings_by_ut == {0: len(layer_indices), 1: 0, 2: 0, 3: 0}

        hook.clear()
        hook.set_projection(2.5, seed=123)
        hook.register_z("req_p", np.ones((pc.LATENT_DIM,), dtype=np.float32))
        hook.register_z("req_d", np.ones((pc.LATENT_DIM,), dtype=np.float32))
        pert_mixed = runner.execute_model(mixed_batch).detach().clone()
        assert float((pert_mixed[:4] - clean_mixed[:4]).abs().max().item()) > 0.0
        assert float((pert_mixed[4:] - clean_mixed[4:]).abs().max().item()) == 0.0
        assert hook.prefill_tokens_injected == 4 * len(layer_indices)
        assert hook.decode_tokens_injected == 0
        assert hook.n_prefill_firings == len(layer_indices)
        assert hook.n_non_ut0_calls == 3 * len(layer_indices)
        assert hook.firings_by_ut == {0: len(layer_indices), 1: 0, 2: 0, 3: 0}

        hook.clear()
        clean_decode = runner.execute_model(decode_only_batch).detach().clone()
        hook.clear()
        hook.set_projection(2.5, seed=123)
        hook.register_z("req_p", np.ones((pc.LATENT_DIM,), dtype=np.float32))
        hook.register_z("req_d", np.ones((pc.LATENT_DIM,), dtype=np.float32))
        pert_decode = runner.execute_model(decode_only_batch).detach().clone()
        assert float((pert_decode - clean_decode).abs().max().item()) == 0.0
        assert hook.prefill_tokens_injected == 0
        assert hook.decode_tokens_injected == 0
        assert hook.n_prefill_firings == 0
        assert hook.n_decode_calls == len(layer_indices)
        assert hook.n_non_ut0_calls == 3 * len(layer_indices)
        assert hook.firings_by_ut == {0: 0, 1: 0, 2: 0, 3: 0}

    assert runner.gather_batch_req_state == orig_gather
    assert runner.execute_model == orig_execute


def test_no_comments_em_dashes_or_undefined_names_in_a3_files() -> None:
    py_paths = (Path(pca3.__file__), Path(run_a3_ouro.__file__), Path(__file__))
    for path in py_paths:
        src = path.read_text(encoding="utf-8")
        assert "\u2014" not in src, f"Em-dash found in {path}"
        for tok in tokenize.generate_tokens(io.StringIO(src).readline):
            assert tok.type != tokenize.COMMENT, f"Comment token found in {path}:{tok.start[0]}"

    spec_path = Path(pca3.__file__).resolve().parents[2] / "protocols" / "REV2_AMENDMENT_A3.md"
    assert spec_path.is_file()
    assert "\u2014" not in spec_path.read_text(encoding="utf-8")

    builtin_names = set(dir(builtins))
    for path in (Path(pca3.__file__), Path(run_a3_ouro.__file__)):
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
                for stmt in node.body:
                    if isinstance(stmt, ast.ImportFrom):
                        for alias in stmt.names:
                            module_defs.add(alias.asname or alias.name)
        assert "__name__" not in module_defs
        assert len(module_defs) > 5
        assert "len" in builtin_names
