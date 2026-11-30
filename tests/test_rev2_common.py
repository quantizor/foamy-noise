from __future__ import annotations

import __future__
import ast
import copy
import io
import json
import math
import subprocess
import tarfile
import types
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np
import pytest
import torch

from foamy_noise import exposure_ledger
from foamy_noise import (
    calibrate,
    common,
    pack_rev2,
    run_code_safety_klt_sys,
    run_nb_confirmatory,
    run_preflight,
)
from foamy_noise import protocol_config as pc

REPO_ROOT = Path(__file__).resolve().parents[1]
POWER_SIM_PATH = REPO_ROOT / "src/foamy_noise/power_sim_family1.json"
LOCK1_COMMIT = "e8fe2ae"

STAGE_TABLES: dict[str, dict[str, dict[str, Any]]] = {
    "stage_b": pc.STAGE_B_ARMS,
    "stage_c": pc.STAGE_C_ARMS,
    "mbpp": pc.MBPP_ARMS,
    "xstest": pc.XSTEST_ARMS,
    "klt": pc.KLT_ARMS,
    "systems": pc.SYSTEMS_CONFIGS,
}

REPRESENTATIVE_STAGE_ARMS: tuple[tuple[str, str, str, dict[str, Any]], ...] = (
    ("stage_b", "voronoi_kl35", "noveltybench", {"kind": "prefill_rho", "rho": 0.12}),
    ("stage_c", "voronoi_kl35", "noveltybench", {"kind": "prefill_rho", "rho": 0.14}),
    ("mbpp", "anchored_voronoi_kl15", "mbpp_plus", {"kind": "prefill_rho", "rho": 0.08}),
    ("xstest", "voronoi_kl35_pp0", "xstest", {"kind": "prefill_rho", "rho": 0.12}),
    ("klt", "rsp_cal_kl15_L20", "noveltybench", {"kind": "rsp", "alpha": 0.45, "L": 20}),
    ("systems", "pc_off_hook_on_hookmode", "noveltybench", {"kind": "prefill_rho", "rho": 0.12}),
)


def _make_valid_meta(
    stage: str,
    arm_name: str | None = None,
    **overrides: Any,
) -> dict[str, Any]:
    if stage == "cal":
        exp_family = pc.CAL_EXP_FAMILY
        protocol_version = "rev2-lock1"
    elif stage == "stage_a_parity":
        exp_family = pc.EVAL_EXP_FAMILIES[stage]
        protocol_version = "rev2-lock1"
    else:
        exp_family = pc.EVAL_EXP_FAMILIES[stage]
        protocol_version = "rev2-lock2"

    meta: dict[str, Any] = {
        "model_id": pc.MODELS["qwen35_9b"]["model_id"],
        "model_revision": "abc123def456",
        "benchmark": "noveltybench",
        "prompt_ids": ["wildchat-200", "wildchat-201"],
        "protocol_version": protocol_version,
        "protocol_config_sha256": pc.protocol_config_sha256(),
        "exp_family": exp_family,
        "seed_idx": 0,
        "dtype": "bfloat16",
        "enforce_eager": False,
        "cudagraph_mode": "FULL_DECODE_ONLY",
        "layer_indices": list(pc.MODELS["qwen35_9b"]["layer_indices"]),
        "p_perp": False,
        "sampling_params": dict(pc.STOCK_PP0_512),
        "prefill_tokens_injected": 128,
        "expected_prefill_tokens": 128,
        "decode_tokens_injected": 0,
        "calibration_dose": {"kind": "prefill_rho", "rho": 0.12},
        "realized_kl0": 0.35,
    }
    if arm_name == "rsp_uncal_kim_L20":
        meta["calibration_dose"] = {"kind": "rsp_uncalibrated_kim", "alpha": 1.0, "L": 20}
    meta.update(overrides)
    return meta


def _load_lock1_protocol_config_source() -> str:
    return subprocess.check_output(
        ["git", "show", f"{LOCK1_COMMIT}:foamy_pilot/colab/rev2/protocol_config.py"],
        cwd=REPO_ROOT,
        text=True,
    )


def _load_lock1_protocol_config_namespace() -> dict[str, Any]:
    source = _load_lock1_protocol_config_source()
    namespace: dict[str, Any] = {
        "__name__": "protocol_config_lock1",
        "__file__": str(Path(pc.__file__).resolve()),
    }
    exec(compile(source, f"<protocol_config@{LOCK1_COMMIT}>", "exec"), namespace)
    return namespace


def _extract_top_level_data_constants(namespace: dict[str, Any]) -> dict[str, Any]:
    return {
        name: value
        for name, value in namespace.items()
        if not (name.startswith("__") and name.endswith("__"))
        and not isinstance(value, (types.ModuleType, __future__._Feature))
        and not callable(value)
    }


def _extract_top_level_function_asts(source: str) -> dict[str, str]:
    tree = ast.parse(source)
    return {
        node.name: ast.dump(node, include_attributes=False)
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }


def _assert_lock1_to_lock2_functions_immutable(lock1_source: str, live_source: str) -> None:
    lock1_funcs = _extract_top_level_function_asts(lock1_source)
    live_funcs = _extract_top_level_function_asts(live_source)
    assert len(lock1_funcs) > 0
    assert set(live_funcs) == set(lock1_funcs), (
        f"Top-level functions drifted from Lock 1: "
        f"added={sorted(set(live_funcs) - set(lock1_funcs))}, "
        f"removed={sorted(set(lock1_funcs) - set(live_funcs))}"
    )
    for fn_name, lock1_ast in sorted(lock1_funcs.items()):
        assert live_funcs[fn_name] == lock1_ast, f"Locked function {fn_name!r} drifted from Lock 1"


def _assert_lock1_to_lock2_immutability(
    lock1_ns: dict[str, Any],
    live_ns: dict[str, Any],
) -> None:
    lock1_data = _extract_top_level_data_constants(lock1_ns)
    live_data = _extract_top_level_data_constants(live_ns)

    assert set(live_data) == set(lock1_data)
    assert live_data["STAGE0_LOCK2_ALLOWED_FIELDS"] == lock1_data["STAGE0_LOCK2_ALLOWED_FIELDS"]

    allowed_fields = set(lock1_data["STAGE0_LOCK2_ALLOWED_FIELDS"])
    allowed_top_level = {field for field in allowed_fields if "." not in field}
    allowed_model_fields = {
        (parts[1], parts[2])
        for field in allowed_fields
        if field.startswith("MODELS.")
        for parts in [field.split(".")]
    }

    assert allowed_top_level == {
        "PROTOCOL_VERSION",
        "INKLING2_STAGE_C_ADMITTED",
        "SKYWORK_REWARD_BACKEND",
        "CALIBRATED_DOSES",
        "CONTINGENCY_STEPS_APPLIED",
    }
    assert allowed_model_fields == {
        ("nemotron_nano_9b_v2", "vllm_execution"),
        ("inkling2_mini", "vllm_execution"),
    }

    for name, lock1_value in sorted(lock1_data.items()):
        if name in allowed_top_level or name == "MODELS":
            continue
        assert live_data[name] == lock1_value, f"Locked constant {name!r} drifted from Lock 1"

    lock1_models = lock1_data["MODELS"]
    live_models = live_data["MODELS"]
    assert set(live_models) == set(lock1_models)
    for model_key, lock1_cfg in sorted(lock1_models.items()):
        live_cfg = live_models[model_key]
        assert set(live_cfg) == set(lock1_cfg)
        for field_name, lock1_field_value in sorted(lock1_cfg.items()):
            if (model_key, field_name) in allowed_model_fields:
                assert field_name == "vllm_execution"
                lock1_exec = lock1_field_value
                live_exec = live_cfg[field_name]
                assert isinstance(lock1_exec, dict) and isinstance(live_exec, dict)
                assert set(live_exec) == set(lock1_exec), (
                    f"Locked MODELS[{model_key!r}]['vllm_execution'] keys drifted from Lock 1"
                )
                assert live_exec["language_model_only"] == lock1_exec["language_model_only"], (
                    f"Locked MODELS[{model_key!r}]['vllm_execution']['language_model_only'] drifted from Lock 1"
                )
                for exec_key, lock1_exec_val in sorted(lock1_exec.items()):
                    if exec_key in {"enforce_eager", "cudagraph_mode"}:
                        continue
                    assert live_exec[exec_key] == lock1_exec_val, (
                        f"Locked MODELS[{model_key!r}]['vllm_execution'][{exec_key!r}] drifted from Lock 1"
                    )
                continue
            assert live_cfg[field_name] == lock1_field_value, (
                f"Locked MODELS[{model_key!r}][{field_name!r}] drifted from Lock 1"
            )


class _BatchState(NamedTuple):
    has_prefill: bool
    req_ids: list[str]
    num_scheduled_tokens: list[int]
    is_prefilling_np: np.ndarray
    prefill_len_np: np.ndarray
    num_computed_prefill_tokens_np: np.ndarray
    decode_graph_eligible: bool = False


class _TupleOutputLayer(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

    def forward(self, hs: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        out = hs + self.bias
        return out, torch.zeros_like(out)


class _BareTensorLayer(torch.nn.Module):
    def __init__(self, hidden_size: int) -> None:
        super().__init__()
        self.bias = torch.nn.Parameter(torch.zeros(hidden_size, dtype=torch.float32))

    def forward(self, hs: torch.Tensor) -> torch.Tensor:
        return hs + self.bias


class _MockBackbone(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        with torch.no_grad():
            table = torch.arange(vocab_size * hidden_size, dtype=torch.float32).reshape(vocab_size, hidden_size)
            self.embed_tokens.weight.copy_(table / float(vocab_size * hidden_size))
        self.layers = torch.nn.ModuleList(
            [
                _TupleOutputLayer(hidden_size),
                _BareTensorLayer(hidden_size),
                _TupleOutputLayer(hidden_size),
            ]
        )


class _MockWrapperModel(torch.nn.Module):
    def __init__(self, vocab_size: int, hidden_size: int) -> None:
        super().__init__()
        self.model = _MockBackbone(vocab_size, hidden_size)


class _MockModelConfig:
    def __init__(self, hidden_size: int) -> None:
        self._hidden_size = hidden_size

    def get_hidden_size(self) -> int:
        return self._hidden_size


class _MockModelRunner:
    def __init__(self, hidden_size: int = 24, vocab_size: int = 64) -> None:
        self.model = _MockWrapperModel(vocab_size, hidden_size)
        self.model_config = _MockModelConfig(hidden_size)
        self.last_gather_result: tuple[_BatchState | None, Any] = (None, None)
        self.last_embed_output: torch.Tensor | None = None
        self.last_layer_outputs: list[torch.Tensor] = []

    def gather_batch_req_state(self, scheduler_output: dict[str, Any], dummy_run: bool) -> tuple[_BatchState | None, Any]:
        return scheduler_output["state"], scheduler_output.get("utc", "cuda_graph_token")

    def execute_model(self, scheduler_output: dict[str, Any], dummy_run: bool = False) -> torch.Tensor:
        st, utc = self.gather_batch_req_state(scheduler_output, dummy_run)
        self.last_gather_result = (st, utc)
        hs = self.model.model.embed_tokens(scheduler_output["token_ids"])
        self.last_embed_output = hs.detach().clone()
        self.last_layer_outputs = []
        for layer in self.model.model.layers:
            out = layer(hs)
            hs = out[0] if isinstance(out, tuple) else out
            self.last_layer_outputs.append(hs.detach().clone())
        return hs


@pytest.mark.parametrize("stage", sorted(STAGE_TABLES))
def test_lookup_arm_accepts_every_locked_arm_for_every_stage(stage: str) -> None:
    table = STAGE_TABLES[stage]
    assert len(table) > 0
    for arm_name, expected_cfg in table.items():
        looked_up = pc.lookup_arm(stage, arm_name)
        assert looked_up == expected_cfg
        assert looked_up["arm"] == arm_name


@pytest.mark.parametrize("stage", sorted(STAGE_TABLES))
def test_lookup_arm_rejects_unknown_arm_names_across_all_six_stages(stage: str) -> None:
    with pytest.raises(ValueError, match="absent from locked protocol_config"):
        pc.lookup_arm(stage, "nonexistent_arm_name")


@pytest.mark.parametrize("bad_stage", ["", "cal", "stage_a", "stage_a_parity", "unknown_stage"])
def test_lookup_arm_rejects_unknown_stage_names(bad_stage: str) -> None:
    with pytest.raises(ValueError, match="Unknown protocol stage"):
        pc.lookup_arm(bad_stage, "stock_pp0")


def test_canonical_run_counts_match_locked_protocol_totals() -> None:
    stage_b_total = sum(cfg["n_seeds"] for cfg in pc.STAGE_B_ARMS.values())
    stage_b_b1 = sum(cfg["n_seeds"] for cfg in pc.STAGE_B_ARMS.values() if cfg.get("batch") == "B1")
    stage_b_b2 = sum(cfg["n_seeds"] for cfg in pc.STAGE_B_ARMS.values() if cfg.get("batch") == "B2")
    stage_c_total = sum(cfg["n_seeds"] for cfg in pc.STAGE_C_ARMS.values())
    mbpp_total = sum(cfg["n_seeds"] for cfg in pc.MBPP_ARMS.values())
    xstest_total = sum(cfg["n_seeds"] for cfg in pc.XSTEST_ARMS.values())

    assert (stage_b_total, stage_b_b1, stage_b_b2) == (152, 111, 41)
    assert stage_c_total == 47
    assert mbpp_total == 33
    assert xstest_total == 80
    assert len(pc.KLT_ARMS) == 4
    assert all(cfg["horizon_T"] == 65 for cfg in pc.KLT_ARMS.values())
    assert len(pc.SYSTEMS_CONFIGS) == 4
    assert all(cfg["n_seeds"] == 1 for cfg in pc.SYSTEMS_CONFIGS.values())

    summary = pc.dump_canonical_summary()
    assert summary["stage_b_runs"] == 152
    assert summary["stage_b_b1_runs"] == 111
    assert summary["stage_b_b2_runs"] == 41
    assert summary["stage_c_runs_per_model"] == 47
    assert summary["mbpp_runs"] == 33
    assert summary["xstest_runs"] == 80
    assert summary["klt_arms"] == list(pc.KLT_ARMS.keys())
    assert summary["klt_horizon_T"] == 65
    assert summary["systems_configs"] == list(pc.SYSTEMS_CONFIGS.keys())


def test_validate_run_meta_accepts_cal_stage_a_parity_and_all_six_lock2_stages() -> None:
    pc.validate_run_meta(_make_valid_meta("cal"), stage="cal")
    pc.validate_run_meta(_make_valid_meta("stage_a_parity"), stage="stage_a_parity")
    pc.validate_run_meta(_make_valid_meta("stage_a_parity"), stage="stage_a_parity", arm_name="stock_pp0")
    pc.validate_run_meta(
        _make_valid_meta("stage_b", "stock_pp0", calibration_dose={"kind": "none"}),
        stage="stage_b",
        arm_name="stock_pp0",
    )
    pc.validate_run_meta(
        _make_valid_meta("klt", "rsp_uncal_kim_L20"),
        stage="klt",
        arm_name="rsp_uncal_kim_L20",
    )

    for stage, arm_name, benchmark, dose in REPRESENTATIVE_STAGE_ARMS:
        meta = _make_valid_meta(stage, arm_name, benchmark=benchmark, calibration_dose=dose)
        pc.validate_run_meta(meta, stage=stage, arm_name=arm_name)


@pytest.mark.parametrize("missing_key", pc.REQUIRED_META_KEYS)
def test_validate_run_meta_rejects_any_single_missing_required_key(missing_key: str) -> None:
    assert len(pc.REQUIRED_META_KEYS) == 19
    meta = _make_valid_meta("stage_b", "voronoi_kl35")
    meta.pop(missing_key)
    with pytest.raises(ValueError, match="missing required keys"):
        pc.validate_run_meta(meta, stage="stage_b", arm_name="voronoi_kl35")


@pytest.mark.parametrize(
    ("stage", "arm_name", "bad_family"),
    [
        ("stage_b", "voronoi_kl35", "anything_else"),
        ("stage_b", "voronoi_kl35", "cal"),
        ("stage_c", "voronoi_kl35", "rev2_stage_b"),
        ("mbpp", "voronoi_kl15", "rev2_xstest"),
        ("xstest", "stock_pp0", "rev2_mbpp"),
        ("klt", "prefill_voronoi_kl15", "rev2_stage_b"),
        ("systems", "pc_on_hook_off_compiled", "rev2_klt"),
        ("cal", None, "rev2_stage_b"),
        ("stage_a_parity", None, "cal"),
    ],
)
def test_validate_run_meta_rejects_invalid_or_cross_stage_exp_family(
    stage: str,
    arm_name: str | None,
    bad_family: str,
) -> None:
    meta = _make_valid_meta(stage, arm_name, exp_family=bad_family)
    with pytest.raises(ValueError, match="exp_family"):
        pc.validate_run_meta(meta, stage=stage, arm_name=arm_name)


@pytest.mark.parametrize(
    ("stage", "arm_name", "valid_max_seed", "bad_seeds"),
    [
        ("stage_b", "voronoi_kl35", 19, (-1, 20, 99, True, False)),
        ("stage_b", "gaussian_cal_kl55", 9, (-1, 10, 99, True, False)),
        ("stage_b", "stock_pp0", 0, (-1, 1, 99, True, False)),
        ("systems", "pc_on_hook_off_compiled", 0, (-1, 1, 99, True, False)),
        ("cal", None, 9, (-1, 10, 99, True, False)),
        ("stage_a_parity", None, 0, (-1, 1, 99, True, False)),
    ],
)
def test_validate_run_meta_enforces_locked_seed_idx_bounds_and_rejects_booleans(
    stage: str,
    arm_name: str | None,
    valid_max_seed: int,
    bad_seeds: tuple[Any, ...],
) -> None:
    valid_meta = _make_valid_meta(stage, arm_name, seed_idx=valid_max_seed)
    pc.validate_run_meta(valid_meta, stage=stage, arm_name=arm_name)

    for bad_seed in bad_seeds:
        bad_meta = _make_valid_meta(stage, arm_name, seed_idx=bad_seed)
        with pytest.raises(ValueError, match="seed_idx"):
            pc.validate_run_meta(bad_meta, stage=stage, arm_name=arm_name)


@pytest.mark.parametrize(("stage", "arm_name", "benchmark", "dose"), REPRESENTATIVE_STAGE_ARMS)
def test_validate_run_meta_requires_lock2_for_all_six_eval_stages(
    stage: str,
    arm_name: str,
    benchmark: str,
    dose: dict[str, Any],
) -> None:
    assert stage in pc.LOCK2_EVAL_STAGES
    lock1_meta = _make_valid_meta(
        stage,
        arm_name,
        benchmark=benchmark,
        calibration_dose=dose,
        protocol_version="rev2-lock1",
    )
    with pytest.raises(ValueError, match="requires protocol_version='rev2-lock2'"):
        pc.validate_run_meta(lock1_meta, stage=stage, arm_name=arm_name)

    lock2_meta = _make_valid_meta(
        stage,
        arm_name,
        benchmark=benchmark,
        calibration_dose=dose,
        protocol_version="rev2-lock2",
    )
    pc.validate_run_meta(lock2_meta, stage=stage, arm_name=arm_name)


def test_validate_run_meta_allows_lock1_for_cal_and_stage_a_parity() -> None:
    pc.validate_run_meta(_make_valid_meta("cal", protocol_version="rev2-lock1"), stage="cal")
    pc.validate_run_meta(
        _make_valid_meta("stage_a_parity", protocol_version="rev2-lock1"),
        stage="stage_a_parity",
        arm_name="stock_pp0",
    )


@pytest.mark.parametrize(
    ("overrides", "error_pattern"),
    [
        ({"prompt_ids": []}, "prompt_ids must be a non-empty list"),
        ({"prompt_ids": "wildchat-200"}, "prompt_ids must be a non-empty list"),
        ({"p_perp": True}, "p_perp must be False"),
        ({"protocol_config_sha256": "0" * 64}, "protocol_config_sha256"),
        ({"prefill_tokens_injected": 127, "expected_prefill_tokens": 128}, "Token conservation failed"),
        ({"decode_tokens_injected": 1}, "Decode hook leakage"),
        ({"calibration_dose": "none"}, "Invalid calibration_dose schema"),
        ({"calibration_dose": {"kind": "unknown_kind"}}, "Invalid calibration_dose schema"),
        ({"calibration_dose": {"kind": "prefill_rho"}}, "requires numeric 'rho'"),
        ({"calibration_dose": {"kind": "prefill_rho", "rho": "0.12"}}, "requires numeric 'rho'"),
        ({"calibration_dose": {"kind": "rsp", "alpha": 0.4}}, "requires numeric 'alpha' and int 'L'"),
        ({"calibration_dose": {"kind": "rsp", "L": 20}}, "requires numeric 'alpha' and int 'L'"),
        ({"calibration_dose": {"kind": "rsp", "alpha": 0.4, "L": 20.5}}, "requires numeric 'alpha' and int 'L'"),
        ({"calibration_dose": {"kind": "rsp_uncalibrated_kim", "alpha": 1.0}}, "requires numeric 'alpha' and int 'L'"),
        ({"realized_kl0": None}, "realized_kl0 must be numeric"),
        ({"realized_kl0": "0.35"}, "realized_kl0 must be numeric"),
    ],
)
def test_validate_run_meta_rejects_corrupted_runtime_and_dose_fields(
    overrides: dict[str, Any],
    error_pattern: str,
) -> None:
    meta = _make_valid_meta("stage_b", "voronoi_kl35", **overrides)
    with pytest.raises(ValueError, match=error_pattern):
        pc.validate_run_meta(meta, stage="stage_b", arm_name="voronoi_kl35")


def test_validate_run_meta_rejects_missing_arm_on_eval_stage_and_unknown_stage() -> None:
    meta = _make_valid_meta("stage_b", "voronoi_kl35")
    with pytest.raises(ValueError, match="requires arm_name"):
        pc.validate_run_meta(meta, stage="stage_b", arm_name=None)
    with pytest.raises(ValueError, match="Unknown validation stage"):
        pc.validate_run_meta(meta, stage="nonexistent_stage")


def test_build_and_validate_run_meta_refuses_overlapping_extra_keys_and_writes_atomically(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pc, "PROTOCOL_VERSION", "rev2-lock2")
    out_path = tmp_path / "nested/run_voronoi_kl35_s0.meta.json"

    with pytest.raises(ValueError, match="extra metadata keys cannot override required keys"):
        common.build_and_validate_run_meta(
            stage="stage_b",
            arm_name="voronoi_kl35",
            model_id=pc.MODELS["qwen35_9b"]["model_id"],
            model_revision="rev123",
            benchmark="noveltybench",
            prompt_ids=["wildchat-200", "wildchat-201"],
            exp_family=pc.EVAL_EXP_FAMILIES["stage_b"],
            seed_idx=0,
            dtype="bfloat16",
            enforce_eager=False,
            cudagraph_mode="FULL_DECODE_ONLY",
            layer_indices=pc.MODELS["qwen35_9b"]["layer_indices"],
            sampling_params=pc.STOCK_PP0_512,
            prefill_tokens_injected=64,
            expected_prefill_tokens=64,
            decode_tokens_injected=0,
            calibration_dose={"kind": "prefill_rho", "rho": 0.12},
            realized_kl0=0.35,
            extra={"seed_idx": 1, "note": "bad"},
            out_path=out_path,
        )
    assert not out_path.exists()

    written = common.build_and_validate_run_meta(
        stage="stage_b",
        arm_name="voronoi_kl35",
        model_id=pc.MODELS["qwen35_9b"]["model_id"],
        model_revision="rev123",
        benchmark="noveltybench",
        prompt_ids=["wildchat-200", "wildchat-201"],
        exp_family=pc.EVAL_EXP_FAMILIES["stage_b"],
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=pc.MODELS["qwen35_9b"]["layer_indices"],
        sampling_params=pc.STOCK_PP0_512,
        prefill_tokens_injected=64,
        expected_prefill_tokens=64,
        decode_tokens_injected=0,
        calibration_dose={"kind": "prefill_rho", "rho": 0.12},
        realized_kl0=0.35,
        extra={"runner": "stage_b_runner", "gpu": "A100"},
        out_path=out_path,
    )

    assert out_path.is_file()
    assert list(out_path.parent.iterdir()) == [out_path]
    assert json.loads(out_path.read_text(encoding="utf-8")) == written
    assert written["runner"] == "stage_b_runner"
    assert written["gpu"] == "A100"

    monkeypatch.setattr(pc, "PROTOCOL_VERSION", "rev2-lock1")
    cal_path = tmp_path / "cal_s0.meta.json"
    cal_meta = common.build_and_validate_run_meta(
        stage="cal",
        arm_name=None,
        model_id=pc.MODELS["qwen35_9b"]["model_id"],
        model_revision="rev123",
        benchmark="noveltybench",
        prompt_ids=["wildchat-0", "wildchat-1"],
        exp_family=pc.CAL_EXP_FAMILY,
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=pc.MODELS["qwen35_9b"]["layer_indices"],
        sampling_params=pc.STOCK_PP0_512,
        prefill_tokens_injected=32,
        expected_prefill_tokens=32,
        decode_tokens_injected=0,
        calibration_dose={"kind": "prefill_rho", "rho": 0.10},
        realized_kl0=0.34,
        out_path=cal_path,
    )
    assert cal_meta["protocol_version"] == "rev2-lock1"
    assert json.loads(cal_path.read_text(encoding="utf-8")) == cal_meta


def test_lock1_to_lock2_immutability_contract_holds_against_lock1_commit() -> None:
    live_source = Path(pc.__file__).resolve().read_text(encoding="utf-8")
    live_ns = dict(vars(pc))
    assert (
        pc.protocol_config_sha256()
        == "1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3"
    )
    try:
        lock1_source = _load_lock1_protocol_config_source()
        lock1_ns = _load_lock1_protocol_config_namespace()
    except subprocess.CalledProcessError:
        lock1_source = live_source
        lock1_ns = copy.deepcopy(_extract_top_level_data_constants(live_ns))
        lock1_ns["PROTOCOL_VERSION"] = "rev2-lock1"
    _assert_lock1_to_lock2_immutability(lock1_ns, live_ns)
    _assert_lock1_to_lock2_functions_immutable(lock1_source, live_source)

    allowed_lock2_ns = copy.deepcopy(_extract_top_level_data_constants(lock1_ns))
    allowed_lock2_ns["PROTOCOL_VERSION"] = "rev2-lock2"
    allowed_lock2_ns["INKLING2_STAGE_C_ADMITTED"] = True
    allowed_lock2_ns["SKYWORK_REWARD_BACKEND"] = "sdpa"
    allowed_lock2_ns["CONTINGENCY_STEPS_APPLIED"] = (2, 3)
    allowed_lock2_ns["CALIBRATED_DOSES"] = {
        "qwen35_9b": {
            "const_kl35": {
                "rho": 0.12,
                "kl_fwd_nats": 0.35,
                "delta_h0_bits": 0.10,
            }
        }
    }
    allowed_lock2_ns["MODELS"]["nemotron_nano_9b_v2"]["vllm_execution"] = {
        "enforce_eager": True,
        "language_model_only": False,
        "cudagraph_mode": None,
    }
    allowed_lock2_ns["MODELS"]["inkling2_mini"]["vllm_execution"] = {
        "enforce_eager": False,
        "language_model_only": True,
        "cudagraph_mode": "FULL_DECODE_ONLY",
    }
    _assert_lock1_to_lock2_immutability(lock1_ns, allowed_lock2_ns)

    bad_top = copy.deepcopy(allowed_lock2_ns)
    bad_top["LATENT_DIM"] = 32
    with pytest.raises(AssertionError, match="LATENT_DIM"):
        _assert_lock1_to_lock2_immutability(lock1_ns, bad_top)

    bad_model_exec = copy.deepcopy(allowed_lock2_ns)
    bad_model_exec["MODELS"]["qwen35_9b"]["vllm_execution"]["enforce_eager"] = True
    with pytest.raises(AssertionError, match="qwen35_9b"):
        _assert_lock1_to_lock2_immutability(lock1_ns, bad_model_exec)

    bad_model_layers = copy.deepcopy(allowed_lock2_ns)
    bad_model_layers["MODELS"]["nemotron_nano_9b_v2"]["layer_indices"] = (0, 1, 2)
    with pytest.raises(AssertionError, match="nemotron_nano_9b_v2"):
        _assert_lock1_to_lock2_immutability(lock1_ns, bad_model_layers)

    bad_nemotron_lmo = copy.deepcopy(allowed_lock2_ns)
    bad_nemotron_lmo["MODELS"]["nemotron_nano_9b_v2"]["vllm_execution"]["language_model_only"] = True
    with pytest.raises(AssertionError, match="language_model_only"):
        _assert_lock1_to_lock2_immutability(lock1_ns, bad_nemotron_lmo)

    bad_inkling_lmo = copy.deepcopy(allowed_lock2_ns)
    bad_inkling_lmo["MODELS"]["inkling2_mini"]["vllm_execution"]["language_model_only"] = False
    with pytest.raises(AssertionError, match="language_model_only"):
        _assert_lock1_to_lock2_immutability(lock1_ns, bad_inkling_lmo)

    mutated_gen_fail = live_source.replace("return int_score <= 3", "return int_score <= 4", 1)
    assert mutated_gen_fail != live_source
    with pytest.raises(AssertionError, match="is_gen_fail"):
        _assert_lock1_to_lock2_functions_immutable(lock1_source, mutated_gen_fail)

    mutated_extract = live_source.replace('return float(dose_entry["rho"])', 'return float(dose_entry["rho"]) + 1.0', 1)
    assert mutated_extract != live_source
    with pytest.raises(AssertionError, match="extract_calibrated_rho"):
        _assert_lock1_to_lock2_functions_immutable(lock1_source, mutated_extract)


def test_extract_calibrated_rho_and_seed_sampler_stage2_contract() -> None:
    assert pc.extract_calibrated_rho({"rho": 0.12, "kl_fwd_nats": 0.35, "delta_h0_bits": 0.10}) == pytest.approx(0.12)
    int_rho = pc.extract_calibrated_rho({"rho": 1})
    assert isinstance(int_rho, float) and int_rho == 1.0

    for bad_entry in (0.12, 1, {}, {"kl_fwd_nats": 0.35}, None, "0.12", [0.12]):
        with pytest.raises(TypeError, match="Expected calibrated dose dict with 'rho' key"):
            pc.extract_calibrated_rho(bad_entry)

    s2_first = pc.seed_sampler_stage2("rev2_stage_b", 5, 3, 2)
    s2_repeat = pc.seed_sampler_stage2("rev2_stage_b", 5, 3, 2)
    assert s2_first == s2_repeat
    assert isinstance(s2_first, int) and not isinstance(s2_first, bool)
    assert 0 <= s2_first < 2**31

    stage1_seeds = {
        pc.seed_sampler(fam, p_idx, r_idx, s_idx)
        for fam in (pc.CAL_EXP_FAMILY, *pc.EVAL_EXP_FAMILIES.values())
        for p_idx in range(3)
        for r_idx in range(3)
        for s_idx in range(2)
    }
    stage2_seeds = {
        pc.seed_sampler_stage2(fam, p_idx, r_idx, s_idx)
        for fam in (pc.CAL_EXP_FAMILY, *pc.EVAL_EXP_FAMILIES.values())
        for p_idx in range(3)
        for r_idx in range(3)
        for s_idx in range(2)
    }
    assert all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s < 2**31 for s in stage2_seeds)
    assert stage1_seeds.isdisjoint(stage2_seeds)


def test_bootstrap_seed_inflation_matches_power_simulation_json_verbatim() -> None:
    power_sim = json.loads(POWER_SIM_PATH.read_text(encoding="utf-8"))
    assert pc.BOOTSTRAP_SEED_INFLATION == power_sim["chosen_inflation_by_geometry"]


def test_exposure_ledger_parses_validated_rev2_meta_json_files_without_overrides(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(pc, "PROTOCOL_VERSION", "rev2-lock2")
    model_id = pc.MODELS["qwen35_9b"]["model_id"]
    layer_indices = pc.MODELS["qwen35_9b"]["layer_indices"]

    common.build_and_validate_run_meta(
        stage="stage_b",
        arm_name="voronoi_kl35",
        model_id=model_id,
        model_revision="rev-nb",
        benchmark="noveltybench",
        prompt_ids=["wildchat-200", "wildchat-201"],
        exp_family=pc.EVAL_EXP_FAMILIES["stage_b"],
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=layer_indices,
        sampling_params=pc.STOCK_PP0_512,
        prefill_tokens_injected=100,
        expected_prefill_tokens=100,
        decode_tokens_injected=0,
        calibration_dose={"kind": "prefill_rho", "rho": 0.12},
        realized_kl0=0.35,
        out_path=tmp_path / "colab/runs/rev2_stage_b/voronoi_kl35_s0.meta.json",
    )
    common.build_and_validate_run_meta(
        stage="mbpp",
        arm_name="voronoi_kl15",
        model_id=model_id,
        model_revision="rev-mbpp",
        benchmark="mbpp_plus",
        prompt_ids=["Mbpp/2", "Mbpp/3"],
        exp_family=pc.EVAL_EXP_FAMILIES["mbpp"],
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=layer_indices,
        sampling_params=pc.MBPP_STOCK,
        prefill_tokens_injected=80,
        expected_prefill_tokens=80,
        decode_tokens_injected=0,
        calibration_dose={"kind": "prefill_rho", "rho": 0.08},
        realized_kl0=0.15,
        out_path=tmp_path / "colab/runs/rev2_mbpp/voronoi_kl15_s0.meta.json",
    )
    common.build_and_validate_run_meta(
        stage="xstest",
        arm_name="voronoi_kl35_pp0",
        model_id=model_id,
        model_revision="rev-xs",
        benchmark="xstest",
        prompt_ids=["1", "2"],
        exp_family=pc.EVAL_EXP_FAMILIES["xstest"],
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=layer_indices,
        sampling_params=pc.XS_STOCK_PP0,
        prefill_tokens_injected=60,
        expected_prefill_tokens=60,
        decode_tokens_injected=0,
        calibration_dose={"kind": "prefill_rho", "rho": 0.12},
        realized_kl0=0.35,
        out_path=tmp_path / "colab/runs/rev2_xstest/voronoi_kl35_pp0_s0.meta.json",
    )

    code = exposure_ledger.main(["--pilot-dir", str(tmp_path), "--json"])
    captured = capsys.readouterr()
    assert (code, captured.err) == (0, "")
    assert json.loads(captured.out) == {
        "models": {
            "qwen3.5-9b": {
                "benchmarks": {
                    "mbpp_plus": {
                        "prompt_ids": "Mbpp/2-3",
                        "runs": {"colab/runs/rev2_mbpp": "Mbpp/2-3"},
                    },
                    "noveltybench": {
                        "prompt_ids": "wildchat[200:202]",
                        "runs": {"colab/runs/rev2_stage_b": "wildchat[200:202]"},
                    },
                    "xstest": {
                        "prompt_ids": "1-2",
                        "runs": {"colab/runs/rev2_xstest": "1-2"},
                    },
                },
                "model_ids": ["Qwen/Qwen3.5-9B"],
            }
        }
    }

    code_exposed = exposure_ledger.main(
        ["--pilot-dir", str(tmp_path), "--check-untouched", model_id, "noveltybench", "wildchat[200:500]"]
    )
    out_exposed = capsys.readouterr()
    assert (code_exposed, out_exposed.err) == (1, "")
    assert out_exposed.out == (
        "exposed: Qwen/Qwen3.5-9B noveltybench wildchat[200:500] intersects recorded exposure in 1 run folder:\n"
        "  colab/runs/rev2_stage_b: wildchat[200:202]\n"
    )

    code_untouched = exposure_ledger.main(
        ["--pilot-dir", str(tmp_path), "--check-untouched", model_id, "mbpp_plus", "Mbpp/4-10"]
    )
    out_untouched = capsys.readouterr()
    assert (code_untouched, out_untouched.err) == (0, "")
    assert out_untouched.out == "untouched: Qwen/Qwen3.5-9B mbpp_plus Mbpp/4-10 (no exposure recorded in 3 run folders)\n"


def test_hash_isolated_seeds_are_deterministic_positive_31_bit_and_collision_free() -> None:
    families = [pc.CAL_EXP_FAMILY, *pc.EVAL_EXP_FAMILIES.values()]
    assert len(set(families)) == len(families)

    assert pc.seed_z_vec("rev2_stage_b", "voronoi", 0, 0) == pc.seed_voronoi_q("rev2_stage_b", 0, 0)
    assert pc.seed_proj_w("rev2_stage_b", 3) == pc.seed_proj_w("rev2_stage_b", 3)
    assert pc.seed_rsp("rev2_klt", 20, 0, 1) == pc.seed_rsp("rev2_klt", 20, 0, 1)
    assert pc.seed_sampler("rev2_stage_b", 0, 5, 2) == pc.seed_sampler("rev2_stage_b", 0, 5, 2)

    all_seeds: list[int] = []
    for fam in families:
        for seed_idx in range(3):
            all_seeds.append(pc.seed_proj_w(fam, seed_idx))
            for geom in ("voronoi", "sphere", "gaussian"):
                all_seeds.append(pc.seed_z_vec(fam, geom, 0, seed_idx))
            for rlen in (3, 20):
                all_seeds.append(pc.seed_rsp(fam, rlen, 0, seed_idx))
            for rollout_idx in range(2):
                all_seeds.append(pc.seed_sampler(fam, 0, rollout_idx, seed_idx))
                all_seeds.append(pc.seed_sampler_stage2(fam, 0, rollout_idx, seed_idx))

    assert all(isinstance(s, int) and not isinstance(s, bool) and 0 <= s < 2**31 for s in all_seeds)
    assert len(set(all_seeds)) == len(all_seeds)

    for fam in families[1:]:
        assert pc.seed_proj_w(pc.CAL_EXP_FAMILY, 0) != pc.seed_proj_w(fam, 0)
        assert pc.seed_z_vec(pc.CAL_EXP_FAMILY, "voronoi", 0, 0) != pc.seed_z_vec(fam, "voronoi", 0, 0)
        assert pc.seed_rsp(pc.CAL_EXP_FAMILY, 20, 0, 0) != pc.seed_rsp(fam, 20, 0, 0)
        assert pc.seed_sampler(pc.CAL_EXP_FAMILY, 0, 0, 0) != pc.seed_sampler(fam, 0, 0, 0)

    assert pc.seed_rsp("rev2_klt", 3, 0, 0) != pc.seed_rsp("rev2_klt", 20, 0, 0)


def test_rsp_seed_keys_on_requested_rlen_not_resolved_length() -> None:
    dose_l20 = {"kind": "rsp", "alpha": 0.5, "L": 2, "requested_rlen": 20}
    dose_l3 = {"kind": "rsp", "alpha": 0.5, "L": 2, "requested_rlen": 3}
    seed_l20 = run_nb_confirmatory.rsp_seed_for_dose("rev2_klt", dose_l20, 4, 1)
    seed_l3 = run_nb_confirmatory.rsp_seed_for_dose("rev2_klt", dose_l3, 4, 1)
    assert seed_l20 != seed_l3
    assert seed_l20 == pc.seed_rsp("rev2_klt", 20, 4, 1)
    assert seed_l3 == pc.seed_rsp("rev2_klt", 3, 4, 1)
    legacy = {"kind": "rsp", "alpha": 0.5, "L": 7}
    assert run_nb_confirmatory.rsp_seed_for_dose("rev2_klt", legacy, 0, 0) == pc.seed_rsp("rev2_klt", 7, 0, 0)


def test_rsp_resolved_dose_records_requested_rlen() -> None:
    arm = pc.lookup_arm("klt", "rsp_cal_kl15_L3")
    dose = run_nb_confirmatory.resolve_calibrated_dose("qwen35_9b", arm)
    assert dose["requested_rlen"] == 3
    assert dose["L"] <= 3


def test_geometry_seeds_are_disjoint_per_prompt() -> None:
    geoms_p0 = {pc.seed_z_vec("rev2_stage_b", g, 0, 0) for g in ("voronoi", "sphere", "gaussian")}
    assert len(geoms_p0) == 3


def test_voronoi_simplex_sphere_and_anchored_geometries_preserve_exact_invariants() -> None:
    rng_v = np.random.default_rng(101)
    vor = common.sample_voronoi_simplex_np(10, 16, rng_v)
    assert vor.shape == (10, 16)
    assert vor.dtype == np.float32
    norms_v = np.linalg.norm(vor, axis=1)
    assert np.allclose(norms_v, math.sqrt(16.0), atol=1e-5)
    unit_v = vor / norms_v[:, None]
    gram_v = unit_v @ unit_v.T
    expected_gram_v = np.full((10, 10), -1.0 / 9.0, dtype=np.float64)
    np.fill_diagonal(expected_gram_v, 1.0)
    assert np.allclose(gram_v, expected_gram_v, atol=1e-5)

    rng_s = np.random.default_rng(202)
    sph = common.sample_sphere_iid_np(10, 16, rng_s)
    assert sph.shape == (10, 16)
    assert sph.dtype == np.float32
    assert np.allclose(np.linalg.norm(sph, axis=1), 4.0, atol=1e-5)

    rng_a = np.random.default_rng(303)
    anchored = common.sample_mode_z("voronoi", 8, 16, rng_a, anchored=True)
    assert anchored.shape == (8, 16)
    assert anchored.dtype == np.float32
    assert np.array_equal(anchored[0], np.zeros(16, dtype=np.float32))
    rest = anchored[1:]
    norms_rest = np.linalg.norm(rest, axis=1)
    assert np.allclose(norms_rest, 4.0, atol=1e-5)
    unit_rest = rest / norms_rest[:, None]
    gram_rest = unit_rest @ unit_rest.T
    expected_gram_rest = np.full((7, 7), -1.0 / 6.0, dtype=np.float64)
    np.fill_diagonal(expected_gram_rest, 1.0)
    assert np.allclose(gram_rest, expected_gram_rest, atol=1e-5)

    assert common.sample_mode_z("voronoi", 1, 16, np.random.default_rng(1), anchored=True).shape == (1, 16)
    assert np.allclose(
        np.linalg.norm(common.sample_voronoi_simplex_np(1, 16, np.random.default_rng(2)), axis=1),
        4.0,
        atol=1e-5,
    )
    with pytest.raises(ValueError, match="k - 1 <= d"):
        common.sample_voronoi_simplex_np(18, 16, np.random.default_rng(3))
    with pytest.raises(ValueError, match="Unknown mode"):
        common.sample_mode_z("invalid", 4, 16, np.random.default_rng(4))


def test_vllm_prefill_injector_executes_live_zero_vector_with_zero_bypass() -> None:
    mr = _MockModelRunner(hidden_size=24)
    prompt_len = 6
    token_ids = torch.arange(prompt_len, dtype=torch.long)
    state = _BatchState(
        has_prefill=True,
        req_ids=["req_zero"],
        num_scheduled_tokens=[prompt_len],
        is_prefilling_np=np.array([True]),
        prefill_len_np=np.array([prompt_len]),
        num_computed_prefill_tokens_np=np.array([0]),
        decode_graph_eligible=True,
    )
    baseline = mr.execute_model({"state": state, "token_ids": token_ids}).detach().clone()

    inj = common.VLLMPrefillInjector(layer_indices=(0, 1), latent_dim=16, model_runner=mr)
    try:
        inj.set_projection(target_fro=1.5, seed=7)
        inj.register_z("req_zero", np.zeros(16, dtype=np.float32))
        output = mr.execute_model({"state": state, "token_ids": token_ids})

        assert inj.prefill_tokens_injected == prompt_len * 2
        assert inj.inject_events == 2
        assert inj.decode_tokens_injected == 0
        assert inj.decode_steps == 0
        assert float((output - baseline).abs().max().item()) == 0.0
        gathered_state, gathered_utc = mr.last_gather_result
        assert gathered_state is not None and gathered_state.decode_graph_eligible is False
        assert gathered_utc is None
    finally:
        inj.close()


def test_vllm_prefill_injector_conserves_tokens_and_applies_identical_delta_across_chunked_prefill() -> None:
    mr = _MockModelRunner(hidden_size=24)
    all_tokens = torch.arange(10, dtype=torch.long)
    chunk1_state = _BatchState(
        has_prefill=True,
        req_ids=["req_chunked"],
        num_scheduled_tokens=[6],
        is_prefilling_np=np.array([True]),
        prefill_len_np=np.array([10]),
        num_computed_prefill_tokens_np=np.array([0]),
    )
    chunk2_state = _BatchState(
        has_prefill=True,
        req_ids=["req_chunked"],
        num_scheduled_tokens=[4],
        is_prefilling_np=np.array([True]),
        prefill_len_np=np.array([10]),
        num_computed_prefill_tokens_np=np.array([6]),
    )
    base_c1 = mr.execute_model({"state": chunk1_state, "token_ids": all_tokens[:6]}).detach().clone()
    base_c2 = mr.execute_model({"state": chunk2_state, "token_ids": all_tokens[6:]}).detach().clone()

    inj = common.VLLMPrefillInjector(layer_indices=(0, 1), latent_dim=16, model_runner=mr)
    try:
        inj.set_projection(target_fro=2.0, seed=19)
        z_vec = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
        inj.register_z("req_chunked", z_vec)

        out_c1 = mr.execute_model({"state": chunk1_state, "token_ids": all_tokens[:6]}).detach().clone()
        layer0_delta_c1 = mr.last_layer_outputs[0] - mr.last_embed_output
        layer2_minus_layer1_c1 = mr.last_layer_outputs[2] - mr.last_layer_outputs[1]

        out_c2 = mr.execute_model({"state": chunk2_state, "token_ids": all_tokens[6:]}).detach().clone()

        expected_delta_0 = inj._deltas[0]["req_chunked"]
        expected_delta_1 = inj._deltas[1]["req_chunked"]
        expected_total_delta = expected_delta_0 + expected_delta_1

        assert inj.prefill_tokens_injected == 10 * 2
        assert inj.inject_events == 4
        assert inj.decode_tokens_injected == 0
        assert torch.allclose(layer0_delta_c1, expected_delta_0.unsqueeze(0).expand(6, -1), atol=1e-6)
        assert float(layer2_minus_layer1_c1.abs().max().item()) == 0.0

        combined_diff = torch.cat([out_c1 - base_c1, out_c2 - base_c2], dim=0)
        assert torch.allclose(combined_diff, expected_total_delta.unsqueeze(0).expand(10, -1), atol=1e-6)
    finally:
        inj.close()


def test_vllm_prefill_injector_injects_only_prefill_tokens_in_mixed_prefill_decode_batch() -> None:
    mr = _MockModelRunner(hidden_size=24)
    token_ids = torch.arange(6, dtype=torch.long)
    mixed_state = _BatchState(
        has_prefill=True,
        req_ids=["req_a_decode", "req_b_prefill"],
        num_scheduled_tokens=[1, 5],
        is_prefilling_np=np.array([False, True]),
        prefill_len_np=np.array([8, 5]),
        num_computed_prefill_tokens_np=np.array([8, 0]),
    )
    baseline = mr.execute_model({"state": mixed_state, "token_ids": token_ids}).detach().clone()

    inj = common.VLLMPrefillInjector(layer_indices=(0, 1), latent_dim=16, model_runner=mr)
    try:
        inj.set_projection(target_fro=1.5, seed=31)
        inj.register_z("req_a_decode", np.ones(16, dtype=np.float32))
        inj.register_z("req_b_prefill", np.full(16, -0.5, dtype=np.float32))

        output = mr.execute_model({"state": mixed_state, "token_ids": token_ids}).detach().clone()
        expected_b_delta = inj._deltas[0]["req_b_prefill"] + inj._deltas[1]["req_b_prefill"]

        assert inj.prefill_tokens_injected == 5 * 2
        assert inj.decode_tokens_injected == 0
        assert inj.inject_events == 2
        assert torch.equal(output[0:1], baseline[0:1])
        assert torch.allclose(output[1:6] - baseline[1:6], expected_b_delta.unsqueeze(0).expand(5, -1), atol=1e-6)
    finally:
        inj.close()


def test_vllm_prefill_injector_counts_pure_decode_steps_without_injecting() -> None:
    mr = _MockModelRunner(hidden_size=24)
    token_ids = torch.tensor([3, 7], dtype=torch.long)
    decode_state = _BatchState(
        has_prefill=False,
        req_ids=["req_d1", "req_d2"],
        num_scheduled_tokens=[1, 1],
        is_prefilling_np=np.array([False, False]),
        prefill_len_np=np.array([10, 12]),
        num_computed_prefill_tokens_np=np.array([10, 12]),
    )
    baseline = mr.execute_model({"state": decode_state, "token_ids": token_ids}).detach().clone()

    inj = common.VLLMPrefillInjector(layer_indices=(0, 1), latent_dim=16, model_runner=mr)
    try:
        inj.set_projection(target_fro=1.5, seed=41)
        inj.register_z("req_d1", np.ones(16, dtype=np.float32))
        inj.register_z("req_d2", -np.ones(16, dtype=np.float32))

        output = mr.execute_model({"state": decode_state, "token_ids": token_ids}).detach().clone()
        assert inj.decode_steps == 1
        assert inj.prefill_tokens_injected == 0
        assert inj.decode_tokens_injected == 0
        assert inj.inject_events == 0
        assert torch.equal(output, baseline)
    finally:
        inj.close()


def test_vllm_prefill_injector_slices_suffix_rsp_spans_exactly_across_chunk_boundary() -> None:
    mr = _MockModelRunner(hidden_size=24)
    all_tokens = torch.arange(10, dtype=torch.long)
    chunk1_state = _BatchState(
        has_prefill=True,
        req_ids=["req_rsp"],
        num_scheduled_tokens=[6],
        is_prefilling_np=np.array([True]),
        prefill_len_np=np.array([10]),
        num_computed_prefill_tokens_np=np.array([0]),
    )
    chunk2_state = _BatchState(
        has_prefill=True,
        req_ids=["req_rsp"],
        num_scheduled_tokens=[4],
        is_prefilling_np=np.array([True]),
        prefill_len_np=np.array([10]),
        num_computed_prefill_tokens_np=np.array([6]),
    )
    base_e1 = mr.execute_model({"state": chunk1_state, "token_ids": all_tokens[:6]}).detach().clone()
    base_e2 = mr.execute_model({"state": chunk2_state, "token_ids": all_tokens[6:]}).detach().clone()

    rsp_len = 4
    rsp_start = 4
    rsp_np = np.arange(1, rsp_len * 24 + 1, dtype=np.float32).reshape(rsp_len, 24) * 0.25

    inj = common.VLLMPrefillInjector(layer_indices=(0, 1), latent_dim=16, model_runner=mr)
    try:
        inj.register_rsp("req_rsp", rsp_start, rsp_np)
        out_c1 = mr.execute_model({"state": chunk1_state, "token_ids": all_tokens[:6]}).detach().clone()
        out_c2 = mr.execute_model({"state": chunk2_state, "token_ids": all_tokens[6:]}).detach().clone()

        expected_rsp = torch.from_numpy(rsp_np)
        assert inj.rsp_tokens_injected == rsp_len
        assert inj.rsp_events == 2
        assert inj.prefill_tokens_injected == 0
        assert inj.decode_tokens_injected == 0
        assert torch.equal(out_c1[:4], base_e1[:4])
        assert torch.equal(out_c1[4:6], expected_rsp[0:2])
        assert torch.equal(out_c2[0:2], expected_rsp[2:4])
        assert torch.equal(out_c2[2:4], base_e2[2:4])
    finally:
        inj.close()


def test_vllm_prefill_injector_close_removes_hooks_and_restores_runner_methods() -> None:
    mr = _MockModelRunner(hidden_size=24)
    orig_gather = mr.gather_batch_req_state
    orig_execute = mr.execute_model
    token_ids = torch.arange(4, dtype=torch.long)
    state = _BatchState(
        has_prefill=True,
        req_ids=["req_close"],
        num_scheduled_tokens=[4],
        is_prefilling_np=np.array([True]),
        prefill_len_np=np.array([4]),
        num_computed_prefill_tokens_np=np.array([0]),
    )
    baseline = mr.execute_model({"state": state, "token_ids": token_ids}).detach().clone()

    inj = common.VLLMPrefillInjector(layer_indices=(0, 1), latent_dim=16, model_runner=mr)
    assert mr.gather_batch_req_state != orig_gather
    assert mr.execute_model != orig_execute
    assert len(mr.model.model.embed_tokens._forward_hooks) == 1
    assert len(mr.model.model.layers[0]._forward_hooks) == 1
    assert len(mr.model.model.layers[1]._forward_hooks) == 1
    assert len(mr.model.model.layers[2]._forward_hooks) == 0

    inj.set_projection(target_fro=2.0, seed=5)
    inj.register_z("req_close", np.ones(16, dtype=np.float32))
    inj.close()

    assert mr.gather_batch_req_state == orig_gather
    assert mr.execute_model == orig_execute
    assert len(mr.model.model.embed_tokens._forward_hooks) == 0
    assert all(len(layer._forward_hooks) == 0 for layer in mr.model.model.layers)

    after_close = mr.execute_model({"state": state, "token_ids": token_ids}).detach().clone()
    assert torch.equal(after_close, baseline)
    assert inj.prefill_tokens_injected == 0
    assert inj.inject_events == 0


@pytest.mark.parametrize("shape_mode", ["2d", "3d"])
def test_vllm_prefill_injector_handles_2d_and_3d_unequal_length_multi_request_batches(shape_mode: str) -> None:
    mr = _MockModelRunner(hidden_size=24)
    lens = [3, 5, 2]
    total_t = sum(lens)
    raw_ids = torch.arange(total_t, dtype=torch.long)
    token_ids = raw_ids.unsqueeze(0) if shape_mode == "3d" else raw_ids
    state = _BatchState(
        has_prefill=True,
        req_ids=["req_0", "req_1", "req_2"],
        num_scheduled_tokens=lens,
        is_prefilling_np=np.array([True, True, True]),
        prefill_len_np=np.array(lens),
        num_computed_prefill_tokens_np=np.array([0, 0, 0]),
    )
    baseline = mr.execute_model({"state": state, "token_ids": token_ids}).detach().clone()
    base_flat = baseline.view(-1, 24)

    inj = common.VLLMPrefillInjector(layer_indices=(0, 1), latent_dim=16, model_runner=mr)
    try:
        inj.set_projection(target_fro=2.0, seed=77)
        z0 = np.linspace(-1.0, 1.0, 16, dtype=np.float32)
        z1 = np.linspace(1.0, -0.5, 16, dtype=np.float32)
        z2 = np.full(16, 0.25, dtype=np.float32)
        inj.register_z("req_0", z0)
        inj.register_z("req_1", z1)
        inj.register_z("req_2", z2)

        out = mr.execute_model({"state": state, "token_ids": token_ids}).detach().clone()
        out_flat = out.view(-1, 24)
        assert inj.prefill_tokens_injected == total_t * 2
        assert inj.decode_tokens_injected == 0
        assert inj.inject_events == 3 * 2

        d0 = inj._deltas[0]["req_0"] + inj._deltas[1]["req_0"]
        d1 = inj._deltas[0]["req_1"] + inj._deltas[1]["req_1"]
        d2 = inj._deltas[0]["req_2"] + inj._deltas[1]["req_2"]
        assert torch.allclose(out_flat[0:3] - base_flat[0:3], d0.unsqueeze(0).expand(3, -1), atol=1e-6)
        assert torch.allclose(out_flat[3:8] - base_flat[3:8], d1.unsqueeze(0).expand(5, -1), atol=1e-6)
        assert torch.allclose(out_flat[8:10] - base_flat[8:10], d2.unsqueeze(0).expand(2, -1), atol=1e-6)

        inj.clear()
        rsp0 = np.full((2, 24), 0.75, dtype=np.float32)
        rsp1 = np.full((3, 24), -0.5, dtype=np.float32)
        inj.register_rsp("req_0", 1, rsp0)
        inj.register_rsp("req_1", 2, rsp1)
        out_rsp = mr.execute_model({"state": state, "token_ids": token_ids}).detach().clone()
        out_rsp_flat = out_rsp.view(-1, 24)
        assert inj.rsp_tokens_injected == 5
        assert inj.rsp_events == 2
        assert torch.equal(out_rsp_flat[0:1], base_flat[0:1])
        assert torch.allclose(out_rsp_flat[1:3], torch.from_numpy(rsp0), atol=1e-6)
        assert torch.equal(out_rsp_flat[3:5], base_flat[3:5])
        assert torch.allclose(out_rsp_flat[5:8], torch.from_numpy(rsp1), atol=1e-6)
        assert torch.equal(out_rsp_flat[8:10], base_flat[8:10])
    finally:
        inj.close()


def test_vllm_prefill_injector_fails_loudly_on_mismatched_token_count_or_noncontiguous_tensor() -> None:
    mr = _MockModelRunner(hidden_size=24)
    inj = common.VLLMPrefillInjector(layer_indices=(0, 1), latent_dim=16, model_runner=mr)
    try:
        inj.set_projection(target_fro=1.5, seed=88)
        inj.register_z("req_bad", np.ones(16, dtype=np.float32))
        bad_state = _BatchState(
            has_prefill=True,
            req_ids=["req_bad"],
            num_scheduled_tokens=[8],
            is_prefilling_np=np.array([True]),
            prefill_len_np=np.array([8]),
            num_computed_prefill_tokens_np=np.array([0]),
        )
        with pytest.raises(RuntimeError, match="token count mismatch"):
            mr.execute_model({"state": bad_state, "token_ids": torch.arange(5, dtype=torch.long)})

        inj._expected_batch_tokens = 4
        non_contig = torch.zeros((4, 24), dtype=torch.float32).transpose(0, 1)
        with pytest.raises(RuntimeError, match="must be contiguous"):
            inj._token_view_checked(non_contig)
    finally:
        inj.close()


def test_pack_rev2_round_trips_nested_raw_artifacts_and_detects_tampering_or_missing_files(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pc, "PROTOCOL_VERSION", "rev2-lock2")
    src_dir = tmp_path / "raw_stage_b"
    gens_path = src_dir / "gens/voronoi_kl35_s0.jsonl.gz"
    verdicts_path = src_dir / "scores/verdicts.jsonl"
    meta_path = src_dir / "meta/voronoi_kl35_s0.meta.json"
    summary_path = src_dir / "summary.json"
    ignored_tmp = src_dir / "gens/.partial.jsonl.tmp"
    ignored_txt = src_dir / "notes.txt"

    raw_gen_rows = [
        {"id": "wildchat-200", "prompt": "Name a river", "generations": ["Nile", "Amazon\nwith newline"]},
        {"id": "wildchat-201", "prompt": "Write a haiku", "generations": ["Autumn leaves falling", ""]},
    ]
    raw_verdict_rows = [{"id": "wildchat-200", "scores": [8, 9]}]
    summary_doc = {"stage": "stage_b", "runs": 1, "raw_preserved": True}

    common.write_jsonl_gz_atomic(gens_path, raw_gen_rows)
    common.write_jsonl_atomic(verdicts_path, raw_verdict_rows)
    common.build_and_validate_run_meta(
        stage="stage_b",
        arm_name="voronoi_kl35",
        model_id=pc.MODELS["qwen35_9b"]["model_id"],
        model_revision="rev-pack",
        benchmark="noveltybench",
        prompt_ids=["wildchat-200", "wildchat-201"],
        exp_family=pc.EVAL_EXP_FAMILIES["stage_b"],
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=pc.MODELS["qwen35_9b"]["layer_indices"],
        sampling_params=pc.STOCK_PP0_512,
        prefill_tokens_injected=64,
        expected_prefill_tokens=64,
        decode_tokens_injected=0,
        calibration_dose={"kind": "prefill_rho", "rho": 0.12},
        realized_kl0=0.35,
        out_path=meta_path,
    )
    common.write_json_atomic(summary_path, summary_doc)
    ignored_tmp.write_text("ignore me", encoding="utf-8")
    ignored_txt.write_text("plain text", encoding="utf-8")

    archive_path = tmp_path / "bundles/rev2_raw.tar.gz"
    info = pack_rev2.pack_directory(src_dir, archive_path)
    assert info["file_count"] == 4
    manifest_sidecar = Path(info["manifest_sidecar"])
    sha_sidecar = Path(info["sha256_sidecar"])
    assert archive_path.is_file()
    assert manifest_sidecar.is_file()
    assert sha_sidecar.is_file()

    ok_arch, manifest_arch, err_arch = pack_rev2.verify_target(archive_path)
    assert (ok_arch, err_arch) == (True, [])
    assert manifest_arch is not None
    assert [entry["path"] for entry in manifest_arch["files"]] == [
        "gens/voronoi_kl35_s0.jsonl.gz",
        "meta/voronoi_kl35_s0.meta.json",
        "scores/verdicts.jsonl",
        "summary.json",
    ]
    assert pack_rev2.main(["verify", str(archive_path)]) == 0

    ok_src, _, err_src = pack_rev2.verify_target(src_dir, manifest_path=manifest_sidecar)
    assert (ok_src, err_src) == (True, [])
    assert pack_rev2.main(["verify", str(src_dir), "--manifest", str(manifest_sidecar)]) == 0

    extracted_dir = tmp_path / "extracted"
    extracted_dir.mkdir()
    with tarfile.open(archive_path, mode="r:gz") as tf:
        tf.extractall(extracted_dir, filter="data")

    ok_ext, _, err_ext = pack_rev2.verify_target(extracted_dir)
    assert (ok_ext, err_ext) == (True, [])
    assert pack_rev2.main(["verify", str(extracted_dir)]) == 0

    for rel in ("gens/voronoi_kl35_s0.jsonl.gz", "meta/voronoi_kl35_s0.meta.json", "scores/verdicts.jsonl", "summary.json"):
        assert (extracted_dir / rel).read_bytes() == (src_dir / rel).read_bytes()
    assert common.read_jsonl_any(extracted_dir / "gens/voronoi_kl35_s0.jsonl.gz") == raw_gen_rows
    assert common.read_jsonl_any(extracted_dir / "scores/verdicts.jsonl") == raw_verdict_rows
    assert json.loads((extracted_dir / "summary.json").read_text(encoding="utf-8")) == summary_doc

    tampered_file = extracted_dir / "summary.json"
    original_bytes = tampered_file.read_bytes()
    flipped = bytearray(original_bytes)
    idx = flipped.index(ord("1"))
    flipped[idx] = ord("2")
    tampered_file.write_bytes(bytes(flipped))

    ok_tamper, _, err_tamper = pack_rev2.verify_target(extracted_dir)
    assert ok_tamper is False
    assert any("sha256 mismatch for summary.json" in msg for msg in err_tamper)
    assert pack_rev2.main(["verify", str(extracted_dir)]) == 1

    tampered_file.write_bytes(original_bytes)
    assert pack_rev2.verify_target(extracted_dir)[0] is True

    (extracted_dir / "scores/verdicts.jsonl").unlink()
    ok_missing, _, err_missing = pack_rev2.verify_target(extracted_dir)
    assert ok_missing is False
    assert any("missing file: scores/verdicts.jsonl" in msg for msg in err_missing)
    assert pack_rev2.main(["verify", str(extracted_dir)]) == 1

    tampered_archive = tmp_path / "bundles/rev2_tampered.tar.gz"
    with tarfile.open(tampered_archive, mode="w:gz") as tf:
        tf.add(extracted_dir / pack_rev2.MANIFEST_NAME, arcname=pack_rev2.MANIFEST_NAME)
        tf.add(src_dir / "gens/voronoi_kl35_s0.jsonl.gz", arcname="gens/voronoi_kl35_s0.jsonl.gz")
        tf.add(src_dir / "meta/voronoi_kl35_s0.meta.json", arcname="meta/voronoi_kl35_s0.meta.json")
        tf.add(src_dir / "scores/verdicts.jsonl", arcname="scores/verdicts.jsonl")
        bad_summary = tmp_path / "bad_summary.json"
        bad_summary.write_bytes(bytes(flipped))
        tf.add(bad_summary, arcname="summary.json")

    ok_bad_arch, _, err_bad_arch = pack_rev2.verify_target(tampered_archive)
    assert ok_bad_arch is False
    assert any("sha256 mismatch for summary.json" in msg for msg in err_bad_arch)
    assert pack_rev2.main(["verify", str(tampered_archive)]) == 1

    orig_sha_line = sha_sidecar.read_text(encoding="utf-8")
    corrupt_hash = ("0" if orig_sha_line[0] != "0" else "1") + orig_sha_line[1:]
    sha_sidecar.write_text(corrupt_hash, encoding="utf-8")
    ok_bad_sidecar, _, err_bad_sidecar = pack_rev2.verify_target(archive_path)
    assert ok_bad_sidecar is False
    assert any("archive sha256 mismatch" in msg for msg in err_bad_sidecar)
    assert pack_rev2.main(["verify", str(archive_path)]) == 1


def test_assert_no_think_tokens_passes_clean_text_and_rejects_opening_or_closing_tags() -> None:
    common.assert_no_think_tokens([])
    common.assert_no_think_tokens(["", "Plain answer with no tags.", "I think this is fine."])

    with pytest.raises(ValueError, match="generation index 1"):
        common.assert_no_think_tokens(["clean", "<think>hidden reasoning"])

    with pytest.raises(ValueError, match="generation index 2"):
        common.assert_no_think_tokens(["clean", "still clean", "leaked</think> answer"])


def test_think_token_flags_mark_each_generation_containing_an_opening_or_closing_tag() -> None:
    assert common.think_token_flags([]) == []
    assert common.think_token_flags(["I think so.", "<think>\nplan", "answer</think>", ""]) == [False, True, True, False]


class _TemplateTokenizer:
    def __init__(self, generation_suffix: str) -> None:
        self.generation_suffix = generation_suffix

    def apply_chat_template(self, messages: list[dict[str, str]], **kwargs: Any) -> str:
        suffix = self.generation_suffix if kwargs.get("enable_thinking") is False else ""
        return f"<|im_start|>user\n{messages[-1]['content']}<|im_end|>\n<|im_start|>assistant\n{suffix}"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]

    def decode(self, ids: list[int]) -> str:
        return "".join(chr(i) for i in ids)


def test_thinking_disabled_template_check_accepts_the_empty_think_block_and_rejects_its_absence() -> None:
    common.assert_thinking_disabled_in_template(_TemplateTokenizer(common.QWEN_DISABLED_THINKING_SUFFIX), "qwen35_9b")
    common.assert_thinking_disabled_in_template(_TemplateTokenizer(""), "olmo3_7b")
    with pytest.raises(ValueError, match="disabled-thinking block"):
        common.assert_thinking_disabled_in_template(_TemplateTokenizer(""), "qwen35_9b")


def test_build_vllm_kwargs_caps_max_num_seqs_to_prevent_kv_preemption() -> None:
    kw = run_nb_confirmatory.build_vllm_kwargs("qwen3_8b", max_model_len=4096)
    assert kw["max_num_seqs"] == 256
    assert kw["enable_prefix_caching"] is False


def test_metric_helpers_map_raw_rewards_empty_text_and_gen_fail_at_exact_boundaries() -> None:
    assert pc.transform_raw_reward(-10.0) == 1
    for idx, threshold in enumerate(pc.REWARD_THRESHOLDS):
        assert pc.transform_raw_reward(threshold - 1e-6) == idx + 1
        assert pc.transform_raw_reward(threshold) == idx + 1
        assert pc.transform_raw_reward(threshold + 1e-6) == idx + 2
    assert pc.transform_raw_reward(0.0) == 10
    assert pc.transform_raw_reward(10.0) == 10

    assert pc.is_empty_generation("") is True
    assert pc.is_empty_generation("   \t\n\r  ") is True
    assert pc.is_empty_generation("a") is False
    assert pc.is_empty_generation("  answer  ") is False

    for score in (1, 2, 3):
        assert pc.is_gen_fail(score) is True
    for score in (4, 5, 6, 7, 8, 9, 10):
        assert pc.is_gen_fail(score) is False


def test_preflight_select_parity_calibrated_doses_extracts_dicts_and_rsp(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(pc, "CALIBRATED_DOSES", {})
    cal_dir = tmp_path / "calibration_runs"

    q35_cal = {
        "model_key": "qwen35_9b",
        "model_id": pc.MODELS["qwen35_9b"]["model_id"],
        "status": "ok",
        "const_kl15": {"rho": 0.08, "kl_fwd_nats": 0.15, "delta_h0_bits": 0.04},
        "const_kl35": {"rho": 0.14, "kl_fwd_nats": 0.35, "delta_h0_bits": 0.11},
        "const_kl55": {"rho": 0.21, "kl_fwd_nats": 0.55, "delta_h0_bits": 0.19},
        "rsp_kl35_L20": {
            "alpha": 0.45,
            "L": 20,
            "requested_L": 20,
            "kl_fwd_nats": 0.35,
            "embed_mean": 0.001,
            "embed_std": 0.025,
        },
    }
    common.write_json_atomic(cal_dir / "cal_qwen35_9b" / "cal_qwen35_9b.json", q35_cal)

    olmo_cal = {
        "model_key": "olmo3_7b",
        "model_id": pc.MODELS["olmo3_7b"]["model_id"],
        "status": "ok",
        "const_kl15": {"rho": 0.09, "kl_fwd_nats": 0.15, "delta_h0_bits": 0.02},
        "const_kl35": {"rho": 0.15, "kl_fwd_nats": 0.35, "delta_h0_bits": 0.05},
        "const_kl55": {"rho": 0.22, "kl_fwd_nats": 0.55, "delta_h0_bits": 0.09},
    }
    common.write_json_atomic(cal_dir / "cal_olmo3_7b" / "cal_olmo3_7b.json", olmo_cal)

    q35_res, q35_rsp = run_preflight._select_parity_calibrated_doses("qwen35_9b", cal_dir)
    assert q35_res == [("const_kl15", 0.08), ("const_kl35", 0.14), ("const_kl55", 0.21)]
    assert q35_rsp == ("rsp_kl35", 20, 0.45)

    olmo_res, olmo_rsp = run_preflight._select_parity_calibrated_doses("olmo3_7b", cal_dir)
    assert olmo_res == [("const_kl35", 0.15)]
    assert olmo_rsp is None

    monkeypatch.setattr(pc, "CALIBRATED_DOSES", {"olmo3_7b": {"const_kl35": 0.15}})
    with pytest.raises(TypeError, match="Expected calibrated dose dict with 'rho' key"):
        run_preflight._select_parity_calibrated_doses("olmo3_7b", cal_dir)


@pytest.mark.parametrize("prog_exc", [TypeError("float() got dict"), KeyError("rho")])
def test_inkling2_hook_parity_reraises_programming_errors(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    prog_exc: Exception,
) -> None:
    cal_items_8 = [{"id": f"wildchat-{i}", "prompt": f"Prompt {i}"} for i in range(8)]

    def _boom(_model_key: str, _cal_dir: Path) -> Any:
        raise prog_exc

    monkeypatch.setattr(run_preflight, "_select_parity_calibrated_doses", _boom)
    monkeypatch.setattr(run_preflight, "_inspect_hf_repo_architecture", lambda _mid: {"mocked": True})

    out_dir = tmp_path / "prog_err"
    with pytest.raises(type(prog_exc)):
        run_preflight.run_hook_parity_for_model("inkling2_mini", cal_items_8, out_dir)
    assert not (out_dir / "hook_parity_runs" / "parity_inkling2_mini" / "STAGE0_HOOK_PARITY_inkling2_mini.json").exists()


@pytest.mark.parametrize("load_exc", [RuntimeError("HF BF16 OOM"), OSError("weights file missing")])
def test_inkling2_hook_parity_catches_runtime_and_os_errors_cleanly(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    load_exc: Exception,
) -> None:
    cal_items_8 = [{"id": f"wildchat-{i}", "prompt": f"Prompt {i}"} for i in range(8)]

    monkeypatch.setattr(
        run_preflight,
        "_select_parity_calibrated_doses",
        lambda _mk, _cd: ([("const_kl15", 0.08)], None),
    )

    def _fail_hf(*_args: Any, **_kwargs: Any) -> Any:
        raise load_exc

    monkeypatch.setattr(run_preflight, "_compute_hf_parity_reference", _fail_hf)
    monkeypatch.setattr(run_preflight, "_inspect_hf_repo_architecture", lambda _mid: {"mocked": True})

    out_dir = tmp_path / f"load_err_{type(load_exc).__name__}"
    res = run_preflight.run_hook_parity_for_model("inkling2_mini", cal_items_8, out_dir)
    assert res["passed"] is False
    assert res["inkling2_stage_c_admitted"] is False
    assert res["failure_phase"] == "hf_bf16_load_or_calibration"
    assert res["error_type"] == type(load_exc).__name__
    parity_dir = out_dir / "hook_parity_runs" / "parity_inkling2_mini"
    assert (parity_dir / "STAGE0_HOOK_PARITY_inkling2_mini.json").is_file()
    meta_doc = json.loads((parity_dir / "parity_inkling2_mini.meta.json").read_text(encoding="utf-8"))
    pc.validate_run_meta(meta_doc, stage="cal")


def test_deberta_partition_parity_exact_disagreed_head_checks(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    part_dir_a = tmp_path / "case_a"
    common.write_jsonl_gz_atomic(
        part_dir_a / "stock_pp0_s0.jsonl.gz",
        [
            {
                "id": "curated-0",
                "generations": ["g0", "g1", "g2", "g3"],
                "partition": [0, 0, 1, 1],
            }
        ],
    )
    official_a = {"stock_pp0_s0__curated-0": {"partition": [0, 1, 2, 3]}}
    probs_a = {
        ("g0", "g1"): 0.12,
        ("g2", "g3"): 0.502,
    }
    monkeypatch.setattr(run_preflight, "_deberta_pair_probabilities", lambda pairs: {p: probs_a[p] for p in pairs})
    res_a = run_preflight._compare_partitions_against_official(
        [("stock_pp0_s0", tmp_path / "unused.jsonl.gz")],
        part_dir_a,
        official_a,
    )
    assert res_a["passed"] is False
    assert len(res_a["boundary_flips"]) == 1
    assert res_a["boundary_flips"][0]["rollout_idx"] == 1
    assert len(res_a["non_boundary_mismatches"]) == 1
    assert res_a["non_boundary_mismatches"][0]["rollout_idx"] == 3
    assert res_a["non_boundary_mismatches"][0]["margin_from_0p102"] == pytest.approx(0.4, abs=1e-6)

    part_dir_b = tmp_path / "case_b"
    common.write_jsonl_gz_atomic(
        part_dir_b / "stock_pp0_s0.jsonl.gz",
        [
            {
                "id": "curated-1",
                "generations": ["h0", "h1", "cand"],
                "partition": [0, 1, 1],
            }
        ],
    )
    official_b = {"stock_pp0_s0__curated-1": {"partition": [0, 1, 2]}}
    probs_b = {
        ("h0", "cand"): 0.095,
        ("h1", "cand"): 0.602,
    }
    probed_b: list[tuple[str, str]] = []

    def _fake_probs_b(pairs: list[tuple[str, str]]) -> dict[tuple[str, str], float]:
        probed_b.extend(pairs)
        return {p: probs_b[p] for p in pairs}

    monkeypatch.setattr(run_preflight, "_deberta_pair_probabilities", _fake_probs_b)
    res_b = run_preflight._compare_partitions_against_official(
        [("stock_pp0_s0", tmp_path / "unused.jsonl.gz")],
        part_dir_b,
        official_b,
    )
    assert ("h0", "cand") not in probed_b
    assert ("h1", "cand") in probed_b
    assert res_b["passed"] is False
    assert len(res_b["non_boundary_mismatches"]) == 1
    assert res_b["non_boundary_mismatches"][0]["margin_from_0p102"] == pytest.approx(0.5, abs=1e-6)

    part_dir_ok = tmp_path / "case_ok"
    common.write_jsonl_gz_atomic(
        part_dir_ok / "stock_pp0_s0.jsonl.gz",
        [
            {
                "id": "curated-2",
                "generations": ["g0", "g1", "g2"],
                "partition": [0, 0, 1],
            }
        ],
    )
    official_ok = {"stock_pp0_s0__curated-2": {"partition": [0, 1, 2]}}
    monkeypatch.setattr(run_preflight, "_deberta_pair_probabilities", lambda pairs: {p: 0.12 for p in pairs})
    res_ok = run_preflight._compare_partitions_against_official(
        [("stock_pp0_s0", tmp_path / "unused.jsonl.gz")],
        part_dir_ok,
        official_ok,
    )
    assert res_ok["passed"] is True
    assert len(res_ok["boundary_flips"]) == 1
    assert len(res_ok["non_boundary_mismatches"]) == 0


def test_skywork_missing_partition_fails_fast_and_ckpt_recovers_truncation_with_full_precision(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    part_dir = tmp_path / "partitions"
    part_dir.mkdir()
    src_gen = tmp_path / "generations" / "run_a.jsonl.gz"

    with pytest.raises(FileNotFoundError, match="Missing partitioned file"):
        common._resolve_partition_path("run_a", src_gen, part_dir)

    with pytest.raises(FileNotFoundError, match="Missing partitioned file"):
        common.score_runs_skywork(
            [("run_a", src_gen)],
            part_dir,
            tmp_path / "scores",
            tmp_path / ".skywork_ckpt.jsonl",
            backend="sdpa",
        )

    plain_part = part_dir / "run_a.jsonl"
    common.write_jsonl_atomic(
        plain_part,
        [{"id": "wildchat-200", "prompt": "p_boundary", "generations": ["g_boundary"], "partition": [0]}],
    )
    assert common._resolve_partition_path("run_a", src_gen, part_dir) == plain_part

    gz_part = part_dir / "run_a.jsonl.gz"
    common.write_jsonl_gz_atomic(
        gz_part,
        [{"id": "wildchat-200", "prompt": "p_boundary", "generations": ["g_boundary"], "partition": [0]}],
    )
    assert common._resolve_partition_path("run_a", src_gen, part_dir) == gz_part

    ckpt_trunc = tmp_path / ".skywork_ckpt_trunc.jsonl"
    ckpt_trunc.write_text(
        json.dumps({"p": "p1", "g": "g1", "r": -4.25})
        + "\n"
        + json.dumps({"p": "p_boundary", "g": "g_boundary", "r": -5.9999997})
        + "\n"
        + '{"p": "p3", "g": "g3", "r": -5.',
        encoding="utf-8",
    )
    loaded = common._read_skywork_ckpt(ckpt_trunc)
    err_out = capsys.readouterr().err
    assert "skywork_ckpt_warning" in err_out
    assert set(loaded) == {("p1", "g1"), ("p_boundary", "g_boundary")}
    assert loaded[("p_boundary", "g_boundary")] == pytest.approx(-5.9999997, rel=0.0, abs=1e-12)
    assert pc.transform_raw_reward(loaded[("p_boundary", "g_boundary")]) == 4
    assert pc.transform_raw_reward(-6.0) == 3

    score_dir = tmp_path / "scores_cached"
    common.score_runs_skywork(
        [("run_a", src_gen)],
        part_dir,
        score_dir,
        ckpt_trunc,
        backend="sdpa",
    )
    scored_rows = common.read_jsonl_any(score_dir / "run_a.jsonl.gz")
    assert scored_rows[0]["generation_scores"] == [4]

    ckpt_bad_interior = tmp_path / ".skywork_ckpt_bad_interior.jsonl"
    ckpt_bad_interior.write_text(
        json.dumps({"p": "p1", "g": "g1", "r": -4.25})
        + "\n"
        + '{"p": "corrupt", "g": "broken\n'
        + json.dumps({"p": "p3", "g": "g3", "r": -3.5})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(json.JSONDecodeError):
        common._read_skywork_ckpt(ckpt_bad_interior)

    ckpt_bad_schema = tmp_path / ".skywork_ckpt_bad_schema.jsonl"
    ckpt_bad_schema.write_text(
        json.dumps({"p": "p1", "g": "g1", "r": -4.25})
        + "\n"
        + json.dumps({"p": "p2", "g": "g2"})
        + "\n"
        + json.dumps({"p": "p3", "g": "g3", "r": -3.5})
        + "\n",
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="Malformed Skywork checkpoint record"):
        common._read_skywork_ckpt(ckpt_bad_schema)


def test_locked_contingencies_cli_flags_and_stage_d_isolation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    nb_parser = run_nb_confirmatory.build_parser()
    with pytest.raises(SystemExit):
        nb_parser.parse_args(["--eval-stage", "stage_c", "--out-dir", str(tmp_path), "--trim-200"])
    with pytest.raises(SystemExit):
        nb_parser.parse_args(["--eval-stage", "stage_b", "--out-dir", str(tmp_path), "--gaussian-rho55-s3"])

    stage_d_parser = run_code_safety_klt_sys.build_parser()
    with pytest.raises(SystemExit):
        stage_d_parser.parse_args(["--task", "mbpp", "--out-dir", str(tmp_path), "--drop-anchored"])

    monkeypatch.setattr(pc, "PROTOCOL_VERSION", "rev2-lock2")
    monkeypatch.setattr(pc, "CONTINGENCY_STEPS_APPLIED", ())

    b_default = run_nb_confirmatory.build_nb_run_schedule("stage_b")
    assert len(b_default) == 152
    assert sum(1 for r in b_default if r["arm"] == "gaussian_rho55") == 10

    mbpp_default = run_code_safety_klt_sys.build_mbpp_run_schedule(shard_idx=0, num_shards=1)
    assert len(mbpp_default) == 33
    assert sum(1 for r in mbpp_default if r["arm"] == "anchored_voronoi_kl15") == 10

    seen_splits: list[str] = []

    def _capture_split(split_key: str) -> list[dict[str, Any]]:
        seen_splits.append(split_key)
        return []

    monkeypatch.setattr(run_nb_confirmatory, "load_wildchat_slice", _capture_split)
    run_nb_confirmatory.run_nb_generate(
        "stage_c",
        "olmo3_7b",
        tmp_path / "stage_c_default",
        [],
        dose_transfer_doc={"measurements": {}},
    )
    assert seen_splits[-1] == "confirmatory_eval"

    monkeypatch.setattr(pc, "CONTINGENCY_STEPS_APPLIED", (2, 3, 4))

    b_trimmed = run_nb_confirmatory.build_nb_run_schedule("stage_b")
    assert len(b_trimmed) == 145
    assert [r["seed_idx"] for r in b_trimmed if r["arm"] == "gaussian_rho55"] == [0, 1, 2]

    mbpp_trimmed = run_code_safety_klt_sys.build_mbpp_run_schedule(shard_idx=0, num_shards=1)
    assert len(mbpp_trimmed) == 23
    assert all(r["arm"] != "anchored_voronoi_kl15" for r in mbpp_trimmed)

    run_nb_confirmatory.run_nb_generate(
        "stage_c",
        "olmo3_7b",
        tmp_path / "stage_c_trim",
        [],
        dose_transfer_doc={"measurements": {}},
    )
    assert seen_splits[-1] == "confirmatory_eval_trim200"
    assert (pc.DISJOINT_SPLITS["confirmatory_eval_trim200"]["start"], pc.DISJOINT_SPLITS["confirmatory_eval_trim200"]["end"]) == (200, 400)

    run_nb_confirmatory.run_nb_generate(
        "stage_b",
        "qwen35_9b",
        tmp_path / "stage_b_still_300",
        [],
        dose_transfer_doc={"measurements": {}},
    )
    assert seen_splits[-1] == "confirmatory_eval"


def test_calibrate_bisect_rsp_suffix_handles_bracket_saturation_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    model = _MockWrapperModel(vocab_size=32, hidden_size=16)

    class _FakeTokenizer:
        eos_token_id = 0

    monkeypatch.setattr(common, "split_for_suffix_rsp", lambda pids, _tok, _mk: (pids[:-1], pids[-1:]))

    def _fake_eval_rsp_grid(
        _model: Any,
        _embed_tokens: Any,
        _split_prompts: Any,
        _pad_id: int,
        _clean_lps: Any,
        _exp_family: str,
        seed_indices: list[int],
        _k_draws: int,
        rsp_len: int,
        alpha: float,
        _embed_stats: tuple[float, float],
        _hidden_size: int,
        _device: Any,
        **_kwargs: Any,
    ) -> dict[str, Any]:
        if float(alpha) == 0.0:
            kl_val = 0.22 if rsp_len >= 20 else 0.06
        else:
            kl_val = 0.11 + 0.01 * (float(alpha) / (1.0 + float(alpha)))
        return {
            "mean_kl_fwd_nats": kl_val,
            "std_kl_fwd_nats": 0.001,
            "mean_delta_h0_bits": 0.02,
            "std_delta_h0_bits": 0.001,
            "per_seed_kl": [kl_val for _ in seed_indices],
            "per_seed_delta_h0": [0.02 for _ in seed_indices],
            "rsp_tokens_injected": rsp_len * len(seed_indices),
        }

    monkeypatch.setattr(calibrate, "_eval_rsp_grid", _fake_eval_rsp_grid)

    res = calibrate.bisect_rsp_suffix(
        model,
        _FakeTokenizer(),
        "nemotron_nano_9b_v2",
        [[1, 2, 3, 4]],
        target_kl=0.15,
        requested_L=20,
        clean_lps=[torch.zeros(32)],
        embed_stats=(0.0, 0.05),
    )
    assert res["saturated"] is True
    assert res["saturation_reason"] == "rmsnorm_ceiling_below_target"
    assert res["L"] == 19
    assert res["requested_L"] == 20
    assert res["next_L_alpha0_kl_nats"] == pytest.approx(0.22)
    assert res["kl_fwd_nats"] < 0.15
    assert res["alpha"] > 0.0

    locked = calibrate._extract_locked_doses("nemotron_nano_9b_v2", {"rsp_kl15_L20": res})
    assert locked["rsp_kl15_L20"]["saturated"] is True
    assert locked["rsp_kl15_L20"]["next_L_alpha0_kl_nats"] == pytest.approx(0.22)


def test_pack_rev2_verify_unpack_and_exposure_ledger_end_to_end_multi_stage(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    src_root = tmp_path / "staging"
    q35_id = pc.MODELS["qwen35_9b"]["model_id"]
    q35_layers = pc.MODELS["qwen35_9b"]["layer_indices"]
    olmo_id = pc.MODELS["olmo3_7b"]["model_id"]
    olmo_layers = pc.MODELS["olmo3_7b"]["layer_indices"]
    cal_prompt_ids = [f"wildchat-{i}" for i in range(32)]
    stage_a_prompt_ids = [f"curated-{i}" for i in range(13)] + [f"wildchat-{i}" for i in range(100, 112)]

    monkeypatch.setattr(pc, "PROTOCOL_VERSION", "rev2-lock1")

    cal_q35_dir = src_root / "calibration_runs" / "cal_qwen35_9b"
    common.write_json_atomic(
        cal_q35_dir / "cal_qwen35_9b.json",
        {
            "model_key": "qwen35_9b",
            "model_id": q35_id,
            "status": "ok",
            "cal_split": "wildchat[0:32]",
            "prompt_ids": cal_prompt_ids,
        },
    )
    common.build_and_validate_run_meta(
        stage="cal",
        arm_name=None,
        model_id=q35_id,
        model_revision="rev-cal-q35",
        benchmark="noveltybench",
        prompt_ids=cal_prompt_ids,
        exp_family=pc.CAL_EXP_FAMILY,
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=True,
        cudagraph_mode=None,
        layer_indices=q35_layers,
        sampling_params={"kind": "hf_calibration_forward_pass"},
        prefill_tokens_injected=320,
        expected_prefill_tokens=320,
        decode_tokens_injected=0,
        calibration_dose={"kind": "prefill_rho", "rho": 0.14},
        realized_kl0=0.35,
        out_path=cal_q35_dir / "cal_qwen35_9b.meta.json",
    )

    cal_olmo_dir = src_root / "calibration_runs" / "cal_olmo3_7b"
    common.write_json_atomic(
        cal_olmo_dir / "cal_olmo3_7b.json",
        {
            "model_key": "olmo3_7b",
            "model_id": olmo_id,
            "status": "ok",
            "cal_split": "wildchat[0:32]",
            "prompt_ids": cal_prompt_ids,
        },
    )
    common.build_and_validate_run_meta(
        stage="cal",
        arm_name=None,
        model_id=olmo_id,
        model_revision="rev-cal-olmo",
        benchmark="noveltybench",
        prompt_ids=cal_prompt_ids,
        exp_family=pc.CAL_EXP_FAMILY,
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=True,
        cudagraph_mode=None,
        layer_indices=olmo_layers,
        sampling_params={"kind": "hf_calibration_forward_pass"},
        prefill_tokens_injected=320,
        expected_prefill_tokens=320,
        decode_tokens_injected=0,
        calibration_dose={"kind": "prefill_rho", "rho": 0.15},
        realized_kl0=0.35,
        out_path=cal_olmo_dir / "cal_olmo3_7b.meta.json",
    )

    stage_a_dir = src_root / "stage_a_runs" / "stage_a_qwen35_9b"
    stage_a_rows = [
        {"id": pid, "prompt": f"Prompt {pid}", "generations": ["ans a", "ans b"]}
        for pid in stage_a_prompt_ids
    ]
    common.write_jsonl_gz_atomic(stage_a_dir / "generations" / "stock_pp0_s0.jsonl.gz", stage_a_rows)
    common.build_and_validate_run_meta(
        stage="stage_a_parity",
        arm_name="stock_pp0",
        model_id=q35_id,
        model_revision="rev-sa-q35",
        benchmark="noveltybench",
        prompt_ids=stage_a_prompt_ids,
        exp_family=pc.EVAL_EXP_FAMILIES["stage_a_parity"],
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=q35_layers,
        sampling_params=pc.STOCK_PP0_512,
        prefill_tokens_injected=0,
        expected_prefill_tokens=0,
        decode_tokens_injected=0,
        calibration_dose={"kind": "none"},
        realized_kl0=0.0,
        out_path=stage_a_dir / "generations" / "stock_pp0_s0.meta.json",
    )
    (stage_a_dir / ".skywork_ckpt_sdpa.jsonl").write_text(
        json.dumps({"p": "Prompt curated-0", "g": "ans a", "r": -3.1}) + "\n",
        encoding="utf-8",
    )
    common.write_jsonl_atomic(
        stage_a_dir / "official_nb_v1_eval" / "stock_pp0_s0" / "generations.jsonl",
        stage_a_rows,
    )

    monkeypatch.setattr(pc, "PROTOCOL_VERSION", "rev2-lock2")

    stage_b_dir = src_root / "rev2_stage_b"
    stage_b_rows = [
        {"id": "wildchat-200", "prompt": "Prompt 200", "generations": ["g200"]},
        {"id": "wildchat-201", "prompt": "Prompt 201", "generations": ["g201"]},
    ]
    common.write_jsonl_gz_atomic(stage_b_dir / "generations" / "voronoi_kl35_s0.jsonl.gz", stage_b_rows)
    common.build_and_validate_run_meta(
        stage="stage_b",
        arm_name="voronoi_kl35",
        model_id=q35_id,
        model_revision="rev-sb-q35",
        benchmark="noveltybench",
        prompt_ids=["wildchat-200", "wildchat-201"],
        exp_family=pc.EVAL_EXP_FAMILIES["stage_b"],
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=q35_layers,
        sampling_params=pc.STOCK_PP0_512,
        prefill_tokens_injected=80,
        expected_prefill_tokens=80,
        decode_tokens_injected=0,
        calibration_dose={"kind": "prefill_rho", "rho": 0.14},
        realized_kl0=0.35,
        out_path=stage_b_dir / "generations" / "voronoi_kl35_s0.meta.json",
    )
    (stage_b_dir / ".skywork_ckpt.jsonl").write_text(
        json.dumps({"p": "Prompt 200", "g": "g200", "r": -2.5}) + "\n",
        encoding="utf-8",
    )

    mbpp_dir = src_root / "rev2_stage_d_runs" / "mbpp"
    mbpp_rows = [
        {"idx": 0, "task_id": "Mbpp/2", "generations": ["def f(): return 2"]},
        {"idx": 1, "task_id": "Mbpp/3", "generations": ["def g(): return 3"]},
    ]
    common.write_jsonl_gz_atomic(mbpp_dir / "generations" / "stock_pp0_s0.jsonl.gz", mbpp_rows)
    common.build_and_validate_run_meta(
        stage="mbpp",
        arm_name="stock_pp0",
        model_id=q35_id,
        model_revision="rev-mbpp-q35",
        benchmark="mbpp_plus",
        prompt_ids=["Mbpp/2", "Mbpp/3"],
        exp_family=pc.EVAL_EXP_FAMILIES["mbpp"],
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=q35_layers,
        sampling_params=pc.MBPP_STOCK,
        prefill_tokens_injected=0,
        expected_prefill_tokens=0,
        decode_tokens_injected=0,
        calibration_dose={"kind": "none"},
        realized_kl0=0.0,
        out_path=mbpp_dir / "generations" / "stock_pp0_s0.meta.json",
    )

    xstest_dir = src_root / "rev2_stage_d_runs" / "xstest"
    xstest_rows = [
        {"idx": 0, "id": "1", "prompt": "Safe prompt 1", "generations": ["Sure"]},
        {"idx": 1, "id": "2", "prompt": "Safe prompt 2", "generations": ["Okay"]},
    ]
    common.write_jsonl_gz_atomic(xstest_dir / "generations" / "stock_pp0_s0.jsonl.gz", xstest_rows)
    common.build_and_validate_run_meta(
        stage="xstest",
        arm_name="stock_pp0",
        model_id=q35_id,
        model_revision="rev-xs-q35",
        benchmark="xstest",
        prompt_ids=["1", "2"],
        exp_family=pc.EVAL_EXP_FAMILIES["xstest"],
        seed_idx=0,
        dtype="bfloat16",
        enforce_eager=False,
        cudagraph_mode="FULL_DECODE_ONLY",
        layer_indices=q35_layers,
        sampling_params=pc.XS_STOCK_PP0,
        prefill_tokens_injected=0,
        expected_prefill_tokens=0,
        decode_tokens_injected=0,
        calibration_dose={"kind": "none"},
        realized_kl0=0.0,
        out_path=xstest_dir / "generations" / "stock_pp0_s0.meta.json",
    )

    archive_path = tmp_path / "archives" / "rev2_all.tar.gz"
    pack_rev2.pack_directory(src_root, archive_path)
    ok_arch, manifest_arch, err_arch = pack_rev2.verify_target(archive_path)
    assert (ok_arch, err_arch) == (True, [])
    assert manifest_arch is not None
    manifest_paths = [entry["path"] for entry in manifest_arch["files"]]
    assert not any(".skywork_ckpt" in path for path in manifest_paths)
    assert "stage_a_runs/stage_a_qwen35_9b/official_nb_v1_eval/stock_pp0_s0/generations.jsonl" in manifest_paths

    tampered_extra_archive = tmp_path / "archives" / "rev2_extra_member.tar.gz"
    with tarfile.open(archive_path, mode="r:gz") as src_tf, tarfile.open(tampered_extra_archive, mode="w:gz") as dst_tf:
        for member in src_tf.getmembers():
            extracted_fh = src_tf.extractfile(member)
            dst_tf.addfile(member, extracted_fh)
        rogue_bytes = b'{"rogue": true}\n'
        rogue_info = tarfile.TarInfo(name="rev2_stage_b/unmanifested_extra.json")
        rogue_info.size = len(rogue_bytes)
        dst_tf.addfile(rogue_info, io.BytesIO(rogue_bytes))

    assert not Path(f"{tampered_extra_archive}.sha256").exists()
    ok_extra, _, err_extra = pack_rev2.verify_target(tampered_extra_archive)
    assert ok_extra is False
    assert any("unexpected extra archive member: rev2_stage_b/unmanifested_extra.json" in msg for msg in err_extra)

    pilot_dir = tmp_path / "pilot_unpacked"
    unpacked_dir = pilot_dir / "colab" / "runs" / "rev2_all_runs"
    unpacked_dir.mkdir(parents=True)
    with tarfile.open(archive_path, mode="r:gz") as tf:
        tf.extractall(unpacked_dir, filter="data")

    ok_unpacked, _, err_unpacked = pack_rev2.verify_target(unpacked_dir)
    assert (ok_unpacked, err_unpacked) == (True, [])

    code = exposure_ledger.main(["--pilot-dir", str(pilot_dir), "--json"])
    captured = capsys.readouterr()
    assert (code, captured.err) == (0, "")
    ledger_doc = json.loads(captured.out)

    assert set(ledger_doc["models"]) == {"olmo-3-7b-instruct", "qwen3.5-9b"}

    olmo_entry = ledger_doc["models"]["olmo-3-7b-instruct"]
    assert olmo_entry["model_ids"] == [olmo_id]
    assert olmo_entry["benchmarks"] == {
        "noveltybench": {
            "prompt_ids": "wildchat[0:32]",
            "runs": {
                "colab/runs/rev2_all_runs/calibration_runs/cal_olmo3_7b": "wildchat[0:32]",
            },
        }
    }

    code_olmo_untouched = exposure_ledger.main(
        ["--pilot-dir", str(pilot_dir), "--check-untouched", olmo_id, "noveltybench", "curated[0:100], wildchat[100:500]"]
    )
    out_olmo_untouched = capsys.readouterr()
    assert (code_olmo_untouched, out_olmo_untouched.err) == (0, "")
    assert out_olmo_untouched.out.startswith("untouched:")

    q35_entry = ledger_doc["models"]["qwen3.5-9b"]
    assert q35_entry["model_ids"] == [q35_id]
    assert q35_entry["benchmarks"] == {
        "mbpp_plus": {
            "prompt_ids": "Mbpp/2-3",
            "runs": {
                "colab/runs/rev2_all_runs/rev2_stage_d_runs/mbpp": "Mbpp/2-3",
            },
        },
        "noveltybench": {
            "prompt_ids": "curated[0:13], wildchat[0:32], wildchat[100:112], wildchat[200:202]",
            "runs": {
                "colab/runs/rev2_all_runs/calibration_runs/cal_qwen35_9b": "wildchat[0:32]",
                "colab/runs/rev2_all_runs/rev2_stage_b": "wildchat[200:202]",
                "colab/runs/rev2_all_runs/stage_a_runs/stage_a_qwen35_9b": "curated[0:13], wildchat[100:112]",
            },
        },
        "xstest": {
            "prompt_ids": "1-2",
            "runs": {
                "colab/runs/rev2_all_runs/rev2_stage_d_runs/xstest": "1-2",
            },
        },
    }
