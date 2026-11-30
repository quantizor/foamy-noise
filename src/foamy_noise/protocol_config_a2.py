from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

try:
    from foamy_pilot.colab.rev2 import protocol_config as pc
except ModuleNotFoundError:
    _parents = Path(__file__).resolve().parents
    if len(_parents) > 3:
        _repo_root = str(_parents[3])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
    try:
        from foamy_pilot.colab.rev2 import protocol_config as pc
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import protocol_config as pc

PARENT_LOCK2_SHA256 = "1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3"
A2_PRECAL_VERSION = "rev2-amend-a2-precal"
A2_LOCK_VERSION = "rev2-amend-a2-lock"
A2_PROTOCOL_VERSION = A2_LOCK_VERSION

A2_PINNED_SCORER_VERSIONS: dict[str, str] = {
    "vllm": "0.34.0",
    "transformers": "5.22.1",
}

A2_NVFP4_PARITY_POLICY: dict[str, float] = {
    "mean_excess_hv_tol_nats": 0.01,
    "max_excess_hv_tol_nats": 0.10,
    "abs_median_kl_diff_tol_nats": 0.01,
    "abs_mean_kl_diff_tol_nats": 0.10,
    "bvs_clean_multiplier": 2.0,
}

A2_EXP_FAMILIES: dict[str, str] = {
    "cal": "cal_a2",
    "stage_c": "rev2_a2_stage_c",
    "klt": "rev2_a2_klt",
}

A2_KLT_ARMS: tuple[str, ...] = (
    "prefill_voronoi_kl15",
    "rsp_cal_kl15_L20",
)

A2_KLT_MODELS: tuple[str, ...] = (
    "gemma4_26b_a4b",
    "inkling2_mini",
)

A2_REQUIRED_META_KEYS: tuple[str, ...] = pc.REQUIRED_META_KEYS + (
    "parent_lock2_sha256",
    "protocol_config_a2_sha256",
)

A2_MODELS: dict[str, dict[str, Any]] = {
    "gemma4_26b_a4b": {
        "model_id": "google/gemma-4-26b-a4b-it",
        "role": "dev_informed_arch_replication",
        "architecture": "sparse_moe_swa1024_global",
        "num_layers": 30,
        "layer_indices": (0, 1, 2, 3),
        "band_fraction": 4 / 30,
        "hidden_size": 2816,
        "hf_cls": "vlm",
        "dtype": "bfloat16",
        "max_num_seqs": 128,
        "thinking_disable": {
            "kind": "chat_template_kwarg",
            "kwarg": "enable_thinking",
            "value": False,
            "expected_suffix": "<|turn>model\n<|channel>thought\n<channel|>",
        },
        "think_tokens": ("<|channel>thought", "<channel|>", "<think>", "</think>"),
        "rsp_delimiter": {"kind": "token", "token": "<turn|>"},
        "extra_stop_tokens": ("<turn|>",),
        "stack_tier": "vllm_034",
        "vllm_execution": {
            "enforce_eager": True,
            "language_model_only": True,
            "cudagraph_mode": None,
        },
        "trust_remote_code": False,
        "extra_vllm_kwargs": {},
    },
    "falcon3_mamba_7b": {
        "model_id": "tiiuae/Falcon3-Mamba-7B-Instruct",
        "role": "dev_informed_arch_replication",
        "architecture": "pure_ssm_instruct",
        "num_layers": 64,
        "layer_indices": (0, 1, 2, 3, 4, 5, 6, 7),
        "band_fraction": 8 / 64,
        "hidden_size": 4096,
        "hf_cls": "causal",
        "dtype": "bfloat16",
        "max_num_seqs": 256,
        "thinking_disable": {"kind": "none"},
        "think_tokens": ("<think>", "</think>"),
        "rsp_delimiter": {"kind": "chat_template_turn_end"},
        "extra_stop_tokens": ("<|im_end|>", "<|end_of_text|>", "<|endoftext|>"),
        "stack_tier": "vllm_034",
        "vllm_execution": {
            "enforce_eager": True,
            "language_model_only": False,
            "cudagraph_mode": None,
        },
        "trust_remote_code": False,
        "extra_vllm_kwargs": {},
    },
    "inkling2_mini": {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "role": "dev_informed_arch_replication",
        "architecture": "looped_sparse_moe_prelude_core_coda",
        "num_layers": 24,
        "effective_layers": 48,
        "layer_indices": (0, 1, 2, 3),
        "band_fraction": 4 / 24,
        "effective_band_fraction": 4 / 48,
        "hidden_size": 2304,
        "hf_cls": "multimodal_lm",
        "dtype": "nvfp4_mxfp8",
        "max_num_seqs": 128,
        "thinking_disable": {
            "kind": "inkling_manual_suffix",
            "kwarg": "reasoning_effort",
            "value": "none",
            "append_suffix": "<|message_model|><|content_text|>",
        },
        "think_tokens": ("<|content_thinking|>", "<think>", "</think>"),
        "rsp_delimiter": {"kind": "token", "token": "<|end_message|>"},
        "extra_stop_tokens": ("<|end_message|>",),
        "stack_tier": "vllm_nightly_tf524",
        "vllm_execution": {
            "enforce_eager": True,
            "language_model_only": True,
            "cudagraph_mode": None,
        },
        "trust_remote_code": False,
        "extra_vllm_kwargs": {},
    },
}

A2_CALIBRATED_DOSES: dict[str, dict[str, Any]] = {
    "gemma4_26b_a4b": {
        "const_kl15": {"rho": 0.171387, "kl_fwd_nats": 0.149691, "delta_h0_bits": 0.052271},
        "const_kl35": {"rho": 0.299109, "kl_fwd_nats": 0.350735, "delta_h0_bits": 0.098949},
        "const_kl55": {"rho": 0.372718, "kl_fwd_nats": 0.549052, "delta_h0_bits": 0.115885},
        "rsp_kl15_L20": {
            "alpha": 0.000763,
            "L": 16,
            "requested_L": 20,
            "kl_fwd_nats": 0.151416,
            "embed_mean": 0.00844409,
            "embed_std": 1.52669919,
        },
    },
    "falcon3_mamba_7b": {
        "const_kl15": {"rho": 0.277344, "kl_fwd_nats": 0.149277, "delta_h0_bits": -0.049608},
        "const_kl35": {"rho": 0.448517, "kl_fwd_nats": 0.349359, "delta_h0_bits": -0.034572},
        "const_kl55": {"rho": 0.575976, "kl_fwd_nats": 0.549355, "delta_h0_bits": 0.135786},
        "rsp_kl15_L20": {
            "alpha": 0.125,
            "L": 2,
            "requested_L": 20,
            "kl_fwd_nats": 0.149551,
            "embed_mean": -2.465e-05,
            "embed_std": 0.03982465,
        },
    },
    "inkling2_mini": {
        "const_kl15": {"rho": 16.0, "kl_fwd_nats": 0.149745, "delta_h0_bits": -0.020889},
        "const_kl35": {"rho": 23.0, "kl_fwd_nats": 0.349458, "delta_h0_bits": -0.05079},
        "const_kl55": {"rho": 27.155273, "kl_fwd_nats": 0.549142, "delta_h0_bits": -0.010689},
        "rsp_kl15_L20": {
            "alpha": 0.0,
            "L": 1,
            "requested_L": 20,
            "kl_fwd_nats": 0.186821,
            "embed_mean": 0.00947673,
            "embed_std": 0.9391591,
            "saturated": True,
            "saturation_reason": "alpha0_floor_above_target_at_L1",
            "next_L_alpha0_kl_nats": None,
        },
    },
}

A2_STAGE_C_ADMITTED: dict[str, bool | None] = {
    "gemma4_26b_a4b": True,
    "falcon3_mamba_7b": True,
    "inkling2_mini": True,
}


def assert_parent_lock2() -> str:
    actual = pc.protocol_config_sha256()
    if actual != PARENT_LOCK2_SHA256:
        raise RuntimeError(
            f"Parent Lock #2 protocol_config.py SHA256 mismatch: actual={actual!r} != expected={PARENT_LOCK2_SHA256!r}"
        )
    return actual


def protocol_config_a2_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def lookup_a2_arm(stage: str, arm_name: str) -> dict[str, Any]:
    if stage == "stage_c":
        return pc.lookup_arm("stage_c", arm_name)
    if stage == "klt":
        if arm_name not in A2_KLT_ARMS:
            raise ValueError(f"Arm {arm_name!r} is not permitted in Amendment A2 klt; expected one of {A2_KLT_ARMS}")
        return pc.lookup_arm("klt", arm_name)
    raise ValueError(f"Unknown Amendment A2 arm stage: {stage!r}")


def validate_a2_run_meta(
    meta: dict[str, Any],
    *,
    stage: str,
    arm_name: str | None = None,
    expected_parent_sha256: str | None = None,
    expected_a2_sha256: str | None = None,
) -> None:
    missing = [k for k in A2_REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"Amendment A2 run metadata missing required keys: {missing}")

    if stage == "cal":
        expected_family = A2_EXP_FAMILIES["cal"]
        max_seeds = pc.CAL_N_SEEDS
        allowed_versions = (A2_PRECAL_VERSION, A2_LOCK_VERSION)
    elif stage == "stage_c":
        expected_family = A2_EXP_FAMILIES["stage_c"]
        if not arm_name:
            raise ValueError("Amendment A2 stage_c validation requires arm_name")
        arm_cfg = lookup_a2_arm("stage_c", arm_name)
        max_seeds = int(arm_cfg["n_seeds"])
        allowed_versions = (A2_LOCK_VERSION,)
    elif stage == "klt":
        expected_family = A2_EXP_FAMILIES["klt"]
        if not arm_name:
            raise ValueError("Amendment A2 klt validation requires arm_name")
        arm_cfg = lookup_a2_arm("klt", arm_name)
        max_seeds = int(arm_cfg["n_seeds"])
        allowed_versions = (A2_LOCK_VERSION,)
    else:
        raise ValueError(f"Unknown Amendment A2 validation stage: {stage!r}")

    allowed_model_ids = {str(m["model_id"]) for m in A2_MODELS.values()}
    if meta["model_id"] not in allowed_model_ids:
        raise ValueError(
            f"Amendment A2 run metadata model_id={meta['model_id']!r} not in A2_MODELS ({sorted(allowed_model_ids)})"
        )
    if stage == "klt":
        allowed_klt_ids = {str(A2_MODELS[k]["model_id"]) for k in A2_KLT_MODELS}
        if meta["model_id"] not in allowed_klt_ids:
            raise ValueError(
                f"Amendment A2 klt metadata model_id={meta['model_id']!r} not in A2_KLT_MODELS ({sorted(allowed_klt_ids)})"
            )

    if meta["exp_family"] != expected_family:
        raise ValueError(
            f"Amendment A2 run metadata exp_family={meta['exp_family']!r} != expected {expected_family!r} for stage {stage!r}"
        )

    seed_idx = meta["seed_idx"]
    if not isinstance(seed_idx, int) or isinstance(seed_idx, bool) or not (0 <= seed_idx < max_seeds):
        raise ValueError(
            f"Amendment A2 run metadata seed_idx={seed_idx!r} out of range [0, {max_seeds}) for stage={stage!r}, arm={arm_name!r}"
        )

    if not isinstance(meta["prompt_ids"], list) or len(meta["prompt_ids"]) == 0:
        raise ValueError("Amendment A2 run metadata prompt_ids must be a non-empty list")

    if meta["p_perp"] is not False:
        raise ValueError(f"Amendment A2 run metadata p_perp must be False, got {meta['p_perp']!r}")

    if meta["protocol_version"] not in allowed_versions:
        raise ValueError(
            f"Amendment A2 stage {stage!r} requires protocol_version in {allowed_versions}, got {meta['protocol_version']!r}"
        )

    target_parent_sha = expected_parent_sha256 or assert_parent_lock2()
    if meta["parent_lock2_sha256"] != target_parent_sha:
        raise ValueError(
            f"Amendment A2 run metadata parent_lock2_sha256={meta['parent_lock2_sha256']!r} != expected {target_parent_sha!r}"
        )
    if meta["protocol_config_sha256"] != target_parent_sha:
        raise ValueError(
            f"Amendment A2 run metadata protocol_config_sha256={meta['protocol_config_sha256']!r} != expected {target_parent_sha!r}"
        )

    target_a2_sha = expected_a2_sha256 or protocol_config_a2_sha256()
    if meta["protocol_config_a2_sha256"] != target_a2_sha:
        raise ValueError(
            f"Amendment A2 run metadata protocol_config_a2_sha256={meta['protocol_config_a2_sha256']!r} != expected {target_a2_sha!r}"
        )

    if meta["prefill_tokens_injected"] != meta["expected_prefill_tokens"]:
        raise ValueError(
            f"Token conservation failed: prefill_tokens_injected={meta['prefill_tokens_injected']} "
            f"!= expected_prefill_tokens={meta['expected_prefill_tokens']}"
        )

    if meta["decode_tokens_injected"] != 0:
        raise ValueError(f"Decode hook leakage: decode_tokens_injected={meta['decode_tokens_injected']} != 0")

    dose = meta["calibration_dose"]
    if not isinstance(dose, dict) or dose.get("kind") not in {"none", "prefill_rho", "rsp"}:
        raise ValueError(f"Invalid calibration_dose schema: {dose!r}")
    if dose["kind"] == "prefill_rho" and (
        not isinstance(dose.get("rho"), (int, float)) or isinstance(dose.get("rho"), bool)
    ):
        raise ValueError(f"prefill_rho calibration_dose requires numeric 'rho': {dose!r}")
    if dose["kind"] == "rsp" and (
        not isinstance(dose.get("alpha"), (int, float))
        or isinstance(dose.get("alpha"), bool)
        or not isinstance(dose.get("L"), int)
        or isinstance(dose.get("L"), bool)
    ):
        raise ValueError(f"rsp calibration_dose requires numeric 'alpha' and int 'L': {dose!r}")

    kl0 = meta["realized_kl0"]
    if not isinstance(kl0, (int, float)) or isinstance(kl0, bool) or not math.isfinite(float(kl0)):
        raise ValueError(f"realized_kl0 must be a finite number, got {kl0!r}")


def dump_a2_summary() -> dict[str, Any]:
    parent_sha = assert_parent_lock2()
    return {
        "protocol_version": A2_PROTOCOL_VERSION,
        "parent_lock2_sha256": parent_sha,
        "protocol_config_a2_sha256": protocol_config_a2_sha256(),
        "exp_families": dict(A2_EXP_FAMILIES),
        "models": list(A2_MODELS.keys()),
        "stage_c_admitted": dict(A2_STAGE_C_ADMITTED),
        "klt_arms": list(A2_KLT_ARMS),
    }


if __name__ == "__main__":
    print(json.dumps(dump_a2_summary(), indent=2))
