from __future__ import annotations

import hashlib
import json
import math
import sys
from pathlib import Path
from typing import Any

try:
    from foamy_pilot.colab.rev2 import protocol_config as pc
    from foamy_pilot.colab.rev2 import protocol_config_a2 as pca2
except ModuleNotFoundError:
    _parents = Path(__file__).resolve().parents
    if len(_parents) > 3:
        _repo_root = str(_parents[3])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
    try:
        from foamy_pilot.colab.rev2 import protocol_config as pc
        from foamy_pilot.colab.rev2 import protocol_config_a2 as pca2
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import protocol_config as pc
        import protocol_config_a2 as pca2

PARENT_LOCK2_SHA256 = "1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3"
PARENT_A2_SHA256 = "923b183fccb466164014cb24add48728a773eff6258775e3668e78ff0d42e8d4"
A3_PRECAL_VERSION = "rev2-amend-a3-precal"
A3_LOCK_VERSION = "rev2-amend-a3-lock"
A3_PROTOCOL_VERSION = A3_LOCK_VERSION

A3_PINNED_GEN_TRANSFORMERS = "4.54.1"
A3_PINNED_SCORER_VERSIONS: dict[str, str] = {
    "vllm": "0.34.0",
    "transformers": "5.22.1",
}

A3_EXP_FAMILIES: dict[str, str] = {
    "cal": "cal_a3",
    "stage_c": "rev2_a3_stage_c",
    "klt": "rev2_a3_klt",
}

A3_KLT_ARMS: tuple[str, ...] = (
    "prefill_voronoi_kl15",
    "rsp_cal_kl15_L20",
)

A3_KLT_MODELS: tuple[str, ...] = ("ouro_2p6b_thinking",)

A3_REQUIRED_META_KEYS: tuple[str, ...] = pc.REQUIRED_META_KEYS + (
    "parent_lock2_sha256",
    "parent_a2_sha256",
    "protocol_config_a3_sha256",
)

A3_MODELS: dict[str, dict[str, Any]] = {
    "ouro_2p6b_thinking": {
        "model_id": "ByteDance/Ouro-2.6B-Thinking",
        "model_revision": "f1edd81e7ac41355db670500ceaf204e0f73af68",
        "role": "dev_informed_arch_control",
        "architecture": "looped_dense_universal_transformer",
        "num_layers": 48,
        "total_ut_steps": 4,
        "effective_layers": 192,
        "early_exit_threshold": 1.0,
        "layer_indices": (0, 1, 2, 3, 4, 5),
        "band_fraction": 6 / 48,
        "effective_band_fraction": 6 / 192,
        "hidden_size": 2048,
        "dtype": "bfloat16",
        "trust_remote_code": True,
        "thinking_disable": {
            "kind": "chat_template_kwarg",
            "kwarg": "enable_thinking",
            "value": False,
        },
        "think_tokens": ("<think>", "</think>"),
        "rsp_delimiter": {"kind": "chat_template_turn_end"},
        "extra_stop_tokens": ("<|im_end|>", "<|endoftext|>"),
        "pinned_gen_transformers": A3_PINNED_GEN_TRANSFORMERS,
        "pinned_scorer_versions": dict(A3_PINNED_SCORER_VERSIONS),
        "gen_backend": "hf_bf16",
    },
}

A3_CALIBRATED_DOSES: dict[str, dict[str, Any]] = {
    "ouro_2p6b_thinking": {
        "const_kl15": {
            "rho": 0.768555,
            "kl_fwd_nats": 0.150510,
            "delta_h0_bits": 0.131461,
        },
        "const_kl35": {
            "rho": 0.812837,
            "kl_fwd_nats": 0.349511,
            "delta_h0_bits": 0.354069,
        },
        "const_kl55": {
            "rho": 0.839825,
            "kl_fwd_nats": 0.549255,
            "delta_h0_bits": 0.616856,
        },
        "rsp_kl15_L20": {
            "alpha": 0.6875,
            "L": 20,
            "requested_L": 20,
            "alpha0_kl_floor": 0.065947,
            "kl_fwd_nats": 0.151683,
            "delta_h0_bits": 0.053756,
            "embed_mean": 0.00018145,
            "embed_std": 0.02344303,
        },
        "z0_parity_max_abs_logit_diff": 0.0,
        "diagnostic": {
            "delta_h0_35_bits": 0.354069,
            "beta_35_55": 13.839164,
            "classification": "Predicted responsive",
        },
    },
}

A3_STAGE_C_ADMITTED: dict[str, bool | None] = {
    "ouro_2p6b_thinking": True,
}


def assert_parent_lock2() -> str:
    actual = pc.protocol_config_sha256()
    if actual != PARENT_LOCK2_SHA256:
        raise RuntimeError(
            f"Parent Lock 2 protocol_config.py SHA256 mismatch: actual={actual!r} != expected={PARENT_LOCK2_SHA256!r}"
        )
    return actual


def assert_parent_a2() -> str:
    actual = pca2.protocol_config_a2_sha256()
    if actual != PARENT_A2_SHA256:
        raise RuntimeError(
            f"Parent A2 protocol_config_a2.py SHA256 mismatch: actual={actual!r} != expected={PARENT_A2_SHA256!r}"
        )
    return actual


def assert_parents() -> tuple[str, str]:
    return assert_parent_lock2(), assert_parent_a2()


def protocol_config_a3_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def lookup_a3_arm(stage: str, arm_name: str) -> dict[str, Any]:
    if stage == "stage_c":
        return pc.lookup_arm("stage_c", arm_name)
    if stage == "klt":
        if arm_name not in A3_KLT_ARMS:
            raise ValueError(f"Arm {arm_name!r} is not permitted in Amendment A3 klt; expected one of {A3_KLT_ARMS}")
        return pc.lookup_arm("klt", arm_name)
    raise ValueError(f"Unknown Amendment A3 arm stage: {stage!r}")


def stage_c_run_count() -> int:
    return sum(int(arm["n_seeds"]) for arm in pc.STAGE_C_ARMS.values())


def klt_run_count() -> int:
    return sum(int(lookup_a3_arm("klt", arm_name)["n_seeds"]) for arm_name in A3_KLT_ARMS)


def validate_a3_run_meta(
    meta: dict[str, Any],
    *,
    stage: str,
    arm_name: str | None = None,
    expected_parent_lock2_sha256: str | None = None,
    expected_parent_a2_sha256: str | None = None,
    expected_a3_sha256: str | None = None,
) -> None:
    missing = [k for k in A3_REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"Amendment A3 run metadata missing required keys: {missing}")

    if stage == "cal":
        expected_family = A3_EXP_FAMILIES["cal"]
        max_seeds = pc.CAL_N_SEEDS
        allowed_versions = (A3_PRECAL_VERSION, A3_LOCK_VERSION)
    elif stage == "stage_c":
        expected_family = A3_EXP_FAMILIES["stage_c"]
        if not arm_name:
            raise ValueError("Amendment A3 stage_c validation requires arm_name")
        arm_cfg = lookup_a3_arm("stage_c", arm_name)
        max_seeds = int(arm_cfg["n_seeds"])
        allowed_versions = (A3_LOCK_VERSION,)
    elif stage == "klt":
        expected_family = A3_EXP_FAMILIES["klt"]
        if not arm_name:
            raise ValueError("Amendment A3 klt validation requires arm_name")
        arm_cfg = lookup_a3_arm("klt", arm_name)
        max_seeds = int(arm_cfg["n_seeds"])
        allowed_versions = (A3_LOCK_VERSION,)
    else:
        raise ValueError(f"Unknown Amendment A3 validation stage: {stage!r}")

    allowed_model_ids = {str(m["model_id"]) for m in A3_MODELS.values()}
    if meta["model_id"] not in allowed_model_ids:
        raise ValueError(
            f"Amendment A3 run metadata model_id={meta['model_id']!r} not in A3_MODELS ({sorted(allowed_model_ids)})"
        )
    if stage == "klt":
        allowed_klt_ids = {str(A3_MODELS[k]["model_id"]) for k in A3_KLT_MODELS}
        if meta["model_id"] not in allowed_klt_ids:
            raise ValueError(
                f"Amendment A3 klt metadata model_id={meta['model_id']!r} not in A3_KLT_MODELS ({sorted(allowed_klt_ids)})"
            )

    if meta["exp_family"] != expected_family:
        raise ValueError(
            f"Amendment A3 run metadata exp_family={meta['exp_family']!r} != expected {expected_family!r} for stage {stage!r}"
        )

    seed_idx = meta["seed_idx"]
    if not isinstance(seed_idx, int) or isinstance(seed_idx, bool) or not (0 <= seed_idx < max_seeds):
        raise ValueError(
            f"Amendment A3 run metadata seed_idx={seed_idx!r} out of range [0, {max_seeds}) for stage={stage!r}, arm={arm_name!r}"
        )

    if not isinstance(meta["prompt_ids"], list) or len(meta["prompt_ids"]) == 0:
        raise ValueError("Amendment A3 run metadata prompt_ids must be a non-empty list")

    if meta["p_perp"] is not False:
        raise ValueError(f"Amendment A3 run metadata p_perp must be False, got {meta['p_perp']!r}")

    if meta["protocol_version"] not in allowed_versions:
        raise ValueError(
            f"Amendment A3 stage {stage!r} requires protocol_version in {allowed_versions}, got {meta['protocol_version']!r}"
        )

    target_lock2_sha = expected_parent_lock2_sha256 or assert_parent_lock2()
    if meta["parent_lock2_sha256"] != target_lock2_sha:
        raise ValueError(
            f"Amendment A3 run metadata parent_lock2_sha256={meta['parent_lock2_sha256']!r} != expected {target_lock2_sha!r}"
        )
    if meta["protocol_config_sha256"] != target_lock2_sha:
        raise ValueError(
            f"Amendment A3 run metadata protocol_config_sha256={meta['protocol_config_sha256']!r} != expected {target_lock2_sha!r}"
        )

    target_a2_sha = expected_parent_a2_sha256 or assert_parent_a2()
    if meta["parent_a2_sha256"] != target_a2_sha:
        raise ValueError(
            f"Amendment A3 run metadata parent_a2_sha256={meta['parent_a2_sha256']!r} != expected {target_a2_sha!r}"
        )

    target_a3_sha = expected_a3_sha256 or protocol_config_a3_sha256()
    if meta["protocol_config_a3_sha256"] != target_a3_sha:
        raise ValueError(
            f"Amendment A3 run metadata protocol_config_a3_sha256={meta['protocol_config_a3_sha256']!r} != expected {target_a3_sha!r}"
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


def dump_a3_summary() -> dict[str, Any]:
    lock2_sha, a2_sha = assert_parents()
    return {
        "protocol_version": A3_PROTOCOL_VERSION,
        "parent_lock2_sha256": lock2_sha,
        "parent_a2_sha256": a2_sha,
        "protocol_config_a3_sha256": protocol_config_a3_sha256(),
        "exp_families": dict(A3_EXP_FAMILIES),
        "models": list(A3_MODELS.keys()),
        "stage_c_admitted": dict(A3_STAGE_C_ADMITTED),
        "stage_c_runs": stage_c_run_count(),
        "klt_arms": list(A3_KLT_ARMS),
        "klt_runs": klt_run_count(),
    }


if __name__ == "__main__":
    print(json.dumps(dump_a3_summary(), indent=2))
