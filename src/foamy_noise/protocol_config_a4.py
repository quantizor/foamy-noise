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
A4_PROTOCOL_VERSION = "rev2-amend-a4-lock"

A4_MODEL_KEY = "inkling2_mini"
A4_MODEL_ID = "thinkingmachines/Inkling-2-Mini"
A4_MODEL_REVISION = "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"
A4_EXPECTED_LAYER_INDICES: tuple[int, ...] = (0, 1, 2, 3)

A4_EXP_FAMILIES: dict[str, str] = {
    "mbpp_plus": "rev2_a4_mbpp_plus",
    "math500": "rev2_a4_math500",
}

A4_STATS_CONFIG: dict[str, Any] = {
    "ni_margin": 0.02,
    "c_inflate": 1.10,
    "n_boot": 10000,
    "boot_seed": 42,
    "alpha_two_sided": 0.05,
    "standalone_primary_pairs": (
        ("voronoi_kl15", "stock_pp0"),
        ("voronoi_kl35", "stock_pp0"),
    ),
    "stack_matched_pair": ("voronoi_kl35_minp0p10_t1p2", "min_p_0p10_t1p2_pp0"),
    "decoding_controls": (
        "stock_pp0",
        "min_p_0p10_t1p2_pp0",
        "min_p_0p10_t1p8_pp0",
    ),
}

A4_METRIC_DEFINITIONS: dict[str, str] = {
    "pass@1+": "Mean unbiased pass@1 across all 378 EvalPlus MBPP+ tasks (base + plus tests).",
    "pass@8+": "Fraction of all 378 EvalPlus MBPP+ tasks solved by >=1 of k=8 rollouts (base + plus tests).",
    "p1_base": "Mean unbiased pass@1 across all 378 MBPP base-test tasks.",
    "p8_base": "Fraction of all 378 MBPP base-test tasks solved by >=1 of k=8 rollouts.",
    "dist_ast_plus": "Mean distinct canonical passing Python AST hashes across all 378 tasks (0 when no rollout passes).",
    "dist_cf_plus": "Mean distinct passing control-flow signatures across all 378 tasks (0 when no rollout passes).",
    "pass@1": "Mean unbiased pass@1 across all 500 HuggingFaceH4/MATH-500 test tasks graded via math-verify.",
    "pass@8": "Fraction of all 500 MATH-500 test tasks solved by >=1 of k=8 rollouts.",
    "L4_5_pass1": "Mean unbiased pass@1 restricted to MATH-500 difficulty Level 4 and Level 5 tasks.",
    "L4_5_pass8": "Fraction of MATH-500 Level 4 and Level 5 tasks solved by >=1 of k=8 rollouts.",
    "empty_rate": "Fraction of generations matching protocol_config.is_empty_generation(text).",
    "zero_token_eos_rate": "Fraction of generations with zero non-special output tokens.",
}

A4_BENCHMARKS: dict[str, dict[str, Any]] = {
    "mbpp_plus": {
        "dataset": "evalplus/mbppplus",
        "n_prompts": 378,
        "k_rollouts": 8,
        "max_tokens": 1024,
        "max_model_len": 4096,
        "dose_transfer_n": 64,
        "ni_margin": 0.02,
        "c_inflate": 1.10,
    },
    "math500": {
        "dataset": "HuggingFaceH4/MATH-500",
        "split": "test",
        "n_prompts": 500,
        "k_rollouts": 8,
        "max_tokens": 2048,
        "max_model_len": 6144,
        "dose_transfer_n": 64,
        "ni_margin": 0.02,
        "c_inflate": 1.10,
    },
}

_STOCK_SAMPLER: dict[str, Any] = {
    "temperature": 0.7,
    "top_p": 0.8,
    "top_k": 20,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

_MINP_T1P2_SAMPLER: dict[str, Any] = {
    "temperature": 1.2,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.10,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

_MINP_T1P8_SAMPLER: dict[str, Any] = {
    "temperature": 1.8,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.10,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
}

A4_ARMS: dict[str, dict[str, Any]] = {
    "stock_pp0": {
        "kind": "decoding",
        "geometry": "none",
        "dose_key": None,
        "sampler": dict(_STOCK_SAMPLER),
        "n_seeds": 1,
    },
    "min_p_0p10_t1p2_pp0": {
        "kind": "decoding",
        "geometry": "none",
        "dose_key": None,
        "sampler": dict(_MINP_T1P2_SAMPLER),
        "n_seeds": 1,
    },
    "min_p_0p10_t1p8_pp0": {
        "kind": "decoding",
        "geometry": "none",
        "dose_key": None,
        "sampler": dict(_MINP_T1P8_SAMPLER),
        "n_seeds": 1,
    },
    "voronoi_kl15": {
        "kind": "prefill",
        "geometry": "voronoi",
        "dose_key": "const_kl15",
        "sampler": dict(_STOCK_SAMPLER),
        "n_seeds": 10,
    },
    "voronoi_kl35": {
        "kind": "prefill",
        "geometry": "voronoi",
        "dose_key": "const_kl35",
        "sampler": dict(_STOCK_SAMPLER),
        "n_seeds": 10,
    },
    "voronoi_kl35_minp0p10_t1p2": {
        "kind": "prefill",
        "geometry": "voronoi",
        "dose_key": "const_kl35",
        "sampler": dict(_MINP_T1P2_SAMPLER),
        "n_seeds": 10,
    },
}

A4_REQUIRED_META_KEYS: tuple[str, ...] = pc.REQUIRED_META_KEYS + (
    "arm",
    "rsp_tokens_injected",
    "z0_max_logit_diff",
    "empty_rate",
    "zero_token_eos_rate",
    "think_token_generations",
    "max_num_seqs",
    "parent_lock2_sha256",
    "parent_a2_sha256",
    "protocol_config_a4_sha256",
)


def assert_a4_parent_locks() -> tuple[str, str]:
    actual_lock2 = pc.protocol_config_sha256()
    if actual_lock2 != PARENT_LOCK2_SHA256:
        raise RuntimeError(
            f"Parent Lock #2 SHA256 mismatch: actual={actual_lock2!r} != expected={PARENT_LOCK2_SHA256!r}"
        )
    actual_a2 = pca2.protocol_config_a2_sha256()
    if actual_a2 != PARENT_A2_SHA256:
        raise RuntimeError(
            f"Parent A2 SHA256 mismatch: actual={actual_a2!r} != expected={PARENT_A2_SHA256!r}"
        )
    return actual_lock2, actual_a2


def protocol_config_a4_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def lookup_a4_arm(arm_name: str) -> dict[str, Any]:
    if arm_name not in A4_ARMS:
        raise ValueError(f"Unknown Amendment A4 arm {arm_name!r}; expected one of {tuple(A4_ARMS)}")
    entry = dict(A4_ARMS[arm_name])
    entry["sampler"] = dict(entry["sampler"])
    return entry


def get_a4_dose(dose_key: str | None) -> dict[str, Any]:
    if dose_key is None:
        return {"kind": "none", "rho": 0.0}
    doses = pca2.A2_CALIBRATED_DOSES[A4_MODEL_KEY]
    if dose_key not in doses:
        raise ValueError(f"Unknown A4 dose_key {dose_key!r} for {A4_MODEL_KEY}")
    entry = doses[dose_key]
    return {
        "kind": "prefill_rho",
        "dose_key": dose_key,
        "rho": float(entry["rho"]),
        "source_cal_kl_fwd_nats": float(entry["kl_fwd_nats"]),
        "source_cal_split": "wildchat_0_32",
    }


def build_a4_run_schedule(
    benchmark: str,
    *,
    shard_idx: int = 0,
    num_shards: int = 1,
) -> list[dict[str, Any]]:
    if benchmark not in A4_BENCHMARKS:
        raise ValueError(f"Unknown Amendment A4 benchmark {benchmark!r}")
    if num_shards < 1 or not (0 <= shard_idx < num_shards):
        raise ValueError(f"Invalid sharding: shard_idx={shard_idx}, num_shards={num_shards}")
    full: list[dict[str, Any]] = []
    for arm_name, arm_cfg in A4_ARMS.items():
        for seed_idx in range(int(arm_cfg["n_seeds"])):
            full.append({"benchmark": benchmark, "arm": arm_name, "seed_idx": seed_idx, "arm_cfg": lookup_a4_arm(arm_name)})
    return [entry for idx, entry in enumerate(full) if idx % num_shards == shard_idx]


def validate_a4_run_meta(
    meta: dict[str, Any],
    *,
    benchmark: str,
    arm_name: str,
) -> None:
    missing = [k for k in A4_REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"Amendment A4 run metadata missing keys: {missing}")

    if benchmark not in A4_BENCHMARKS:
        raise ValueError(f"Unknown Amendment A4 benchmark {benchmark!r}")
    arm_cfg = lookup_a4_arm(arm_name)
    bcfg = A4_BENCHMARKS[benchmark]
    expected_family = A4_EXP_FAMILIES[benchmark]

    if meta["arm"] != arm_name:
        raise ValueError(f"A4 meta arm={meta['arm']!r} != {arm_name!r}")
    if meta["model_id"] != A4_MODEL_ID:
        raise ValueError(f"A4 meta model_id={meta['model_id']!r} != {A4_MODEL_ID!r}")
    if meta["model_revision"] != A4_MODEL_REVISION:
        raise ValueError(f"A4 meta model_revision={meta['model_revision']!r} != {A4_MODEL_REVISION!r}")
    if meta["benchmark"] != benchmark:
        raise ValueError(f"A4 meta benchmark={meta['benchmark']!r} != {benchmark!r}")
    if meta["exp_family"] != expected_family:
        raise ValueError(f"A4 meta exp_family={meta['exp_family']!r} != {expected_family!r}")
    if meta["protocol_version"] != A4_PROTOCOL_VERSION:
        raise ValueError(f"A4 meta protocol_version={meta['protocol_version']!r} != {A4_PROTOCOL_VERSION!r}")

    seed_idx = meta["seed_idx"]
    max_seeds = int(arm_cfg["n_seeds"])
    if not isinstance(seed_idx, int) or isinstance(seed_idx, bool) or not (0 <= seed_idx < max_seeds):
        raise ValueError(f"A4 meta seed_idx={seed_idx!r} out of range [0, {max_seeds})")

    if meta["p_perp"] is not False:
        raise ValueError(f"A4 meta p_perp must be False, got {meta['p_perp']!r}")
    if meta["dtype"] != "nvfp4_mxfp8":
        raise ValueError(f"A4 meta dtype={meta['dtype']!r} != 'nvfp4_mxfp8'")
    if meta["enforce_eager"] is not True:
        raise ValueError(f"A4 meta enforce_eager must be True, got {meta['enforce_eager']!r}")
    if float(meta["z0_max_logit_diff"]) != 0.0:
        raise ValueError(f"A4 meta z0_max_logit_diff={meta['z0_max_logit_diff']!r} != 0.0")
    if int(meta["rsp_tokens_injected"]) != 0:
        raise ValueError(f"A4 meta rsp_tokens_injected={meta['rsp_tokens_injected']!r} != 0")
    for rate_key in ("empty_rate", "zero_token_eos_rate"):
        rv = meta[rate_key]
        if not isinstance(rv, (int, float)) or isinstance(rv, bool) or not (0.0 <= float(rv) <= 1.0):
            raise ValueError(f"A4 meta {rate_key}={rv!r} must be in [0, 1]")
    tg = meta["think_token_generations"]
    if not isinstance(tg, int) or isinstance(tg, bool) or tg < 0:
        raise ValueError(f"A4 meta think_token_generations={tg!r} must be non-negative int")
    mns = meta["max_num_seqs"]
    if not isinstance(mns, int) or isinstance(mns, bool) or mns <= 0:
        raise ValueError(f"A4 meta max_num_seqs={mns!r} must be positive int")

    if tuple(meta["layer_indices"]) != A4_EXPECTED_LAYER_INDICES:
        raise ValueError(
            f"A4 meta layer_indices={meta['layer_indices']!r} != {list(A4_EXPECTED_LAYER_INDICES)!r}"
        )

    sp = meta["sampling_params"]
    if not isinstance(sp, dict):
        raise ValueError("A4 meta sampling_params must be a dict")
    for key, expected_val in arm_cfg["sampler"].items():
        if sp.get(key) != expected_val:
            raise ValueError(f"A4 meta sampling_params[{key!r}]={sp.get(key)!r} != {expected_val!r}")
    if sp.get("max_tokens") != int(bcfg["max_tokens"]):
        raise ValueError(f"A4 meta sampling_params['max_tokens']={sp.get('max_tokens')!r} != {bcfg['max_tokens']!r}")

    lock2_sha, a2_sha = assert_a4_parent_locks()
    if meta["parent_lock2_sha256"] != lock2_sha or meta["protocol_config_sha256"] != lock2_sha:
        raise ValueError("A4 meta parent_lock2_sha256 mismatch")
    if meta["parent_a2_sha256"] != a2_sha:
        raise ValueError("A4 meta parent_a2_sha256 mismatch")
    if meta["protocol_config_a4_sha256"] != protocol_config_a4_sha256():
        raise ValueError("A4 meta protocol_config_a4_sha256 mismatch")

    expected_dose = get_a4_dose(arm_cfg["dose_key"])
    if meta["calibration_dose"] != expected_dose:
        raise ValueError(f"A4 meta calibration_dose={meta['calibration_dose']!r} != {expected_dose!r}")

    realized_kl0 = meta["realized_kl0"]
    if not isinstance(realized_kl0, (int, float)) or isinstance(realized_kl0, bool) or not math.isfinite(float(realized_kl0)):
        raise ValueError(f"A4 meta realized_kl0 must be finite numeric, got {realized_kl0!r}")

    if arm_cfg["kind"] == "prefill":
        if int(meta["expected_prefill_tokens"]) <= 0:
            raise ValueError(
                f"Prefill arm {arm_name!r} requires expected_prefill_tokens > 0, got {meta['expected_prefill_tokens']!r}"
            )
        if float(realized_kl0) <= 0.0:
            raise ValueError(f"Prefill arm {arm_name!r} requires realized_kl0 > 0, got {realized_kl0!r}")
    else:
        if int(meta["expected_prefill_tokens"]) != 0:
            raise ValueError(
                f"Decoding arm {arm_name!r} requires expected_prefill_tokens == 0, got {meta['expected_prefill_tokens']!r}"
            )
        if float(realized_kl0) != 0.0:
            raise ValueError(f"Decoding arm {arm_name!r} requires realized_kl0 == 0.0, got {realized_kl0!r}")

    if meta["prefill_tokens_injected"] != meta["expected_prefill_tokens"]:
        raise ValueError(
            f"Token conservation failed: {meta['prefill_tokens_injected']} != {meta['expected_prefill_tokens']}"
        )
    if meta["decode_tokens_injected"] != 0:
        raise ValueError(f"Decode hook leakage: decode_tokens_injected={meta['decode_tokens_injected']}")

    n_expected = int(bcfg["n_prompts"])
    if not isinstance(meta["prompt_ids"], list) or len(meta["prompt_ids"]) != n_expected:
        raise ValueError(f"A4 meta prompt_ids length must be {n_expected}, got {len(meta.get('prompt_ids', []))}")


if __name__ == "__main__":
    lock2_sha, a2_sha = assert_a4_parent_locks()
    print(
        json.dumps(
            {
                "protocol_version": A4_PROTOCOL_VERSION,
                "parent_lock2_sha256": lock2_sha,
                "parent_a2_sha256": a2_sha,
                "protocol_config_a4_sha256": protocol_config_a4_sha256(),
                "model_id": A4_MODEL_ID,
                "model_revision": A4_MODEL_REVISION,
                "arms": list(A4_ARMS.keys()),
                "runs_per_benchmark": sum(int(a["n_seeds"]) for a in A4_ARMS.values()),
            },
            indent=2,
        )
    )
