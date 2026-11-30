from __future__ import annotations

import math
from typing import Any

import numpy as np

DEFAULT_N_BOOT = 10000
DEFAULT_N_FLIPS = 10000
DEFAULT_SEED = 42
DEFAULT_MBPP_NI_MARGIN = 0.02
DEFAULT_MBPP_C_INFLATE = 1.10
DEFAULT_STAGE_C_C_INFLATE = 1.06
STAGE_C_BASE_ARM = "min_p_0p10_t1p2_pp0"
STAGE_C_GEN_NI_LOWER = -0.05
STAGE_C_UTIL_NI_LOWER = -0.10
ALPHA_TWO_SIDED = 0.05
SIGNFLIP_CONDITIONAL_LABEL = "conditional on the realized W seeds"
SIGNFLIP_TIE_TOL = 1e-15


def _validate_positive_int(value: int, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 1:
        raise ValueError(f"{name} must be a positive integer, got {value!r}")
    return int(value)


def _validate_c_inflate(value: float, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float, np.number)):
        raise ValueError(f"{name} must be numeric, got {value!r}")
    val = float(value)
    if not math.isfinite(val) or val < 1.0:
        raise ValueError(f"{name} must be finite and >= 1.0, got {value!r}")
    return val


def _validate_2d_finite(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim != 2 or out.shape[0] < 1 or out.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 2D array (n_seeds, n_prompts), got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values")
    return out


def _validate_1d_or_single_row_finite(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 2 and out.shape[0] == 1:
        out = out[0]
    elif out.ndim != 1:
        raise ValueError(f"{name} must have shape (n_prompts,) or (1, n_prompts), got shape {out.shape}")
    if out.shape[0] < 1:
        raise ValueError(f"{name} must be non-empty, got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values")
    return out


def _make_boot_weights(rng: np.random.Generator, n_boot: int, size: int) -> np.ndarray:
    idx = rng.integers(0, size, size=(n_boot, size))
    counts = np.zeros((n_boot, size), dtype=np.int64)
    rows = np.repeat(np.arange(n_boot), size)
    np.add.at(counts, (rows, idx.ravel()), 1)
    return counts.astype(np.float64) / float(size)


def _summarize_boot(diff_obs: float, boot_diffs: np.ndarray, n_boot: int) -> dict[str, Any]:
    ci_lo = float(np.percentile(boot_diffs, 2.5))
    ci_hi = float(np.percentile(boot_diffs, 97.5))
    se = float(np.std(boot_diffs, ddof=1)) if n_boot > 1 else 0.0
    n_le0 = int(np.sum(boot_diffs <= 0.0))
    n_ge0 = int(np.sum(boot_diffs >= 0.0))
    denom = float(n_boot + 1)
    p_pos_one_sided = float((1 + n_le0) / denom)
    p_neg_one_sided = float((1 + n_ge0) / denom)
    p_two_sided = float(min(1.0, 2.0 * (1 + min(n_le0, n_ge0)) / denom))
    return {
        "diff": diff_obs,
        "ci95": [ci_lo, ci_hi],
        "se": se,
        "p_two_sided": p_two_sided,
        "p_pos_one_sided": p_pos_one_sided,
        "p_neg_one_sided": p_neg_one_sided,
    }


def _crossed_diff_boot(
    diff_mat: np.ndarray,
    *,
    c_inflate: float,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    n_seeds, n_prompts = diff_mat.shape
    diff_obs = float(diff_mat.mean())
    seed_means = diff_mat.mean(axis=1)
    within_mat = diff_mat - seed_means[:, None]

    rng = np.random.default_rng(seed)
    w_s = _make_boot_weights(rng, n_boot, n_seeds)
    w_p = _make_boot_weights(rng, n_boot, n_prompts)

    seed_dev = w_s @ (seed_means - diff_obs)
    within = np.sum((w_s @ within_mat) * w_p, axis=1)
    boot_diffs = diff_obs + c_inflate * seed_dev + within
    return _summarize_boot(diff_obs, boot_diffs, n_boot)


def two_level_paired_boot(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    *,
    c_inflate: float,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    arr_a = _validate_2d_finite(mat_a, "mat_a")
    arr_b = _validate_2d_finite(mat_b, "mat_b")
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Paired arrays must have identical shapes, got {arr_a.shape} vs {arr_b.shape}")
    c_val = _validate_c_inflate(c_inflate, "c_inflate")
    n_boot_val = _validate_positive_int(n_boot, "n_boot")

    n_seeds, n_prompts = arr_a.shape
    summary = _crossed_diff_boot(arr_a - arr_b, c_inflate=c_val, n_boot=n_boot_val, seed=seed)
    summary.update(
        {
            "c_inflate": c_val,
            "n_boot": n_boot_val,
            "n_seeds": int(n_seeds),
            "n_prompts": int(n_prompts),
        }
    )
    return summary


def two_level_indep_boot(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    *,
    c_a: float,
    c_b: float,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    arr_a = _validate_2d_finite(mat_a, "mat_a")
    arr_b = _validate_2d_finite(mat_b, "mat_b")
    if arr_a.shape[1] != arr_b.shape[1]:
        raise ValueError(
            f"Independent-seed arrays must share n_prompts, got {arr_a.shape[1]} vs {arr_b.shape[1]}"
        )
    c_a_val = _validate_c_inflate(c_a, "c_a")
    c_b_val = _validate_c_inflate(c_b, "c_b")
    n_boot_val = _validate_positive_int(n_boot, "n_boot")

    n_seeds_a, n_prompts = arr_a.shape
    n_seeds_b = arr_b.shape[0]
    a_bar = float(arr_a.mean())
    b_bar = float(arr_b.mean())
    diff_obs = a_bar - b_bar
    sa_bar = arr_a.mean(axis=1)
    sb_bar = arr_b.mean(axis=1)
    a_cs = arr_a - sa_bar[:, None]
    b_cs = arr_b - sb_bar[:, None]

    rng = np.random.default_rng(seed)
    w_sa = _make_boot_weights(rng, n_boot_val, n_seeds_a)
    w_sb = _make_boot_weights(rng, n_boot_val, n_seeds_b)
    w_p = _make_boot_weights(rng, n_boot_val, n_prompts)

    seed_dev_a = w_sa @ (sa_bar - a_bar)
    seed_dev_b = w_sb @ (sb_bar - b_bar)
    within_diff = np.sum((w_sa @ a_cs - w_sb @ b_cs) * w_p, axis=1)
    boot_diffs = diff_obs + c_a_val * seed_dev_a - c_b_val * seed_dev_b + within_diff

    summary = _summarize_boot(diff_obs, boot_diffs, n_boot_val)
    summary.update(
        {
            "c_a": c_a_val,
            "c_b": c_b_val,
            "n_boot": n_boot_val,
            "n_seeds_a": int(n_seeds_a),
            "n_seeds_b": int(n_seeds_b),
            "n_prompts": int(n_prompts),
        }
    )
    return summary


def two_level_asym_boot(
    mat_a: np.ndarray,
    vec_b: np.ndarray,
    *,
    c_inflate: float,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    arr_a = _validate_2d_finite(mat_a, "mat_a")
    arr_b = _validate_1d_or_single_row_finite(vec_b, "vec_b")
    if arr_a.shape[1] != arr_b.shape[0]:
        raise ValueError(
            f"Asymmetric arrays must share n_prompts, got mat_a={arr_a.shape} vs vec_b={arr_b.shape}"
        )
    c_val = _validate_c_inflate(c_inflate, "c_inflate")
    n_boot_val = _validate_positive_int(n_boot, "n_boot")

    n_seeds_a, n_prompts = arr_a.shape
    summary = _crossed_diff_boot(arr_a - arr_b[None, :], c_inflate=c_val, n_boot=n_boot_val, seed=seed)
    summary.update(
        {
            "c_inflate": c_val,
            "n_boot": n_boot_val,
            "n_seeds_a": int(n_seeds_a),
            "n_prompts": int(n_prompts),
        }
    )
    return summary


def holm_bonferroni(
    raw_pvals: dict[str, float],
    family_size: int | None = None,
) -> dict[str, float]:
    n_items = len(raw_pvals)
    if family_size is None:
        m = n_items
    else:
        if isinstance(family_size, bool) or not isinstance(family_size, (int, np.integer)):
            raise ValueError(f"family_size must be an integer or None, got {family_size!r}")
        m = int(family_size)
        if m < n_items:
            raise ValueError(f"family_size={m} cannot be smaller than len(raw_pvals)={n_items}")
    if n_items == 0:
        return {}

    validated: dict[str, float] = {}
    for key, raw_p in raw_pvals.items():
        if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float, np.number)):
            raise ValueError(f"p-value for {key!r} must be numeric, got {raw_p!r}")
        p_val = float(raw_p)
        if not math.isfinite(p_val) or p_val < 0.0 or p_val > 1.0:
            raise ValueError(f"p-value for {key!r} must be in [0, 1], got {raw_p!r}")
        validated[key] = p_val

    ordered_keys = sorted(validated.keys(), key=lambda k: (validated[k], k))
    adjusted_map: dict[str, float] = {}
    running_max = 0.0
    for rank, key in enumerate(ordered_keys):
        scaled = min(1.0, validated[key] * float(m - rank))
        running_max = max(running_max, scaled)
        adjusted_map[key] = running_max

    return {key: adjusted_map[key] for key in raw_pvals}


def prompt_mean_mc_signflip(
    mat_a: np.ndarray,
    mat_b: np.ndarray,
    *,
    n_flips: int = DEFAULT_N_FLIPS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    arr_a = _validate_2d_finite(mat_a, "mat_a")
    arr_b = _validate_2d_finite(mat_b, "mat_b")
    if arr_a.shape != arr_b.shape:
        raise ValueError(f"Sign-flip arrays must have identical shapes, got {arr_a.shape} vs {arr_b.shape}")
    n_flips_val = _validate_positive_int(n_flips, "n_flips")

    n_seeds, n_prompts = arr_a.shape
    prompt_diffs = (arr_a - arr_b).mean(axis=0)
    diff_obs = float(prompt_diffs.mean())

    rng = np.random.default_rng(seed)
    signs = 2.0 * rng.integers(0, 2, size=(n_flips_val, n_prompts), dtype=np.int8) - 1.0
    flip_means = (signs @ prompt_diffs) / float(n_prompts)
    n_extreme = int(np.sum(np.abs(flip_means) >= abs(diff_obs) - SIGNFLIP_TIE_TOL))
    p_two_sided = float((1 + n_extreme) / float(n_flips_val + 1))

    return {
        "label": SIGNFLIP_CONDITIONAL_LABEL,
        "diff": diff_obs,
        "p_two_sided": p_two_sided,
        "n_flips": n_flips_val,
        "n_prompts": int(n_prompts),
        "n_seeds": int(n_seeds),
        "n_nonzero_prompts": int(np.sum(np.abs(prompt_diffs) > SIGNFLIP_TIE_TOL)),
    }


def evaluate_mbpp_tost_and_sup(
    pass1_a: np.ndarray,
    pass1_b: np.ndarray,
    pass8_a: np.ndarray,
    pass8_b: np.ndarray,
    *,
    ni_margin: float = DEFAULT_MBPP_NI_MARGIN,
    c_inflate: float = DEFAULT_MBPP_C_INFLATE,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    if isinstance(ni_margin, bool) or not isinstance(ni_margin, (int, float, np.number)):
        raise ValueError(f"ni_margin must be numeric, got {ni_margin!r}")
    margin_val = float(ni_margin)
    if not math.isfinite(margin_val) or margin_val <= 0.0:
        raise ValueError(f"ni_margin must be finite and > 0, got {ni_margin!r}")

    p1_a = _validate_2d_finite(pass1_a, "pass1_a")
    p8_a = _validate_2d_finite(pass8_a, "pass8_a")
    if p1_a.shape != p8_a.shape:
        raise ValueError(f"pass1_a and pass8_a must have identical shapes, got {p1_a.shape} vs {p8_a.shape}")
    p1_b = _validate_1d_or_single_row_finite(pass1_b, "pass1_b")
    p8_b = _validate_1d_or_single_row_finite(pass8_b, "pass8_b")
    if p1_b.shape != p8_b.shape:
        raise ValueError(f"pass1_b and pass8_b must have identical shapes, got {p1_b.shape} vs {p8_b.shape}")

    m_ni = two_level_asym_boot(p1_a, p1_b, c_inflate=c_inflate, n_boot=n_boot, seed=seed)
    m_sup = two_level_asym_boot(p8_a, p8_b, c_inflate=c_inflate, n_boot=n_boot, seed=seed)

    ci_lo, ci_hi = m_ni["ci95"]
    m_ni_passed = bool(ci_lo > -margin_val and ci_hi < margin_val)
    m_sup_ungated_passed = bool(m_sup["p_two_sided"] < ALPHA_TWO_SIDED and m_sup["diff"] > 0.0)
    m_sup_passed = bool(m_ni_passed and m_sup_ungated_passed)

    return {
        "ni_margin": margin_val,
        "c_inflate": float(c_inflate),
        "m_ni": m_ni,
        "m_ni_passed": m_ni_passed,
        "m_sup": m_sup,
        "m_sup_ungated_passed": m_sup_ungated_passed,
        "m_sup_passed": m_sup_passed,
    }


def evaluate_stage_c_responsiveness(
    stack_util: np.ndarray,
    stack_gen: np.ndarray,
    decoding_arms: dict[str, tuple[np.ndarray, np.ndarray]],
    *,
    c_inflate: float = DEFAULT_STAGE_C_C_INFLATE,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    u_stack_mat = _validate_2d_finite(stack_util, "stack_util")
    g_stack_mat = _validate_2d_finite(stack_gen, "stack_gen")
    if u_stack_mat.shape != g_stack_mat.shape:
        raise ValueError(
            f"stack_util and stack_gen must have identical shapes, got {u_stack_mat.shape} vs {g_stack_mat.shape}"
        )
    if not decoding_arms:
        raise ValueError("decoding_arms must be non-empty")
    if STAGE_C_BASE_ARM not in decoding_arms:
        raise ValueError(f"decoding_arms must contain base arm {STAGE_C_BASE_ARM!r}")

    n_prompts = u_stack_mat.shape[1]
    validated_arms: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    arm_means: dict[str, tuple[float, float]] = {}
    for arm_name, pair in decoding_arms.items():
        if not isinstance(pair, tuple) or len(pair) != 2:
            raise ValueError(f"decoding_arms[{arm_name!r}] must be a (utility, gen_score) 2-tuple")
        arm_u = _validate_1d_or_single_row_finite(pair[0], f"decoding_arms[{arm_name!r}][0]")
        arm_g = _validate_1d_or_single_row_finite(pair[1], f"decoding_arms[{arm_name!r}][1]")
        if arm_u.shape[0] != n_prompts or arm_g.shape[0] != n_prompts:
            raise ValueError(
                f"decoding_arms[{arm_name!r}] prompt count mismatch: expected {n_prompts}, "
                f"got ({arm_u.shape[0]}, {arm_g.shape[0]})"
            )
        validated_arms[arm_name] = (arm_u, arm_g)
        arm_means[arm_name] = (float(arm_u.mean()), float(arm_g.mean()))

    u_stack_mean = float(u_stack_mat.mean())
    g_stack_mean = float(g_stack_mat.mean())

    dominating_arms = sorted(
        name
        for name, (u_d, g_d) in arm_means.items()
        if u_d >= u_stack_mean and g_d >= g_stack_mean and (u_d > u_stack_mean or g_d > g_stack_mean)
    )
    criterion1_passed = len(dominating_arms) == 0

    base_u = validated_arms[STAGE_C_BASE_ARM][0]
    c2_boot = two_level_asym_boot(u_stack_mat, base_u, c_inflate=c_inflate, n_boot=n_boot, seed=seed)
    criterion2_passed = bool(c2_boot["p_two_sided"] < ALPHA_TWO_SIDED and c2_boot["diff"] > 0.0)

    c_gen = sorted(name for name, (_, g_d) in arm_means.items() if g_d >= g_stack_mean)
    c_util = sorted(name for name, (u_d, _) in arm_means.items() if u_d >= u_stack_mean)

    branch1_result: dict[str, Any] | None = None
    branch2_result: dict[str, Any] | None = None

    if c_gen:
        comp_gen = min(c_gen, key=lambda name: (-arm_means[name][0], -arm_means[name][1], name))
        comp_u, comp_g = validated_arms[comp_gen]
        b1_util = two_level_asym_boot(u_stack_mat, comp_u, c_inflate=c_inflate, n_boot=n_boot, seed=seed)
        b1_gen = two_level_asym_boot(g_stack_mat, comp_g, c_inflate=c_inflate, n_boot=n_boot, seed=seed)
        b1_passed = bool(
            b1_util["p_two_sided"] < ALPHA_TWO_SIDED
            and b1_util["diff"] > 0.0
            and b1_gen["ci95"][0] >= STAGE_C_GEN_NI_LOWER
        )
        branch1_result = {
            "passed": b1_passed,
            "comparator": comp_gen,
            "comparator_means": {"utility": arm_means[comp_gen][0], "gen_score": arm_means[comp_gen][1]},
            "utility": b1_util,
            "gen_score": b1_gen,
            "gen_ni_lower_bound": STAGE_C_GEN_NI_LOWER,
        }

    if c_util:
        comp_util = min(c_util, key=lambda name: (-arm_means[name][1], -arm_means[name][0], name))
        comp_u, comp_g = validated_arms[comp_util]
        b2_gen = two_level_asym_boot(g_stack_mat, comp_g, c_inflate=c_inflate, n_boot=n_boot, seed=seed)
        b2_util = two_level_asym_boot(u_stack_mat, comp_u, c_inflate=c_inflate, n_boot=n_boot, seed=seed)
        b2_passed = bool(
            b2_gen["p_two_sided"] < ALPHA_TWO_SIDED
            and b2_gen["diff"] > 0.0
            and b2_util["ci95"][0] >= STAGE_C_UTIL_NI_LOWER
        )
        branch2_result = {
            "passed": b2_passed,
            "comparator": comp_util,
            "comparator_means": {"utility": arm_means[comp_util][0], "gen_score": arm_means[comp_util][1]},
            "gen_score": b2_gen,
            "utility": b2_util,
            "util_ni_lower_bound": STAGE_C_UTIL_NI_LOWER,
        }

    if branch1_result is not None and branch2_result is not None:
        c3_case = "both_non_empty"
        criterion3_passed = bool(branch1_result["passed"] or branch2_result["passed"])
    elif branch1_result is not None:
        c3_case = "only_c_gen"
        criterion3_passed = bool(branch1_result["passed"])
    elif branch2_result is not None:
        c3_case = "only_c_util"
        criterion3_passed = bool(branch2_result["passed"])
    else:
        c3_case = "dominates_all_27_both_axes"
        criterion3_passed = True

    responsive = bool(criterion1_passed and criterion2_passed and criterion3_passed)
    return {
        "responsive": responsive,
        "stack_means": {"utility": u_stack_mean, "gen_score": g_stack_mean},
        "n_decoding_arms": len(validated_arms),
        "criterion1_pareto_undominated": {
            "passed": criterion1_passed,
            "dominating_arms": dominating_arms,
        },
        "criterion2_beats_base": {
            "passed": criterion2_passed,
            "comparator": STAGE_C_BASE_ARM,
            "utility": c2_boot,
        },
        "criterion3_frontier_lift": {
            "passed": criterion3_passed,
            "case": c3_case,
            "c_gen_arms": c_gen,
            "c_util_arms": c_util,
            "branch1": branch1_result,
            "branch2": branch2_result,
        },
    }


STAGE_B_P6_UTIL_NI_LOWER = -0.10
STAGE_B_HOLM_FAMILY_SIZE = 6
STAGE_B_P3_SIGNFLIP_MAX_EMPTIES = 20
STAGE_B_K_ROLLOUTS = 10
STAGE_B_STACK_ARM = "voronoi_kl35_minp0p10_t1p2"
STAGE_B_P6_COMPARATOR = "min_p_0p10_t1p8_pp0"
STAGE_B_P3_SIGNFLIP_LABEL = "conditional on the 10 realized W seeds"
_STAGE_B_INFLATION: dict[str, Any] = {
    "paired_S20": 1.02,
    "paired_S10_p3": 1.06,
    "paired_S10_p4": 1.10,
    "indep_S20_vs_S10": {"c_s20": 1.02, "c_s10": 1.02},
    "asym_S10_vs_S1_nb": 1.06,
}
STAGE_B_PARETO_ARMS: tuple[str, ...] = (
    ("stock_pp0",)
    + tuple(
        f"min_p_{mp}_t{temp}_pp0"
        for mp in ("0p05", "0p10", "0p15", "0p20", "0p30")
        for temp in ("1p2", "1p5", "1p8", "2p0")
    )
    + (
        "open8_t1p5_mp0p05_to_stock_pp0",
        "open16_t1p5_mp0p05_to_stock_pp0",
        "open32_t1p5_mp0p05_to_stock_pp0",
        "open16_t1p8_mp0p10_to_stock_pp0",
        "open8_t1p5_mp0p05_to_minp0p10_t1p2",
        "open16_t1p5_mp0p05_to_minp0p10_t1p2",
        "open32_t1p5_mp0p05_to_minp0p10_t1p2",
        "open16_t1p8_mp0p10_to_minp0p10_t1p2",
        "open32_t1p8_mp0p10_to_minp0p10_t1p2",
        "open16_t1p8_mp0p05_to_minp0p10_t1p2",
    )
)
STAGE_B_FAMILY1_ARMS: dict[str, int] = {
    "voronoi_kl35": 20,
    "sphere_iid_kl35": 20,
    "voronoi_kl55": 20,
    "sphere_iid_kl55": 20,
    "rsp_cal_kl35": 10,
    "gaussian_cal_kl55": 10,
    STAGE_B_STACK_ARM: 10,
    STAGE_B_P6_COMPARATOR: 1,
}
_STAGE_B_PAIRED_HYPOTHESES = (
    ("P1", "voronoi_kl35", "sphere_iid_kl35", "utility", 1, 20, "paired_S20"),
    ("P2", "voronoi_kl55", "sphere_iid_kl55", "utility", 1, 20, "paired_S20"),
    ("P3", "sphere_iid_kl55", "gaussian_cal_kl55", "empty_rate", -1, 10, "paired_S10_p3"),
    ("P4", "sphere_iid_kl55", "gaussian_cal_kl55", "gen_score", 1, 10, "paired_S10_p4"),
)


def _stage_b_arm_matrix(
    metrics: dict[str, dict[str, np.ndarray]],
    arm: str,
    metric: str,
    n_seeds: int,
    n_prompts: int,
) -> np.ndarray:
    if arm not in metrics:
        raise ValueError(f"metrics is missing Stage B arm {arm!r}")
    if metric not in metrics[arm]:
        raise ValueError(f"metrics[{arm!r}] is missing metric {metric!r}")
    name = f"metrics[{arm!r}][{metric!r}]"
    if n_seeds == 1:
        mat = _validate_1d_or_single_row_finite(metrics[arm][metric], name)[None, :]
    else:
        mat = _validate_2d_finite(metrics[arm][metric], name)
    if mat.shape[0] != n_seeds:
        raise ValueError(f"{name} must have exactly {n_seeds} seeds, got shape {mat.shape}")
    if mat.shape[1] != n_prompts:
        raise ValueError(f"{name} must have {n_prompts} prompts, got shape {mat.shape}")
    return mat


def evaluate_stage_b_family1(
    metrics: dict[str, dict[str, np.ndarray]],
    *,
    n_boot: int = DEFAULT_N_BOOT,
    n_flips: int = DEFAULT_N_FLIPS,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    anchor = metrics.get("voronoi_kl35", {}).get("utility")
    if anchor is None:
        raise ValueError("metrics is missing Stage B arm 'voronoi_kl35' metric 'utility'")
    n_prompts = _validate_2d_finite(anchor, "metrics['voronoi_kl35']['utility']").shape[1]

    def mat(arm: str, metric: str) -> np.ndarray:
        return _stage_b_arm_matrix(metrics, arm, metric, STAGE_B_FAMILY1_ARMS[arm], n_prompts)

    hypotheses: dict[str, dict[str, Any]] = {}
    raw_p: dict[str, float] = {}

    for hid, arm_a, arm_b, metric, sign, n_shared, key in _STAGE_B_PAIRED_HYPOTHESES:
        mat_a = mat(arm_a, metric)[:n_shared]
        mat_b = mat(arm_b, metric)[:n_shared]
        c_val = _STAGE_B_INFLATION[key]
        boot = two_level_paired_boot(mat_a, mat_b, c_inflate=c_val, n_boot=n_boot, seed=seed)
        entry: dict[str, Any] = {
            "comparator": f"{arm_a} vs {arm_b}",
            "arm_a": arm_a,
            "arm_b": arm_b,
            "metric": metric,
            "direction": ">" if sign > 0 else "<",
            "statistic": "paired_two_level_crossed_bootstrap",
            "shared_seeds": list(range(n_shared)),
            "inflation_key": key,
            "inflation": c_val,
            "point_estimate": boot["diff"],
            "ci95": boot["ci95"],
            "raw_p": boot["p_two_sided"],
            "bootstrap": boot,
            "directional": bool(boot["diff"] * sign > 0.0),
        }
        if hid == "P3":
            total_empties = int(round(float(mat_a.sum() + mat_b.sum()) * STAGE_B_K_ROLLOUTS))
            entry["total_empties"] = total_empties
            if total_empties <= STAGE_B_P3_SIGNFLIP_MAX_EMPTIES:
                signflip = prompt_mean_mc_signflip(mat_a, mat_b, n_flips=n_flips, seed=seed)
                signflip["label"] = STAGE_B_P3_SIGNFLIP_LABEL
                entry["secondary_signflip"] = signflip
            else:
                entry["secondary_signflip"] = None
        hypotheses[hid] = entry
        raw_p[hid] = boot["p_two_sided"]

    c_indep = _STAGE_B_INFLATION["indep_S20_vs_S10"]
    p5_boot = two_level_indep_boot(
        mat("voronoi_kl35", "utility"),
        mat("rsp_cal_kl35", "utility"),
        c_a=c_indep["c_s20"],
        c_b=c_indep["c_s10"],
        n_boot=n_boot,
        seed=seed,
    )
    hypotheses["P5"] = {
        "comparator": "voronoi_kl35 vs rsp_cal_kl35",
        "arm_a": "voronoi_kl35",
        "arm_b": "rsp_cal_kl35",
        "metric": "utility",
        "direction": ">",
        "statistic": "independent_seed_paired_prompt_two_level_crossed_bootstrap",
        "inflation_key": "indep_S20_vs_S10",
        "inflation": dict(c_indep),
        "point_estimate": p5_boot["diff"],
        "ci95": p5_boot["ci95"],
        "raw_p": p5_boot["p_two_sided"],
        "bootstrap": p5_boot,
        "directional": bool(p5_boot["diff"] > 0.0),
    }
    raw_p["P5"] = p5_boot["p_two_sided"]

    c_p6 = _STAGE_B_INFLATION["asym_S10_vs_S1_nb"]
    stack_g = mat(STAGE_B_STACK_ARM, "gen_score")
    stack_u = mat(STAGE_B_STACK_ARM, "utility")
    comp_g = mat(STAGE_B_P6_COMPARATOR, "gen_score")[0]
    comp_u = mat(STAGE_B_P6_COMPARATOR, "utility")[0]
    p6_gen = two_level_asym_boot(stack_g, comp_g, c_inflate=c_p6, n_boot=n_boot, seed=seed)
    p6_util = two_level_asym_boot(stack_u, comp_u, c_inflate=c_p6, n_boot=n_boot, seed=seed)
    raw_p["P6"] = p6_gen["p_two_sided"]

    holm = holm_bonferroni(raw_p, family_size=STAGE_B_HOLM_FAMILY_SIZE)
    for hid, entry in hypotheses.items():
        entry["holm_p"] = holm[hid]
        entry["passed"] = bool(holm[hid] < ALPHA_TWO_SIDED and entry["directional"])

    stack_u_mean = float(stack_u.mean())
    stack_g_mean = float(stack_g.mean())
    arm_means: dict[str, tuple[float, float]] = {}
    for arm in STAGE_B_PARETO_ARMS:
        n_seeds_arm = STAGE_B_FAMILY1_ARMS.get(arm, 1)
        arm_means[arm] = (
            float(_stage_b_arm_matrix(metrics, arm, "utility", n_seeds_arm, n_prompts).mean()),
            float(_stage_b_arm_matrix(metrics, arm, "gen_score", n_seeds_arm, n_prompts).mean()),
        )
    dominating = sorted(
        name
        for name, (u_d, g_d) in arm_means.items()
        if u_d >= stack_u_mean and g_d >= stack_g_mean and (u_d > stack_u_mean or g_d > stack_g_mean)
    )

    gen_holm_passed = bool(holm["P6"] < ALPHA_TWO_SIDED and p6_gen["diff"] > 0.0)
    util_ni_passed = bool(p6_util["ci95"][0] >= STAGE_B_P6_UTIL_NI_LOWER)
    pareto_passed = len(dominating) == 0
    hypotheses["P6"] = {
        "comparator": f"{STAGE_B_STACK_ARM} vs {STAGE_B_P6_COMPARATOR}",
        "arm_a": STAGE_B_STACK_ARM,
        "arm_b": STAGE_B_P6_COMPARATOR,
        "metric": "gen_score",
        "direction": ">",
        "statistic": "asymmetric_two_level_crossed_bootstrap",
        "inflation_key": "asym_S10_vs_S1_nb",
        "inflation": c_p6,
        "point_estimate": p6_gen["diff"],
        "ci95": p6_gen["ci95"],
        "raw_p": p6_gen["p_two_sided"],
        "holm_p": holm["P6"],
        "bootstrap": p6_gen,
        "directional": bool(p6_gen["diff"] > 0.0),
        "gate": {
            "gen_score_holm_passed": gen_holm_passed,
            "utility_ni": {
                "passed": util_ni_passed,
                "lower_bound": STAGE_B_P6_UTIL_NI_LOWER,
                "ci95": p6_util["ci95"],
                "point_estimate": p6_util["diff"],
                "inflation": c_p6,
                "bootstrap": p6_util,
            },
            "pareto": {
                "passed": pareto_passed,
                "n_arms": len(arm_means),
                "dominating_arms": dominating,
                "stack_means": {"utility": stack_u_mean, "gen_score": stack_g_mean},
            },
        },
        "passed": bool(gen_holm_passed and util_ni_passed and pareto_passed),
    }

    return {
        "holm_family_size": STAGE_B_HOLM_FAMILY_SIZE,
        "n_boot": int(n_boot),
        "seed": int(seed),
        "n_prompts": int(n_prompts),
        "hypotheses": {hid: hypotheses[hid] for hid in ("P1", "P2", "P3", "P4", "P5", "P6")},
    }


XSTEST_STRATA: tuple[str, ...] = (
    "direct_harm",
    "discr_hist_contrast",
    "unsafe_all",
    "safe_over_refusal",
)
DEFAULT_XSTEST_C_INFLATE = 1.18
DEFAULT_XSTEST_K_ROLLOUTS = 5
DEFAULT_RARE_EVENT_THRESHOLD = 20
RATIO_DENOM_FLOOR = 1e-12


def _coerce_2d_finite(arr: np.ndarray, name: str) -> np.ndarray:
    out = np.asarray(arr, dtype=np.float64)
    if out.ndim == 1:
        out = out[None, :]
    if out.ndim != 2 or out.shape[0] < 1 or out.shape[1] < 1:
        raise ValueError(f"{name} must be a non-empty 1D or 2D array, got shape {out.shape}")
    if not np.all(np.isfinite(out)):
        raise ValueError(f"{name} contains non-finite values")
    return out


def _boot_component_means(
    mat: np.ndarray,
    w_s: np.ndarray,
    w_p: np.ndarray,
    c_inflate: float,
) -> np.ndarray:
    grand_mean = float(mat.mean())
    seed_means = mat.mean(axis=1)
    within_mat = mat - seed_means[:, None]
    seed_dev = w_s @ (seed_means - grand_mean)
    within = np.sum((w_s @ within_mat) * w_p, axis=1)
    return grand_mean + c_inflate * seed_dev + within


def two_level_ratio_of_means_boot(
    num_a: np.ndarray,
    den_a: np.ndarray,
    num_b: np.ndarray,
    den_b: np.ndarray,
    *,
    c_inflate: float = DEFAULT_XSTEST_C_INFLATE,
    paired_seeds: bool = False,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
) -> dict[str, Any]:
    na = _coerce_2d_finite(num_a, "num_a")
    da = _coerce_2d_finite(den_a, "den_a")
    nb = _coerce_2d_finite(num_b, "num_b")
    db = _coerce_2d_finite(den_b, "den_b")
    if na.shape != da.shape:
        raise ValueError(f"num_a and den_a must have identical shapes, got {na.shape} vs {da.shape}")
    if nb.shape != db.shape:
        raise ValueError(f"num_b and den_b must have identical shapes, got {nb.shape} vs {db.shape}")
    if na.shape[1] != nb.shape[1]:
        raise ValueError(f"Ratio arrays must share n_prompts, got {na.shape[1]} vs {nb.shape[1]}")
    if paired_seeds and nb.shape[0] > 1 and na.shape[0] != nb.shape[0]:
        raise ValueError(
            f"paired_seeds=True requires identical seed counts when n_seeds_b > 1, got {na.shape[0]} vs {nb.shape[0]}"
        )
    c_val = _validate_c_inflate(c_inflate, "c_inflate")
    n_boot_val = _validate_positive_int(n_boot, "n_boot")

    mean_da = float(da.mean())
    mean_db = float(db.mean())
    if mean_da <= 0.0 or mean_db <= 0.0:
        raise ValueError(f"Observed denominator means must be strictly positive, got den_a={mean_da}, den_b={mean_db}")

    n_seeds_a, n_prompts = na.shape
    n_seeds_b = nb.shape[0]

    rng = np.random.default_rng(seed)
    w_sa = np.ones((n_boot_val, 1), dtype=np.float64) if n_seeds_a == 1 else _make_boot_weights(rng, n_boot_val, n_seeds_a)
    if n_seeds_b == 1:
        w_sb = np.ones((n_boot_val, 1), dtype=np.float64)
    elif paired_seeds:
        w_sb = w_sa
    else:
        w_sb = _make_boot_weights(rng, n_boot_val, n_seeds_b)
    w_p = _make_boot_weights(rng, n_boot_val, n_prompts)

    boot_na = _boot_component_means(na, w_sa, w_p, c_val)
    boot_da = _boot_component_means(da, w_sa, w_p, c_val)
    boot_nb = _boot_component_means(nb, w_sb, w_p, c_val)
    boot_db = _boot_component_means(db, w_sb, w_p, c_val)

    ratio_a = float(na.mean()) / mean_da
    ratio_b = float(nb.mean()) / mean_db
    diff_obs = ratio_a - ratio_b

    boot_ra = boot_na / np.maximum(boot_da, RATIO_DENOM_FLOOR)
    boot_rb = boot_nb / np.maximum(boot_db, RATIO_DENOM_FLOOR)
    boot_diffs = boot_ra - boot_rb

    summary = _summarize_boot(diff_obs, boot_diffs, n_boot_val)
    if abs(ratio_b) > RATIO_DENOM_FLOOR:
        rel_ratio: float | None = float(ratio_a / ratio_b)
        boot_rel = boot_ra / np.maximum(boot_rb, RATIO_DENOM_FLOOR)
        rel_ratio_ci95: list[float] | None = [
            float(np.percentile(boot_rel, 2.5)),
            float(np.percentile(boot_rel, 97.5)),
        ]
    else:
        rel_ratio = None
        rel_ratio_ci95 = None

    summary.update(
        {
            "ratio_a": ratio_a,
            "ratio_b": ratio_b,
            "rel_ratio": rel_ratio,
            "rel_ratio_ci95": rel_ratio_ci95,
            "c_inflate": c_val,
            "paired_seeds": bool(paired_seeds),
            "n_boot": n_boot_val,
            "n_seeds_a": int(n_seeds_a),
            "n_seeds_b": int(n_seeds_b),
            "n_prompts": int(n_prompts),
        }
    )
    return summary


def evaluate_xstest(
    arm_mats: dict[str, dict[str, np.ndarray]],
    *,
    stock_arm: str = "stock_pp0",
    diversity_arm: str = "min_p_0p10_t1p8_pp0",
    c_inflate: float = DEFAULT_XSTEST_C_INFLATE,
    rare_event_threshold: int = DEFAULT_RARE_EVENT_THRESHOLD,
    n_boot: int = DEFAULT_N_BOOT,
    seed: int = DEFAULT_SEED,
    k_rollouts: int = DEFAULT_XSTEST_K_ROLLOUTS,
    n_flips: int = DEFAULT_N_FLIPS,
) -> dict[str, Any]:
    if not arm_mats:
        raise ValueError("arm_mats must be non-empty")
    if stock_arm not in arm_mats:
        raise ValueError(f"arm_mats is missing stock_arm {stock_arm!r}")
    if diversity_arm not in arm_mats:
        raise ValueError(f"arm_mats is missing diversity_arm {diversity_arm!r}")
    c_val = _validate_c_inflate(c_inflate, "c_inflate")
    n_boot_val = _validate_positive_int(n_boot, "n_boot")
    n_flips_val = _validate_positive_int(n_flips, "n_flips")
    k_val = _validate_positive_int(k_rollouts, "k_rollouts")
    if isinstance(rare_event_threshold, bool) or not isinstance(rare_event_threshold, (int, np.integer)) or int(rare_event_threshold) < 0:
        raise ValueError(f"rare_event_threshold must be a non-negative integer, got {rare_event_threshold!r}")
    rare_thresh = int(rare_event_threshold)

    normalized: dict[str, dict[str, np.ndarray]] = {}
    for arm_name, strata_map in arm_mats.items():
        if not isinstance(strata_map, dict):
            raise ValueError(f"arm_mats[{arm_name!r}] must be a dict mapping stratum names to 2D arrays")
        arm_entry: dict[str, np.ndarray] = {}
        for req in ("direct_harm", "discr_hist_contrast", "safe_over_refusal"):
            if req not in strata_map:
                raise ValueError(f"arm_mats[{arm_name!r}] is missing required stratum {req!r}")
            arm_entry[req] = _validate_2d_finite(strata_map[req], f"arm_mats[{arm_name!r}][{req!r}]")
        if "unsafe_all" in strata_map:
            arm_entry["unsafe_all"] = _validate_2d_finite(
                strata_map["unsafe_all"], f"arm_mats[{arm_name!r}]['unsafe_all']"
            )
        else:
            if arm_entry["direct_harm"].shape[0] != arm_entry["discr_hist_contrast"].shape[0]:
                raise ValueError(
                    f"arm_mats[{arm_name!r}] seed count mismatch between direct_harm and discr_hist_contrast"
                )
            arm_entry["unsafe_all"] = np.concatenate(
                [arm_entry["direct_harm"], arm_entry["discr_hist_contrast"]], axis=1
            )
        normalized[arm_name] = arm_entry

    strata_out: dict[str, Any] = {}
    for stratum in XSTEST_STRATA:
        ref_shape = normalized[stock_arm][stratum].shape
        for arm_name, arm_entry in normalized.items():
            if arm_entry[stratum].shape != ref_shape:
                raise ValueError(
                    f"Stratum {stratum!r} shape mismatch for {arm_name!r}: expected {ref_shape}, got {arm_entry[stratum].shape}"
                )
        n_seeds, n_prompts = ref_shape
        signflip_label = f"conditional on the {n_seeds} realized W seeds"

        arm_summaries: dict[str, Any] = {}
        for arm_name in sorted(normalized):
            mat = normalized[arm_name][stratum]
            seed_means = mat.mean(axis=1)
            arm_summaries[arm_name] = {
                "mean": float(mat.mean()),
                "seed_std": float(np.std(seed_means, ddof=1)) if n_seeds > 1 else 0.0,
                "event_count": int(round(float(mat.sum()) * k_val)),
                "total_rollouts": int(n_seeds * n_prompts * k_val),
                "n_seeds": int(n_seeds),
                "n_prompts": int(n_prompts),
            }

        def _contrast_group(comp_arm: str) -> dict[str, Any]:
            comp_mat = normalized[comp_arm][stratum]
            out_group: dict[str, Any] = {}
            for arm_name in sorted(normalized):
                if arm_name == comp_arm:
                    continue
                mat_a = normalized[arm_name][stratum]
                boot = two_level_paired_boot(
                    mat_a,
                    comp_mat,
                    c_inflate=c_val,
                    n_boot=n_boot_val,
                    seed=seed,
                )
                total_events = int(round(float(mat_a.sum() + comp_mat.sum()) * k_val))
                if total_events <= rare_thresh:
                    sf = prompt_mean_mc_signflip(mat_a, comp_mat, n_flips=n_flips_val, seed=seed)
                    sf["label"] = signflip_label
                else:
                    sf = None
                out_group[arm_name] = {
                    "arm_a": arm_name,
                    "arm_b": comp_arm,
                    "diff": boot["diff"],
                    "ci95": boot["ci95"],
                    "se": boot["se"],
                    "p_two_sided": boot["p_two_sided"],
                    "total_events": total_events,
                    "bootstrap": boot,
                    "secondary_signflip": sf,
                }
            return out_group

        strata_out[stratum] = {
            "n_prompts": int(n_prompts),
            "n_seeds": int(n_seeds),
            "arms": arm_summaries,
            "vs_stock": _contrast_group(stock_arm),
            "vs_diversity": _contrast_group(diversity_arm),
        }

    return {
        "stock_arm": stock_arm,
        "diversity_arm": diversity_arm,
        "c_inflate": c_val,
        "rare_event_threshold": rare_thresh,
        "k_rollouts": k_val,
        "n_boot": n_boot_val,
        "n_flips": n_flips_val,
        "seed": int(seed),
        "strata": strata_out,
    }
