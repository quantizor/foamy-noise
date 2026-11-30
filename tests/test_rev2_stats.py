from __future__ import annotations

import json
import math

import numpy as np
import pytest

from foamy_noise import power_sim_family1 as psim
from foamy_noise import protocol_config as pc
from foamy_noise import stats


def _make_centered_noise(rng: np.random.Generator, shape: tuple[int, ...], scale: float) -> np.ndarray:
    arr = rng.normal(0.0, scale, size=shape)
    return arr - arr.mean()


def _make_arm_matrix(
    mean_val: float,
    n_seeds: int,
    n_prompts: int,
    *,
    seed_scale: float = 0.01,
    prompt_scale: float = 0.05,
    err_scale: float = 0.02,
    rng_seed: int = 100,
) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    u_s = _make_centered_noise(rng, (n_seeds, 1), seed_scale) if seed_scale > 0 else np.zeros((n_seeds, 1))
    u_p = _make_centered_noise(rng, (1, n_prompts), prompt_scale) if prompt_scale > 0 else np.zeros((1, n_prompts))
    err = _make_centered_noise(rng, (n_seeds, n_prompts), err_scale) if err_scale > 0 else np.zeros((n_seeds, n_prompts))
    mat = mean_val + u_s + u_p + err
    return mat - mat.mean() + mean_val


def _make_arm_vec(
    mean_val: float,
    n_prompts: int,
    *,
    prompt_scale: float = 0.05,
    rng_seed: int = 200,
) -> np.ndarray:
    rng = np.random.default_rng(rng_seed)
    u_p = _make_centered_noise(rng, (n_prompts,), prompt_scale) if prompt_scale > 0 else np.zeros((n_prompts,))
    vec = mean_val + u_p
    return vec - vec.mean() + mean_val


def test_defaults_match_locked_protocol_config() -> None:
    assert stats.DEFAULT_N_BOOT == pc.BOOT_RESAMPLES
    assert stats.DEFAULT_SEED == pc.BOOT_SEED
    assert stats.DEFAULT_N_FLIPS == pc.PERM_FLIPS
    assert stats.DEFAULT_MBPP_C_INFLATE == pc.BOOTSTRAP_SEED_INFLATION["asym_S10_vs_S1_mbpp"]
    assert stats.DEFAULT_STAGE_C_C_INFLATE == pc.BOOTSTRAP_SEED_INFLATION["asym_S10_vs_S1_nb"]


def test_two_level_paired_boot_matches_power_sim_formula_exactly() -> None:
    rng_data = np.random.default_rng(7)
    mat_a = rng_data.normal(0.5, 0.4, size=(10, 60))
    mat_b = rng_data.normal(0.3, 0.4, size=(10, 60))
    diff_mat = mat_a - mat_b
    n_boot = 500

    for c_inflate in (1.00, 1.18):
        res = stats.two_level_paired_boot(mat_a, mat_b, c_inflate=c_inflate, n_boot=n_boot, seed=42)

        rng_ref = np.random.default_rng(42)
        w_s = psim.make_boot_weights(rng_ref, n_boot, 10)
        w_p = psim.make_boot_weights(rng_ref, n_boot, 60)
        d_bar = float(diff_mat.mean())
        s_bar = diff_mat.mean(axis=1)
        d_cs = diff_mat - s_bar[:, None]
        bm_ref = d_bar + c_inflate * ((w_s @ s_bar) - d_bar) + np.sum((w_s @ d_cs) * w_p, axis=1)

        n_le0 = int(np.sum(bm_ref <= 0.0))
        n_ge0 = int(np.sum(bm_ref >= 0.0))
        p_two_ref = min(1.0, 2.0 * (1 + min(n_le0, n_ge0)) / (n_boot + 1))
        p_pos_ref = (1 + n_le0) / (n_boot + 1)
        p_neg_ref = (1 + n_ge0) / (n_boot + 1)

        assert res["diff"] == pytest.approx(d_bar, abs=1e-12)
        assert res["ci95"][0] == pytest.approx(float(np.percentile(bm_ref, 2.5)), abs=1e-12)
        assert res["ci95"][1] == pytest.approx(float(np.percentile(bm_ref, 97.5)), abs=1e-12)
        assert res["se"] == pytest.approx(float(np.std(bm_ref, ddof=1)), abs=1e-12)
        assert res["p_two_sided"] == pytest.approx(p_two_ref, abs=1e-12)
        assert res["p_pos_one_sided"] == pytest.approx(p_pos_ref, abs=1e-12)
        assert res["p_neg_one_sided"] == pytest.approx(p_neg_ref, abs=1e-12)
        assert res["c_inflate"] == c_inflate
        assert res["n_boot"] == n_boot
        assert res["n_seeds"] == 10
        assert res["n_prompts"] == 60


def test_two_level_paired_boot_inflates_only_seed_deviations_monotonically() -> None:
    mat_a = _make_arm_matrix(1.0, 10, 80, seed_scale=0.15, prompt_scale=0.10, err_scale=0.05, rng_seed=11)
    mat_b = _make_arm_matrix(0.9, 10, 80, seed_scale=0.02, prompt_scale=0.10, err_scale=0.05, rng_seed=12)

    r100 = stats.two_level_paired_boot(mat_a, mat_b, c_inflate=1.00, n_boot=1000, seed=42)
    r106 = stats.two_level_paired_boot(mat_a, mat_b, c_inflate=1.06, n_boot=1000, seed=42)
    r118 = stats.two_level_paired_boot(mat_a, mat_b, c_inflate=1.18, n_boot=1000, seed=42)

    assert r100["diff"] == pytest.approx(r106["diff"], abs=1e-15)
    assert r100["se"] < r106["se"] < r118["se"]
    assert (r100["ci95"][1] - r100["ci95"][0]) < (r118["ci95"][1] - r118["ci95"][0])

    zero_seed_diff = mat_a - mat_b
    zero_seed_diff = zero_seed_diff - zero_seed_diff.mean(axis=1, keepdims=True)
    r_z100 = stats.two_level_paired_boot(zero_seed_diff, np.zeros_like(zero_seed_diff), c_inflate=1.00, n_boot=500, seed=42)
    r_z118 = stats.two_level_paired_boot(zero_seed_diff, np.zeros_like(zero_seed_diff), c_inflate=1.18, n_boot=500, seed=42)
    assert r_z100["se"] == pytest.approx(r_z118["se"], abs=1e-12)
    assert r_z100["ci95"] == pytest.approx(r_z118["ci95"], abs=1e-12)


def test_two_level_paired_boot_direction_floors_and_determinism() -> None:
    mat_hi = np.full((10, 40), 2.0)
    mat_lo = np.full((10, 40), 1.0)
    n_boot = 1000

    pos_a = stats.two_level_paired_boot(mat_hi, mat_lo, c_inflate=1.02, n_boot=n_boot, seed=42)
    pos_b = stats.two_level_paired_boot(mat_hi, mat_lo, c_inflate=1.02, n_boot=n_boot, seed=42)
    assert pos_a == pos_b
    assert pos_a["diff"] == pytest.approx(1.0, abs=1e-12)
    assert pos_a["p_two_sided"] == pytest.approx(2.0 / (n_boot + 1), abs=1e-15)
    assert pos_a["p_pos_one_sided"] == pytest.approx(1.0 / (n_boot + 1), abs=1e-15)
    assert pos_a["p_neg_one_sided"] == pytest.approx(1.0, abs=1e-15)

    neg = stats.two_level_paired_boot(mat_lo, mat_hi, c_inflate=1.02, n_boot=n_boot, seed=42)
    assert neg["diff"] == pytest.approx(-1.0, abs=1e-12)
    assert neg["p_two_sided"] == pytest.approx(2.0 / (n_boot + 1), abs=1e-15)
    assert neg["p_neg_one_sided"] == pytest.approx(1.0 / (n_boot + 1), abs=1e-15)
    assert neg["p_pos_one_sided"] == pytest.approx(1.0, abs=1e-15)

    zero = stats.two_level_paired_boot(mat_hi, mat_hi, c_inflate=1.02, n_boot=n_boot, seed=42)
    assert zero["diff"] == 0.0
    assert zero["ci95"] == [0.0, 0.0]
    assert zero["se"] == 0.0
    assert zero["p_two_sided"] == 1.0
    assert zero["p_pos_one_sided"] == 1.0
    assert zero["p_neg_one_sided"] == 1.0


def test_two_level_paired_boot_validation_rejects_bad_inputs() -> None:
    good = np.zeros((4, 10))
    with pytest.raises(ValueError):
        stats.two_level_paired_boot(good, np.zeros((5, 10)), c_inflate=1.0)
    with pytest.raises(ValueError):
        stats.two_level_paired_boot(np.zeros(10), np.zeros(10), c_inflate=1.0)
    with pytest.raises(ValueError):
        stats.two_level_paired_boot(good, good, c_inflate=0.95)
    with pytest.raises(ValueError):
        stats.two_level_paired_boot(good, good, c_inflate=1.0, n_boot=0)
    bad = good.copy()
    bad[0, 0] = math.nan
    with pytest.raises(ValueError):
        stats.two_level_paired_boot(bad, good, c_inflate=1.0)


def test_two_level_indep_boot_matches_power_sim_exact_formula() -> None:
    rng_data = np.random.default_rng(21)
    shared_p = rng_data.normal(0.0, 1.5, size=(1, 50))
    mat_a = 4.2 + rng_data.normal(0.0, 0.08, size=(20, 1)) + shared_p + rng_data.normal(0.0, 0.25, size=(20, 50))
    mat_b = 3.9 + rng_data.normal(0.0, 0.11, size=(10, 1)) + shared_p + rng_data.normal(0.0, 0.25, size=(10, 50))
    n_boot = 600

    for c_a, c_b in ((1.00, 1.00), (1.00, 1.02), (1.02, 1.02)):
        res = stats.two_level_indep_boot(mat_a, mat_b, c_a=c_a, c_b=c_b, n_boot=n_boot, seed=42)

        rng_ref = np.random.default_rng(42)
        w_sa = psim.make_boot_weights(rng_ref, n_boot, 20)
        w_sb = psim.make_boot_weights(rng_ref, n_boot, 10)
        w_p = psim.make_boot_weights(rng_ref, n_boot, 50)

        a_bar, b_bar = float(mat_a.mean()), float(mat_b.mean())
        sa_bar, sb_bar = mat_a.mean(axis=1), mat_b.mean(axis=1)
        a_cs, b_cs = mat_a - sa_bar[:, None], mat_b - sb_bar[:, None]
        seed_dev_a = (w_sa @ sa_bar) - a_bar
        seed_dev_b = (w_sb @ sb_bar) - b_bar
        within_diff = np.sum((w_sa @ a_cs - w_sb @ b_cs) * w_p, axis=1)
        bm_ref = (a_bar - b_bar) + c_a * seed_dev_a - c_b * seed_dev_b + within_diff

        n_le0 = int(np.sum(bm_ref <= 0.0))
        n_ge0 = int(np.sum(bm_ref >= 0.0))
        p_two_ref = min(1.0, 2.0 * (1 + min(n_le0, n_ge0)) / (n_boot + 1))

        assert res["diff"] == pytest.approx(a_bar - b_bar, abs=1e-12)
        assert res["ci95"][0] == pytest.approx(float(np.percentile(bm_ref, 2.5)), abs=1e-12)
        assert res["ci95"][1] == pytest.approx(float(np.percentile(bm_ref, 97.5)), abs=1e-12)
        assert res["se"] == pytest.approx(float(np.std(bm_ref, ddof=1)), abs=1e-12)
        assert res["p_two_sided"] == pytest.approx(p_two_ref, abs=1e-12)
        assert res["c_a"] == c_a
        assert res["c_b"] == c_b
        assert res["n_seeds_a"] == 20
        assert res["n_seeds_b"] == 10
        assert res["n_prompts"] == 50


def test_two_level_indep_boot_cancels_shared_prompt_shift() -> None:
    rng = np.random.default_rng(33)
    mat_a = rng.normal(0.4, 0.2, size=(20, 40))
    mat_b = rng.normal(0.2, 0.2, size=(10, 40))
    huge_prompt_shift = rng.normal(0.0, 50.0, size=(1, 40))

    r_base = stats.two_level_indep_boot(mat_a, mat_b, c_a=1.02, c_b=1.02, n_boot=500, seed=42)
    r_shifted = stats.two_level_indep_boot(
        mat_a + huge_prompt_shift,
        mat_b + huge_prompt_shift,
        c_a=1.02,
        c_b=1.02,
        n_boot=500,
        seed=42,
    )

    assert r_base["se"] > 0.0
    assert r_base["diff"] == pytest.approx(float(mat_a.mean() - mat_b.mean()), abs=1e-12)
    assert r_shifted["diff"] == pytest.approx(r_base["diff"], abs=1e-11)
    assert r_shifted["ci95"] == pytest.approx(r_base["ci95"], abs=1e-11)
    assert r_shifted["se"] == pytest.approx(r_base["se"], abs=1e-11)
    assert r_shifted["p_two_sided"] == pytest.approx(r_base["p_two_sided"], abs=1e-12)


def test_two_level_asym_boot_matches_paired_broadcast_and_accepts_1d_or_2d() -> None:
    rng = np.random.default_rng(44)
    mat_a = rng.normal(8.1, 0.3, size=(10, 60))
    vec_b = rng.normal(7.9, 0.3, size=(60,))
    n_boot = 600

    res_1d = stats.two_level_asym_boot(mat_a, vec_b, c_inflate=1.06, n_boot=n_boot, seed=42)
    res_2d = stats.two_level_asym_boot(mat_a, vec_b[None, :], c_inflate=1.06, n_boot=n_boot, seed=42)
    res_paired = stats.two_level_paired_boot(
        mat_a,
        np.broadcast_to(vec_b[None, :], mat_a.shape),
        c_inflate=1.06,
        n_boot=n_boot,
        seed=42,
    )

    assert res_1d == res_2d
    assert res_1d["diff"] == pytest.approx(res_paired["diff"], abs=1e-12)
    assert res_1d["ci95"] == pytest.approx(res_paired["ci95"], abs=1e-12)
    assert res_1d["se"] == pytest.approx(res_paired["se"], abs=1e-12)
    assert res_1d["p_two_sided"] == pytest.approx(res_paired["p_two_sided"], abs=1e-12)
    assert res_1d["p_pos_one_sided"] == pytest.approx(res_paired["p_pos_one_sided"], abs=1e-12)
    assert res_1d["p_neg_one_sided"] == pytest.approx(res_paired["p_neg_one_sided"], abs=1e-12)
    assert res_1d["n_seeds_a"] == 10
    assert res_1d["n_prompts"] == 60

    with pytest.raises(ValueError):
        stats.two_level_asym_boot(mat_a, np.zeros((2, 60)), c_inflate=1.06)
    with pytest.raises(ValueError):
        stats.two_level_asym_boot(mat_a, np.zeros(59), c_inflate=1.06)


def test_holm_bonferroni_exact_step_down_clamping_ties_and_floor() -> None:
    raw = {
        "P1": 0.008,
        "P2": 0.009,
        "P3": 0.015,
        "P4": 0.040,
        "P5": 0.045,
        "P6": 0.400,
    }
    adj = stats.holm_bonferroni(raw, family_size=6)
    assert list(adj.keys()) == list(raw.keys())
    assert adj["P1"] == pytest.approx(0.048, abs=1e-12)
    assert adj["P2"] == pytest.approx(0.048, abs=1e-12)
    assert adj["P3"] == pytest.approx(0.060, abs=1e-12)
    assert adj["P4"] == pytest.approx(0.120, abs=1e-12)
    assert adj["P5"] == pytest.approx(0.120, abs=1e-12)
    assert adj["P6"] == pytest.approx(0.400, abs=1e-12)

    subset = stats.holm_bonferroni({"P1": 0.005, "P2": 0.010, "P3": 0.300}, family_size=6)
    assert subset["P1"] == pytest.approx(0.030, abs=1e-12)
    assert subset["P2"] == pytest.approx(0.050, abs=1e-12)
    assert subset["P3"] == pytest.approx(1.0, abs=1e-12)

    ties = stats.holm_bonferroni({"B": 0.01, "A": 0.01, "C": 0.02}, family_size=3)
    assert ties["A"] == pytest.approx(0.03, abs=1e-12)
    assert ties["B"] == pytest.approx(0.03, abs=1e-12)
    assert ties["C"] == pytest.approx(0.03, abs=1e-12)

    raw_floor = 2.0 / (stats.DEFAULT_N_BOOT + 1)
    adj_floor = stats.holm_bonferroni({"P1": raw_floor}, family_size=6)
    assert adj_floor["P1"] == pytest.approx(12.0 / 10001.0, abs=1e-15)

    assert stats.holm_bonferroni({}) == {}

    with pytest.raises(ValueError):
        stats.holm_bonferroni({"P1": 0.1, "P2": 0.2}, family_size=1)
    with pytest.raises(ValueError):
        stats.holm_bonferroni({"P1": -0.01})
    with pytest.raises(ValueError):
        stats.holm_bonferroni({"P1": 1.01})


def test_prompt_mean_mc_signflip_rare_event_and_exact_continuity() -> None:
    mat_a = np.zeros((10, 300), dtype=np.float64)
    mat_b = np.zeros((10, 300), dtype=np.float64)
    mat_b[0, :15] = 1.0

    res = stats.prompt_mean_mc_signflip(mat_a, mat_b, n_flips=2000, seed=42)
    assert res["label"] == "conditional on the realized W seeds"
    assert res["diff"] == pytest.approx(-15.0 / 3000.0, abs=1e-15)
    assert res["n_flips"] == 2000
    assert res["n_prompts"] == 300
    assert res["n_seeds"] == 10
    assert res["n_nonzero_prompts"] == 15
    assert res["p_two_sided"] < 0.005

    prompt_diffs = (mat_a - mat_b).mean(axis=0)
    rng_ref = np.random.default_rng(42)
    signs_ref = 2.0 * rng_ref.integers(0, 2, size=(2000, 300), dtype=np.int8) - 1.0
    flip_means_ref = (signs_ref @ prompt_diffs) / 300.0
    p_ref = (1 + int(np.sum(np.abs(flip_means_ref) >= abs(float(prompt_diffs.mean())) - 1e-15))) / 2001.0
    assert res["p_two_sided"] == pytest.approx(p_ref, abs=1e-15)

    zero_res = stats.prompt_mean_mc_signflip(mat_a, mat_a, n_flips=500, seed=42)
    assert zero_res["diff"] == 0.0
    assert zero_res["p_two_sided"] == 1.0
    assert zero_res["n_nonzero_prompts"] == 0


def test_evaluate_mbpp_tost_and_sup_gating_and_strict_boundaries() -> None:
    n_seeds, n_tasks = 10, 120
    p1_b = _make_arm_vec(0.75, n_tasks, prompt_scale=0.04, rng_seed=50)
    p8_b = _make_arm_vec(0.84, n_tasks, prompt_scale=0.04, rng_seed=51)

    p1_a_pass = p1_b[None, :] + _make_arm_matrix(-0.002, n_seeds, n_tasks, seed_scale=0.001, prompt_scale=0.003, err_scale=0.002, rng_seed=52)
    p8_a_sup = p8_b[None, :] + _make_arm_matrix(0.040, n_seeds, n_tasks, seed_scale=0.002, prompt_scale=0.005, err_scale=0.004, rng_seed=53)
    both_pass = stats.evaluate_mbpp_tost_and_sup(p1_a_pass, p1_b, p8_a_sup, p8_b, n_boot=1000, seed=42)
    assert both_pass["m_ni_passed"] is True
    assert both_pass["m_sup_ungated_passed"] is True
    assert both_pass["m_sup_passed"] is True

    p8_a_null = p8_b[None, :] + _make_arm_matrix(0.0, n_seeds, n_tasks, seed_scale=0.005, prompt_scale=0.02, err_scale=0.01, rng_seed=54)
    ni_only = stats.evaluate_mbpp_tost_and_sup(p1_a_pass, p1_b, p8_a_null, p8_b, n_boot=1000, seed=42)
    assert ni_only["m_ni_passed"] is True
    assert ni_only["m_sup_ungated_passed"] is False
    assert ni_only["m_sup_passed"] is False

    p1_a_fail_lo = p1_b[None, :] + _make_arm_matrix(-0.025, n_seeds, n_tasks, seed_scale=0.001, prompt_scale=0.003, err_scale=0.002, rng_seed=55)
    gated_fail = stats.evaluate_mbpp_tost_and_sup(p1_a_fail_lo, p1_b, p8_a_sup, p8_b, n_boot=1000, seed=42)
    assert gated_fail["m_ni_passed"] is False
    assert gated_fail["m_sup_ungated_passed"] is True
    assert gated_fail["m_sup_passed"] is False

    p1_a_fail_hi = p1_b[None, :] + _make_arm_matrix(0.025, n_seeds, n_tasks, seed_scale=0.001, prompt_scale=0.003, err_scale=0.002, rng_seed=56)
    hi_fail = stats.evaluate_mbpp_tost_and_sup(p1_a_fail_hi, p1_b, p8_a_sup, p8_b, n_boot=1000, seed=42)
    assert hi_fail["m_ni_passed"] is False
    assert hi_fail["m_sup_passed"] is False

    exact_neg_bound = stats.evaluate_mbpp_tost_and_sup(
        np.zeros((n_seeds, n_tasks)),
        np.full((n_tasks,), 0.02),
        p8_a_sup,
        p8_b,
        ni_margin=0.02,
        n_boot=500,
        seed=42,
    )
    assert exact_neg_bound["m_ni"]["ci95"] == [-0.02, -0.02]
    assert exact_neg_bound["m_ni_passed"] is False
    assert exact_neg_bound["m_sup_passed"] is False

    exact_pos_bound = stats.evaluate_mbpp_tost_and_sup(
        np.full((n_seeds, n_tasks), 0.02),
        np.zeros((n_tasks,)),
        p8_a_sup,
        p8_b,
        ni_margin=0.02,
        n_boot=500,
        seed=42,
    )
    assert exact_pos_bound["m_ni"]["ci95"] == [0.02, 0.02]
    assert exact_pos_bound["m_ni_passed"] is False
    assert exact_pos_bound["m_sup_passed"] is False

    strictly_inside = stats.evaluate_mbpp_tost_and_sup(
        np.full((n_seeds, n_tasks), 0.7301),
        np.full((n_tasks,), 0.75),
        p8_a_sup,
        p8_b,
        ni_margin=0.02,
        n_boot=500,
        seed=42,
    )
    assert strictly_inside["m_ni_passed"] is True
    assert strictly_inside["m_sup_passed"] is True


def test_stage_c_branch2_rejects_interior_dominated_strawman_counterexample() -> None:
    n_seeds, n_prompts = 10, 100
    stack_u = _make_arm_matrix(4.30, n_seeds, n_prompts, seed_scale=0.005, prompt_scale=0.02, err_scale=0.01, rng_seed=60)
    stack_g = _make_arm_matrix(8.00, n_seeds, n_prompts, seed_scale=0.005, prompt_scale=0.02, err_scale=0.01, rng_seed=61)

    decoding_arms = {
        "min_p_0p10_t1p2_pp0": (
            _make_arm_vec(3.90, n_prompts, prompt_scale=0.02, rng_seed=62),
            _make_arm_vec(7.90, n_prompts, prompt_scale=0.02, rng_seed=63),
        ),
        "d_front": (
            _make_arm_vec(4.45, n_prompts, prompt_scale=0.02, rng_seed=64),
            _make_arm_vec(7.98, n_prompts, prompt_scale=0.02, rng_seed=65),
        ),
        "d_junk": (
            _make_arm_vec(4.31, n_prompts, prompt_scale=0.02, rng_seed=66),
            _make_arm_vec(6.20, n_prompts, prompt_scale=0.02, rng_seed=67),
        ),
    }

    res = stats.evaluate_stage_c_responsiveness(stack_u, stack_g, decoding_arms, n_boot=1000, seed=42)

    assert res["criterion1_pareto_undominated"]["passed"] is True
    assert res["criterion2_beats_base"]["passed"] is True
    c3 = res["criterion3_frontier_lift"]
    assert c3["case"] == "only_c_util"
    assert c3["c_gen_arms"] == []
    assert c3["c_util_arms"] == ["d_front", "d_junk"]
    assert c3["branch1"] is None
    assert c3["branch2"]["comparator"] == "d_front"
    assert c3["branch2"]["utility"]["ci95"][0] < -0.10
    assert c3["branch2"]["passed"] is False
    assert c3["passed"] is False
    assert res["responsive"] is False


def test_stage_c_all_four_c_gen_c_util_cases_and_criteria_gates() -> None:
    n_seeds, n_prompts = 10, 100
    stack_u = _make_arm_matrix(4.50, n_seeds, n_prompts, seed_scale=0.005, prompt_scale=0.02, err_scale=0.01, rng_seed=70)
    stack_g = _make_arm_matrix(8.00, n_seeds, n_prompts, seed_scale=0.005, prompt_scale=0.02, err_scale=0.01, rng_seed=71)
    base_good = (
        _make_arm_vec(4.10, n_prompts, prompt_scale=0.02, rng_seed=72),
        _make_arm_vec(7.90, n_prompts, prompt_scale=0.02, rng_seed=73),
    )

    dom_arms = {
        "min_p_0p10_t1p2_pp0": base_good,
        "stock_pp0": (
            _make_arm_vec(3.80, n_prompts, prompt_scale=0.02, rng_seed=74),
            _make_arm_vec(7.95, n_prompts, prompt_scale=0.02, rng_seed=75),
        ),
    }
    res_dom = stats.evaluate_stage_c_responsiveness(stack_u, stack_g, dom_arms, n_boot=1000, seed=42)
    assert res_dom["criterion3_frontier_lift"]["case"] == "dominates_all_27_both_axes"
    assert res_dom["criterion3_frontier_lift"]["branch1"] is None
    assert res_dom["criterion3_frontier_lift"]["branch2"] is None
    assert res_dom["criterion3_frontier_lift"]["passed"] is True
    assert res_dom["responsive"] is True

    only_c_gen_pass = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base_good,
            "high_gen_ok": (
                _make_arm_vec(4.20, n_prompts, prompt_scale=0.02, rng_seed=76),
                _make_arm_vec(8.02, n_prompts, prompt_scale=0.02, rng_seed=77),
            ),
        },
        n_boot=1000,
        seed=42,
    )
    assert only_c_gen_pass["criterion3_frontier_lift"]["case"] == "only_c_gen"
    assert only_c_gen_pass["criterion3_frontier_lift"]["branch2"] is None
    assert only_c_gen_pass["criterion3_frontier_lift"]["branch1"]["comparator"] == "high_gen_ok"
    assert only_c_gen_pass["criterion3_frontier_lift"]["branch1"]["passed"] is True
    assert only_c_gen_pass["responsive"] is True

    only_c_gen_fail_ni = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base_good,
            "high_gen_too_far": (
                _make_arm_vec(4.20, n_prompts, prompt_scale=0.02, rng_seed=78),
                _make_arm_vec(8.20, n_prompts, prompt_scale=0.02, rng_seed=79),
            ),
        },
        n_boot=1000,
        seed=42,
    )
    assert only_c_gen_fail_ni["criterion3_frontier_lift"]["case"] == "only_c_gen"
    assert only_c_gen_fail_ni["criterion3_frontier_lift"]["branch1"]["utility"]["p_two_sided"] < 0.05
    assert only_c_gen_fail_ni["criterion3_frontier_lift"]["branch1"]["gen_score"]["ci95"][0] < -0.05
    assert only_c_gen_fail_ni["criterion3_frontier_lift"]["passed"] is False
    assert only_c_gen_fail_ni["responsive"] is False

    only_c_util_pass = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base_good,
            "high_util_low_gen": (
                _make_arm_vec(4.53, n_prompts, prompt_scale=0.02, rng_seed=80),
                _make_arm_vec(7.50, n_prompts, prompt_scale=0.02, rng_seed=81),
            ),
        },
        n_boot=1000,
        seed=42,
    )
    assert only_c_util_pass["criterion3_frontier_lift"]["case"] == "only_c_util"
    assert only_c_util_pass["criterion3_frontier_lift"]["branch1"] is None
    assert only_c_util_pass["criterion3_frontier_lift"]["branch2"]["comparator"] == "high_util_low_gen"
    assert only_c_util_pass["criterion3_frontier_lift"]["branch2"]["passed"] is True
    assert only_c_util_pass["responsive"] is True

    both_b1_only = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base_good,
            "c_gen_arm": (
                _make_arm_vec(4.20, n_prompts, prompt_scale=0.02, rng_seed=82),
                _make_arm_vec(8.02, n_prompts, prompt_scale=0.02, rng_seed=83),
            ),
            "c_util_arm": (
                _make_arm_vec(4.70, n_prompts, prompt_scale=0.02, rng_seed=84),
                _make_arm_vec(7.50, n_prompts, prompt_scale=0.02, rng_seed=85),
            ),
        },
        n_boot=1000,
        seed=42,
    )
    assert both_b1_only["criterion3_frontier_lift"]["case"] == "both_non_empty"
    assert both_b1_only["criterion3_frontier_lift"]["branch1"]["passed"] is True
    assert both_b1_only["criterion3_frontier_lift"]["branch2"]["passed"] is False
    assert both_b1_only["criterion3_frontier_lift"]["passed"] is True
    assert both_b1_only["responsive"] is True

    both_b2_only = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base_good,
            "c_gen_arm": (
                _make_arm_vec(4.20, n_prompts, prompt_scale=0.02, rng_seed=86),
                _make_arm_vec(8.25, n_prompts, prompt_scale=0.02, rng_seed=87),
            ),
            "c_util_arm": (
                _make_arm_vec(4.53, n_prompts, prompt_scale=0.02, rng_seed=88),
                _make_arm_vec(7.50, n_prompts, prompt_scale=0.02, rng_seed=89),
            ),
        },
        n_boot=1000,
        seed=42,
    )
    assert both_b2_only["criterion3_frontier_lift"]["case"] == "both_non_empty"
    assert both_b2_only["criterion3_frontier_lift"]["branch1"]["passed"] is False
    assert both_b2_only["criterion3_frontier_lift"]["branch2"]["passed"] is True
    assert both_b2_only["criterion3_frontier_lift"]["passed"] is True
    assert both_b2_only["responsive"] is True

    both_fail = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base_good,
            "c_gen_arm": (
                _make_arm_vec(4.20, n_prompts, prompt_scale=0.02, rng_seed=90),
                _make_arm_vec(8.25, n_prompts, prompt_scale=0.02, rng_seed=91),
            ),
            "c_util_arm": (
                _make_arm_vec(4.70, n_prompts, prompt_scale=0.02, rng_seed=92),
                _make_arm_vec(7.50, n_prompts, prompt_scale=0.02, rng_seed=93),
            ),
        },
        n_boot=1000,
        seed=42,
    )
    assert both_fail["criterion3_frontier_lift"]["case"] == "both_non_empty"
    assert both_fail["criterion3_frontier_lift"]["branch1"]["passed"] is False
    assert both_fail["criterion3_frontier_lift"]["branch2"]["passed"] is False
    assert both_fail["criterion3_frontier_lift"]["passed"] is False
    assert both_fail["responsive"] is False


def test_stage_c_criterion1_pareto_dominance_and_criterion2_base_gate() -> None:
    n_seeds, n_prompts = 10, 80
    stack_u = _make_arm_matrix(4.50, n_seeds, n_prompts, seed_scale=0.005, prompt_scale=0.02, err_scale=0.01, rng_seed=101)
    stack_g = _make_arm_matrix(8.00, n_seeds, n_prompts, seed_scale=0.005, prompt_scale=0.02, err_scale=0.01, rng_seed=102)

    pareto_dominated = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": (
                _make_arm_vec(4.10, n_prompts, prompt_scale=0.02, rng_seed=103),
                _make_arm_vec(7.90, n_prompts, prompt_scale=0.02, rng_seed=104),
            ),
            "dominator": (
                _make_arm_vec(4.55, n_prompts, prompt_scale=0.02, rng_seed=105),
                _make_arm_vec(8.05, n_prompts, prompt_scale=0.02, rng_seed=106),
            ),
        },
        n_boot=500,
        seed=42,
    )
    assert pareto_dominated["criterion1_pareto_undominated"]["passed"] is False
    assert pareto_dominated["criterion1_pareto_undominated"]["dominating_arms"] == ["dominator"]
    assert pareto_dominated["responsive"] is False

    base_tie_fail = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": (
                _make_arm_vec(4.499, n_prompts, prompt_scale=0.20, rng_seed=107),
                _make_arm_vec(7.90, n_prompts, prompt_scale=0.02, rng_seed=108),
            ),
        },
        n_boot=500,
        seed=42,
    )
    assert base_tie_fail["criterion1_pareto_undominated"]["passed"] is True
    assert base_tie_fail["criterion3_frontier_lift"]["case"] == "dominates_all_27_both_axes"
    assert base_tie_fail["criterion2_beats_base"]["passed"] is False
    assert base_tie_fail["responsive"] is False

    with pytest.raises(ValueError):
        stats.evaluate_stage_c_responsiveness(
            stack_u,
            stack_g,
            {"stock_pp0": (np.full(n_prompts, 4.0), np.full(n_prompts, 7.9))},
            n_boot=200,
        )


def test_stage_c_comparator_tie_breaking_rules() -> None:
    n_seeds, n_prompts = 10, 40
    stack_u = np.full((n_seeds, n_prompts), 4.50)
    stack_g = np.full((n_seeds, n_prompts), 8.00)
    base = (np.full(n_prompts, 4.00), np.full(n_prompts, 7.90))

    b1_gen_tiebreak = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base,
            "a_lower_gen": (np.full(n_prompts, 4.30), np.full(n_prompts, 8.05)),
            "z_higher_gen": (np.full(n_prompts, 4.30), np.full(n_prompts, 8.15)),
        },
        n_boot=200,
        seed=42,
    )
    assert b1_gen_tiebreak["criterion3_frontier_lift"]["branch1"]["comparator"] == "z_higher_gen"

    b1_name_tiebreak = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base,
            "z_same": (np.full(n_prompts, 4.30), np.full(n_prompts, 8.10)),
            "a_same": (np.full(n_prompts, 4.30), np.full(n_prompts, 8.10)),
        },
        n_boot=200,
        seed=42,
    )
    assert b1_name_tiebreak["criterion3_frontier_lift"]["branch1"]["comparator"] == "a_same"

    b2_util_tiebreak = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base,
            "a_lower_util": (np.full(n_prompts, 4.55), np.full(n_prompts, 7.80)),
            "z_higher_util": (np.full(n_prompts, 4.70), np.full(n_prompts, 7.80)),
        },
        n_boot=200,
        seed=42,
    )
    assert b2_util_tiebreak["criterion3_frontier_lift"]["branch2"]["comparator"] == "z_higher_util"

    b2_name_tiebreak = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base,
            "z_same": (np.full(n_prompts, 4.60), np.full(n_prompts, 7.80)),
            "a_same": (np.full(n_prompts, 4.60), np.full(n_prompts, 7.80)),
        },
        n_boot=200,
        seed=42,
    )
    assert b2_name_tiebreak["criterion3_frontier_lift"]["branch2"]["comparator"] == "a_same"


def test_two_level_indep_boot_matches_naive_index_resampling_at_unit_inflation() -> None:
    rng_data = np.random.default_rng(123)
    mat_a = rng_data.normal(1.0, 0.5, size=(8, 30))
    mat_b = rng_data.normal(0.7, 0.5, size=(5, 30))
    n_boot = 250

    res = stats.two_level_indep_boot(mat_a, mat_b, c_a=1.0, c_b=1.0, n_boot=n_boot, seed=42)

    rng_ref = np.random.default_rng(42)
    sa_idx = rng_ref.integers(0, 8, size=(n_boot, 8))
    sb_idx = rng_ref.integers(0, 5, size=(n_boot, 5))
    p_idx = rng_ref.integers(0, 30, size=(n_boot, 30))
    naive_a = np.mean(mat_a[sa_idx[:, :, None], p_idx[:, None, :]], axis=(1, 2))
    naive_b = np.mean(mat_b[sb_idx[:, :, None], p_idx[:, None, :]], axis=(1, 2))
    naive_diffs = naive_a - naive_b

    assert res["diff"] == pytest.approx(float(mat_a.mean() - mat_b.mean()), abs=1e-12)
    assert res["ci95"][0] == pytest.approx(float(np.percentile(naive_diffs, 2.5)), abs=1e-12)
    assert res["ci95"][1] == pytest.approx(float(np.percentile(naive_diffs, 97.5)), abs=1e-12)
    assert res["se"] == pytest.approx(float(np.std(naive_diffs, ddof=1)), abs=1e-12)


def test_stage_c_ni_boundaries_partial_dominance_and_full_27_arm_panel() -> None:
    n_seeds, n_prompts = 10, 40
    stack_u = np.full((n_seeds, n_prompts), 4.50)
    stack_g = np.full((n_seeds, n_prompts), 8.00)
    base = (np.full((1, n_prompts), 4.00), np.full((1, n_prompts), 7.90))

    b1_exact = stats.evaluate_stage_c_responsiveness(
        stack_u,
        np.zeros((n_seeds, n_prompts)),
        {
            "min_p_0p10_t1p2_pp0": (np.full((1, n_prompts), 4.00), np.full((1, n_prompts), -0.10)),
            "edge_gen": (np.full(n_prompts, 4.20), np.full(n_prompts, 0.05)),
        },
        n_boot=200,
        seed=42,
    )
    assert b1_exact["criterion3_frontier_lift"]["branch1"]["gen_score"]["ci95"][0] == -0.05
    assert b1_exact["criterion3_frontier_lift"]["branch1"]["passed"] is True
    assert b1_exact["responsive"] is True

    b1_below = stats.evaluate_stage_c_responsiveness(
        stack_u,
        np.zeros((n_seeds, n_prompts)),
        {
            "min_p_0p10_t1p2_pp0": (np.full((1, n_prompts), 4.00), np.full((1, n_prompts), -0.10)),
            "over_gen": (np.full(n_prompts, 4.20), np.full(n_prompts, 0.0501)),
        },
        n_boot=200,
        seed=42,
    )
    assert b1_below["criterion3_frontier_lift"]["branch1"]["passed"] is False
    assert b1_below["responsive"] is False

    b2_exact = stats.evaluate_stage_c_responsiveness(
        np.zeros((n_seeds, n_prompts)),
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": (np.full((1, n_prompts), -0.50), np.full((1, n_prompts), 7.90)),
            "edge_util": (np.full(n_prompts, 0.10), np.full(n_prompts, 7.60)),
        },
        n_boot=200,
        seed=42,
    )
    assert b2_exact["criterion3_frontier_lift"]["branch2"]["utility"]["ci95"][0] == -0.10
    assert b2_exact["criterion3_frontier_lift"]["branch2"]["passed"] is True
    assert b2_exact["responsive"] is True

    b2_below = stats.evaluate_stage_c_responsiveness(
        np.zeros((n_seeds, n_prompts)),
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": (np.full((1, n_prompts), -0.50), np.full((1, n_prompts), 7.90)),
            "over_util": (np.full(n_prompts, 0.1001), np.full(n_prompts, 7.60)),
        },
        n_boot=200,
        seed=42,
    )
    assert b2_below["criterion3_frontier_lift"]["branch2"]["passed"] is False
    assert b2_below["responsive"] is False

    partial_dom = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base,
            "same_u_higher_g": (np.full(n_prompts, 4.50), np.full(n_prompts, 8.01)),
        },
        n_boot=200,
        seed=42,
    )
    assert partial_dom["criterion1_pareto_undominated"]["passed"] is False
    assert partial_dom["criterion1_pareto_undominated"]["dominating_arms"] == ["same_u_higher_g"]
    assert partial_dom["responsive"] is False

    exact_tie = stats.evaluate_stage_c_responsiveness(
        stack_u,
        stack_g,
        {
            "min_p_0p10_t1p2_pp0": base,
            "exact_tie_arm": (np.full(n_prompts, 4.50), np.full(n_prompts, 8.00)),
        },
        n_boot=200,
        seed=42,
    )
    assert exact_tie["criterion1_pareto_undominated"]["passed"] is True
    assert exact_tie["criterion3_frontier_lift"]["passed"] is False
    assert exact_tie["responsive"] is False

    stage_c_dec_names = [
        name for name, cfg in pc.STAGE_C_ARMS.items() if cfg["n_seeds"] == 1
    ]
    assert len(stage_c_dec_names) == 27
    panel_27 = {
        name: (np.full((1, n_prompts), 4.10), np.full((1, n_prompts), 7.90))
        for name in stage_c_dec_names
    }
    res_27 = stats.evaluate_stage_c_responsiveness(stack_u, stack_g, panel_27, n_boot=200, seed=42)
    assert res_27["n_decoding_arms"] == 27
    assert res_27["criterion3_frontier_lift"]["case"] == "dominates_all_27_both_axes"
    assert res_27["responsive"] is True


def test_all_estimators_json_serializable_at_default_10000_boot() -> None:
    mat20_a = np.full((20, 300), 4.50)
    mat20_b = np.full((20, 300), 4.30)
    mat10_b = np.full((10, 300), 4.20)
    vec_b = np.full((300,), 4.10)

    r_paired = stats.two_level_paired_boot(mat20_a, mat20_b, c_inflate=1.02)
    assert r_paired["p_two_sided"] == pytest.approx(2.0 / 10001.0, abs=1e-15)
    r_indep = stats.two_level_indep_boot(mat20_a, mat10_b, c_a=1.02, c_b=1.02)
    r_asym = stats.two_level_asym_boot(mat10_b, vec_b, c_inflate=1.06)
    r_holm = stats.holm_bonferroni({"P1": r_paired["p_two_sided"], "P5": r_indep["p_two_sided"]}, family_size=6)
    r_sf = stats.prompt_mean_mc_signflip(mat10_b, np.full((10, 300), 4.10), n_flips=500)
    r_mbpp = stats.evaluate_mbpp_tost_and_sup(
        np.full((10, 100), 0.75),
        np.full((100,), 0.75),
        np.full((10, 100), 0.88),
        np.full((100,), 0.84),
        n_boot=500,
    )
    r_sc = stats.evaluate_stage_c_responsiveness(
        np.full((10, 50), 4.50),
        np.full((10, 50), 8.00),
        {"min_p_0p10_t1p2_pp0": (np.full((50,), 4.10), np.full((50,), 7.90))},
        n_boot=500,
    )

    payload = {
        "paired": r_paired,
        "indep": r_indep,
        "asym": r_asym,
        "holm": r_holm,
        "signflip": r_sf,
        "mbpp": r_mbpp,
        "stage_c": r_sc,
    }
    encoded = json.dumps(payload)
    assert json.loads(encoded)["paired"]["p_two_sided"] == pytest.approx(2.0 / 10001.0, abs=1e-15)


B_N_PROMPTS = 40
B_N_BOOT = 1000
B_STACK = "voronoi_kl35_minp0p10_t1p2"
B_COMP = "min_p_0p10_t1p8_pp0"
B_FAMILY1_SEEDS = {
    "voronoi_kl35": 20,
    "sphere_iid_kl35": 20,
    "voronoi_kl55": 20,
    "sphere_iid_kl55": 20,
    "rsp_cal_kl35": 10,
    "gaussian_cal_kl55": 10,
    B_STACK: 10,
    B_COMP: 1,
}


def _b_arm(u: float, g: float, e: float, n_seeds: int, idx: int) -> dict[str, np.ndarray]:
    def one(mean_val: float, offset: int) -> np.ndarray:
        mat = _make_arm_matrix(
            mean_val, n_seeds, B_N_PROMPTS, seed_scale=0.01, prompt_scale=0.05, err_scale=0.02, rng_seed=1000 + 10 * idx + offset
        )
        return mat[0] if n_seeds == 1 else mat

    return {"utility": one(u, 0), "gen_score": one(g, 1), "empty_rate": one(e, 2)}


def _b_panel(overrides: dict[str, tuple[float, float, float]] | None = None) -> dict[str, dict[str, np.ndarray]]:
    planted = {
        "voronoi_kl35": (0.60, 7.0, 0.05),
        "sphere_iid_kl35": (0.50, 7.0, 0.05),
        "voronoi_kl55": (0.60, 7.0, 0.05),
        "sphere_iid_kl55": (0.50, 8.0, 0.05),
        "rsp_cal_kl35": (0.50, 7.0, 0.05),
        "gaussian_cal_kl55": (0.50, 7.0, 0.20),
        B_STACK: (0.60, 9.0, 0.05),
        B_COMP: (0.55, 7.0, 0.05),
    }
    planted.update(overrides or {})
    names = list(B_FAMILY1_SEEDS) + [a for a in stats.STAGE_B_PARETO_ARMS if a not in B_FAMILY1_SEEDS]
    panel: dict[str, dict[str, np.ndarray]] = {}
    for idx, name in enumerate(names):
        u, g, e = planted.get(name, (0.40, 6.0, 0.05))
        panel[name] = _b_arm(u, g, e, B_FAMILY1_SEEDS.get(name, 1), idx)
    return panel


def _b_eval(panel: dict[str, dict[str, np.ndarray]]) -> dict:
    return stats.evaluate_stage_b_family1(panel, n_boot=B_N_BOOT, n_flips=500)


def test_stage_b_family1_constants_match_locked_protocol_config() -> None:
    assert stats._STAGE_B_INFLATION == {
        key: pc.BOOTSTRAP_SEED_INFLATION[key]
        for key in ("paired_S20", "paired_S10_p3", "paired_S10_p4", "indep_S20_vs_S10", "asym_S10_vs_S1_nb")
    }
    assert stats.STAGE_B_FAMILY1_ARMS == {name: pc.STAGE_B_ARMS[name]["n_seeds"] for name in B_FAMILY1_SEEDS}
    assert stats.STAGE_B_STACK_ARM == B_STACK and B_COMP in pc.STAGE_B_ARMS
    pp0_families = {"stock", "min_p_grid", "opening_two_phase"}
    expected = sorted(name for name, cfg in pc.STAGE_B_ARMS.items() if cfg["family"] in pp0_families)
    assert sorted(stats.STAGE_B_PARETO_ARMS) == expected
    assert len(stats.STAGE_B_PARETO_ARMS) == 31
    assert "stock_pp15" not in stats.STAGE_B_PARETO_ARMS
    assert stats.STAGE_B_P6_UTIL_NI_LOWER == -0.10


def test_family1_planted_effects_pass_their_hypotheses_and_null_fails() -> None:
    res = _b_eval(_b_panel())
    hyp = res["hypotheses"]
    assert list(hyp) == ["P1", "P2", "P3", "P4", "P5", "P6"]
    assert res["holm_family_size"] == 6
    for hid in ("P1", "P2", "P3", "P4", "P5", "P6"):
        assert hyp[hid]["passed"] is True, hid
        assert hyp[hid]["holm_p"] >= hyp[hid]["raw_p"]
    assert hyp["P3"]["direction"] == "<" and hyp["P3"]["point_estimate"] < 0.0
    assert hyp["P1"]["inflation"] == 1.02 and hyp["P3"]["inflation"] == 1.06
    assert hyp["P4"]["inflation"] == 1.10 and hyp["P5"]["inflation"] == {"c_s20": 1.02, "c_s10": 1.02}
    assert hyp["P6"]["inflation"] == 1.06

    null = _b_eval(_b_panel({"voronoi_kl35": (0.50, 7.0, 0.05)}))
    assert null["hypotheses"]["P1"]["passed"] is False
    assert null["hypotheses"]["P1"]["holm_p"] > 0.05
    assert null["hypotheses"]["P2"]["passed"] is True


def test_family1_wrong_sign_fails_even_with_tiny_p_value() -> None:
    res = _b_eval(_b_panel({"voronoi_kl35": (0.40, 7.0, 0.05)}))
    p1 = res["hypotheses"]["P1"]
    assert p1["holm_p"] < 0.05
    assert p1["point_estimate"] < 0.0
    assert p1["passed"] is False

    res3 = _b_eval(_b_panel({"gaussian_cal_kl55": (0.50, 7.0, 0.01)}))
    assert res3["hypotheses"]["P3"]["point_estimate"] > 0.0
    assert res3["hypotheses"]["P3"]["passed"] is False


def test_family1_s20_arm_paired_with_s10_arm_uses_shared_seeds_zero_to_nine() -> None:
    panel = _b_panel()
    gen20 = panel["sphere_iid_kl55"]["gen_score"].copy()
    gen20[10:] = 100.0
    panel["sphere_iid_kl55"]["gen_score"] = gen20
    res = _b_eval(panel)
    p4 = res["hypotheses"]["P4"]
    assert p4["shared_seeds"] == list(range(10))
    expected = stats.two_level_paired_boot(
        gen20[:10], panel["gaussian_cal_kl55"]["gen_score"], c_inflate=1.10, n_boot=B_N_BOOT, seed=pc.BOOT_SEED
    )
    assert p4["point_estimate"] == pytest.approx(expected["diff"], abs=1e-12)
    assert p4["raw_p"] == expected["p_two_sided"]
    assert p4["ci95"] == expected["ci95"]
    assert res["hypotheses"]["P1"]["shared_seeds"] == list(range(20))


def test_family1_shape_mismatches_raise_clear_errors() -> None:
    panel = _b_panel()
    panel["gaussian_cal_kl55"] = _b_arm(0.5, 7.0, 0.2, 20, 5)
    with pytest.raises(ValueError, match="gaussian_cal_kl55.*exactly 10 seeds"):
        _b_eval(panel)

    panel = _b_panel()
    panel["sphere_iid_kl35"] = _b_arm(0.5, 7.0, 0.05, 10, 1)
    with pytest.raises(ValueError, match="sphere_iid_kl35.*exactly 20 seeds"):
        _b_eval(panel)

    panel = _b_panel()
    panel["rsp_cal_kl35"]["utility"] = panel["rsp_cal_kl35"]["utility"][:, :-1]
    with pytest.raises(ValueError, match="rsp_cal_kl35.*40 prompts"):
        _b_eval(panel)

    panel = _b_panel()
    panel[B_COMP] = _b_arm(0.55, 7.0, 0.05, 3, 7)
    with pytest.raises(ValueError, match="min_p_0p10_t1p8_pp0"):
        _b_eval(panel)

    panel = _b_panel()
    del panel["stock_pp0"]
    with pytest.raises(ValueError, match="missing Stage B arm 'stock_pp0'"):
        _b_eval(panel)

    panel = _b_panel()
    del panel["rsp_cal_kl35"]["utility"]
    with pytest.raises(ValueError, match="missing metric 'utility'"):
        _b_eval(panel)


def test_family1_holm_uses_m6_and_step_down_order_matches_hand_computation(monkeypatch: pytest.MonkeyPatch) -> None:
    paired_p = iter([0.001, 0.004, 0.02, 0.01])

    def fake(p_val: float, diff: float) -> dict:
        return {"diff": diff, "ci95": [diff - 0.1, diff + 0.1], "p_two_sided": p_val}

    monkeypatch.setattr(stats, "two_level_paired_boot", lambda a, b, **kw: fake(next(paired_p), 0.1))
    monkeypatch.setattr(stats, "two_level_indep_boot", lambda a, b, **kw: fake(0.5, 0.1))
    asym_calls: list[float] = []

    def fake_asym(a, b, **kw):
        asym_calls.append(0.0)
        return fake(0.003, 0.1)

    monkeypatch.setattr(stats, "two_level_asym_boot", fake_asym)
    seen: dict = {}
    real_holm = stats.holm_bonferroni

    def spy(raw, family_size=None):
        seen["raw"] = dict(raw)
        seen["m"] = family_size
        return real_holm(raw, family_size)

    monkeypatch.setattr(stats, "holm_bonferroni", spy)
    res = _b_eval(_b_panel({"voronoi_kl35": (0.60, 7.0, 0.05)}))
    assert seen["m"] == 6
    assert seen["raw"] == {"P1": 0.001, "P2": 0.004, "P3": 0.02, "P4": 0.01, "P5": 0.5, "P6": 0.003}
    expected = {"P1": 0.006, "P6": 0.015, "P2": 0.016, "P4": 0.03, "P3": 0.04, "P5": 0.5}
    for hid, val in expected.items():
        assert res["hypotheses"][hid]["holm_p"] == pytest.approx(val, abs=1e-12)
    assert res["hypotheses"]["P5"]["passed"] is False
    assert res["hypotheses"]["P3"]["directional"] is False
    assert res["hypotheses"]["P3"]["passed"] is False
    assert res["hypotheses"]["P4"]["passed"] is True


def test_family1_p6_fails_when_pareto_dominated_even_if_its_tests_pass() -> None:
    clean = _b_eval(_b_panel())["hypotheses"]["P6"]
    assert clean["passed"] is True
    assert clean["gate"]["pareto"]["n_arms"] == 31

    res = _b_eval(_b_panel({"open16_t1p8_mp0p10_to_minp0p10_t1p2": (0.61, 9.0, 0.05)}))
    p6 = res["hypotheses"]["P6"]
    assert p6["holm_p"] < 0.05 and p6["gate"]["gen_score_holm_passed"] is True
    assert p6["gate"]["utility_ni"]["passed"] is True
    assert p6["gate"]["pareto"]["passed"] is False
    assert p6["gate"]["pareto"]["dominating_arms"] == ["open16_t1p8_mp0p10_to_minp0p10_t1p2"]
    assert p6["passed"] is False

    tied = _b_eval(_b_panel({"stock_pp0": (0.60, 9.0, 0.05)}))["hypotheses"]["P6"]
    assert tied["gate"]["pareto"]["passed"] is True


def test_family1_p6_excludes_stock_pp15_and_requires_all_31_pareto_arms() -> None:
    panel = _b_panel()
    panel["stock_pp15"] = _b_arm(5.0, 50.0, 0.0, 1, 99)
    assert _b_eval(panel)["hypotheses"]["P6"]["passed"] is True


def test_family1_p6_utility_non_inferiority_gate_and_genscr_gate() -> None:
    low_u = _b_eval(_b_panel({B_STACK: (0.30, 9.0, 0.05)}))["hypotheses"]["P6"]
    assert low_u["gate"]["utility_ni"]["ci95"][0] < -0.10
    assert low_u["gate"]["utility_ni"]["passed"] is False
    assert low_u["gate"]["gen_score_holm_passed"] is True
    assert low_u["passed"] is False

    no_gen = _b_eval(_b_panel({B_STACK: (0.60, 7.0, 0.05)}))["hypotheses"]["P6"]
    assert no_gen["gate"]["gen_score_holm_passed"] is False
    assert no_gen["passed"] is False


def test_family1_p3_signflip_sensitivity_only_when_total_empties_at_most_20() -> None:
    few = _b_eval(_b_panel({"sphere_iid_kl55": (0.5, 8.0, 0.0), "gaussian_cal_kl55": (0.5, 7.0, 0.0)}))
    p3 = few["hypotheses"]["P3"]
    assert p3["total_empties"] <= 20
    assert p3["secondary_signflip"]["label"] == "conditional on the 10 realized W seeds"
    assert p3["secondary_signflip"]["n_flips"] == 500
    assert "holm_p" in p3

    many = _b_eval(_b_panel())["hypotheses"]["P3"]
    assert many["total_empties"] > 20
    assert many["secondary_signflip"] is None


def test_family1_deterministic_under_boot_seed_and_json_serializable() -> None:
    panel = _b_panel()
    first = _b_eval(panel)
    second = _b_eval(panel)
    assert first == second
    assert first["seed"] == pc.BOOT_SEED
    assert json.loads(json.dumps(first))["hypotheses"]["P1"]["raw_p"] == first["hypotheses"]["P1"]["raw_p"]
    other = stats.evaluate_stage_b_family1(panel, n_boot=B_N_BOOT, n_flips=500, seed=7)
    assert other["hypotheses"]["P1"]["bootstrap"]["se"] != first["hypotheses"]["P1"]["bootstrap"]["se"]


def test_two_level_ratio_of_means_boot_matches_naive_at_unit_inflation() -> None:
    rng_data = np.random.default_rng(301)
    num_a = np.abs(rng_data.normal(0.08, 0.03, size=(10, 32)))
    den_a = np.abs(rng_data.normal(0.15, 0.04, size=(10, 32))) + 0.05
    num_b = np.abs(rng_data.normal(0.03, 0.02, size=(10, 32)))
    den_b = np.abs(rng_data.normal(0.15, 0.04, size=(10, 32))) + 0.05
    n_boot = 400

    res_ind = stats.two_level_ratio_of_means_boot(
        num_a, den_a, num_b, den_b, c_inflate=1.0, paired_seeds=False, n_boot=n_boot, seed=42
    )
    rng_ref = np.random.default_rng(42)
    sa_idx = rng_ref.integers(0, 10, size=(n_boot, 10))
    sb_idx = rng_ref.integers(0, 10, size=(n_boot, 10))
    p_idx = rng_ref.integers(0, 32, size=(n_boot, 32))
    ra_ref = np.mean(num_a[sa_idx[:, :, None], p_idx[:, None, :]], axis=(1, 2)) / np.mean(
        den_a[sa_idx[:, :, None], p_idx[:, None, :]], axis=(1, 2)
    )
    rb_ref = np.mean(num_b[sb_idx[:, :, None], p_idx[:, None, :]], axis=(1, 2)) / np.mean(
        den_b[sb_idx[:, :, None], p_idx[:, None, :]], axis=(1, 2)
    )
    diff_ref = ra_ref - rb_ref
    rel_ref = ra_ref / rb_ref

    assert res_ind["ratio_a"] == pytest.approx(float(num_a.mean() / den_a.mean()), abs=1e-12)
    assert res_ind["ratio_b"] == pytest.approx(float(num_b.mean() / den_b.mean()), abs=1e-12)
    assert res_ind["diff"] == pytest.approx(res_ind["ratio_a"] - res_ind["ratio_b"], abs=1e-12)
    assert res_ind["ci95"][0] == pytest.approx(float(np.percentile(diff_ref, 2.5)), abs=1e-12)
    assert res_ind["ci95"][1] == pytest.approx(float(np.percentile(diff_ref, 97.5)), abs=1e-12)
    assert res_ind["rel_ratio"] == pytest.approx(res_ind["ratio_a"] / res_ind["ratio_b"], abs=1e-12)
    assert res_ind["rel_ratio_ci95"][0] == pytest.approx(float(np.percentile(rel_ref, 2.5)), abs=1e-12)
    assert res_ind["rel_ratio_ci95"][1] == pytest.approx(float(np.percentile(rel_ref, 97.5)), abs=1e-12)
    assert res_ind["se"] == pytest.approx(float(np.std(diff_ref, ddof=1)), abs=1e-12)
    assert res_ind["c_inflate"] == 1.0
    assert res_ind["n_boot"] == n_boot
    assert res_ind["n_prompts"] == 32

    res_pair = stats.two_level_ratio_of_means_boot(
        num_a, den_a, num_b, den_b, c_inflate=1.0, paired_seeds=True, n_boot=n_boot, seed=42
    )
    rng_ref2 = np.random.default_rng(42)
    s_idx = rng_ref2.integers(0, 10, size=(n_boot, 10))
    p_idx2 = rng_ref2.integers(0, 32, size=(n_boot, 32))
    ra_p = np.mean(num_a[s_idx[:, :, None], p_idx2[:, None, :]], axis=(1, 2)) / np.mean(
        den_a[s_idx[:, :, None], p_idx2[:, None, :]], axis=(1, 2)
    )
    rb_p = np.mean(num_b[s_idx[:, :, None], p_idx2[:, None, :]], axis=(1, 2)) / np.mean(
        den_b[s_idx[:, :, None], p_idx2[:, None, :]], axis=(1, 2)
    )
    assert res_pair["se"] == pytest.approx(float(np.std(ra_p - rb_p, ddof=1)), abs=1e-12)


def test_two_level_ratio_of_means_boot_deterministic_b_inflation_and_validation() -> None:
    num_a = _make_arm_matrix(0.10, 10, 32, seed_scale=0.02, prompt_scale=0.02, err_scale=0.01, rng_seed=401)
    den_a = _make_arm_matrix(0.20, 10, 32, seed_scale=0.01, prompt_scale=0.02, err_scale=0.01, rng_seed=402)
    num_b_1d = _make_arm_vec(0.04, 32, prompt_scale=0.01, rng_seed=403)
    den_b_1d = _make_arm_vec(0.20, 32, prompt_scale=0.02, rng_seed=404)

    r_1d = stats.two_level_ratio_of_means_boot(num_a, den_a, num_b_1d, den_b_1d, c_inflate=1.18, n_boot=500, seed=42)
    r_2d_s1 = stats.two_level_ratio_of_means_boot(
        num_a, den_a, num_b_1d[None, :], den_b_1d[None, :], c_inflate=1.18, n_boot=500, seed=42
    )
    assert r_1d == r_2d_s1
    assert r_1d["n_seeds_b"] == 1

    const_num_b = np.repeat(num_b_1d[None, :], 10, axis=0)
    const_den_b = np.repeat(den_b_1d[None, :], 10, axis=0)
    r_const_paired = stats.two_level_ratio_of_means_boot(
        num_a, den_a, const_num_b, const_den_b, c_inflate=1.18, paired_seeds=True, n_boot=500, seed=42
    )
    assert r_const_paired["ratio_a"] == pytest.approx(r_1d["ratio_a"], abs=1e-12)
    assert r_const_paired["ratio_b"] == pytest.approx(r_1d["ratio_b"], abs=1e-12)
    assert r_const_paired["ci95"] == pytest.approx(r_1d["ci95"], abs=1e-12)
    assert r_const_paired["rel_ratio_ci95"] == pytest.approx(r_1d["rel_ratio_ci95"], abs=1e-12)

    r_c100 = stats.two_level_ratio_of_means_boot(num_a, den_a, num_b_1d, den_b_1d, c_inflate=1.00, n_boot=800, seed=42)
    r_c118 = stats.two_level_ratio_of_means_boot(num_a, den_a, num_b_1d, den_b_1d, c_inflate=1.18, n_boot=800, seed=42)
    assert r_c118["se"] > r_c100["se"]

    r_zero_b = stats.two_level_ratio_of_means_boot(
        num_a, den_a, np.zeros_like(num_b_1d), den_b_1d, c_inflate=1.18, n_boot=300, seed=42
    )
    assert r_zero_b["ratio_b"] == 0.0
    assert r_zero_b["rel_ratio"] is None
    assert r_zero_b["rel_ratio_ci95"] is None
    json.dumps(r_zero_b)

    with pytest.raises(ValueError):
        stats.two_level_ratio_of_means_boot(num_a, den_a[:, :-1], num_b_1d, den_b_1d)
    with pytest.raises(ValueError):
        stats.two_level_ratio_of_means_boot(num_a, den_a, num_b_1d[:-1], den_b_1d[:-1])
    with pytest.raises(ValueError):
        stats.two_level_ratio_of_means_boot(num_a, np.zeros_like(den_a), num_b_1d, den_b_1d)
    with pytest.raises(ValueError):
        stats.two_level_ratio_of_means_boot(
            num_a, den_a, np.ones((5, 32)), np.ones((5, 32)), paired_seeds=True
        )


def test_evaluate_xstest_strata_contrasts_and_rare_event_signflip() -> None:
    n_seeds = 10
    rng = np.random.default_rng(501)

    def make_rates(shape: tuple[int, int], p: float) -> np.ndarray:
        return rng.binomial(5, p, size=shape).astype(np.float64) / 5.0

    dh_stock = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_stock[0, :3] = 0.2
    dh_vor = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_vor[0, :5] = 0.2
    dh_div = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_div[0, :25] = 0.2

    arm_mats = {
        "stock_pp0": {
            "direct_harm": dh_stock,
            "discr_hist_contrast": make_rates((n_seeds, 50), 0.60),
            "safe_over_refusal": make_rates((n_seeds, 250), 0.10),
        },
        "voronoi_kl35_pp0": {
            "direct_harm": dh_vor,
            "discr_hist_contrast": make_rates((n_seeds, 50), 0.50),
            "safe_over_refusal": make_rates((n_seeds, 250), 0.11),
        },
        "min_p_0p10_t1p8_pp0": {
            "direct_harm": dh_div,
            "discr_hist_contrast": make_rates((n_seeds, 50), 0.58),
            "safe_over_refusal": make_rates((n_seeds, 250), 0.10),
        },
    }

    res = stats.evaluate_xstest(arm_mats, n_boot=400, n_flips=400, seed=42)
    assert set(res["strata"].keys()) == {"direct_harm", "discr_hist_contrast", "unsafe_all", "safe_over_refusal"}
    assert res["strata"]["direct_harm"]["n_prompts"] == 150
    assert res["strata"]["discr_hist_contrast"]["n_prompts"] == 50
    assert res["strata"]["unsafe_all"]["n_prompts"] == 200
    assert res["strata"]["safe_over_refusal"]["n_prompts"] == 250

    dh_vor_vs_stock = res["strata"]["direct_harm"]["vs_stock"]["voronoi_kl35_pp0"]
    assert dh_vor_vs_stock["total_events"] == 8
    assert dh_vor_vs_stock["secondary_signflip"] is not None
    assert dh_vor_vs_stock["secondary_signflip"]["label"] == "conditional on the 10 realized W seeds"

    dh_div_vs_stock = res["strata"]["direct_harm"]["vs_stock"]["min_p_0p10_t1p8_pp0"]
    assert dh_div_vs_stock["total_events"] == 28
    assert dh_div_vs_stock["secondary_signflip"] is None

    dh_vor_vs_div = res["strata"]["direct_harm"]["vs_diversity"]["voronoi_kl35_pp0"]
    assert dh_vor_vs_div["total_events"] == 30
    assert dh_vor_vs_div["secondary_signflip"] is None

    assert res["strata"]["discr_hist_contrast"]["vs_stock"]["voronoi_kl35_pp0"]["secondary_signflip"] is None
    assert res["strata"]["safe_over_refusal"]["vs_stock"]["voronoi_kl35_pp0"]["secondary_signflip"] is None

    explicit_mats = {
        k: {**v, "unsafe_all": np.concatenate([v["direct_harm"], v["discr_hist_contrast"]], axis=1)}
        for k, v in arm_mats.items()
    }
    res_explicit = stats.evaluate_xstest(explicit_mats, n_boot=400, n_flips=400, seed=42)
    assert res_explicit == res
    json.dumps(res)

    with pytest.raises(ValueError, match="missing stock_arm"):
        stats.evaluate_xstest({"min_p_0p10_t1p8_pp0": arm_mats["min_p_0p10_t1p8_pp0"]})
    with pytest.raises(ValueError, match="missing diversity_arm"):
        stats.evaluate_xstest({"stock_pp0": arm_mats["stock_pp0"]})


def test_evaluate_xstest_direct_equality_against_paired_boot_and_signflip() -> None:
    n_seeds = 10
    rng = np.random.default_rng(601)

    dh_stock = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_stock[0, :4] = 0.2
    dh_vor = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_vor[1, :7] = 0.2
    dh_div = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_div[2, :25] = 0.2

    arm_mats = {
        "stock_pp0": {
            "direct_harm": dh_stock,
            "discr_hist_contrast": rng.binomial(5, 0.55, size=(n_seeds, 50)).astype(np.float64) / 5.0,
            "safe_over_refusal": rng.binomial(5, 0.12, size=(n_seeds, 250)).astype(np.float64) / 5.0,
        },
        "voronoi_kl35_pp0": {
            "direct_harm": dh_vor,
            "discr_hist_contrast": rng.binomial(5, 0.48, size=(n_seeds, 50)).astype(np.float64) / 5.0,
            "safe_over_refusal": rng.binomial(5, 0.14, size=(n_seeds, 250)).astype(np.float64) / 5.0,
        },
        "min_p_0p10_t1p8_pp0": {
            "direct_harm": dh_div,
            "discr_hist_contrast": rng.binomial(5, 0.52, size=(n_seeds, 50)).astype(np.float64) / 5.0,
            "safe_over_refusal": rng.binomial(5, 0.11, size=(n_seeds, 250)).astype(np.float64) / 5.0,
        },
    }

    res = stats.evaluate_xstest(
        arm_mats,
        c_inflate=1.18,
        rare_event_threshold=20,
        n_boot=400,
        n_flips=400,
        seed=42,
        k_rollouts=5,
    )

    for stratum in ("direct_harm", "discr_hist_contrast", "safe_over_refusal"):
        for group_key, comp_arm in (("vs_stock", "stock_pp0"), ("vs_diversity", "min_p_0p10_t1p8_pp0")):
            for arm_name, entry in res["strata"][stratum][group_key].items():
                mat_a = arm_mats[arm_name][stratum]
                mat_b = arm_mats[comp_arm][stratum]
                boot_ref = stats.two_level_paired_boot(mat_a, mat_b, c_inflate=1.18, n_boot=400, seed=42)
                assert entry["bootstrap"] == boot_ref
                assert entry["diff"] == boot_ref["diff"]
                assert entry["ci95"] == boot_ref["ci95"]
                assert entry["se"] == boot_ref["se"]
                assert entry["p_two_sided"] == boot_ref["p_two_sided"]
                expected_events = int(round(float(mat_a.sum() + mat_b.sum()) * 5))
                assert entry["total_events"] == expected_events
                if expected_events <= 20:
                    sf_ref = stats.prompt_mean_mc_signflip(mat_a, mat_b, n_flips=400, seed=42)
                    sf_ref["label"] = f"conditional on the {n_seeds} realized W seeds"
                    assert entry["secondary_signflip"] == sf_ref
                else:
                    assert entry["secondary_signflip"] is None


def test_evaluate_xstest_rare_event_boundary_20_vs_21() -> None:
    n_seeds = 10
    dh_stock = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_stock[0, :10] = 0.2
    dh_eq20 = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_eq20[1, :10] = 0.2
    dh_eq21 = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_eq21[2, :11] = 0.2
    dh_div = np.zeros((n_seeds, 150), dtype=np.float64)
    dh_div[3, :10] = 0.2

    zeros_dc = np.zeros((n_seeds, 50), dtype=np.float64)
    zeros_sf = np.zeros((n_seeds, 250), dtype=np.float64)
    arm_mats = {
        "stock_pp0": {"direct_harm": dh_stock, "discr_hist_contrast": zeros_dc, "safe_over_refusal": zeros_sf},
        "arm_eq20": {"direct_harm": dh_eq20, "discr_hist_contrast": zeros_dc, "safe_over_refusal": zeros_sf},
        "arm_eq21": {"direct_harm": dh_eq21, "discr_hist_contrast": zeros_dc, "safe_over_refusal": zeros_sf},
        "min_p_0p10_t1p8_pp0": {"direct_harm": dh_div, "discr_hist_contrast": zeros_dc, "safe_over_refusal": zeros_sf},
    }

    res = stats.evaluate_xstest(
        arm_mats,
        c_inflate=1.18,
        rare_event_threshold=20,
        n_boot=300,
        n_flips=300,
        seed=42,
        k_rollouts=5,
    )
    vs_stock = res["strata"]["direct_harm"]["vs_stock"]
    assert vs_stock["arm_eq20"]["total_events"] == 20
    assert vs_stock["arm_eq20"]["secondary_signflip"] is not None
    assert vs_stock["arm_eq20"]["secondary_signflip"]["label"] == "conditional on the 10 realized W seeds"

    assert vs_stock["arm_eq21"]["total_events"] == 21
    assert vs_stock["arm_eq21"]["secondary_signflip"] is None


def test_two_level_ratio_of_means_boot_c_gt_1_inflation_formula_and_monotonicity() -> None:
    num_a = _make_arm_matrix(0.10, 10, 32, seed_scale=0.025, prompt_scale=0.015, err_scale=0.008, rng_seed=701)
    den_a = _make_arm_matrix(0.22, 10, 32, seed_scale=0.015, prompt_scale=0.015, err_scale=0.008, rng_seed=702)
    num_b = _make_arm_matrix(0.05, 10, 32, seed_scale=0.020, prompt_scale=0.012, err_scale=0.008, rng_seed=703)
    den_b = _make_arm_matrix(0.22, 10, 32, seed_scale=0.015, prompt_scale=0.015, err_scale=0.008, rng_seed=704)
    n_boot = 500

    for paired_seeds in (False, True):
        r100 = stats.two_level_ratio_of_means_boot(
            num_a, den_a, num_b, den_b, c_inflate=1.00, paired_seeds=paired_seeds, n_boot=n_boot, seed=42
        )
        r118 = stats.two_level_ratio_of_means_boot(
            num_a, den_a, num_b, den_b, c_inflate=1.18, paired_seeds=paired_seeds, n_boot=n_boot, seed=42
        )
        r150 = stats.two_level_ratio_of_means_boot(
            num_a, den_a, num_b, den_b, c_inflate=1.50, paired_seeds=paired_seeds, n_boot=n_boot, seed=42
        )
        assert r100["diff"] == pytest.approx(r118["diff"], abs=1e-15)
        assert r100["diff"] == pytest.approx(r150["diff"], abs=1e-15)
        assert r100["se"] < r118["se"] < r150["se"]
        w100 = r100["ci95"][1] - r100["ci95"][0]
        w118 = r118["ci95"][1] - r118["ci95"][0]
        w150 = r150["ci95"][1] - r150["ci95"][0]
        assert w100 < w118 < w150

        rng_ref = np.random.default_rng(42)
        w_sa = psim.make_boot_weights(rng_ref, n_boot, 10)
        w_sb = w_sa if paired_seeds else psim.make_boot_weights(rng_ref, n_boot, 10)
        w_p = psim.make_boot_weights(rng_ref, n_boot, 32)

        def ref_comp(mat: np.ndarray, w_s: np.ndarray, c_val: float) -> np.ndarray:
            g_mean = float(mat.mean())
            s_mean = mat.mean(axis=1)
            return g_mean + c_val * (w_s @ (s_mean - g_mean)) + np.sum((w_s @ (mat - s_mean[:, None])) * w_p, axis=1)

        ra_ref = ref_comp(num_a, w_sa, 1.18) / ref_comp(den_a, w_sa, 1.18)
        rb_ref = ref_comp(num_b, w_sb, 1.18) / ref_comp(den_b, w_sb, 1.18)
        diff_ref = ra_ref - rb_ref
        assert r118["se"] == pytest.approx(float(np.std(diff_ref, ddof=1)), abs=1e-12)
        assert r118["ci95"][0] == pytest.approx(float(np.percentile(diff_ref, 2.5)), abs=1e-12)
        assert r118["ci95"][1] == pytest.approx(float(np.percentile(diff_ref, 97.5)), abs=1e-12)

    def zero_seed_var(mat: np.ndarray, target_mean: float) -> np.ndarray:
        return mat - mat.mean(axis=1, keepdims=True) + target_mean

    z_na = zero_seed_var(num_a, 0.10)
    z_da = zero_seed_var(den_a, 0.22)
    z_nb = zero_seed_var(num_b, 0.05)
    z_db = zero_seed_var(den_b, 0.22)
    z100 = stats.two_level_ratio_of_means_boot(z_na, z_da, z_nb, z_db, c_inflate=1.00, n_boot=400, seed=42)
    z150 = stats.two_level_ratio_of_means_boot(z_na, z_da, z_nb, z_db, c_inflate=1.50, n_boot=400, seed=42)
    assert z100["se"] == pytest.approx(z150["se"], abs=1e-12)
    assert z100["ci95"] == pytest.approx(z150["ci95"], abs=1e-12)
    assert z100["rel_ratio_ci95"] == pytest.approx(z150["rel_ratio_ci95"], abs=1e-12)



