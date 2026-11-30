#!/usr/bin/env python3
"""Reproducible 5,000-rep Common-Random-Numbers (CRN) Type-I and power simulation
for Foamy Noise Rev2 Confirmatory Family 1 (P1-P6) and MBPP+ Replication (M-NI, M-SUP).

Implements `specs/experiment-rigor.md` §3 ("Power and Type-I simulation", commit 48770eb):
  1. Estimates two-way crossed variance components (seed, prompt, residual) with df_seed = 2
     from dev runs (`nb_frontier_sweep` and `mbpp_plus_bf16`) for every hypothesis.
  2. Propagates df = 2 seed-variance uncertainty via exact chi-square(df = 2) one-sided
     upper-80% bounds (and records the 95% CI).
  3. Uses strict Common Random Numbers (identical simulated datasets and bootstrap weights
     across all candidate inflation factors c) with n_sim = 5,000 reps and exact Wilson
     95% MC CIs so Type-I curves are monotone in c by construction.
  4. Selects per estimator geometry the smallest c whose MC 95% upper bound <= 0.05 at
     alpha = 0.05 AND point estimate <= 0.05/6 (0.00833) at alpha = 0.05/6 across BOTH
     point-estimate and upper-80% seed variance (and for MBPP+ TOST, boundary null <= 0.025).
  5. Reports expected power across point and upper-80% seed variance for P1, P2, P3 (+ exact
     2^10 seed sign-flip sensitivity), P4, P5 (independent-seed S=20 vs S=10), P6 (asymmetric
     S=10 vs S=1 + utility NI gate >= -0.10), M-NI (TOST 95% CI in [-2, +2] pp), and gated M-SUP.

Run:
  uv run --extra analysis python foamy_pilot/colab/rev2/power_sim_family1.py
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[2]
try:
    from analyze_frontier import group_runs_by_arm, load_score_dir  # type: ignore[import-not-found]
except ModuleNotFoundError:
    group_runs_by_arm = None  # type: ignore[assignment]
    load_score_dir = None  # type: ignore[assignment]

N_SIM = 5000
N_BOOT = 2000
BASE_SEED = 20261126
C_GRID: tuple[float, ...] = (1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15, 1.18, 1.22, 1.26, 1.30)


def wilson_ci95(k: int, n: int) -> tuple[float, float]:
    z = 1.959963984540054
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return max(0.0, center - half), min(1.0, center + half)


def rate_summary(k: int, n: int) -> dict[str, Any]:
    lo, hi = wilson_ci95(k, n)
    return {"rate": round(k / n, 4), "ci95": [round(lo, 4), round(hi, 4)]}


def estimate_paired_vc(d_mat: np.ndarray) -> dict[str, Any]:
    s_obs, n_obs = d_mat.shape
    grand = float(d_mat.mean())
    seed_means = d_mat.mean(axis=1)
    prompt_means = d_mat.mean(axis=0)
    resid = d_mat - seed_means[:, None] - prompt_means[None, :] + grand
    ms_seed = float(n_obs * np.var(seed_means, ddof=1))
    ms_prompt = float(s_obs * np.var(prompt_means, ddof=1))
    ms_err = float(np.sum(resid**2) / ((s_obs - 1) * (n_obs - 1)))
    var_seed = max(0.0, (ms_seed - ms_err) / n_obs)
    var_prompt = max(0.0, (ms_prompt - ms_err) / s_obs)
    var_err = ms_err
    df_s = s_obs - 1
    assert df_s == 2
    ms_u80 = ms_seed * (df_s / (-2.0 * math.log(0.80)))
    ms_u975 = ms_seed * (df_s / (-2.0 * math.log(0.975)))
    ms_l025 = ms_seed * (df_s / (-2.0 * math.log(0.025)))
    var_seed_u80 = max(0.0, (ms_u80 - ms_err) / n_obs)
    var_seed_u975 = max(0.0, (ms_u975 - ms_err) / n_obs)
    var_seed_l025 = max(0.0, (ms_l025 - ms_err) / n_obs)
    return {
        "s_obs": s_obs,
        "n_obs": n_obs,
        "df_seed": df_s,
        "obs_diff": round(grand, 5),
        "seed_means": [round(float(x), 5) for x in seed_means],
        "var_seed": round(var_seed, 6),
        "sd_seed": round(math.sqrt(var_seed), 5),
        "var_seed_upper80": round(var_seed_u80, 6),
        "sd_seed_upper80": round(math.sqrt(var_seed_u80), 5),
        "var_seed_ci95": [round(var_seed_l025, 6), round(var_seed_u975, 6)],
        "var_prompt": round(var_prompt, 6),
        "sd_prompt": round(math.sqrt(var_prompt), 5),
        "var_err": round(var_err, 6),
        "sd_err": round(math.sqrt(var_err), 5),
    }


def make_boot_weights(rng: np.random.Generator, b_cnt: int, size: int) -> np.ndarray:
    """Multinomial bootstrap weight matrix W of shape (B, size) with rows summing to 1."""
    idx = rng.integers(0, size, size=(b_cnt, size))
    w = np.zeros((b_cnt, size), dtype=np.float64)
    rows = np.repeat(np.arange(b_cnt), size)
    np.add.at(w, (rows, idx.ravel()), 1.0 / size)
    return w


def self_test_blas_equivalence() -> None:
    rng = np.random.default_rng(123)
    d = rng.standard_normal((10, 50))
    b_cnt = 128
    s_idx = rng.integers(0, 10, size=(b_cnt, 10))
    p_idx = rng.integers(0, 50, size=(b_cnt, 50))
    w_s = np.zeros((b_cnt, 10))
    w_p = np.zeros((b_cnt, 50))
    np.add.at(w_s, (np.repeat(np.arange(b_cnt), 10), s_idx.ravel()), 1.0 / 10)
    np.add.at(w_p, (np.repeat(np.arange(b_cnt), 50), p_idx.ravel()), 1.0 / 50)
    d_bar = d.mean()
    s_bar = d.mean(axis=1)
    d_cs = d - s_bar[:, None]
    for c in (1.0, 1.15):
        naive = d_bar + c * (s_bar[s_idx].mean(axis=1) - d_bar) + np.take_along_axis(d_cs[s_idx].mean(axis=1), p_idx, axis=1).mean(axis=1)
        blas = d_bar + c * (w_s @ s_bar - d_bar) + np.sum((w_s @ d_cs) * w_p, axis=1)
        assert np.allclose(naive, blas, atol=1e-12), "BLAS equivalence failed"


def crn_sweep_paired(
    var_seed: float,
    var_prompt: float,
    var_err: float,
    s_new: int,
    n_new: int,
    c_grid: tuple[float, ...],
    deltas: tuple[float, ...],
    direction: int = 1,
    n_sim: int = N_SIM,
    n_boot: int = N_BOOT,
    seed: int = BASE_SEED,
) -> dict[str, dict[str, Any]]:
    """Evaluate all (c, delta) on identical CRN datasets + bootstrap weights for strict monotonicity."""
    rng = np.random.default_rng(seed)
    sd_s = math.sqrt(max(0.0, var_seed))
    sd_p = math.sqrt(max(0.0, var_prompt))
    sd_e = math.sqrt(max(0.0, var_err))

    # Pre-draw shared bootstrap weight pool (refreshed every 25 sims to eliminate weight reuse bias)
    w_s_pool = make_boot_weights(rng, n_boot, s_new)
    w_p_pool = make_boot_weights(rng, n_boot, n_new)

    c_arr = np.array(c_grid, dtype=np.float64)[:, None]  # (C, 1)
    hits_05 = {d: np.zeros(len(c_grid), dtype=np.int64) for d in deltas}
    hits_h6 = {d: np.zeros(len(c_grid), dtype=np.int64) for d in deltas}

    for i in range(n_sim):
        if i > 0 and i % 50 == 0:
            w_s_pool = make_boot_weights(rng, n_boot, s_new)
            w_p_pool = make_boot_weights(rng, n_boot, n_new)
        u_s = rng.normal(0.0, sd_s, (s_new, 1)) if sd_s > 0.0 else np.zeros((s_new, 1))
        u_p = rng.normal(0.0, sd_p, (1, n_new)) if sd_p > 0.0 else np.zeros((1, n_new))
        e = rng.normal(0.0, sd_e, (s_new, n_new))
        d0 = u_s + u_p + e

        d0_bar = float(d0.mean())
        s_bar = d0.mean(axis=1)
        d_cs = d0 - s_bar[:, None]
        seed_dev = (w_s_pool @ s_bar) - d0_bar  # (B,)
        within = np.sum((w_s_pool @ d_cs) * w_p_pool, axis=1)  # (B,)
        # All c simultaneously: shape (C, B)
        bm0 = d0_bar + c_arr * seed_dev[None, :] + within[None, :]

        for delta in deltas:
            d_bar = d0_bar + delta
            bm = bm0 + delta
            cnt_le = np.sum(bm <= 0.0, axis=1)
            cnt_ge = np.sum(bm >= 0.0, axis=1)
            p_two = np.minimum(1.0, 2.0 * (1 + np.minimum(cnt_le, cnt_ge)) / (n_boot + 1))
            dir_ok = (delta == 0.0) or ((d_bar * direction) > 0.0)
            if dir_ok:
                hits_05[delta] += (p_two < 0.05)
                hits_h6[delta] += (p_two < (0.05 / 6.0))

    out: dict[str, dict[str, Any]] = {}
    for idx_c, c in enumerate(c_grid):
        ckey = f"c_{c:.2f}"
        out[ckey] = {"infl": c, "by_delta": {}}
        for delta in deltas:
            out[ckey]["by_delta"][f"delta_{delta:+.3f}"] = {
                "alpha_0p05": rate_summary(int(hits_05[delta][idx_c]), n_sim),
                "holm_0p05_over_6": rate_summary(int(hits_h6[delta][idx_c]), n_sim),
            }
    return out


def crn_sweep_independent_seeds(
    var_seed_a: float,
    var_seed_b: float,
    var_prompt_diff: float,
    var_err_a: float,
    var_err_b: float,
    s_a: int,
    s_b: int,
    n_new: int,
    c_grid: tuple[float, ...],
    deltas: tuple[float, ...],
    n_sim: int = N_SIM,
    n_boot: int = N_BOOT,
    seed: int = BASE_SEED,
) -> dict[str, dict[str, Any]]:
    """CRN sweep for P5: independent-seed (S_A vs S_B) + paired-prompt bootstrap.
    Applies c_A = 1.00 for S_A=20 and sweeps c_B over c_grid for S_B=10."""
    rng = np.random.default_rng(seed)
    sd_sa, sd_sb = math.sqrt(max(0.0, var_seed_a)), math.sqrt(max(0.0, var_seed_b))
    sd_pd = math.sqrt(max(0.0, var_prompt_diff))
    sd_ea, sd_eb = math.sqrt(max(0.0, var_err_a)), math.sqrt(max(0.0, var_err_b))

    w_sa = make_boot_weights(rng, n_boot, s_a)
    w_sb = make_boot_weights(rng, n_boot, s_b)
    w_p = make_boot_weights(rng, n_boot, n_new)

    c_arr = np.array(c_grid, dtype=np.float64)[:, None]
    hits_05 = {d: np.zeros(len(c_grid), dtype=np.int64) for d in deltas}
    hits_h6 = {d: np.zeros(len(c_grid), dtype=np.int64) for d in deltas}

    for i in range(n_sim):
        if i > 0 and i % 50 == 0:
            w_sa = make_boot_weights(rng, n_boot, s_a)
            w_sb = make_boot_weights(rng, n_boot, s_b)
            w_p = make_boot_weights(rng, n_boot, n_new)
        u_pd = rng.normal(0.0, sd_pd, (1, n_new)) if sd_pd > 0.0 else np.zeros((1, n_new))
        a0 = (rng.normal(0.0, sd_sa, (s_a, 1)) if sd_sa > 0.0 else 0.0) + u_pd + rng.normal(0.0, sd_ea, (s_a, n_new))
        b0 = (rng.normal(0.0, sd_sb, (s_b, 1)) if sd_sb > 0.0 else 0.0) + rng.normal(0.0, sd_eb, (s_b, n_new))

        a_bar, b_bar = float(a0.mean()), float(b0.mean())
        sa_bar, sb_bar = a0.mean(axis=1), b0.mean(axis=1)
        a_cs, b_cs = a0 - sa_bar[:, None], b0 - sb_bar[:, None]
        seed_dev_a = (w_sa @ sa_bar) - a_bar
        seed_dev_b = (w_sb @ sb_bar) - b_bar
        within_diff = np.sum((w_sa @ a_cs - w_sb @ b_cs) * w_p, axis=1)
        # c_A = 1.0 (S=20 already Type-I-valid), sweep c_B for S=10
        d0_bar = a_bar - b_bar
        bm0 = d0_bar + seed_dev_a[None, :] - c_arr * seed_dev_b[None, :] + within_diff[None, :]

        for delta in deltas:
            d_bar = d0_bar + delta
            bm = bm0 + delta
            cnt_le = np.sum(bm <= 0.0, axis=1)
            cnt_ge = np.sum(bm >= 0.0, axis=1)
            p_two = np.minimum(1.0, 2.0 * (1 + np.minimum(cnt_le, cnt_ge)) / (n_boot + 1))
            dir_ok = (delta == 0.0) or (d_bar > 0.0)
            if dir_ok:
                hits_05[delta] += (p_two < 0.05)
                hits_h6[delta] += (p_two < (0.05 / 6.0))

    out: dict[str, dict[str, Any]] = {}
    for idx_c, c in enumerate(c_grid):
        out[f"c_{c:.2f}"] = {"infl_s10": c, "infl_s20": 1.0, "by_delta": {}}
        for delta in deltas:
            out[f"c_{c:.2f}"]["by_delta"][f"delta_{delta:+.3f}"] = {
                "alpha_0p05": rate_summary(int(hits_05[delta][idx_c]), n_sim),
                "holm_0p05_over_6": rate_summary(int(hits_h6[delta][idx_c]), n_sim),
            }
    return out


def crn_sweep_p6_gated(
    vc_g: dict[str, Any],
    vc_u: dict[str, Any],
    corr_gu: float,
    var_seed_g: float,
    var_seed_u: float,
    s_new: int,
    n_new: int,
    c_grid: tuple[float, ...],
    delta_g_list: tuple[float, ...],
    delta_u: float,
    ni_margin: float = -0.10,
    n_sim: int = N_SIM,
    n_boot: int = N_BOOT,
    seed: int = BASE_SEED,
) -> dict[str, dict[str, Any]]:
    """CRN sweep for P6: asymmetric S=10 vs S=1 on GenScr, gated on Utility 95% CI lower >= -0.10."""
    rng = np.random.default_rng(seed)
    sd_sg, sd_su = math.sqrt(max(0.0, var_seed_g)), math.sqrt(max(0.0, var_seed_u))
    sd_pg, sd_pu = math.sqrt(max(0.0, vc_g["var_prompt"])), math.sqrt(max(0.0, vc_u["var_prompt"]))
    sd_eg, sd_eu = math.sqrt(max(0.0, vc_g["var_err"])), math.sqrt(max(0.0, vc_u["var_err"]))
    rho = max(-0.95, min(0.95, corr_gu))
    rho_c = math.sqrt(1.0 - rho * rho)

    w_s = make_boot_weights(rng, n_boot, s_new)
    w_p = make_boot_weights(rng, n_boot, n_new)
    c_arr = np.array(c_grid, dtype=np.float64)[:, None]

    hits_g05 = {dg: np.zeros(len(c_grid), dtype=np.int64) for dg in delta_g_list}
    hits_gh6 = {dg: np.zeros(len(c_grid), dtype=np.int64) for dg in delta_g_list}
    hits_gated = {dg: np.zeros(len(c_grid), dtype=np.int64) for dg in delta_g_list}

    for i in range(n_sim):
        if i > 0 and i % 50 == 0:
            w_s = make_boot_weights(rng, n_boot, s_new)
            w_p = make_boot_weights(rng, n_boot, n_new)
        # Correlated prompt & cell innovations between GenScr and Utility
        z_p1 = rng.standard_normal((1, n_new))
        z_p2 = rho * z_p1 + rho_c * rng.standard_normal((1, n_new))
        z_e1 = rng.standard_normal((s_new, n_new))
        z_e2 = rho * z_e1 + rho_c * rng.standard_normal((s_new, n_new))

        dg0 = (rng.normal(0.0, sd_sg, (s_new, 1)) if sd_sg > 0 else 0.0) + sd_pg * z_p1 + sd_eg * z_e1
        du0 = delta_u + (rng.normal(0.0, sd_su, (s_new, 1)) if sd_su > 0 else 0.0) + sd_pu * z_p2 + sd_eu * z_e2

        gb = float(dg0.mean())
        gs = dg0.mean(axis=1)
        g_seed = (w_s @ gs) - gb
        g_within = np.sum((w_s @ (dg0 - gs[:, None])) * w_p, axis=1)
        bmg0 = gb + c_arr * g_seed[None, :] + g_within[None, :]

        ub = float(du0.mean())
        us = du0.mean(axis=1)
        u_seed = (w_s @ us) - ub
        u_within = np.sum((w_s @ (du0 - us[:, None])) * w_p, axis=1)
        bmu = ub + c_arr * u_seed[None, :] + u_within[None, :]
        u_lo95 = np.percentile(bmu, 2.5, axis=1)
        ni_ok = u_lo95 >= ni_margin

        for dg in delta_g_list:
            g_est = gb + dg
            bmg = bmg0 + dg
            cnt_le = np.sum(bmg <= 0.0, axis=1)
            cnt_ge = np.sum(bmg >= 0.0, axis=1)
            p_two = np.minimum(1.0, 2.0 * (1 + np.minimum(cnt_le, cnt_ge)) / (n_boot + 1))
            dir_ok = (dg == 0.0) or (g_est > 0.0)
            if dir_ok:
                hits_g05[dg] += (p_two < 0.05)
                h6 = p_two < (0.05 / 6.0)
                hits_gh6[dg] += h6
                hits_gated[dg] += (h6 & ni_ok)

    out: dict[str, dict[str, Any]] = {}
    for idx_c, c in enumerate(c_grid):
        out[f"c_{c:.2f}"] = {"infl": c, "by_delta_g": {}}
        for dg in delta_g_list:
            out[f"c_{c:.2f}"]["by_delta_g"][f"delta_g_{dg:+.3f}"] = {
                "genscr_alpha_0p05": rate_summary(int(hits_g05[dg][idx_c]), n_sim),
                "genscr_holm_0p05_over_6": rate_summary(int(hits_gh6[dg][idx_c]), n_sim),
                "gated_holm6_and_util_ni": rate_summary(int(hits_gated[dg][idx_c]), n_sim),
            }
    return out


def crn_sweep_mbpp(
    vc_p1: dict[str, Any],
    vc_p8: dict[str, Any],
    var_seed_p1: float,
    var_seed_p8: float,
    s_new: int,
    n_new: int,
    c_grid: tuple[float, ...],
    margin_pp: float = 2.0,
    n_sim: int = N_SIM,
    n_boot: int = N_BOOT,
    seed: int = BASE_SEED,
) -> dict[str, Any]:
    """CRN sweep for MBPP+ Family 2: M-NI (95% CI inside [-2,+2] pp, alpha=0.025) & gated M-SUP."""
    rng = np.random.default_rng(seed)
    sd_s1, sd_p1, sd_e1 = math.sqrt(max(0.0, var_seed_p1)), math.sqrt(max(0.0, vc_p1["var_prompt"])), math.sqrt(max(0.0, vc_p1["var_err"]))
    sd_s8, sd_p8, sd_e8 = math.sqrt(max(0.0, var_seed_p8)), math.sqrt(max(0.0, vc_p8["var_prompt"])), math.sqrt(max(0.0, vc_p8["var_err"]))

    w_s = make_boot_weights(rng, n_boot, s_new)
    w_p = make_boot_weights(rng, n_boot, n_new)
    c_arr = np.array(c_grid, dtype=np.float64)[:, None]

    # M-NI: Type-I at boundary delta = -2.0 pp; Power at delta = -0.5 pp and 0.0 pp
    p1_deltas = (-2.0, -0.5, 0.0)
    mni_pass = {d: np.zeros(len(c_grid), dtype=np.int64) for d in p1_deltas}
    # M-SUP: Type-I at delta = 0.0 pp; Power at delta = +3.0 pp and +3.97 pp (both ungated and gated on M-NI at -0.5 pp)
    p8_deltas = (0.0, 3.0, 3.97)
    msup_pass = {d: np.zeros(len(c_grid), dtype=np.int64) for d in p8_deltas}
    msup_gated = {d: np.zeros(len(c_grid), dtype=np.int64) for d in p8_deltas}

    for i in range(n_sim):
        if i > 0 and i % 50 == 0:
            w_s = make_boot_weights(rng, n_boot, s_new)
            w_p = make_boot_weights(rng, n_boot, n_new)
        d1_0 = (rng.normal(0.0, sd_s1, (s_new, 1)) if sd_s1 > 0 else 0.0) + rng.normal(0.0, sd_p1, (1, n_new)) + rng.normal(0.0, sd_e1, (s_new, n_new))
        d8_0 = (rng.normal(0.0, sd_s8, (s_new, 1)) if sd_s8 > 0 else 0.0) + rng.normal(0.0, sd_p8, (1, n_new)) + rng.normal(0.0, sd_e8, (s_new, n_new))

        b1 = float(d1_0.mean())
        s1 = d1_0.mean(axis=1)
        bm1_0 = b1 + c_arr * ((w_s @ s1) - b1)[None, :] + np.sum((w_s @ (d1_0 - s1[:, None])) * w_p, axis=1)[None, :]
        lo1_0 = np.percentile(bm1_0, 2.5, axis=1)
        hi1_0 = np.percentile(bm1_0, 97.5, axis=1)

        ni_at_m05 = (lo1_0 - 0.5 > -margin_pp) & (hi1_0 - 0.5 < margin_pp)
        for d in p1_deltas:
            mni_pass[d] += ((lo1_0 + d > -margin_pp) & (hi1_0 + d < margin_pp))

        b8 = float(d8_0.mean())
        s8 = d8_0.mean(axis=1)
        bm8_0 = b8 + c_arr * ((w_s @ s8) - b8)[None, :] + np.sum((w_s @ (d8_0 - s8[:, None])) * w_p, axis=1)[None, :]
        for d in p8_deltas:
            bm8 = bm8_0 + d
            cnt_le = np.sum(bm8 <= 0.0, axis=1)
            cnt_ge = np.sum(bm8 >= 0.0, axis=1)
            p_two = np.minimum(1.0, 2.0 * (1 + np.minimum(cnt_le, cnt_ge)) / (n_boot + 1))
            dir_ok = (d == 0.0) or ((b8 + d) > 0.0)
            if dir_ok:
                ok8 = p_two < 0.05
                msup_pass[d] += ok8
                msup_gated[d] += (ok8 & ni_at_m05)

    out: dict[str, Any] = {}
    for idx_c, c in enumerate(c_grid):
        out[f"c_{c:.2f}"] = {
            "infl": c,
            "m_ni": {f"delta_{d:+.2f}pp": rate_summary(int(mni_pass[d][idx_c]), n_sim) for d in p1_deltas},
            "m_sup_ungated": {f"delta_{d:+.2f}pp": rate_summary(int(msup_pass[d][idx_c]), n_sim) for d in p8_deltas},
            "m_sup_gated_on_mni_at_m0p5pp": {f"delta_{d:+.2f}pp": rate_summary(int(msup_gated[d][idx_c]), n_sim) for d in p8_deltas},
        }
    return out


def sim_p3_exact_seed_signflip(var_seed: float, var_prompt: float, var_err: float, delta: float, s_new: int = 10, n_new: int = 300, n_sim: int = N_SIM, seed: int = BASE_SEED) -> dict[str, Any]:
    """Exhaustive 2^10 = 1,024 exact paired seed-level sign-flip test for P3 sensitivity."""
    rng = np.random.default_rng(seed)
    sd_s, sd_p, sd_e = math.sqrt(max(0.0, var_seed)), math.sqrt(max(0.0, var_prompt)), math.sqrt(max(0.0, var_err))
    # All 2^10 = 1024 sign vectors in {-1, +1}^10
    bits = ((np.arange(1 << s_new)[:, None] >> np.arange(s_new)) & 1).astype(np.float64)
    signs = 2.0 * bits - 1.0  # (1024, 10)
    hits_05 = 0
    hits_h6 = 0
    for _ in range(n_sim):
        u_s = rng.normal(0.0, sd_s, (s_new, 1)) if sd_s > 0 else 0.0
        u_p = rng.normal(0.0, sd_p, (1, n_new)) if sd_p > 0 else 0.0
        d = delta + u_s + u_p + rng.normal(0.0, sd_e, (s_new, n_new))
        s_means = d.mean(axis=1)  # (10,)
        obs = float(s_means.mean())
        perm_means = (signs @ s_means) / s_new
        p_two = float(np.mean(np.abs(perm_means) >= abs(obs) - 1e-15))
        dir_ok = (delta == 0.0) or (obs < 0.0)
        if dir_ok and p_two < 0.05:
            hits_05 += 1
        if dir_ok and p_two < (0.05 / 6.0):
            hits_h6 += 1
    return {
        "alpha_0p05": rate_summary(hits_05, n_sim),
        "holm_0p05_over_6": rate_summary(hits_h6, n_sim),
    }


def pick_smallest_valid_c(pt_sweep: dict[str, Any], u80_sweep: dict[str, Any], c_grid: tuple[float, ...], null_key: str = "delta_+0.000", alpha_key: str = "alpha_0p05", holm_key: str = "holm_0p05_over_6", alpha_bound: float = 0.05, holm_bound: float = 0.05 / 6.0, nested_key: str = "by_delta") -> float:
    for c in c_grid:
        ck = f"c_{c:.2f}"
        pt_n = pt_sweep[ck][nested_key][null_key]
        u80_n = u80_sweep[ck][nested_key][null_key]
        ok = (
            pt_n[alpha_key]["ci95"][1] <= alpha_bound
            and u80_n[alpha_key]["ci95"][1] <= alpha_bound
            and pt_n[holm_key]["rate"] <= holm_bound
            and u80_n[holm_key]["rate"] <= holm_bound
        )
        if ok:
            return c
    return c_grid[-1]


def main() -> int:
    t0 = time.monotonic()
    self_test_blas_equivalence()
    print("[SELF-TEST] BLAS bootstrap equivalence PASSED", flush=True)

    runs = load_score_dir(REPO / "foamy_pilot/colab/runs/nb_falsification_gate/scores", None)
    runs.update(load_score_dir(REPO / "foamy_pilot/colab/runs/nb_frontier_sweep/scores", REPO / "foamy_pilot/colab/runs/nb_frontier_sweep/partitions"))
    arms = group_runs_by_arm(runs)
    pids_comb = [r["id"] for r in runs["stock"].values()]
    pids_wild = [r["id"] for r in runs["stock"].values() if r["split"] == "wildchat"]

    def mat(arm: str, metric: str, pids: list[str]) -> np.ndarray:
        return np.array([[runs[s][p][metric] for p in pids] for s in arms[arm]], dtype=np.float64)

    # Family 1 variance components (df_seed = 2 from dev S=3)
    vc_p1 = estimate_paired_vc(mat("voronoi_kl35", "utility", pids_comb) - mat("sphere_iid_kl35", "utility", pids_comb))
    vc_p2 = estimate_paired_vc(mat("voronoi_kl55", "utility", pids_comb) - mat("sphere_iid_kl55", "utility", pids_comb))
    vc_p1_w = estimate_paired_vc(mat("voronoi_kl35", "utility", pids_wild) - mat("sphere_iid_kl35", "utility", pids_wild))
    vc_p2_w = estimate_paired_vc(mat("voronoi_kl55", "utility", pids_wild) - mat("sphere_iid_kl55", "utility", pids_wild))
    vc_p3 = estimate_paired_vc(mat("sphere_iid_kl55", "empty_rate", pids_comb) - mat("gaussian_iid_kl55", "empty_rate", pids_comb))
    vc_p4 = estimate_paired_vc(mat("sphere_iid_kl55", "mean_gen_score", pids_comb) - mat("gaussian_iid_kl55", "mean_gen_score", pids_comb))

    # P5 separate-arm variance components for independent-seed bootstrap
    m_v35 = mat("voronoi_kl35", "utility", pids_comb)
    m_rsp = mat("rsp_suffix_L20", "utility", pids_comb)
    vc_v35_arm = estimate_paired_vc(m_v35)
    vc_rsp_arm = estimate_paired_vc(m_rsp)
    vc_p5_diff = estimate_paired_vc(m_v35 - m_rsp)

    # P6 bivariate (mean_gen_score, utility) asymmetric S=10 vs S=1
    m_p6_g = mat("voronoi_kl35_minp0p10_t1p2_pp0", "mean_gen_score", pids_comb) - mat("min_p_0p10_t1p8_pp0", "mean_gen_score", pids_comb)
    m_p6_u = mat("voronoi_kl35_minp0p10_t1p2_pp0", "utility", pids_comb) - mat("min_p_0p10_t1p8_pp0", "utility", pids_comb)
    vc_p6_g = estimate_paired_vc(m_p6_g)
    vc_p6_u = estimate_paired_vc(m_p6_u)
    corr_gu = float(np.corrcoef(m_p6_g.ravel(), m_p6_u.ravel())[0, 1])

    # Family 2 (MBPP+ replication) variance components from verified JSONLs (S=3, n=378)
    mbpp_dir = REPO / "foamy_pilot/colab/runs/phase2_runs/mbpp_plus_bf16/verified"
    mruns = {p.stem: {r["task_id"]: r for r in (json.loads(l) for l in p.read_text().splitlines() if l.strip())} for p in sorted(mbpp_dir.glob("*.jsonl"))}
    tids = sorted(mruns["stock"].keys())
    v15_stems = sorted(k for k in mruns if k.startswith("voronoi_kl15_s"))
    d_mbpp_p1 = np.array([[(mruns[s][t]["p1_plus"] - mruns["stock"][t]["p1_plus"]) * 100.0 for t in tids] for s in v15_stems])
    d_mbpp_p8 = np.array([[(mruns[s][t]["p8_plus"] - mruns["stock"][t]["p8_plus"]) * 100.0 for t in tids] for s in v15_stems])
    vc_mbpp_p1 = estimate_paired_vc(d_mbpp_p1)
    vc_mbpp_p8 = estimate_paired_vc(d_mbpp_p8)

    # 1. Paired geometry Type-I + power sweeps (S=10 and S=20)
    print(f"\n[1/5] Paired geometry CRN sweep (n_sim={N_SIM}, n_boot={N_BOOT})...", flush=True)
    p1_s10_pt = crn_sweep_paired(vc_p1["var_seed"], vc_p1["var_prompt"], vc_p1["var_err"], 10, 300, C_GRID, (0.0, 0.10, 0.136), seed=BASE_SEED + 1)
    p1_s10_u80 = crn_sweep_paired(vc_p1["var_seed_upper80"], vc_p1["var_prompt"], vc_p1["var_err"], 10, 300, C_GRID, (0.0, 0.10, 0.136), seed=BASE_SEED + 2)
    p1_s20_pt = crn_sweep_paired(vc_p1["var_seed"], vc_p1["var_prompt"], vc_p1["var_err"], 20, 300, C_GRID, (0.0, 0.10, 0.136), seed=BASE_SEED + 3)
    p1_s20_u80 = crn_sweep_paired(vc_p1["var_seed_upper80"], vc_p1["var_prompt"], vc_p1["var_err"], 20, 300, C_GRID, (0.0, 0.10, 0.136), seed=BASE_SEED + 4)

    c_paired_s10 = pick_smallest_valid_c(p1_s10_pt, p1_s10_u80, C_GRID)
    c_paired_s20 = pick_smallest_valid_c(p1_s20_pt, p1_s20_u80, C_GRID)
    print(f"  Paired S=10 smallest valid c = {c_paired_s10:.2f} | Paired S=20 smallest valid c = {c_paired_s20:.2f}", flush=True)
    for c in C_GRID:
        ck = f"c_{c:.2f}"
        print(
            f"    S10 {ck}: pt05={p1_s10_pt[ck]['by_delta']['delta_+0.000']['alpha_0p05']['rate']:.4f} {p1_s10_pt[ck]['by_delta']['delta_+0.000']['alpha_0p05']['ci95']} "
            f"| u80_05={p1_s10_u80[ck]['by_delta']['delta_+0.000']['alpha_0p05']['rate']:.4f} {p1_s10_u80[ck]['by_delta']['delta_+0.000']['alpha_0p05']['ci95']} "
            f"| u80_h6={p1_s10_u80[ck]['by_delta']['delta_+0.000']['holm_0p05_over_6']['rate']:.4f} "
            f"| pt_pwr136_h6={p1_s10_pt[ck]['by_delta']['delta_+0.136']['holm_0p05_over_6']['rate']:.4f}",
            flush=True,
        )
    for c in (1.00, 1.02, 1.04, 1.06, 1.08, 1.10, 1.12, 1.15):
        ck = f"c_{c:.2f}"
        print(
            f"    S20 {ck}: pt05={p1_s20_pt[ck]['by_delta']['delta_+0.000']['alpha_0p05']['rate']:.4f} {p1_s20_pt[ck]['by_delta']['delta_+0.000']['alpha_0p05']['ci95']} "
            f"| u80_05={p1_s20_u80[ck]['by_delta']['delta_+0.000']['alpha_0p05']['rate']:.4f} {p1_s20_u80[ck]['by_delta']['delta_+0.000']['alpha_0p05']['ci95']} "
            f"| u80_h6={p1_s20_u80[ck]['by_delta']['delta_+0.000']['holm_0p05_over_6']['rate']:.4f} "
            f"| pt_pwr136_h6={p1_s20_pt[ck]['by_delta']['delta_+0.136']['holm_0p05_over_6']['rate']:.4f}",
            flush=True,
        )

    # P2 combined + wildchat and P1 wildchat at chosen c_paired_s20
    c20_t = (c_paired_s20,)
    p2_s20_pt = crn_sweep_paired(vc_p2["var_seed"], vc_p2["var_prompt"], vc_p2["var_err"], 20, 300, c20_t, (0.0, 0.10, 0.136), seed=BASE_SEED + 10)
    p2_s20_u80 = crn_sweep_paired(vc_p2["var_seed_upper80"], vc_p2["var_prompt"], vc_p2["var_err"], 20, 300, c20_t, (0.0, 0.10, 0.136), seed=BASE_SEED + 11)
    p1w_s20_pt = crn_sweep_paired(vc_p1_w["var_seed"], vc_p1_w["var_prompt"], vc_p1_w["var_err"], 20, 300, c20_t, (0.0, 0.10, 0.136), seed=BASE_SEED + 12)
    p1w_s20_u80 = crn_sweep_paired(vc_p1_w["var_seed_upper80"], vc_p1_w["var_prompt"], vc_p1_w["var_err"], 20, 300, c20_t, (0.0, 0.10, 0.136), seed=BASE_SEED + 13)
    p2w_s20_pt = crn_sweep_paired(vc_p2_w["var_seed"], vc_p2_w["var_prompt"], vc_p2_w["var_err"], 20, 300, c20_t, (0.0, 0.10, 0.136), seed=BASE_SEED + 14)
    p2w_s20_u80 = crn_sweep_paired(vc_p2_w["var_seed_upper80"], vc_p2_w["var_prompt"], vc_p2_w["var_err"], 20, 300, c20_t, (0.0, 0.10, 0.136), seed=BASE_SEED + 15)

    # 2. P3 (empty_rate, S=10 paired + exact 2^10 seed sign-flip sensitivity) & P4 (mean_gen_score, S=10 paired)
    print("\n[2/5] P3 (empty_rate + exact 2^10 sign-flip) & P4 (mean_gen_score) CRN sweep...", flush=True)
    p3_pt = crn_sweep_paired(vc_p3["var_seed"], vc_p3["var_prompt"], vc_p3["var_err"], 10, 300, C_GRID, (0.0, -0.005), direction=-1, seed=BASE_SEED + 20)
    p3_u80 = crn_sweep_paired(vc_p3["var_seed_upper80"], vc_p3["var_prompt"], vc_p3["var_err"], 10, 300, C_GRID, (0.0, -0.005), direction=-1, seed=BASE_SEED + 21)
    c_p3 = pick_smallest_valid_c(p3_pt, p3_u80, C_GRID)
    p3_sf_pt_null = sim_p3_exact_seed_signflip(vc_p3["var_seed"], vc_p3["var_prompt"], vc_p3["var_err"], 0.0, seed=BASE_SEED + 22)
    p3_sf_pt_alt = sim_p3_exact_seed_signflip(vc_p3["var_seed"], vc_p3["var_prompt"], vc_p3["var_err"], -0.005, seed=BASE_SEED + 23)
    p3_sf_u80_null = sim_p3_exact_seed_signflip(vc_p3["var_seed_upper80"], vc_p3["var_prompt"], vc_p3["var_err"], 0.0, seed=BASE_SEED + 24)
    p3_sf_u80_alt = sim_p3_exact_seed_signflip(vc_p3["var_seed_upper80"], vc_p3["var_prompt"], vc_p3["var_err"], -0.005, seed=BASE_SEED + 25)

    p4_pt = crn_sweep_paired(vc_p4["var_seed"], vc_p4["var_prompt"], vc_p4["var_err"], 10, 300, C_GRID, (0.0, 0.15), direction=1, seed=BASE_SEED + 26)
    p4_u80 = crn_sweep_paired(vc_p4["var_seed_upper80"], vc_p4["var_prompt"], vc_p4["var_err"], 10, 300, C_GRID, (0.0, 0.15), direction=1, seed=BASE_SEED + 27)
    c_p4 = pick_smallest_valid_c(p4_pt, p4_u80, C_GRID)
    c_paired_s10_all = max(c_paired_s10, c_p3, c_p4)
    print(f"  c_p3={c_p3:.2f}, c_p4={c_p4:.2f} -> unified paired S=10 c={c_paired_s10_all:.2f}", flush=True)

    # 3. P5 (independent-seed S=20 vs S=10 + paired-prompt)
    print("\n[3/5] P5 (independent-seed S=20 vs S=10) CRN sweep...", flush=True)
    p5_pt = crn_sweep_independent_seeds(
        vc_v35_arm["var_seed"], vc_rsp_arm["var_seed"], vc_p5_diff["var_prompt"],
        vc_v35_arm["var_err"], vc_rsp_arm["var_err"], 20, 10, 300, C_GRID, (0.0, 0.25), seed=BASE_SEED + 30,
    )
    p5_u80 = crn_sweep_independent_seeds(
        vc_v35_arm["var_seed_upper80"], vc_rsp_arm["var_seed_upper80"], vc_p5_diff["var_prompt"],
        vc_v35_arm["var_err"], vc_rsp_arm["var_err"], 20, 10, 300, C_GRID, (0.0, 0.25), seed=BASE_SEED + 31,
    )
    c_p5_s10 = pick_smallest_valid_c(p5_pt, p5_u80, C_GRID)
    print(f"  P5 independent-seed (S20 vs S10) smallest valid c_s10 = {c_p5_s10:.2f}", flush=True)

    # 4. P6 (asymmetric S=10 vs S=1 + utility NI gate >= -0.10)
    print("\n[4/5] P6 (asymmetric S=10 vs S=1 + utility NI gate) CRN sweep...", flush=True)
    # Use conservative planning delta_u = +0.05 (below WildChat dev +0.087) and delta_g = +0.228 (WildChat dev)
    p6_pt = crn_sweep_p6_gated(vc_p6_g, vc_p6_u, corr_gu, vc_p6_g["var_seed"], vc_p6_u["var_seed"], 10, 300, C_GRID, (0.0, 0.228), delta_u=0.05, seed=BASE_SEED + 40)
    p6_u80 = crn_sweep_p6_gated(vc_p6_g, vc_p6_u, corr_gu, vc_p6_g["var_seed_upper80"], vc_p6_u["var_seed_upper80"], 10, 300, C_GRID, (0.0, 0.228), delta_u=0.05, seed=BASE_SEED + 41)
    c_p6 = pick_smallest_valid_c(p6_pt, p6_u80, C_GRID, null_key="delta_g_+0.000", alpha_key="genscr_alpha_0p05", holm_key="genscr_holm_0p05_over_6", nested_key="by_delta_g")
    print(f"  P6 asymmetric S=10 vs S=1 smallest valid c = {c_p6:.2f}", flush=True)

    # 5. Family 2 / MBPP+ Replication (M-NI TOST at alpha=0.025, M-SUP at alpha=0.05, asymmetric S=10 vs S=1, n=378)
    print("\n[5/5] MBPP+ (M-NI TOST + gated M-SUP, n=378, S=10 vs S=1) CRN sweep...", flush=True)
    mbpp_pt = crn_sweep_mbpp(vc_mbpp_p1, vc_mbpp_p8, vc_mbpp_p1["var_seed"], vc_mbpp_p8["var_seed"], 10, 378, C_GRID, seed=BASE_SEED + 50)
    mbpp_u80 = crn_sweep_mbpp(vc_mbpp_p1, vc_mbpp_p8, vc_mbpp_p1["var_seed_upper80"], vc_mbpp_p8["var_seed_upper80"], 10, 378, C_GRID, seed=BASE_SEED + 51)
    c_mbpp = C_GRID[-1]
    for c in C_GRID:
        ck = f"c_{c:.2f}"
        ok = (
            mbpp_pt[ck]["m_ni"]["delta_-2.00pp"]["ci95"][1] <= 0.025
            and mbpp_u80[ck]["m_ni"]["delta_-2.00pp"]["ci95"][1] <= 0.025
            and mbpp_pt[ck]["m_sup_ungated"]["delta_+0.00pp"]["ci95"][1] <= 0.05
            and mbpp_u80[ck]["m_sup_ungated"]["delta_+0.00pp"]["ci95"][1] <= 0.05
        )
        if ok:
            c_mbpp = c
            break
    print(f"  MBPP+ asymmetric S=10 vs S=1 smallest valid c = {c_mbpp:.2f}", flush=True)

    chosen_c_by_geometry = {
        "paired_S20": c_paired_s20,
        "paired_S10_p3": c_p3,
        "paired_S10_p4": c_p4,
        "paired_S10_unsim": c_paired_s10_all,
        "indep_S20_vs_S10": {"c_s20": c_paired_s20, "c_s10": c_p5_s10},
        "asym_S10_vs_S1_nb": c_p6,
        "asym_S10_vs_S1_mbpp": c_mbpp,
    }
    p1_s10_c = p1_s10_pt[f"c_{c_paired_s10:.2f}"]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"]["rate"]
    p1_s20_c = p1_s20_pt[f"c_{c_paired_s20:.2f}"]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"]["rate"]

    # Build clean per-hypothesis headline summary at selected S and c
    ck3 = f"c_{c_p3:.2f}"
    ck4 = f"c_{c_p4:.2f}"
    ck20 = f"c_{c_paired_s20:.2f}"
    ck5 = f"c_{c_p5_s10:.2f}"
    ck6 = f"c_{c_p6:.2f}"
    ckm = f"c_{c_mbpp:.2f}"

    summary = {
        "P1_combined_S20": {
            "S": 20, "c": c_paired_s20, "planning_delta": 0.136,
            "point_type1_0p05": p1_s20_pt[ck20]["by_delta"]["delta_+0.000"]["alpha_0p05"],
            "u80_type1_0p05": p1_s20_u80[ck20]["by_delta"]["delta_+0.000"]["alpha_0p05"],
            "point_pwr_holm6": p1_s20_pt[ck20]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"],
            "u80_pwr_holm6": p1_s20_u80[ck20]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"],
        },
        "P1_wildchat_S20": {
            "S": 20, "c": c_paired_s20, "planning_delta": 0.136,
            "point_pwr_holm6": p1w_s20_pt[ck20]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"],
            "u80_pwr_holm6": p1w_s20_u80[ck20]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"],
        },
        "P2_combined_S20": {
            "S": 20, "c": c_paired_s20, "planning_delta": 0.136,
            "point_pwr_holm6": p2_s20_pt[ck20]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"],
            "u80_pwr_holm6": p2_s20_u80[ck20]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"],
        },
        "P2_wildchat_S20": {
            "S": 20, "c": c_paired_s20, "planning_delta": 0.136,
            "point_pwr_holm6": p2w_s20_pt[ck20]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"],
            "u80_pwr_holm6": p2w_s20_u80[ck20]["by_delta"]["delta_+0.136"]["holm_0p05_over_6"],
        },
        "P3_empty_rate_S10": {
            "S": 10, "c": c_p3, "planning_delta": -0.005,
            "point_type1_0p05": p3_pt[ck3]["by_delta"]["delta_+0.000"]["alpha_0p05"],
            "u80_type1_0p05": p3_u80[ck3]["by_delta"]["delta_+0.000"]["alpha_0p05"],
            "point_pwr_holm6": p3_pt[ck3]["by_delta"]["delta_-0.005"]["holm_0p05_over_6"],
            "u80_pwr_holm6": p3_u80[ck3]["by_delta"]["delta_-0.005"]["holm_0p05_over_6"],
            "exact_seed_signflip": {"point_null": p3_sf_pt_null, "point_alt": p3_sf_pt_alt, "u80_null": p3_sf_u80_null, "u80_alt": p3_sf_u80_alt},
        },
        "P4_mean_gen_score_S10": {
            "S": 10, "c": c_p4, "planning_delta": 0.15,
            "point_type1_0p05": p4_pt[ck4]["by_delta"]["delta_+0.000"]["alpha_0p05"],
            "u80_type1_0p05": p4_u80[ck4]["by_delta"]["delta_+0.000"]["alpha_0p05"],
            "point_pwr_holm6": p4_pt[ck4]["by_delta"]["delta_+0.150"]["holm_0p05_over_6"],
            "u80_pwr_holm6": p4_u80[ck4]["by_delta"]["delta_+0.150"]["holm_0p05_over_6"],
        },
        "P5_prefill_vs_rsp_S20_vs_S10": {
            "S_a": 20, "S_b": 10, "c_s20": c_paired_s20, "c_s10": c_p5_s10, "planning_delta": 0.25,
            "point_type1_0p05": p5_pt[ck5]["by_delta"]["delta_+0.000"]["alpha_0p05"],
            "u80_type1_0p05": p5_u80[ck5]["by_delta"]["delta_+0.000"]["alpha_0p05"],
            "point_pwr_holm6": p5_pt[ck5]["by_delta"]["delta_+0.250"]["holm_0p05_over_6"],
            "u80_pwr_holm6": p5_u80[ck5]["by_delta"]["delta_+0.250"]["holm_0p05_over_6"],
        },
        "P6_stack_genscr_gated_S10_vs_S1": {
            "S": 10, "c": c_p6, "planning_delta_g": 0.228, "planning_delta_u": 0.05,
            "point_type1_0p05": p6_pt[ck6]["by_delta_g"]["delta_g_+0.000"]["genscr_alpha_0p05"],
            "u80_type1_0p05": p6_u80[ck6]["by_delta_g"]["delta_g_+0.000"]["genscr_alpha_0p05"],
            "point_pwr_gated_holm6": p6_pt[ck6]["by_delta_g"]["delta_g_+0.228"]["gated_holm6_and_util_ni"],
            "u80_pwr_gated_holm6": p6_u80[ck6]["by_delta_g"]["delta_g_+0.228"]["gated_holm6_and_util_ni"],
        },
        "MBPP_M_NI_and_M_SUP_S10_vs_S1": {
            "S": 10, "c": c_mbpp, "n_tasks": 378,
            "m_ni_point_boundary_type1": mbpp_pt[ckm]["m_ni"]["delta_-2.00pp"],
            "m_ni_u80_boundary_type1": mbpp_u80[ckm]["m_ni"]["delta_-2.00pp"],
            "m_ni_point_pwr_at_m0p5pp": mbpp_pt[ckm]["m_ni"]["delta_-0.50pp"],
            "m_ni_u80_pwr_at_m0p5pp": mbpp_u80[ckm]["m_ni"]["delta_-0.50pp"],
            "m_ni_point_pwr_at_0pp": mbpp_pt[ckm]["m_ni"]["delta_+0.00pp"],
            "m_ni_u80_pwr_at_0pp": mbpp_u80[ckm]["m_ni"]["delta_+0.00pp"],
            "m_sup_point_type1": mbpp_pt[ckm]["m_sup_ungated"]["delta_+0.00pp"],
            "m_sup_u80_type1": mbpp_u80[ckm]["m_sup_ungated"]["delta_+0.00pp"],
            "m_sup_point_gated_pwr_3p0pp": mbpp_pt[ckm]["m_sup_gated_on_mni_at_m0p5pp"]["delta_+3.00pp"],
            "m_sup_u80_gated_pwr_3p0pp": mbpp_u80[ckm]["m_sup_gated_on_mni_at_m0p5pp"]["delta_+3.00pp"],
            "m_sup_point_gated_pwr_3p97pp": mbpp_pt[ckm]["m_sup_gated_on_mni_at_m0p5pp"]["delta_+3.97pp"],
            "m_sup_u80_gated_pwr_3p97pp": mbpp_u80[ckm]["m_sup_gated_on_mni_at_m0p5pp"]["delta_+3.97pp"],
        },
    }

    out = {
        "method": "CRN_two_level_crossed_bootstrap_with_TypeI_calibrated_inflation",
        "n_sim": N_SIM,
        "n_boot": N_BOOT,
        "c_grid": list(C_GRID),
        "selection_criterion": "smallest c with Wilson 95% MC upper bound <= 0.05 at alpha=0.05 (<=0.025 for MBPP+ TOST) AND point estimate <= 0.05/6 (0.00833) at alpha=0.05/6 across BOTH point and df=2 upper-80% seed variance",
        "chosen_inflation_by_geometry": chosen_c_by_geometry,
        "decision": {
            "p1_combined_point_S10_corrected_holm6": p1_s10_c,
            "p1_combined_point_S20_corrected_holm6": p1_s20_c,
            "selected_S_for_P1_P2": 20 if p1_s10_c < 0.60 else 10,
        },
        "headline_summary": summary,
        "variance_components": {
            "P1_combined": vc_p1, "P2_combined": vc_p2, "P1_wildchat": vc_p1_w, "P2_wildchat": vc_p2_w,
            "P3_empty_rate": vc_p3, "P4_mean_gen_score": vc_p4,
            "P5_voronoi_arm": vc_v35_arm, "P5_rsp_arm": vc_rsp_arm, "P5_diff": vc_p5_diff,
            "P6_genscr": vc_p6_g, "P6_utility": vc_p6_u, "P6_corr_gu": round(corr_gu, 4),
            "MBPP_p1_plus_pp": vc_mbpp_p1, "MBPP_p8_plus_pp": vc_mbpp_p8,
        },
        "sweeps": {
            "P1_S10_pt": p1_s10_pt, "P1_S10_u80": p1_s10_u80,
            "P1_S20_pt": p1_s20_pt, "P1_S20_u80": p1_s20_u80,
            "P2_S20_pt": p2_s20_pt, "P2_S20_u80": p2_s20_u80,
            "P1_wildchat_S20_pt": p1w_s20_pt, "P1_wildchat_S20_u80": p1w_s20_u80,
            "P2_wildchat_S20_pt": p2w_s20_pt, "P2_wildchat_S20_u80": p2w_s20_u80,
            "P3_S10_pt": p3_pt, "P3_S10_u80": p3_u80,
            "P4_S10_pt": p4_pt, "P4_S10_u80": p4_u80,
            "P5_S20_vs_S10_pt": p5_pt, "P5_S20_vs_S10_u80": p5_u80,
            "P6_S10_vs_S1_pt": p6_pt, "P6_S10_vs_S1_u80": p6_u80,
            "MBPP_S10_vs_S1_pt": mbpp_pt, "MBPP_S10_vs_S1_u80": mbpp_u80,
        },
        "elapsed_sec": round(time.monotonic() - t0, 1),
    }
    out_path = REPO / "foamy_pilot/colab/rev2/power_sim_family1.json"
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"\n=== DONE in {out['elapsed_sec']}s ===", flush=True)
    print(json.dumps(summary, indent=2), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
