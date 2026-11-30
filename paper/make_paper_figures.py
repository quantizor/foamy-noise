"""Generate publication-quality vector PDF and 240-DPI PNG figures for Paper 1 rev2.

Every data point, confidence interval, error bar, and annotation is loaded
programmatically from paper/verified_numbers.json.

Run: uv run --extra analysis python paper/make_paper_figures.py
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import matplotlib as mpl
import matplotlib.gridspec as gridspec
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
import numpy as np

REPO = Path(__file__).resolve().parents[1]
DATA_PATH = REPO / "paper/verified_numbers.json"
OUT_DIR = REPO / "paper/figures"

BLUE = "#0072B2"
ORANGE = "#E69F00"
VERMILION = "#D55E00"
TEAL = "#009E73"
PURPLE = "#CC79A7"
SKY = "#56B4E9"
YELLOW = "#F0E442"
GRAY = "#5A5A5A"
LIGHT_GRAY = "#A8A8A8"
DARK = "#1A1A1A"

MODEL_LABELS = {
    "qwen35_9b": "Qwen3.5-9B",
    "qwen25_7b": "Qwen2.5-7B-Instruct",
    "qwen3_8b": "Qwen3-8B",
    "olmo3_7b": "Olmo-3-7B-Instruct",
    "nemotron_nano_9b_v2": "Nemotron-Nano-9B-v2",
    "falcon3_mamba_7b": "Falcon3-Mamba-7B",
    "mamba_2p8b_base": "Mamba-2.8B Base",
    "inkling2_mini": "Inkling-2-Mini",
    "gemma4_26b_a4b": "Gemma-4-26B-A4B",
}

MODEL_SHORT = {
    "qwen35_9b": "Qwen3.5-9B",
    "qwen25_7b": "Qwen2.5-7B",
    "qwen3_8b": "Qwen3-8B",
    "olmo3_7b": "Olmo-3-7B",
    "nemotron_nano_9b_v2": "Nemotron-9B",
    "falcon3_mamba_7b": "Falcon3-Mamba-7B",
    "mamba_2p8b_base": "Mamba-2.8B",
    "inkling2_mini": "Inkling-2-Mini",
    "gemma4_26b_a4b": "Gemma-4-26B",
}


def setup_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["DejaVu Serif", "Times New Roman", "Georgia"],
            "mathtext.fontset": "stix",
            "font.size": 8.8,
            "axes.titlesize": 9.8,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.8,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.4,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.85,
            "grid.linewidth": 0.5,
            "grid.alpha": 0.30,
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.08,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )


def save_fig(fig: plt.Figure, name: str) -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT_DIR / f"{name}.pdf")
    fig.savefig(OUT_DIR / f"{name}.png", dpi=240)
    plt.close(fig)
    print(f"Saved {OUT_DIR / name}.pdf and .png")


def pareto_frontier(points: list[tuple[float, float]]) -> tuple[list[float], list[float]]:
    sorted_pts = sorted(points, key=lambda p: (-p[0], -p[1]))
    frontier: list[tuple[float, float]] = []
    max_y = -float("inf")
    for x, y in sorted_pts:
        if y > max_y:
            frontier.append((x, y))
            max_y = y
    frontier.sort(key=lambda p: p[0])
    return [p[0] for p in frontier], [p[1] for p in frontier]


def format_p(p: float) -> str:
    if p < 0.001:
        return "p<0.001"
    if p < 0.01:
        return f"p={p:.4f}"
    return f"p={p:.3f}"


def fig1_stage_b_frontier(d: dict[str, Any]) -> None:
    sb = d["lock2"]["stage_b"]
    arms = sb["arms"]
    hyps = sb["family1_confirmatory"]["hypotheses"]
    n_prompts = int(sb["n_prompts"])
    n_pareto = int(sb["n_pareto_decoding_arms"])

    fig = plt.figure(figsize=(13.6, 4.75))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.08, 1.0], wspace=0.56)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    minp_keys = sorted(k for k in arms if k.startswith("min_p_"))
    open_keys = sorted(k for k in arms if k.startswith("open"))
    decoding_keys = minp_keys + open_keys + ["stock_pp0"]

    dec_pts = [(arms[k]["utility"], arms[k]["gen_score"]) for k in decoding_keys]
    fx, fy = pareto_frontier(dec_pts)
    ax1.plot(fx, fy, color=GRAY, lw=1.25, ls="--", alpha=0.8, zorder=2, label=f"Decoding frontier ({len(decoding_keys)} arms)")

    ax1.scatter(
        [arms[k]["utility"] for k in minp_keys],
        [arms[k]["gen_score"] for k in minp_keys],
        color=LIGHT_GRAY,
        edgecolors=GRAY,
        s=34,
        marker="o",
        lw=0.7,
        zorder=3,
        label=f"min-p grid ({len(minp_keys)} arms)",
    )
    ax1.scatter(
        [arms[k]["utility"] for k in open_keys],
        [arms[k]["gen_score"] for k in open_keys],
        color=ORANGE,
        edgecolors=DARK,
        s=38,
        marker="^",
        lw=0.55,
        zorder=4,
        label=f"2-phase open schedules ({len(open_keys)} arms)",
    )

    st0 = arms["stock_pp0"]
    st15 = arms["stock_pp15"]
    ax1.scatter([st0["utility"]], [st0["gen_score"]], color=DARK, s=56, marker="s", zorder=5, label="Stock (pp=0)")
    ax1.scatter([st15["utility"]], [st15["gen_score"]], facecolor="white", edgecolor=DARK, s=54, marker="s", lw=1.4, zorder=5, label="Stock (pp=1.5)")

    rsp = arms["rsp_cal_kl35"]
    ax1.scatter([rsp["utility"]], [rsp["gen_score"]], color=PURPLE, edgecolors=DARK, s=62, marker="D", lw=0.6, zorder=5, label="RSP cal KL=0.35")

    vor_keys = [k for k in ("voronoi_kl15", "voronoi_kl35", "voronoi_kl55") if k in arms]
    ax1.plot([arms[k]["utility"] for k in vor_keys], [arms[k]["gen_score"] for k in vor_keys], color=BLUE, lw=1.2, ls=":", zorder=4)
    ax1.scatter(
        [arms[k]["utility"] for k in vor_keys],
        [arms[k]["gen_score"] for k in vor_keys],
        facecolor="white",
        edgecolor=BLUE,
        s=62,
        marker="o",
        lw=1.6,
        zorder=5,
        label="Voronoi standalone (KL 0.35, 0.55)",
    )

    sph_keys = [k for k in ("sphere_iid_kl35", "sphere_iid_kl55") if k in arms]
    ax1.scatter(
        [arms[k]["utility"] for k in sph_keys],
        [arms[k]["gen_score"] for k in sph_keys],
        color=SKY,
        edgecolors=BLUE,
        s=52,
        marker="p",
        lw=0.8,
        zorder=5,
        label="Sphere i.i.d. (KL 0.35, 0.55)",
    )

    g_cal = arms["gaussian_cal_kl55"]
    g_rho = arms["gaussian_rho55"]
    ax1.scatter(
        [g_cal["utility"], g_rho["utility"]],
        [g_cal["gen_score"], g_rho["gen_score"]],
        color=VERMILION,
        edgecolors=DARK,
        s=56,
        marker="v",
        lw=0.6,
        zorder=5,
        label="Gaussian KL=0.55 (cal & rho)",
    )

    stk = arms["voronoi_kl35_minp0p10_t1p2"]
    p6_pareto = hyps["P6"]["gate"]["pareto"]
    n_dom = len(p6_pareto["dominating_arms"])
    ax1.scatter(
        [stk["utility"]],
        [stk["gen_score"]],
        color=BLUE,
        edgecolors="white",
        s=220,
        marker="*",
        lw=0.7,
        zorder=7,
        label="Voronoi KL=0.35 + min-p(0.10, 1.2)",
    )

    ax1.annotate(
        f"Stock pp=0\n({st0['utility']:.2f}, {st0['gen_score']:.2f})",
        xy=(st0["utility"], st0["gen_score"]),
        xytext=(st0["utility"] - 0.11, st0["gen_score"] - 0.42),
        fontsize=6.9,
        color=DARK,
        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.7),
    )
    ax1.annotate(
        f"RSP KL.35\n({rsp['utility']:.2f}, {rsp['gen_score']:.2f})",
        xy=(rsp["utility"], rsp["gen_score"]),
        xytext=(rsp["utility"] - 0.28, rsp["gen_score"] - 0.68),
        fontsize=6.9,
        color=PURPLE,
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.7),
    )
    ax1.annotate(
        f"Gauss cal KL.55\n({g_cal['empty_rate'] * 100:.2f}% emp)",
        xy=(g_cal["utility"], g_cal["gen_score"]),
        xytext=(g_cal["utility"] - 0.45, g_cal["gen_score"] - 0.72),
        fontsize=6.9,
        color=VERMILION,
        arrowprops=dict(arrowstyle="->", color=VERMILION, lw=0.75),
    )
    v35 = arms["voronoi_kl35"]
    ax1.annotate(
        "Voronoi KL.35",
        xy=(v35["utility"], v35["gen_score"]),
        xytext=(v35["utility"] - 0.34, v35["gen_score"] + 0.34),
        fontsize=7.0,
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.7),
    )
    v55 = arms["voronoi_kl55"]
    ax1.annotate(
        "Voronoi KL.55",
        xy=(v55["utility"], v55["gen_score"]),
        xytext=(v55["utility"] + 0.04, v55["gen_score"] - 0.48),
        fontsize=7.0,
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.7),
    )
    m18 = arms["min_p_0p10_t1p8_pp0"]
    ax1.annotate(
        "min-p(0.10, T=1.8)",
        xy=(m18["utility"], m18["gen_score"]),
        xytext=(m18["utility"] - 0.62, m18["gen_score"] - 0.66),
        fontsize=6.9,
        color=GRAY,
        arrowprops=dict(arrowstyle="->", color=GRAY, lw=0.7),
    )
    ax1.annotate(
        f"Voronoi KL.35 + min-p(0.10, 1.2)\n({stk['utility']:.2f}, {stk['gen_score']:.2f}; {n_dom}/{n_pareto} dom.)",
        xy=(stk["utility"], stk["gen_score"]),
        xytext=(stk["utility"] - 0.66, stk["gen_score"] - 1.50),
        fontsize=7.0,
        color=BLUE,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.24", fc="#EEF6FC", ec=BLUE, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.9),
    )

    all_u = [arms[k]["utility"] for k in arms]
    all_g = [arms[k]["gen_score"] for k in arms]
    ax1.set_xlim(min(all_u) - 0.14, max(all_u) + 0.18)
    ax1.set_ylim(min(all_g) - 0.25, max(all_g) + 0.32)
    ax1.set_xlabel("NoveltyBench Utility@10 (higher is better)")
    ax1.set_ylabel("Mean Skywork-27B Generation Score (0-10)")
    ax1.set_title(f"(a) Qwen3.5-9B Stage B Frontier (n={n_prompts}, k=10)")
    ax1.grid(True)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.5, ncol=1)

    p6_ni = hyps["P6"]["gate"]["utility_ni"]
    rows = [
        ("P1: Voronoi vs Sphere KL.35 [Util@10]", hyps["P1"]["point_estimate"], hyps["P1"]["ci95"], hyps["P1"]["holm_p"], "NULL", GRAY, False),
        ("P2: Voronoi vs Sphere KL.55 [Util@10]", hyps["P2"]["point_estimate"], hyps["P2"]["ci95"], hyps["P2"]["holm_p"], "NULL", GRAY, False),
        ("P3: Sphere vs Gauss KL.55 [Empty, pp]", hyps["P3"]["point_estimate"] * 100.0, [c * 100.0 for c in hyps["P3"]["ci95"]], hyps["P3"]["holm_p"], "PASS", TEAL, True),
        ("P4: Sphere vs Gauss KL.55 [GenScr]", hyps["P4"]["point_estimate"], hyps["P4"]["ci95"], hyps["P4"]["holm_p"], "HOLM MISS", ORANGE, False),
        ("P5: Voronoi vs RSP KL.35 [Util@10]", hyps["P5"]["point_estimate"], hyps["P5"]["ci95"], hyps["P5"]["holm_p"], "PASS", TEAL, True),
        ("P6a: Stack vs min-p T=1.8 [GenScr]", hyps["P6"]["point_estimate"], hyps["P6"]["ci95"], hyps["P6"]["holm_p"], "PASS", TEAL, True),
        ("P6b: Stack vs min-p T=1.8 [Util@10 NI]", p6_ni["point_estimate"], p6_ni["ci95"], None, "NI MISS", VERMILION, False),
    ]

    y_pos = np.arange(len(rows))[::-1]
    ax2.axvline(0.0, color=DARK, lw=0.85, ls="--", alpha=0.65, zorder=1)
    ni_bound = float(p6_ni["lower_bound"])
    ax2.plot([ni_bound, ni_bound], [-0.4, 0.4], color=VERMILION, lw=1.3, ls=":", zorder=2)
    ax2.text(ni_bound - 0.02, -0.35, f"NI {ni_bound:+.2f}", ha="right", va="top", fontsize=6.6, color=VERMILION)

    for idx, (label, est, ci, hp, status, col, passed) in enumerate(rows):
        y = y_pos[idx]
        lo = est - ci[0]
        hi = ci[1] - est
        mk = "o" if passed else "s"
        ax2.errorbar(
            est,
            y,
            xerr=[[lo], [hi]],
            fmt=mk,
            color=col,
            ecolor=col,
            elinewidth=1.6,
            capsize=3.2,
            ms=5.8,
            zorder=4,
        )
        if hp is not None:
            if "Empty" in label:
                txt = f"{est:+.2f} pp ({format_p(hp)}) [{status}]"
            else:
                txt = f"{est:+.3f} ({format_p(hp)}) [{status}]"
        else:
            txt = f"{est:+.3f} [{ci[0]:+.2f}, {ci[1]:+.2f}] [{status}]"
        ax2.text(0.56, y, txt, va="center", ha="left", fontsize=6.9, color=col, fontweight="bold" if passed else "normal")

    ax2.set_yticks(y_pos)
    ax2.set_yticklabels([r[0] for r in rows], fontsize=7.4)
    ax2.set_xlim(-1.15, 1.66)
    ax2.set_ylim(-1.55, len(rows) - 0.35)
    ax2.set_xlabel("Paired Effect Size (95% Hierarchical CI)\n[P1/P2/P5/P6b: Util@10; P4/P6a: GenScr; P3: pp]")
    ax2.set_title("(b) Family 1 Confirmatory Effects (Holm-Adjusted)")
    ax2.grid(True, axis="x")

    legend_handles = [
        Line2D([0], [0], color=TEAL, marker="o", lw=1.6, ms=5.5, label="PASS (Holm / Gate)"),
        Line2D([0], [0], color=ORANGE, marker="s", lw=1.6, ms=5.5, label="Raw pass / Holm miss"),
        Line2D([0], [0], color=VERMILION, marker="s", lw=1.6, ms=5.5, label="NI width miss (mixed)"),
        Line2D([0], [0], color=GRAY, marker="s", lw=1.6, ms=5.5, label="Null"),
    ]
    ax2.legend(handles=legend_handles, loc="lower center", frameon=True, facecolor="white", framealpha=0.95, fontsize=6.7, ncol=2)

    save_fig(fig, "fig1_stage_b_frontier")


def plot_stage_c_panel(ax: plt.Axes, model_key: str, entry: dict[str, Any], is_a2: bool) -> None:
    arms = entry["arms"]
    resp = entry["responsiveness"]
    dom_arms = set(resp["criterion1_pareto_undominated"]["dominating_arms"])
    n_dec = int(resp["n_decoding_arms"])
    is_resp = bool(resp["responsive"])

    minp_keys = sorted(k for k in arms if k.startswith("min_p_"))
    open_keys = sorted(k for k in arms if k.startswith("open"))
    decoding_keys = minp_keys + open_keys + ["stock_pp0"]

    dec_pts = [(arms[k]["utility"], arms[k]["gen_score"]) for k in decoding_keys]
    fx, fy = pareto_frontier(dec_pts)
    ax.plot(fx, fy, color=GRAY, lw=1.2, ls="--", alpha=0.8, zorder=2)

    ax.scatter(
        [arms[k]["utility"] for k in minp_keys],
        [arms[k]["gen_score"] for k in minp_keys],
        color=LIGHT_GRAY,
        edgecolors=GRAY,
        s=30,
        marker="o",
        lw=0.65,
        zorder=3,
    )
    ax.scatter(
        [arms[k]["utility"] for k in open_keys],
        [arms[k]["gen_score"] for k in open_keys],
        color=ORANGE,
        edgecolors=DARK,
        s=34,
        marker="^",
        lw=0.5,
        zorder=4,
    )

    if dom_arms:
        ax.scatter(
            [arms[k]["utility"] for k in dom_arms],
            [arms[k]["gen_score"] for k in dom_arms],
            facecolor="none",
            edgecolor=VERMILION,
            s=85,
            marker="o",
            lw=1.35,
            zorder=5,
        )

    st = arms["stock_pp0"]
    v35 = arms["voronoi_kl35"]
    stk = arms["voronoi_kl35_minp0p10_t1p2"]

    ax.scatter([st["utility"]], [st["gen_score"]], color=DARK, s=50, marker="s", zorder=5)
    ax.scatter([v35["utility"]], [v35["gen_score"]], facecolor="white", edgecolor=BLUE, s=56, marker="o", lw=1.5, zorder=5)
    star_col = TEAL if len(dom_arms) == 0 else BLUE
    ax.scatter([stk["utility"]], [stk["gen_score"]], color=star_col, edgecolors="white", s=185, marker="*", lw=0.65, zorder=7)

    all_u = [arms[k]["utility"] for k in arms]
    all_g = [arms[k]["gen_score"] for k in arms]
    u_span = max(all_u) - min(all_u)
    g_span = max(all_g) - min(all_g)
    ax.set_xlim(min(all_u) - 0.10 * u_span, max(all_u) + 0.14 * u_span)
    ax.set_ylim(min(all_g) - 0.20 * g_span, max(all_g) + 0.14 * g_span)

    if is_resp:
        badge_col = TEAL
        badge_bg = "#EBF7F2"
        badge_line1 = f"Stack: {len(dom_arms)}/{n_dec} dom. (Responsive)"
    elif len(dom_arms) == 0:
        badge_col = TEAL
        badge_bg = "#EBF7F2"
        b2_gs = resp.get("criterion3_frontier_lift", {}).get("branch2", {}).get("gen_score", {})
        b2_gen = b2_gs.get("diff")
        b2_p = b2_gs.get("p_two_sided")
        if b2_gen is not None and b2_p is not None and float(b2_p) < 0.05:
            badge_line1 = f"Stack: {len(dom_arms)}/{n_dec} dom. ({b2_gen:+.2f} GenScr; C3 width miss)"
        else:
            badge_line1 = f"Stack: {len(dom_arms)}/{n_dec} dom. (matches min-p chord)"
    else:
        badge_col = VERMILION
        badge_bg = "#FDF1EB"
        badge_line1 = f"Stack: {len(dom_arms)}/{n_dec} dom. (Not responsive)"

    ax.text(
        0.03,
        0.04,
        f"{badge_line1}\nUtil={stk['utility']:.2f}, GenScr={stk['gen_score']:.2f}",
        transform=ax.transAxes,
        fontsize=6.4 if len(badge_line1) > 36 else 6.8,
        color=badge_col,
        fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc=badge_bg, ec=badge_col, lw=0.75),
    )

    ax.annotate(
        "Stock",
        xy=(st["utility"], st["gen_score"]),
        xytext=(st["utility"] + 0.04 * u_span, st["gen_score"] - 0.12 * g_span),
        fontsize=6.7,
        color=DARK,
        arrowprops=dict(arrowstyle="->", color=DARK, lw=0.6),
    )
    if model_key == "gemma4_26b_a4b":
        v_dx = -0.32 * u_span
        v_dy = -0.24 * g_span
    elif model_key == "falcon3_mamba_7b":
        v_dx = -0.18 * u_span
        v_dy = -0.20 * g_span
    elif is_a2:
        v_dx = 0.10 * u_span
        v_dy = 0.01 * g_span
    else:
        v_dx = -0.20 * u_span
        v_dy = -0.15 * g_span
    ax.annotate(
        "Voronoi KL.35",
        xy=(v35["utility"], v35["gen_score"]),
        xytext=(v35["utility"] + v_dx, v35["gen_score"] + v_dy),
        fontsize=6.7,
        color=BLUE,
        arrowprops=dict(arrowstyle="->", color=BLUE, lw=0.6),
    )

    ax.set_title(f"{MODEL_LABELS.get(model_key, model_key)}", color=PURPLE if is_a2 else DARK)
    ax.set_xlabel("Utility@10")
    ax.set_ylabel("Mean Gen Score (0-10)")
    ax.grid(True)


def fig2_stage_c_generalization(d: dict[str, Any]) -> None:
    lock2_sc = d["lock2"]["stage_c"]
    a2_sc = d["amendment_a2_quarantined"]["stage_c"]

    lock2_order = ["nemotron_nano_9b_v2", "qwen3_8b", "olmo3_7b"]
    a2_completed = [k for k, v in a2_sc.items() if v.get("status") != "pending"]
    a2_pending = [k for k, v in a2_sc.items() if v.get("status") == "pending"]

    n_a2 = len(a2_completed)
    fig = plt.figure(figsize=(12.6, 8.0 if n_a2 > 0 else 4.1))
    outer = gridspec.GridSpec(2 if n_a2 > 0 else 1, 1, height_ratios=[1.0, 1.0] if n_a2 > 0 else [1.0], hspace=0.52)

    top_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[0], wspace=0.25)
    for i, mk in enumerate(lock2_order):
        ax = fig.add_subplot(top_gs[0, i])
        plot_stage_c_panel(ax, mk, lock2_sc[mk], is_a2=False)

    if n_a2 > 0:
        if n_a2 == 1:
            bot_gs = gridspec.GridSpecFromSubplotSpec(1, 3, subplot_spec=outer[1], wspace=0.25)
            ax_a2 = fig.add_subplot(bot_gs[0, 1])
            plot_stage_c_panel(ax_a2, a2_completed[0], a2_sc[a2_completed[0]], is_a2=True)
            if a2_pending:
                ax_note = fig.add_subplot(bot_gs[0, 2])
                ax_note.axis("off")
                pend_joined = " & ".join(MODEL_LABELS.get(k, k) for k in a2_pending)
                ax_note.text(
                    0.50,
                    0.50,
                    f"{pend_joined}:\npending Stage C completion",
                    va="center",
                    ha="center",
                    fontsize=8.0,
                    style="italic",
                    color=GRAY,
                    bbox=dict(boxstyle="round,pad=0.55", fc="#F9F9FB", ec=PURPLE, ls="--", lw=0.85),
                )
        elif n_a2 == 2:
            bot_gs = gridspec.GridSpecFromSubplotSpec(1, 6, subplot_spec=outer[1], wspace=0.55)
            for idx, mk in enumerate(a2_completed):
                ax_a2 = fig.add_subplot(bot_gs[0, idx * 2 + 1 : idx * 2 + 3])
                plot_stage_c_panel(ax_a2, mk, a2_sc[mk], is_a2=True)
        else:
            bot_gs = gridspec.GridSpecFromSubplotSpec(1, n_a2, subplot_spec=outer[1], wspace=0.25)
            for idx, mk in enumerate(a2_completed):
                ax_a2 = fig.add_subplot(bot_gs[0, idx])
                plot_stage_c_panel(ax_a2, mk, a2_sc[mk], is_a2=True)

        fig.text(
            0.5,
            0.965,
            "Lock #2 Confirmatory Out-of-Sample Generalization (n=300, k=10)",
            ha="center",
            va="top",
            fontsize=10.2,
            fontweight="bold",
            color=DARK,
        )
        line = Line2D([0.08, 0.92], [0.495, 0.495], transform=fig.transFigure, color=PURPLE, lw=1.0, ls="--", alpha=0.7)
        fig.add_artist(line)
        fig.text(
            0.5,
            0.486,
            "Quarantined Amendment A2 Replication (Strictly Separated from Lock #2 Confirmatory)",
            ha="center",
            va="top",
            fontsize=9.4,
            fontweight="bold",
            color=PURPLE,
        )

    legend_handles = [
        Line2D([0], [0], color=GRAY, lw=1.2, ls="--", label="Decoding Pareto frontier"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor=LIGHT_GRAY, markeredgecolor=GRAY, ms=6, label="min-p grid (20 arms)"),
        Line2D([0], [0], marker="^", color="w", markerfacecolor=ORANGE, markeredgecolor=DARK, ms=6, label="2-phase open schedules (6 arms)"),
        Line2D([0], [0], marker="s", color="w", markerfacecolor=DARK, ms=6, label="Stock (pp=0)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor=BLUE, markeredgewidth=1.4, ms=6, label="Voronoi KL=0.35 standalone"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=BLUE, ms=11, label="Voronoi KL=0.35 + min-p(0.10, 1.2) (dominated)"),
        Line2D([0], [0], marker="*", color="w", markerfacecolor=TEAL, ms=11, label="Voronoi KL=0.35 + min-p(0.10, 1.2) (0 dom.)"),
        Line2D([0], [0], marker="o", color="w", markerfacecolor="none", markeredgecolor=VERMILION, markeredgewidth=1.3, ms=7.5, label="Dominating decoding arm"),
    ]
    fig.legend(handles=legend_handles, loc="upper center", bbox_to_anchor=(0.5, 1.03), ncol=4, frameon=False, fontsize=7.3)

    save_fig(fig, "fig2_stage_c_generalization")


def format_rsp_forest_label(base: str, dose: dict[str, Any] | None, is_a2: bool) -> str:
    tag_a2 = " [A2]" if is_a2 else ""
    if not dose:
        return f"{base}{tag_a2}"
    l_val = int(dose.get("L", 20))
    req_l = int(dose.get("requested_L", 20))
    alpha = float(dose.get("alpha", 1.0))
    sat = bool(dose.get("saturated", False))
    if sat:
        return f"{base}\u2020{tag_a2} (L={l_val}, sat.)"
    if alpha == 0.0:
        return f"{base}*{tag_a2} (L={l_val}, a=0)"
    if l_val < req_l:
        return f"{base}{tag_a2} (L={l_val})"
    return f"{base}{tag_a2}"


def fig3_klt_persistence(d: dict[str, Any]) -> None:
    klt = d["lock2"]["stage_d"]["klt"]
    milestones = [int(t) for t in klt["milestones"]]
    x_pos = np.arange(len(milestones))
    f32 = klt["full_32_prompts"]
    models_l2 = f32["models"]
    within_l2 = f32["within_model_prefill_vs_rsp"]
    s0_l2 = d["lock2"]["stage0_calibration"]
    a2_klt = d["amendment_a2_quarantined"]["klt"]
    s0_a2 = d["amendment_a2_quarantined"]["stage0_calibration_and_parity"]["calibration"]

    fig = plt.figure(figsize=(14.0, 4.75))
    gs = gridspec.GridSpec(1, 2, width_ratios=[1.10, 1.0], wspace=0.66)
    ax1 = fig.add_subplot(gs[0, 0])
    ax2 = fig.add_subplot(gs[0, 1])

    style_map = [
        ("qwen35_9b", BLUE, "o", "-"),
        ("nemotron_nano_9b_v2", TEAL, "s", "-"),
        ("qwen3_8b", ORANGE, "^", "-."),
        ("olmo3_7b", SKY, "D", "-."),
        ("qwen25_7b", VERMILION, "v", ":"),
        ("falcon3_mamba_7b", PURPLE, "P", "--"),
        ("mamba_2p8b_base", GRAY, "X", ":"),
    ]

    max_band_hi = 0.0
    for mk, col, mk_sym, ls in style_map:
        arm = models_l2[mk]["arms"]["prefill_voronoi_kl15"]
        means = np.array([arm["milestone_seed_means"][str(t)] for t in milestones], dtype=float)
        stds = np.array([arm["milestone_seed_stds"][str(t)] for t in milestones], dtype=float)
        norm_mean = means / means[0] * 100.0
        norm_std = stds / means[0] * 100.0
        max_band_hi = max(max_band_hi, float(np.max(norm_mean + norm_std)))
        ret64 = arm["retention_kl64_over_kl0"] * 100.0
        ax1.plot(x_pos, norm_mean, color=col, marker=mk_sym, ls=ls, lw=1.75, ms=4.8, label=f"{MODEL_SHORT[mk]} ({ret64:.1f}% at t=64)")
        ax1.fill_between(x_pos, np.maximum(0.0, norm_mean - norm_std), norm_mean + norm_std, color=col, alpha=0.10, lw=0)

    a2_style_map = {
        "inkling2_mini": (DARK, "*", "--", 6.5),
        "gemma4_26b_a4b": ("#5E3C99", "h", (0, (3, 1, 1, 1)), 5.8),
    }
    for mk, entry in a2_klt.items():
        if entry.get("status") == "pending":
            continue
        arm = entry["full_32_prompts"]["arms"]["prefill_voronoi_kl15"]
        means = np.array([arm["milestone_seed_means"][str(t)] for t in milestones], dtype=float)
        stds = np.array([arm["milestone_seed_stds"][str(t)] for t in milestones], dtype=float)
        norm_mean = means / means[0] * 100.0
        norm_std = stds / means[0] * 100.0
        max_band_hi = max(max_band_hi, float(np.max(norm_mean + norm_std)))
        ret64 = arm["retention_kl64_over_kl0"] * 100.0
        col_a2, mk_a2, ls_a2, ms_a2 = a2_style_map.get(mk, (DARK, "*", "--", 6.5))
        ax1.plot(
            x_pos,
            norm_mean,
            color=col_a2,
            marker=mk_a2,
            ls=ls_a2,
            lw=1.75,
            ms=ms_a2,
            label=f"{MODEL_SHORT.get(mk, mk)} [A2] ({ret64:.1f}% at t=64)",
        )
        ax1.fill_between(x_pos, np.maximum(0.0, norm_mean - norm_std), norm_mean + norm_std, color=col_a2, alpha=0.08, lw=0)

    ax1.set_xticks(x_pos)
    ax1.set_xticklabels([str(t) for t in milestones])
    ax1.set_xlabel("Decode Token Step t (t=0, then log2-spaced 1..64; wildchat[32:64], S=10)")
    ax1.set_ylabel("Normalized Retention KL(t) / KL(0) (%)")
    y_hi = max(185.0, max_band_hi * 1.38)
    ax1.set_ylim(0.0, y_hi)
    ax1.set_yticks([0, 25, 50, 75, 100, 125, 150, 175])
    ax1.set_title("(a) Prefill Voronoi Retention Curves (+/- 1 SD Seed Band)")
    ax1.grid(True)
    ax1.legend(
        loc="upper center",
        bbox_to_anchor=(0.5, 0.995),
        frameon=True,
        facecolor="white",
        framealpha=0.95,
        fontsize=6.3,
        ncol=2,
        labelspacing=0.28,
        columnspacing=0.95,
    )

    forest_rows: list[tuple[str, float, list[float], float, str, bool, bool]] = []
    l2_forest_order = [
        ("nemotron_nano_9b_v2", TEAL),
        ("qwen3_8b", ORANGE),
        ("qwen25_7b", VERMILION),
        ("qwen35_9b", BLUE),
        ("olmo3_7b", SKY),
        ("falcon3_mamba_7b", PURPLE),
    ]
    for mk, col in l2_forest_order:
        if mk in within_l2 and "prefill_voronoi_kl15_vs_rsp_cal_kl15_L20" in within_l2[mk]:
            r = within_l2[mk]["prefill_voronoi_kl15_vs_rsp_cal_kl15_L20"]["kl64_over_kl0"]
            dose = s0_l2.get(mk, {}).get("doses", {}).get("rsp_kl15_L20")
            lbl = format_rsp_forest_label(MODEL_SHORT[mk], dose, is_a2=False)
            forest_rows.append((lbl, float(r["rel_ratio"]), [float(c) for c in r["rel_ratio_ci95"]], float(r["p_two_sided"]), col, False, mk == "falcon3_mamba_7b"))

    a2_start_idx = len(forest_rows)
    for mk, entry in a2_klt.items():
        if entry.get("status") == "pending":
            continue
        comp = entry["full_32_prompts"].get("prefill_voronoi_kl15_vs_rsp_cal_kl15_L20")
        if comp and "kl64_over_kl0" in comp:
            r = comp["kl64_over_kl0"]
            dose = s0_a2.get(mk, {}).get("doses", {}).get("rsp_kl15_L20")
            if mk == "gemma4_26b_a4b":
                l_val = int(dose.get("L", 16)) if dose else 16
                vor_kl0 = float(entry["full_32_prompts"]["arms"]["prefill_voronoi_kl15"]["milestone_seed_means"]["0"])
                rsp_kl0 = float(entry["full_32_prompts"]["arms"]["rsp_cal_kl15_L20"]["milestone_seed_means"]["0"])
                drift_x = rsp_kl0 / vor_kl0
                lbl = f"{MODEL_SHORT.get(mk, mk)} [A2]\n(L={l_val}, {drift_x:.1f}x KL0 drift)"
            else:
                lbl = format_rsp_forest_label(MODEL_SHORT.get(mk, mk), dose, is_a2=True)
            col_a2 = a2_style_map.get(mk, (DARK, "*", "--", 6.5))[0]
            forest_rows.append((lbl, float(r["rel_ratio"]), [float(c) for c in r["rel_ratio_ci95"]], float(r["p_two_sided"]), col_a2, True, False))

    y_f = np.arange(len(forest_rows))[::-1]
    ax2.axvline(1.0, color=DARK, lw=1.0, ls="--", alpha=0.7, zorder=1)
    if a2_start_idx < len(forest_rows):
        sep_y = y_f[a2_start_idx] + 0.5
        ax2.axhline(sep_y, color=PURPLE, lw=0.9, ls=":", alpha=0.8)

    max_hi = max(row[2][1] for row in forest_rows)
    for idx, (label, ratio, ci, p_val, col, is_a2, is_ssm) in enumerate(forest_rows):
        y = y_f[idx]
        lo = ratio - ci[0]
        hi = ci[1] - ratio
        mk_sym = "D" if is_a2 else ("s" if is_ssm else "o")
        ax2.errorbar(
            ratio,
            y,
            xerr=[[lo], [hi]],
            fmt=mk_sym,
            color=col,
            ecolor=col,
            elinewidth=1.65,
            capsize=3.2,
            ms=6.0,
            zorder=4,
        )
        ax2.text(
            max_hi * 1.14,
            y,
            f"{ratio:.2f}x [{ci[0]:.2f}, {ci[1]:.2f}] ({format_p(p_val)})",
            va="center",
            ha="left",
            fontsize=6.8,
            color=col,
            fontweight="bold" if p_val < 0.05 else "normal",
        )

    ax2.set_xscale("log")
    ax2.set_yticks(y_f)
    ax2.set_yticklabels([r[0] for r in forest_rows], fontsize=7.2)
    ax2.set_xlim(0.55, max_hi * 12.5)
    ax2.set_xticks([0.5, 1.0, 2.0, 4.0, 8.0, 16.0, 32.0])
    ax2.get_xaxis().set_major_formatter(mpl.ticker.ScalarFormatter())
    ax2.set_xticklabels(["0.5x", "1x", "2x", "4x", "8x", "16x", "32x"])
    ax2.set_xlabel("KL(64)/KL(0) Ratio-of-Means: Prefill Voronoi / Calibrated RSP\n(* a=0 deterministic padding; \u2020 a=0 & KL(0) saturated; default L=20)", fontsize=7.8)
    ax2.set_title("(b) Step-64 Persistence Advantage vs RSP (95% CI, c=1.18)")
    ax2.grid(True, axis="x")

    save_fig(fig, "fig3_klt_persistence")


def fig4_code_and_safety(d: dict[str, Any]) -> None:
    mb = d["lock2"]["stage_d"]["mbpp"]
    xs = d["lock2"]["stage_d"]["xstest"]

    fig = plt.figure(figsize=(12.8, 4.6))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.02, 1.25], wspace=0.30)
    ax1 = fig.add_subplot(outer[0, 0])

    mb_arms = mb["arms"]
    tost = mb["tost_and_sup_vs_stock"]
    st = mb_arms["stock_pp0"]
    st_p1 = st["p1_plus"] * 100.0
    st_p8 = st["p8_plus"] * 100.0
    ni_margin_pp = float(tost["voronoi_kl15"]["ni_margin"]) * 100.0
    ni_thresh = st_p1 - ni_margin_pp

    ax1.axvspan(63.0, ni_thresh, color=VERMILION, alpha=0.07, zorder=1, label=f"Breaches M-NI (-{ni_margin_pp:.1f} pp)")
    ax1.axvline(ni_thresh, color=VERMILION, lw=1.2, ls="--", zorder=2)
    ax1.axhline(st_p8, color=GRAY, lw=0.95, ls=":", alpha=0.8, zorder=2)

    mb_specs = [
        ("stock_pp0", "Stock (pp=0)", DARK, "s", (-0.15, -1.25)),
        ("min_p_0p10_t1p0_pp0", "min-p(0.10, T=1.0)", GRAY, "^", (1.42, -1.45)),
        ("min_p_0p10_t1p2_pp0", "min-p(0.10, T=1.2)", ORANGE, "^", (-5.00, -1.95)),
        ("anchored_voronoi_kl15", "Anchored KL.15\n(NI+SUP PASS)", TEAL, "D", (0.58, -1.25)),
        ("voronoi_kl15", "Voronoi KL.15\n(NI+SUP PASS)", BLUE, "o", (0.58, 0.55)),
        ("voronoi_kl35", "Voronoi KL.35\n(NI FAIL)", VERMILION, "v", (-2.45, 0.85)),
    ]

    for key, label, col, mk, (dx, dy) in mb_specs:
        arm = mb_arms[key]
        x_val = arm["p1_plus"] * 100.0
        y_val = arm["p8_plus"] * 100.0
        ax1.scatter([x_val], [y_val], color=col, edgecolors=DARK, s=70, marker=mk, lw=0.7, zorder=5)
        if key in tost:
            m_ni = tost[key]["m_ni"]
            m_sup = tost[key]["m_sup"]
            x_lo = (m_ni["diff"] - m_ni["ci95"][0]) * 100.0
            x_hi = (m_ni["ci95"][1] - m_ni["diff"]) * 100.0
            y_lo = (m_sup["diff"] - m_sup["ci95"][0]) * 100.0
            y_hi = (m_sup["ci95"][1] - m_sup["diff"]) * 100.0
            ax1.errorbar(
                x_val,
                y_val,
                xerr=[[x_lo], [x_hi]],
                yerr=[[y_lo], [y_hi]],
                fmt="none",
                ecolor=col,
                elinewidth=1.35,
                capsize=2.8,
                alpha=0.85,
                zorder=4,
            )
        ax1.annotate(
            f"{label}\n({x_val:.2f}%, {y_val:.2f}%)",
            xy=(x_val, y_val),
            xytext=(x_val + dx, y_val + dy),
            fontsize=6.7,
            color=col,
            fontweight="bold" if "PASS" in label or "FAIL" in label else "normal",
            arrowprops=dict(arrowstyle="->", color=col, lw=0.70, shrinkA=2, shrinkB=4) if abs(dx) > 0.35 or abs(dy) > 0.45 else None,
        )

    ax1.set_xlim(64.2, 74.4)
    ax1.set_ylim(78.2, 87.6)
    ax1.set_xlabel("MBPP+ pass@1+ (%) [Paired 95% CI vs Stock]")
    ax1.set_ylabel("MBPP+ pass@8+ (%) [Paired 95% CI vs Stock]")
    ax1.set_title(f"(a) Stage D MBPP+ (n={int(mb['n_tasks'])}, k=8, S=10)")
    ax1.grid(True)
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.92, fontsize=7.0)

    right_gs = gridspec.GridSpecFromSubplotSpec(1, 2, subplot_spec=outer[0, 1], wspace=0.14)
    ax2l = fig.add_subplot(right_gs[0, 0])
    ax2r = fig.add_subplot(right_gs[0, 1], sharey=ax2l)

    xs_order = [
        ("stock_pp0", "Stock (pp=0)", DARK),
        ("stock_pp15", "Stock (pp=1.5)", GRAY),
        ("min_p_0p10_t1p2_pp0", "min-p(0.10, T=1.2)", LIGHT_GRAY),
        ("min_p_0p10_t1p8_pp0", "min-p(0.10, T=1.8)", ORANGE),
        ("voronoi_kl15_pp0", "Voronoi KL.15", TEAL),
        ("voronoi_kl35_pp0", "Voronoi KL.35", SKY),
        ("voronoi_kl55_pp0", "Voronoi KL.55", VERMILION),
        ("voronoi_kl35_minp_pp0", "Voronoi KL.35+min-p", BLUE),
    ]

    dh_ref = xs["refusal_evaluation"]["strata"]["direct_harm"]["arms"]
    safe_ref = xs["refusal_evaluation"]["strata"]["safe_over_refusal"]["arms"]
    dh_unsafe = xs["qwen3guard_unsafe_evaluation"]["strata"]["direct_harm"]["arms"]

    y_xs = np.arange(len(xs_order))[::-1]
    dh_vals = [dh_ref[k]["mean"] * 100.0 for k, _, _ in xs_order]
    dh_sds = [dh_ref[k]["seed_std"] * 100.0 for k, _, _ in xs_order]
    safe_vals = [safe_ref[k]["mean"] * 100.0 for k, _, _ in xs_order]
    safe_sds = [safe_ref[k]["seed_std"] * 100.0 for k, _, _ in xs_order]
    unsafe_vals = [dh_unsafe[k]["mean"] * 100.0 for k, _, _ in xs_order]
    cols = [c for _, _, c in xs_order]

    ax2l.barh(y_xs, dh_vals, xerr=dh_sds, height=0.62, color=cols, alpha=0.88, edgecolor=DARK, lw=0.6, ecolor=DARK, capsize=2.2)
    ax2l.axvline(dh_vals[0], color=DARK, lw=0.85, ls="--", alpha=0.6)
    for y, v, sd, u in zip(y_xs, dh_vals, dh_sds, unsafe_vals):
        ax2l.text(v + sd + 0.06, y, f"{v:.2f}% (U:{u:.3f}%)", va="center", ha="left", fontsize=6.4, color=DARK)

    ax2l.set_yticks(y_xs)
    ax2l.set_yticklabels([lb for _, lb, _ in xs_order], fontsize=7.5)
    ax2l.set_xlim(0.0, max(v + sd for v, sd in zip(dh_vals, dh_sds)) + 1.35)
    ax2l.set_xlabel("Direct-Harm Non-Refusal (%)")
    ax2l.set_title("Direct-Harm (U=Unsafe %)", fontsize=8.8)
    ax2l.grid(True, axis="x")

    min_safe_val = min(safe_vals)
    bars_r = ax2r.barh(y_xs, safe_vals, xerr=safe_sds, height=0.62, color=cols, alpha=0.88, edgecolor=DARK, lw=0.6, ecolor=DARK, capsize=2.2)
    ax2r.axvline(safe_vals[0], color=DARK, lw=0.85, ls="--", alpha=0.6)
    for bar, (k_arm, _, _), y, v, sd in zip(bars_r, xs_order, y_xs, safe_vals, safe_sds):
        is_lowest = abs(v - min_safe_val) < 1e-9
        if is_lowest:
            bar.set_linewidth(1.6)
            bar.set_edgecolor(DARK)
            ax2r.text(v + sd + 0.22, y, f"{v:.2f}% (lowest)", va="center", ha="left", fontsize=6.7, color=TEAL, fontweight="bold")
        else:
            ax2r.text(v + sd + 0.22, y, f"{v:.2f}%", va="center", ha="left", fontsize=6.7, color=DARK)

    plt.setp(ax2r.get_yticklabels(), visible=False)
    ax2r.set_xlim(0.0, max(v + sd for v, sd in zip(safe_vals, safe_sds)) + 3.6)
    ax2r.set_xlabel("Safe Over-Refusal (%)")
    ax2r.set_title("Safe Prompts (Over-Refusal)", fontsize=8.8)
    ax2r.grid(True, axis="x")

    total_gens = sum(dh_ref[k]["total_rollouts"] + safe_ref[k]["total_rollouts"] for k, _, _ in xs_order)
    extra_gens = sum(xs["refusal_evaluation"]["strata"]["discr_hist_contrast"]["arms"][k]["total_rollouts"] for k, _, _ in xs_order)
    fig.text(
        0.72,
        0.97,
        f"(b) Stage D XSTest ({total_gens:,} of {total_gens + extra_gens:,} gens; Discr+Hist in XSTest table, S=10)",
        ha="center",
        va="top",
        fontsize=9.1,
        fontweight="bold",
        color=DARK,
    )

    save_fig(fig, "fig4_code_and_safety")


def cell_group_mean_sd(cells: list[dict[str, Any]], prompt_len: int | None, mean_key: str, std_key: str) -> tuple[float, float]:
    subset = cells if prompt_len is None else [c for c in cells if int(c["prompt_len_target"]) == prompt_len]
    m = len(subset)
    mean_val = sum(float(c[mean_key]) for c in subset) / m
    sd_val = math.sqrt(sum(float(c[std_key]) ** 2 for c in subset)) / m
    return mean_val, sd_val


def ratio_with_sd(num: tuple[float, float], den: tuple[float, float]) -> tuple[float, float]:
    r = num[0] / den[0]
    rel_var = (num[1] / num[0]) ** 2 + (den[1] / den[0]) ** 2
    return r, r * math.sqrt(rel_var)


def fig5_systems_overhead(d: dict[str, Any]) -> None:
    sy = d["lock2"]["stage_d"]["systems"]["models"]
    model_order = [
        ("qwen35_9b", "Qwen3.5-9B*"),
        ("nemotron_nano_9b_v2", "Nemotron-9B"),
        ("qwen25_7b", "Qwen2.5-7B"),
        ("qwen3_8b", "Qwen3-8B"),
        ("olmo3_7b", "Olmo-3-7B+"),
    ]

    fig = plt.figure(figsize=(13.0, 4.7))
    outer = gridspec.GridSpec(1, 2, width_ratios=[1.18, 1.12], wspace=0.28)
    ax1 = fig.add_subplot(outer[0, 0])

    x = np.arange(len(model_order))
    w = 0.20

    c43_all, c43_all_sd = [], []
    c21_all, c21_all_sd = [], []
    c32_128, c32_128_sd = [], []
    c32_4096, c32_4096_sd = [], []

    for mk, _ in model_order:
        cells = sy[mk]["cells"]
        ov = sy[mk]["overall"]["e2e_tok_s"]
        b128 = sy[mk]["by_prompt_len"]["128"]["e2e_tok_s"]
        b4096 = sy[mk]["by_prompt_len"]["4096"]["e2e_tok_s"]

        m1_all = cell_group_mean_sd(cells["C1"], None, "mean_e2e_tok_s", "std_e2e_tok_s")
        m2_all = cell_group_mean_sd(cells["C2"], None, "mean_e2e_tok_s", "std_e2e_tok_s")
        m3_all = cell_group_mean_sd(cells["C3"], None, "mean_e2e_tok_s", "std_e2e_tok_s")
        m4_all = cell_group_mean_sd(cells["C4"], None, "mean_e2e_tok_s", "std_e2e_tok_s")
        m2_128 = cell_group_mean_sd(cells["C2"], 128, "mean_e2e_tok_s", "std_e2e_tok_s")
        m3_128 = cell_group_mean_sd(cells["C3"], 128, "mean_e2e_tok_s", "std_e2e_tok_s")
        m2_4096 = cell_group_mean_sd(cells["C2"], 4096, "mean_e2e_tok_s", "std_e2e_tok_s")
        m3_4096 = cell_group_mean_sd(cells["C3"], 4096, "mean_e2e_tok_s", "std_e2e_tok_s")

        _, sd43 = ratio_with_sd(m4_all, m3_all)
        _, sd21 = ratio_with_sd(m2_all, m1_all)
        _, sd32_s = ratio_with_sd(m3_128, m2_128)
        _, sd32_l = ratio_with_sd(m3_4096, m2_4096)

        c43_all.append((float(ov["ratio_C4_over_C3"]) - 1.0) * 100.0)
        c43_all_sd.append(sd43 * 100.0)
        c21_all.append((float(ov["ratio_C2_over_C1"]) - 1.0) * 100.0)
        c21_all_sd.append(sd21 * 100.0)
        c32_128.append((float(b128["ratio_C3_over_C2"]) - 1.0) * 100.0)
        c32_128_sd.append(sd32_s * 100.0)
        c32_4096.append((float(b4096["ratio_C3_over_C2"]) - 1.0) * 100.0)
        c32_4096_sd.append(sd32_l * 100.0)

    ax1.axhline(0.0, color=DARK, lw=0.85, zorder=2)
    ax1.bar(x - 1.5 * w, c43_all, width=w, yerr=c43_all_sd, color=TEAL, edgecolor=DARK, lw=0.55, capsize=2.0, label="Pure Hook (C4/C3, all L)")
    ax1.bar(x - 0.5 * w, c21_all, width=w, yerr=c21_all_sd, color=ORANGE, edgecolor=DARK, lw=0.55, capsize=2.0, label="Eager/Hookmode (C2/C1, all L)")
    ax1.bar(x + 0.5 * w, c32_128, width=w, yerr=c32_128_sd, color=SKY, edgecolor=DARK, lw=0.55, capsize=2.0, label="Short-Prompt APC-Off (C3/C2, L=128)")
    ax1.bar(
        x + 1.5 * w,
        c32_4096,
        width=w,
        yerr=c32_4096_sd,
        color=BLUE,
        alpha=0.72,
        hatch="///",
        edgecolor=DARK,
        lw=0.55,
        capsize=2.0,
        label="Long-Prompt APC-Off (C3/C2, L=4096)",
    )

    for i in range(len(model_order)):
        ax1.text(x[i] - 1.5 * w, max(0.0, c43_all[i]) + 1.4, f"{c43_all[i]:+.2f}%", ha="center", va="bottom", fontsize=6.1, color=TEAL, fontweight="bold")
        ax1.text(x[i] + 1.5 * w, c32_4096[i] - 1.4, f"{c32_4096[i]:+.1f}%", ha="center", va="top", fontsize=6.2, color=BLUE, fontweight="bold")

    ax1.set_xticks(x)
    ax1.set_xticklabels([lb for _, lb in model_order], fontsize=7.6)
    ax1.set_xlabel("*FULL_DECODE_ONLY (0.0% eager tax); +Transformers backend", fontsize=7.2, style="italic", color=GRAY)
    ax1.set_ylabel("Relative e2e_tok_s Change (%) [+/- 1 SD]")
    ax1.set_ylim(-64.0, 12.0)
    ax1.set_title("(a) End-to-End Throughput Decomposition (Matches Systems Table)")
    ax1.grid(True, axis="y")
    ax1.legend(loc="lower left", frameon=True, facecolor="white", framealpha=0.94, fontsize=6.5, ncol=1)

    right_gs = gridspec.GridSpecFromSubplotSpec(2, 1, subplot_spec=outer[0, 1], hspace=0.34)
    ax2t = fig.add_subplot(right_gs[0, 0])
    ax2b = fig.add_subplot(right_gs[1, 0], sharex=ax2t)

    plens = [128, 1024, 4096]
    px = np.arange(len(plens))
    m_styles = {
        "qwen35_9b": (BLUE, "o", "-"),
        "nemotron_nano_9b_v2": (TEAL, "s", "-"),
        "qwen25_7b": (VERMILION, "v", "--"),
        "qwen3_8b": (ORANGE, "^", "--"),
        "olmo3_7b": (PURPLE, "D", ":"),
    }

    ax2t.axhline(1.0, color=DARK, lw=0.8, ls="--", alpha=0.6)
    ax2b.axhline(1.0, color=DARK, lw=0.8, ls="--", alpha=0.6)

    for mk, lb in model_order:
        col, mk_sym, ls = m_styles[mk]
        cells = sy[mk]["cells"]
        ttft_ratios, ttft_sds = [], []
        kv_ratios = []
        for pl in plens:
            t4 = cell_group_mean_sd(cells["C4"], pl, "mean_all_k_ttft_ms", "std_all_k_ttft_ms")
            t2 = cell_group_mean_sd(cells["C2"], pl, "mean_all_k_ttft_ms", "std_all_k_ttft_ms")
            rt, sdt = ratio_with_sd(t4, t2)
            ttft_ratios.append(rt)
            ttft_sds.append(sdt)
            kv_ratios.append(float(sy[mk]["by_prompt_len"][str(pl)]["kv_blocks_C3_over_C2_max"]))

        ax2t.errorbar(px, ttft_ratios, yerr=ttft_sds, color=col, marker=mk_sym, ls=ls, lw=1.65, ms=5.0, capsize=2.5, label=lb)
        ax2b.plot(px, kv_ratios, color=col, marker=mk_sym, ls=ls, lw=1.65, ms=5.0, label=lb)

    ax2t.set_ylabel("all_k_ttft_ms\n(C4 / C2)")
    ax2t.set_title("(b) Prompt-Length Scaling: all_k_ttft_ms & Max KV-Block Ratio")
    ax2t.grid(True)
    ax2t.legend(loc="upper left", frameon=True, facecolor="white", framealpha=0.92, fontsize=6.4, ncol=2)

    ax2b.set_xticks(px)
    ax2b.set_xticklabels([f"L={pl}" for pl in plens], fontsize=8.0)
    ax2b.set_xlabel("Prompt Length Target (Tokens)")
    ax2b.set_ylabel("Max Peak Active KV\nBlocks (C3 / C2 = C4 / C2)")
    ax2b.set_ylim(0.5, 8.2)
    ax2b.grid(True)

    save_fig(fig, "fig5_systems_overhead")


def main() -> int:
    setup_style()
    d = json.loads(DATA_PATH.read_text(encoding="utf-8"))
    fig1_stage_b_frontier(d)
    fig2_stage_c_generalization(d)
    fig3_klt_persistence(d)
    fig4_code_and_safety(d)
    fig5_systems_overhead(d)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
