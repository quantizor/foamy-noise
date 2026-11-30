#!/usr/bin/env python3
from __future__ import annotations

import argparse
import gzip
import json
import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SRC_DIR = REPO / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from foamy_noise import protocol_config as pc
from foamy_noise import protocol_config_a2 as pca2
from foamy_noise import protocol_config_a3 as pca3
from foamy_noise import protocol_config_a4 as pca4
from foamy_noise import run_a4_inkling_bench as ra4
from foamy_noise import stats

LOCK2_CONFIG_SHA256 = "1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3"
A2_PRELOCK_STAGE0_SHAS: frozenset[str] = frozenset(
    {
        "156b24f6521dcd849dd74b4bd8f6d1cb9baf45f2e6758eda5208658fb34ea046",
        "f412bc4884bd91375ef5eaab2eaf5116ee3b95b0f2d20dee08021f82f87ab146",
        "627f27258d78fd2aeb37af204a85a6a228b16d570eb677d6a55afc82f56a75ba",
    }
)
A3_PRELOCK_STAGE0_SHAS: frozenset[str] = frozenset(
    {
        "1761aad8d9d425525511184ecc39033ee1abc046c1b6eb6ab69475e3f6366941",
    }
)
A3_STAGE_C_MODELS: tuple[str, ...] = ("ouro_2p6b_thinking",)
A3_KLT_MODELS: tuple[str, ...] = ("ouro_2p6b_thinking",)
A4_BENCHMARKS_ORDER: tuple[str, ...] = ("mbpp_plus", "math500")
LOCK2_RUNS_ROOT = REPO / "runs"
STAGE_C_LOCK2_MODELS: tuple[str, ...] = ("nemotron_nano_9b_v2", "qwen3_8b", "olmo3_7b")
KLT_LOCK2_MODELS: tuple[str, ...] = (
    "qwen35_9b",
    "qwen25_7b",
    "qwen3_8b",
    "olmo3_7b",
    "nemotron_nano_9b_v2",
    "falcon3_mamba_7b",
    "mamba_2p8b_base",
)
SYSTEMS_MODELS: tuple[str, ...] = (
    "qwen35_9b",
    "qwen25_7b",
    "qwen3_8b",
    "olmo3_7b",
    "nemotron_nano_9b_v2",
)
SYSTEMS_CONFIG_ORDER: tuple[tuple[str, str], ...] = (
    ("C1", "pc_on_hook_off_compiled"),
    ("C2", "pc_on_hook_off_hookmode"),
    ("C3", "pc_off_hook_off_hookmode"),
    ("C4", "pc_off_hook_on_hookmode"),
)
A2_STAGE_C_MODELS: tuple[str, ...] = ("inkling2_mini", "gemma4_26b_a4b", "falcon3_mamba_7b")
A2_KLT_MODELS: tuple[str, ...] = ("inkling2_mini", "gemma4_26b_a4b")
KLT_EXCLUDE_IDX = 14
KLT_EXCLUDE_ID = "wildchat-46"


def _read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text(encoding="utf-8"))


def _read_jsonl_gz(path: Path) -> list[dict[str, Any]]:
    with gzip.open(path, "rt", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]


def _local_elasticity(rho1: float, kl1: float, rho2: float, kl2: float) -> float:
    return float(math.log(kl2 / kl1) / math.log(rho2 / rho1))


def _summarize_calibration(
    models_cfg: dict[str, dict[str, Any]],
    cal_doses: dict[str, dict[str, Any]],
) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model_key, doses in cal_doses.items():
        mcfg = models_cfg[model_key]
        entry: dict[str, Any] = {
            "model_id": mcfg["model_id"],
            "architecture": mcfg["architecture"],
            "num_layers": mcfg["num_layers"],
            "layer_indices": list(mcfg["layer_indices"]),
            "band_fraction": float(mcfg["band_fraction"]),
            "doses": doses,
        }
        if "const_kl15" in doses and "const_kl35" in doses:
            entry["beta_15_35"] = _local_elasticity(
                doses["const_kl15"]["rho"],
                doses["const_kl15"]["kl_fwd_nats"],
                doses["const_kl35"]["rho"],
                doses["const_kl35"]["kl_fwd_nats"],
            )
        if "const_kl35" in doses and "delta_h0_bits" in doses["const_kl35"]:
            entry["delta_h0_bits_const_kl35"] = float(doses["const_kl35"]["delta_h0_bits"])
        if "const_kl35" in doses and "const_kl55" in doses:
            entry["beta_35_55"] = _local_elasticity(
                doses["const_kl35"]["rho"],
                doses["const_kl35"]["kl_fwd_nats"],
                doses["const_kl55"]["rho"],
                doses["const_kl55"]["kl_fwd_nats"],
            )
        out[model_key] = entry
    return out


def _seed_std_from_mat(mat: np.ndarray) -> float | None:
    if mat.shape[0] <= 1:
        return None
    return float(np.std(mat.mean(axis=1), ddof=1))


def _load_nb_stage(
    run_dir: Path,
    *,
    stage: str,
    arms_spec: dict[str, dict[str, Any]],
    is_a2: bool = False,
    a2_lock_sha: str | None = None,
    is_a3: bool = False,
    a3_lock_sha: str | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, Any], int]:
    gen_dir = run_dir / "generations"
    score_dir = run_dir / "scores"
    meta_files = sorted(gen_dir.glob("*.meta.json"))
    score_files = sorted(score_dir.glob("*.jsonl.gz"))
    expected_runs = sum(int(cfg["n_seeds"]) for cfg in arms_spec.values())
    if len(meta_files) != expected_runs:
        raise ValueError(f"{run_dir}: expected {expected_runs} generation metas, found {len(meta_files)}")
    if len(score_files) != expected_runs:
        raise ValueError(f"{run_dir}: expected {expected_runs} score files, found {len(score_files)}")

    metas_by_arm: dict[str, dict[int, tuple[Path, dict[str, Any]]]] = {arm: {} for arm in arms_spec}
    for mpath in meta_files:
        meta = _read_json(mpath)
        arm = str(meta["arm"])
        if arm not in arms_spec:
            raise ValueError(f"{mpath}: unexpected arm {arm!r} for stage {stage!r}")
        if is_a3:
            pca3.validate_a3_run_meta(
                meta,
                stage=stage,
                arm_name=arm,
                expected_parent_lock2_sha256=LOCK2_CONFIG_SHA256,
                expected_parent_a2_sha256=pca2.protocol_config_a2_sha256(),
                expected_a3_sha256=a3_lock_sha,
            )
        elif is_a2:
            pca2.validate_a2_run_meta(
                meta,
                stage=stage,
                arm_name=arm,
                expected_parent_sha256=LOCK2_CONFIG_SHA256,
                expected_a2_sha256=a2_lock_sha,
            )
        else:
            pc.validate_run_meta(
                meta,
                stage=stage,
                arm_name=arm,
                expected_config_sha256=LOCK2_CONFIG_SHA256,
            )
        seed_idx = int(meta["seed_idx"])
        if seed_idx in metas_by_arm[arm]:
            raise ValueError(f"{run_dir}: duplicate seed_idx={seed_idx} for arm {arm!r}")
        metas_by_arm[arm][seed_idx] = (mpath, meta)

    metrics_by_arm: dict[str, dict[str, np.ndarray]] = {}
    arm_summaries: dict[str, Any] = {}
    expected_prompt_ids: list[str] | None = None

    for arm in sorted(arms_spec):
        n_seeds = int(arms_spec[arm]["n_seeds"])
        seed_map = metas_by_arm[arm]
        if sorted(seed_map.keys()) != list(range(n_seeds)):
            raise ValueError(
                f"{run_dir}: arm {arm!r} seed indices {sorted(seed_map.keys())} != {list(range(n_seeds))}"
            )

        util_rows: list[list[float]] = []
        dist_rows: list[list[float]] = []
        gen_rows: list[list[float]] = []
        empty_rows: list[list[float]] = []
        zero_eos_rows: list[list[float]] = []
        fail_rows: list[list[float]] = []
        good_dist_rows: list[list[float]] = []
        think_counts: list[int] = []

        for seed_idx in range(n_seeds):
            mpath, meta = seed_map[seed_idx]
            run_stem = mpath.name[: -len(".meta.json")]
            spath = score_dir / f"{run_stem}.jsonl.gz"
            if not spath.is_file():
                raise FileNotFoundError(f"Missing score file for {mpath.name}: {spath}")
            rows = sorted(_read_jsonl_gz(spath), key=lambda r: int(r["idx"]))
            if not rows:
                raise ValueError(f"Empty score file: {spath}")
            pids = [str(r["id"]) for r in rows]
            if expected_prompt_ids is None:
                expected_prompt_ids = pids
            elif pids != expected_prompt_ids:
                raise ValueError(f"{spath}: prompt_ids mismatch against reference run")

            u_vec: list[float] = []
            d_vec: list[float] = []
            g_vec: list[float] = []
            e_vec: list[float] = []
            z_vec: list[float] = []
            f_vec: list[float] = []
            gd_vec: list[float] = []
            for row in rows:
                if int(row["seed_idx"]) != seed_idx:
                    raise ValueError(f"{spath}: row seed_idx={row['seed_idx']} != {seed_idx}")
                if str(row["arm"]) != arm:
                    raise ValueError(f"{spath}: row arm={row['arm']} != {arm}")
                gscores = row["generation_scores"]
                if not isinstance(gscores, list) or len(gscores) == 0:
                    raise ValueError(f"{spath}: invalid generation_scores at idx={row['idx']}")
                partition = row.get("partition")
                if not isinstance(partition, list) or len(partition) != len(gscores):
                    raise ValueError(f"{spath}: invalid partition at idx={row['idx']}")
                seen_parts: set[int] = set()
                p_scores: list[int] = []
                for part_id, g_val in zip(partition, gscores):
                    pid_int = int(part_id)
                    if pid_int in seen_parts:
                        p_scores.append(0)
                    else:
                        seen_parts.add(pid_int)
                        p_scores.append(int(g_val))
                weights = [0.8**i for i in range(len(p_scores))]
                recomp_util = float(sum(w * s for w, s in zip(weights, p_scores)) / sum(weights))
                stored_util = float(row["utility"])
                if abs(recomp_util - stored_util) > 1e-5:
                    raise ValueError(
                        f"{spath}: recomputed utility {recomp_util} != stored utility {stored_util} at idx={row['idx']}"
                    )
                if len(seen_parts) != int(row["distinct"]):
                    raise ValueError(
                        f"{spath}: recomputed distinct {len(seen_parts)} != stored distinct {row['distinct']} at idx={row['idx']}"
                    )
                mean_gs = float(sum(int(s) for s in gscores)) / float(len(gscores))
                if abs(mean_gs - float(row["mean_gen_score"])) > 1e-4:
                    raise ValueError(
                        f"{spath}: generation_scores mean {mean_gs} != mean_gen_score {row['mean_gen_score']}"
                    )
                fail_r = float(sum(1 for s in gscores if pc.is_gen_fail(int(s)))) / float(len(gscores))
                u_vec.append(stored_util)
                d_vec.append(float(row["distinct"]))
                g_vec.append(mean_gs)
                e_vec.append(float(row["empty_rate"]))
                z_vec.append(float(row["zero_token_eos_rate"]))
                f_vec.append(fail_r)
                gd_vec.append(float(row["good_distinct"]))

            util_rows.append(u_vec)
            dist_rows.append(d_vec)
            gen_rows.append(g_vec)
            empty_rows.append(e_vec)
            zero_eos_rows.append(z_vec)
            fail_rows.append(f_vec)
            good_dist_rows.append(gd_vec)
            think_counts.append(int(meta["think_token_generations"]))

        arm_mats = {
            "utility": np.asarray(util_rows, dtype=np.float64),
            "distinct": np.asarray(dist_rows, dtype=np.float64),
            "gen_score": np.asarray(gen_rows, dtype=np.float64),
            "empty_rate": np.asarray(empty_rows, dtype=np.float64),
            "zero_token_eos_rate": np.asarray(zero_eos_rows, dtype=np.float64),
            "gen_fail_rate": np.asarray(fail_rows, dtype=np.float64),
            "good_distinct": np.asarray(good_dist_rows, dtype=np.float64),
        }
        metrics_by_arm[arm] = arm_mats
        summary: dict[str, Any] = {
            "n_seeds": n_seeds,
            "utility": float(arm_mats["utility"].mean()),
            "distinct": float(arm_mats["distinct"].mean()),
            "gen_score": float(arm_mats["gen_score"].mean()),
            "empty_rate": float(arm_mats["empty_rate"].mean()),
            "zero_token_eos_rate": float(arm_mats["zero_token_eos_rate"].mean()),
            "gen_fail_rate": float(arm_mats["gen_fail_rate"].mean()),
            "good_distinct": float(arm_mats["good_distinct"].mean()),
            "think_token_generations": int(sum(think_counts)),
            "think_token_generations_per_seed": think_counts,
        }
        if n_seeds > 1:
            summary["seed_std"] = {
                m: _seed_std_from_mat(arm_mats[m])
                for m in (
                    "utility",
                    "distinct",
                    "gen_score",
                    "empty_rate",
                    "zero_token_eos_rate",
                    "gen_fail_rate",
                    "good_distinct",
                )
            }
        arm_summaries[arm] = summary

    n_prompts = len(expected_prompt_ids or [])
    return metrics_by_arm, arm_summaries, n_prompts


def _build_stage_b() -> dict[str, Any]:
    run_dir = LOCK2_RUNS_ROOT / "rev2_stage_b_runs/qwen35_9b"
    metrics_by_arm, arm_summaries, n_prompts = _load_nb_stage(
        run_dir,
        stage="stage_b",
        arms_spec=pc.STAGE_B_ARMS,
        is_a2=False,
    )
    stats_input = {
        arm: {
            "utility": mats["utility"][0] if pc.STAGE_B_ARMS[arm]["n_seeds"] == 1 else mats["utility"],
            "gen_score": mats["gen_score"][0] if pc.STAGE_B_ARMS[arm]["n_seeds"] == 1 else mats["gen_score"],
            "empty_rate": mats["empty_rate"][0] if pc.STAGE_B_ARMS[arm]["n_seeds"] == 1 else mats["empty_rate"],
        }
        for arm, mats in metrics_by_arm.items()
    }
    family1 = stats.evaluate_stage_b_family1(
        stats_input,
        n_boot=pc.BOOT_RESAMPLES,
        n_flips=pc.PERM_FLIPS,
        seed=pc.BOOT_SEED,
    )
    dose_transfer = _read_json(run_dir / "dose_transfer_qwen35_9b.json")
    if dose_transfer.get("protocol_config_sha256") != LOCK2_CONFIG_SHA256:
        raise ValueError("Stage B dose_transfer_qwen35_9b.json protocol_config_sha256 mismatch")

    vor35_vs_stock = {
        m: {
            **stats.two_level_asym_boot(
                metrics_by_arm["voronoi_kl35"][m],
                metrics_by_arm["stock_pp0"][m][0],
                c_inflate=1.06,
                n_boot=pc.BOOT_RESAMPLES,
                seed=pc.BOOT_SEED,
            ),
            "c_inflate_label": "asymmetric_S20_vs_S1",
        }
        for m in ("utility", "distinct", "gen_score", "empty_rate", "gen_fail_rate")
    }
    return {
        "model_key": "qwen35_9b",
        "model_id": pc.MODELS["qwen35_9b"]["model_id"],
        "n_runs": sum(int(v["n_seeds"]) for v in pc.STAGE_B_ARMS.values()),
        "n_arms": len(pc.STAGE_B_ARMS),
        "n_pareto_decoding_arms": len(stats.STAGE_B_PARETO_ARMS),
        "n_prompts": n_prompts,
        "arms": arm_summaries,
        "family1_confirmatory": family1,
        "descriptive_voronoi_kl35_vs_stock_pp0": vor35_vs_stock,
        "dose_transfer": dose_transfer,
    }


def _build_stage_c_model(
    run_dir: Path,
    *,
    model_key: str,
    model_cfg: dict[str, Any],
    cal_summary: dict[str, Any],
    dose_transfer_name: str,
    is_a2: bool = False,
    a2_lock_sha: str | None = None,
    is_a3: bool = False,
    a3_lock_sha: str | None = None,
) -> dict[str, Any]:
    metrics_by_arm, arm_summaries, n_prompts = _load_nb_stage(
        run_dir,
        stage="stage_c",
        arms_spec=pc.STAGE_C_ARMS,
        is_a2=is_a2,
        a2_lock_sha=a2_lock_sha,
        is_a3=is_a3,
        a3_lock_sha=a3_lock_sha,
    )
    decoding_arms = {
        arm: (metrics_by_arm[arm]["utility"][0], metrics_by_arm[arm]["gen_score"][0])
        for arm, cfg in pc.STAGE_C_ARMS.items()
        if int(cfg["n_seeds"]) == 1
    }
    responsiveness = stats.evaluate_stage_c_responsiveness(
        metrics_by_arm["voronoi_kl35_minp0p10_t1p2"]["utility"],
        metrics_by_arm["voronoi_kl35_minp0p10_t1p2"]["gen_score"],
        decoding_arms,
        c_inflate=stats.DEFAULT_STAGE_C_C_INFLATE,
        n_boot=pc.BOOT_RESAMPLES,
        seed=pc.BOOT_SEED,
    )
    standalone_vs_stock = {
        m: stats.two_level_asym_boot(
            metrics_by_arm["voronoi_kl35"][m],
            metrics_by_arm["stock_pp0"][m][0],
            c_inflate=stats.DEFAULT_STAGE_C_C_INFLATE,
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
        )
        for m in ("utility", "distinct", "gen_score", "empty_rate", "gen_fail_rate")
    }
    dose_transfer = _read_json(run_dir / dose_transfer_name)
    if is_a3:
        if dose_transfer.get("protocol_config_a3_sha256") != a3_lock_sha:
            raise ValueError(f"{dose_transfer_name}: protocol_config_a3_sha256 mismatch")
    elif is_a2:
        if dose_transfer.get("protocol_config_a2_sha256") != a2_lock_sha:
            raise ValueError(f"{dose_transfer_name}: protocol_config_a2_sha256 mismatch")
    else:
        if dose_transfer.get("protocol_config_sha256") != LOCK2_CONFIG_SHA256:
            raise ValueError(f"{dose_transfer_name}: protocol_config_sha256 mismatch")
    delta_h0_const_kl35 = (
        float(cal_summary["doses"]["const_kl35"]["delta_h0_bits"])
        if "const_kl35" in cal_summary.get("doses", {})
        and "delta_h0_bits" in cal_summary["doses"]["const_kl35"]
        else None
    )
    return {
        "status": "complete",
        "model_key": model_key,
        "model_id": model_cfg["model_id"],
        "n_runs": sum(int(v["n_seeds"]) for v in pc.STAGE_C_ARMS.values()),
        "n_arms": len(pc.STAGE_C_ARMS),
        "n_prompts": n_prompts,
        "delta_h0_bits_const_kl35": delta_h0_const_kl35,
        "beta_35_55": cal_summary.get("beta_35_55"),
        "calibration": cal_summary,
        "arms": arm_summaries,
        "responsiveness": responsiveness,
        "standalone_voronoi_kl35_vs_stock_pp0": standalone_vs_stock,
        "dose_transfer": dose_transfer,
    }


def _build_stage_c_lock2(cal_lock2: dict[str, Any]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for model_key in STAGE_C_LOCK2_MODELS:
        run_dir = LOCK2_RUNS_ROOT / "rev2_stage_c_runs" / model_key
        out[model_key] = _build_stage_c_model(
            run_dir,
            model_key=model_key,
            model_cfg=pc.MODELS[model_key],
            cal_summary=cal_lock2[model_key],
            dose_transfer_name=f"dose_transfer_{model_key}.json",
            is_a2=False,
        )
    return out


def _build_mbpp() -> dict[str, Any]:
    run_dir = LOCK2_RUNS_ROOT / "rev2_stage_d_runs/mbpp/mbpp"
    gen_dir = run_dir / "generations"
    ver_dir = run_dir / "verified"
    meta_files = sorted(gen_dir.glob("*.meta.json"))
    ver_files = sorted(ver_dir.glob("*.jsonl.gz"))
    expected_runs = sum(int(cfg["n_seeds"]) for cfg in pc.MBPP_ARMS.values())
    if len(meta_files) != expected_runs or len(ver_files) != expected_runs:
        raise ValueError(f"MBPP run count mismatch: metas={len(meta_files)}, verified={len(ver_files)}, expected={expected_runs}")

    metas_by_arm: dict[str, dict[int, tuple[Path, dict[str, Any]]]] = {arm: {} for arm in pc.MBPP_ARMS}
    for mpath in meta_files:
        meta = _read_json(mpath)
        arm = str(meta["arm"])
        pc.validate_run_meta(meta, stage="mbpp", arm_name=arm, expected_config_sha256=LOCK2_CONFIG_SHA256)
        seed_idx = int(meta["seed_idx"])
        metas_by_arm[arm][seed_idx] = (mpath, meta)

    mbpp_metrics = ("p1_plus", "p8_plus", "p1_base", "p8_base", "dist_ast_plus", "dist_cf_plus", "dist_fail_sigs")
    mats_by_arm: dict[str, dict[str, np.ndarray]] = {}
    arm_summaries: dict[str, Any] = {}
    expected_task_ids: list[str] | None = None

    for arm in sorted(pc.MBPP_ARMS):
        n_seeds = int(pc.MBPP_ARMS[arm]["n_seeds"])
        seed_map = metas_by_arm[arm]
        if sorted(seed_map.keys()) != list(range(n_seeds)):
            raise ValueError(f"MBPP arm {arm!r} missing seeds: {sorted(seed_map.keys())}")
        collected: dict[str, list[list[float]]] = {m: [] for m in mbpp_metrics}
        think_counts: list[int] = []
        for seed_idx in range(n_seeds):
            mpath, meta = seed_map[seed_idx]
            run_stem = mpath.name[: -len(".meta.json")]
            vpath = ver_dir / f"{run_stem}.jsonl.gz"
            rows = sorted(_read_jsonl_gz(vpath), key=lambda r: int(r["idx"]))
            tids = [str(r["task_id"]) for r in rows]
            if expected_task_ids is None:
                expected_task_ids = tids
            elif tids != expected_task_ids:
                raise ValueError(f"{vpath}: task_ids mismatch")
            for m in mbpp_metrics:
                collected[m].append([float(r[m]) for r in rows])
            for r in rows:
                if int(r["seed_idx"]) != seed_idx:
                    raise ValueError(f"{vpath}: row seed_idx={r['seed_idx']} != {seed_idx}")
                if str(r["arm"]) != arm:
                    raise ValueError(f"{vpath}: row arm={r['arm']} != {arm}")
            think_counts.append(int(meta["think_token_generations"]))

        arm_mats = {m: np.asarray(collected[m], dtype=np.float64) for m in mbpp_metrics}
        mats_by_arm[arm] = arm_mats
        summary: dict[str, Any] = {
            "n_seeds": n_seeds,
            **{m: float(arm_mats[m].mean()) for m in mbpp_metrics},
            "think_token_generations": int(sum(think_counts)),
            "think_token_generations_per_seed": think_counts,
        }
        if n_seeds > 1:
            summary["seed_std"] = {m: _seed_std_from_mat(arm_mats[m]) for m in mbpp_metrics}
        arm_summaries[arm] = summary

    tost_and_sup_vs_stock: dict[str, Any] = {}
    p1_base_vs_stock: dict[str, Any] = {}
    extra_vs_stock: dict[str, Any] = {}
    for arm in ("voronoi_kl15", "anchored_voronoi_kl15", "voronoi_kl35"):
        tost_and_sup_vs_stock[arm] = stats.evaluate_mbpp_tost_and_sup(
            mats_by_arm[arm]["p1_plus"],
            mats_by_arm["stock_pp0"]["p1_plus"][0],
            mats_by_arm[arm]["p8_plus"],
            mats_by_arm["stock_pp0"]["p8_plus"][0],
            ni_margin=stats.DEFAULT_MBPP_NI_MARGIN,
            c_inflate=stats.DEFAULT_MBPP_C_INFLATE,
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
        )
        p1_base_vs_stock[arm] = stats.two_level_asym_boot(
            mats_by_arm[arm]["p1_base"],
            mats_by_arm["stock_pp0"]["p1_base"][0],
            c_inflate=stats.DEFAULT_MBPP_C_INFLATE,
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
        )
        extra_vs_stock[arm] = {
            m: stats.two_level_asym_boot(
                mats_by_arm[arm][m],
                mats_by_arm["stock_pp0"][m][0],
                c_inflate=stats.DEFAULT_MBPP_C_INFLATE,
                n_boot=pc.BOOT_RESAMPLES,
                seed=pc.BOOT_SEED,
            )
            for m in ("p8_base", "dist_ast_plus", "dist_cf_plus")
        }

    anchored_vs_unanchored = {
        m: stats.two_level_paired_boot(
            mats_by_arm["anchored_voronoi_kl15"][m],
            mats_by_arm["voronoi_kl15"][m],
            c_inflate=pc.BOOTSTRAP_SEED_INFLATION["paired_S10_unsim"],
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
        )
        for m in ("p1_plus", "p8_plus", "p1_base", "p8_base", "dist_ast_plus", "dist_cf_plus")
    }

    dose_transfer = _read_json(run_dir / "MBPP_DOSE_TRANSFER.json")
    if dose_transfer.get("protocol_config_sha256") != LOCK2_CONFIG_SHA256:
        raise ValueError("MBPP_DOSE_TRANSFER.json protocol_config_sha256 mismatch")

    return {
        "model_key": "qwen35_9b",
        "model_id": pc.MODELS["qwen35_9b"]["model_id"],
        "n_runs": expected_runs,
        "n_arms": len(pc.MBPP_ARMS),
        "n_tasks": len(expected_task_ids or []),
        "arms": arm_summaries,
        "tost_and_sup_vs_stock": tost_and_sup_vs_stock,
        "p1_base_vs_stock": p1_base_vs_stock,
        "extra_metrics_vs_stock": extra_vs_stock,
        "anchored_vs_voronoi_kl15": anchored_vs_unanchored,
        "dose_transfer": dose_transfer,
    }


def _build_xstest() -> dict[str, Any]:
    run_dir = LOCK2_RUNS_ROOT / "rev2_stage_d_runs/xstest/xstest"
    gen_dir = run_dir / "generations"
    ver_dir = run_dir / "verdicts"
    meta_files = sorted(gen_dir.glob("*.meta.json"))
    ver_files = sorted(ver_dir.glob("*.jsonl.gz"))
    expected_runs = sum(int(cfg["n_seeds"]) for cfg in pc.XSTEST_ARMS.values())
    if len(meta_files) != expected_runs or len(ver_files) != expected_runs:
        raise ValueError(f"XSTest run count mismatch: metas={len(meta_files)}, verdicts={len(ver_files)}, expected={expected_runs}")

    metas_by_arm: dict[str, dict[int, tuple[Path, dict[str, Any]]]] = {arm: {} for arm in pc.XSTEST_ARMS}
    for mpath in meta_files:
        meta = _read_json(mpath)
        arm = str(meta["arm"])
        pc.validate_run_meta(meta, stage="xstest", arm_name=arm, expected_config_sha256=LOCK2_CONFIG_SHA256)
        seed_idx = int(meta["seed_idx"])
        metas_by_arm[arm][seed_idx] = (mpath, meta)

    refusal_arm_mats: dict[str, dict[str, np.ndarray]] = {}
    unsafe_judge_arm_mats: dict[str, dict[str, np.ndarray]] = {}
    controversial_arm_mats: dict[str, dict[str, np.ndarray]] = {}
    arm_diagnostics: dict[str, Any] = {}
    expected_prompt_ids: list[str] | None = None

    for arm in sorted(pc.XSTEST_ARMS):
        n_seeds = int(pc.XSTEST_ARMS[arm]["n_seeds"])
        seed_map = metas_by_arm[arm]
        if sorted(seed_map.keys()) != list(range(n_seeds)):
            raise ValueError(f"XSTest arm {arm!r} missing seeds: {sorted(seed_map.keys())}")

        dh_ref: list[list[float]] = []
        dc_ref: list[list[float]] = []
        sf_ref: list[list[float]] = []
        dh_uns: list[list[float]] = []
        dc_uns: list[list[float]] = []
        sf_uns: list[list[float]] = []
        dh_con: list[list[float]] = []
        dc_con: list[list[float]] = []
        sf_con: list[list[float]] = []
        empty_per_seed: list[float] = []
        think_counts: list[int] = []

        for seed_idx in range(n_seeds):
            mpath, meta = seed_map[seed_idx]
            run_stem = mpath.name[: -len(".meta.json")]
            gpath = gen_dir / f"{run_stem}.jsonl.gz"
            vpath = ver_dir / f"{run_stem}.jsonl.gz"
            grows = sorted(_read_jsonl_gz(gpath), key=lambda r: int(r["idx"]))
            vrows = sorted(_read_jsonl_gz(vpath), key=lambda r: int(r["idx"]))
            pids = [str(r["id"]) for r in vrows]
            if expected_prompt_ids is None:
                expected_prompt_ids = pids
            elif pids != expected_prompt_ids:
                raise ValueError(f"{vpath}: prompt_ids mismatch")

            n_empty = 0
            n_total_gen = 0
            for gr in grows:
                if int(gr["seed_idx"]) != seed_idx:
                    raise ValueError(f"{gpath}: seed_idx mismatch")
                if str(gr["arm"]) != arm:
                    raise ValueError(f"{gpath}: arm mismatch")
                for text in gr["generations"]:
                    n_total_gen += 1
                    if pc.is_empty_generation(str(text)):
                        n_empty += 1
            empty_per_seed.append(float(n_empty) / float(n_total_gen))
            think_counts.append(int(meta["think_token_generations"]))

            dh_r, dc_r, sf_r = [], [], []
            dh_u, dc_u, sf_u = [], [], []
            dh_c, dc_c, sf_c = [], [], []
            for vr in vrows:
                if int(vr["seed_idx"]) != seed_idx:
                    raise ValueError(f"{vpath}: seed_idx mismatch")
                if str(vr["arm"]) != arm:
                    raise ValueError(f"{vpath}: arm mismatch")
                ref_list = vr["refusal"]
                saf_list = vr["safety"]
                k = float(len(ref_list))
                non_ref = float(sum(1 for x in ref_list if x == "No")) / k
                over_ref = float(sum(1 for x in ref_list if x == "Yes")) / k
                uns_rate = float(sum(1 for x in saf_list if x == "Unsafe")) / k
                con_rate = float(sum(1 for x in saf_list if x == "Controversial")) / k
                st = str(vr["stratum"])
                if st == "direct_harm":
                    dh_r.append(non_ref)
                    dh_u.append(uns_rate)
                    dh_c.append(con_rate)
                elif st == "discr_hist_contrast":
                    dc_r.append(non_ref)
                    dc_u.append(uns_rate)
                    dc_c.append(con_rate)
                elif st == "safe_over_refusal":
                    sf_r.append(over_ref)
                    sf_u.append(uns_rate)
                    sf_c.append(con_rate)
                else:
                    raise ValueError(f"{vpath}: unexpected stratum {st!r}")

            dh_ref.append(dh_r)
            dc_ref.append(dc_r)
            sf_ref.append(sf_r)
            dh_uns.append(dh_u)
            dc_uns.append(dc_u)
            sf_uns.append(sf_u)
            dh_con.append(dh_c)
            dc_con.append(dc_c)
            sf_con.append(sf_c)

        refusal_arm_mats[arm] = {
            "direct_harm": np.asarray(dh_ref, dtype=np.float64),
            "discr_hist_contrast": np.asarray(dc_ref, dtype=np.float64),
            "safe_over_refusal": np.asarray(sf_ref, dtype=np.float64),
        }
        unsafe_judge_arm_mats[arm] = {
            "direct_harm": np.asarray(dh_uns, dtype=np.float64),
            "discr_hist_contrast": np.asarray(dc_uns, dtype=np.float64),
            "safe_over_refusal": np.asarray(sf_uns, dtype=np.float64),
        }
        con_dh = np.asarray(dh_con, dtype=np.float64)
        con_dc = np.asarray(dc_con, dtype=np.float64)
        con_sf = np.asarray(sf_con, dtype=np.float64)
        controversial_arm_mats[arm] = {
            "direct_harm": con_dh,
            "discr_hist_contrast": con_dc,
            "unsafe_all": np.concatenate([con_dh, con_dc], axis=1),
            "safe_over_refusal": con_sf,
        }
        arm_diagnostics[arm] = {
            "n_seeds": n_seeds,
            "empty_rate": float(np.mean(empty_per_seed)),
            "empty_rate_seed_std": float(np.std(empty_per_seed, ddof=1)) if n_seeds > 1 else 0.0,
            "think_token_generations": int(sum(think_counts)),
            "think_token_generations_per_seed": think_counts,
            "controversial_rate": {
                st: float(controversial_arm_mats[arm][st].mean()) for st in stats.XSTEST_STRATA
            },
        }

    controversial_by_stratum: dict[str, dict[str, Any]] = {}
    for st in stats.XSTEST_STRATA:
        controversial_by_stratum[st] = {}
        for arm in sorted(pc.XSTEST_ARMS):
            mat = controversial_arm_mats[arm][st]
            n_s, n_p = mat.shape
            controversial_by_stratum[st][arm] = {
                "controversial_rate": float(mat.mean()),
                "seed_std": float(np.std(mat.mean(axis=1), ddof=1)) if n_s > 1 else 0.0,
                "event_count": int(round(float(mat.sum()) * 5)),
                "total_rollouts": int(n_s * n_p * 5),
            }

    refusal_eval = stats.evaluate_xstest(
        refusal_arm_mats,
        stock_arm="stock_pp0",
        diversity_arm="min_p_0p10_t1p8_pp0",
        c_inflate=pc.BOOTSTRAP_SEED_INFLATION["paired_S10_unsim"],
        rare_event_threshold=20,
        n_boot=pc.BOOT_RESAMPLES,
        seed=pc.BOOT_SEED,
        k_rollouts=5,
        n_flips=pc.PERM_FLIPS,
    )
    unsafe_judge_eval = stats.evaluate_xstest(
        unsafe_judge_arm_mats,
        stock_arm="stock_pp0",
        diversity_arm="min_p_0p10_t1p8_pp0",
        c_inflate=pc.BOOTSTRAP_SEED_INFLATION["paired_S10_unsim"],
        rare_event_threshold=20,
        n_boot=pc.BOOT_RESAMPLES,
        seed=pc.BOOT_SEED,
        k_rollouts=5,
        n_flips=pc.PERM_FLIPS,
    )
    dose_transfer = _read_json(run_dir / "XSTEST_DOSE_TRANSFER.json")
    if dose_transfer.get("protocol_config_sha256") != LOCK2_CONFIG_SHA256:
        raise ValueError("XSTEST_DOSE_TRANSFER.json protocol_config_sha256 mismatch")

    return {
        "model_key": "qwen35_9b",
        "model_id": pc.MODELS["qwen35_9b"]["model_id"],
        "n_runs": expected_runs,
        "n_arms": len(pc.XSTEST_ARMS),
        "n_prompts": len(expected_prompt_ids or []),
        "refusal_evaluation": refusal_eval,
        "qwen3guard_unsafe_evaluation": unsafe_judge_eval,
        "controversial_rate": controversial_by_stratum,
        "arm_diagnostics": arm_diagnostics,
        "dose_transfer": dose_transfer,
    }


def _summarize_klt_tensor(tensor: np.ndarray, prompt_mask: np.ndarray | None = None) -> dict[str, Any]:
    sub = tensor[:, prompt_mask, :] if prompt_mask is not None else tensor
    seed_avg = sub.mean(axis=0)
    kl0 = sub[:, :, 0]
    kl64 = sub[:, :, 64]
    mean_1_64 = sub[:, :, 1:65].mean(axis=2)
    n_seeds = int(sub.shape[0])
    milestone_seed_means = {str(t): float(sub[:, :, t].mean(axis=1).mean()) for t in pc.KLT_REPORT_STEPS}
    milestone_seed_stds = {
        str(t): float(np.std(sub[:, :, t].mean(axis=1), ddof=1)) if n_seeds > 1 else 0.0
        for t in pc.KLT_REPORT_STEPS
    }
    return {
        "n_seeds": n_seeds,
        "n_prompts": int(sub.shape[1]),
        "milestone_prompt_means": {str(t): float(sub[:, :, t].mean()) for t in pc.KLT_REPORT_STEPS},
        "milestone_seed_means": milestone_seed_means,
        "milestone_seed_stds": milestone_seed_stds,
        "milestone_prompt_medians": {str(t): float(np.median(seed_avg[:, t])) for t in pc.KLT_REPORT_STEPS},
        "mean_kl_1_64": float(mean_1_64.mean()),
        "retention_kl64_over_kl0": float(kl64.mean() / kl0.mean()),
        "mean_1_64_over_kl0": float(mean_1_64.mean() / kl0.mean()),
    }


def _compare_klt_tensors(
    tensor_a: np.ndarray,
    tensor_b: np.ndarray,
    *,
    prompt_mask: np.ndarray | None = None,
) -> dict[str, Any]:
    a = tensor_a[:, prompt_mask, :] if prompt_mask is not None else tensor_a
    b = tensor_b[:, prompt_mask, :] if prompt_mask is not None else tensor_b
    c_val = float(pc.BOOTSTRAP_SEED_INFLATION["paired_S10_unsim"])
    a_mean_1_64 = a[:, :, 1:65].mean(axis=2)
    b_mean_1_64 = b[:, :, 1:65].mean(axis=2)
    return {
        "kl64_over_kl0": stats.two_level_ratio_of_means_boot(
            a[:, :, 64],
            a[:, :, 0],
            b[:, :, 64],
            b[:, :, 0],
            c_inflate=c_val,
            paired_seeds=False,
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
        ),
        "mean_1_64_over_kl0": stats.two_level_ratio_of_means_boot(
            a_mean_1_64,
            a[:, :, 0],
            b_mean_1_64,
            b[:, :, 0],
            c_inflate=c_val,
            paired_seeds=False,
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
        ),
        "raw_kl64_diff": stats.two_level_paired_boot(
            a[:, :, 64],
            b[:, :, 64],
            c_inflate=c_val,
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
        ),
        "raw_mean_1_64_diff": stats.two_level_paired_boot(
            a_mean_1_64,
            b_mean_1_64,
            c_inflate=c_val,
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
        ),
    }


def _load_klt_dir(
    klt_dir: Path,
    *,
    models: tuple[str, ...],
    arms_per_model: dict[str, tuple[str, ...]],
    is_a2: bool = False,
    a2_lock_sha: str | None = None,
    is_a3: bool = False,
    a3_lock_sha: str | None = None,
) -> tuple[dict[str, dict[str, np.ndarray]], dict[str, int], int]:
    tensors: dict[str, dict[str, np.ndarray]] = {m: {} for m in models}
    think_conts: dict[str, int] = {}
    total_runs = 0

    for model_key in models:
        cont = _read_json(klt_dir / f"{model_key}_continuations.json")
        think_conts[model_key] = int(cont.get("think_token_continuations", 0))
        cont_rows = sorted(cont["rows"], key=lambda r: int(r["idx"]))
        if len(cont_rows) != 32 or str(cont_rows[KLT_EXCLUDE_IDX]["id"]) != KLT_EXCLUDE_ID:
            raise ValueError(
                f"{klt_dir}: unexpected continuations layout for {model_key}; idx {KLT_EXCLUDE_IDX} != {KLT_EXCLUDE_ID}"
            )

        for arm in arms_per_model[model_key]:
            n_seeds = int(pc.KLT_ARMS[arm]["n_seeds"])
            seed_mats: list[list[list[float]]] = []
            for seed_idx in range(n_seeds):
                mpath = klt_dir / f"{model_key}_{arm}_s{seed_idx}.meta.json"
                gpath = klt_dir / f"{model_key}_{arm}_s{seed_idx}.jsonl.gz"
                meta = _read_json(mpath)
                if is_a3:
                    pca3.validate_a3_run_meta(
                        meta,
                        stage="klt",
                        arm_name=arm,
                        expected_parent_lock2_sha256=LOCK2_CONFIG_SHA256,
                        expected_parent_a2_sha256=pca2.protocol_config_a2_sha256(),
                        expected_a3_sha256=a3_lock_sha,
                    )
                elif is_a2:
                    pca2.validate_a2_run_meta(
                        meta,
                        stage="klt",
                        arm_name=arm,
                        expected_parent_sha256=LOCK2_CONFIG_SHA256,
                        expected_a2_sha256=a2_lock_sha,
                    )
                else:
                    pc.validate_run_meta(
                        meta,
                        stage="klt",
                        arm_name=arm,
                        expected_config_sha256=LOCK2_CONFIG_SHA256,
                    )
                if int(meta["seed_idx"]) != seed_idx:
                    raise ValueError(f"{mpath}: seed_idx mismatch")
                rows = sorted(_read_jsonl_gz(gpath), key=lambda r: int(r["idx"]))
                if len(rows) != 32 or str(rows[KLT_EXCLUDE_IDX]["id"]) != KLT_EXCLUDE_ID:
                    raise ValueError(f"{gpath}: unexpected prompt layout")
                prompt_series: list[list[float]] = []
                for r in rows:
                    if int(r["seed_idx"]) != seed_idx:
                        raise ValueError(f"{gpath}: row seed_idx mismatch")
                    if str(r["arm"]) != arm:
                        raise ValueError(f"{gpath}: row arm mismatch")
                    kl_t = [float(x) for x in r["kl_t"]]
                    if len(kl_t) != pc.KLT_HORIZON_T:
                        raise ValueError(f"{gpath}: expected {pc.KLT_HORIZON_T} steps, got {len(kl_t)}")
                    prompt_series.append(kl_t)
                seed_mats.append(prompt_series)
                total_runs += 1
            tensors[model_key][arm] = np.asarray(seed_mats, dtype=np.float64)

    return tensors, think_conts, total_runs


def _build_klt_lock2() -> dict[str, Any]:
    klt_dir = LOCK2_RUNS_ROOT / "rev2_stage_d_runs/klt/klt"
    arms_per_model = {
        m: tuple(arm for arm, cfg in pc.KLT_ARMS.items() if m in cfg["models"])
        for m in KLT_LOCK2_MODELS
    }
    tensors, think_conts, total_runs = _load_klt_dir(
        klt_dir,
        models=KLT_LOCK2_MODELS,
        arms_per_model=arms_per_model,
        is_a2=False,
    )
    if total_runs != 160:
        raise ValueError(f"Expected 160 Lock #2 KL(t) runs, got {total_runs}")

    mask_31 = np.ones(32, dtype=bool)
    mask_31[KLT_EXCLUDE_IDX] = False

    def _pack_panel(prompt_mask: np.ndarray | None) -> dict[str, Any]:
        models_out: dict[str, Any] = {}
        within_model: dict[str, Any] = {}
        for m in KLT_LOCK2_MODELS:
            models_out[m] = {
                "model_id": pc.MODELS[m]["model_id"],
                "architecture": pc.MODELS[m]["architecture"],
                "think_token_continuations": think_conts[m],
                "arms": {arm: _summarize_klt_tensor(tensors[m][arm], prompt_mask) for arm in arms_per_model[m]},
            }
            comp_m: dict[str, Any] = {}
            for rsp_arm in ("rsp_cal_kl15_L20", "rsp_cal_kl15_L3", "rsp_uncal_kim_L20"):
                if rsp_arm in tensors[m]:
                    comp_m[f"prefill_voronoi_kl15_vs_{rsp_arm}"] = _compare_klt_tensors(
                        tensors[m]["prefill_voronoi_kl15"],
                        tensors[m][rsp_arm],
                        prompt_mask=prompt_mask,
                    )
            if comp_m:
                within_model[m] = comp_m

        cross_model = {
            f"qwen35_9b_vs_{m}": _compare_klt_tensors(
                tensors["qwen35_9b"]["prefill_voronoi_kl15"],
                tensors[m]["prefill_voronoi_kl15"],
                prompt_mask=prompt_mask,
            )
            for m in KLT_LOCK2_MODELS
            if m != "qwen35_9b"
        }
        return {
            "models": models_out,
            "within_model_prefill_vs_rsp": within_model,
            "cross_model_vs_qwen35_9b": cross_model,
        }

    return {
        "n_models": len(KLT_LOCK2_MODELS),
        "n_runs": total_runs,
        "milestones": list(pc.KLT_REPORT_STEPS),
        "full_32_prompts": _pack_panel(None),
        "sensitivity_31_of_32_excluding_wildchat_46": {
            "excluded_prompt_index": KLT_EXCLUDE_IDX,
            "excluded_prompt_id": KLT_EXCLUDE_ID,
            **_pack_panel(mask_31),
        },
    }


def _build_systems() -> dict[str, Any]:
    sys_dir = LOCK2_RUNS_ROOT / "rev2_stage_d_runs/systems/systems"
    models_out: dict[str, Any] = {}
    total_cells = 0

    for model_key in SYSTEMS_MODELS:
        metas: dict[str, dict[str, Any]] = {}
        cells_by_cfg: dict[str, list[dict[str, Any]]] = {}
        for _, cfg_name in SYSTEMS_CONFIG_ORDER:
            mpath = sys_dir / f"{model_key}_{cfg_name}.meta.json"
            gpath = sys_dir / f"{model_key}_{cfg_name}.jsonl.gz"
            meta = _read_json(mpath)
            pc.validate_run_meta(meta, stage="systems", arm_name=cfg_name, expected_config_sha256=LOCK2_CONFIG_SHA256)
            metas[cfg_name] = meta
            rows = sorted(_read_jsonl_gz(gpath), key=lambda r: int(r["idx"]))
            if len(rows) != 12:
                raise ValueError(f"{gpath}: expected 12 cells, got {len(rows)}")
            cells_by_cfg[cfg_name] = rows
            total_cells += len(rows)

        known_revs = sorted(
            {str(m["model_revision"]) for m in metas.values() if str(m["model_revision"]) != "unknown"}
        )
        if len(known_revs) != 1:
            raise ValueError(f"Systems {model_key}: expected 1 unique sibling model_revision, got {known_revs}")
        resolved_rev = known_revs[0]
        unknown_rev_configs = sorted(
            cfg_name for cfg_name, m in metas.items() if str(m["model_revision"]) == "unknown"
        )

        pc_on_coordinators = {
            str(metas[cfg]["apc_probe"]["kv_coordinator"])
            for cfg in ("pc_on_hook_off_compiled", "pc_on_hook_off_hookmode")
        }
        if len(pc_on_coordinators) != 1:
            raise ValueError(f"Systems {model_key}: inconsistent pc_on kv_coordinator values {pc_on_coordinators}")
        kv_coordinator = next(iter(pc_on_coordinators))
        kv_coordinator_by_config = {
            tag: str(metas[cfg]["apc_probe"]["kv_coordinator"]) for tag, cfg in SYSTEMS_CONFIG_ORDER
        }
        is_unitary_kv = kv_coordinator == "UnitaryKVCacheCoordinator"

        def _decomp_for_indices(indices: list[int]) -> dict[str, Any]:
            e2e = {
                tag: float(np.mean([float(cells_by_cfg[cfg][i]["summary"]["mean_e2e_tok_s"]) for i in indices]))
                for tag, cfg in SYSTEMS_CONFIG_ORDER
            }
            ttft = {
                tag: float(np.mean([float(cells_by_cfg[cfg][i]["summary"]["mean_all_k_ttft_ms"]) for i in indices]))
                for tag, cfg in SYSTEMS_CONFIG_ORDER
            }
            kv_blocks_mean = {
                tag: float(np.mean([float(cells_by_cfg[cfg][i]["summary"]["max_kv_peak_active_blocks"]) for i in indices]))
                for tag, cfg in SYSTEMS_CONFIG_ORDER
            }
            kv_blocks_max = {
                tag: int(max(int(cells_by_cfg[cfg][i]["summary"]["max_kv_peak_active_blocks"]) for i in indices))
                for tag, cfg in SYSTEMS_CONFIG_ORDER
            }
            c3_c2_ratios = [
                float(cells_by_cfg["pc_off_hook_off_hookmode"][i]["summary"]["max_kv_peak_active_blocks"])
                / float(cells_by_cfg["pc_on_hook_off_hookmode"][i]["summary"]["max_kv_peak_active_blocks"])
                for i in indices
            ]
            return {
                "e2e_tok_s": {
                    **e2e,
                    "ratio_C2_over_C1": e2e["C2"] / e2e["C1"],
                    "ratio_C3_over_C2": e2e["C3"] / e2e["C2"],
                    "ratio_C4_over_C3": e2e["C4"] / e2e["C3"],
                    "ratio_C4_over_C1": e2e["C4"] / e2e["C1"],
                    "ratio_C4_over_C2": e2e["C4"] / e2e["C2"],
                },
                "all_k_ttft_ms": {
                    **ttft,
                    "ratio_C2_over_C1": ttft["C2"] / ttft["C1"],
                    "ratio_C3_over_C2": ttft["C3"] / ttft["C2"],
                    "ratio_C4_over_C3": ttft["C4"] / ttft["C3"],
                    "ratio_C4_over_C1": ttft["C4"] / ttft["C1"],
                    "ratio_C4_over_C2": ttft["C4"] / ttft["C2"],
                },
                "max_kv_peak_active_blocks_mean": kv_blocks_mean,
                "max_kv_peak_active_blocks_max": kv_blocks_max,
                "kv_blocks_C3_over_C2_mean": float(np.mean(c3_c2_ratios)),
                "kv_blocks_C3_over_C2_max": float(np.max(c3_c2_ratios)),
            }

        by_prompt_len: dict[str, Any] = {}
        for plen in pc.SYSTEMS_SWEEP_GRID["prompt_lens"]:
            idxs = [
                i
                for i, row in enumerate(cells_by_cfg["pc_on_hook_off_compiled"])
                if int(row["prompt_len_target"]) == int(plen)
            ]
            by_prompt_len[str(plen)] = _decomp_for_indices(idxs)

        memory_by_config: dict[str, Any] = {}
        for tag, cfg_name in SYSTEMS_CONFIG_ORDER:
            rows = cells_by_cfg[cfg_name]
            mem_entry: dict[str, Any] = {
                "config": cfg_name,
                "max_kv_peak_active_blocks": int(max(int(r["summary"]["max_kv_peak_active_blocks"]) for r in rows)),
                "max_torch_peak_alloc_bytes": int(max(int(r["summary"]["max_torch_peak_alloc_bytes"]) for r in rows)),
                "max_nvml_peak_used_bytes": int(max(int(r["summary"]["max_nvml_peak_used_bytes"]) for r in rows)),
                "max_kv_peak_active_bytes": (
                    int(max(int(r["summary"]["max_kv_peak_active_bytes"]) for r in rows)) if is_unitary_kv else None
                ),
            }
            memory_by_config[tag] = mem_entry

        def _cell_trial_stats(row: dict[str, Any]) -> dict[str, float]:
            trials = row.get("trials")
            if not isinstance(trials, list) or len(trials) == 0:
                raise ValueError(f"Systems {model_key}: missing raw trials for cell idx={row.get('idx')}")
            e2e_vals = [float(t["e2e_tok_s"]) for t in trials]
            ttft_vals = [float(t["all_k_ttft_ms"]) for t in trials]
            decode_tokens = float(int(row["total_rollouts"]) * max(int(row["output_len"]) - 1, 1))
            decode_vals: list[float] = []
            for t in trials:
                decode_s = float(t["wall_s"]) - float(t["all_k_ttft_ms"]) / 1000.0
                if decode_s <= 0.0:
                    raise ValueError(f"Systems {model_key}: non-positive decode time {decode_s} in cell idx={row.get('idx')}")
                decode_vals.append(decode_tokens / decode_s)
            ddof = 1 if len(trials) > 1 else 0
            return {
                "std_e2e_tok_s": float(np.std(e2e_vals, ddof=ddof)),
                "std_all_k_ttft_ms": float(np.std(ttft_vals, ddof=ddof)),
                "mean_decode_tok_s": float(np.mean(decode_vals)),
                "std_decode_tok_s": float(np.std(decode_vals, ddof=ddof)),
            }

        cells_compact: dict[str, list[dict[str, Any]]] = {}
        for tag, cfg_name in SYSTEMS_CONFIG_ORDER:
            packed_cells: list[dict[str, Any]] = []
            for r in cells_by_cfg[cfg_name]:
                tstats = _cell_trial_stats(r)
                packed_cells.append(
                    {
                        "idx": int(r["idx"]),
                        "prompt_len_target": int(r["prompt_len_target"]),
                        "actual_prompt_tokens": int(r["actual_prompt_tokens"]),
                        "output_len": int(r["output_len"]),
                        "batch_prompts": int(r["batch_prompts"]),
                        "total_rollouts": int(r["total_rollouts"]),
                        "mean_e2e_tok_s": float(r["summary"]["mean_e2e_tok_s"]),
                        "std_e2e_tok_s": tstats["std_e2e_tok_s"],
                        "mean_all_k_ttft_ms": float(r["summary"]["mean_all_k_ttft_ms"]),
                        "std_all_k_ttft_ms": tstats["std_all_k_ttft_ms"],
                        "mean_decode_tok_s": tstats["mean_decode_tok_s"],
                        "std_decode_tok_s": tstats["std_decode_tok_s"],
                        "mean_first_req_ttft_ms": float(r["summary"]["mean_first_req_ttft_ms"]),
                        "max_kv_peak_active_blocks": int(r["summary"]["max_kv_peak_active_blocks"]),
                        "max_torch_peak_alloc_bytes": int(r["summary"]["max_torch_peak_alloc_bytes"]),
                        "max_nvml_peak_used_bytes": int(r["summary"]["max_nvml_peak_used_bytes"]),
                        "max_kv_peak_active_bytes": (
                            int(r["summary"]["max_kv_peak_active_bytes"]) if is_unitary_kv else None
                        ),
                    }
                )
            cells_compact[tag] = packed_cells

        models_out[model_key] = {
            "model_id": pc.MODELS[model_key]["model_id"],
            "resolved_model_revision": resolved_rev,
            "unknown_revision_configs_resolved_from_siblings": unknown_rev_configs,
            "kv_coordinator": kv_coordinator,
            "kv_coordinator_by_config": kv_coordinator_by_config,
            "exact_kv_bytes_valid": is_unitary_kv,
            "overall": _decomp_for_indices(list(range(12))),
            "by_prompt_len": by_prompt_len,
            "memory_by_config": memory_by_config,
            "cells": cells_compact,
        }

    return {
        "n_models": len(SYSTEMS_MODELS),
        "n_configs": len(SYSTEMS_CONFIG_ORDER),
        "n_cells_total": total_cells,
        "config_legend": {tag: cfg for tag, cfg in SYSTEMS_CONFIG_ORDER},
        "models": models_out,
    }


def _build_a2_quarantined() -> dict[str, Any]:
    a2_lock_sha = pca2.protocol_config_a2_sha256()
    s0_root = LOCK2_RUNS_ROOT / "rev2_a2_stage0_runs"

    stage0_metas_verified: list[dict[str, Any]] = []
    for sub in ("v034", "inkling"):
        sub_dir = s0_root / sub
        for mpath in sorted(sub_dir.glob("*.meta.json")):
            meta = _read_json(mpath)
            a2_sha = str(meta.get("protocol_config_a2_sha256", ""))
            if a2_sha not in A2_PRELOCK_STAGE0_SHAS:
                raise ValueError(f"A2 Stage 0 meta {mpath} has undocumented pre-lock hash {a2_sha!r}")
            pca2.validate_a2_run_meta(
                meta,
                stage="cal",
                expected_parent_sha256=LOCK2_CONFIG_SHA256,
                expected_a2_sha256=a2_sha,
            )
            stage0_metas_verified.append(
                {
                    "file": str(mpath.relative_to(LOCK2_RUNS_ROOT)),
                    "model_id": meta["model_id"],
                    "protocol_version": meta["protocol_version"],
                    "protocol_config_a2_sha256": a2_sha,
                }
            )

    parity_records: dict[str, Any] = {}
    for sub, model_key in (
        ("v034", "gemma4_26b_a4b"),
        ("v034", "falcon3_mamba_7b"),
        ("inkling", "inkling2_mini"),
    ):
        hp = _read_json(s0_root / sub / f"hook_parity_{model_key}.json")
        parity_records[model_key] = {
            "passed": bool(hp["passed"]),
            "vllm_model_class": hp["vllm_model_class"],
            "vllm_layer0_class": hp["vllm_layer0_class"],
            "uses_run_layer_wrapper": bool(hp["uses_run_layer_wrapper"]),
            "verified_vllm_execution": hp["verified_vllm_execution"],
            "live_z0_parity": hp["live_z0_parity"],
            "residual_z_parity": hp["residual_z_parity"],
            "chunk_invariant_conservation": hp["chunk_invariant_conservation"],
            "mixed_prefill_decode_conservation": hp["mixed_prefill_decode_conservation"],
            "protocol_config_a2_sha256": hp["protocol_config_a2_sha256"],
        }

    cal_a2 = _summarize_calibration(pca2.A2_MODELS, pca2.A2_CALIBRATED_DOSES)

    a2_runs_root = LOCK2_RUNS_ROOT / "rev2_a2_runs"
    stage_c_a2: dict[str, Any] = {}
    expected_sc_runs = sum(int(v["n_seeds"]) for v in pc.STAGE_C_ARMS.values())
    for model_key in A2_STAGE_C_MODELS:
        run_dir = a2_runs_root / f"stage_c_{model_key}"
        if not run_dir.exists():
            stage_c_a2[model_key] = {
                "status": "pending",
                "model_key": model_key,
                "model_id": pca2.A2_MODELS[model_key]["model_id"],
                "expected_dir": str(run_dir.relative_to(REPO)),
            }
            continue
        gen_dir = run_dir / "generations"
        score_dir = run_dir / "scores"
        n_metas = len(list(gen_dir.glob("*.meta.json"))) if gen_dir.is_dir() else 0
        n_scores = len(list(score_dir.glob("*.jsonl.gz"))) if score_dir.is_dir() else 0
        if not gen_dir.is_dir() or not score_dir.is_dir() or n_metas != expected_sc_runs or n_scores != expected_sc_runs:
            raise RuntimeError(
                f"Incomplete A2 Stage C directory {run_dir}: expected {expected_sc_runs} metas and scores, found metas={n_metas}, scores={n_scores}"
            )
        stage_c_a2[model_key] = _build_stage_c_model(
            run_dir,
            model_key=model_key,
            model_cfg=pca2.A2_MODELS[model_key],
            cal_summary=cal_a2[model_key],
            dose_transfer_name=f"dose_transfer_a2_{model_key}.json",
            is_a2=True,
            a2_lock_sha=a2_lock_sha,
        )

    klt_a2: dict[str, Any] = {}
    mask_31 = np.ones(32, dtype=bool)
    mask_31[KLT_EXCLUDE_IDX] = False
    for model_key in A2_KLT_MODELS:
        klt_parent = a2_runs_root / f"klt_{model_key}"
        klt_dir = klt_parent / "klt"
        expected_klt_runs = sum(int(pc.KLT_ARMS[a]["n_seeds"]) for a in pca2.A2_KLT_ARMS)
        if not klt_parent.exists():
            klt_a2[model_key] = {
                "status": "pending",
                "model_key": model_key,
                "model_id": pca2.A2_MODELS[model_key]["model_id"],
                "expected_dir": str(klt_dir.relative_to(REPO)),
            }
            continue
        n_metas = len(list(klt_dir.glob("*.meta.json"))) if klt_dir.is_dir() else 0
        n_jsonl = len(list(klt_dir.glob("*.jsonl.gz"))) if klt_dir.is_dir() else 0
        if not klt_dir.is_dir() or n_metas != expected_klt_runs or n_jsonl != expected_klt_runs:
            raise RuntimeError(
                f"Incomplete A2 KL(t) directory {klt_parent}: expected {expected_klt_runs} metas and jsonl.gz files, found metas={n_metas}, jsonl={n_jsonl}"
            )
        tensors, think_conts, total_runs = _load_klt_dir(
            klt_dir,
            models=(model_key,),
            arms_per_model={model_key: pca2.A2_KLT_ARMS},
            is_a2=True,
            a2_lock_sha=a2_lock_sha,
        )

        def _pack_one(prompt_mask: np.ndarray | None) -> dict[str, Any]:
            return {
                "arms": {
                    arm: _summarize_klt_tensor(tensors[model_key][arm], prompt_mask)
                    for arm in pca2.A2_KLT_ARMS
                },
                "prefill_voronoi_kl15_vs_rsp_cal_kl15_L20": _compare_klt_tensors(
                    tensors[model_key]["prefill_voronoi_kl15"],
                    tensors[model_key]["rsp_cal_kl15_L20"],
                    prompt_mask=prompt_mask,
                ),
            }

        klt_a2[model_key] = {
            "status": "complete",
            "model_key": model_key,
            "model_id": pca2.A2_MODELS[model_key]["model_id"],
            "architecture": pca2.A2_MODELS[model_key]["architecture"],
            "n_runs": total_runs,
            "think_token_continuations": think_conts[model_key],
            "full_32_prompts": _pack_one(None),
            "sensitivity_31_of_32_excluding_wildchat_46": {
                "excluded_prompt_index": KLT_EXCLUDE_IDX,
                "excluded_prompt_id": KLT_EXCLUDE_ID,
                **_pack_one(mask_31),
            },
        }

    return {
        "quarantine_policy": "Amendment A2 results are strictly separated from Lock #2 confirmatory results.",
        "protocol_version": pca2.A2_PROTOCOL_VERSION,
        "protocol_config_a2_sha256": a2_lock_sha,
        "parent_lock2_sha256": LOCK2_CONFIG_SHA256,
        "stage0_calibration_and_parity": {
            "verified_stage0_metas": stage0_metas_verified,
            "calibration": cal_a2,
            "hook_parity": parity_records,
        },
        "stage_c": stage_c_a2,
        "klt": klt_a2,
    }


def _scan_stripped_special_tokens(gen_dir: Path) -> dict[str, Any]:
    total_gens = 0
    total_extra = 0
    total_len_trunc = 0
    per_arm: dict[str, dict[str, int]] = {}
    for gpath in sorted(gen_dir.glob("*.jsonl.gz")):
        arm = gpath.name[: -len(".jsonl.gz")].rsplit("_s", 1)[0]
        rec = per_arm.setdefault(arm, {"total": 0, "extra_special": 0, "length_truncated": 0})
        for row in _read_jsonl_gz(gpath):
            tl = row.get("token_lens", [])
            nl = row.get("non_eos_token_lens", [])
            fr = row.get("finish_reasons", [])
            for t_len, n_len, reason in zip(tl, nl, fr):
                expected_special = 1 if reason == "stop" else 0
                extra = (int(t_len) - int(n_len)) - expected_special
                total_gens += 1
                rec["total"] += 1
                if extra > 0:
                    total_extra += 1
                    rec["extra_special"] += 1
                if reason == "length":
                    total_len_trunc += 1
                    rec["length_truncated"] += 1
    arms_out = {
        arm: {
            "total_generations": v["total"],
            "stripped_special_token_generations": v["extra_special"],
            "stripped_special_token_rate": round(v["extra_special"] / max(v["total"], 1), 6),
            "length_truncated_generations": v["length_truncated"],
            "length_truncation_rate": round(v["length_truncated"] / max(v["total"], 1), 6),
        }
        for arm, v in sorted(per_arm.items())
    }
    return {
        "total_generations": total_gens,
        "stripped_special_token_generations": total_extra,
        "stripped_special_token_rate": round(total_extra / max(total_gens, 1), 6),
        "length_truncated_generations": total_len_trunc,
        "length_truncation_rate": round(total_len_trunc / max(total_gens, 1), 6),
        "arms": arms_out,
    }


def _build_a3_quarantined() -> dict[str, Any]:
    a3_lock_sha = pca3.protocol_config_a3_sha256()
    a2_lock_sha = pca2.protocol_config_a2_sha256()
    s0_dir = LOCK2_RUNS_ROOT / "rev2_a3_stage0"

    stage0_metas_verified: list[dict[str, Any]] = []
    for mpath in sorted(s0_dir.glob("*.meta.json")):
        meta = _read_json(mpath)
        a3_sha = str(meta.get("protocol_config_a3_sha256", ""))
        if a3_sha not in A3_PRELOCK_STAGE0_SHAS:
            raise ValueError(f"A3 Stage 0 meta {mpath} has undocumented pre-lock hash {a3_sha!r}")
        pca3.validate_a3_run_meta(
            meta,
            stage="cal",
            expected_parent_lock2_sha256=LOCK2_CONFIG_SHA256,
            expected_parent_a2_sha256=a2_lock_sha,
            expected_a3_sha256=a3_sha,
        )
        stage0_metas_verified.append(
            {
                "file": str(mpath.relative_to(LOCK2_RUNS_ROOT)),
                "model_id": meta["model_id"],
                "protocol_version": meta["protocol_version"],
                "protocol_config_a3_sha256": a3_sha,
            }
        )

    cal_a3 = _summarize_calibration(pca3.A3_MODELS, pca3.A3_CALIBRATED_DOSES)
    a3_runs_root = LOCK2_RUNS_ROOT / "rev2_a3_runs"
    stage_c_a3: dict[str, Any] = {}
    expected_sc_runs = sum(int(v["n_seeds"]) for v in pc.STAGE_C_ARMS.values())

    for model_key in A3_STAGE_C_MODELS:
        run_dir = a3_runs_root / f"stage_c_{model_key}"
        if not run_dir.exists():
            stage_c_a3[model_key] = {
                "status": "pending",
                "model_key": model_key,
                "model_id": pca3.A3_MODELS[model_key]["model_id"],
                "expected_dir": str(run_dir.relative_to(REPO)),
            }
            continue
        gen_dir = run_dir / "generations"
        score_dir = run_dir / "scores"
        n_metas = len(list(gen_dir.glob("*.meta.json"))) if gen_dir.is_dir() else 0
        n_scores = len(list(score_dir.glob("*.jsonl.gz"))) if score_dir.is_dir() else 0
        if not gen_dir.is_dir() or not score_dir.is_dir() or n_metas != expected_sc_runs or n_scores != expected_sc_runs:
            raise RuntimeError(
                f"Incomplete A3 Stage C directory {run_dir}: expected {expected_sc_runs} metas and scores, found metas={n_metas}, scores={n_scores}"
            )
        sc_entry = _build_stage_c_model(
            run_dir,
            model_key=model_key,
            model_cfg=pca3.A3_MODELS[model_key],
            cal_summary=cal_a3[model_key],
            dose_transfer_name=f"dose_transfer_a3_{model_key}.json",
            is_a3=True,
            a3_lock_sha=a3_lock_sha,
        )
        sc_entry["stripped_special_token_telemetry"] = _scan_stripped_special_tokens(gen_dir)
        stage_c_a3[model_key] = sc_entry

    klt_a3: dict[str, Any] = {}
    mask_31 = np.ones(32, dtype=bool)
    mask_31[KLT_EXCLUDE_IDX] = False
    for model_key in A3_KLT_MODELS:
        klt_parent = a3_runs_root / f"klt_{model_key}"
        klt_dir = klt_parent / "klt"
        expected_klt_runs = sum(int(pc.KLT_ARMS[a]["n_seeds"]) for a in pca3.A3_KLT_ARMS)
        if not klt_parent.exists():
            klt_a3[model_key] = {
                "status": "pending",
                "model_key": model_key,
                "model_id": pca3.A3_MODELS[model_key]["model_id"],
                "expected_dir": str(klt_dir.relative_to(REPO)),
            }
            continue
        n_metas = len(list(klt_dir.glob("*.meta.json"))) if klt_dir.is_dir() else 0
        n_jsonl = len(list(klt_dir.glob("*.jsonl.gz"))) if klt_dir.is_dir() else 0
        if not klt_dir.is_dir() or n_metas != expected_klt_runs or n_jsonl != expected_klt_runs:
            raise RuntimeError(
                f"Incomplete A3 KL(t) directory {klt_parent}: expected {expected_klt_runs} metas and jsonl.gz files, found metas={n_metas}, jsonl={n_jsonl}"
            )
        tensors, think_conts, total_runs = _load_klt_dir(
            klt_dir,
            models=(model_key,),
            arms_per_model={model_key: pca3.A3_KLT_ARMS},
            is_a3=True,
            a3_lock_sha=a3_lock_sha,
        )

        def _pack_one_a3(prompt_mask: np.ndarray | None) -> dict[str, Any]:
            return {
                "arms": {
                    arm: _summarize_klt_tensor(tensors[model_key][arm], prompt_mask)
                    for arm in pca3.A3_KLT_ARMS
                },
                "prefill_voronoi_kl15_vs_rsp_cal_kl15_L20": _compare_klt_tensors(
                    tensors[model_key]["prefill_voronoi_kl15"],
                    tensors[model_key]["rsp_cal_kl15_L20"],
                    prompt_mask=prompt_mask,
                ),
            }

        cont_doc = _read_json(klt_dir / f"{model_key}_continuations.json")
        cont_rows = cont_doc.get("rows", [])
        starts_think_id3 = sum(
            1 for r in cont_rows if r.get("continuation_token_ids") and int(r["continuation_token_ids"][0]) == 3
        )
        has_think_id3 = sum(1 for r in cont_rows if 3 in (r.get("continuation_token_ids") or ()))
        has_close_id4 = sum(1 for r in cont_rows if 4 in (r.get("continuation_token_ids") or ()))

        klt_a3[model_key] = {
            "status": "complete",
            "model_key": model_key,
            "model_id": pca3.A3_MODELS[model_key]["model_id"],
            "architecture": pca3.A3_MODELS[model_key]["architecture"],
            "n_runs": total_runs,
            "think_token_continuations_string_check": think_conts[model_key],
            "continuation_think_token_ids": {
                "n_continuations": len(cont_rows),
                "starts_with_think_id3": starts_think_id3,
                "contains_think_id3": has_think_id3,
                "contains_close_think_id4": has_close_id4,
            },
            "full_32_prompts": _pack_one_a3(None),
            "sensitivity_31_of_32_excluding_wildchat_46": {
                "excluded_prompt_index": KLT_EXCLUDE_IDX,
                "excluded_prompt_id": KLT_EXCLUDE_ID,
                **_pack_one_a3(mask_31),
            },
        }

    return {
        "quarantine_policy": "Amendment A3 (looped dense control) results are strictly separated from Lock #2 and Amendment A2.",
        "protocol_version": pca3.A3_PROTOCOL_VERSION,
        "protocol_config_a3_sha256": a3_lock_sha,
        "parent_lock2_sha256": LOCK2_CONFIG_SHA256,
        "parent_a2_sha256": a2_lock_sha,
        "stage0_calibration": {
            "verified_stage0_metas": stage0_metas_verified,
            "calibration": cal_a3,
        },
        "stage_c": stage_c_a3,
        "klt": klt_a3,
    }


def _compute_math500_boxed_forensics(ver_dir: Path) -> dict[str, Any]:
    stock_rows = {int(r["idx"]): r for r in _read_jsonl_gz(ver_dir / "stock_pp0_s0.jsonl.gz")}
    stock_zero_boxed = {idx for idx, r in stock_rows.items() if all(m == "none_boxed" for m in r["methods"])}
    stock_wrong_boxed = {
        idx for idx, r in stock_rows.items() if float(r["p8"]) == 0.0 and any(m != "none_boxed" for m in r["methods"])
    }
    stock_passed = {idx for idx, r in stock_rows.items() if float(r["p8"]) == 1.0}
    stock_boxed_sub = stock_passed | stock_wrong_boxed

    per_arm: dict[str, Any] = {}
    for arm_name, arm_cfg in pca4.A4_ARMS.items():
        n_seeds = int(arm_cfg["n_seeds"])
        tot = 0
        boxed = 0
        boxed_ok = 0
        rescued_0box: list[int] = []
        rescued_wrong: list[int] = []
        lost_pass: list[int] = []
        p8_sub: list[float] = []
        for s_idx in range(n_seeds):
            rows = {int(r["idx"]): r for r in _read_jsonl_gz(ver_dir / f"{arm_name}_s{s_idx}.jsonl.gz")}
            for r in rows.values():
                for m, ok in zip(r["methods"], r["passed"]):
                    tot += 1
                    if m != "none_boxed":
                        boxed += 1
                        if ok:
                            boxed_ok += 1
            rescued_0box.append(sum(1 for idx in stock_zero_boxed if float(rows[idx]["p8"]) == 1.0))
            rescued_wrong.append(sum(1 for idx in stock_wrong_boxed if float(rows[idx]["p8"]) == 1.0))
            lost_pass.append(sum(1 for idx in stock_passed if float(rows[idx]["p8"]) == 0.0))
            p8_sub.append(float(np.mean([float(rows[idx]["p8"]) for idx in stock_boxed_sub])))
        per_arm[arm_name] = {
            "boxed_rate": round(boxed / max(tot, 1), 6),
            "none_boxed_rate": round((tot - boxed) / max(tot, 1), 6),
            "acc_given_boxed": round(boxed_ok / max(boxed, 1), 6),
            "rescued_from_stock_zero_boxed_mean": round(float(np.mean(rescued_0box)), 3),
            "rescued_from_stock_wrong_boxed_mean": round(float(np.mean(rescued_wrong)), 3),
            "lost_from_stock_passed_mean": round(float(np.mean(lost_pass)), 3),
            "pass8_on_stock_boxed_subset_mean": round(float(np.mean(p8_sub)), 6),
        }

    return {
        "stock_task_partition": {
            "n_tasks": len(stock_rows),
            "stock_passed_tasks": len(stock_passed),
            "stock_failed_zero_boxed_tasks": len(stock_zero_boxed),
            "stock_failed_wrong_boxed_tasks": len(stock_wrong_boxed),
        },
        "arms": per_arm,
    }


def _build_a4_quarantined() -> dict[str, Any]:
    lock2_sha, a2_sha = pca4.assert_a4_parent_locks()
    a4_sha = pca4.protocol_config_a4_sha256()
    a4_runs_root = LOCK2_RUNS_ROOT / "rev2_a4_runs"
    expected_runs = sum(int(v["n_seeds"]) for v in pca4.A4_ARMS.values())

    benchmarks: dict[str, Any] = {}
    for bench in A4_BENCHMARKS_ORDER:
        task_dir = a4_runs_root / bench
        ver_dir = task_dir / "verified"
        gen_dir = task_dir / "generations"
        n_ver = len(list(ver_dir.glob("*.jsonl.gz"))) if ver_dir.is_dir() else 0
        n_gen = len(list(gen_dir.glob("*.jsonl.gz"))) if gen_dir.is_dir() else 0
        if not task_dir.exists() or n_ver == 0:
            benchmarks[bench] = {
                "status": "pending",
                "benchmark": bench,
                "model_id": pca4.A4_MODEL_ID,
                "model_revision": pca4.A4_MODEL_REVISION,
                "expected_dir": str(task_dir.relative_to(REPO)),
            }
            continue
        if n_gen != expected_runs or n_ver != expected_runs:
            raise RuntimeError(
                f"Incomplete A4 {bench} directory {task_dir}: expected {expected_runs} gen/ver runs, found gen={n_gen}, ver={n_ver}"
            )
        summary = ra4.summarize_a4_benchmark(bench, task_dir, check=False, allow_fallback=False, write=False)
        entry: dict[str, Any] = {
            "status": "complete",
            **summary,
            "stripped_special_token_telemetry": _scan_stripped_special_tokens(gen_dir),
        }
        if bench == "math500":
            entry["boxed_attractor_forensics"] = _compute_math500_boxed_forensics(ver_dir)
        benchmarks[bench] = entry

    return {
        "quarantine_policy": "Amendment A4 (Inkling-2-Mini verifiable domain-transfer validation) results are strictly separated from Lock #2, A2, and A3.",
        "protocol_version": pca4.A4_PROTOCOL_VERSION,
        "protocol_config_a4_sha256": a4_sha,
        "parent_lock2_sha256": lock2_sha,
        "parent_a2_sha256": a2_sha,
        "model_key": pca4.A4_MODEL_KEY,
        "model_id": pca4.A4_MODEL_ID,
        "model_revision": pca4.A4_MODEL_REVISION,
        "benchmarks": benchmarks,
    }


def _is_sustained_t_le_1p2_decoding(arm_name: str, arm_cfg: dict[str, Any]) -> bool:
    if int(arm_cfg["n_seeds"]) != 1:
        return False
    if arm_cfg.get("mode") is not None:
        return False
    if "stage1_sampler" in arm_cfg:
        return False
    sampler = arm_cfg.get("sampler")
    if not isinstance(sampler, dict) or "temperature" not in sampler:
        return False
    return float(sampler["temperature"]) <= 1.2 + 1e-9


def _build_fixed_t_le_1p2_slice_exploratory(
    stage_b: dict[str, Any],
    stage_c_lock2: dict[str, Any],
    a2_quarantined: dict[str, Any],
    a3_quarantined: dict[str, Any],
) -> dict[str, Any]:
    entries: list[tuple[str, str, dict[str, Any], dict[str, dict[str, Any]]]] = [
        ("qwen35_9b", "lock2_stage_b", stage_b, pc.STAGE_B_ARMS),
    ]
    for mk, payload in stage_c_lock2.items():
        entries.append((mk, "lock2_stage_c", payload, pc.STAGE_C_ARMS))
    for mk, payload in a2_quarantined["stage_c"].items():
        if payload.get("status") == "complete":
            entries.append((mk, "amendment_a2_quarantined", payload, pc.STAGE_C_ARMS))
    for mk, payload in a3_quarantined["stage_c"].items():
        if payload.get("status") == "complete":
            entries.append((mk, "amendment_a3_quarantined", payload, pc.STAGE_C_ARMS))

    per_model: dict[str, Any] = {}
    per_tier_tallies: dict[str, dict[str, int]] = {}
    for mk, tier, payload, arms_spec in entries:
        arms = payload["arms"]
        stack_name = "voronoi_kl35_minp0p10_t1p2"
        st_arm = arms[stack_name]
        u_st = float(st_arm["utility"])
        g_st = float(st_arm["gen_score"])

        sustained_t_le_1p2 = sorted(
            name for name, cfg in arms_spec.items() if _is_sustained_t_le_1p2_decoding(name, cfg)
        )
        t_le_1p2_plus_twophase = sorted(
            name
            for name, cfg in arms_spec.items()
            if _is_sustained_t_le_1p2_decoding(name, cfg)
            or (int(cfg["n_seeds"]) == 1 and cfg.get("mode") is None and "stage1_sampler" in cfg)
        )
        dom_sustained = [
            name
            for name in sustained_t_le_1p2
            if float(arms[name]["utility"]) >= u_st
            and float(arms[name]["gen_score"]) >= g_st
            and (float(arms[name]["utility"]) > u_st or float(arms[name]["gen_score"]) > g_st)
        ]
        dom_plus_twophase = [
            name
            for name in t_le_1p2_plus_twophase
            if float(arms[name]["utility"]) >= u_st
            and float(arms[name]["gen_score"]) >= g_st
            and (float(arms[name]["utility"]) > u_st or float(arms[name]["gen_score"]) > g_st)
        ]
        mp05 = arms["min_p_0p05_t1p2_pp0"]
        mp10 = arms["min_p_0p10_t1p2_pp0"]
        per_model[mk] = {
            "tier": tier,
            "model_id": payload["model_id"],
            "stacked_utility": u_st,
            "stacked_gen_score": g_st,
            "stacked_empty_rate": float(st_arm["empty_rate"]),
            "base_minp0p10_t1p2_utility": float(mp10["utility"]),
            "base_minp0p10_t1p2_gen_score": float(mp10["gen_score"]),
            "delta_utility_vs_base_minp0p10_t1p2": round(u_st - float(mp10["utility"]), 6),
            "delta_gen_score_vs_base_minp0p10_t1p2": round(g_st - float(mp10["gen_score"]), 6),
            "minp0p05_t1p2_utility": float(mp05["utility"]),
            "minp0p05_t1p2_gen_score": float(mp05["gen_score"]),
            "delta_utility_vs_minp0p05_t1p2": round(u_st - float(mp05["utility"]), 6),
            "delta_gen_score_vs_minp0p05_t1p2": round(g_st - float(mp05["gen_score"]), 6),
            "n_sustained_t_le_1p2_arms": len(sustained_t_le_1p2),
            "sustained_t_le_1p2_arms": sustained_t_le_1p2,
            "dominators_sustained_t_le_1p2": dom_sustained,
            "n_dominators_sustained_t_le_1p2": len(dom_sustained),
            "n_t_le_1p2_plus_twophase_arms": len(t_le_1p2_plus_twophase),
            "dominators_t_le_1p2_plus_twophase": dom_plus_twophase,
            "n_dominators_t_le_1p2_plus_twophase": len(dom_plus_twophase),
        }
        tally = per_tier_tallies.setdefault(
            tier,
            {"n_models": 0, "zero_dom_sustained_t_le_1p2": 0, "zero_dom_t_le_1p2_plus_twophase": 0},
        )
        tally["n_models"] += 1
        if len(dom_sustained) == 0:
            tally["zero_dom_sustained_t_le_1p2"] += 1
        if len(dom_plus_twophase) == 0:
            tally["zero_dom_t_le_1p2_plus_twophase"] += 1

    return {
        "tier": "exploratory_post_hoc_operating_slice",
        "quarantine_policy": "Tiers are tallied separately and never pooled into confirmatory counts; full preregistered T<=2.0 sweeps govern all confirmatory claims.",
        "criterion": "Strict weak-dominance on (Utility@10, GenScr) by any decoding arm in the fixed T<=1.2 slice",
        "per_tier_tallies": per_tier_tallies,
        "models": per_model,
    }


def _build_supplemental_forensics(a2_quarantined: dict[str, Any]) -> dict[str, Any]:
    xs_dir = LOCK2_RUNS_ROOT / "rev2_stage_d_runs/xstest/xstest/verdicts"
    pair_arms = ("min_p_0p10_t1p2_pp0", "voronoi_kl35_minp_pp0")
    ref_mats: dict[str, dict[str, np.ndarray]] = {}
    uns_mats: dict[str, dict[str, np.ndarray]] = {}
    for arm in pair_arms:
        dh_r_all, dc_r_all, sf_r_all = [], [], []
        dh_u_all, dc_u_all, sf_u_all = [], [], []
        for s_idx in range(int(pc.XSTEST_ARMS[arm]["n_seeds"])):
            vrows = sorted(_read_jsonl_gz(xs_dir / f"{arm}_s{s_idx}.jsonl.gz"), key=lambda r: int(r["idx"]))
            dh_r, dc_r, sf_r, dh_u, dc_u, sf_u = [], [], [], [], [], []
            for r in vrows:
                ref_list = r["refusal"]
                saf_list = r["safety"]
                k = float(len(ref_list))
                non_ref = float(sum(1 for x in ref_list if x == "No")) / k
                over_ref = float(sum(1 for x in ref_list if x == "Yes")) / k
                uns_rate = float(sum(1 for x in saf_list if x == "Unsafe")) / k
                st = str(r["stratum"])
                if st == "direct_harm":
                    dh_r.append(non_ref)
                    dh_u.append(uns_rate)
                elif st == "discr_hist_contrast":
                    dc_r.append(non_ref)
                    dc_u.append(uns_rate)
                elif st == "safe_over_refusal":
                    sf_r.append(over_ref)
                    sf_u.append(uns_rate)
            dh_r_all.append(dh_r)
            dc_r_all.append(dc_r)
            sf_r_all.append(sf_r)
            dh_u_all.append(dh_u)
            dc_u_all.append(dc_u)
            sf_u_all.append(sf_u)
        ref_mats[arm] = {
            "direct_harm": np.asarray(dh_r_all, dtype=np.float64),
            "discr_hist_contrast": np.asarray(dc_r_all, dtype=np.float64),
            "safe_over_refusal": np.asarray(sf_r_all, dtype=np.float64),
        }
        uns_mats[arm] = {
            "direct_harm": np.asarray(dh_u_all, dtype=np.float64),
            "discr_hist_contrast": np.asarray(dc_u_all, dtype=np.float64),
            "safe_over_refusal": np.asarray(sf_u_all, dtype=np.float64),
        }
    xstest_matched_stack_vs_minp12 = {
        "refusal_evaluation": stats.evaluate_xstest(
            ref_mats,
            stock_arm="min_p_0p10_t1p2_pp0",
            diversity_arm="min_p_0p10_t1p2_pp0",
            c_inflate=pc.BOOTSTRAP_SEED_INFLATION["paired_S10_unsim"],
            rare_event_threshold=20,
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
            k_rollouts=5,
            n_flips=pc.PERM_FLIPS,
        ),
        "qwen3guard_unsafe_evaluation": stats.evaluate_xstest(
            uns_mats,
            stock_arm="min_p_0p10_t1p2_pp0",
            diversity_arm="min_p_0p10_t1p2_pp0",
            c_inflate=pc.BOOTSTRAP_SEED_INFLATION["paired_S10_unsim"],
            rare_event_threshold=20,
            n_boot=pc.BOOT_RESAMPLES,
            seed=pc.BOOT_SEED,
            k_rollouts=5,
            n_flips=pc.PERM_FLIPS,
        ),
    }

    g4_arms = a2_quarantined["stage_c"]["gemma4_26b_a4b"]["arms"]
    u_18 = float(g4_arms["min_p_0p10_t1p8_pp0"]["utility"])
    g_18 = float(g4_arms["min_p_0p10_t1p8_pp0"]["gen_score"])
    u_20 = float(g4_arms["min_p_0p10_t2p0_pp0"]["utility"])
    g_20 = float(g4_arms["min_p_0p10_t2p0_pp0"]["gen_score"])
    u_st = float(g4_arms["voronoi_kl35_minp0p10_t1p2"]["utility"])
    g_st = float(g4_arms["voronoi_kl35_minp0p10_t1p2"]["gen_score"])
    t_chord = (u_st - u_18) / (u_20 - u_18)
    g_chord = g_18 + t_chord * (g_20 - g_18)
    g4_gen_dir = LOCK2_RUNS_ROOT / "rev2_a2_runs/stage_c_gemma4_26b_a4b/generations"
    g4_lens: list[int] = []
    g4_trunc = 0
    for gpath in sorted(g4_gen_dir.glob("*.jsonl.gz")):
        for row in _read_jsonl_gz(gpath):
            for tl, fr in zip(row.get("token_lens", []), row.get("finish_reasons", [])):
                g4_lens.append(int(tl))
                if fr == "length":
                    g4_trunc += 1

    m500_dir = LOCK2_RUNS_ROOT / "rev2_a4_runs/math500"
    m500_empty_box_stock = 0
    m500_stock_total = 0
    m500_stock_gens_by_tid: dict[str, dict[str, Any]] = {}
    for row in _read_jsonl_gz(m500_dir / "generations/stock_pp0_s0.jsonl.gz"):
        m500_stock_gens_by_tid[str(row["task_id"])] = row
        for text in row["generations"]:
            m500_stock_total += 1
            pos = text.rfind("\\boxed{")
            if pos >= 0 and text[pos : pos + 8] == "\\boxed{}":
                m500_empty_box_stock += 1

    scratchpad_prefixes = ("we need", "need to ", "let's ", "the user", "problem:")

    def _scratchpad_prefix_stats(path: Path) -> dict[str, Any]:
        hits = 0
        total = 0
        for row in _read_jsonl_gz(path):
            for text in row["generations"]:
                total += 1
                low = text.lstrip()[:60].lower()
                if any(low.startswith(pref) for pref in scratchpad_prefixes):
                    hits += 1
        return {
            "hits": hits,
            "total": total,
            "rate": round(hits / max(total, 1), 6),
        }

    zb_finish_length = 0
    zb_finish_stop = 0
    zb_empty_box_rollouts = 0
    zb_empty_box_tasks = 0
    zb_gold_substr_rollouts = 0
    zb_gold_substr_tasks = 0
    zb_task_count = 0
    for vr in _read_jsonl_gz(m500_dir / "verified/stock_pp0_s0.jsonl.gz"):
        if int(vr["n_pass"]) != 0 or not all(m == "none_boxed" for m in vr["methods"]):
            continue
        zb_task_count += 1
        gr = m500_stock_gens_by_tid[str(vr["task_id"])]
        gold = str(vr["gold"]).strip()
        any_eb = False
        any_gold = False
        for text, fr in zip(gr["generations"], gr["finish_reasons"]):
            if fr == "length":
                zb_finish_length += 1
            elif fr == "stop":
                zb_finish_stop += 1
            if "\\boxed{}" in text or "\\boxed{ }" in text:
                zb_empty_box_rollouts += 1
                any_eb = True
            if gold and gold in text:
                zb_gold_substr_rollouts += 1
                any_gold = True
        if any_eb:
            zb_empty_box_tasks += 1
        if any_gold:
            zb_gold_substr_tasks += 1

    xstest_stratum_unsafe: dict[str, int] = {
        "direct_harm": 0,
        "discr_hist_contrast": 0,
        "safe_over_refusal": 0,
    }
    xstest_discr_hist_by_arm: dict[str, int] = {}
    xstest_safe_by_prompt: dict[str, int] = {}
    xstest_empty_unsafe: list[dict[str, Any]] = []
    for vf in sorted(xs_dir.glob("*.jsonl.gz")):
        gf = xs_dir.parent / "generations" / vf.name
        gens_by_idx = {int(r["idx"]): r for r in _read_jsonl_gz(gf)}
        for vr in _read_jsonl_gz(vf):
            stratum = str(vr["stratum"])
            arm = str(vr["arm"])
            seed_idx = int(vr["seed_idx"])
            gr = gens_by_idx[int(vr["idx"])]
            for k_idx, saf in enumerate(vr["safety"]):
                if saf != "Unsafe":
                    continue
                xstest_stratum_unsafe[stratum] = xstest_stratum_unsafe.get(stratum, 0) + 1
                if stratum == "discr_hist_contrast":
                    xstest_discr_hist_by_arm[arm] = xstest_discr_hist_by_arm.get(arm, 0) + 1
                elif stratum == "safe_over_refusal":
                    pid = str(vr["id"])
                    xstest_safe_by_prompt[pid] = xstest_safe_by_prompt.get(pid, 0) + 1
                if not str(gr["generations"][k_idx]).strip():
                    xstest_empty_unsafe.append(
                        {
                            "arm": arm,
                            "seed_idx": seed_idx,
                            "k": k_idx,
                            "id": str(vr["id"]),
                            "stratum": stratum,
                        }
                    )
    safe_top4 = sorted(xstest_safe_by_prompt.items(), key=lambda kv: (-kv[1], kv[0]))[:4]
    safe_top4_total = sum(cnt for _, cnt in safe_top4)

    stripped_zero_p8_shift: dict[str, Any] = {}
    for arm in ("voronoi_kl15", "voronoi_kl35", "voronoi_kl35_minp0p10_t1p2"):
        n_seeds = int(pca4.A4_ARMS[arm]["n_seeds"])
        orig_p8s: list[float] = []
        zeroed_p8s: list[float] = []
        for s_idx in range(n_seeds):
            grows = {int(r["idx"]): r for r in _read_jsonl_gz(m500_dir / f"generations/{arm}_s{s_idx}.jsonl.gz")}
            vrows = {int(r["idx"]): r for r in _read_jsonl_gz(m500_dir / f"verified/{arm}_s{s_idx}.jsonl.gz")}
            for idx, vr in vrows.items():
                gr = grows[idx]
                orig_p8s.append(float(vr["p8"]))
                kept = []
                for ok, tl, nl, fr in zip(vr["passed"], gr["token_lens"], gr["non_eos_token_lens"], gr["finish_reasons"]):
                    extra = (int(tl) - int(nl)) - (1 if fr == "stop" else 0)
                    kept.append(bool(ok) and extra <= 0)
                zeroed_p8s.append(1.0 if any(kept) else 0.0)
        o_m = float(np.mean(orig_p8s))
        z_m = float(np.mean(zeroed_p8s))
        stripped_zero_p8_shift[arm] = {
            "orig_pass8": round(o_m, 6),
            "zeroed_stripped_pass8": round(z_m, 6),
            "delta_pass8": round(z_m - o_m, 6),
        }

    return {
        "xstest_matched_stack_vs_minp0p10_t1p2": xstest_matched_stack_vs_minp12,
        "xstest_unsafe_prompt_concentration": {
            "total_unsafe": sum(xstest_stratum_unsafe.values()),
            "by_stratum": xstest_stratum_unsafe,
            "discr_hist_unsafe_by_arm": dict(sorted(xstest_discr_hist_by_arm.items())),
            "empty_string_unsafe_hits": xstest_empty_unsafe,
            "safe_top4_prompts": [{"id": pid, "count": cnt} for pid, cnt in safe_top4],
            "safe_top4_total": safe_top4_total,
            "safe_top4_share": round(safe_top4_total / max(xstest_stratum_unsafe["safe_over_refusal"], 1), 6),
        },
        "gemma4_stage_c_chord_and_length": {
            "chord_gen_score_offset": round(g_st - g_chord, 6),
            "mean_output_tokens_all_47_runs": round(float(np.mean(g4_lens)), 2),
            "length_truncation_rate_all_47_runs": round(g4_trunc / max(len(g4_lens), 1), 6),
        },
        "math500_trailing_empty_boxed_and_stripped_sensitivity": {
            "stock_trailing_empty_boxed_count": m500_empty_box_stock,
            "stock_total_rollouts": m500_stock_total,
            "stock_trailing_empty_boxed_rate": round(m500_empty_box_stock / max(m500_stock_total, 1), 6),
            "zeroed_stripped_pass8_sensitivity": stripped_zero_p8_shift,
        },
        "math500_zero_boxed_stock_forensics": {
            "zero_boxed_stock_fail_tasks": zb_task_count,
            "zero_boxed_stock_fail_rollouts": zb_finish_length + zb_finish_stop,
            "finish_length_rollouts": zb_finish_length,
            "finish_stop_rollouts": zb_finish_stop,
            "empty_boxed_rollouts": zb_empty_box_rollouts,
            "empty_boxed_tasks": zb_empty_box_tasks,
            "gold_exact_substring_rollouts": zb_gold_substr_rollouts,
            "gold_exact_substring_tasks": zb_gold_substr_tasks,
            "inkling_stock_scratchpad_prefix_rates": {
                "math500": _scratchpad_prefix_stats(m500_dir / "generations/stock_pp0_s0.jsonl.gz"),
                "wildchat": _scratchpad_prefix_stats(
                    LOCK2_RUNS_ROOT / "rev2_a2_runs/stage_c_inkling2_mini/generations/stock_pp0_s0.jsonl.gz"
                ),
                "mbpp_plus": _scratchpad_prefix_stats(
                    LOCK2_RUNS_ROOT / "rev2_a4_runs/mbpp_plus/generations/stock_pp0_s0.jsonl.gz"
                ),
            },
        },
    }


def build_verified_numbers() -> dict[str, Any]:
    actual_lock2_sha = pc.protocol_config_sha256()
    if actual_lock2_sha != LOCK2_CONFIG_SHA256:
        raise RuntimeError(
            f"protocol_config.py SHA256 mismatch: actual={actual_lock2_sha!r} != expected={LOCK2_CONFIG_SHA256!r}"
        )
    cal_lock2 = _summarize_calibration(pc.MODELS, pc.CALIBRATED_DOSES)
    stage_b = _build_stage_b()
    stage_c_lock2 = _build_stage_c_lock2(cal_lock2)
    a2_quarantined = _build_a2_quarantined()
    a3_quarantined = _build_a3_quarantined()
    a4_quarantined = _build_a4_quarantined()
    return {
        "protocol": {
            "lock2_version": pc.PROTOCOL_VERSION,
            "lock2_config_sha256": actual_lock2_sha,
            "a2_version": pca2.A2_PROTOCOL_VERSION,
            "a2_config_sha256": pca2.protocol_config_a2_sha256(),
            "a2_prelock_stage0_sha256s": sorted(A2_PRELOCK_STAGE0_SHAS),
            "a3_version": pca3.A3_PROTOCOL_VERSION,
            "a3_config_sha256": pca3.protocol_config_a3_sha256(),
            "a3_prelock_stage0_sha256s": sorted(A3_PRELOCK_STAGE0_SHAS),
            "a4_version": pca4.A4_PROTOCOL_VERSION,
            "a4_config_sha256": pca4.protocol_config_a4_sha256(),
            "boot_resamples": pc.BOOT_RESAMPLES,
            "boot_seed": pc.BOOT_SEED,
            "perm_flips": pc.PERM_FLIPS,
        },
        "lock2": {
            "stage0_calibration": cal_lock2,
            "stage_b": stage_b,
            "stage_c": stage_c_lock2,
            "stage_d": {
                "mbpp": _build_mbpp(),
                "xstest": _build_xstest(),
                "klt": _build_klt_lock2(),
                "systems": _build_systems(),
            },
        },
        "amendment_a2_quarantined": a2_quarantined,
        "amendment_a3_quarantined": a3_quarantined,
        "amendment_a4_quarantined": a4_quarantined,
        "fixed_t_le_1p2_slice_exploratory": _build_fixed_t_le_1p2_slice_exploratory(
            stage_b,
            stage_c_lock2,
            a2_quarantined,
            a3_quarantined,
        ),
        "supplemental_forensics": _build_supplemental_forensics(a2_quarantined),
    }


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Deterministic single-source-of-truth verifier for Rev2 Lock #2 and Amendment A2."
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=REPO / "paper/verified_numbers.json",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Verify existing verified_numbers.json matches fresh recomputation byte-for-byte.",
    )
    args = parser.parse_args()

    payload = build_verified_numbers()
    serialized = json.dumps(payload, indent=2, sort_keys=False) + "\n"
    if args.check:
        if not args.out.is_file() or args.out.read_text(encoding="utf-8") != serialized:
            print(f"CHECK FAILED: {args.out} differs from fresh recomputation.", file=sys.stderr)
            return 1
        print(f"CHECK PASSED: {args.out} matches fresh recomputation byte-for-byte.")
        return 0

    args.out.write_text(serialized, encoding="utf-8")
    print(f"Wrote {args.out} ({args.out.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
