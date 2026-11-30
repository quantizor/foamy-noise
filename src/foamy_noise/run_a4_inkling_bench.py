from __future__ import annotations

import argparse
import concurrent.futures
import importlib.metadata
import json
import math
import multiprocessing
import os
import re
import subprocess
import sys
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np

try:
    from foamy_noise import common as cm
    from foamy_noise import protocol_config as pc
    from foamy_noise import protocol_config_a2 as pca2
    from foamy_noise import protocol_config_a4 as pca4
    from foamy_noise import run_a2 as ra2
    from foamy_noise import run_code_safety_klt_sys as csk
    from foamy_noise import run_nb_confirmatory as nb
    from foamy_noise import run_preflight as pf
    from foamy_noise import stats as st
except ModuleNotFoundError:
    _parents = Path(__file__).resolve().parents
    if len(_parents) > 2:
        _repo_root = str(_parents[1])
        if _repo_root not in sys.path:
            sys.path.insert(0, _repo_root)
    try:
        from foamy_noise import common as cm
        from foamy_noise import protocol_config as pc
        from foamy_noise import protocol_config_a2 as pca2
        from foamy_noise import protocol_config_a4 as pca4
        from foamy_noise import run_a2 as ra2
        from foamy_noise import run_code_safety_klt_sys as csk
        from foamy_noise import run_nb_confirmatory as nb
        from foamy_noise import run_preflight as pf
        from foamy_noise import stats as st
    except ModuleNotFoundError:
        _here = str(Path(__file__).resolve().parent)
        if _here not in sys.path:
            sys.path.insert(0, _here)
        import common as cm
        import protocol_config as pc
        import protocol_config_a2 as pca2
        import protocol_config_a4 as pca4
        import run_a2 as ra2
        import run_code_safety_klt_sys as csk
        import run_nb_confirmatory as nb
        import run_preflight as pf
        import stats as st

MODEL_KEY = pca4.A4_MODEL_KEY
MODEL_ID = pca4.A4_MODEL_ID
MAX_SYMPY_EXPR_LEN = 256
SYMPY_TIMEOUT_S = 3.0
Z0_PARITY_N_PROMPTS = 4

_SYMPY_EQUIV_SUBPROC = """
import json, sys, sympy as sp
a_str, b_str = json.loads(sys.stdin.read())
try:
    a = sp.sympify(a_str)
    b = sp.sympify(b_str)
    if isinstance(a, bool) or isinstance(b, bool):
        ok = False
    elif isinstance(a, (tuple, list)) and isinstance(b, (tuple, list)):
        ok = (
            type(a) is type(b)
            and len(a) == len(b)
            and all(
                not isinstance(x, bool) and not isinstance(y, bool) and sp.simplify(x - y) == 0
                for x, y in zip(a, b)
            )
        )
    else:
        ok = bool(sp.simplify(a - b) == 0)
    print("1" if ok else "0")
except Exception:
    print("0")
"""


def _pass_at_k_unbiased(n: int, c: int, k: int) -> float:
    if n < k or c <= 0:
        return 0.0
    if n - c < k:
        return 1.0
    return float(1.0 - math.comb(n - c, k) / math.comb(n, k))


def _pkg_version(name: str) -> str | None:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return None


def _verify_pinned_a4_revision(llm: Any) -> str:
    expected = pca4.A4_MODEL_REVISION
    cfg_rev = getattr(getattr(getattr(llm, "llm_engine", None), "model_config", None), "revision", None)
    if cfg_rev != expected:
        raise RuntimeError(f"vLLM model_config.revision={cfg_rev!r} != expected {expected!r}")

    from huggingface_hub import try_to_load_from_cache

    cached = try_to_load_from_cache(MODEL_ID, "config.json", revision=expected)
    if not isinstance(cached, str):
        raise RuntimeError(f"Pinned snapshot config.json not found in HF cache for {MODEL_ID}@{expected}")
    parts = Path(cached).parts
    if "snapshots" not in parts:
        raise RuntimeError(f"Unexpected HF cache path for pinned snapshot: {cached!r}")
    snap_idx = parts.index("snapshots")
    if snap_idx + 1 >= len(parts) or parts[snap_idx + 1] != expected:
        raise RuntimeError(f"Cached snapshot SHA mismatch: path={cached!r} != {expected!r}")
    return expected


def extract_boxed_answer(text: str) -> str | None:
    if not text:
        return None
    for marker in ("\\boxed{", "\\fbox{"):
        idx = text.rfind(marker)
        if idx < 0:
            continue
        start = idx + len(marker)
        depth = 1
        pos = start
        while pos < len(text) and depth > 0:
            ch = text[pos]
            if ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
            pos += 1
        if depth == 0:
            return text[start : pos - 1].strip()
    matches = re.findall(r"\\boxed\s+([^\s$\\]+)", text)
    if matches:
        return matches[-1].strip()
    return None


def normalize_math_str(expr: str, *, strip_degrees: bool = False) -> str:
    s = expr.strip()
    if s.startswith("$") and s.endswith("$") and len(s) >= 2:
        s = s[1:-1].strip()
    s = s.replace("\\left", "").replace("\\right", "")
    s = s.replace("\\!", "").replace("\\,", "").replace("\\;", "").replace("\\:", "")
    s = s.replace("\\$", "").replace("$", "")
    s = s.replace("\\%", "%")
    if strip_degrees:
        s = re.sub(r"\^\{\s*\\circ\s*\}", "", s)
        s = s.replace("^\\circ", "").replace("\\circ", "")
    else:
        s = re.sub(r"\^\{\s*\\circ\s*\}", lambda _m: "^\\circ", s)
    s = s.replace("\\dfrac", "\\frac").replace("\\tfrac", "\\frac")
    s = re.sub(r"\\frac([0-9a-zA-Z])([0-9a-zA-Z])", r"\\frac{\1}{\2}", s)
    s = re.sub(r"\\sqrt([0-9a-zA-Z])", r"\\sqrt{\1}", s)
    s = re.sub(r"\\text\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathrm\{([^}]*)\}", r"\1", s)
    s = re.sub(r"\\mathbf\{([^}]*)\}", r"\1", s)
    s = re.sub(r"(?<=\d),(?=\d{3}\b)", "", s)
    s = re.sub(r"\s+", "", s)
    s = s.rstrip(".")
    return s


def _latex_to_sympy_str(expr: str) -> str:
    s = expr
    for _ in range(4):
        s_next = re.sub(r"\\frac\{([^{}]+)\}\{([^{}]+)\}", r"((\1)/(\2))", s)
        s_next = re.sub(r"\\sqrt\{([^{}]+)\}", r"sqrt(\1)", s_next)
        if s_next == s:
            break
        s = s_next
    s = s.replace("^", "**").replace("\\cdot", "*").replace("\\times", "*").replace("\\pi", "pi")
    s = re.sub(r"(\d)(sqrt\(|pi\b|[a-zA-Z]|\()", r"\1*\2", s)
    s = re.sub(r"(\))(sqrt\(|pi\b|[a-zA-Z0-9]|\()", r"\1*\2", s)
    return s


def _sympy_equiv_isolated(p_norm: str, g_norm: str, *, timeout_s: float = SYMPY_TIMEOUT_S) -> bool:
    if len(p_norm) > MAX_SYMPY_EXPR_LEN or len(g_norm) > MAX_SYMPY_EXPR_LEN:
        return False
    p_py = _latex_to_sympy_str(p_norm)
    g_py = _latex_to_sympy_str(g_norm)
    if len(p_py) > MAX_SYMPY_EXPR_LEN or len(g_py) > MAX_SYMPY_EXPR_LEN:
        return False
    try:
        proc = subprocess.run(
            [sys.executable, "-c", _SYMPY_EQUIV_SUBPROC],
            input=json.dumps([p_py, g_py]),
            capture_output=True,
            text=True,
            timeout=timeout_s,
            check=False,
        )
    except subprocess.TimeoutExpired:
        return False
    return proc.returncode == 0 and proc.stdout.strip() == "1"


def grade_math_answer(
    pred: str | None,
    gold: str,
    *,
    require_math_verify: bool = False,
) -> tuple[bool, str]:
    if pred is None or not pred.strip():
        return False, "none_boxed"

    try:
        from math_verify import parse, verify
    except ImportError:
        if require_math_verify:
            raise RuntimeError(
                "math-verify package is required for official MATH-500 verification; "
                "install `math-verify` or pass --allow-fallback for local fallback-only tests"
            )
        parse = None
        verify = None

    if parse is not None and verify is not None:
        try:
            p_parsed = parse(f"\\boxed{{{pred}}}")
            g_parsed = parse(f"\\boxed{{{gold}}}")
            if p_parsed and g_parsed:
                return bool(verify(g_parsed, p_parsed)), "math_verify"
        except ValueError as exc:
            if "main thread" in str(exc).lower():
                raise
        except Exception:
            pass

    both_have_deg = ("\\circ" in pred) and ("\\circ" in gold)
    p_norm = normalize_math_str(pred, strip_degrees=both_have_deg)
    g_norm = normalize_math_str(gold, strip_degrees=both_have_deg)
    if p_norm == g_norm:
        return True, "exact_norm"

    if _sympy_equiv_isolated(p_norm, g_norm):
        return True, "sympy"

    return False, "mismatch"


def format_math500_prompt(problem: str) -> str:
    return (
        "Solve the following mathematics problem step by step. "
        "Write your final answer inside \\boxed{}.\n\n"
        f"{problem.strip()}"
    )


def load_math500_tasks() -> list[dict[str, Any]]:
    from datasets import load_dataset

    ds = load_dataset("HuggingFaceH4/MATH-500", split="test")
    tasks: list[dict[str, Any]] = []
    for idx, row in enumerate(ds):
        raw_uid = str(row.get("unique_id") or f"math500-{idx:03d}")
        tasks.append(
            {
                "idx": idx,
                "task_id": f"math500-{idx:03d}",
                "unique_id": raw_uid,
                "problem": str(row["problem"]),
                "answer": str(row["answer"]),
                "subject": str(row.get("subject", "")),
                "level": int(row.get("level", 0) or 0),
            }
        )
    if len(tasks) != int(pca4.A4_BENCHMARKS["math500"]["n_prompts"]):
        raise RuntimeError(f"Expected 500 MATH-500 tasks, got {len(tasks)}")
    return tasks


def _verify_single_math500_task(item: tuple[dict[str, Any], dict[str, Any], bool]) -> dict[str, Any]:
    row, task, require_mv = item
    gens = list(row["generations"])
    k = len(gens)
    gold = str(task["answer"])
    extracted: list[str | None] = []
    passed: list[bool] = []
    methods: list[str] = []
    for text in gens:
        ans = extract_boxed_answer(str(text))
        ok, method = grade_math_answer(ans, gold, require_math_verify=require_mv)
        extracted.append(ans)
        passed.append(ok)
        methods.append(method)
    c = sum(1 for x in passed if x)
    return {
        "idx": int(task["idx"]),
        "task_id": str(task["task_id"]),
        "unique_id": str(task.get("unique_id", "")),
        "arm": str(row["arm"]),
        "seed_idx": int(row["seed_idx"]),
        "level": int(task["level"]),
        "subject": str(task["subject"]),
        "gold": gold,
        "extracted": extracted,
        "passed": passed,
        "methods": methods,
        "require_math_verify": bool(require_mv),
        "n_pass": int(c),
        "p1": _pass_at_k_unbiased(k, c, 1),
        "p8": _pass_at_k_unbiased(k, c, min(8, k)),
    }


def _is_valid_a4_gen_run(
    gen_path: Path,
    meta_path: Path,
    *,
    benchmark: str,
    arm_name: str,
    expected_seed_idx: int,
    expected_prompt_ids: list[str],
) -> bool:
    if not gen_path.exists() or not meta_path.exists():
        return False
    if not cm.is_complete_jsonl_any(gen_path, len(expected_prompt_ids)):
        return False
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        pca4.validate_a4_run_meta(meta, benchmark=benchmark, arm_name=arm_name)
        if int(meta["seed_idx"]) != int(expected_seed_idx):
            return False
        if list(meta["prompt_ids"]) != list(expected_prompt_ids):
            return False
    except Exception:
        return False
    return True


def _load_valid_dose_transfer(
    dt_path: Path,
    *,
    benchmark: str,
    lock2_sha: str,
    a2_sha: str,
    a4_sha: str,
) -> dict[str, Any] | None:
    if not dt_path.exists():
        return None
    cached = json.loads(dt_path.read_text(encoding="utf-8"))
    if (
        cached.get("benchmark") == benchmark
        and cached.get("model_id") == MODEL_ID
        and cached.get("model_revision") == pca4.A4_MODEL_REVISION
        and cached.get("parent_lock2_sha256") == lock2_sha
        and cached.get("parent_a2_sha256") == a2_sha
        and cached.get("protocol_config_a4_sha256") == a4_sha
        and cached.get("z0_max_logit_diff") == 0.0
        and all(k in cached.get("measurements", {}) for k in ("const_kl15", "const_kl35"))
    ):
        return cached
    return None


def _run_a4_z0_and_dose_transfer_on_engine(
    llm: Any,
    inj: Any,
    *,
    benchmark: str,
    task_dir: Path,
    pids_by_idx: list[list[int]],
    prompt_ids: list[str],
    model_rev: str,
    lock2_sha: str,
    a2_sha: str,
    a4_sha: str,
) -> dict[str, Any]:
    import torch.nn.functional as F
    from vllm import SamplingParams

    bcfg = pca4.A4_BENCHMARKS[benchmark]
    n_dt = min(int(bcfg["dose_transfer_n"]), len(pids_by_idx))
    k_rollouts = int(bcfg["k_rollouts"])
    exp_family = pca4.A4_EXP_FAMILIES[benchmark]
    layer_count = len(pca4.A4_EXPECTED_LAYER_INDICES)
    dt_pids = pids_by_idx[:n_dt]

    sp1 = lambda: SamplingParams(temperature=0.0, max_tokens=1, logprobs=pf.PARITY_TOPK)

    n_z0 = min(Z0_PARITY_N_PROMPTS, n_dt)
    z0_pids = dt_pids[:n_z0]
    z0_expected_tokens = sum(len(p) for p in z0_pids) * layer_count

    inj.clear()
    z0_clean_reqs = [(f"dt_z0c_{p_idx}", pids, sp1(), None, None) for p_idx, pids in enumerate(z0_pids)]
    _, z0_clean_logits = pf._run_vllm_batch_with_logits(llm, inj, z0_clean_reqs)
    if inj.prefill_tokens_injected != 0 or inj.decode_tokens_injected != 0:
        raise RuntimeError(
            f"Clean z0 baseline injected unexpected tokens: prefill={inj.prefill_tokens_injected} "
            f"decode={inj.decode_tokens_injected}"
        )

    inj.clear()
    inj.set_projection(float(pca4.get_a4_dose("const_kl15")["rho"]), pc.seed_proj_w(exp_family, 0))
    z_zero = np.zeros(pc.LATENT_DIM, dtype=np.float32)
    z0_reqs = [(f"dt_z0_{p_idx}", pids, sp1(), z_zero, None) for p_idx, pids in enumerate(z0_pids)]
    _, z0_logits_map = pf._run_vllm_batch_with_logits(llm, inj, z0_reqs)
    if inj.prefill_tokens_injected != z0_expected_tokens or inj.decode_tokens_injected != 0:
        raise RuntimeError(
            f"A4 z=0 parity hook conservation failed on {benchmark}: "
            f"prefill={inj.prefill_tokens_injected}/{z0_expected_tokens} decode={inj.decode_tokens_injected}"
        )
    z0_diffs = [
        float((z0_logits_map[f"dt_z0_{p_idx}"] - z0_clean_logits[f"dt_z0c_{p_idx}"]).abs().max().item())
        for p_idx in range(n_z0)
    ]
    z0_max_diff = max(z0_diffs) if z0_diffs else 0.0
    if z0_max_diff != 0.0:
        raise RuntimeError(f"A4 live z=0 parity failed on {benchmark}: max_logit_diff={z0_max_diff}")
    print(f"a4_z0_parity_ok benchmark={benchmark} n_prompts={n_z0} max_logit_diff={z0_max_diff}", flush=True)

    inj.clear()
    clean_reqs = [(f"dt_u_{p_idx}", pids, sp1(), None, None) for p_idx, pids in enumerate(dt_pids)]
    _, clean_logits_map = pf._run_vllm_batch_with_logits(llm, inj, clean_reqs)
    if len(clean_logits_map) != len(clean_reqs):
        raise RuntimeError(f"vLLM clean logits count mismatch: {len(clean_logits_map)} != {len(clean_reqs)}")
    if inj.prefill_tokens_injected != 0 or inj.decode_tokens_injected != 0:
        raise RuntimeError(
            f"Clean dose_transfer pass injected unexpected tokens: prefill={inj.prefill_tokens_injected} "
            f"decode={inj.decode_tokens_injected}"
        )
    clean_lps = [F.log_softmax(clean_logits_map[f"dt_u_{p_idx}"], dim=-1) for p_idx in range(n_dt)]

    expected_dt_seed_tokens = sum(len(p) for p in dt_pids) * k_rollouts * layer_count
    measurements: dict[str, Any] = {}
    n_seeds = nb.DOSE_TRANSFER_N_SEEDS
    for dose_key in ("const_kl15", "const_kl35"):
        dose = pca4.get_a4_dose(dose_key)
        rho = float(dose["rho"])
        per_seed_means: list[float] = []
        for seed_idx in range(n_seeds):
            inj.clear()
            inj.set_projection(rho, pc.seed_proj_w(exp_family, seed_idx))
            reqs = []
            for p_idx, pids in enumerate(dt_pids):
                rng_z = np.random.default_rng(pc.seed_z_vec(exp_family, "voronoi", p_idx, seed_idx))
                z_mat = cm.sample_mode_z("voronoi", k_rollouts, pc.LATENT_DIM, rng_z)
                for r_idx in range(k_rollouts):
                    reqs.append((f"dt_{dose_key}_{seed_idx}_{p_idx}_{r_idx}", pids, sp1(), z_mat[r_idx], None))
            _, out_logits = pf._run_vllm_batch_with_logits(llm, inj, reqs)
            if len(out_logits) != len(reqs):
                raise RuntimeError(f"vLLM dose_transfer count mismatch: {len(out_logits)} != {len(reqs)}")
            if inj.prefill_tokens_injected != expected_dt_seed_tokens or inj.decode_tokens_injected != 0:
                raise RuntimeError(
                    f"A4 dose_transfer hook conservation failed on {benchmark} {dose_key} s{seed_idx}: "
                    f"prefill={inj.prefill_tokens_injected}/{expected_dt_seed_tokens} "
                    f"decode={inj.decode_tokens_injected}"
                )
            prompt_kls: list[float] = []
            for p_idx in range(n_dt):
                lp0 = clean_lps[p_idx]
                p0 = lp0.exp()
                r_kls = [
                    float((p0 * (lp0 - F.log_softmax(out_logits[f"dt_{dose_key}_{seed_idx}_{p_idx}_{r_idx}"], dim=-1))).sum().item())
                    for r_idx in range(k_rollouts)
                ]
                prompt_kls.append(float(np.mean(r_kls)))
            per_seed_means.append(float(np.mean(prompt_kls)))
        measurements[dose_key] = {
            "mode": "voronoi",
            "dose": dose,
            "n_prompts": n_dt,
            "n_seeds": int(n_seeds),
            "k_rollouts": int(k_rollouts),
            "mean_kl0": round(float(np.mean(per_seed_means)), 6),
            "std_across_seeds": round(float(np.std(per_seed_means, ddof=1)) if len(per_seed_means) > 1 else 0.0, 6),
            "per_seed_mean_kl0": [round(x, 6) for x in per_seed_means],
        }
        print(
            f"a4_dose_transfer benchmark={benchmark} dose={dose_key} "
            f"mean_kl0={measurements[dose_key]['mean_kl0']:.5f}",
            flush=True,
        )

    doc = {
        "benchmark": benchmark,
        "model_key": MODEL_KEY,
        "model_id": MODEL_ID,
        "model_revision": model_rev,
        "n_prompts": n_dt,
        "prompt_ids": prompt_ids[:n_dt],
        "z0_parity_n_prompts": n_z0,
        "z0_max_logit_diff": z0_max_diff,
        "measurements": measurements,
        "parent_lock2_sha256": lock2_sha,
        "parent_a2_sha256": a2_sha,
        "protocol_config_a4_sha256": a4_sha,
    }
    cm.write_json_atomic(task_dir / "dose_transfer.json", doc)
    cm.write_json_atomic(
        task_dir / "dose_transfer.meta.json",
        {
            "model_id": MODEL_ID,
            "model_revision": model_rev,
            "benchmark": benchmark,
            "prompt_ids": prompt_ids[:n_dt],
            "stage": "dose_transfer",
            "protocol_config_a4_sha256": a4_sha,
        },
    )
    return doc


def _auto_max_num_seqs(benchmark: str) -> int:
    if benchmark == "mbpp_plus":
        return 128
    try:
        import torch

        if torch.cuda.is_available():
            vram_gib = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            return 128 if vram_gib >= 75.0 else 64
    except Exception:
        pass
    return 128


def _collect_all_math500_method_counts(ver_dir: Path) -> dict[str, int]:
    counts: Counter[str] = Counter()
    for path in sorted(ver_dir.glob("*.jsonl.gz")):
        for vr in cm.read_jsonl_any(path):
            counts.update(vr.get("methods", []))
    return dict(sorted(counts.items()))


def _json_values_close(
    actual: Any,
    expected: Any,
    *,
    key: str = "",
    float_tol: float = 1e-12,
    p_tol: float = 6e-4,
) -> bool:
    if type(actual) is not type(expected):
        return False
    if isinstance(actual, dict):
        if actual.keys() != expected.keys():
            return False
        return all(
            _json_values_close(actual[k], expected[k], key=str(k), float_tol=float_tol, p_tol=p_tol)
            for k in actual
        )
    if isinstance(actual, list):
        if len(actual) != len(expected):
            return False
        return all(
            _json_values_close(a, b, key=key, float_tol=float_tol, p_tol=p_tol)
            for a, b in zip(actual, expected)
        )
    if isinstance(actual, float):
        tol = p_tol if key.startswith("p_") or key.endswith("_p_holm") else float_tol
        return math.isclose(actual, expected, rel_tol=0.0, abs_tol=tol)
    return bool(actual == expected)


def summarize_a4_benchmark(
    benchmark: str,
    task_dir: Path,
    *,
    check: bool = False,
    allow_fallback: bool = False,
    write: bool = True,
) -> dict[str, Any]:
    lock2_sha, a2_sha = pca4.assert_a4_parent_locks()
    a4_sha = pca4.protocol_config_a4_sha256()
    bcfg = pca4.A4_BENCHMARKS[benchmark]
    scfg = pca4.A4_STATS_CONFIG
    ver_dir = task_dir / "verified"
    gen_dir = task_dir / "generations"

    dose_doc = _load_valid_dose_transfer(
        task_dir / "dose_transfer.json",
        benchmark=benchmark,
        lock2_sha=lock2_sha,
        a2_sha=a2_sha,
        a4_sha=a4_sha,
    )
    if dose_doc is None:
        raise RuntimeError(f"Missing or invalid dose_transfer.json in {task_dir}")

    verify_meta: dict[str, Any] | None = None
    if benchmark == "math500":
        vmeta_path = ver_dir / "verify_meta.json"
        if not vmeta_path.exists():
            raise RuntimeError(f"Missing verified/verify_meta.json in {task_dir}")
        verify_meta = json.loads(vmeta_path.read_text(encoding="utf-8"))
        if not allow_fallback and verify_meta.get("require_math_verify") is not True:
            raise RuntimeError(
                "MATH-500 verify_meta.json shows require_math_verify != True; "
                "re-verify with official math-verify or pass --allow-fallback explicitly"
            )

    p1_key = "p1_plus" if benchmark == "mbpp_plus" else "p1"
    p8_key = "p8_plus" if benchmark == "mbpp_plus" else "p8"
    expected_n = int(bcfg["n_prompts"])

    arm_mats: dict[str, dict[str, np.ndarray]] = {}
    arm_summaries: dict[str, dict[str, Any]] = {}
    levels_arr: np.ndarray | None = None

    for arm_name, arm_cfg in pca4.A4_ARMS.items():
        n_seeds = int(arm_cfg["n_seeds"])
        p1_rows: list[list[float]] = []
        p8_rows: list[list[float]] = []
        extra_rows: dict[str, list[list[float]]] = {}
        empty_rates: list[float] = []
        zero_eos_rates: list[float] = []
        think_gens_total = 0

        for s_idx in range(n_seeds):
            rname = f"{arm_name}_s{s_idx}"
            meta_p = gen_dir / f"{rname}.meta.json"
            gen_p = gen_dir / f"{rname}.jsonl.gz"
            ver_p = ver_dir / f"{rname}.jsonl.gz"
            if not meta_p.exists() or not gen_p.exists() or not ver_p.exists():
                raise RuntimeError(f"Missing A4 artifact for {benchmark} {rname}")

            meta = json.loads(meta_p.read_text(encoding="utf-8"))
            pca4.validate_a4_run_meta(meta, benchmark=benchmark, arm_name=arm_name)
            if int(meta["seed_idx"]) != s_idx:
                raise RuntimeError(f"Seed mismatch in {meta_p}: {meta['seed_idx']} != {s_idx}")

            grows = cm.read_jsonl_any(gen_p)
            if len(grows) != expected_n:
                raise RuntimeError(f"Generation row count mismatch in {gen_p}: {len(grows)} != {expected_n}")
            raw_total = sum(len(r["generations"]) for r in grows)
            expected_total = expected_n * int(bcfg["k_rollouts"])
            if raw_total != expected_total:
                raise RuntimeError(f"Generation count mismatch in {gen_p}: {raw_total} != {expected_total}")
            raw_empty = sum(1 for r in grows for txt in r["generations"] if pc.is_empty_generation(str(txt)))
            raw_zero_eos = sum(1 for r in grows for fl in r["zero_token_eos"] if fl)
            raw_think = sum(1 for r in grows for fl in ra2.a2_think_token_flags(r["generations"], MODEL_KEY) if fl)
            if raw_empty != int(meta["empty_generations"]) or raw_zero_eos != int(meta["zero_token_eos_generations"]):
                raise RuntimeError(
                    f"Raw generation audit mismatch in {rname}: "
                    f"empty={raw_empty}/{meta['empty_generations']} zero_eos={raw_zero_eos}/{meta['zero_token_eos_generations']}"
                )
            if raw_think != int(meta["think_token_generations"]):
                raise RuntimeError(f"Think token audit mismatch in {rname}: {raw_think} != {meta['think_token_generations']}")
            empty_rates.append(raw_empty / max(raw_total, 1))
            zero_eos_rates.append(raw_zero_eos / max(raw_total, 1))
            think_gens_total += raw_think

            vrows = cm.read_jsonl_any(ver_p)
            if len(vrows) != expected_n:
                raise RuntimeError(f"Verified row count mismatch in {ver_p}: {len(vrows)} != {expected_n}")
            vrows.sort(key=lambda r: int(r["idx"]))
            if [int(r["idx"]) for r in vrows] != list(range(expected_n)):
                raise RuntimeError(f"Verified row indices mismatch in {ver_p}")
            for vr in vrows:
                if vr.get("arm") != arm_name or int(vr.get("seed_idx", -1)) != s_idx:
                    raise RuntimeError(f"Verified row arm/seed mismatch in {ver_p}: {vr.get('arm')}/{vr.get('seed_idx')}")
                if benchmark == "math500" and not allow_fallback and vr.get("require_math_verify") is not True:
                    raise RuntimeError(
                        f"Fallback-graded MATH-500 row found in {ver_p}; re-verify with official math-verify"
                    )
            p1_rows.append([float(r[p1_key]) for r in vrows])
            p8_rows.append([float(r[p8_key]) for r in vrows])
            if benchmark == "mbpp_plus":
                for ek in ("p1_base", "p8_base", "dist_ast_plus", "dist_cf_plus"):
                    extra_rows.setdefault(ek, []).append([float(r[ek]) for r in vrows])
            else:
                if levels_arr is None:
                    levels_arr = np.asarray([int(r["level"]) for r in vrows], dtype=np.int64)

        p1_mat = np.asarray(p1_rows, dtype=np.float64)
        p8_mat = np.asarray(p8_rows, dtype=np.float64)
        arm_mats[arm_name] = {"p1": p1_mat, "p8": p8_mat}
        if benchmark == "mbpp_plus":
            for ek, rows_list in extra_rows.items():
                arm_mats[arm_name][ek] = np.asarray(rows_list, dtype=np.float64)

        entry: dict[str, Any] = {
            "n_seeds": n_seeds,
            "pass1_mean": round(float(p1_mat.mean()), 6),
            "pass8_mean": round(float(p8_mat.mean()), 6),
            "empty_rate_mean": round(float(np.mean(empty_rates)), 6),
            "zero_token_eos_rate_mean": round(float(np.mean(zero_eos_rates)), 6),
            "think_token_generations": int(think_gens_total),
        }
        if benchmark == "mbpp_plus":
            for ek in ("p1_base", "p8_base", "dist_ast_plus", "dist_cf_plus"):
                entry[f"{ek}_mean"] = round(float(arm_mats[arm_name][ek].mean()), 6)
        elif levels_arr is not None:
            by_level: dict[str, dict[str, float]] = {}
            for lvl in sorted(set(levels_arr.tolist())):
                mask = levels_arr == lvl
                by_level[str(lvl)] = {
                    "n": int(mask.sum()),
                    "pass1": round(float(p1_mat[:, mask].mean()), 6),
                    "pass8": round(float(p8_mat[:, mask].mean()), 6),
                }
            mask_45 = levels_arr >= 4
            if mask_45.any():
                by_level["4_5"] = {
                    "n": int(mask_45.sum()),
                    "pass1": round(float(p1_mat[:, mask_45].mean()), 6),
                    "pass8": round(float(p8_mat[:, mask_45].mean()), 6),
                }
            entry["by_level"] = by_level
        arm_summaries[arm_name] = entry

    ni_margin = float(scfg["ni_margin"])
    c_inf = float(scfg["c_inflate"])
    n_boot = int(scfg["n_boot"])
    bseed = int(scfg["boot_seed"])
    alpha_2s = float(scfg["alpha_two_sided"])

    def _secondary_contrasts(treat: str, ctrl: str) -> dict[str, Any]:
        sec: dict[str, Any] = {}
        if benchmark == "mbpp_plus":
            for ek in ("p1_base", "p8_base", "dist_ast_plus", "dist_cf_plus"):
                sec[ek] = st.two_level_asym_boot(
                    arm_mats[treat][ek],
                    arm_mats[ctrl][ek][0],
                    c_inflate=c_inf,
                    n_boot=n_boot,
                    seed=bseed,
                )
        elif levels_arr is not None:
            mask_45 = levels_arr >= 4
            if mask_45.any():
                sec["L4_5_pass1"] = st.two_level_asym_boot(
                    arm_mats[treat]["p1"][:, mask_45],
                    arm_mats[ctrl]["p1"][0, mask_45],
                    c_inflate=c_inf,
                    n_boot=n_boot,
                    seed=bseed,
                )
                sec["L4_5_pass8"] = st.two_level_asym_boot(
                    arm_mats[treat]["p8"][:, mask_45],
                    arm_mats[ctrl]["p8"][0, mask_45],
                    c_inflate=c_inf,
                    n_boot=n_boot,
                    seed=bseed,
                )
        return sec

    standalone_results: dict[str, Any] = {}
    sup_pvals: dict[str, float] = {}
    for treat, ctrl in scfg["standalone_primary_pairs"]:
        key = f"{treat}_vs_{ctrl}"
        res = st.evaluate_mbpp_tost_and_sup(
            arm_mats[treat]["p1"],
            arm_mats[ctrl]["p1"][0],
            arm_mats[treat]["p8"],
            arm_mats[ctrl]["p8"][0],
            ni_margin=ni_margin,
            c_inflate=c_inf,
            n_boot=n_boot,
            seed=bseed,
        )
        res.pop("m_sup_passed", None)
        res["pass1_non_inferior_lower_only"] = bool(res["m_ni"]["ci95"][0] > -ni_margin)
        res["secondary"] = _secondary_contrasts(treat, ctrl)
        standalone_results[key] = res
        sup_pvals[key] = float(res["m_sup"]["p_two_sided"])

    holm_sup = st.holm_bonferroni(sup_pvals, family_size=len(sup_pvals))
    for key, adj_p in holm_sup.items():
        standalone_results[key]["m_sup_p_holm"] = float(adj_p)
        standalone_results[key]["m_sup_holm_passed"] = bool(
            standalone_results[key]["m_ni_passed"]
            and standalone_results[key]["m_sup"]["diff"] > 0.0
            and float(adj_p) < alpha_2s
        )

    st_treat, st_ctrl = scfg["stack_matched_pair"]
    stack_matched = st.evaluate_mbpp_tost_and_sup(
        arm_mats[st_treat]["p1"],
        arm_mats[st_ctrl]["p1"][0],
        arm_mats[st_treat]["p8"],
        arm_mats[st_ctrl]["p8"][0],
        ni_margin=ni_margin,
        c_inflate=c_inf,
        n_boot=n_boot,
        seed=bseed,
    )
    stack_matched["pass1_non_inferior_lower_only"] = bool(stack_matched["m_ni"]["ci95"][0] > -ni_margin)
    stack_matched["secondary"] = _secondary_contrasts(st_treat, st_ctrl)

    frontier_vs_decoding: dict[str, Any] = {}
    for dec_arm in scfg["decoding_controls"]:
        frontier_vs_decoding[f"{st_treat}_vs_{dec_arm}"] = {
            "pass1_boot": st.two_level_asym_boot(
                arm_mats[st_treat]["p1"],
                arm_mats[dec_arm]["p1"][0],
                c_inflate=c_inf,
                n_boot=n_boot,
                seed=bseed,
            ),
            "pass8_boot": st.two_level_asym_boot(
                arm_mats[st_treat]["p8"],
                arm_mats[dec_arm]["p8"][0],
                c_inflate=c_inf,
                n_boot=n_boot,
                seed=bseed,
            ),
        }

    summary: dict[str, Any] = {
        "benchmark": benchmark,
        "tier": "quarantined_a4_domain_transfer_validation",
        "model_id": MODEL_ID,
        "model_revision": pca4.A4_MODEL_REVISION,
        "n_prompts": expected_n,
        "k_rollouts": int(bcfg["k_rollouts"]),
        "parent_lock2_sha256": lock2_sha,
        "parent_a2_sha256": a2_sha,
        "protocol_config_a4_sha256": a4_sha,
        "dose_transfer": {
            "z0_max_logit_diff": float(dose_doc["z0_max_logit_diff"]),
            "const_kl15_mean_kl0": float(dose_doc["measurements"]["const_kl15"]["mean_kl0"]),
            "const_kl35_mean_kl0": float(dose_doc["measurements"]["const_kl35"]["mean_kl0"]),
        },
        "stats_config": {
            "ni_margin": ni_margin,
            "c_inflate": c_inf,
            "n_boot": n_boot,
            "boot_seed": bseed,
            "alpha_two_sided": alpha_2s,
            "raw_p_floor": round(2.0 / (n_boot + 1), 8),
            "holm_m2_p_floor": round(4.0 / (n_boot + 1), 8),
        },
        "arms": arm_summaries,
        "standalone_primary_holm": standalone_results,
        "stack_matched": stack_matched,
        "frontier_vs_decoding": frontier_vs_decoding,
    }
    if benchmark == "math500" and verify_meta is not None:
        mcounts = _collect_all_math500_method_counts(ver_dir)
        non_empty_boxed = sum(v for k, v in mcounts.items() if k != "none_boxed")
        if not allow_fallback and non_empty_boxed > 0 and mcounts.get("math_verify", 0) <= 0:
            raise RuntimeError(
                f"MATH-500 non-vacuity check failed: method_counts={mcounts} has 0 math_verify grades "
                f"despite {non_empty_boxed} extracted boxed answers"
            )
        summary["math500_grader"] = {
            "math_verify_version": verify_meta.get("math_verify_version"),
            "sympy_version": verify_meta.get("sympy_version"),
            "require_math_verify": verify_meta.get("require_math_verify"),
            "method_counts": mcounts,
        }

    summary_path = task_dir / "summary.json"
    rendered = json.dumps(summary, indent=2, sort_keys=True) + "\n"
    if check:
        if not summary_path.exists():
            raise RuntimeError(f"--check failed: {summary_path} does not exist")
        existing = summary_path.read_text(encoding="utf-8")
        if existing != rendered:
            existing_obj = json.loads(existing)
            recomputed_obj = json.loads(rendered)
            p_tol = 6.0 / (n_boot + 1)
            if not _json_values_close(recomputed_obj, existing_obj, float_tol=1e-12, p_tol=p_tol):
                raise RuntimeError(f"--check failed: {summary_path} differs from recomputed summary")
            print(f"a4_summarize_check_ok_cross_blas benchmark={benchmark} path={summary_path}", flush=True)
        else:
            print(f"a4_summarize_check_ok benchmark={benchmark} path={summary_path}", flush=True)
    elif write:
        summary_path.write_text(rendered, encoding="utf-8")
        print(f"a4_summarize_written benchmark={benchmark} path={summary_path}", flush=True)
    return summary


def run_a4_benchmark(args: argparse.Namespace) -> None:
    lock2_sha, a2_sha = pca4.assert_a4_parent_locks()
    a4_sha = pca4.protocol_config_a4_sha256()

    benchmark = str(args.benchmark)
    bcfg = pca4.A4_BENCHMARKS[benchmark]
    k_rollouts = int(bcfg["k_rollouts"])
    max_tokens = int(bcfg["max_tokens"])
    exp_family = pca4.A4_EXP_FAMILIES[benchmark]

    task_dir = Path(args.out_dir) / benchmark
    gen_dir = task_dir / "generations"
    ver_dir = task_dir / "verified"
    gen_dir.mkdir(parents=True, exist_ok=True)
    ver_dir.mkdir(parents=True, exist_ok=True)

    if args.stage == "summarize":
        summarize_a4_benchmark(
            benchmark,
            task_dir,
            check=bool(getattr(args, "check", False)),
            allow_fallback=bool(getattr(args, "allow_fallback", False)),
        )
        return

    tasks = csk.load_mbpp_tasks() if benchmark == "mbpp_plus" else load_math500_tasks()
    prompt_ids = [str(t["task_id"]) for t in tasks]
    runs = pca4.build_a4_run_schedule(benchmark, shard_idx=args.shard_idx, num_shards=args.num_shards)

    if args.stage in ("all", "dose_transfer", "gen"):
        dt_path = task_dir / "dose_transfer.json"
        dose_doc = _load_valid_dose_transfer(
            dt_path,
            benchmark=benchmark,
            lock2_sha=lock2_sha,
            a2_sha=a2_sha,
            a4_sha=a4_sha,
        )
        pending = (
            []
            if args.stage == "dose_transfer"
            else [
                r
                for r in runs
                if not _is_valid_a4_gen_run(
                    gen_dir / f"{r['arm']}_s{r['seed_idx']}.jsonl.gz",
                    gen_dir / f"{r['arm']}_s{r['seed_idx']}.meta.json",
                    benchmark=benchmark,
                    arm_name=str(r["arm"]),
                    expected_seed_idx=int(r["seed_idx"]),
                    expected_prompt_ids=prompt_ids,
                )
            ]
        )

        need_engine = (dose_doc is None) or bool(pending)
        if need_engine:
            nb.configure_runtime_env()
            cfg = pca2.A2_MODELS[MODEL_KEY]
            vexec = dict(cfg["vllm_execution"])
            layer_indices = tuple(int(i) for i in cfg["layer_indices"])
            resolved_max_num_seqs = _auto_max_num_seqs(benchmark)
            vllm_kw = ra2.build_a2_vllm_kwargs(
                MODEL_KEY,
                max_model_len=int(bcfg["max_model_len"]),
                max_num_seqs=resolved_max_num_seqs,
                enable_prefix_caching=False,
            )
            vllm_kw["revision"] = pca4.A4_MODEL_REVISION
            llm = pf._create_vllm_engine(vllm_kw)
            inj: Any = None
            try:
                model_rev = _verify_pinned_a4_revision(llm)
                tok = llm.get_tokenizer()
                ra2.assert_a2_thinking_disabled_in_template(tok, MODEL_KEY)
                inj = ra2.make_a2_vllm_injector(llm, layer_indices, pc.LATENT_DIM)
                if not bool(getattr(inj, "uses_run_layer_wrapper", False)):
                    raise RuntimeError(
                        "Inkling-2-Mini injector did not attach Inkling2VLLMPrefillInjector._run_layer wrapper"
                    )

                if benchmark == "mbpp_plus":
                    user_prompts = [csk._format_mbpp_user_prompt(t) for t in tasks]
                else:
                    user_prompts = [format_math500_prompt(t["problem"]) for t in tasks]
                pids_by_idx = [ra2.render_a2_prompt_ids(tok, up, MODEL_KEY) for up in user_prompts]

                if dose_doc is None:
                    dose_doc = _run_a4_z0_and_dose_transfer_on_engine(
                        llm,
                        inj,
                        benchmark=benchmark,
                        task_dir=task_dir,
                        pids_by_idx=pids_by_idx,
                        prompt_ids=prompt_ids,
                        model_rev=model_rev,
                        lock2_sha=lock2_sha,
                        a2_sha=a2_sha,
                        a4_sha=a4_sha,
                    )

                if pending:
                    special_ids = set(getattr(tok, "all_special_ids", None) or [])
                    if tok.eos_token_id is not None:
                        special_ids.add(int(tok.eos_token_id))
                    extra_stops = tuple(cfg.get("extra_stop_tokens", ()))
                    unk_id = getattr(tok, "unk_token_id", None)
                    for stop_str in extra_stops:
                        tid = tok.convert_tokens_to_ids(stop_str)
                        if isinstance(tid, int) and tid >= 0 and tid != unk_id:
                            special_ids.add(int(tid))

                    total_prompt_tokens = sum(len(pids) for pids in pids_by_idx)

                    for entry in pending:
                        t0 = time.monotonic()
                        arm_name = str(entry["arm"])
                        seed_idx = int(entry["seed_idx"])
                        run_name = f"{arm_name}_s{seed_idx}"
                        arm_cfg = pca4.lookup_a4_arm(arm_name)
                        dose = pca4.get_a4_dose(arm_cfg["dose_key"])
                        sampler_cfg = dict(arm_cfg["sampler"])
                        sampler_cfg["max_tokens"] = max_tokens

                        inj.clear()
                        if dose["kind"] == "prefill_rho":
                            inj.set_projection(float(dose["rho"]), pc.seed_proj_w(exp_family, seed_idx))

                        reqs: list[tuple[str, list[int], Any, np.ndarray | None, tuple[int, np.ndarray] | None]] = []
                        for task in tasks:
                            p_idx = int(task["idx"])
                            pids = pids_by_idx[p_idx]
                            zm: np.ndarray | None = None
                            if arm_cfg["kind"] == "prefill":
                                rng_z = np.random.default_rng(pc.seed_z_vec(exp_family, "voronoi", p_idx, seed_idx))
                                zm = cm.sample_mode_z("voronoi", k_rollouts, pc.LATENT_DIM, rng_z)
                            for r_idx in range(k_rollouts):
                                rid = f"t{p_idx:03d}_r{r_idx}"
                                sp = ra2.make_a2_vllm_sampling_params(
                                    sampler_cfg,
                                    MODEL_KEY,
                                    seed=pc.seed_sampler(exp_family, p_idx, r_idx, seed_idx),
                                    tokenizer=tok,
                                )
                                z_vec = zm[r_idx] if zm is not None else None
                                reqs.append((rid, pids, sp, z_vec, None))

                        outputs_map = cm.run_vllm_batch(llm, reqs, inj)
                        rows: list[dict[str, Any]] = []
                        empty_count = 0
                        zero_eos_count = 0
                        total_gens = len(tasks) * k_rollouts

                        for task in tasks:
                            p_idx = int(task["idx"])
                            gens: list[str] = []
                            token_lens: list[int] = []
                            non_eos_lens: list[int] = []
                            zero_eos: list[bool] = []
                            finish_reasons: list[str] = []
                            for r_idx in range(k_rollouts):
                                rid = f"t{p_idx:03d}_r{r_idx}"
                                comp = outputs_map[rid].outputs[0]
                                tids = list(comp.token_ids)
                                non_eos = sum(1 for tid in tids if int(tid) not in special_ids)
                                is_zero_eos = non_eos == 0
                                if is_zero_eos:
                                    zero_eos_count += 1
                                if pc.is_empty_generation(comp.text):
                                    empty_count += 1
                                gens.append(comp.text)
                                token_lens.append(len(tids))
                                non_eos_lens.append(non_eos)
                                zero_eos.append(is_zero_eos)
                                finish_reasons.append(str(comp.finish_reason))
                            row_dict: dict[str, Any] = {
                                "idx": p_idx,
                                "task_id": str(task["task_id"]),
                                "arm": arm_name,
                                "seed_idx": seed_idx,
                                "generations": gens,
                                "token_lens": token_lens,
                                "non_eos_token_lens": non_eos_lens,
                                "zero_token_eos": zero_eos,
                                "finish_reasons": finish_reasons,
                                "contains_think_token": ra2.a2_think_token_flags(gens, MODEL_KEY),
                            }
                            if benchmark == "mbpp_plus":
                                row_dict["raw_task_id"] = str(task["raw_task_id"])
                            else:
                                row_dict["unique_id"] = str(task["unique_id"])
                            rows.append(row_dict)

                        think_count = sum(sum(r["contains_think_token"]) for r in rows)
                        expected_prefill = (
                            total_prompt_tokens * k_rollouts * len(layer_indices) if arm_cfg["kind"] == "prefill" else 0
                        )
                        prefill_injected = int(inj.prefill_tokens_injected)
                        decode_injected = int(inj.decode_tokens_injected)
                        rsp_injected = int(getattr(inj, "rsp_tokens_injected", 0))
                        inject_events = int(getattr(inj, "inject_events", 0))

                        if rsp_injected != 0:
                            raise RuntimeError(f"Unexpected RSP tokens on A4 {benchmark} {run_name}: {rsp_injected}")
                        if decode_injected != 0:
                            raise RuntimeError(f"Decode hook leakage on A4 {benchmark} {run_name}: {decode_injected}")
                        if prefill_injected != expected_prefill:
                            raise RuntimeError(
                                f"Prefill token conservation failed on A4 {benchmark} {run_name}: "
                                f"injected={prefill_injected} expected={expected_prefill}"
                            )

                        realized_kl0 = (
                            float(dose_doc["measurements"][arm_cfg["dose_key"]]["mean_kl0"])
                            if arm_cfg["dose_key"] is not None
                            else 0.0
                        )
                        sp_meta = {**sampler_cfg, "extra_stop_tokens": list(extra_stops)}
                        meta = {
                            "model_id": MODEL_ID,
                            "model_revision": model_rev,
                            "exp_family": exp_family,
                            "benchmark": benchmark,
                            "arm": arm_name,
                            "seed_idx": seed_idx,
                            "prompt_ids": prompt_ids,
                            "p_perp": False,
                            "dtype": str(cfg["dtype"]),
                            "enforce_eager": bool(vexec["enforce_eager"]),
                            "cudagraph_mode": vexec.get("cudagraph_mode"),
                            "max_num_seqs": int(resolved_max_num_seqs),
                            "protocol_version": pca4.A4_PROTOCOL_VERSION,
                            "protocol_config_sha256": lock2_sha,
                            "parent_lock2_sha256": lock2_sha,
                            "parent_a2_sha256": a2_sha,
                            "protocol_config_a4_sha256": a4_sha,
                            "calibration_dose": dose,
                            "realized_kl0": realized_kl0,
                            "realized_kl0_nats": realized_kl0,
                            "z0_max_logit_diff": float(dose_doc["z0_max_logit_diff"]),
                            "sampling_params": sp_meta,
                            "layer_indices": list(layer_indices),
                            "latent_dim": pc.LATENT_DIM,
                            "prefill_tokens_injected": prefill_injected,
                            "expected_prefill_tokens": int(expected_prefill),
                            "decode_tokens_injected": decode_injected,
                            "rsp_tokens_injected": rsp_injected,
                            "inject_events": inject_events,
                            "empty_generations": int(empty_count),
                            "zero_token_eos_generations": int(zero_eos_count),
                            "total_generations": int(total_gens),
                            "empty_rate": round(empty_count / total_gens, 6),
                            "zero_token_eos_rate": round(zero_eos_count / total_gens, 6),
                            "think_token_generations": int(think_count),
                            "elapsed_s": round(time.monotonic() - t0, 2),
                        }
                        pca4.validate_a4_run_meta(meta, benchmark=benchmark, arm_name=arm_name)
                        cm.write_jsonl_gz_atomic(gen_dir / f"{run_name}.jsonl.gz", rows)
                        cm.write_json_atomic(gen_dir / f"{run_name}.meta.json", meta)
                        print(
                            f"a4_gen benchmark={benchmark} run={run_name} empty={empty_count}/{total_gens} "
                            f"zero_eos={zero_eos_count}/{total_gens} think={think_count} "
                            f"elapsed_s={meta['elapsed_s']:.1f}",
                            flush=True,
                        )
            finally:
                pf._release_vllm_engine(llm, inj)

    if args.stage in ("all", "verify"):
        require_mv = benchmark == "math500" and not bool(getattr(args, "allow_fallback", False))
        mv_ver = _pkg_version("math-verify")
        sympy_ver = _pkg_version("sympy")
        if require_mv and mv_ver is None:
            raise RuntimeError(
                "math-verify is not installed; install `math-verify` before verifying MATH-500 "
                "(or pass --allow-fallback for local fallback-only tests)"
            )

        task_map = {str(t["task_id"]): t for t in tasks}
        workers = min(8, os.cpu_count() or 4)
        math_pool: concurrent.futures.ProcessPoolExecutor | None = (
            concurrent.futures.ProcessPoolExecutor(
                max_workers=workers,
                mp_context=multiprocessing.get_context("spawn"),
            )
            if benchmark == "math500"
            else None
        )
        try:
            for entry in runs:
                arm_name = str(entry["arm"])
                seed_idx = int(entry["seed_idx"])
                run_name = f"{arm_name}_s{seed_idx}"
                gen_path = gen_dir / f"{run_name}.jsonl.gz"
                meta_path = gen_dir / f"{run_name}.meta.json"
                if not _is_valid_a4_gen_run(
                    gen_path,
                    meta_path,
                    benchmark=benchmark,
                    arm_name=arm_name,
                    expected_seed_idx=seed_idx,
                    expected_prompt_ids=prompt_ids,
                ):
                    continue
                ver_path = ver_dir / f"{run_name}.jsonl.gz"
                if cm.is_complete_jsonl_any(ver_path, len(tasks)):
                    if benchmark != "math500" or not require_mv:
                        continue
                    existing_vrows = cm.read_jsonl_any(ver_path)
                    if all(vr.get("require_math_verify") is True for vr in existing_vrows):
                        continue
                tv = time.monotonic()
                rows = cm.read_jsonl_any(gen_path)
                if benchmark == "mbpp_plus":
                    with concurrent.futures.ThreadPoolExecutor(max_workers=workers) as pool:
                        vrows = list(pool.map(csk._verify_single_mbpp_task, [(r, task_map[r["task_id"]]) for r in rows]))
                    vrows.sort(key=lambda item: int(item["idx"]))
                    cm.write_jsonl_gz_atomic(ver_path, vrows)
                    p1 = sum(x["p1_plus"] for x in vrows) / len(vrows)
                    p8 = sum(x["p8_plus"] for x in vrows) / len(vrows)
                    ast_d = sum(x["dist_ast_plus"] for x in vrows) / len(vrows)
                    print(
                        f"a4_verify benchmark=mbpp_plus run={run_name} pass1_plus={p1 * 100:.2f} "
                        f"pass8_plus={p8 * 100:.2f} dist_ast_plus={ast_d:.3f} elapsed_s={time.monotonic() - tv:.1f}",
                        flush=True,
                    )
                else:
                    assert math_pool is not None
                    vrows = list(
                        math_pool.map(
                            _verify_single_math500_task,
                            [(r, task_map[r["task_id"]], require_mv) for r in rows],
                        )
                    )
                    vrows.sort(key=lambda item: int(item["idx"]))
                    cm.write_jsonl_gz_atomic(ver_path, vrows)
                    p1 = sum(x["p1"] for x in vrows) / len(vrows)
                    p8 = sum(x["p8"] for x in vrows) / len(vrows)
                    l45 = [x for x in vrows if int(x["level"]) >= 4]
                    p1_45 = sum(x["p1"] for x in l45) / len(l45) if l45 else 0.0
                    p8_45 = sum(x["p8"] for x in l45) / len(l45) if l45 else 0.0
                    print(
                        f"a4_verify benchmark=math500 run={run_name} pass1={p1 * 100:.2f} pass8={p8 * 100:.2f} "
                        f"L45_p1={p1_45 * 100:.2f} L45_p8={p8_45 * 100:.2f} elapsed_s={time.monotonic() - tv:.1f}",
                        flush=True,
                    )
        finally:
            if math_pool is not None:
                math_pool.shutdown(wait=True)

        if benchmark == "math500":
            mcounts = _collect_all_math500_method_counts(ver_dir)
            non_empty_boxed = sum(v for k, v in mcounts.items() if k != "none_boxed")
            if require_mv and non_empty_boxed > 0 and mcounts.get("math_verify", 0) <= 0:
                raise RuntimeError(
                    f"MATH-500 verification recorded 0 math_verify grades across {non_empty_boxed} boxed answers "
                    f"(method_counts={mcounts})"
                )
            cm.write_json_atomic(
                ver_dir / "verify_meta.json",
                {
                    "benchmark": "math500",
                    "math_verify_version": mv_ver,
                    "sympy_version": sympy_ver,
                    "require_math_verify": require_mv,
                    "method_counts": mcounts,
                    "protocol_config_a4_sha256": a4_sha,
                },
            )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Amendment A4 Inkling-2-Mini MBPP+ and MATH-500 runner")
    parser.add_argument("--benchmark", type=str, required=True, choices=["mbpp_plus", "math500"])
    parser.add_argument(
        "--stage",
        type=str,
        default="all",
        choices=["all", "dose_transfer", "gen", "verify", "summarize"],
    )
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--shard-idx", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--allow-fallback", action="store_true")
    parser.add_argument("--check", action="store_true")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    run_a4_benchmark(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
