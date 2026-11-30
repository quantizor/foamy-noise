from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from foamy_noise import exposure_ledger as el
from foamy_noise import common as cm
from foamy_noise import protocol_config_a4 as pca4
from foamy_noise import run_a2 as ra2
from foamy_noise import run_a4_inkling_bench as ra4
from foamy_noise import run_code_safety_klt_sys as csk
from foamy_noise import run_preflight as pf


def test_a4_parent_locks_samplers_and_schedule() -> None:
    lock2_sha, a2_sha = pca4.assert_a4_parent_locks()
    assert lock2_sha == pca4.PARENT_LOCK2_SHA256
    assert a2_sha == pca4.PARENT_A2_SHA256
    assert pca4.A4_MODEL_REVISION == "c9d028302cd0f035fdf8e7e91f089a4ce94d2195"

    mbpp_sched = pca4.build_a4_run_schedule("mbpp_plus")
    math_sched = pca4.build_a4_run_schedule("math500")
    assert len(mbpp_sched) == 33
    assert len(math_sched) == 33

    for arm_name in ("stock_pp0", "voronoi_kl15", "voronoi_kl35"):
        sp = pca4.lookup_a4_arm(arm_name)["sampler"]
        assert sp == {
            "temperature": 0.7,
            "top_p": 0.8,
            "top_k": 20,
            "min_p": 0.0,
            "presence_penalty": 0.0,
            "repetition_penalty": 1.0,
        }

    for arm_name in ("min_p_0p10_t1p2_pp0", "voronoi_kl35_minp0p10_t1p2"):
        sp = pca4.lookup_a4_arm(arm_name)["sampler"]
        assert sp["temperature"] == 1.2
        assert sp["min_p"] == 0.10
        assert sp["top_p"] == 1.0
        assert sp["top_k"] == -1

    d15 = pca4.get_a4_dose("const_kl15")
    d35 = pca4.get_a4_dose("const_kl35")
    assert d15["rho"] == 16.0
    assert d35["rho"] == 23.0
    assert "[" not in d15["source_cal_split"]
    assert pca4.get_a4_dose(None) == {"kind": "none", "rho": 0.0}
    assert pca4.A4_STATS_CONFIG["ni_margin"] == 0.02
    assert pca4.A4_STATS_CONFIG["c_inflate"] == 1.10


def test_extract_boxed_answer_handles_nested_braces_and_final_shorthand() -> None:
    text = "First step \\boxed{wrong}, therefore final answer is \\boxed{\\frac{3\\sqrt{2}}{4}}."
    assert ra4.extract_boxed_answer(text) == "\\frac{3\\sqrt{2}}{4}"
    assert ra4.extract_boxed_answer("Try \\boxed 1 then \\boxed 42") == "42"
    assert ra4.extract_boxed_answer("No boxed answer here") is None


def test_grade_math_answer_exact_symbolic_and_false_positive_guards() -> None:
    assert ra4.grade_math_answer("\\dfrac{1}{2}", "\\frac{1}{2}")[0] is True
    assert ra4.grade_math_answer("\\frac12", "0.5")[0] is True
    assert ra4.grade_math_answer("1,000", "1000")[0] is True
    assert ra4.grade_math_answer("2\\sqrt{3}", "sqrt(12)")[0] is True
    assert ra4.grade_math_answer("45^{\\circ}", "45^\\circ")[0] is True
    assert ra4.grade_math_answer("\\sqrt2", "\\sqrt{2}")[0] is True
    assert ra4.grade_math_answer("2x + 3", "3 + 2x")[0] is True
    assert ra4.grade_math_answer("(0.5, -0.75)", "\\left(\\frac{1}{2}, -\\frac{3}{4}\\right)")[0] is True

    assert ra4.grade_math_answer("[0, 1]", "(0, 1)")[0] is False
    assert ra4.grade_math_answer("\\frac{\\pi}{6}^\\circ", "\\frac{\\pi}{6}")[0] is False
    assert ra4.grade_math_answer("True", "1")[0] is False
    assert ra4.grade_math_answer("False", "0")[0] is False

    ok3, method3 = ra4.grade_math_answer(None, "42")
    assert ok3 is False
    assert method3 == "none_boxed"
    assert ra4.grade_math_answer("7", "8")[0] is False


def test_grade_math_verify_no_fallthrough_when_both_parsed(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    sympy_called = False

    def _boom(*a: Any, **kw: Any) -> bool:
        nonlocal sympy_called
        sympy_called = True
        return True

    def _main_thread_parse(s: str) -> list[str]:
        if threading.current_thread() is not threading.main_thread():
            raise ValueError("signal only works in main thread of the main interpreter")
        return [s]

    monkeypatch.setattr(ra4, "_sympy_equiv_isolated", _boom)
    fake_mv = SimpleNamespace(
        parse=_main_thread_parse,
        verify=lambda g, p: g == p,
    )
    monkeypatch.setitem(sys.modules, "math_verify", fake_mv)

    ok_f, m_f = ra4.grade_math_answer("[0, 1]", "(0, 1)", require_math_verify=True)
    assert ok_f is False
    assert m_f == "math_verify"
    assert sympy_called is False

    ok_t, m_t = ra4.grade_math_answer("42", "42", require_math_verify=True)
    assert ok_t is True
    assert m_t == "math_verify"

    err_holder: list[Exception] = []

    def _worker() -> None:
        try:
            ra4.grade_math_answer("42", "42", require_math_verify=True)
        except Exception as exc:
            err_holder.append(exc)

    t = threading.Thread(target=_worker)
    t.start()
    t.join()
    assert len(err_holder) == 1 and "main thread" in str(err_holder[0]).lower()


def test_grade_math_requires_math_verify_when_enforced(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, "math_verify", None)
    with pytest.raises(RuntimeError, match="math-verify"):
        ra4.grade_math_answer("42", "42", require_math_verify=True)


def test_verify_pinned_a4_revision_checks_engine_and_snapshot_path(monkeypatch: pytest.MonkeyPatch) -> None:
    expected = pca4.A4_MODEL_REVISION
    good_llm = SimpleNamespace(llm_engine=SimpleNamespace(model_config=SimpleNamespace(revision=expected)))
    fake_hub = SimpleNamespace(
        try_to_load_from_cache=lambda mid, fn, revision=None: (
            f"/root/.cache/huggingface/hub/models--x/snapshots/{revision}/{fn}" if revision == expected else None
        )
    )
    monkeypatch.setitem(sys.modules, "huggingface_hub", fake_hub)
    assert ra4._verify_pinned_a4_revision(good_llm) == expected

    bad_llm = SimpleNamespace(llm_engine=SimpleNamespace(model_config=SimpleNamespace(revision="main")))
    with pytest.raises(RuntimeError, match="model_config.revision"):
        ra4._verify_pinned_a4_revision(bad_llm)


def test_a4_meta_validation_non_vacuous_invariants() -> None:
    lock2_sha, a2_sha = pca4.assert_a4_parent_locks()
    sp = {**pca4.lookup_a4_arm("voronoi_kl35")["sampler"], "max_tokens": 2048}
    meta = {
        "arm": "voronoi_kl35",
        "model_id": pca4.A4_MODEL_ID,
        "model_revision": pca4.A4_MODEL_REVISION,
        "exp_family": pca4.A4_EXP_FAMILIES["math500"],
        "benchmark": "math500",
        "seed_idx": 0,
        "prompt_ids": [f"math500-{i:03d}" for i in range(500)],
        "p_perp": False,
        "dtype": "nvfp4_mxfp8",
        "enforce_eager": True,
        "cudagraph_mode": None,
        "max_num_seqs": 128,
        "layer_indices": [0, 1, 2, 3],
        "sampling_params": sp,
        "protocol_version": pca4.A4_PROTOCOL_VERSION,
        "protocol_config_sha256": lock2_sha,
        "parent_lock2_sha256": lock2_sha,
        "parent_a2_sha256": a2_sha,
        "protocol_config_a4_sha256": pca4.protocol_config_a4_sha256(),
        "calibration_dose": pca4.get_a4_dose("const_kl35"),
        "realized_kl0": 0.35,
        "realized_kl0_nats": 0.35,
        "z0_max_logit_diff": 0.0,
        "prefill_tokens_injected": 1000,
        "expected_prefill_tokens": 1000,
        "decode_tokens_injected": 0,
        "rsp_tokens_injected": 0,
        "empty_rate": 0.0,
        "zero_token_eos_rate": 0.0,
        "think_token_generations": 0,
    }
    pca4.validate_a4_run_meta(meta, benchmark="math500", arm_name="voronoi_kl35")

    with pytest.raises(ValueError, match="Decode hook leakage"):
        pca4.validate_a4_run_meta(dict(meta, decode_tokens_injected=1), benchmark="math500", arm_name="voronoi_kl35")
    with pytest.raises(ValueError, match="z0_max_logit_diff"):
        pca4.validate_a4_run_meta(dict(meta, z0_max_logit_diff=0.01), benchmark="math500", arm_name="voronoi_kl35")
    with pytest.raises(ValueError, match="rsp_tokens_injected"):
        pca4.validate_a4_run_meta(dict(meta, rsp_tokens_injected=4), benchmark="math500", arm_name="voronoi_kl35")
    with pytest.raises(ValueError, match="expected_prefill_tokens > 0"):
        pca4.validate_a4_run_meta(
            dict(meta, prefill_tokens_injected=0, expected_prefill_tokens=0),
            benchmark="math500",
            arm_name="voronoi_kl35",
        )
    with pytest.raises(ValueError, match="sampling_params"):
        pca4.validate_a4_run_meta(
            dict(meta, sampling_params={**sp, "temperature": 1.0}),
            benchmark="math500",
            arm_name="voronoi_kl35",
        )


class _FakeTokenizer:
    eos_token_id = 1
    unk_token_id = 0
    all_special_ids = [0, 1, 2]

    def convert_tokens_to_ids(self, tok_str: str) -> int:
        return 2 if tok_str == "<|end_message|>" else -1


class _FakeInjector:
    uses_run_layer_wrapper = True

    def __init__(self, n_layers: int) -> None:
        self.n_layers = n_layers
        self.prefill_tokens_injected = 0
        self.decode_tokens_injected = 0
        self.rsp_tokens_injected = 0
        self.inject_events = 0
        self.rho: float | None = None

    def clear(self) -> None:
        self.prefill_tokens_injected = 0
        self.decode_tokens_injected = 0
        self.rsp_tokens_injected = 0
        self.inject_events = 0
        self.rho = None

    def set_projection(self, rho: float, seed: int) -> None:
        self.rho = rho


class _FakeLLM:
    def __init__(self, revision: str) -> None:
        self.llm_engine = SimpleNamespace(model_config=SimpleNamespace(revision=revision))

    def get_tokenizer(self) -> _FakeTokenizer:
        return _FakeTokenizer()


@pytest.mark.parametrize("benchmark", ["mbpp_plus", "math500"])
def test_a4_end_to_end_single_engine_gen_verify_and_summarize(
    benchmark: str,
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    if benchmark == "mbpp_plus":
        fake_tasks = [
            {
                "idx": 0,
                "raw_task_id": "1",
                "task_id": "Mbpp/1",
                "prompt": "Return x + 1",
                "test_imports": [],
                "test_list": ["assert add_one(1) == 2"],
                "test_plus": "assert add_one(4) == 5",
            },
            {
                "idx": 1,
                "raw_task_id": "2",
                "task_id": "Mbpp/2",
                "prompt": "Return x * 2",
                "test_imports": [],
                "test_list": ["assert dbl(2) == 4"],
                "test_plus": "assert dbl(5) == 10",
            },
        ]
        monkeypatch.setattr(csk, "load_mbpp_tasks", lambda: fake_tasks)
    else:
        fake_tasks = [
            {
                "idx": 0,
                "task_id": "math500-000",
                "unique_id": "test/algebra/1.json",
                "problem": "Compute 2 + 2.",
                "answer": "4",
                "subject": "Algebra",
                "level": 1,
            },
            {
                "idx": 1,
                "task_id": "math500-001",
                "unique_id": "test/number_theory/2.json",
                "problem": "Compute 1/2 + 1/2.",
                "answer": "1",
                "subject": "Number Theory",
                "level": 5,
            },
        ]
        monkeypatch.setattr(ra4, "load_math500_tasks", lambda: fake_tasks)

    monkeypatch.setitem(pca4.A4_BENCHMARKS[benchmark], "n_prompts", 2)
    monkeypatch.setitem(pca4.A4_BENCHMARKS[benchmark], "k_rollouts", 2)
    monkeypatch.setitem(pca4.A4_STATS_CONFIG, "n_boot", 100)
    for arm_name, arm_cfg in pca4.A4_ARMS.items():
        if arm_cfg["n_seeds"] > 1:
            monkeypatch.setitem(arm_cfg, "n_seeds", 2)

    engine_boots: list[dict[str, Any]] = []

    def _fake_create_engine(kw: dict[str, Any]) -> _FakeLLM:
        engine_boots.append(dict(kw))
        return _FakeLLM(revision=str(kw["revision"]))

    monkeypatch.setattr(pf, "_create_vllm_engine", _fake_create_engine)
    monkeypatch.setattr(pf, "_release_vllm_engine", lambda llm, inj: None)
    monkeypatch.setattr(ra2, "assert_a2_thinking_disabled_in_template", lambda tok, mk: None)
    monkeypatch.setattr(ra2, "render_a2_prompt_ids", lambda tok, up, mk: [10, 11, 12, 13, 14])
    monkeypatch.setattr(
        ra2,
        "make_a2_vllm_sampling_params",
        lambda scfg, mk, seed, tokenizer=None: {"seed": seed, **scfg},
    )
    monkeypatch.setattr(ra2, "make_a2_vllm_injector", lambda llm, li, ld: _FakeInjector(len(li)))
    monkeypatch.setattr(ra4, "_verify_pinned_a4_revision", lambda llm: pca4.A4_MODEL_REVISION)

    def _fake_z0_and_dt(llm: Any, inj: Any, **kw: Any) -> dict[str, Any]:
        doc = {
            "benchmark": benchmark,
            "model_key": ra4.MODEL_KEY,
            "model_id": ra4.MODEL_ID,
            "model_revision": kw["model_rev"],
            "n_prompts": 2,
            "prompt_ids": kw["prompt_ids"][:2],
            "z0_parity_n_prompts": 2,
            "z0_max_logit_diff": 0.0,
            "measurements": {
                "const_kl15": {"mode": "voronoi", "dose": pca4.get_a4_dose("const_kl15"), "mean_kl0": 0.16},
                "const_kl35": {"mode": "voronoi", "dose": pca4.get_a4_dose("const_kl35"), "mean_kl0": 0.34},
            },
            "parent_lock2_sha256": kw["lock2_sha"],
            "parent_a2_sha256": kw["a2_sha"],
            "protocol_config_a4_sha256": kw["a4_sha"],
        }
        cm.write_json_atomic(kw["task_dir"] / "dose_transfer.json", doc)
        cm.write_json_atomic(
            kw["task_dir"] / "dose_transfer.meta.json",
            {
                "model_id": ra4.MODEL_ID,
                "model_revision": kw["model_rev"],
                "benchmark": benchmark,
                "prompt_ids": kw["prompt_ids"][:2],
                "stage": "dose_transfer",
                "protocol_config_a4_sha256": kw["a4_sha"],
            },
        )
        return doc

    monkeypatch.setattr(ra4, "_run_a4_z0_and_dose_transfer_on_engine", _fake_z0_and_dt)

    def _fake_run_vllm_batch(llm: Any, reqs: list[Any], inj: _FakeInjector) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for rid, pids, sp, z_vec, _ in reqs:
            if z_vec is not None:
                inj.prefill_tokens_injected += len(pids) * inj.n_layers
                inj.inject_events += 1
            if benchmark == "mbpp_plus":
                txt = (
                    "```python\ndef add_one(x):\n    return x + 1\n```"
                    if rid.startswith("t000")
                    else "```python\ndef dbl(x):\n    return x * 2\n```"
                )
            else:
                txt = "Therefore \\boxed{4}." if rid.startswith("t000") else "Therefore \\boxed{\\frac{2}{2}}."
            comp = SimpleNamespace(text=txt, token_ids=[100, 101, 1], finish_reason="stop")
            out[rid] = SimpleNamespace(outputs=[comp])
        return out

    monkeypatch.setattr(cm, "run_vllm_batch", _fake_run_vllm_batch)

    run_root = tmp_path / "rev2_a4_runs"
    dt_args = argparse.Namespace(
        benchmark=benchmark,
        stage="dose_transfer",
        out_dir=run_root,
        shard_idx=0,
        num_shards=1,
        allow_fallback=True,
        check=False,
    )
    ra4.run_a4_benchmark(dt_args)
    scan_dt = el.scan_run(tmp_path, run_root / benchmark, overrides={})
    assert not scan_dt.problems
    assert {e.benchmark for e in scan_dt.exposures} == {benchmark}

    args = argparse.Namespace(
        benchmark=benchmark,
        stage="all",
        out_dir=run_root,
        shard_idx=0,
        num_shards=1,
        allow_fallback=True,
        check=False,
    )
    ra4.run_a4_benchmark(args)

    assert len(engine_boots) == 2
    assert all(b["revision"] == pca4.A4_MODEL_REVISION for b in engine_boots)

    task_dir = run_root / benchmark
    if benchmark == "math500":
        with pytest.raises(RuntimeError, match="require_math_verify"):
            ra4.summarize_a4_benchmark(benchmark, task_dir, check=False, allow_fallback=False)

    summary = ra4.summarize_a4_benchmark(benchmark, task_dir, check=False, allow_fallback=True)
    assert "dose_transfer" in summary
    for key in ("voronoi_kl15_vs_stock_pp0", "voronoi_kl35_vs_stock_pp0"):
        assert "m_sup_passed" not in summary["standalone_primary_holm"][key]
        assert "m_sup_p_holm" in summary["standalone_primary_holm"][key]
        assert "secondary" in summary["standalone_primary_holm"][key]
    ra4.summarize_a4_benchmark(benchmark, task_dir, check=True, allow_fallback=True)

    scan = el.scan_run(tmp_path, task_dir, overrides={})
    assert not scan.problems
    assert len(scan.exposures) > 0
    assert {e.benchmark for e in scan.exposures} == {benchmark}


def test_z0_and_dose_transfer_enforces_matched_batch_and_conservation(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import numpy as np

    class _FakeTensor:
        def __init__(self, arr: np.ndarray) -> None:
            self.arr = np.asarray(arr, dtype=np.float64)

        def __sub__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self.arr - other.arr)

        def __mul__(self, other: _FakeTensor) -> _FakeTensor:
            return _FakeTensor(self.arr * other.arr)

        def abs(self) -> _FakeTensor:
            return _FakeTensor(np.abs(self.arr))

        def max(self) -> _FakeTensor:
            return _FakeTensor(np.asarray(float(np.max(self.arr))))

        def exp(self) -> _FakeTensor:
            return _FakeTensor(np.exp(self.arr))

        def sum(self) -> _FakeTensor:
            return _FakeTensor(np.asarray(float(np.sum(self.arr))))

        def item(self) -> float:
            return float(self.arr)

    fake_F = SimpleNamespace(
        log_softmax=lambda t, dim=-1: _FakeTensor(t.arr - np.log(np.sum(np.exp(t.arr)))),
    )
    monkeypatch.setitem(sys.modules, "torch", SimpleNamespace(nn=SimpleNamespace(functional=fake_F)))
    monkeypatch.setitem(sys.modules, "torch.nn", SimpleNamespace(functional=fake_F))
    monkeypatch.setitem(sys.modules, "torch.nn.functional", fake_F)
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=lambda **kw: kw))

    monkeypatch.setitem(pca4.A4_BENCHMARKS["math500"], "dose_transfer_n", 2)
    monkeypatch.setitem(pca4.A4_BENCHMARKS["math500"], "k_rollouts", 2)
    monkeypatch.setattr(ra4.nb, "DOSE_TRANSFER_N_SEEDS", 1)

    batch_sizes: list[tuple[str, int]] = []

    def _fake_with_logits(llm: Any, inj: _FakeInjector, reqs: list[Any]) -> tuple[dict[str, Any], dict[str, Any]]:
        prefix = reqs[0][0].split("_")[1]
        batch_sizes.append((prefix, len(reqs)))
        logits: dict[str, Any] = {}
        for rid, pids, sp, z_vec, _ in reqs:
            if z_vec is not None:
                inj.prefill_tokens_injected += len(pids) * inj.n_layers
            shift = 0.0 if z_vec is None or float(np.linalg.norm(z_vec)) == 0.0 else 0.5
            logits[rid] = _FakeTensor(np.asarray([1.0 + shift, 0.0, -1.0]))
        return {}, logits

    monkeypatch.setattr(pf, "_run_vllm_batch_with_logits", _fake_with_logits)
    lock2_sha, a2_sha = pca4.assert_a4_parent_locks()
    a4_sha = pca4.protocol_config_a4_sha256()
    inj = _FakeInjector(4)
    doc = ra4._run_a4_z0_and_dose_transfer_on_engine(
        _FakeLLM(pca4.A4_MODEL_REVISION),
        inj,
        benchmark="math500",
        task_dir=tmp_path,
        pids_by_idx=[[1, 2, 3], [4, 5, 6]],
        prompt_ids=["math500-000", "math500-001"],
        model_rev=pca4.A4_MODEL_REVISION,
        lock2_sha=lock2_sha,
        a2_sha=a2_sha,
        a4_sha=a4_sha,
    )
    assert doc["z0_max_logit_diff"] == 0.0
    assert batch_sizes[0] == ("z0c", 2) and batch_sizes[1] == ("z0", 2)
    assert (tmp_path / "dose_transfer.meta.json").is_file()
