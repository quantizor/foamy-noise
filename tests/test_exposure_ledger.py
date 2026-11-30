from __future__ import annotations

import gzip
import json
from pathlib import Path

import pytest

from foamy_noise import exposure_ledger

FIX_LINE = (
    "Fix: add a .meta.json (keys model_id, benchmark, prompt_ids) to each folder, "
    "or an entry to exposure_ledger_overrides.json."
)
UNACCOUNTED_HEAD = "Unaccounted run folders: each has artifacts but no resolvable model or benchmark."


def write_json(path: Path, document) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(document), encoding="utf-8")


def write_rows(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")


def run_cli(tmp_path: Path, capsys, *args: str) -> tuple[int, str, str]:
    code = exposure_ledger.main(["--pilot-dir", str(tmp_path), *args])
    captured = capsys.readouterr()
    return code, captured.out, captured.err


def curated_rows(*indices: int) -> list[dict]:
    return [{"id": f"curated-{i}", "arm": "stock"} for i in indices]


def test_prompt_ids_compress_into_ranges_per_benchmark():
    assert exposure_ledger.format_ranges("noveltybench", {"wildchat": set(range(100, 200)), "curated": set(range(0, 100))}) == (
        "curated[0:100], wildchat[100:200]"
    )
    assert exposure_ledger.format_ranges("noveltybench", {"curated": {0, 1, 2, 5, 9, 10}}) == (
        "curated[0:3], curated[5], curated[9:11]"
    )
    assert exposure_ledger.format_ranges("humaneval_plus", {"HumanEval/": set(range(164))}) == "HumanEval/0-163"
    assert exposure_ledger.format_ranges("mbpp_plus", {"": {2, 3, 4, 6, 9, 10}}) == "2-4,6,9-10"


@pytest.mark.parametrize(
    ("model_id", "family"),
    [
        ("Qwen/Qwen3.5-9B", "qwen3.5-9b"),
        ("mlx-community/Qwen3.5-9B-4bit", "qwen3.5-9b"),
        ("mlx-community/Falcon3-Mamba-7B-Instruct-4bits", "falcon3-mamba-7b-instruct"),
        ("tiiuae/Falcon3-Mamba-7B-Instruct", "falcon3-mamba-7b-instruct"),
        ("mlx-community/Inkling-2-Mini-4bit", "inkling-2-mini"),
        ("thinkingmachines/Inkling-2-Mini", "inkling-2-mini"),
        ("someone/Model-7B-Instruct-bf16", "model-7b-instruct"),
        ("someone/Model-7B-Instruct-8bit-mlx", "model-7b-instruct"),
        ("Qwen/Qwen2.5-7B-Instruct", "qwen2.5-7b-instruct"),
    ],
)
def test_model_ids_across_quantizations_share_one_family_key(model_id, family):
    assert exposure_ledger.family_key(model_id) == family


def test_table_groups_runs_under_model_family_and_benchmark(tmp_path, capsys):
    write_json(tmp_path / "colab/runs/run_a/calibration.json", {"model": "Qwen/Qwen3.5-9B"})
    write_rows(
        tmp_path / "colab/runs/run_a/scores/stock.jsonl",
        [
            *curated_rows(0, 1, 2),
            {"id": "WildChat-" + "a" * 32, "split": "wildchat", "idx": 100},
            {"id": "WildChat-" + "b" * 32, "split": "wildchat", "idx": 101},
        ],
    )
    write_json(tmp_path / "bench_9b/runs/run_b/calibration.json", {"model": "mlx-community/Qwen3.5-9B-4bit"})
    write_rows(tmp_path / "bench_9b/runs/run_b/generations_stock.jsonl", curated_rows(5))
    write_json(tmp_path / "bench_9b/runs/run_c/summary.json", {"model": "mlx-community/Qwen3.5-9B-4bit"})
    write_rows(
        tmp_path / "bench_9b/runs/run_c/generations_stock.jsonl",
        [{"task_id": f"HumanEval/{i}", "arm": "stock"} for i in range(4)],
    )

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "qwen3.5-9b (Qwen/Qwen3.5-9B, mlx-community/Qwen3.5-9B-4bit)\n"
        "  humaneval_plus: HumanEval/0-3\n"
        "    bench_9b/runs/run_c: HumanEval/0-3\n"
        "  noveltybench: curated[0:3], curated[5], wildchat[100:102]\n"
        "    bench_9b/runs/run_b: curated[5]\n"
        "    colab/runs/run_a: curated[0:3], wildchat[100:102]\n"
    )


def test_benchmark_is_inferred_from_each_id_shape(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/shapes/summary.json", {"model_id": "org/Model-1B"})
    write_rows(
        tmp_path / "bench_9b/runs/shapes/generations.jsonl",
        [
            {"id": "curated-7"},
            {"id": "wildchat-250"},
            {"task_id": "HumanEval/12"},
            {"id": "gsm_3"},
        ],
    )

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "model-1b (org/Model-1B)\n"
        "  gsm8k: gsm_3\n"
        "    bench_9b/runs/shapes: gsm_3\n"
        "  humaneval_plus: HumanEval/12\n"
        "    bench_9b/runs/shapes: HumanEval/12\n"
        "  noveltybench: curated[7], wildchat[250]\n"
        "    bench_9b/runs/shapes: curated[7], wildchat[250]\n"
    )


def test_hashed_wildchat_ids_take_their_index_from_a_sibling_file(tmp_path, capsys):
    write_json(tmp_path / "colab/runs/sweep/calibration.json", {"model": "org/Model-1B"})
    hashed = [f"WildChat-{c * 32}" for c in "abc"]
    write_rows(
        tmp_path / "colab/runs/sweep/scores/stock.jsonl",
        [{"id": h, "split": "wildchat", "idx": 100 + i} for i, h in enumerate(hashed)],
    )
    write_rows(tmp_path / "colab/runs/sweep/partitions/stock.jsonl", [{"id": h, "generations": []} for h in hashed])

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "model-1b (org/Model-1B)\n"
        "  noveltybench: wildchat[100:103]\n"
        "    colab/runs/sweep: wildchat[100:103]\n"
    )


def test_hashed_wildchat_ids_with_no_index_anywhere_leave_the_folder_unaccounted(tmp_path, capsys):
    write_json(tmp_path / "colab/runs/sweep/calibration.json", {"model": "org/Model-1B"})
    write_rows(tmp_path / "colab/runs/sweep/partitions/stock.jsonl", [{"id": "WildChat-" + "a" * 32, "generations": []}])

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, out) == (1, "")
    assert err == (
        f"{UNACCOUNTED_HEAD}\n"
        f"  colab/runs/sweep: ids with no number in them: WildChat-{'a' * 32}\n"
        f"  colab/runs/sweep: no benchmark found\n"
        f"{FIX_LINE}\n"
    )


def test_calibration_ranges_written_in_json_text_count_as_exposure(tmp_path, capsys):
    write_json(
        tmp_path / "colab/runs/gate/gate_metadata.json",
        {"source": "Gate on org/Model-1B (wildchat[0:32] calibration, n=200 eval)", "model": "org/Model-1B"},
    )
    write_json(tmp_path / "colab/runs/gate/probe.json", {"model_id": "org/Model-1B", "probe_split": "wildchat[32:64]"})

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "model-1b (org/Model-1B)\n"
        "  noveltybench: wildchat[0:64]\n"
        "    colab/runs/gate: wildchat[0:64]\n"
    )


def test_override_supplies_model_benchmark_and_unlisted_calibration_ids(tmp_path, capsys):
    write_rows(tmp_path / "bench_9b/runs/numeric/generations.jsonl", [{"id": "0"}, {"id": "1"}, {"id": "2"}])
    write_json(tmp_path / "bench_9b/runs/calibrated/summary.json", {"model": "x/Other-3B"})
    write_rows(tmp_path / "bench_9b/runs/calibrated/generations.jsonl", curated_rows(0, 10))
    write_json(
        tmp_path / "exposure_ledger_overrides.json",
        {
            "bench_9b/runs/numeric": {
                "model": "mlx-community/Model-1B-4bit",
                "benchmark": "aime25",
                "evidence": ["foamy_pilot/bench_9b/run_aime25.py:46"],
            },
            "bench_9b/runs/calibrated": {
                "model": "x/Other-3B",
                "benchmark": "noveltybench",
                "evidence": "foamy_pilot/bench_9b/run_x.py:9",
                "extra_prompt_ids": ["curated-1", "curated-2"],
            },
        },
    )

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "model-1b (mlx-community/Model-1B-4bit)\n"
        "  aime25: 0-2\n"
        "    bench_9b/runs/numeric: 0-2\n"
        "other-3b (x/Other-3B)\n"
        "  noveltybench: curated[0:3], curated[10]\n"
        "    bench_9b/runs/calibrated: curated[0:3], curated[10]\n"
    )


def test_override_model_that_contradicts_the_artifacts_leaves_the_folder_unaccounted(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/clash/calibration.json", {"model": "org/Model-1B"})
    write_rows(tmp_path / "bench_9b/runs/clash/generations.jsonl", curated_rows(0))
    write_json(
        tmp_path / "exposure_ledger_overrides.json",
        {"bench_9b/runs/clash": {"model": "org/Different-9B", "evidence": "foamy_pilot/bench_9b/run_x.py:1"}},
    )

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, out) == (1, "")
    assert err == (
        f"{UNACCOUNTED_HEAD}\n"
        "  bench_9b/runs/clash: override model org/Different-9B contradicts the model(s) in the artifacts: org/Model-1B\n"
        f"{FIX_LINE}\n"
    )


def test_override_entry_without_evidence_is_rejected(tmp_path, capsys):
    write_rows(tmp_path / "bench_9b/runs/numeric/generations.jsonl", [{"id": "0"}])
    write_json(tmp_path / "exposure_ledger_overrides.json", {"bench_9b/runs/numeric": {"model": "org/Model-1B", "benchmark": "aime25"}})

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, out) == (2, "")
    assert err == (
        "error: exposure_ledger_overrides.json entry 'bench_9b/runs/numeric' needs an 'evidence' field "
        "naming the file:line it was derived from\n"
    )


def test_meta_json_contract_needs_no_override(tmp_path, capsys):
    write_json(
        tmp_path / "colab/runs/rev2/protocol.meta.json",
        {"model_id": "org/Model-1B", "benchmark": "humaneval_plus", "prompt_ids": ["HumanEval/0", "HumanEval/1", "HumanEval/5"]},
    )

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "model-1b (org/Model-1B)\n"
        "  humaneval_plus: HumanEval/0-1,5\n"
        "    colab/runs/rev2: HumanEval/0-1,5\n"
    )


def test_meta_json_missing_a_key_leaves_the_folder_unaccounted(tmp_path, capsys):
    write_json(tmp_path / "colab/runs/rev2/protocol.meta.json", {"model_id": "org/Model-1B", "benchmark": "humaneval_plus"})

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, out) == (1, "")
    assert err == (
        f"{UNACCOUNTED_HEAD}\n"
        "  colab/runs/rev2: colab/runs/rev2/protocol.meta.json lacks the key(s) prompt_ids\n"
        "  colab/runs/rev2: no model found\n"
        "  colab/runs/rev2: no benchmark found\n"
        f"{FIX_LINE}\n"
    )


def test_unaccounted_folder_exits_1_naming_the_folder_and_the_fix(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/known/calibration.json", {"model": "org/Model-1B"})
    write_rows(tmp_path / "bench_9b/runs/known/generations.jsonl", curated_rows(0))
    write_rows(tmp_path / "colab/runs/mystery/verdicts.jsonl", [{"id": "1"}, {"id": "2"}])

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, out) == (1, "")
    assert err == (
        f"{UNACCOUNTED_HEAD}\n"
        "  colab/runs/mystery: no model found\n"
        "  colab/runs/mystery: ids with no known benchmark: 1, 2\n"
        f"{FIX_LINE}\n"
    )


def test_check_untouched_exits_0_when_no_exposure_intersects(tmp_path, capsys):
    write_json(tmp_path / "colab/runs/gate/calibration.json", {"model": "Qwen/Qwen3.5-9B"})
    write_rows(tmp_path / "colab/runs/gate/scores/stock.jsonl", curated_rows(0, 1) + [{"id": "WildChat-" + "a" * 32, "idx": 199}])

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "Qwen/Qwen3.5-9B", "noveltybench", "wildchat[200:500]")

    assert (code, err) == (0, "")
    assert out == "untouched: Qwen/Qwen3.5-9B noveltybench wildchat[200:500] (no exposure recorded in 1 run folders)\n"


def test_check_untouched_exits_1_listing_the_intersecting_runs(tmp_path, capsys):
    write_json(tmp_path / "colab/runs/gate/calibration.json", {"model": "Qwen/Qwen3.5-9B"})
    write_rows(
        tmp_path / "colab/runs/gate/scores/stock.jsonl",
        [{"id": f"WildChat-{i:032x}", "split": "wildchat", "idx": 100 + i} for i in range(100)],
    )
    write_json(tmp_path / "colab/runs/other/calibration.json", {"model": "Qwen/Qwen3.5-9B"})
    write_rows(tmp_path / "colab/runs/other/scores/stock.jsonl", curated_rows(3))

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "Qwen/Qwen3.5-9B", "noveltybench", "wildchat[150:250]")

    assert (code, err) == (1, "")
    assert out == (
        "exposed: Qwen/Qwen3.5-9B noveltybench wildchat[150:250] intersects recorded exposure in 1 run folder:\n"
        "  colab/runs/gate: wildchat[150:200]\n"
    )


def test_check_untouched_counts_exposure_under_any_quantization(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/quantized/calibration.json", {"model": "mlx-community/Qwen3.5-9B-4bit"})
    write_rows(tmp_path / "bench_9b/runs/quantized/generations.jsonl", curated_rows(10, 11))

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "Qwen/Qwen3.5-9B", "noveltybench", "curated[0:100]")

    assert (code, err) == (1, "")
    assert out == (
        "exposed: Qwen/Qwen3.5-9B noveltybench curated[0:100] intersects recorded exposure in 1 run folder:\n"
        "  bench_9b/runs/quantized: curated[10:12]\n"
    )


def test_check_untouched_ignores_other_models_and_benchmarks(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/other_model/calibration.json", {"model": "org/Other-1B"})
    write_rows(tmp_path / "bench_9b/runs/other_model/generations.jsonl", curated_rows(10))
    write_json(tmp_path / "bench_9b/runs/other_bench/calibration.json", {"model": "Qwen/Qwen3.5-9B"})
    write_rows(tmp_path / "bench_9b/runs/other_bench/generations.jsonl", [{"task_id": "HumanEval/10"}])

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "Qwen/Qwen3.5-9B", "noveltybench", "curated[0:100]")

    assert (code, err) == (0, "")
    assert out == "untouched: Qwen/Qwen3.5-9B noveltybench curated[0:100] (no exposure recorded in 2 run folders)\n"


def test_check_untouched_refuses_to_prove_anything_while_a_folder_is_unaccounted(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/known/calibration.json", {"model": "Qwen/Qwen3.5-9B"})
    write_rows(tmp_path / "bench_9b/runs/known/generations.jsonl", curated_rows(0))
    write_rows(tmp_path / "colab/runs/mystery/verdicts.jsonl", [{"id": "1"}])

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "Qwen/Qwen3.5-9B", "noveltybench", "wildchat[200:500]")

    assert (code, out) == (1, "")
    assert err == (
        f"{UNACCOUNTED_HEAD}\n"
        "  colab/runs/mystery: no model found\n"
        "  colab/runs/mystery: ids with no known benchmark: 1\n"
        f"{FIX_LINE}\n"
    )


def test_check_untouched_reads_ranges_for_non_noveltybench_benchmarks(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/he/summary.json", {"model": "mlx-community/Qwen3.5-9B-4bit"})
    write_rows(tmp_path / "bench_9b/runs/he/generations.jsonl", [{"task_id": f"HumanEval/{i}"} for i in range(0, 50)])

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "Qwen/Qwen3.5-9B", "humaneval_plus", "HumanEval/40-163")

    assert (code, err) == (1, "")
    assert out == (
        "exposed: Qwen/Qwen3.5-9B humaneval_plus HumanEval/40-163 intersects recorded exposure in 1 run folder:\n"
        "  bench_9b/runs/he: HumanEval/40-49\n"
    )


def test_unreadable_range_is_a_usage_error(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/known/calibration.json", {"model": "Qwen/Qwen3.5-9B"})
    write_rows(tmp_path / "bench_9b/runs/known/generations.jsonl", curated_rows(0))

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "Qwen/Qwen3.5-9B", "noveltybench", "wildchat 200 to 500")

    assert (code, out) == (2, "")
    assert err == (
        "error: cannot read range 'wildchat 200 to 500' for noveltybench; write it like wildchat[200:500] or curated[7]\n"
    )


def test_model_and_benchmark_filters_narrow_the_table_across_quantizations(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/a/summary.json", {"model": "mlx-community/Qwen3.5-9B-4bit"})
    write_rows(tmp_path / "bench_9b/runs/a/generations.jsonl", curated_rows(0) + [{"task_id": "HumanEval/0"}])
    write_json(tmp_path / "bench_9b/runs/b/summary.json", {"model": "org/Other-1B"})
    write_rows(tmp_path / "bench_9b/runs/b/generations.jsonl", curated_rows(4))

    code, out, err = run_cli(tmp_path, capsys, "--model", "Qwen/Qwen3.5-9B", "--benchmark", "humaneval_plus")

    assert (code, err) == (0, "")
    assert out == (
        "qwen3.5-9b (mlx-community/Qwen3.5-9B-4bit)\n"
        "  humaneval_plus: HumanEval/0\n"
        "    bench_9b/runs/a: HumanEval/0\n"
    )


def test_json_form_lists_raw_model_ids_and_runs_per_benchmark(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/a/summary.json", {"model": "mlx-community/Qwen3.5-9B-4bit"})
    write_rows(tmp_path / "bench_9b/runs/a/generations.jsonl", curated_rows(0, 1))

    code, out, err = run_cli(tmp_path, capsys, "--json")

    assert (code, err) == (0, "")
    assert json.loads(out) == {
        "models": {
            "qwen3.5-9b": {
                "benchmarks": {
                    "noveltybench": {
                        "prompt_ids": "curated[0:2]",
                        "runs": {"bench_9b/runs/a": "curated[0:2]"},
                    }
                },
                "model_ids": ["mlx-community/Qwen3.5-9B-4bit"],
            }
        }
    }


def test_run_folders_nested_in_a_runs_container_are_separate_runs(tmp_path, capsys):
    write_json(tmp_path / "colab/runs/phase_runs/first/summary.json", {"model": "org/Model-1B"})
    write_rows(tmp_path / "colab/runs/phase_runs/first/generations.jsonl", curated_rows(0))
    write_json(tmp_path / "colab/runs/phase_runs/loose.json", {"model": "org/Model-1B", "split": "curated[5:7]"})

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "model-1b (org/Model-1B)\n"
        "  noveltybench: curated[0], curated[5:7]\n"
        "    colab/runs/phase_runs/first: curated[0]\n"
        "    colab/runs/phase_runs/loose.json: curated[5:7]\n"
    )


def test_missing_run_roots_are_a_usage_error(tmp_path, capsys):
    code, out, err = run_cli(tmp_path, capsys)

    assert (code, out) == (2, "")
    assert err == f"error: no run folders found under {tmp_path.resolve()}; expected colab/runs or bench_9b/runs\n"


def test_gzip_compressed_rows_are_read(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/zipped/summary.json", {"model": "org/Model-1B"})
    path = tmp_path / "bench_9b/runs/zipped/generations.jsonl.gz"
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        handle.write(json.dumps({"id": "curated-4"}) + "\n")

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "model-1b (org/Model-1B)\n"
        "  noveltybench: curated[4]\n"
        "    bench_9b/runs/zipped: curated[4]\n"
    )


def test_run_that_records_no_prompt_ids_counts_as_exposed_to_the_whole_benchmark(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/only/summary.json", {"note": "no ids here"})
    write_json(
        tmp_path / "exposure_ledger_overrides.json",
        {
            "bench_9b/runs/only": {
                "model": "mlx-community/Model-1B-4bit",
                "benchmark": "humaneval_plus",
                "evidence": "foamy_pilot/bench_9b/run_x.py:1",
            }
        },
    )

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "org/Model-1B", "humaneval_plus", "HumanEval/0-163")

    assert (code, err) == (1, "")
    assert out == (
        "exposed: org/Model-1B humaneval_plus HumanEval/0-163 intersects recorded exposure in 1 run folder:\n"
        "  bench_9b/runs/only: prompt ids not recorded\n"
    )

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "model-1b (mlx-community/Model-1B-4bit)\n"
        "  humaneval_plus: prompt ids not recorded\n"
        "    bench_9b/runs/only: prompt ids not recorded\n"
    )


def test_meta_json_with_an_empty_prompt_id_list_counts_as_exposed_to_the_whole_benchmark(tmp_path, capsys):
    write_json(
        tmp_path / "colab/runs/rev2/protocol.meta.json",
        {"model_id": "org/Model-1B", "benchmark": "noveltybench", "prompt_ids": []},
    )

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "org/Model-1B", "noveltybench", "wildchat[200:500]")

    assert (code, err) == (1, "")
    assert out == (
        "exposed: org/Model-1B noveltybench wildchat[200:500] intersects recorded exposure in 1 run folder:\n"
        "  colab/runs/rev2: prompt ids not recorded\n"
    )


def test_unrecorded_run_beside_recorded_runs_is_listed_with_them(tmp_path, capsys):
    write_json(tmp_path / "bench_9b/runs/recorded/summary.json", {"model": "org/Model-1B"})
    write_rows(tmp_path / "bench_9b/runs/recorded/generations.jsonl", [{"task_id": "HumanEval/0"}, {"task_id": "HumanEval/1"}])
    write_json(
        tmp_path / "colab/runs/silent/silent.meta.json",
        {"model_id": "org/Model-1B", "benchmark": "humaneval_plus", "prompt_ids": []},
    )

    code, out, err = run_cli(tmp_path, capsys)

    assert (code, err) == (0, "")
    assert out == (
        "model-1b (org/Model-1B)\n"
        "  humaneval_plus: HumanEval/0-1, prompt ids not recorded\n"
        "    bench_9b/runs/recorded: HumanEval/0-1\n"
        "    colab/runs/silent: prompt ids not recorded\n"
    )

    code, out, err = run_cli(tmp_path, capsys, "--check-untouched", "org/Model-1B", "humaneval_plus", "HumanEval/100-163")

    assert (code, err) == (1, "")
    assert out == (
        "exposed: org/Model-1B humaneval_plus HumanEval/100-163 intersects recorded exposure in 1 run folder:\n"
        "  colab/runs/silent: prompt ids not recorded\n"
    )


def test_math500_digit_bearing_prefix_queries_detect_exposure(tmp_path, capsys):
    write_json(
        tmp_path / "colab/runs/rev2_a4_runs/math500/generations/stock_pp0_s0.meta.json",
        {
            "model_id": "thinkingmachines/Inkling-2-Mini",
            "benchmark": "math500",
            "prompt_ids": ["math500-000", "math500-007", "math500-500"],
        },
    )

    for query in ("math500-007", "math500-0-499", "math500-500", "0-10"):
        code, out, err = run_cli(
            tmp_path, capsys, "--check-untouched", "thinkingmachines/Inkling-2-Mini", "math500", query
        )
        assert (code, err) == (1, ""), f"query={query!r} should report exposed, got code={code} out={out!r}"
        assert "colab/runs/rev2_a4_runs/math500" in out

    code, out, err = run_cli(
        tmp_path, capsys, "--check-untouched", "thinkingmachines/Inkling-2-Mini", "math500", "math500-10-20"
    )
    assert (code, err) == (0, "")
    assert "untouched:" in out

    code, out, err = run_cli(
        tmp_path, capsys, "--check-untouched", "thinkingmachines/Inkling-2-Mini", "math500", "math500-50-10"
    )
    assert code == 2
    assert "inverted range piece" in err

    code, out, err = run_cli(
        tmp_path, capsys, "--check-untouched", "thinkingmachines/Inkling-2-Mini", "math500", "math-0-499"
    )
    assert code == 2
    assert "unknown prefix 'math-'" in err
