from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from collections import defaultdict
from pathlib import Path
from typing import Any, NamedTuple

PILOT_DIR = Path(__file__).resolve().parent
RUN_ROOTS = ("colab/runs", "bench_9b/runs")
OVERRIDES_FILE = "exposure_ledger_overrides.json"
CONTAINER_SUFFIX = "_runs"
IGNORED_FILES = frozenset({"MANIFEST.json"})
META_SUFFIX = ".meta.json"
MODEL_KEYS = ("model", "model_id", "model_name")
NOVELTYBENCH = "noveltybench"
UNRECOGNIZED_SAMPLE_SIZE = 3
UNRECORDED_INDEX = -1
UNRECORDED_TEXT = "prompt ids not recorded"

ID_SHAPES = (
    (re.compile(r"curated-(\d+)", re.IGNORECASE), NOVELTYBENCH, "curated"),
    (re.compile(r"wildchat-(\d{1,6})", re.IGNORECASE), NOVELTYBENCH, "wildchat"),
    (re.compile(r"HumanEval/(\d+)"), "humaneval_plus", "HumanEval/"),
    (re.compile(r"Mbpp/(\d+)"), "mbpp_plus", "Mbpp/"),
    (re.compile(r"math500-(\d+)", re.IGNORECASE), "math500", "math500-"),
    (re.compile(r"gsm_(\d+)"), "gsm8k", "gsm_"),
)
HASHED_WILDCHAT_ID = re.compile(r"wildchat-[0-9a-f]{32}", re.IGNORECASE)
NUMBERED_ID = re.compile(r"(\D*)(\d+)")
RANGE_TEXT = re.compile(r"\b(curated|wildchat)\[(\d+):(\d+)\]", re.IGNORECASE)
HUMANEVAL_KEY = re.compile(r"HumanEval/\d+")
QUANTIZATION_SUFFIX = re.compile(r"[-_](?:\d+bits?|bf16|fp16|fp32|fp8|int4|int8|awq|gptq|gguf|mlx|q\d\w*)$")
DEFAULT_GROUP_BY_BENCHMARK = {
    "humaneval_plus": "HumanEval/",
    "mbpp_plus": "Mbpp/",
    "math500": "math500-",
    "gsm8k": "gsm_",
}


class LedgerError(Exception):
    pass


class Exposure(NamedTuple):
    model: str
    benchmark: str
    group: str
    index: int


class RunScan(NamedTuple):
    exposures: list[Exposure]
    problems: list[str]


class Overrides(NamedTuple):
    models: tuple[str, ...]
    benchmark: str | None
    extra_prompt_ids: tuple[str, ...]


class Ledger(NamedTuple):
    cells: dict[tuple[str, str], dict[str, Any]]
    unaccounted: dict[str, list[str]]
    run_count: int


def family_key(model_id: str) -> str:
    name = model_id.strip().split("/")[-1].lower()
    stripped = QUANTIZATION_SUFFIX.sub("", name)
    while stripped != name:
        name = stripped
        stripped = QUANTIZATION_SUFFIX.sub("", name)
    return name


def compress_indices(indices: set[int]) -> list[tuple[int, int]]:
    runs: list[tuple[int, int]] = []
    for index in sorted(indices):
        if runs and runs[-1][1] + 1 == index:
            runs[-1] = (runs[-1][0], index)
            continue
        runs.append((index, index))
    return runs


def format_ranges(benchmark: str, groups: dict[str, set[int]]) -> str:
    pieces: list[str] = []
    for group in sorted(groups):
        runs = compress_indices(groups[group])
        if benchmark == NOVELTYBENCH:
            pieces.extend(
                f"{group}[{start}]" if start == end else f"{group}[{start}:{end + 1}]" for start, end in runs
            )
            continue
        spans = ",".join(str(start) if start == end else f"{start}-{end}" for start, end in runs)
        pieces.append(f"{group}{spans}")
    return ", ".join(pieces)


def parse_range_query(benchmark: str, text: str) -> dict[str, set[int]]:
    groups: dict[str, set[int]] = defaultdict(set)
    if benchmark == NOVELTYBENCH:
        for piece in text.split(","):
            match = re.fullmatch(r"\s*(curated|wildchat)\[(\d+)(?::(\d+))?\]\s*", piece, re.IGNORECASE)
            if not match:
                raise LedgerError(
                    f"cannot read range '{piece.strip()}' for noveltybench; write it like wildchat[200:500] or curated[7]"
                )
            start = int(match.group(2))
            end = int(match.group(3)) if match.group(3) is not None else start + 1
            groups[match.group(1).lower()].update(range(start, end))
        return groups
    stripped = text.strip()
    known_group = DEFAULT_GROUP_BY_BENCHMARK.get(benchmark, "")
    if known_group and stripped.lower().startswith(known_group.lower()):
        prefix = known_group
        rest = stripped[len(known_group) :]
    else:
        head = re.fullmatch(r"\s*(\D*)(\d.*)", stripped)
        if not head:
            raise LedgerError(f"cannot read range '{text}' for {benchmark}; write it like HumanEval/0-163 or 5,9-12")
        prefix, rest = head.group(1), head.group(2)
        if known_group and prefix and prefix != known_group:
            raise LedgerError(
                f"unknown prefix '{prefix}' for {benchmark}; expected '{known_group}' or bare indices like 0-163"
            )
    for piece in rest.split(","):
        span = re.fullmatch(r"\s*(\d+)(?:-(\d+))?\s*", piece)
        if not span:
            raise LedgerError(f"cannot read range piece '{piece.strip()}' for {benchmark}; write it like 0-163 or 7")
        start = int(span.group(1))
        end = int(span.group(2)) if span.group(2) is not None else start
        if end < start:
            raise LedgerError(f"inverted range piece '{piece.strip()}' for {benchmark}: {start} > {end}")
        groups[prefix].update(range(start, end + 1))
    return groups


def parse_prompt_id(benchmark: str, raw: Any) -> tuple[str, int]:
    text = str(raw).strip()
    for pattern, shape_benchmark, group in ID_SHAPES:
        match = pattern.fullmatch(text)
        if match and shape_benchmark == benchmark:
            return group, int(match.group(1))
    if benchmark == NOVELTYBENCH:
        raise LedgerError(f"prompt id '{text}' is not curated-N or wildchat-N")
    numbered = NUMBERED_ID.fullmatch(text)
    if not numbered:
        raise LedgerError(f"prompt id '{text}' has no trailing number")
    group = numbered.group(1) or DEFAULT_GROUP_BY_BENCHMARK.get(benchmark, "")
    return group, int(numbered.group(2))


def resolve_row_id(raw: str, index: Any, wildchat_index_by_id: dict[str, int]) -> tuple[str | None, str, int]:
    for pattern, benchmark, group in ID_SHAPES:
        match = pattern.fullmatch(raw)
        if match:
            return benchmark, group, int(match.group(1))
    if HASHED_WILDCHAT_ID.fullmatch(raw):
        resolved = index if isinstance(index, int) else wildchat_index_by_id.get(raw)
        if resolved is None:
            raise LedgerError(raw)
        return NOVELTYBENCH, "wildchat", resolved
    numbered = NUMBERED_ID.fullmatch(raw)
    if not numbered:
        raise LedgerError(raw)
    return None, numbered.group(1), int(numbered.group(2))


def find_models(document: Any) -> set[str]:
    found: set[str] = set()
    pending = [document]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            for key, value in node.items():
                if key in MODEL_KEYS and isinstance(value, str) and value.strip():
                    found.add(value.strip())
                pending.append(value)
        elif isinstance(node, list):
            pending.extend(node)
    return found


def find_range_texts(document: Any) -> list[tuple[str, int, int]]:
    found: list[tuple[str, int, int]] = []
    pending = [document]
    while pending:
        node = pending.pop()
        if isinstance(node, dict):
            pending.extend(node.values())
        elif isinstance(node, list):
            pending.extend(node)
        elif isinstance(node, str):
            found.extend((m.group(1).lower(), int(m.group(2)), int(m.group(3))) for m in RANGE_TEXT.finditer(node))
    return found


def open_text(path: Path):
    if path.name.endswith(".gz"):
        return gzip.open(path, "rt", encoding="utf-8")
    return open(path, encoding="utf-8")


def data_kind(path: Path) -> str | None:
    name = path.name
    if name.endswith((".jsonl", ".jsonl.gz")):
        return "jsonl"
    if name.endswith((".json", ".json.gz")):
        return "json"
    return None


def run_files(path: Path) -> list[Path]:
    if path.is_file():
        return [] if path.name in IGNORED_FILES else [path]
    return sorted(
        p for p in path.rglob("*") if p.is_file() and not p.name.startswith(".") and p.name not in IGNORED_FILES
    )


def discover_runs(directory: Path) -> list[Path]:
    runs: list[Path] = []
    for child in sorted(directory.iterdir()):
        if child.name.startswith(".") or child.name in IGNORED_FILES:
            continue
        if child.is_dir() and child.name.endswith(CONTAINER_SUFFIX):
            runs.extend(discover_runs(child))
            continue
        if child.is_dir() and not run_files(child):
            continue
        runs.append(child)
    return runs


def load_overrides(pilot: Path) -> dict[str, Overrides]:
    path = pilot / OVERRIDES_FILE
    if not path.is_file():
        return {}
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except ValueError as error:
        raise LedgerError(f"{OVERRIDES_FILE} is not valid JSON ({error}); fix the file or restore it from git") from error
    if not isinstance(raw, dict):
        raise LedgerError(f"{OVERRIDES_FILE} must be a JSON object keyed by run folder path")
    overrides: dict[str, Overrides] = {}
    for run, entry in raw.items():
        if not isinstance(entry, dict) or not entry.get("evidence"):
            raise LedgerError(f"{OVERRIDES_FILE} entry '{run}' needs an 'evidence' field naming the file:line it was derived from")
        models = entry.get("model", [])
        models = [models] if isinstance(models, str) else list(models)
        extra = list(entry.get("extra_prompt_ids", []))
        benchmark = entry.get("benchmark")
        if not (models or benchmark):
            raise LedgerError(f"{OVERRIDES_FILE} entry '{run}' needs a 'model' or a 'benchmark'")
        if extra and not benchmark:
            raise LedgerError(f"{OVERRIDES_FILE} entry '{run}' lists extra_prompt_ids and needs a 'benchmark' to read them under")
        overrides[run] = Overrides(tuple(models), benchmark, tuple(extra))
    return overrides


def summarize_unrecognized(label: str, ids: set[str]) -> str:
    sample = sorted(ids)[:UNRECOGNIZED_SAMPLE_SIZE]
    rest = len(ids) - len(sample)
    suffix = f" and {rest} more" if rest else ""
    return f"{label}: {', '.join(sample)}{suffix}"


def scan_run(pilot: Path, path: Path, overrides: dict[str, Overrides]) -> RunScan:
    run = path.relative_to(pilot).as_posix()
    override = overrides.get(run)
    problems: list[str] = []
    artifact_models: set[str] = set()
    metas: list[tuple[str, dict[str, Any]]] = []
    range_exposures: set[tuple[str, int, int]] = set()
    humaneval_keys: set[str] = set()
    row_identities: set[tuple[str, Any]] = set()
    rows_without_id: set[str] = set()

    for file in run_files(path):
        kind = data_kind(file)
        if kind is None:
            continue
        label = file.relative_to(pilot).as_posix()
        try:
            with open_text(file) as handle:
                if kind == "json":
                    document = json.load(handle)
                    if file.name.removesuffix(".gz").endswith(META_SUFFIX):
                        metas.append((label, document if isinstance(document, dict) else {}))
                        continue
                    artifact_models |= find_models(document)
                    range_exposures.update(find_range_texts(document))
                    if isinstance(document, dict):
                        humaneval_keys.update(k for k in document if HUMANEVAL_KEY.fullmatch(k))
                    continue
                for number, line in enumerate(handle, start=1):
                    if not line.strip():
                        continue
                    row = json.loads(line)
                    if not isinstance(row, dict):
                        problems.append(f"{label} line {number} is not a JSON object")
                        continue
                    artifact_models |= {row[k].strip() for k in MODEL_KEYS if isinstance(row.get(k), str) and row[k].strip()}
                    raw = row.get("task_id", row.get("id"))
                    if raw is None:
                        rows_without_id.add(label)
                        continue
                    row_identities.add((str(raw).strip(), row.get("idx")))
        except (OSError, ValueError) as error:
            problems.append(f"cannot read {label} ({error})")

    for label in sorted(rows_without_id):
        problems.append(f"{label} has rows with neither id nor task_id")

    wildchat_index_by_id = {
        raw: index for raw, index in row_identities if HASHED_WILDCHAT_ID.fullmatch(raw) and isinstance(index, int)
    }
    shared: set[tuple[str | None, str, int]] = set()
    unrecognized: set[str] = set()
    for raw, index in row_identities:
        try:
            shared.add(resolve_row_id(raw, index, wildchat_index_by_id))
        except LedgerError:
            unrecognized.add(raw)
    shared.update(("humaneval_plus", "HumanEval/", int(key.split("/")[1])) for key in humaneval_keys)
    for group, start, end in range_exposures:
        shared.update((NOVELTYBENCH, group, n) for n in range(start, end))
    if unrecognized:
        problems.append(summarize_unrecognized("ids with no number in them", unrecognized))

    meta_exposures: list[Exposure] = []
    meta_models: set[str] = set()
    meta_benchmarks: set[str] = set()
    for label, meta in metas:
        missing = [key for key in ("model_id", "benchmark", "prompt_ids") if key not in meta]
        if missing:
            problems.append(f"{label} lacks the key(s) {', '.join(missing)}")
            continue
        model, benchmark = str(meta["model_id"]).strip(), str(meta["benchmark"]).strip()
        meta_models.add(model)
        meta_benchmarks.add(benchmark)
        if not meta["prompt_ids"]:
            meta_exposures.append(Exposure(model, benchmark, "", UNRECORDED_INDEX))
        for raw_id in meta["prompt_ids"]:
            try:
                group, index = parse_prompt_id(benchmark, raw_id)
            except LedgerError as error:
                problems.append(f"{label}: {error}")
                continue
            meta_exposures.append(Exposure(model, benchmark, group, index))

    override_models = set(override.models) if override else set()
    for model in sorted(override_models):
        if artifact_models and family_key(model) not in {family_key(m) for m in artifact_models}:
            problems.append(
                f"override model {model} contradicts the model(s) in the artifacts: {', '.join(sorted(artifact_models))}"
            )
    models = artifact_models | override_models | meta_models
    if not models:
        problems.append("no model found")

    inferred = {benchmark for benchmark, _, _ in shared if benchmark is not None}
    override_benchmark = override.benchmark if override else None
    if override_benchmark and inferred and override_benchmark not in inferred:
        problems.append(
            f"override benchmark {override_benchmark} contradicts the benchmark(s) the ids look like: {', '.join(sorted(inferred))}"
        )
    fallback = override_benchmark or (next(iter(meta_benchmarks)) if len(meta_benchmarks) == 1 else None)
    unknown_ids = {f"{group}{n}" for benchmark, group, n in shared if benchmark is None}
    if unknown_ids and not fallback:
        problems.append(summarize_unrecognized("ids with no known benchmark", unknown_ids))
    benchmarks_known = inferred | meta_benchmarks | ({override_benchmark} if override_benchmark else set())
    if not benchmarks_known and not unknown_ids:
        problems.append("no benchmark found")

    exposures = list(meta_exposures)
    for model in models:
        for benchmark, group, index in shared:
            resolved = benchmark or fallback
            if resolved is None:
                continue
            exposures.append(Exposure(model, resolved, group or DEFAULT_GROUP_BY_BENCHMARK.get(resolved, ""), index))
        if override:
            for raw_id in override.extra_prompt_ids:
                try:
                    group, index = parse_prompt_id(str(override.benchmark), raw_id)
                except LedgerError as error:
                    problems.append(f"{OVERRIDES_FILE} entry '{run}': {error}")
                    continue
                exposures.append(Exposure(model, str(override.benchmark), group, index))
    if not exposures and not problems:
        exposures.extend(
            Exposure(model, benchmark, "", UNRECORDED_INDEX) for model in models for benchmark in sorted(benchmarks_known)
        )
    return RunScan(exposures, problems)


def build_ledger(pilot: Path) -> Ledger:
    runs: list[Path] = []
    for root in RUN_ROOTS:
        if (pilot / root).is_dir():
            runs.extend(discover_runs(pilot / root))
    if not runs:
        raise LedgerError(f"no run folders found under {pilot}; expected {' or '.join(RUN_ROOTS)}")
    overrides = load_overrides(pilot)
    cells: dict[tuple[str, str], dict[str, Any]] = {}
    unaccounted: dict[str, list[str]] = {}
    for path in runs:
        run = path.relative_to(pilot).as_posix()
        scan = scan_run(pilot, path, overrides)
        if scan.problems:
            unaccounted[run] = scan.problems
            continue
        for exposure in scan.exposures:
            cell = cells.setdefault(
                (family_key(exposure.model), exposure.benchmark), {"model_ids": set(), "runs": {}, "unrecorded": set()}
            )
            cell["model_ids"].add(exposure.model)
            groups = cell["runs"].setdefault(run, {})
            if exposure.index == UNRECORDED_INDEX:
                cell["unrecorded"].add(run)
                continue
            groups.setdefault(exposure.group, set()).add(exposure.index)
    return Ledger(cells, unaccounted, len(runs))


def union_groups(runs: dict[str, dict[str, set[int]]]) -> dict[str, set[int]]:
    union: dict[str, set[int]] = defaultdict(set)
    for groups in runs.values():
        for group, indices in groups.items():
            union[group] |= indices
    return union


def describe_ranges(benchmark: str, groups: dict[str, set[int]], unrecorded: bool = False) -> str:
    ranges = format_ranges(benchmark, groups)
    pieces = [piece for piece in (ranges, UNRECORDED_TEXT if unrecorded else "") if piece]
    return ", ".join(pieces)


def render_unaccounted(unaccounted: dict[str, list[str]]) -> str:
    lines = ["Unaccounted run folders: each has artifacts but no resolvable model or benchmark."]
    for run in sorted(unaccounted):
        lines.extend(f"  {run}: {problem}" for problem in unaccounted[run])
    lines.append(f"Fix: add a .meta.json (keys model_id, benchmark, prompt_ids) to each folder, or an entry to {OVERRIDES_FILE}.")
    return "\n".join(lines)


def select_cells(ledger: Ledger, model: str | None, benchmark: str | None) -> list[tuple[tuple[str, str], dict[str, Any]]]:
    family = family_key(model) if model else None
    return [
        (key, ledger.cells[key])
        for key in sorted(ledger.cells)
        if (family is None or key[0] == family) and (benchmark is None or key[1] == benchmark.lower())
    ]


def render_table(cells: list[tuple[tuple[str, str], dict[str, Any]]]) -> str:
    lines: list[str] = []
    current_family = None
    raw_ids = merge_model_ids(cells)
    for (family, benchmark), cell in cells:
        if family != current_family:
            lines.append(f"{family} ({', '.join(raw_ids[family])})")
            current_family = family
        lines.append(f"  {benchmark}: {describe_ranges(benchmark, union_groups(cell['runs']), bool(cell['unrecorded']))}")
        lines.extend(
            f"    {run}: {describe_ranges(benchmark, cell['runs'][run], run in cell['unrecorded'])}"
            for run in sorted(cell["runs"])
        )
    return "\n".join(lines)


def merge_model_ids(cells: list[tuple[tuple[str, str], dict[str, Any]]]) -> dict[str, list[str]]:
    ids: dict[str, set[str]] = defaultdict(set)
    for (family, _), cell in cells:
        ids[family] |= cell["model_ids"]
    return {family: sorted(values) for family, values in ids.items()}


def render_json(cells: list[tuple[tuple[str, str], dict[str, Any]]]) -> str:
    models: dict[str, dict[str, Any]] = {}
    for family, raw_ids in merge_model_ids(cells).items():
        models[family] = {"model_ids": raw_ids, "benchmarks": {}}
    for (family, benchmark), cell in cells:
        models[family]["benchmarks"][benchmark] = {
            "prompt_ids": describe_ranges(benchmark, union_groups(cell["runs"]), bool(cell["unrecorded"])),
            "runs": {
                run: describe_ranges(benchmark, cell["runs"][run], run in cell["unrecorded"]) for run in sorted(cell["runs"])
            },
        }
    return json.dumps({"models": models}, indent=2, sort_keys=True)


def check_untouched(ledger: Ledger, model: str, benchmark: str, range_text: str) -> tuple[int, str]:
    wanted = parse_range_query(benchmark.lower(), range_text)
    family = family_key(model)
    cell = ledger.cells.get((family, benchmark.lower()))
    hits: dict[str, dict[str, set[int]]] = {}
    unrecorded = cell["unrecorded"] if cell else set()
    for run in unrecorded:
        hits.setdefault(run, {})
    for run, groups in (cell["runs"] if cell else {}).items():
        for group, indices in groups.items():
            for wanted_group, wanted_indices in wanted.items():
                if wanted_group and group and wanted_group != group:
                    continue
                overlap = indices & wanted_indices
                if overlap:
                    hits.setdefault(run, {}).setdefault(group, set()).update(overlap)
    subject = f"{model} {benchmark} {range_text}"
    if not hits:
        return 0, f"untouched: {subject} (no exposure recorded in {ledger.run_count} run folders)"
    noun = "run folder" if len(hits) == 1 else "run folders"
    lines = [f"exposed: {subject} intersects recorded exposure in {len(hits)} {noun}:"]
    lines.extend(f"  {run}: {describe_ranges(benchmark.lower(), hits[run], run in unrecorded)}" for run in sorted(hits))
    return 1, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="List every (model, benchmark, prompt id) exposure recorded by experiment runs on disk."
    )
    parser.add_argument("--pilot-dir", type=Path, default=PILOT_DIR, help="folder holding colab/runs and bench_9b/runs")
    parser.add_argument("--json", action="store_true", help="print the machine-readable form")
    parser.add_argument("--model", help="show one model family (quantizations match each other)")
    parser.add_argument("--benchmark", help="show one benchmark")
    parser.add_argument(
        "--check-untouched",
        nargs=3,
        metavar=("MODEL", "BENCHMARK", "RANGE"),
        help="exit 0 when no recorded exposure intersects, else exit 1 listing the intersecting runs",
    )
    args = parser.parse_args(argv)

    try:
        ledger = build_ledger(args.pilot_dir.resolve())
        if ledger.unaccounted:
            print(render_unaccounted(ledger.unaccounted), file=sys.stderr)
            return 1
        if args.check_untouched:
            code, message = check_untouched(ledger, *args.check_untouched)
            print(message)
            return code
    except LedgerError as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    cells = select_cells(ledger, args.model, args.benchmark)
    print(render_json(cells) if args.json else render_table(cells))
    return 0


if __name__ == "__main__":
    sys.exit(main())
