# foamy-noise

Preregistered evaluation harness, locked protocol configurations, statistical analysis tools, and paper artifacts for **Foamy Noise** (prefill-only latent residual perturbation for diverse LLM generation).

## Overview

This repository contains the standalone `foamy_noise` Python package used for the Rev2 confirmatory study (Lock #2) and quarantined Amendments A2, A3, and A4:

- `src/foamy_noise/protocol_config.py`, `protocol_config_a2.py`, `protocol_config_a3.py`, and `protocol_config_a4.py`: byte-locked single-source protocol specifications (arms, models, layer bands, splits, deterministic seeds, calibrated doses, and statistical defaults).
- `src/foamy_noise/common.py`, `calibrate.py`, `run_preflight.py`, `run_nb_confirmatory.py`, `run_code_safety_klt_sys.py`, `run_a2.py`, `run_a3_ouro.py`, and `run_a4_inkling_bench.py`: vLLM / PyTorch prefill-perturbation hooks, KL-dose calibration, and confirmatory benchmark runners (NoveltyBench, MBPP+, MATH-500, XSTest, KL(t), and systems throughput).
- `src/foamy_noise/stats.py` and `power_sim_family1.py`: two-level hierarchical bootstrap, Holm-Bonferroni / TOST inference, and CRN power simulation.
- `src/foamy_noise/pack_rev2.py` and `exposure_ledger.py`: raw-artifact archival/verification and model-benchmark exposure tracking.
- `protocols/`: preregistered protocol documents (`REV2_CONFIRMATORY_PROTOCOL.md`, `REV2_N4_PREDICTIONS.md`, `REV2_AMENDMENT_A2.md`, `REV2_AMENDMENT_A3.md`, `REV2_AMENDMENT_A4.md`).
- `paper/`: LaTeX sources (`content.tex`, `main_preprint.tex`, `main_tmlr_blind.tex`), bibliography, `verified_numbers.json`, and deterministic table/figure scripts (`reproduce_all_tables.py`, `make_paper_figures.py`).

## Installation

Install with [uv](https://docs.astral.sh/uv/):

```bash
# Analysis and local test suite
uv sync --extra analysis --extra dev

# Full GPU evaluation stack (vLLM, Transformers, Accelerate, Datasets)
uv sync --extra eval --extra analysis
```

## Quickstart

### 1. Verify Locked Protocol Hashes

All four locked protocol configuration files are preserved byte-for-byte from the preregistered study:

```bash
shasum -a 256 \
  src/foamy_noise/protocol_config.py \
  src/foamy_noise/protocol_config_a2.py \
  src/foamy_noise/protocol_config_a3.py \
  src/foamy_noise/protocol_config_a4.py
```

Expected SHA-256 digests:

- `src/foamy_noise/protocol_config.py` (Lock #2): `1b6f5907b18ab30bd1b55f1c9f12c66665b31bb63b8e39abd0f54efc3a6d61f3`
- `src/foamy_noise/protocol_config_a2.py` (Amendment A2): `923b183fccb466164014cb24add48728a773eff6258775e3668e78ff0d42e8d4`
- `src/foamy_noise/protocol_config_a3.py` (Amendment A3): `13bd77c70c0025cac9014e3556eabbed11994cebdd1e00d1660f362d252505cc`
- `src/foamy_noise/protocol_config_a4.py` (Amendment A4): `e61a265d53dfe91a9d9053045635b7c50e12311ea32472c3284b3fd5522ea8e7`

### 2. Run the Local Test Suite

```bash
uv run --extra analysis --extra dev pytest -q
```

### 3. Reproduce Paper Tables, Figures, and PDFs

Once archived run bundles are unpacked into `runs/`, verify `paper/verified_numbers.json` byte-for-byte and regenerate the paper figures and PDFs:

```bash
uv run --extra analysis python paper/reproduce_all_tables.py --check
uv run --extra analysis python paper/make_paper_figures.py
cd paper && tectonic -X compile main_preprint.tex && tectonic -X compile main_tmlr_blind.tex
```

## License

Released under the [MIT License](LICENSE), Copyright (c) 2026 Evan Jacobs.

## Citation

```bibtex
@misc{jacobs2026foamynoise,
  title  = {Foamy Noise: Constant-Radius Prefill Perturbation and Its Operating Envelope for Diverse LLM Generation},
  author = {Evan Jacobs},
  year   = {2026},
  note   = {Preprint. Code: https://github.com/quantizor/foamy-noise}
}
```
