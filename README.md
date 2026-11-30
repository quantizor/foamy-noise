# Foamy Noise: Constant-Radius Prefill Perturbation and Its Operating Envelope for Diverse LLM Generation

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24687750.svg)](https://doi.org/10.5281/zenodo.24687750)

**[Read the Paper (PDF)](paper/main_preprint.pdf)** · **[Zenodo Preprint & Raw Dataset (DOI)](https://doi.org/10.5281/zenodo.24687750)** · [LaTeX Source](paper/content.tex) · [Verified Numbers (SSOT)](paper/verified_numbers.json) · [Preregistered Protocols](protocols/)

## Abstract

> Post-trained language models concentrate probability mass on a narrow set of opening trajectories, causing repeated rollouts to revisit the same modes. We present a preregistered, multi-seed study of **Foamy Noise**: constant-radius residual perturbation injected strictly during prompt prefill with zero decode-step hooks. Evaluated against strong min-p and two-phase decoding baselines on unseen WildChat prompts, constant-radius prefill delivers three core results: spherical normalization cuts i.i.d. Gaussian empty collapses 6.3× at matched KL; early-layer prefill beats KL-matched suffix Random Soft Prompts (+0.381 Utility@10) with 2.5×–4.1× higher step-64 KL(t) retention across 5/5 Lock #2 Transformer/Hybrid models (3/5 against stochastic KL-matched RSP; 2/5 against α = 0 padding); and stacking with `min-p(0.10, T=1.2)` is strictly Pareto-undominated on hybrid `Qwen3.5-9B` (missing composite P6 NI CI width [-0.130, +0.142]), looped sparse-MoE `Inkling-2-Mini` (+1.111 GenScr over top decoding from a high-failure non-thinking baseline), and sparse-MoE `Gemma-4-26B-A4B`, while passing `Qwen3.5-9B` `MBPP+` (+3.97 pp pass@8+) and standalone `XSTest` safety checks (stacked raises direct-harm non-refusal +1.00 pp over matched T=1.2 while tying T=1.8). Quarantined `Inkling-2-Mini` domain-transfer tests isolate how prefill acts: null pass@8+ on format-pinned `MBPP+` (-3.37 pp pass@1+ at KL = 0.35) versus +4.86 pp standalone (`p_holm = 0.0004`; locked two-sided TOST fails upper bound) and +3.78 pp matched-stack pass@8 (`p = 0.0002`; descriptive +2.38 pp vs. T=1.8, which keeps top pass@1) on `MATH-500`, driven primarily by escaping leaked-scratchpad non-boxing attractors rather than improving per-boxed accuracy. Equally, regular-simplex repulsion is null at d = 16, 0/3 Lock #2 out-of-sample models clear the composite frontier gate, and pure-SSM `Falcon3-Mamba-7B` is dominated and null on KL(t).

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

Download the 7 raw run archives (`rev2_*.tar.gz`, 1.7 GB total) and `SHA256SUMS.txt` from [Zenodo (DOI: 10.5281/zenodo.24687750)](https://doi.org/10.5281/zenodo.24687750), unpack them into `runs/`, and verify `paper/verified_numbers.json` byte-for-byte:

```bash
mkdir -p runs
for f in rev2_*.tar.gz; do tar -xzf "$f" -C runs/; done

uv run --extra analysis python paper/reproduce_all_tables.py --check
uv run --extra analysis python paper/make_paper_figures.py
cd paper && tectonic -X compile main_preprint.tex && tectonic -X compile main_tmlr_blind.tex
```

## License

Released under the [MIT License](LICENSE), Copyright (c) 2026 Evan Jacobs. The preprint PDF and archived dataset on Zenodo are released under CC-BY-4.0.

## Citation

```bibtex
@misc{jacobs2026foamynoise,
  title     = {Foamy Noise: Constant-Radius Prefill Perturbation and Its Operating Envelope for Diverse LLM Generation},
  author    = {Evan Jacobs},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24687750},
  url       = {https://doi.org/10.5281/zenodo.24687750},
  note      = {Preprint and raw dataset. Code: https://github.com/quantizor/foamy-noise}
}
```
