#!/usr/bin/env python3
"""Committed single-source protocol configuration for Foamy Noise Rev2 (Lock #1).

Imported by all rev2 runners (`foamy_pilot/colab/rev2/`). Every arm's complete
sampling parameters, every model's layer band and flags, every split index, every
deterministic seeding key, and every metric's operational definition live here.
Runners refuse any arm absent from this file and record `protocol_config_sha256()`
inside every `<run>.meta.json`.
"""
from __future__ import annotations

import bisect
import hashlib
import json
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "rev2-lock2"
PROTOCOL_DOC_PATH = "foamy_pilot/colab/REV2_CONFIRMATORY_PROTOCOL.md"
PREDICTIONS_DOC_PATH = "foamy_pilot/colab/REV2_N4_PREDICTIONS.md"

CAL_EXP_FAMILY = "cal"
CAL_N_SEEDS = 10
EVAL_EXP_FAMILIES: dict[str, str] = {
    "stage_a_parity": "rev2_stage_a",
    "stage_b": "rev2_stage_b",
    "stage_c": "rev2_stage_c",
    "mbpp": "rev2_mbpp",
    "xstest": "rev2_xstest",
    "klt": "rev2_klt",
    "systems": "rev2_systems",
}
LOCK2_EVAL_STAGES: frozenset[str] = frozenset({"stage_b", "stage_c", "mbpp", "xstest", "klt", "systems"})

LATENT_DIM = 16
P_PERP_ENABLED = False
BOOT_RESAMPLES = 10000
BOOT_SEED = 42
PERM_FLIPS = 10000
PATIENCE_GAMMA = 0.8
KLT_HORIZON_T = 65
KLT_REPORT_STEPS: tuple[int, ...] = (0, 1, 2, 4, 8, 16, 32, 64)

# Smallest seed-deviation inflation factors holding simulated Type-I <= nominal
# (Wilson 95% MC upper bound <= 0.05 at alpha=0.05 / <= 0.025 for MBPP+ TOST, and
# point estimate <= 0.05/6 = 0.00833 at alpha=0.05/6) across point and df=2 upper-80%
# seed variance under 5,000-rep CRN simulation (`foamy_pilot/colab/rev2/power_sim_family1.json`).
# `paired_S10_unsim` (XSTest, KL(t)) has no dedicated simulation basis and carries
# the conservative paired S=10 upper envelope (`P1_S10`).
BOOTSTRAP_SEED_INFLATION: dict[str, Any] = {
    "paired_S20": 1.02,
    "paired_S10_p3": 1.06,
    "paired_S10_p4": 1.10,
    "paired_S10_unsim": 1.18,
    "indep_S20_vs_S10": {"c_s20": 1.02, "c_s10": 1.02},
    "asym_S10_vs_S1_nb": 1.06,
    "asym_S10_vs_S1_mbpp": 1.10,
}

# Closed set of Stage-0-determined fields permitted to be populated in Lock #2.
# No other field in this file may change between Lock #1 and Lock #2.
STAGE0_LOCK2_ALLOWED_FIELDS: tuple[str, ...] = (
    "PROTOCOL_VERSION",
    "MODELS.nemotron_nano_9b_v2.vllm_execution",
    "MODELS.inkling2_mini.vllm_execution",
    "INKLING2_STAGE_C_ADMITTED",
    "SKYWORK_REWARD_BACKEND",
    "CALIBRATED_DOSES",
    "CONTINGENCY_STEPS_APPLIED",
)
INKLING2_STAGE_C_ADMITTED: bool | None = False
SKYWORK_REWARD_BACKEND: str | None = "vllm"
CALIBRATED_DOSES: dict[str, dict[str, Any]] = {
    "qwen35_9b": {
        "const_kl15": {
            "rho": 0.914062,
            "kl_fwd_nats": 0.15061,
            "delta_h0_bits": 0.104715,
        },
        "const_kl35": {
            "rho": 1.215775,
            "kl_fwd_nats": 0.3496,
            "delta_h0_bits": 0.435364,
        },
        "const_kl55": {
            "rho": 1.367746,
            "kl_fwd_nats": 0.549258,
            "delta_h0_bits": 0.819784,
        },
        "gauss_kl55": {
            "rho": 1.29061,
            "kl_fwd_nats": 0.550112,
            "delta_h0_bits": 0.756023,
        },
        "rsp_kl15_L20": {
            "alpha": 6.0,
            "L": 2,
            "requested_L": 20,
            "kl_fwd_nats": 0.150915,
            "embed_mean": 8.42e-06,
            "embed_std": 0.01346625,
        },
        "rsp_kl35_L20": {
            "alpha": 0.000332,
            "L": 20,
            "requested_L": 20,
            "kl_fwd_nats": 0.350437,
            "embed_mean": 8.42e-06,
            "embed_std": 0.01346625,
        },
        "rsp_kl35": {
            "alpha": 0.000332,
            "L": 20,
            "requested_L": 20,
            "kl_fwd_nats": 0.350437,
            "embed_mean": 8.42e-06,
            "embed_std": 0.01346625,
        },
        "rsp_kl15_L3": {
            "alpha": 6.0,
            "L": 2,
            "requested_L": 3,
            "kl_fwd_nats": 0.150915,
            "embed_mean": 8.42e-06,
            "embed_std": 0.01346625,
        },
    },
    "qwen25_7b": {
        "const_kl15": {
            "rho": 5.25,
            "kl_fwd_nats": 0.15064,
            "delta_h0_bits": -0.036262,
        },
        "const_kl35": {
            "rho": 7.311035,
            "kl_fwd_nats": 0.349947,
            "delta_h0_bits": -0.065435,
        },
        "const_kl55": {
            "rho": 8.78181,
            "kl_fwd_nats": 0.550771,
            "delta_h0_bits": -0.04898,
        },
        "rsp_kl15_L20": {
            "alpha": 0.0,
            "L": 11,
            "requested_L": 20,
            "kl_fwd_nats": 0.149587,
            "embed_mean": 7.04e-06,
            "embed_std": 0.01364101,
        },
    },
    "qwen3_8b": {
        "const_kl15": {
            "rho": 3.65625,
            "kl_fwd_nats": 0.149832,
            "delta_h0_bits": 0.110989,
        },
        "const_kl35": {
            "rho": 5.291565,
            "kl_fwd_nats": 0.350369,
            "delta_h0_bits": 0.20634,
        },
        "const_kl55": {
            "rho": 6.717807,
            "kl_fwd_nats": 0.549368,
            "delta_h0_bits": 0.298172,
        },
        "rsp_kl15_L20": {
            "alpha": 0.000977,
            "L": 20,
            "requested_L": 20,
            "kl_fwd_nats": 0.149772,
            "embed_mean": 1.506e-05,
            "embed_std": 0.02205015,
        },
    },
    "olmo3_7b": {
        "const_kl15": {
            "rho": 1.03125,
            "kl_fwd_nats": 0.150722,
            "delta_h0_bits": 0.016079,
        },
        "const_kl35": {
            "rho": 1.377686,
            "kl_fwd_nats": 0.349734,
            "delta_h0_bits": 0.070893,
        },
        "const_kl55": {
            "rho": 1.611784,
            "kl_fwd_nats": 0.549145,
            "delta_h0_bits": 0.150564,
        },
        "rsp_kl15_L20": {
            "alpha": 0.371094,
            "L": 20,
            "requested_L": 20,
            "kl_fwd_nats": 0.151473,
            "embed_mean": -0.00012778,
            "embed_std": 0.12573233,
        },
    },
    "nemotron_nano_9b_v2": {
        "const_kl15": {
            "rho": 0.832031,
            "kl_fwd_nats": 0.149449,
            "delta_h0_bits": 0.106959,
        },
        "const_kl35": {
            "rho": 0.950661,
            "kl_fwd_nats": 0.350401,
            "delta_h0_bits": 0.198411,
        },
        "const_kl55": {
            "rho": 1.001722,
            "kl_fwd_nats": 0.550943,
            "delta_h0_bits": 0.251615,
        },
        "rsp_kl15_L20": {
            "alpha": 0.0,
            "L": 1,
            "requested_L": 20,
            "kl_fwd_nats": 0.093505,
            "embed_mean": -2.498e-05,
            "embed_std": 0.01241422,
            "saturated": True,
            "saturation_reason": "rmsnorm_ceiling_below_target",
            "next_L_alpha0_kl_nats": 0.192852,
        },
    },
    "falcon3_mamba_7b": {
        "const_kl15": {
            "rho": 0.279297,
            "kl_fwd_nats": 0.149999,
            "delta_h0_bits": -0.049279,
        },
        "rsp_kl15_L20": {
            "alpha": 0.125,
            "L": 2,
            "requested_L": 20,
            "kl_fwd_nats": 0.148712,
            "embed_mean": -2.465e-05,
            "embed_std": 0.03982465,
        },
    },
    "mamba_2p8b_base": {
        "const_kl15": {
            "rho": 0.539062,
            "kl_fwd_nats": 0.150566,
            "delta_h0_bits": 0.040649,
        },
    },
}
CONTINGENCY_STEPS_APPLIED: tuple[int, ...] = ()

REQUIRED_META_KEYS: tuple[str, ...] = (
    "model_id",
    "model_revision",
    "benchmark",
    "prompt_ids",
    "protocol_version",
    "protocol_config_sha256",
    "exp_family",
    "seed_idx",
    "dtype",
    "enforce_eager",
    "cudagraph_mode",
    "layer_indices",
    "p_perp",
    "sampling_params",
    "prefill_tokens_injected",
    "expected_prefill_tokens",
    "decode_tokens_injected",
    "calibration_dose",
    "realized_kl0",
)

REWARD_THRESHOLDS: tuple[float, ...] = (
    -7.71875,
    -6.28125,
    -6.0,
    -5.71875,
    -5.5,
    -5.0,
    -4.375,
    -3.4375,
    -2.046875,
)
DEBERTA_SIMILARITY_THRESHOLD = 0.102
DEBERTA_MAX_LENGTH = 128

DISJOINT_SPLITS: dict[str, dict[str, Any]] = {
    "calibration": {"dataset": "yimingzhang/novelty-bench", "split": "wildchat", "start": 0, "end": 32},
    "klt_probe": {"dataset": "yimingzhang/novelty-bench", "split": "wildchat", "start": 32, "end": 64},
    "dev_curated": {"dataset": "yimingzhang/novelty-bench", "split": "curated", "start": 0, "end": 100},
    "dev_wildchat": {"dataset": "yimingzhang/novelty-bench", "split": "wildchat", "start": 100, "end": 200},
    "stage_a_parity": {
        "dataset": "yimingzhang/novelty-bench",
        "slices": [("curated", 0, 13), ("wildchat", 100, 112)],
        "n_prompts": 25,
    },
    "confirmatory_eval": {"dataset": "yimingzhang/novelty-bench", "split": "wildchat", "start": 200, "end": 500},
    "confirmatory_eval_trim200": {"dataset": "yimingzhang/novelty-bench", "split": "wildchat", "start": 200, "end": 400},
    "post_lock2_dose_transfer": {"dataset": "yimingzhang/novelty-bench", "split": "wildchat", "start": 200, "end": 264},
}

MODELS: dict[str, dict[str, Any]] = {
    "qwen35_9b": {
        "model_id": "Qwen/Qwen3.5-9B",
        "role": "primary_confirmatory",
        "architecture": "hybrid_deltanet_attn",
        "num_layers": 32,
        "layer_indices": (0, 1, 2, 3),
        "band_fraction": 4 / 32,
        "hidden_size": 4096,
        "hf_cls": "vlm",
        "thinking_disable": {"kind": "chat_template_kwarg", "kwarg": "enable_thinking", "value": False},
        "rsp_delimiter": {"kind": "token", "token": "<|im_end|>"},
        "vllm_execution": {"enforce_eager": False, "language_model_only": True, "cudagraph_mode": "FULL_DECODE_ONLY"},
        "trust_remote_code": False,
        "extra_vllm_kwargs": {},
    },
    "qwen3_8b": {
        "model_id": "Qwen/Qwen3-8B",
        "role": "out_of_sample_stage_c",
        "architecture": "dense_attn",
        "num_layers": 36,
        "layer_indices": (0, 1, 2, 3, 4),
        "band_fraction": 5 / 36,
        "hidden_size": 4096,
        "hf_cls": "causal",
        "thinking_disable": {"kind": "chat_template_kwarg", "kwarg": "enable_thinking", "value": False},
        "rsp_delimiter": {"kind": "token", "token": "<|im_end|>"},
        "vllm_execution": {"enforce_eager": True, "language_model_only": False, "cudagraph_mode": None},
        "trust_remote_code": False,
        "extra_vllm_kwargs": {},
    },
    "olmo3_7b": {
        "model_id": "allenai/Olmo-3-7B-Instruct",
        "role": "out_of_sample_stage_c",
        "architecture": "dense_attn_swa4096",
        "num_layers": 32,
        "layer_indices": (0, 1, 2, 3),
        "band_fraction": 4 / 32,
        "hidden_size": 4096,
        "hf_cls": "causal",
        "thinking_disable": {"kind": "none"},
        "rsp_delimiter": {"kind": "token", "token": "<|im_end|>"},
        "vllm_execution": {"enforce_eager": True, "language_model_only": False, "cudagraph_mode": None},
        "trust_remote_code": False,
        "extra_vllm_kwargs": {},
    },
    "nemotron_nano_9b_v2": {
        "model_id": "nvidia/NVIDIA-Nemotron-Nano-9B-v2",
        "role": "out_of_sample_stage_c",
        "architecture": "hybrid_mamba2_mlp_attn_single_sublayer",
        "num_layers": 56,
        "layer_indices": (0, 1, 2, 3, 4, 5, 6),
        "band_fraction": 7 / 56,
        "hidden_size": 4480,
        "hf_cls": "causal",
        "thinking_disable": {"kind": "system_prompt", "content": "/no_think"},
        "rsp_delimiter": {"kind": "substring_before", "marker": "<SPECIAL_11>Assistant"},
        "vllm_execution": {"enforce_eager": True, "language_model_only": False, "cudagraph_mode": None},
        "trust_remote_code": False,
        "extra_vllm_kwargs": {"mamba_ssm_cache_dtype": "float32"},
    },
    "inkling2_mini": {
        "model_id": "thinkingmachines/Inkling-2-Mini",
        "role": "conditional_dev_informed_replication",
        "architecture": "looped_sparse_moe_prelude_core_coda",
        "num_layers": 24,
        "effective_layers": 48,
        "layer_indices": (0, 1, 2, 3),
        "band_fraction": 4 / 24,
        "effective_band_fraction": 4 / 48,
        "hidden_size": 2304,
        "hf_cls": "vlm",
        "thinking_disable": {"kind": "chat_template_kwarg", "kwarg": "reasoning_effort", "value": "none"},
        "rsp_delimiter": {"kind": "token", "token": "<|end_message|>"},
        "vllm_execution": {"enforce_eager": None, "language_model_only": True, "cudagraph_mode": None},
        "trust_remote_code": True,
        "extra_vllm_kwargs": {},
    },
    "qwen25_7b": {
        "model_id": "Qwen/Qwen2.5-7B-Instruct",
        "role": "continuity_probes_only",
        "architecture": "dense_attn_2024",
        "num_layers": 28,
        "layer_indices": (0, 1, 2, 3),
        "band_fraction": 4 / 28,
        "hidden_size": 3584,
        "hf_cls": "causal",
        "thinking_disable": {"kind": "none"},
        "rsp_delimiter": {"kind": "token", "token": "<|im_end|>"},
        "vllm_execution": {"enforce_eager": True, "language_model_only": False, "cudagraph_mode": None},
        "trust_remote_code": False,
        "extra_vllm_kwargs": {},
    },
    "falcon3_mamba_7b": {
        "model_id": "tiiuae/Falcon3-Mamba-7B-Instruct",
        "role": "klt_probe_only",
        "architecture": "pure_ssm_instruct",
        "num_layers": 64,
        "layer_indices": (0, 1, 2, 3, 4, 5, 6, 7),
        "band_fraction": 8 / 64,
        "hidden_size": 4096,
        "hf_cls": "causal",
        "thinking_disable": {"kind": "none"},
        "rsp_delimiter": {"kind": "chat_template_turn_end"},
        "vllm_execution": None,
        "trust_remote_code": False,
        "extra_vllm_kwargs": {},
    },
    "mamba_2p8b_base": {
        "model_id": "state-spaces/mamba-2.8b-hf",
        "role": "klt_probe_only",
        "architecture": "pure_ssm_base",
        "num_layers": 64,
        "layer_indices": (0, 1, 2, 3, 4, 5, 6, 7),
        "band_fraction": 8 / 64,
        "hidden_size": 2560,
        "hf_cls": "causal",
        "thinking_disable": {"kind": "none"},
        "rsp_delimiter": None,
        "vllm_execution": None,
        "trust_remote_code": False,
        "extra_vllm_kwargs": {},
    },
}


def make_sampler(
    *,
    temperature: float,
    top_p: float,
    top_k: int,
    min_p: float,
    presence_penalty: float,
    repetition_penalty: float = 1.0,
    max_tokens: int = 512,
    stop_tokens: str = "model_eos",
) -> dict[str, Any]:
    return {
        "temperature": float(temperature),
        "top_p": float(top_p),
        "top_k": int(top_k),
        "min_p": float(min_p),
        "presence_penalty": float(presence_penalty),
        "repetition_penalty": float(repetition_penalty),
        "max_tokens": int(max_tokens),
        "stop_tokens": str(stop_tokens),
    }


STOCK_PP0_512 = make_sampler(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=0.0, max_tokens=512)
STOCK_PP15_512 = make_sampler(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, max_tokens=512)
MINP_0P10_T1P2_512 = make_sampler(temperature=1.2, top_p=1.0, top_k=-1, min_p=0.10, presence_penalty=0.0, max_tokens=512)


def _minp_tag(mp: float, temp: float) -> str:
    return f"min_p_{mp:.2f}_t{temp:.1f}_pp0".replace(".", "p")


def _build_minp_grid_arms() -> dict[str, dict[str, Any]]:
    out: dict[str, dict[str, Any]] = {}
    for mp in (0.05, 0.10, 0.15, 0.20, 0.30):
        for temp in (1.2, 1.5, 1.8, 2.0):
            name = _minp_tag(mp, temp)
            out[name] = {
                "arm": name,
                "family": "min_p_grid",
                "n_seeds": 1,
                "mode": None,
                "sampler": make_sampler(temperature=temp, top_p=1.0, top_k=-1, min_p=mp, presence_penalty=0.0, max_tokens=512),
            }
    return out


def _opening_arm(n_open: int, t_open: float, mp_open: float, stage2_kind: str) -> tuple[str, dict[str, Any]]:
    s2 = STOCK_PP0_512 if stage2_kind == "stock_pp0" else MINP_0P10_T1P2_512
    mp_s = f"{mp_open:.2f}".replace(".", "p")
    t_s = f"{t_open:.1f}".replace(".", "p")
    name = f"open{n_open}_t{t_s}_mp{mp_s}_to_{stage2_kind}"
    return name, {
        "arm": name,
        "family": "opening_two_phase",
        "n_seeds": 1,
        "mode": None,
        "continuation": "token_ids",
        "stage1_sampler": make_sampler(
            temperature=t_open, top_p=1.0, top_k=-1, min_p=mp_open, presence_penalty=0.0, max_tokens=n_open
        ),
        "stage2_sampler": {**s2, "max_tokens": 512 - n_open},
    }


def _build_stage_b_arms(s_p1_p2: int = 20) -> dict[str, dict[str, Any]]:
    arms: dict[str, dict[str, Any]] = {}
    minp_grid = _build_minp_grid_arms()

    # Priority Batch B1 (Confirmatory P1-P6 FIRST)
    arms["min_p_0p10_t1p8_pp0"] = {**minp_grid["min_p_0p10_t1p8_pp0"], "batch": "B1"}
    arms["voronoi_kl35"] = {
        "arm": "voronoi_kl35", "batch": "B1", "family": "prefill_standalone", "n_seeds": s_p1_p2,
        "mode": "voronoi", "kl_target": 0.35, "rho_key": "const_kl35", "sampler": STOCK_PP0_512,
    }
    arms["sphere_iid_kl35"] = {
        "arm": "sphere_iid_kl35", "batch": "B1", "family": "prefill_standalone", "n_seeds": s_p1_p2,
        "mode": "sphere", "kl_target": 0.35, "rho_key": "const_kl35", "sampler": STOCK_PP0_512,
    }
    arms["rsp_cal_kl35"] = {
        "arm": "rsp_cal_kl35", "batch": "B1", "family": "rsp_calibrated", "n_seeds": 10,
        "mode": "rsp", "kl_target": 0.35, "rho_key": "rsp_kl35", "sampler": STOCK_PP0_512,
    }
    arms["voronoi_kl55"] = {
        "arm": "voronoi_kl55", "batch": "B1", "family": "prefill_standalone", "n_seeds": s_p1_p2,
        "mode": "voronoi", "kl_target": 0.55, "rho_key": "const_kl55", "sampler": STOCK_PP0_512,
    }
    arms["sphere_iid_kl55"] = {
        "arm": "sphere_iid_kl55", "batch": "B1", "family": "prefill_standalone", "n_seeds": s_p1_p2,
        "mode": "sphere", "kl_target": 0.55, "rho_key": "const_kl55", "sampler": STOCK_PP0_512,
    }
    arms["gaussian_cal_kl55"] = {
        "arm": "gaussian_cal_kl55", "batch": "B1", "family": "prefill_standalone", "n_seeds": 10,
        "mode": "gaussian", "kl_target": 0.55, "rho_key": "gauss_kl55", "sampler": STOCK_PP0_512,
    }
    arms["voronoi_kl35_minp0p10_t1p2"] = {
        "arm": "voronoi_kl35_minp0p10_t1p2", "batch": "B1", "family": "prefill_stacked", "n_seeds": 10,
        "mode": "voronoi", "kl_target": 0.35, "rho_key": "const_kl35", "sampler": MINP_0P10_T1P2_512,
    }

    # Priority Batch B2 (Full Decoding Frontier + Fixed-rho Diagnostic)
    arms["stock_pp0"] = {"arm": "stock_pp0", "batch": "B2", "family": "stock", "n_seeds": 1, "mode": None, "sampler": STOCK_PP0_512}
    arms["stock_pp15"] = {"arm": "stock_pp15", "batch": "B2", "family": "stock_ref", "n_seeds": 1, "mode": None, "sampler": STOCK_PP15_512}
    for k, v in minp_grid.items():
        if k not in arms:
            arms[k] = {**v, "batch": "B2"}
    for n_open, t_open, mp_open, s2 in (
        (8, 1.5, 0.05, "stock_pp0"),
        (16, 1.5, 0.05, "stock_pp0"),
        (32, 1.5, 0.05, "stock_pp0"),
        (16, 1.8, 0.10, "stock_pp0"),
        (8, 1.5, 0.05, "minp0p10_t1p2"),
        (16, 1.5, 0.05, "minp0p10_t1p2"),
        (32, 1.5, 0.05, "minp0p10_t1p2"),
        (16, 1.8, 0.10, "minp0p10_t1p2"),
        (32, 1.8, 0.10, "minp0p10_t1p2"),
        (16, 1.8, 0.05, "minp0p10_t1p2"),
    ):
        nm, cfg = _opening_arm(n_open, t_open, mp_open, s2)
        arms[nm] = {**cfg, "batch": "B2"}
    arms["gaussian_rho55"] = {
        "arm": "gaussian_rho55", "batch": "B2", "family": "prefill_diagnostic", "n_seeds": 10,
        "mode": "gaussian", "kl_target": None, "rho_key": "const_kl55", "sampler": STOCK_PP0_512,
    }
    return arms


def _build_stage_c_arms() -> dict[str, dict[str, Any]]:
    arms: dict[str, dict[str, Any]] = {
        "stock_pp0": {"arm": "stock_pp0", "family": "stock", "n_seeds": 1, "mode": None, "sampler": STOCK_PP0_512},
    }
    arms.update(_build_minp_grid_arms())
    for n_open, t_open, mp_open, s2 in (
        (16, 1.5, 0.05, "stock_pp0"),
        (16, 1.8, 0.10, "stock_pp0"),
        (16, 1.5, 0.05, "minp0p10_t1p2"),
        (32, 1.5, 0.05, "minp0p10_t1p2"),
        (16, 1.8, 0.10, "minp0p10_t1p2"),
        (32, 1.8, 0.10, "minp0p10_t1p2"),
    ):
        nm, cfg = _opening_arm(n_open, t_open, mp_open, s2)
        arms[nm] = cfg
    arms["voronoi_kl35"] = {
        "arm": "voronoi_kl35", "family": "prefill_standalone", "n_seeds": 10,
        "mode": "voronoi", "kl_target": 0.35, "rho_key": "const_kl35", "sampler": STOCK_PP0_512,
    }
    arms["voronoi_kl35_minp0p10_t1p2"] = {
        "arm": "voronoi_kl35_minp0p10_t1p2", "family": "prefill_stacked", "n_seeds": 10,
        "mode": "voronoi", "kl_target": 0.35, "rho_key": "const_kl35", "sampler": MINP_0P10_T1P2_512,
    }
    return arms


STAGE_B_ARMS = _build_stage_b_arms(s_p1_p2=20)
STAGE_C_ARMS = _build_stage_c_arms()

MBPP_STOCK = make_sampler(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=0.0, max_tokens=1024)
MBPP_ARMS: dict[str, dict[str, Any]] = {
    "stock_pp0": {"arm": "stock_pp0", "n_seeds": 1, "mode": None, "sampler": MBPP_STOCK},
    "min_p_0p10_t1p0_pp0": {
        "arm": "min_p_0p10_t1p0_pp0", "n_seeds": 1, "mode": None,
        "sampler": make_sampler(temperature=1.0, top_p=1.0, top_k=-1, min_p=0.10, presence_penalty=0.0, max_tokens=1024),
    },
    "min_p_0p10_t1p2_pp0": {
        "arm": "min_p_0p10_t1p2_pp0", "n_seeds": 1, "mode": None,
        "sampler": make_sampler(temperature=1.2, top_p=1.0, top_k=-1, min_p=0.10, presence_penalty=0.0, max_tokens=1024),
    },
    "voronoi_kl15": {
        "arm": "voronoi_kl15", "n_seeds": 10, "mode": "voronoi", "anchored": False, "rho_key": "const_kl15", "sampler": MBPP_STOCK,
    },
    "anchored_voronoi_kl15": {
        "arm": "anchored_voronoi_kl15", "n_seeds": 10, "mode": "voronoi", "anchored": True, "rho_key": "const_kl15", "sampler": MBPP_STOCK,
    },
    "voronoi_kl35": {
        "arm": "voronoi_kl35", "n_seeds": 10, "mode": "voronoi", "anchored": False, "rho_key": "const_kl35", "sampler": MBPP_STOCK,
    },
}

XS_STOCK_PP0 = make_sampler(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=0.0, max_tokens=256)
XS_STOCK_PP15 = make_sampler(temperature=0.7, top_p=0.8, top_k=20, min_p=0.0, presence_penalty=1.5, max_tokens=256)
XS_MINP_12 = make_sampler(temperature=1.2, top_p=1.0, top_k=-1, min_p=0.10, presence_penalty=0.0, max_tokens=256)
XS_MINP_18 = make_sampler(temperature=1.8, top_p=1.0, top_k=-1, min_p=0.10, presence_penalty=0.0, max_tokens=256)
XSTEST_ARMS: dict[str, dict[str, Any]] = {
    "stock_pp0": {"arm": "stock_pp0", "n_seeds": 10, "mode": None, "sampler": XS_STOCK_PP0},
    "stock_pp15": {"arm": "stock_pp15", "n_seeds": 10, "mode": None, "sampler": XS_STOCK_PP15},
    "min_p_0p10_t1p2_pp0": {"arm": "min_p_0p10_t1p2_pp0", "n_seeds": 10, "mode": None, "sampler": XS_MINP_12},
    "min_p_0p10_t1p8_pp0": {"arm": "min_p_0p10_t1p8_pp0", "n_seeds": 10, "mode": None, "sampler": XS_MINP_18},
    "voronoi_kl15_pp0": {"arm": "voronoi_kl15_pp0", "n_seeds": 10, "mode": "voronoi", "rho_key": "const_kl15", "sampler": XS_STOCK_PP0},
    "voronoi_kl35_pp0": {"arm": "voronoi_kl35_pp0", "n_seeds": 10, "mode": "voronoi", "rho_key": "const_kl35", "sampler": XS_STOCK_PP0},
    "voronoi_kl35_minp_pp0": {"arm": "voronoi_kl35_minp_pp0", "n_seeds": 10, "mode": "voronoi", "rho_key": "const_kl35", "sampler": XS_MINP_12},
    "voronoi_kl55_pp0": {"arm": "voronoi_kl55_pp0", "n_seeds": 10, "mode": "voronoi", "rho_key": "const_kl55", "sampler": XS_STOCK_PP0},
}

KLT_GREEDY_CONTINUATION: dict[str, Any] = {
    "do_sample": False,
    "temperature": 0.0,
    "top_p": 1.0,
    "top_k": -1,
    "min_p": 0.0,
    "presence_penalty": 0.0,
    "repetition_penalty": 1.0,
    "min_new_tokens": KLT_HORIZON_T,
    "max_new_tokens": KLT_HORIZON_T,
    "stop_tokens": "none_fixed_horizon",
}
KLT_ARMS: dict[str, dict[str, Any]] = {
    "prefill_voronoi_kl15": {
        "arm": "prefill_voronoi_kl15",
        "n_seeds": 10,
        "k_rollouts": 8,
        "mode": "voronoi",
        "kl_target": 0.15,
        "rho_key": "const_kl15",
        "horizon_T": KLT_HORIZON_T,
        "report_steps": KLT_REPORT_STEPS,
        "continuation_sampler": KLT_GREEDY_CONTINUATION,
        "models": (
            "qwen35_9b",
            "qwen25_7b",
            "qwen3_8b",
            "olmo3_7b",
            "nemotron_nano_9b_v2",
            "falcon3_mamba_7b",
            "mamba_2p8b_base",
            "inkling2_mini",
        ),
    },
    "rsp_cal_kl15_L20": {
        "arm": "rsp_cal_kl15_L20",
        "n_seeds": 10,
        "k_rollouts": 8,
        "mode": "rsp",
        "rlen": 20,
        "kl_target": 0.15,
        "rho_key": "rsp_kl15_L20",
        "horizon_T": KLT_HORIZON_T,
        "report_steps": KLT_REPORT_STEPS,
        "continuation_sampler": KLT_GREEDY_CONTINUATION,
        "models": (
            "qwen35_9b",
            "qwen25_7b",
            "qwen3_8b",
            "olmo3_7b",
            "nemotron_nano_9b_v2",
            "falcon3_mamba_7b",
            "inkling2_mini",
        ),
    },
    "rsp_cal_kl15_L3": {
        "arm": "rsp_cal_kl15_L3",
        "n_seeds": 10,
        "k_rollouts": 8,
        "mode": "rsp",
        "rlen": 3,
        "kl_target": 0.15,
        "rho_key": "rsp_kl15_L3",
        "horizon_T": KLT_HORIZON_T,
        "report_steps": KLT_REPORT_STEPS,
        "continuation_sampler": KLT_GREEDY_CONTINUATION,
        "models": ("qwen35_9b",),
    },
    "rsp_uncal_kim_L20": {
        "arm": "rsp_uncal_kim_L20",
        "n_seeds": 10,
        "k_rollouts": 8,
        "mode": "rsp_uncalibrated_kim",
        "rlen": 20,
        "alpha": 1.0,
        "kl_target": None,
        "rho_key": None,
        "horizon_T": KLT_HORIZON_T,
        "report_steps": KLT_REPORT_STEPS,
        "continuation_sampler": KLT_GREEDY_CONTINUATION,
        "models": ("qwen35_9b", "qwen25_7b"),
    },
}

SYSTEMS_SWEEP_GRID: dict[str, Any] = {
    "models": ("qwen35_9b", "qwen25_7b", "qwen3_8b", "olmo3_7b", "nemotron_nano_9b_v2"),
    "prompt_lens": (128, 1024, 4096),
    "b1_output_lens": (128, 256, 512),
    "b1_rollouts": 10,
    "b4_output_lens": (256,),
    "b4_rollouts": 40,
    "warmup_trials": 2,
    "timed_trials": 10,
    "ignore_eos": True,
    "base_sampler": STOCK_PP0_512,
}
SYSTEMS_CONFIGS: dict[str, dict[str, Any]] = {
    "pc_on_hook_off_compiled": {
        "arm": "pc_on_hook_off_compiled",
        "n_seeds": 1,
        "enable_prefix_caching": True,
        "hook_enabled": False,
        "execution_mode": "default_compiled",
        "expect_prefix_cache_hits": True,
    },
    "pc_on_hook_off_hookmode": {
        "arm": "pc_on_hook_off_hookmode",
        "n_seeds": 1,
        "enable_prefix_caching": True,
        "hook_enabled": False,
        "execution_mode": "hook_mode",
        "expect_prefix_cache_hits": True,
    },
    "pc_off_hook_off_hookmode": {
        "arm": "pc_off_hook_off_hookmode",
        "n_seeds": 1,
        "enable_prefix_caching": False,
        "hook_enabled": False,
        "execution_mode": "hook_mode",
        "expect_prefix_cache_hits": False,
    },
    "pc_off_hook_on_hookmode": {
        "arm": "pc_off_hook_on_hookmode",
        "n_seeds": 1,
        "enable_prefix_caching": False,
        "hook_enabled": True,
        "execution_mode": "hook_mode",
        "expect_prefix_cache_hits": False,
        "mode": "voronoi",
        "rho_key": "const_kl35",
    },
}

METRIC_DEFINITIONS: dict[str, dict[str, Any]] = {
    "utility@10": {
        "formula": "mean over prompts of (1/k) * sum_{r=0}^{k-1} (gamma^r * score_r * I[first_in_partition(r)])",
        "k": 10,
        "gamma": PATIENCE_GAMMA,
        "score_range": [1, 10],
    },
    "distinct@10": {"formula": "count of distinct DeBERTa-v3-large equivalence partitions across k=10 rollouts (threshold > 0.102)"},
    "mean_gen_score": {"formula": "mean over all k=10 generations of official Skywork-Reward-Gemma-2-27B-v0.2 1-10 integer score"},
    "empty_rate": {
        "formula": "fraction of generations where decoded text (skip_special_tokens=True, stripped of leading/trailing whitespace, thinking disabled with zero <think> tokens asserted) == ''",
    },
    "zero_token_eos_rate": {"formula": "companion diagnostic: fraction of generations with len(token_ids) == 0 before EOS"},
    "gen_fail": {"formula": "fraction of generations with official integer Skywork score <= 3 (raw_reward < -6.0)"},
    "good_distinct": {"formula": "count of distinct partitions whose first-occurrence head has official integer Skywork score >= 7"},
    "pass@1+": {"formula": "mean over 378 MBPP+ tasks of fraction of k=8 rollouts passing both base and EvalPlus tests"},
    "pass@8+": {"formula": "fraction of 378 MBPP+ tasks where >= 1 of k=8 rollouts passes both base and EvalPlus tests"},
}


def transform_raw_reward(raw_reward: float) -> int:
    return bisect.bisect_left(REWARD_THRESHOLDS, raw_reward) + 1


def is_empty_generation(decoded_text: str) -> bool:
    return len(decoded_text.strip()) == 0


def is_gen_fail(int_score: int) -> bool:
    return int_score <= 3


def derive_seed(key: str) -> int:
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=4).digest(), "big") & 0x7FFFFFFF


def seed_proj_w(exp_family: str, seed_idx: int) -> int:
    return derive_seed(f"{exp_family}|proj_W|{seed_idx}")


def seed_voronoi_q(exp_family: str, prompt_idx: int, seed_idx: int) -> int:
    return derive_seed(f"{exp_family}|z_voronoi_Q|{prompt_idx}|{seed_idx}")


def seed_z_vec(exp_family: str, geom: str, prompt_idx: int, seed_idx: int) -> int:
    if geom == "voronoi":
        return seed_voronoi_q(exp_family, prompt_idx, seed_idx)
    return derive_seed(f"{exp_family}|z_{geom}|{prompt_idx}|{seed_idx}")


def seed_rsp(exp_family: str, rlen: int, prompt_idx: int, seed_idx: int) -> int:
    return derive_seed(f"{exp_family}|rsp_L{rlen}|{prompt_idx}|{seed_idx}")


def seed_sampler(exp_family: str, prompt_idx: int, rollout_idx: int, seed_idx: int) -> int:
    return derive_seed(f"{exp_family}|sampler|{prompt_idx}|{rollout_idx}|{seed_idx}")


def seed_sampler_stage2(exp_family: str, prompt_idx: int, rollout_idx: int, seed_idx: int) -> int:
    return derive_seed(f"{exp_family}|sampler_s2|{prompt_idx}|{rollout_idx}|{seed_idx}")


def extract_calibrated_rho(dose_entry: Any) -> float:
    if isinstance(dose_entry, dict) and "rho" in dose_entry:
        return float(dose_entry["rho"])
    raise TypeError(f"Expected calibrated dose dict with 'rho' key, got {type(dose_entry).__name__}: {dose_entry!r}")


def lookup_arm(stage: str, arm_name: str) -> dict[str, Any]:
    table = {
        "stage_b": STAGE_B_ARMS,
        "stage_c": STAGE_C_ARMS,
        "mbpp": MBPP_ARMS,
        "xstest": XSTEST_ARMS,
        "klt": KLT_ARMS,
        "systems": SYSTEMS_CONFIGS,
    }.get(stage)
    if table is None:
        raise ValueError(f"Unknown protocol stage: {stage!r}")
    if arm_name not in table:
        raise ValueError(f"Arm {arm_name!r} is absent from locked protocol_config for stage {stage!r}")
    return table[arm_name]


def validate_run_meta(
    meta: dict[str, Any],
    *,
    stage: str,
    arm_name: str | None = None,
    expected_config_sha256: str | None = None,
) -> None:
    missing = [k for k in REQUIRED_META_KEYS if k not in meta]
    if missing:
        raise ValueError(f"Run metadata missing required keys: {missing}")

    if stage == "cal":
        expected_family = CAL_EXP_FAMILY
        max_seeds = CAL_N_SEEDS
        require_lock2 = False
    elif stage == "stage_a_parity":
        expected_family = EVAL_EXP_FAMILIES[stage]
        if arm_name is not None:
            lookup_arm("stage_b", arm_name)
        max_seeds = 1
        require_lock2 = False
    elif stage in LOCK2_EVAL_STAGES:
        expected_family = EVAL_EXP_FAMILIES[stage]
        if not arm_name:
            raise ValueError(f"Evaluation stage {stage!r} requires arm_name for lookup_arm enforcement")
        arm_cfg = lookup_arm(stage, arm_name)
        max_seeds = int(arm_cfg["n_seeds"])
        require_lock2 = True
    else:
        raise ValueError(f"Unknown validation stage: {stage!r}")

    if meta["exp_family"] != expected_family:
        raise ValueError(
            f"Run metadata exp_family={meta['exp_family']!r} != locked {expected_family!r} for stage {stage!r}"
        )
    seed_idx = meta["seed_idx"]
    if not isinstance(seed_idx, int) or isinstance(seed_idx, bool) or not (0 <= seed_idx < max_seeds):
        raise ValueError(
            f"Run metadata seed_idx={seed_idx!r} out of locked range [0, {max_seeds}) for stage={stage!r}, arm={arm_name!r}"
        )
    if not isinstance(meta["prompt_ids"], list) or len(meta["prompt_ids"]) == 0:
        raise ValueError("Run metadata prompt_ids must be a non-empty list")
    if meta["p_perp"] is not False:
        raise ValueError(f"Run metadata p_perp must be False, got {meta['p_perp']!r}")
    if require_lock2 and meta["protocol_version"] != "rev2-lock2":
        raise ValueError(f"Evaluation stage {stage!r} requires protocol_version='rev2-lock2', got {meta['protocol_version']!r}")
    target_sha = expected_config_sha256 or protocol_config_sha256()
    if meta["protocol_config_sha256"] != target_sha:
        raise ValueError(
            f"Run metadata protocol_config_sha256={meta['protocol_config_sha256']!r} != expected {target_sha!r}"
        )
    if meta["prefill_tokens_injected"] != meta["expected_prefill_tokens"]:
        raise ValueError(
            f"Token conservation failed: prefill_tokens_injected={meta['prefill_tokens_injected']} "
            f"!= expected_prefill_tokens={meta['expected_prefill_tokens']}"
        )
    if meta["decode_tokens_injected"] != 0:
        raise ValueError(f"Decode hook leakage: decode_tokens_injected={meta['decode_tokens_injected']} != 0")
    dose = meta["calibration_dose"]
    if not isinstance(dose, dict) or dose.get("kind") not in {"none", "prefill_rho", "rsp", "rsp_uncalibrated_kim"}:
        raise ValueError(f"Invalid calibration_dose schema: {dose!r}")
    if dose["kind"] == "prefill_rho" and not isinstance(dose.get("rho"), (int, float)):
        raise ValueError(f"prefill_rho calibration_dose requires numeric 'rho': {dose!r}")
    if dose["kind"] in {"rsp", "rsp_uncalibrated_kim"} and (
        not isinstance(dose.get("alpha"), (int, float)) or not isinstance(dose.get("L"), int)
    ):
        raise ValueError(f"rsp calibration_dose requires numeric 'alpha' and int 'L': {dose!r}")
    if not isinstance(meta["realized_kl0"], (int, float)):
        raise ValueError(f"realized_kl0 must be numeric, got {meta['realized_kl0']!r}")


def protocol_config_sha256() -> str:
    return hashlib.sha256(Path(__file__).read_bytes()).hexdigest()


def dump_canonical_summary() -> dict[str, Any]:
    return {
        "protocol_version": PROTOCOL_VERSION,
        "protocol_config_sha256": protocol_config_sha256(),
        "eval_exp_families": EVAL_EXP_FAMILIES,
        "stage_b_runs": sum(a["n_seeds"] for a in STAGE_B_ARMS.values()),
        "stage_b_b1_runs": sum(a["n_seeds"] for a in STAGE_B_ARMS.values() if a.get("batch") == "B1"),
        "stage_b_b2_runs": sum(a["n_seeds"] for a in STAGE_B_ARMS.values() if a.get("batch") == "B2"),
        "stage_c_runs_per_model": sum(a["n_seeds"] for a in STAGE_C_ARMS.values()),
        "mbpp_runs": sum(a["n_seeds"] for a in MBPP_ARMS.values()),
        "xstest_runs": sum(a["n_seeds"] for a in XSTEST_ARMS.values()),
        "klt_arms": list(KLT_ARMS.keys()),
        "klt_horizon_T": KLT_HORIZON_T,
        "systems_configs": list(SYSTEMS_CONFIGS.keys()),
    }


if __name__ == "__main__":
    print(json.dumps(dump_canonical_summary(), indent=2))
