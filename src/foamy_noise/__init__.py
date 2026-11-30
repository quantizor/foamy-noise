"""Foamy Noise: prefill-perturbation evaluation harness and locked protocol configs."""
from __future__ import annotations

import sys

from foamy_noise import protocol_config

# Register the byte-locked protocol_config module under its bare name so that
# the byte-locked protocol_config_a2.py fallback import shares the exact same
# module object without modifying either locked file.
sys.modules.setdefault("protocol_config", protocol_config)

__all__ = ["protocol_config"]
