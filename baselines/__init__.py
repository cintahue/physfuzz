"""
Baseline mutation strategies for PhysFuzz comparative evaluation.

MDPFuzz (Pang et al., ISSTA'22): Black-box coverage-guided fuzzing for MDPs.
DRLFuzz (Wan et al., JSS'24): Gradient-guided coverage-based DRL testing.
"""

from physfuzz.baselines.mdpfuzz_strategy import MDPFuzzStrategy
from physfuzz.baselines.drlfuzz_strategy import DRLFuzzStrategy

__all__ = ["MDPFuzzStrategy", "DRLFuzzStrategy"]
