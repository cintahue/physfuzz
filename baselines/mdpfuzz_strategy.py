"""
MDPFuzz baseline strategy for PhysFuzz.

Faithful reimplementation of the core algorithms from:
  Pang, Yuan, and Wang. "MDPFuzz: Testing Models Solving Markov Decision
  Processes." ISSTA 2022.

Core components:
  1. Random perturbation mutation (no gradient, no manifold projection)
  2. Sensitivity-weighted seed selection (reward delta to perturbation)
  3. DynEM online GMM for state-sequence freshness (Seq_Fresh)

Differences from the original MDPFuzz:
  - Mutation target is joint configuration q (continuous), not discrete terrain
    parameters or vehicle poses.
  - The crash oracle, physical validity filter, and deduplication are provided by
    the PhysFuzz pipeline (shared across all strategies for fair comparison).
  - GMM is fitted over flattened rollout state sequences, matching the original
    factored MDP density P(s_0) * prod P(s_{t+1}|s_t).
"""

import logging
import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

class DynEMGaussianMixture:
    """Online Gaussian Mixture Model with DynEM incremental updates.
    Maintains sufficient statistics S_k = {S_k^0, S_k^1, S_k^2} for each
    component k, enabling single-pass online updates without storing raw data.
    Reference: MDPFuzz Section 5.2, Algorithm 3.
    """
    def __init__(self, K: int = 10, gamma: float = 0.1):
        self.K = K
        self.gamma = gamma    # online learning rate (1/iter in original, fixed at 1/10)
        self.weights: Optional[np.ndarray] = None    # (K,)
        self.means: Optional[np.ndarray] = None      # (K, d)
        self.covs: Optional[np.ndarray] = None        # (K, d, d)
        self._S: Optional[List] = None                # sufficient stats [{0, 1, 2}, ...]
        self._initialized = False
        self._d: int = 0

    def initialize(self, data: np.ndarray):
        """Initialize GMM parameters from first trajectory data.
        Args:
            data: (N, d) array of state vectors.
        """
        N, d = data.shape
        self._d = d
        K = min(self.K, max(1, N // 2))
        self.K = K
        self.weights = np.ones(K) / K
        self.means = np.zeros((K, d))
        self.covs = np.array([np.eye(d) for _ in range(K)])
        self._S = []
        chunk = max(1, N // K)
        for k in range(K):
            start = k * chunk
            end = min(start + chunk, N)
            subset = data[start:end]
            w = 1.0 / K
            mean = np.mean(subset, axis=0)
            self.weights[k] = w
            self.means[k] = mean
            # Initialize covariance as identity (following original MDPFuzz)
            self.covs[k] = np.eye(d)
            self._S.append({
                0: w,
                1: w * mean,
                2: w * np.eye(d),
            })
        self._initialized = True

    def pdf(self, x: np.ndarray) -> Tuple[float, np.ndarray]:
        """Evaluate mixture density at point x.
        Args:
            x: (d,) state vector.
        Returns:
            (total_pdf, component_pdfs): scalar total density and per-component
            densities (K,).
        """
        if not self._initialized:
            return 1.0, np.ones(self.K) / self.K
        d = self._d
        comp_pdf = np.zeros(self.K)
        for k in range(self.K):
            diff = x - self.means[k]
            cov = self.covs[k]
            # Regularize for numerical stability
            cov_reg = cov + 1e-6 * np.eye(d)
            try:
                sign, logdet = np.linalg.slogdet(cov_reg)
                if sign <= 0:
                    comp_pdf[k] = 1e-10
                    continue
                inv_cov = np.linalg.solve(cov_reg, diff)
                log_p = -0.5 * (d * np.log(2 * np.pi) + logdet + diff @ inv_cov)
                comp_pdf[k] = self.weights[k] * np.exp(np.clip(log_p, -500, 500))
            except np.linalg.LinAlgError:
                comp_pdf[k] = 1e-10
        comp_pdf = np.maximum(comp_pdf, 1e-10)
        total = np.sum(comp_pdf)
        return total, comp_pdf

    def online_update(self, x: np.ndarray):
        """Single-step DynEM update using data point x.
        Reference: MDPFuzz Algorithm 3 / Section 5.2.
        Updates sufficient statistics with fixed learning rate gamma.
        """
        if not self._initialized:
            return
        _, comp_pdf = self.pdf(x)
        responsibilities = comp_pdf / (np.sum(comp_pdf) + 1e-30)
        d = self._d
        for k in range(self.K):
            r_k = responsibilities[k]
            self._S[k][0] += self.gamma * (r_k - self._S[k][0])
            self._S[k][1] += self.gamma * (r_k * x - self._S[k][1])
            outer = np.outer(x, x)
            self._S[k][2] += self.gamma * (r_k * outer - self._S[k][2])
            # Recover parameters from sufficient statistics
            s0 = max(self._S[k][0], 1e-10)
            self.weights[k] = s0
            self.means[k] = self._S[k][1] / s0
            raw_cov = self._S[k][2] / s0 - np.outer(self.means[k], self.means[k])
            # PSD projection: clamp eigenvalues
            try:
                eigvals, eigvecs = np.linalg.eigh(raw_cov)
                eigvals = np.maximum(eigvals, 1e-3)
                self.covs[k] = eigvecs @ np.diag(eigvals) @ eigvecs.T
            except np.linalg.LinAlgError:
                self.covs[k] = np.eye(d)
        # Renormalize weights
        w_sum = np.sum(self.weights)
        if w_sum > 0:
            self.weights /= w_sum

class GMMCoverage:
    """MDPFuzz state-sequence freshness estimator.
    Maintains two GMMs:
      - Marginal GMM: density over individual states s_t
      - Conditional GMM: density over transition pairs (s_t, s_{t+1})
    The MDP trajectory density is factored as:
      P(trajectory) = P(s_0) * prod_{t=0}^{T-2} P(s_{t+1} | s_t)
    where the conditional is approximated as:
      P(s_{t+1} | s_t) ~= P(s_t, s_{t+1}) / P(s_t), clamped to [0, 1].
    Reference: MDPFuzz Section 5.2.
    """
    def __init__(self, K: int = 10, threshold: float = 0.1, gamma: float = 0.1):
        self.gmm_marginal = DynEMGaussianMixture(K=K, gamma=gamma)
        self.gmm_cond = DynEMGaussianMixture(K=K, gamma=gamma)
        self.threshold = threshold
        self._initialized = False

    def compute_freshness(self, states: np.ndarray) -> float:
        """Compute trajectory freshness (low value = novel trajectory).
        Args:
            states: (T, d) array of states from a rollout.
        Returns:
            Scalar density value. Lower = more novel.
        """
        if len(states) < 2:
            return 1.0
        states = np.array(states, dtype=np.float64)
        T, d = states.shape
        # Build transition pairs: (s_t || s_{t+1})
        pairs = np.hstack([states[:-1], states[1:]])  # (T-1, 2d)
        # Initialize GMMs on first call
        if not self._initialized:
            self.gmm_marginal.initialize(states)
            self.gmm_cond.initialize(pairs)
            self._initialized = True
            return self.threshold  # neutral value on first call
        # P(s_0)
        total_density, _ = self.gmm_marginal.pdf(states[0])
        # Compute marginal densities for each state
        marginal_densities = np.zeros(T)
        for t in range(T):
            marginal_densities[t], _ = self.gmm_marginal.pdf(states[t])
        # Compute pair densities and chain-rule conditional
        for t in range(T - 1):
            pair_density, _ = self.gmm_cond.pdf(pairs[t])
            marginal_t = max(marginal_densities[t], 1e-10)
            conditional = min(pair_density / marginal_t, 1.0)
            total_density *= conditional
        # If novel (low density), trigger DynEM update
        if total_density < self.threshold:
            self.gmm_marginal.online_update(states[0])
            # Update conditional GMM on lowest-density transitions
            pair_densities = []
            for t in range(T - 1):
                pd, _ = self.gmm_cond.pdf(pairs[t])
                pair_densities.append(pd)
            n_update = max(1, (T - 1) // 10)  # bottom 10%
            worst_indices = np.argsort(pair_densities)[:n_update]
            for idx in worst_indices:
                self.gmm_cond.online_update(pairs[idx])
        return total_density

@dataclass
class MDPFuzzSeed:
    """Per-seed metadata for MDPFuzz corpus management."""
    q: np.ndarray                   # joint configuration
    reward: float = 0.0            # cumulative episode reward
    sensitivity: float = 1.0       # reward sensitivity to perturbation
    coverage: float = 0.0          # GMM density (Seq_Fresh)
    count: int = 5                 # remaining mutation budget
    original_q: Optional[np.ndarray] = None  # ancestor (for debugging)

class MDPFuzzStrategy:
    """MDPFuzz baseline: random mutation + sensitivity selection + GMM coverage.
    This class manages the MDPFuzz-specific seed corpus and coverage state.
    It is instantiated once per fuzzing campaign and called from the main
    PhysFuzz fuzzer loop.
    """
    def __init__(
        self,
        n_joints: int,
        limits_lower: np.ndarray,
        limits_upper: np.ndarray,
        gmm_K: int = 10,
        gmm_threshold: float = 0.1,
        seed_budget: int = 5,
        n_sensitivity_probes: int = 5,
        sensitivity_delta: float = 0.02,
    ):
        self.n_joints = n_joints
        self.limits_lower = np.array(limits_lower, dtype=np.float64)
        self.limits_upper = np.array(limits_upper, dtype=np.float64)
        self.gmm_K = gmm_K
        self.seed_budget = seed_budget
        self.n_sensitivity_probes = n_sensitivity_probes
        self.sensitivity_delta = sensitivity_delta
        self.coverage = GMMCoverage(K=gmm_K, threshold=gmm_threshold)
        # Corpus
        self.corpus: List[MDPFuzzSeed] = []
        self.current_seed: Optional[MDPFuzzSeed] = None
        self._current_index: Optional[int] = None

    def mutate(self, q: np.ndarray, step_size: float = 0.05) -> np.ndarray:
        """MDPFuzz mutation: Gaussian perturbation + box clipping.
        No gradient. No manifold projection. This is faithful to the
        original MDPFuzz which uses purely random perturbation.
        Args:
            q: (n,) current joint configuration.
            step_size: standard deviation of Gaussian noise.
        Returns:
            (n,) mutated joint configuration, clipped to limits.
        """
        noise = np.random.randn(len(q)) * step_size
        q_new = q + noise
        q_new = np.clip(q_new, self.limits_lower, self.limits_upper)
        return q_new

    def select_seed(self) -> Optional[MDPFuzzSeed]:
        """Select a seed from the corpus, weighted by sensitivity.
        Reference: MDPFuzz get_pose() — proportional to entropy (=sensitivity).
        Returns:
            Selected seed, or None if corpus is empty.
        """
        if not self.corpus:
            return None
        sensitivities = np.array([s.sensitivity for s in self.corpus])
        sensitivities = np.maximum(sensitivities, 1e-6)
        probs = sensitivities / sensitivities.sum()
        idx = np.random.choice(len(self.corpus), p=probs)
        seed = self.corpus[idx]
        seed.count -= 1
        self._current_index = idx
        self.current_seed = seed
        if seed.count <= 0:
            self.corpus.pop(idx)
            self._current_index = None
        return seed

    def add_or_update_seed(
        self,
        q: np.ndarray,
        reward: float,
        sensitivity: float,
        coverage: float,
        original_q: Optional[np.ndarray] = None,
    ):
        """Add a new seed or update the current one in the corpus.
        Reference: MDPFuzz further_mutation().
        """
        new_seed = MDPFuzzSeed(
            q=q.copy(),
            reward=reward,
            sensitivity=max(sensitivity, 1e-6),
            coverage=coverage,
            count=self.seed_budget,
            original_q=original_q.copy() if original_q is not None else q.copy(),
        )
        if self._current_index is not None and self._current_index < len(self.corpus):
            # Update in place
            self.corpus[self._current_index] = new_seed
        else:
            # Append new entry
            self.corpus.append(new_seed)

    def record_crash(self):
        """Evict the current seed on crash discovery.
        Reference: MDPFuzz add_crash().
        """
        if self._current_index is not None and self._current_index < len(self.corpus):
            self.corpus.pop(self._current_index)
            self._current_index = None

    def update_coverage(self, rollout_states: np.ndarray) -> float:
        """Update GMM coverage with a new rollout trajectory.
        Args:
            rollout_states: (T, d) observed states during rollout.
        Returns:
            Freshness score (low = novel).
        """
        return self.coverage.compute_freshness(rollout_states)

    @property
    def corpus_size(self) -> int:
        return len(self.corpus)
