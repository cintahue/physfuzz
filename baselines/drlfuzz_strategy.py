"""
DRLFuzz baseline strategy for PhysFuzz.

Faithful reimplementation of the core algorithms from:
  Wan, Li, Lin, Cai, and Zheng. "Coverage-guided fuzzing for deep reinforcement
  learning systems." JSS 2024.

Core components:
  1. Single-step gradient ascent mutation (maximizing TD-error / danger proxy)
     with box-constraint clipping only (no manifold projection).
  2. KD-tree nearest-neighbor coverage analysis for novelty-guided seed
     acceptance.
  3. Worst-first deterministic selection: mutate the bottom alpha-fraction
     of seeds by score; replace the rest with coverage-guided random sampling.

Adaptations for the PhysFuzz pipeline:
  - DRLFuzz originally uses TD-error of a Q-network as the gradient signal.
    Since PhysFuzz policies are PPO (actor-only, no Q-network), the danger
    objective J_danger is used as a substitute gradient signal. This provides
    the same directional information while being compatible with actor-only
    architectures. The key DRLFuzz contribution being compared is the
    coverage mechanism (KD-tree) and selection strategy (worst-first), not
    the specific gradient signal.
  - The mutation is single-step (not multi-step PGD), matching the original.
"""

import logging
import numpy as np
from scipy import spatial
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

class KDTreeCoverage:
    """DRLFuzz state-space coverage analyzer using KD-tree nearest-neighbor.
    Maintains a global set of all observed states and provides novelty
    checks via Euclidean nearest-neighbor distance. The KD-tree is rebuilt
    after each iteration to incorporate newly discovered states.
    Reference: DRLFuzz Section 4.2 (Coverage Analyzer).
    """
    def __init__(self, delta: float = 0.3, delta_decay: float = 0.9):
        """
        Args:
            delta: minimum Euclidean distance for a state to be considered novel.
                   In the original DRLFuzz this is 20 (integer-valued game states);
                   for continuous joint space, 0.3 rad is used (matching the
                   deduplication threshold for fair comparison).
            delta_decay: multiplicative decay applied to delta when random
                         generation fails to find a novel state within a budget.
        """
        self.delta = delta
        self.delta_decay = delta_decay
        self._all_states: List[np.ndarray] = []
        self._kdtree: Optional[spatial.KDTree] = None

    def is_novel(self, q: np.ndarray) -> bool:
        """Check whether q is at least delta away from all known states.
        Args:
            q: (n,) joint configuration.
        Returns:
            True if q is novel (distance to nearest neighbor > delta).
        """
        if self._kdtree is None or len(self._all_states) == 0:
            return True
        dist, _ = self._kdtree.query(q)
        return dist > self.delta

    def get_distance(self, q: np.ndarray) -> float:
        """Return Euclidean distance to nearest neighbor in the coverage set.
        Args:
            q: (n,) joint configuration.
        Returns:
            Distance to nearest known state, or inf if coverage set is empty.
        """
        if self._kdtree is None or len(self._all_states) == 0:
            return float('inf')
        dist, _ = self._kdtree.query(q)
        return float(dist)

    def add_state(self, q: np.ndarray):
        """Add a state to the coverage set (does NOT rebuild the tree)."""
        self._all_states.append(q.copy())

    def add_if_novel(self, q: np.ndarray) -> bool:
        """Add state only if it is novel. Returns True if added."""
        if self.is_novel(q):
            self.add_state(q)
            return True
        return False

    def rebuild(self):
        """Rebuild the KD-tree from all accumulated states.
        Called at the end of each fuzzing iteration/epoch, following the
        original DRLFuzz implementation.
        """
        if self._all_states:
            data = np.array(self._all_states)
            self._kdtree = spatial.KDTree(data, leafsize=max(16, len(data) // 10))

    @property
    def size(self) -> int:
        return len(self._all_states)

    def generate_novel_random(
        self,
        limits_lower: np.ndarray,
        limits_upper: np.ndarray,
        max_attempts: int = 1000,
    ) -> np.ndarray:
        """Generate a random joint configuration that is novel w.r.t. coverage.
        Reference: DRLFuzz randFun(coverage=True).
        Args:
            limits_lower: (n,) joint lower limits.
            limits_upper: (n,) joint upper limits.
            max_attempts: maximum sampling attempts before shrinking delta.
        Returns:
            (n,) novel random joint configuration.
        """
        for attempt in range(max_attempts):
            q = np.random.uniform(limits_lower, limits_upper)
            if self.is_novel(q):
                self.add_state(q)
                return q
            if attempt == max_attempts // 2:
                # Adaptive delta shrinkage (following original DRLFuzz)
                self.delta *= self.delta_decay
                logger.debug(f"KDTreeCoverage: delta shrunk to {self.delta:.4f}")
        # Fallback: accept anyway
        q = np.random.uniform(limits_lower, limits_upper)
        self.add_state(q)
        return q

class DRLFuzzStrategy:
    """DRLFuzz baseline: single-step gradient + KD-tree coverage + worst-first selection.
    This class manages the DRLFuzz-specific seed pool and coverage state.
    It is instantiated once per fuzzing campaign and called from the main
    PhysFuzz fuzzer loop.
    The DRLFuzz architecture differs from PhysFuzz's single-seed iteration:
    DRLFuzz uses a fixed-size pool (num seeds) and applies batch
    selection/replacement each iteration. To integrate into PhysFuzz's
    per-episode loop, the pool is maintained internally and a single seed
    is yielded per call.
    """
    def __init__(
        self,
        n_joints: int,
        limits_lower: np.ndarray,
        limits_upper: np.ndarray,
        pool_size: int = 100,
        alpha: float = 0.1,
        coverage_delta: float = 0.3,
        inner_delta: float = 0.3,
    ):
        """
        Args:
            n_joints: number of actuated joints.
            limits_lower: (n,) joint lower limits.
            limits_upper: (n,) joint upper limits.
            pool_size: seed pool size (default 100, matching original).
            alpha: fraction of worst seeds to mutate (default 0.1).
            coverage_delta: KD-tree novelty distance threshold.
            inner_delta: minimum distance between states recorded during a
                         single rollout (prevents coverage set explosion).
        """
        self.n_joints = n_joints
        self.limits_lower = np.array(limits_lower, dtype=np.float64)
        self.limits_upper = np.array(limits_upper, dtype=np.float64)
        self.pool_size = pool_size
        self.alpha = alpha
        self.inner_delta = inner_delta
        self.coverage = KDTreeCoverage(delta=coverage_delta)
        # Seed pool: list of (q, score) pairs
        self.pool: List[np.ndarray] = []
        self.scores: List[float] = []
        # Iteration tracking
        self._current_pool_index: int = 0
        self._iteration: int = 0
        self._needs_selection: bool = True
        # Pre-computed selection result
        self._mutate_indices: List[int] = []
        self._replace_indices: List[int] = []

    def initialize_pool(self):
        """Fill the initial pool with coverage-guided random seeds."""
        self.pool = []
        self.scores = []
        for _ in range(self.pool_size):
            q = self.coverage.generate_novel_random(
                self.limits_lower, self.limits_upper
            )
            self.pool.append(q)
            self.scores.append(0.0)
        self.coverage.rebuild()
        self._current_pool_index = 0
        self._needs_selection = False
        logger.info(f"DRLFuzz: Initialized pool with {self.pool_size} seeds, "
                    f"coverage set size={self.coverage.size}")

    def get_next_seed(self) -> Tuple[np.ndarray, int]:
        """Get the next seed to evaluate from the current pool.
        Returns:
            (q, pool_index): joint configuration and its index in the pool.
        """
        if not self.pool:
            self.initialize_pool()
        idx = self._current_pool_index
        q = self.pool[idx].copy()
        self._current_pool_index += 1
        # When we've evaluated all seeds, trigger selection for next iteration
        if self._current_pool_index >= len(self.pool):
            self._needs_selection = True
        return q, idx

    def report_score(self, pool_index: int, score: float):
        """Report the evaluation score for a pool entry.
        Args:
            pool_index: index in self.pool.
            score: evaluation result (e.g., negative cumulative reward;
                   lower = worse = more interesting for fuzzing).
        """
        if 0 <= pool_index < len(self.scores):
            self.scores[pool_index] = score

    def record_rollout_states(self, states: np.ndarray):
        """Record states from a rollout into the coverage set.
        Applies inner_delta filtering: only states that are at least
        inner_delta away from the last recorded state are added.
        Args:
            states: (T, d) array of states observed during rollout.
        """
        if len(states) == 0:
            return
        last_recorded = states[0]
        self.coverage.add_if_novel(last_recorded)
        for t in range(1, len(states)):
            dist = np.linalg.norm(states[t] - last_recorded)
            if dist > self.inner_delta:
                last_recorded = states[t]
                self.coverage.add_if_novel(last_recorded)

    def end_of_iteration(self):
        """Perform DRLFuzz's end-of-iteration selection and replacement.
        Reference: DRLFuzz main loop — sort by score ascending (worst first),
        mutate bottom alpha-fraction, replace rest with coverage-guided random.
        """
        if not self._needs_selection:
            return
        n = len(self.pool)
        if n == 0:
            self.initialize_pool()
            return
        # Sort by score ascending (lowest/worst first)
        idx_sorted = np.argsort(self.scores)
        n_mutate = max(1, int(n * self.alpha))
        new_pool = [None] * n
        new_scores = [0.0] * n
        # Bottom alpha-fraction: keep (will be mutated during next iteration)
        for rank, orig_idx in enumerate(idx_sorted):
            if rank < n_mutate:
                new_pool[rank] = self.pool[orig_idx].copy()
                new_scores[rank] = self.scores[orig_idx]
            else:
                # Replace with coverage-guided random
                q_new = self.coverage.generate_novel_random(
                    self.limits_lower, self.limits_upper
                )
                new_pool[rank] = q_new
                new_scores[rank] = 0.0
        self.pool = new_pool
        self.scores = new_scores
        # Rebuild KD-tree with all accumulated states
        self.coverage.rebuild()
        self._current_pool_index = 0
        self._needs_selection = False
        self._iteration += 1
        logger.debug(f"DRLFuzz: Iteration {self._iteration}, "
                     f"coverage set={self.coverage.size}, "
                     f"pool_size={len(self.pool)}")

    def mutate_single_step(
        self,
        q: np.ndarray,
        gradient: np.ndarray,
        step_size: float = 0.05,
    ) -> np.ndarray:
        """DRLFuzz mutation: single-step gradient ascent + box clipping.
        Reference: DRLFuzz Algorithm 1 (mutator).
        The original uses TD-error gradient; here J_danger gradient is used
        as a compatible substitute (see module docstring).
        Args:
            q: (n,) current joint configuration.
            gradient: (n,) gradient of the danger objective w.r.t. q.
            step_size: learning rate (l in original DRLFuzz).
        Returns:
            (n,) mutated configuration, clipped to joint limits.
        """
        grad_norm = np.linalg.norm(gradient)
        if grad_norm < 1e-10:
            # Gradient vanished — fallback to random (matching original behavior)
            return self.coverage.generate_novel_random(
                self.limits_lower, self.limits_upper
            )
        # Single-step gradient ascent (not descent — maximizing danger/TD-error)
        q_new = q + step_size * gradient / grad_norm
        q_new = np.clip(q_new, self.limits_lower, self.limits_upper)
        # Check if mutation actually changed the state
        if np.allclose(q_new, q, atol=1e-6):
            # Mutation stalled — replace with random (matching original fallback)
            return self.coverage.generate_novel_random(
                self.limits_lower, self.limits_upper
            )
        return q_new

    def should_mutate(self, pool_index: int) -> bool:
        """Check whether a seed at pool_index should be mutated (vs random-replaced).
        In DRLFuzz, the bottom alpha-fraction (worst scores) are mutated.
        This method is called per-seed to decide the mutation type.
        """
        n_mutate = max(1, int(len(self.pool) * self.alpha))
        return pool_index < n_mutate

    @property
    def iteration(self) -> int:
        return self._iteration
