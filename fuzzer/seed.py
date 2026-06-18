import numpy as np
from typing import Optional, List, Dict, Callable, Tuple, Set
from dataclasses import dataclass
import heapq
import random
from collections import deque
import os
from pathlib import Path

from .types import Seed, MutationStrategy, FuzzerConfig

def _load_yaml_dict(path: str) -> dict:
    try:
        import yaml
        with open(path, "r") as f:
            return yaml.safe_load(f)
    except Exception:
        txt = Path(path).read_text()
        raise RuntimeError("PyYAML not available and fallback parser is not implemented for this yaml.")

class SeedQueue:
    def __init__(
        self,
        config: Optional[FuzzerConfig] = None,
        max_size: int = 100,
        favor_high_danger: bool = True,
        exploration_ratio: float = 0.2,
        use_map_elites: bool = False
    ):
        self.config = config
        self.max_size = max_size
        self.favor_high_danger = config.favor_high_danger if config else favor_high_danger
        self.exploration_ratio = exploration_ratio
        self.use_map_elites = use_map_elites
        self._seeds: Dict[int, Seed] = {}  # id -> seed
        self._priority_heap: List[Tuple[float, int]] = []  # (-danger, id)
        self._fifo_queue: deque = deque()
        self._grid_map: Dict[int, List[int]] = {}
        self.cell_capacity = int(getattr(config, "map_elites_cell_capacity", 5)) if config else 5
        self._grid_pick_count: Dict[int, int] = {}  # grid_id -> times selected
        self._grid_add_count: Dict[int, int] = {}   # grid_id -> times inserted/replaced
        self._next_id = 0
        # escape mode
        self._escape_enabled: bool = False
        self._escape_ref_idx: Optional[Tuple[int, int, int]] = None

    def set_escape_mode(self, enable: bool, ref_idx: Optional[Tuple[int, int, int]] = None):
        self._escape_enabled = bool(enable)
        self._escape_ref_idx = ref_idx

    @property
    def size(self) -> int:
        return len(self._seeds)

    @property
    def is_empty(self) -> bool:
        return len(self._seeds) == 0

    @property
    def is_full(self) -> bool:
        return len(self._seeds) >= self.max_size

    def add(self, seed: Seed) -> bool:
        if seed.id == 0 or seed.id in self._seeds:
            seed.id = self._next_id
            self._next_id += 1
        if self.use_map_elites:
            return self._add_map_elites(seed)
        else:
            return self._add_standard(seed)

    def _add_map_elites(self, seed: Seed) -> bool:
        grid_id = seed.coverage_hash
        if grid_id is None:
            grid_id = 0
        if len(self._seeds) >= self.max_size:
            self._evict_global_worst()
        if grid_id not in self._grid_map:
            self._seeds[seed.id] = seed
            self._grid_map[grid_id] = [seed.id]
            self._grid_add_count[grid_id] = self._grid_add_count.get(grid_id, 0) + 1
            return True
        cell = self._grid_map[grid_id]
        if len(cell) < self.cell_capacity:
            self._seeds[seed.id] = seed
            cell.append(seed.id)
            self._grid_add_count[grid_id] = self._grid_add_count.get(grid_id, 0) + 1
            return True
        worst_id = None
        worst_score = float("inf")
        for sid in cell:
            s = self._seeds.get(sid)
            if s is None:
                continue
            if s.danger_score < worst_score:
                worst_score = s.danger_score
                worst_id = sid
        if worst_id is None:
            return False
        if seed.danger_score > worst_score:
            if worst_id in self._seeds:
                del self._seeds[worst_id]
            cell.remove(worst_id)
            self._seeds[seed.id] = seed
            cell.append(seed.id)
            self._grid_add_count[grid_id] = self._grid_add_count.get(grid_id, 0) + 1
            return True
        return False

    def _add_standard(self, seed: Seed) -> bool:
        if len(self._seeds) >= self.max_size:
            if not self._evict_low_priority(seed):
                return False
        self._seeds[seed.id] = seed
        heapq.heappush(self._priority_heap, (-seed.danger_score, seed.id))
        self._fifo_queue.append(seed.id)
        return True

    def _evict_random(self):
        if not self._seeds: return
        victim_id = random.choice(list(self._seeds.keys()))
        victim_seed = self._seeds[victim_id]
        if victim_seed.coverage_hash in self._grid_map:
            del self._grid_map[victim_seed.coverage_hash]
        del self._seeds[victim_id]

    def _evict_low_priority(self, new_seed: Seed) -> bool:
        if not self.favor_high_danger:
            if self._fifo_queue:
                old_id = self._fifo_queue.popleft()
                if old_id in self._seeds:
                    del self._seeds[old_id]
                    return True
            return False
        min_danger = float('inf')
        min_id = None
        for seed_id, seed in self._seeds.items():
            if seed.danger_score < min_danger:
                min_danger = seed.danger_score
                min_id = seed_id
        if min_id is not None and new_seed.danger_score > min_danger:
            del self._seeds[min_id]
            return True
        return False

    def _evict_global_worst(self):
        if not self._seeds:
            return
        candidates = sorted(self._seeds.items(), key=lambda kv: kv[1].danger_score)
        for worst_id, victim in candidates:
            gid = victim.coverage_hash if victim.coverage_hash is not None else 0
            cell = self._grid_map.get(gid, [])
            if len(cell) <= 1:
                continue
            if worst_id in cell:
                cell.remove(worst_id)
            if not cell:
                del self._grid_map[gid]
            del self._seeds[worst_id]
            return
        worst_id, _ = candidates[0]
        victim = self._seeds[worst_id]
        gid = victim.coverage_hash if victim.coverage_hash is not None else 0
        if gid in self._grid_map:
            cell = self._grid_map[gid]
            if worst_id in cell:
                cell.remove(worst_id)
            if not cell:
                del self._grid_map[gid]
        del self._seeds[worst_id]

    def select(self) -> Optional[Seed]:
        if self.is_empty:
            return None
        if self.use_map_elites:
            # seed_id = random.choice(list(self._seeds.keys()))
            # return self._seeds[seed_id]
            grid_ids = list(self._grid_map.keys())
            if not grid_ids:
                return None
            if getattr(self, "_escape_enabled", False) and (self._escape_ref_idx is not None):
                ref = self._escape_ref_idx
                scored = []
                for g in grid_ids:
                    # sid = self._grid_map[g]
                    cell = self._grid_map[g]
                    sid = max(cell, key=lambda sid: self._seeds[sid].danger_score)
                    s = self._seeds.get(sid)
                    if s is None:
                        continue
                    ctx = getattr(s, "context", {}) or {}
                    idx = ctx.get("joint_idx_tuple", None)
                    if idx is None:
                        continue
                    dist = sum(abs(a - b) for a, b in zip(idx, ref))
                    scored.append((dist, g))
                if scored:
                    scored.sort(key=lambda x: -x[0])
                    K = min(10, len(scored))
                    grid_ids = [g for _, g in scored[:K]]
            gamma = getattr(self.config, "map_elites_sampling_gamma", 1.0) if hasattr(self, "config") else 1.0
            weights = []
            for g in grid_ids:
                c = self._grid_pick_count.get(g, 0)
                weights.append(1.0 / ((1.0 + c) ** gamma))
            weights = np.array(weights, dtype=np.float64)
            weights = weights / (weights.sum() + 1e-12)
            chosen_grid = np.random.choice(grid_ids, p=weights)
            self._grid_pick_count[chosen_grid] = self._grid_pick_count.get(chosen_grid, 0) + 1
            # seed_id = self._grid_map[chosen_grid]
            # return self._seeds[seed_id]
            cell = self._grid_map[chosen_grid]
            if self.favor_high_danger:
                if random.random() < 0.8:
                    best_id = max(cell, key=lambda sid: self._seeds[sid].danger_score)
                    return self._seeds[best_id]
                else:
                    seed_id = random.choice(cell)
                    return self._seeds[seed_id]
            else:
                seed_id = random.choice(cell)
                return self._seeds[seed_id]
        else:
            if random.random() < self.exploration_ratio:
                seed_id = random.choice(list(self._seeds.keys()))
                return self._seeds[seed_id]
            if self.favor_high_danger:
                while self._priority_heap:
                    neg_danger, seed_id = self._priority_heap[0]
                    if seed_id in self._seeds:
                        return self._seeds[seed_id]
                    heapq.heappop(self._priority_heap)
            while self._fifo_queue:
                seed_id = self._fifo_queue[0]
                if seed_id in self._seeds:
                    return self._seeds[seed_id]
                self._fifo_queue.popleft()
            if self._seeds:
                return next(iter(self._seeds.values()))
            return None

    def remove(self, seed_id: int) -> bool:
        if seed_id in self._seeds:
            del self._seeds[seed_id]
            return True
        return False

    def get(self, seed_id: int) -> Optional[Seed]:
        return self._seeds.get(seed_id)

    def update_danger(self, seed_id: int, new_danger: float):
        if seed_id in self._seeds:
            self._seeds[seed_id].danger_score = new_danger
            heapq.heappush(self._priority_heap, (-new_danger, seed_id))

    def get_all(self) -> List[Seed]:
        return list(self._seeds.values())

    def get_top_k(self, k: int) -> List[Seed]:
        seeds = sorted(self._seeds.values(), key=lambda s: -s.danger_score)
        return seeds[:k]

    def clear(self):
        self._seeds.clear()
        self._priority_heap.clear()
        self._fifo_queue.clear()

    def stats(self) -> Dict:
        if not self._seeds:
            return {
                'size': 0,
                'max_size': self.max_size,
                'avg_danger': 0.0,
                'max_danger': 0.0,
                'min_danger': 0.0,
                'max_generation': 0,
            }
        s = super().stats() if hasattr(super(), 'stats') else {}
        dangers = [s.danger_score for s in self._seeds.values()] if self._seeds else [0.0]
        # dangers = [s.danger_score for s in self._seeds.values()]
        generations = [s.generation for s in self._seeds.values()]
        return {
            'size': len(self._seeds),
            'max_size': self.max_size,
            'avg_danger': np.mean(dangers),
            'max_danger': max(dangers),
            'min_danger': min(dangers),
            'max_generation': max(generations),
            'grids_occupied': len(self._grid_map) if self.use_map_elites else 0,
        }

class SeedManager:
    def __init__(self, config: FuzzerConfig, num_joints: int):
        self.config = config
        self.num_joints = num_joints
        use_map_elites = getattr(config, 'use_map_elites', True)
        self.queue = SeedQueue(
            config=config,
            max_size=config.seed_queue_size,
            favor_high_danger=config.favor_high_danger,
            exploration_ratio=config.exploration_ratio,
            use_map_elites=use_map_elites
        )
        self._next_id = 0

    def create_seed(
        self,
        joint_positions: np.ndarray,
        joint_velocities: np.ndarray,
        parent: Optional[Seed] = None,
        strategy: Optional[MutationStrategy] = None,
        danger_score: float = 0.0,
        **kwargs
    ) -> Seed:
        seed = Seed(
            id=self._next_id,
            joint_positions=joint_positions.copy(),
            joint_velocities=joint_velocities.copy(),
            parent_id=parent.id if parent else None,
            mutation_strategy=strategy,
            generation=parent.generation + 1 if parent else 0,
            danger_score=danger_score,
            **kwargs
        )
        self._next_id += 1
        return seed

    def create_initial_seed(
        self,
        default_pose: np.ndarray,
        noise_scale: float = 0.0
    ) -> Seed:
        q = default_pose.copy()
        if noise_scale > 0:
            q += np.random.randn(len(q)) * noise_scale
        dq = np.zeros(len(q))
        return self.create_seed(
            joint_positions=q,
            joint_velocities=dq,
            danger_score=0.0
        )

    def create_initial_seeds_from_yaml(
        self,
        yaml_path: str,
        *,
        noise_q: float = 0.0,
        noise_dq: float = 0.0,
        copies: int = 1,
        clip_limits_fn=None,
        danger_fn=None,
        coverage_fn=None,
        reorder_fn=None,
    ) -> int:
        data = _load_yaml_dict(yaml_path)
        if not isinstance(data, dict):
            raise ValueError("Invalid yaml: root is not a dict")
        if self.num_joints == 12:
            q_key = 'q'
            dq_key = 'dq'
        elif self.num_joints == 29:
            q_key = 'q_29'
            dq_key = 'dq_29'
        else:
            raise ValueError(f"Unsupported num_joints: {self.num_joints}")
        added = 0
        for name, item in data.items():
            if not isinstance(item, dict):
                continue
            if q_key not in item or dq_key not in item:
                continue
            q = np.array(item[q_key], dtype=np.float32)
            dq = np.array(item[dq_key], dtype=np.float32)
            if q.shape[0] != self.num_joints or dq.shape[0] != self.num_joints:
                self._logger.warning(f"Seed {name} dim mismatch: q={q.shape}, dq={dq.shape}, expected {self.num_joints}. Skipping.")
                continue
            if reorder_fn is not None:
                q, dq = reorder_fn(q, dq)
            for k in range(int(max(1, copies))):
                qk = q.copy()
                dqk = dq.copy()
                if noise_q > 0:
                    qk += np.random.randn(self.num_joints).astype(np.float32) * float(noise_q)
                if noise_dq > 0:
                    dqk += np.random.randn(self.num_joints).astype(np.float32) * float(noise_dq)
                if clip_limits_fn is not None:
                    qk, dqk = clip_limits_fn(qk, dqk)
                seed = self.create_seed(
                    joint_positions=qk,
                    joint_velocities=dqk,
                    danger_score=0.0
                )
                seed.context = seed.context or {}
                seed.context["source"] = "yaml"
                seed.context["yaml_name"] = str(name)
                seed.context["yaml_copy"] = int(k)
                if danger_fn is not None:
                    try:
                        seed.danger_score = float(danger_fn(seed.state))
                    except Exception as e:
                        self._logger.debug(f"danger_fn failed for seed {name}: {e}")
                if coverage_fn is not None:
                    try:
                        is_new, grid_id, idx_tuple, feats = coverage_fn(qk, dqk)
                        seed.coverage_hash = int(grid_id)
                        seed.context["joint_idx_tuple"] = idx_tuple
                        seed.context["joint_feats"] = feats
                    except Exception as e:
                        self._logger.debug(f"coverage_fn failed for seed {name}: {e}")
                if self.add_seed(seed):
                    added += 1
        return added

    def add_seed(self, seed: Seed) -> bool:
        return self.queue.add(seed)

    def select_seed(self) -> Optional[Seed]:
        return self.queue.select()

    def select_strategy(self) -> MutationStrategy:
        strategies = self.config.mutation_strategies
        weights = self.config.strategy_weights
        if weights:
            return random.choices(strategies, weights=weights)[0]
        return random.choice(strategies)

    @property
    def size(self) -> int:
        return self.queue.size

    def stats(self) -> Dict:
        return {
            'total_created': self._next_id,
            **self.queue.stats()
        }
