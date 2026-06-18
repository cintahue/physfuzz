import json
import time
import csv
from pathlib import Path
from typing import Optional, List, Dict, Any, Set
from dataclasses import asdict, fields, is_dataclass
from collections import Counter
import numpy as np

from .types import CrashInfo, Seed, FuzzerStats, FuzzerConfig, AttackEvent
from ..utils import get_logger

class Reporter:
    def __init__(
        self,
        output_dir: str = "fuzz_output",
        save_trajectory: bool = False,
        log_interval: int = 100,
        verbose: bool = True,
        dedup_threshold: float = 0.2,
        fuzzer_config=None
    ):
        self.output_dir = Path(output_dir)
        self.save_trajectory = save_trajectory
        self.log_interval = log_interval
        self.verbose = verbose
        self._logger = get_logger("Reporter")
        self._fuzzer_config = fuzzer_config
        self._save_physical_invalid = (
            getattr(fuzzer_config, 'save_physical_invalid', False)
            if fuzzer_config else False
        )
        self.output_dir.mkdir(parents=True, exist_ok=True)
        (self.output_dir / "crashes").mkdir(exist_ok=True)
        (self.output_dir / "seeds").mkdir(exist_ok=True)
        if self._save_physical_invalid:
            (self.output_dir / "crashes_invalid").mkdir(exist_ok=True)
        self._crash_count = 0
        self._seen_signatures: Set[str] = set()
        self._signature_counter: Counter = Counter()
        self._mutation_feature_counter: Counter = Counter()
        self._attack_feature_counter: Counter = Counter()
        self.dedup_threshold = dedup_threshold
        self._saved_crash_states: Dict[str, List] = {}
        self._unique_by_type: Counter = Counter()
        self._saved_crash_hashes: Set[int] = set()
        self._log_file = self.output_dir / "fuzz.log"
        self._stats_file = self.output_dir / "stats.json"
        self._attack_log_file = self.output_dir / "attack_events.csv"
        self._attack_log_initialized = False
        self._start_time = time.time()
        with open(self._log_file, "w") as f:
            f.write(f"Fuzzing started at {time.ctime()}\n")
        #   DangerDelta           DangerAfter - DangerBefore
        self.csv_file = self.output_dir / "crash_events.csv"
        self._init_crash_csv()
        #        JointGridsDiscovered, BehaviorGridsDiscovered,
        #        JointCellsVisited, BehaviorCellsVisited,
        #        TotalCrashes, PhysValidCrashes, UniqueStates
        self.coverage_snapshot_file = self.output_dir / "coverage_snapshot.csv"
        self._init_coverage_snapshot_csv()
        self._init_seed_events_csv()

    def _setup_dirs(self):
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.crashes_dir.mkdir(exist_ok=True)
        self.seeds_dir.mkdir(exist_ok=True)

    def _init_crash_csv(self) -> None:
        if not self.csv_file.exists():
            with open(self.csv_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Timestamp", "Episode", "Step",
                    "CrashType", "Signature",
                    "MutationStrategy", "ExperimentCondition",
                    "DangerBefore", "DangerAfter", "DangerDelta",
                    "PhysicalValid",
                    "MutationSignature",
                ])

    def _init_coverage_snapshot_csv(self) -> None:
        if not self.coverage_snapshot_file.exists():
            with open(self.coverage_snapshot_file, "w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow([
                    "Timestamp", "Episode", "ElapsedTime",
                    "JointGridsDiscovered", "BehaviorGridsDiscovered",
                    "JointCellsVisited", "BehaviorCellsVisited",
                    "TotalCrashes", "PhysValidCrashes", "UniqueStates",
                    "EpisodesPerSec",
                    "AvgMutationTimeMs", "AvgRolloutTimeMs",
                    "OverheadRatio", "ValidCrashesPerHour",
                ])

    def save_robot_info(self, robot_config, joint_names: List[str]):
        info = {
            "num_joints": robot_config.num_joints,
            "joint_names": joint_names,
            "default_pose": robot_config.default_pose.tolist(),
            "limits_lower": robot_config.joint_limits_lower.tolist(),
            "limits_upper": robot_config.joint_limits_upper.tolist(),
            "velocity_limits": robot_config.velocity_limits.tolist()
        }
        with open(self.output_dir / "robot_info.json", 'w') as f:
            json.dump(info, f, indent=2)

    def log_crash_event(
        self,
        crash: CrashInfo,
        strategy_name: str,
        danger_score: float,
        episode: int = -1,
    ) -> None:
        ts         = float(crash.timestamp)
        strategy   = crash.mutation_strategy or strategy_name
        exp_cond   = crash.experiment_condition or ""
        d_before   = crash.danger_before_mutation if crash.danger_before_mutation is not None else danger_score
        d_after    = crash.danger_after_mutation  if crash.danger_after_mutation  is not None else float("nan")
        d_delta    = (d_after - d_before) if not (d_after != d_after) else float("nan")  # nan check
        phys_valid = int(crash.physical_valid) if crash.physical_valid is not None else ""
        with open(self.csv_file, "a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([
                f"{ts:.3f}",
                episode if episode >= 0 else (crash.seed.id if crash.seed else -1),
                crash.step,
                crash.crash_type.value,
                crash.signature,
                strategy,
                exp_cond,
                f"{d_before:.4f}",
                f"{d_after:.4f}" if d_after == d_after else "",
                f"{d_delta:.4f}" if d_delta == d_delta else "",
                phys_valid,
                crash.mutation_signature,
            ])

    def log_coverage_snapshot(
        self,
        episode: int,
        elapsed_time: float,
        coverage_stats: Dict[str, Any],
        fuzzer_stats: FuzzerStats,
    ) -> None:
        row = [
            f"{time.time():.3f}",
            episode,
            f"{elapsed_time:.1f}",
            coverage_stats.get("joint_grids_discovered",    coverage_stats.get("joint_grids",    0)),
            coverage_stats.get("behavior_grids_discovered", coverage_stats.get("behavior_grids", 0)),
            coverage_stats.get("joint_cells_visited",   0),
            coverage_stats.get("behavior_cells_visited", 0),
            fuzzer_stats.total_crashes,
            getattr(fuzzer_stats, "physical_valid_crashes", 0),
            fuzzer_stats.unique_states,
            f"{fuzzer_stats.episodes_per_second:.2f}",
            f"{fuzzer_stats.avg_mutation_time:.2f}",
            f"{fuzzer_stats.avg_rollout_time:.2f}",
            f"{fuzzer_stats.overhead_ratio:.4f}",
            f"{fuzzer_stats.valid_crashes_per_hour:.2f}",
        ]
        with open(self.coverage_snapshot_file, "a", newline="") as f:
            csv.writer(f).writerow(row)

    def log(self, message: str, level: str = "INFO"):
        timestamp = time.strftime("%Y-%m-%d %H:%M:%S")
        log_line = f"[{timestamp}] [{level}] {message}"
        if self.verbose:
            # print(log_line)
            self._logger.info(log_line)
        with open(self._log_file, "a") as f:
            f.write(log_line + "\n")

    def log_progress(self, stats: FuzzerStats, coverage_manager=None):
        if stats.total_episodes % self.log_interval == 0:
            elapsed = time.time() - self._start_time
            eps_per_sec = stats.total_episodes / elapsed if elapsed > 0 else 0
            unique_crashes = self._crash_count
            unique_signatures = len(self._seen_signatures)
            mut_rate = 0.0
            if stats.total_mutations > 0:
                mut_rate = (stats.successful_mutations / stats.total_mutations) * 100
            atk_rate = 0.0
            if stats.total_attacks > 0:
                atk_rate = (stats.successful_attacks / stats.total_attacks) * 100
            self.log(
                f"Episode {stats.total_episodes} | "
                # f"Crashes: {stats.total_crashes} | "
                f"Total Crashes: {stats.total_crashes} | "
                f"Saved: {unique_crashes} | Sigs: {unique_signatures} | "
                f"Speed: {eps_per_sec:.1f} eps/s | "
                f"Seeds: {stats.seeds_created}"
            )
            if coverage_manager is not None:
                try:
                    cov_stats = coverage_manager.get_stats()
                    self.log_coverage_snapshot(
                        episode=stats.total_episodes,
                        elapsed_time=elapsed,
                        coverage_stats=cov_stats,
                        fuzzer_stats=stats,
                    )
                except Exception:
                    pass

    def save_crash(
        self,
        crash: CrashInfo,
        deduplicate: bool = True,
        episode: Optional[int] = None
    ) -> Optional[Path]:
        if crash.physical_valid is False:
            if not self._save_physical_invalid:
                return None
            self._crash_count += 1
            if episode is not None:
                save_dir = self.output_dir / "crashes_invalid" / f"episode_{episode:05d}"
            else:
                save_dir = self.output_dir / "crashes_invalid"
            save_dir.mkdir(parents=True, exist_ok=True)
            crash_type = crash.crash_type.value
            timestamp = int(crash.timestamp)
            filename = f"crash_{self._crash_count:05d}_{crash_type}_{timestamp}.json"
            filepath = save_dir / filename
            crash.save(filepath)
            self.log(f"Invalid crash saved: {filepath.name}", "CRASH")
            return filepath
        sig = crash.signature
        if not sig:
            sig = f"{crash.crash_type.value}_{crash.message[:20]}"
        self._signature_counter[sig] += 1
        self._seen_signatures.add(sig)
        if crash.mutation_signature:
            parts = crash.mutation_signature.split('|')
            for part in parts:
                feature_name = part.split('(')[0].strip()
                if feature_name:
                    self._mutation_feature_counter[feature_name] += 1
        if crash.attack_signature:
            parts = crash.attack_signature.split('|')
            for part in parts:
                feature_name = part.split('(')[0].strip()
                if feature_name:
                    self._attack_feature_counter[feature_name] += 1
        #   d_norm(a, b) = ||a - b||_2 / sqrt(n)
        cur_start = getattr(crash, 'start_state', None)
        cur_final = crash.final_state
        should_save = True
        if deduplicate:
            if cur_start is not None or cur_final is not None:
                thr = self.dedup_threshold
                def _arr(x):
                    return np.asarray(x, dtype=np.float64).ravel() if x is not None else None
                def _norm_l2(a: np.ndarray, b: np.ndarray) -> float:
                    diff = a - b
                    return float(np.linalg.norm(diff) / np.sqrt(len(diff)))
                cur_start_arr = _arr(cur_start)
                cur_final_arr = _arr(cur_final)
                for saved_start, saved_final in self._saved_crash_states.get(sig, []):
                    saved_start_arr = _arr(saved_start)
                    saved_final_arr = _arr(saved_final)
                    start_close = (
                        cur_start_arr is not None and saved_start_arr is not None
                        and cur_start_arr.shape == saved_start_arr.shape
                        and _norm_l2(cur_start_arr, saved_start_arr) < thr
                    )
                    final_close = (
                        cur_final_arr is not None and saved_final_arr is not None
                        and cur_final_arr.shape == saved_final_arr.shape
                        and _norm_l2(cur_final_arr, saved_final_arr) < thr
                    )
                    if start_close and final_close:
                        should_save = False
                        break
            else:
                if sig in self._saved_crash_states:
                    should_save = False
        if not should_save:
            return None
        self._crash_count += 1
        self._unique_by_type[crash.crash_type.value] += 1
        if sig not in self._saved_crash_states:
            self._saved_crash_states[sig] = []
        self._saved_crash_states[sig].append((cur_start, cur_final))
        if hasattr(crash, 'coverage_hash') and crash.coverage_hash is not None:
            self._saved_crash_hashes.add(crash.coverage_hash)
        if episode is not None:
            save_dir = self.output_dir / "crashes" / f"episode_{episode:05d}"
        else:
            save_dir = self.output_dir / "crashes"
        save_dir.mkdir(parents=True, exist_ok=True)
        safe_sig = "".join([c if c.isalnum() else "_" for c in sig])
        crash_type = crash.crash_type.value
        timestamp = int(crash.timestamp)
        filename = f"crash_{self._crash_count:05d}_{crash_type}_{timestamp}.json"
        filepath = save_dir / filename
        crash.save(filepath)
        self.log(f"Crash saved: {save_dir.name}/{filename} - {crash.message}", "CRASH")
        return filepath

    def _init_seed_events_csv(self) -> None:
        self._seed_events_file = self.output_dir / "seed_events.csv"
        if not self._seed_events_file.exists():
            with open(self._seed_events_file, "w", newline="") as f:
                csv.writer(f).writerow([
                    "episode", "seed_id", "parent_id", "generation",
                    "danger_score", "bonus_joint", "bonus_behavior", "bonus_crash",
                    "coverage_hash", "is_joint_new", "accepted_to_queue",
                    "reason", "strategy",
                ])

    def log_seed_event(
        self,
        episode: int,
        seed: 'Seed',
        is_joint_new: bool,
        accepted_to_queue: bool,
        reason: str = "",
        strategy: str = "",
    ) -> None:
        try:
            with open(self._seed_events_file, "a", newline="") as f:
                csv.writer(f).writerow([
                    episode,
                    seed.id,
                    getattr(seed, 'parent_id', -1),
                    getattr(seed, 'generation', 0),
                    f"{seed.danger_score:.4f}",
                    f"{getattr(seed, 'bonus_joint', 0.0):.4f}",
                    f"{getattr(seed, 'bonus_behavior', 0.0):.4f}",
                    f"{getattr(seed, 'bonus_crash', 0.0):.4f}",
                    seed.coverage_hash if seed.coverage_hash is not None else "",
                    int(is_joint_new),
                    int(accepted_to_queue),
                    reason,
                    strategy,
                ])
        except Exception:
            pass

    def save_seed(self, seed: 'Seed') -> Path:
        filename = f"seed_{seed.id:06d}.json"
        filepath = self.output_dir / "seeds" / filename
        with open(filepath, 'w') as f:
            json.dump(seed.to_dict(), f, indent=2)
        return filepath

    def save_stats(self, stats: FuzzerStats):
        data = stats.to_dict()
        data['signatures'] = dict(self._signature_counter)
        data['unique_signatures'] = len(self._seen_signatures)
        data['unique_crashes'] = self._crash_count  # L2-dedup'd saved JSON count
        data['unique_by_type'] = dict(self._unique_by_type)
        data['mutation_features'] = dict(self._mutation_feature_counter)
        data['attack_features'] = dict(self._attack_feature_counter)
        with open(self._stats_file, 'w') as f:
            # json.dump(stats.to_dict(), f, indent=2)
            json.dump(data, f, indent=2)

    def save_attack_event(self, event: AttackEvent):
        if not is_dataclass(event):
            raise ValueError("Event must be a dataclass instance")
        if not self._attack_log_initialized:
            if not self._attack_log_file.exists():
                with open(self._attack_log_file, 'w', newline='') as f:
                    writer = csv.writer(f)
                    headers = [field.name for field in fields(event)]
                    writer.writerow(headers)
            self._attack_log_initialized = True
        with open(self._attack_log_file, 'a', newline='') as f:
            writer = csv.writer(f)
            writer.writerow(asdict(event).values())

    def generate_report(
        self,
        stats: FuzzerStats,
        seed_stats: Optional[Dict] = None
    ) -> str:
        elapsed = stats.elapsed_time
        unique_signatures = len(self._seen_signatures)
        unique_crashes = self._crash_count
        mut_success_rate = 0.0
        if stats.total_mutations > 0:
            mut_success_rate = (stats.successful_mutations / stats.total_mutations) * 100
        atk_success_rate = 0.0
        if stats.total_attacks > 0:
            atk_success_rate = (stats.successful_attacks / stats.total_attacks) * 100
        lines = [
            "=" * 60,
            "FUZZER REPORT",
            "=" * 60,
            "",
            "--- Execution Stats ---",
            f"Total Episodes: {stats.total_episodes}",
            f"Total Steps: {stats.total_steps}",
            f"Elapsed Time: {elapsed:.1f}s ({elapsed/60:.1f} min)",
            f"Speed: {stats.episodes_per_second:.2f} episodes/sec",
            "",
            "--- Throughput Analysis ---",
            f"Avg Mutation Time:    {stats.avg_mutation_time:.2f} ms/mutation",
            f"Avg Rollout Time:     {stats.avg_rollout_time:.2f} ms/episode",
            f"Overhead Ratio:       {stats.overhead_ratio*100:.1f}% (mutation / total)",
            f"Mutations/sec:        {stats.mutations_per_second:.1f}",
            f"Valid Crashes/hr:     {stats.valid_crashes_per_hour:.1f}",
            f"Unique Crashes/hr:    {unique_crashes / (elapsed/3600) if elapsed > 0 else 0:.1f}",
            f"Effective Throughput:  {stats.effective_throughput*100:.2f}% (valid_crash / episode)",
            "",
            "--- Crash Summary ---",
            f"Total Detected:    {stats.total_crashes}",
            f"Unique Crashes:    {unique_crashes}",
            f"Unique Signatures: {unique_signatures}",
        ]
        if stats.crashes_by_type:
            lines.append("\nBreakdown by Type (Detected | Valid | Unique):")
            valid_by_type = getattr(stats, 'valid_crashes_by_type', {})
            for crash_type, count in sorted(stats.crashes_by_type.items(), key=lambda x: -x[1]):
                valid = valid_by_type.get(crash_type, 0)
                unique = self._unique_by_type.get(crash_type, 0)
                lines.append(f"  {crash_type:<15}: {count:>5} detected  {valid:>5} valid  {unique:>5} unique")
        if stats.total_mutations > 0:
            lines.extend([
                "",
                "--- Mutation Effectiveness ---",
                f"Total Mutations:      {stats.total_mutations}",
                f"Triggering Crashes:   {stats.successful_mutations}",
                f"Success Rate:         {mut_success_rate:.2f}%",
            ])
            passed = stats.total_physical_checks - stats.physical_violations
            lines.extend([
                "",
                "--- Physical Validity ---",
                f"Total Checks:         {stats.total_physical_checks}",
                f"Passed:               {passed} / {stats.total_physical_checks} ({passed/stats.total_physical_checks*100:.2f}%)",
                f"Violations:           {stats.physical_violations} / {stats.total_physical_checks} ({stats.violation_rate*100:.2f}%)",
                f"Avg Penetration Depth:{stats.avg_penetration_depth*100:.4f} cm",
                f"Avg Foot Height Diff: {stats.avg_foot_height_diff*100:.4f} cm",
                f"Avg Foot Height Min:  {stats.avg_foot_height_min*100:.4f} cm",
                f"Avg CoM Outside Dist: {stats.avg_com_outside_dist*100:.4f} cm",
            ])
            if stats.total_crashes > 0:
                phys_valid   = getattr(stats, 'physical_valid_crashes',   0)
                phys_invalid = getattr(stats, 'physical_invalid_crashes', 0)
                if phys_invalid == 0 and phys_valid < stats.total_crashes:
                    phys_invalid = stats.total_crashes - phys_valid
                total        = stats.total_crashes
                viability_rate     = phys_valid   / total * 100.0
                false_positive_rate= phys_invalid / total * 100.0
                lines.extend([
                    "",
                    "--- Crash Physical Validity ---",
                    f"Total Crashes (all):  {total}",
                    f"  Physically Valid:   {phys_valid:<6} ({viability_rate:.1f}%)",
                    f"  Physically Invalid: {phys_invalid:<6} ({false_positive_rate:.1f}%)",
                ])
                exp_cond = getattr(self._fuzzer_config, 'experiment_condition', None) if hasattr(self, '_fuzzer_config') else None
                if exp_cond:
                    lines.append(f"  Condition: {exp_cond}")
        if self._mutation_feature_counter:
            lines.append("\nMost Dangerous Joints (Targeted by successful mutations):")
            for joint, count in self._mutation_feature_counter.most_common(10):
                percent = (count / stats.successful_mutations * 100) if stats.successful_mutations else 0
                bar = "#" * int(percent / 5)
                lines.append(f"  {joint:<20}: {count} ({percent:.1f}%) {bar}")
        if self._attack_feature_counter:
            lines.append("\nMost Dangerous Phases (Targeted by successful attacks):")
            for joint, count in self._attack_feature_counter.most_common(10):
                percent = (count / stats.successful_attacks * 100) if stats.successful_attacks else 0
                bar = "#" * int(percent / 5)
                lines.append(f"  {joint:<20}: {count} ({percent:.1f}%) {bar}")
        # Top Signatures
        if self._signature_counter:
            lines.append("\nTop 10 Frequent Crash Signatures:")
            for sig, count in self._signature_counter.most_common(10):
                lines.append(f"  [{count}] {sig}")
        if stats.mutations_by_strategy:
            lines.extend([
            "",
            "--- Mutation Stats by Strategy ---",
            ])
            for strategy, count in sorted(stats.mutations_by_strategy.items()):
                crash_count = stats.crashes_by_strategy.get(strategy, 0)
                crash_rate = crash_count / count * 100 if count > 0 else 0
                lines.append(f"  {strategy:<10}: {count} mutations, {crash_count} crashes ({crash_rate:.1f}%)")
            if seed_stats and seed_stats.get('total_created', 0) > 0:
                lines.extend([
                    "",
                    "--- Seeds ---",
                    f"  Queue Size:     {seed_stats.get('size', 0)} / {seed_stats.get('max_size', 0)}",
                    f"  Total Created:  {seed_stats.get('total_created', 0)}",
                    f"  Max Generation: {seed_stats.get('max_generation', 0)}",
                    f"  Avg Danger:     {seed_stats.get('avg_danger', 0):.4f}",
                    f"  Max Danger:     {seed_stats.get('max_danger', 0):.4f}",
                ])
        lines.extend([
            "",
            "=" * 60,
        ])
        report = "\n".join(lines)
        report_file = self.output_dir / "report.txt"
        with open(report_file, 'w') as f:
            f.write(report)
        return report

    def list_crashes(self) -> List[Path]:
        crash_dir = self.output_dir / "crashes"
        def _crash_sort_key(p):
            """Extract numeric crash count from filename for robust ordering."""
            try:
                return int(p.stem.split('_')[1])
            except (IndexError, ValueError):
                return 0
        return sorted(crash_dir.glob("crash_*.json"), key=_crash_sort_key)

    def load_crash(self, filepath: Path) -> CrashInfo:
        return CrashInfo.load(filepath)

    def get_crash_summary(self) -> Dict[str, int]:
        summary = {}
        for sig, count in self._signature_counter.items():
            c_type = sig.split('_')[0]
            summary[c_type] = summary.get(c_type, 0) + count
        return summary
