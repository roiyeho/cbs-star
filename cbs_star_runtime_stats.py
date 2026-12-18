"""Per-solve counters, timings and merge statistics for CBS*."""

from __future__ import annotations

from typing import Dict, List


class RuntimeStats:
    """Collect measurements without controlling the search."""

    def __init__(self, partition):
        """Initialize counters for a fresh search over the starting partition."""
        self.final_partition = sorted(sorted(meta_agent) for meta_agent in partition)

        # High-level statistics.
        self.ct_expansions = 0
        self.generated = 0

        self.merges = 0
        self.restarts = 0
        self.discarded_ct_nodes = 0
        self.merge_replan_successes = 0
        self.merge_replan_failures = 0
        self.merge_sizes: List[int] = []
        self.max_meta_agent_size = max((len(meta_agent) for meta_agent in partition), default=0)
        self.merge_history: List[Dict[str, object]] = []

        # Both trials can supply children when neither path qualifies for a bypass.
        self.bypass_attempts = 0
        self.bypass_successes = 0
        self.merge_opportunities = 0
        self.bypass_dead_end_prunes = 0
        self.bypass_conflict_count_calls = 0
        self.bypass_conflict_count_time_sec = 0.0
        self.bypass_low_level_calls = 0
        self.bypass_low_level_expansions = 0
        self.bypass_low_level_time_sec = 0.0

        # Low-level statistics.  Keep both totals and a phase breakdown so that
        # expensive merged-agent searches are not hidden behind a small CT
        # expansion count.
        self.low_level_calls = 0
        self.low_level_expansions = 0
        self.low_level_time_sec = 0.0
        self.low_level_cache_hits = 0
        self.low_level_cache_misses = 0

        self.singleton_low_level_calls = 0
        self.singleton_low_level_expansions = 0

        self.joint_low_level_calls = 0
        self.joint_low_level_expansions = 0
        self.joint_low_level_cache_hits = 0
        self.joint_low_level_cache_misses = 0
        self.joint_low_level_time_sec = 0.0
        self.uncached_joint_low_level_time_sec = 0.0

        self.conflict_detection_calls = 0
        self.conflict_detection_time_sec = 0.0
        self.loop_detection_calls = 0
        self.loop_detection_time_sec = 0.0

        self.root_low_level_calls = 0
        self.root_low_level_expansions = 0
        self.root_low_level_time_sec = 0.0

        self.conflict_low_level_calls = 0
        self.conflict_low_level_expansions = 0
        self.conflict_low_level_time_sec = 0.0

        self.merge_low_level_calls = 0
        self.merge_low_level_expansions = 0
        self.merge_low_level_time_sec = 0.0

    def record_plan(self, meta_agent, phase, expansions, cache_hit, elapsed):
        """Accumulate work by cache outcome, group size and search phase."""
        self.low_level_calls += 1
        if cache_hit:
            self.low_level_cache_hits += 1
        else:
            self.low_level_cache_misses += 1
        self.low_level_expansions += expansions
        self.low_level_time_sec += elapsed

        # Split singleton and joint work so the cost of merging is visible.
        if len(meta_agent) == 1:
            self.singleton_low_level_calls += 1
            self.singleton_low_level_expansions += expansions
        else:
            self.joint_low_level_calls += 1
            self.joint_low_level_expansions += expansions
            self.joint_low_level_time_sec += elapsed

            if cache_hit:
                self.joint_low_level_cache_hits += 1
            else:
                self.joint_low_level_cache_misses += 1
                self.uncached_joint_low_level_time_sec += elapsed

        # Charge each trial to its original phase, even when a later split reuses it.
        if phase == "root":
            self.root_low_level_calls += 1
            self.root_low_level_expansions += expansions
            self.root_low_level_time_sec += elapsed
        elif phase == "merge":
            self.merge_low_level_calls += 1
            self.merge_low_level_expansions += expansions
            self.merge_low_level_time_sec += elapsed
        else:
            self.bypass_low_level_calls += 1
            self.bypass_low_level_expansions += expansions
            self.bypass_low_level_time_sec += elapsed

    def record_conflict_count(self, elapsed):
        """Record the time spent counting conflicts for a bypass test."""
        self.bypass_conflict_count_calls += 1
        self.bypass_conflict_count_time_sec += elapsed

    def record_expansion(self, elapsed):
        """Count one CT expansion and the time spent finding its first conflict."""
        self.ct_expansions += 1
        self.conflict_detection_calls += 1
        self.conflict_detection_time_sec += elapsed

    def record_loop_check(self, elapsed):
        """Record one scan for a repeated joint configuration."""
        self.loop_detection_calls += 1
        self.loop_detection_time_sec += elapsed

    def record_merge(
        self,
        partition,
        merged_group,
        groups_to_merge,
        conflict,
        earliest_split_time,
        discarded_count,
    ):
        """Record a merge and the frontier it discards before replanning starts."""
        self.final_partition = sorted(sorted(meta_agent) for meta_agent in partition)
        self.merges += 1
        self.merge_opportunities += 1
        self.merge_sizes.append(len(merged_group))
        self.max_meta_agent_size = max(self.max_meta_agent_size, len(merged_group))
        self.discarded_ct_nodes += discarded_count

        # Keep the event pending until the merged group has been replanned.
        merge_event: Dict[str, object] = {
            "merge_number": self.merges,
            "groups_before": sorted(sorted(meta_agent) for meta_agent in groups_to_merge),
            "merged_group": sorted(merged_group),
            "partition_after": self.final_partition,
            "conflict_kind": conflict.kind,
            "conflict_time": conflict.time,
            "earlier_conflict_time": earliest_split_time,
            "ct_expansions": self.ct_expansions,
            "discarded_ct_nodes": discarded_count,
            "status": "planning",
        }
        self.merge_history.append(merge_event)

    def record_merge_outcome(self, merge_outcome):
        """Complete the latest merge event with its replanning outcome."""
        self.merge_history[-1]["status"] = merge_outcome

        if merge_outcome == "infeasible":
            self.merge_replan_failures += 1
        elif merge_outcome == "restarted":
            self.merge_replan_successes += 1
            self.restarts += 1

    def record_generated(self):
        """Count one CT node inserted into OPEN."""
        self.generated += 1

    def record_trials(self, bypassed, child_count):
        """Record a helpful bypass or a branch with no feasible children."""
        if bypassed:
            self.bypass_successes += 1
        elif not child_count:
            self.bypass_dead_end_prunes += 1

    def as_dict(self):
        """Return the counters and merge history used by the benchmark reports."""
        return {
            # High-level work.
            "ct_expansions": self.ct_expansions,
            "high_level_expansions": self.ct_expansions,
            "generated": self.generated,
            "merges": self.merges,
            "restarts": self.restarts,
            "discarded_ct_nodes": self.discarded_ct_nodes,
            "final_partition": self.final_partition,
            "merge_history": [dict(merge_event) for merge_event in self.merge_history],
            "merge_replan_successes": self.merge_replan_successes,
            "merge_replan_failures": self.merge_replan_failures,
            "merge_sizes": list(self.merge_sizes),
            "max_meta_agent_size": self.max_meta_agent_size,
            "bypass_attempts": self.bypass_attempts,
            "bypass_successes": self.bypass_successes,
            "merge_opportunities": self.merge_opportunities,
            "bypass_dead_end_prunes": self.bypass_dead_end_prunes,
            "bypass_low_level_calls": self.bypass_low_level_calls,
            "bypass_low_level_expansions": self.bypass_low_level_expansions,
            "bypass_low_level_time_sec": self.bypass_low_level_time_sec,
            "bypass_conflict_count_calls": self.bypass_conflict_count_calls,
            "bypass_conflict_count_time_sec": self.bypass_conflict_count_time_sec,
            # Low-level work.
            "low_level_calls": self.low_level_calls,
            "low_level_expansions": self.low_level_expansions,
            "low_level_time_sec": self.low_level_time_sec,
            "low_level_cache_hits": self.low_level_cache_hits,
            "low_level_cache_misses": self.low_level_cache_misses,
            "singleton_low_level_calls": self.singleton_low_level_calls,
            "singleton_low_level_expansions": (self.singleton_low_level_expansions),
            "joint_low_level_calls": self.joint_low_level_calls,
            "joint_low_level_expansions": self.joint_low_level_expansions,
            "joint_low_level_cache_hits": self.joint_low_level_cache_hits,
            "joint_low_level_cache_misses": self.joint_low_level_cache_misses,
            "joint_low_level_time_sec": self.joint_low_level_time_sec,
            "uncached_joint_low_level_time_sec": (self.uncached_joint_low_level_time_sec),
            "conflict_detection_calls": self.conflict_detection_calls,
            "conflict_detection_time_sec": self.conflict_detection_time_sec,
            "loop_detection_calls": self.loop_detection_calls,
            "loop_detection_time_sec": self.loop_detection_time_sec,
            "root_low_level_calls": self.root_low_level_calls,
            "root_low_level_expansions": self.root_low_level_expansions,
            "root_low_level_time_sec": self.root_low_level_time_sec,
            "conflict_low_level_calls": self.conflict_low_level_calls,
            "conflict_low_level_expansions": self.conflict_low_level_expansions,
            "conflict_low_level_time_sec": self.conflict_low_level_time_sec,
            "merge_low_level_calls": self.merge_low_level_calls,
            "merge_low_level_expansions": self.merge_low_level_expansions,
            "merge_low_level_time_sec": self.merge_low_level_time_sec,
            # A convenient aggregate.  Keep the components as the primary
            # values because the two expansion types are not equally costly.
            "total_expansions": self.ct_expansions + self.low_level_expansions,
        }
