"""Performance-gated curriculum state for NetCapture training."""

from copy import deepcopy
from dataclasses import dataclass
from typing import Any, Dict, Mapping, Sequence


@dataclass(frozen=True)
class CurriculumDecision:
    kind: str = "none"
    stage_index: int = 0
    stage_name: str = ""
    missing_metrics: tuple = ()
    failed_metrics: tuple = ()
    eligible: bool = False
    gate_passed: bool = False
    consecutive_passes: int = 0
    frames_in_stage: int = 0

    @property
    def changed(self) -> bool:
        return self.kind in ("advanced", "completed", "blocked")


class PerformanceCurriculum:
    """Track evaluation streaks, stage budgets, and resume-safe state."""

    STATE_VERSION = 1

    def __init__(
        self,
        stages: Sequence[Mapping[str, Any]],
        *,
        required_consecutive_evals: int = 3,
        manual_stage: int = -1,
    ):
        if not stages:
            raise ValueError("Performance curriculum requires at least one stage")
        self.stages = list(stages)
        self.required_consecutive_evals = max(
            1, int(required_consecutive_evals)
        )
        self.manual_stage = int(manual_stage)
        self.stage_index = (
            min(self.manual_stage, len(self.stages) - 1)
            if self.manual_stage >= 0
            else 0
        )
        self.stage_start_frame = 0
        self.total_frames = 0
        self.consecutive_passes = 0
        self.completed_stages = []
        self.status = "running"

    @property
    def stage(self) -> Mapping[str, Any]:
        return self.stages[self.stage_index]

    @property
    def stage_name(self) -> str:
        return str(self.stage.get("name", f"stage_{self.stage_index}"))

    @property
    def frames_in_stage(self) -> int:
        return max(0, self.total_frames - self.stage_start_frame)

    def set_total_frames(self, frames: int) -> None:
        self.total_frames = max(0, int(frames))

    def _metric_gate_passes(self, metrics: Mapping[str, float]):
        missing = []
        failed = []
        passed = True
        for name, limits in dict(self.stage.get("gate", {})).items():
            if name not in metrics:
                missing.append(name)
                passed = False
                continue
            value = float(metrics[name])
            if "min" in limits and value < float(limits["min"]):
                passed = False
                failed.append(
                    f"{name}={value:.6g} < min={float(limits['min']):.6g}"
                )
            if "max" in limits and value > float(limits["max"]):
                passed = False
                failed.append(
                    f"{name}={value:.6g} > max={float(limits['max']):.6g}"
                )
        return passed, tuple(missing), tuple(failed)

    def record_evaluation(
        self, metrics: Mapping[str, float]
    ) -> CurriculumDecision:
        min_frames = int(self.stage.get("min_frames", 0))
        max_frames = int(self.stage.get("max_frames", 2**63 - 1))
        passed, missing, failed = self._metric_gate_passes(metrics)
        eligible = self.frames_in_stage >= min_frames
        decision_state = {
            "stage_index": self.stage_index,
            "stage_name": self.stage_name,
            "missing_metrics": missing,
            "failed_metrics": failed,
            "eligible": eligible,
            "gate_passed": passed,
            "frames_in_stage": self.frames_in_stage,
        }
        if self.manual_stage >= 0 or self.status != "running":
            return CurriculumDecision(
                consecutive_passes=self.consecutive_passes,
                **decision_state
            )

        if eligible and passed:
            self.consecutive_passes += 1
        else:
            self.consecutive_passes = 0

        completed_index = self.stage_index
        if self.consecutive_passes >= self.required_consecutive_evals:
            passing_streak = self.consecutive_passes
            if completed_index == len(self.stages) - 1:
                self.completed_stages.append(completed_index)
                self.status = "completed"
                return CurriculumDecision(
                    kind="completed",
                    consecutive_passes=passing_streak,
                    **decision_state,
                )
            self.completed_stages.append(completed_index)
            self.stage_index += 1
            self.stage_start_frame = self.total_frames
            self.consecutive_passes = 0
            return CurriculumDecision(
                kind="advanced",
                consecutive_passes=passing_streak,
                **decision_state,
            )

        if self.frames_in_stage >= max_frames:
            self.status = "blocked"
            return CurriculumDecision(
                kind="blocked",
                consecutive_passes=self.consecutive_passes,
                **decision_state,
            )

        return CurriculumDecision(
            consecutive_passes=self.consecutive_passes,
            **decision_state,
        )

    def state_dict(self) -> Dict[str, Any]:
        return {
            "version": self.STATE_VERSION,
            "stage_index": int(self.stage_index),
            "stage_name": self.stage_name,
            "stage_start_frame": int(self.stage_start_frame),
            "total_frames": int(self.total_frames),
            "frames_in_stage": int(self.frames_in_stage),
            "consecutive_passes": int(self.consecutive_passes),
            "completed_stages": list(self.completed_stages),
            "status": self.status,
        }

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        state = deepcopy(dict(state))
        version = int(state.get("version", 0))
        if version != self.STATE_VERSION:
            raise ValueError(
                f"Unsupported curriculum state version {version}; "
                f"expected {self.STATE_VERSION}"
            )
        stage_index = int(state["stage_index"])
        if not 0 <= stage_index < len(self.stages):
            raise ValueError(f"Invalid curriculum stage index {stage_index}")
        self.stage_index = stage_index
        self.stage_start_frame = int(state.get("stage_start_frame", 0))
        self.total_frames = int(state.get("total_frames", 0))
        self.consecutive_passes = int(state.get("consecutive_passes", 0))
        self.completed_stages = [
            int(value) for value in state.get("completed_stages", [])
        ]
        self.status = str(state.get("status", "running"))
        if self.manual_stage >= 0:
            # A command-line manual stage is an explicit operator override. It
            # must win over an automatic stage embedded in a resume checkpoint.
            self.stage_index = min(self.manual_stage, len(self.stages) - 1)
            self.stage_start_frame = self.total_frames
            self.consecutive_passes = 0
            self.status = "running"
