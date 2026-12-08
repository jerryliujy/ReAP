"""Small, reproducible action perturbations for LIBERO rollout collection.

This module deliberately has no LIBERO or model dependencies so both rollout
collectors can use exactly the same perturbation semantics.
"""

from __future__ import annotations

import dataclasses

import numpy as np


@dataclasses.dataclass(frozen=True)
class ActionPerturbationConfig:
    """Parameters for bounded, temporally correlated continuous-action noise."""

    translation_std: float = 0.01
    rotation_std: float = 0.02
    probability: float = 0.35
    correlation: float = 0.8
    max_std: float = 2.5
    start_step: int = 0
    start_step_max: int | None = 150
    # Optional within-episode ramp.  Defaults preserve the original
    # stationary perturbation behavior used by existing collectors.
    temporal_max_scale: float = 1.0
    temporal_max_probability: float | None = None
    temporal_ramp_steps: int | None = None

    def validate(self) -> None:
        if self.translation_std < 0 or self.rotation_std < 0:
            raise ValueError("Perturbation standard deviations must be non-negative.")
        if not 0.0 <= self.probability <= 1.0:
            raise ValueError("--perturb-probability must be in [0, 1].")
        if not 0.0 <= self.correlation < 1.0:
            raise ValueError("--perturb-correlation must be in [0, 1).")
        if self.max_std <= 0:
            raise ValueError("--perturb-max-std must be positive.")
        if self.start_step < 0:
            raise ValueError("--perturb-start-step must be non-negative.")
        if self.start_step_max is not None and self.start_step_max < self.start_step:
            raise ValueError("--perturb-start-step-max must be >= --perturb-start-step.")
        if self.temporal_max_scale < 1.0:
            raise ValueError("--perturb-temporal-max-scale must be >= 1.")
        if self.temporal_max_probability is not None and not (self.probability <= self.temporal_max_probability <= 1.0):
            raise ValueError("--perturb-temporal-max-probability must be between the base probability and 1.")
        if self.temporal_ramp_steps is not None and self.temporal_ramp_steps <= 0:
            raise ValueError("--perturb-temporal-ramp-steps must be positive.")


class ActionPerturber:
    """Adds modest noise to xyz/rpy while leaving the gripper untouched.

    A fresh instance should be created for each episode. Correlation makes the
    disturbance less like high-frequency actuator jitter, while ``max_std``
    puts a hard bound on every added action component.
    """

    def __init__(self, config: ActionPerturbationConfig, seed: int) -> None:
        config.validate()
        self._config = config
        self._rng = np.random.default_rng(seed)
        self._start_step = (
            config.start_step
            if config.start_step_max is None
            else int(self._rng.integers(config.start_step, config.start_step_max + 1))
        )
        self._applied_steps: list[int] = []
        self._noise = np.zeros(6, dtype=np.float32)
        self._std = np.asarray(
            [config.translation_std] * 3 + [config.rotation_std] * 3,
            dtype=np.float32,
        )

    def _temporal_parameters(self, step: int | None) -> tuple[float, float]:
        """Return (amplitude scale, application probability) for this step."""
        target_probability = (
            self._config.temporal_max_probability
            if self._config.temporal_max_probability is not None
            else self._config.probability
        )
        if step is None or self._config.temporal_ramp_steps is None:
            return 1.0, self._config.probability
        fraction = np.clip(
            (step - self._start_step) / max(self._config.temporal_ramp_steps, 1),
            0.0,
            1.0,
        )
        scale = 1.0 + float(fraction) * (self._config.temporal_max_scale - 1.0)
        probability = self._config.probability + float(fraction) * (target_probability - self._config.probability)
        return scale, probability

    def __call__(self, action: np.ndarray, *, step: int | None = None) -> np.ndarray:
        action = np.asarray(action, dtype=np.float32)
        if action.shape != (7,):
            raise ValueError(f"Expected a 7-D LIBERO action, got shape {action.shape}.")

        # ``step=None`` keeps the helper convenient outside the collectors. The
        # rollout scripts always pass the policy-control step explicitly.
        if step is not None and step < self._start_step:
            return action.copy()

        scale, probability = self._temporal_parameters(step)
        rho = self._config.correlation
        innovation = self._rng.normal(size=6).astype(np.float32) * (self._std * scale)
        self._noise = rho * self._noise + np.sqrt(1.0 - rho * rho) * innovation
        limit = self._config.max_std * self._std * scale
        self._noise = np.clip(self._noise, -limit, limit)

        perturbed = action.copy()
        if self._rng.random() < probability:
            perturbed[:6] += self._noise
            if step is not None:
                self._applied_steps.append(step)
        return perturbed

    @property
    def start_step(self) -> int:
        """Episode-specific first step at which perturbation is allowed."""
        return self._start_step

    @property
    def applied_steps(self) -> tuple[int, ...]:
        """Policy-control steps at which noise was actually applied."""
        return tuple(self._applied_steps)

    @property
    def config(self) -> ActionPerturbationConfig:
        """Concrete perturbation parameters used for this episode."""
        return self._config


def adapt_perturbation_config(
    base: ActionPerturbationConfig,
    *,
    attempt: int,
    max_attempts: int,
    max_scale: float,
    max_probability: float,
) -> tuple[ActionPerturbationConfig, float]:
    """Linearly strengthen mild noise as a failure quota becomes hard to fill."""
    if attempt <= 0 or max_attempts <= 0:
        raise ValueError("attempt and max_attempts must be positive.")
    if max_scale < 1.0:
        raise ValueError("--perturb-adaptive-max-scale must be >= 1.")
    if not base.probability <= max_probability <= 1.0:
        raise ValueError("--perturb-adaptive-max-probability must be between the base probability and 1.")

    fraction = min(max((attempt - 1) / max(max_attempts - 1, 1), 0.0), 1.0)
    scale = 1.0 + fraction * (max_scale - 1.0)
    probability = base.probability + fraction * (max_probability - base.probability)
    return (
        dataclasses.replace(
            base,
            translation_std=base.translation_std * scale,
            rotation_std=base.rotation_std * scale,
            probability=probability,
        ),
        scale,
    )


def validate_quota_args(
    target_successes: int | None,
    target_failures: int | None,
    max_attempts_per_phase: int,
) -> bool:
    """Validate quota-mode CLI values and return whether quota mode is enabled."""
    if (target_successes is None) != (target_failures is None):
        raise ValueError("Set both --target-successes-per-task and --target-failures-per-task, or neither.")
    if target_successes is None:
        return False
    if target_successes < 0 or target_failures < 0:
        raise ValueError("Per-task success/failure targets must be non-negative.")
    if target_successes + target_failures == 0:
        raise ValueError("At least one per-task outcome target must be positive.")
    if max_attempts_per_phase <= 0:
        raise ValueError("--max-attempts-per-phase must be positive.")
    return True
