"""How badly the simulator lies.

A perfect simulator produces code that only works in a perfect world, and all
of it gets rewritten on first contact with the real robot. So the defaults
here are deliberately unkind: tracks that don't match, sensors that drop out,
heading that drifts. Code that survives REALISTIC has a chance of surviving a
1998 toy gearbox.

Use PERFECT only to isolate a bug you have already reproduced under REALISTIC.
"""

from __future__ import annotations

from dataclasses import dataclass

from radbot.hal.protocol import TOF_MAX_MM


@dataclass(frozen=True)
class FidelityProfile:
    name: str

    # Drive train ---------------------------------------------------------
    left_gain: float = 1.0
    """Multiplier on the left track's commanded speed. Real motors, real
    gearboxes and real track tension never match."""
    right_gain: float = 1.0
    slip_mean: float = 0.0
    """Fraction of commanded travel lost to slip, on average."""
    slip_sigma: float = 0.0
    motor_lag_s: float = 0.0
    """First-order time constant for a motor reaching commanded speed."""

    # IMU -----------------------------------------------------------------
    heading_bias_dps: float = 0.0
    """Constant gyro bias in degrees/sec. This is what makes naive dead
    reckoning fall apart over a long run."""
    heading_noise_dps: float = 0.0

    # Time-of-flight ------------------------------------------------------
    tof_noise_mm: float = 0.0
    tof_dropout_p: float = 0.0
    """Per-frame probability a ToF returns -1 (no valid reading). Dark and
    steeply angled surfaces do this constantly."""
    tof_max_mm: int = TOF_MAX_MM

    # Link ----------------------------------------------------------------
    latency_ms_mean: float = 0.0
    latency_ms_sigma: float = 0.0

    def scaled(self, factor: float) -> "FidelityProfile":
        """Scale every error source. Useful for sweeping robustness."""
        return FidelityProfile(
            name=f"{self.name}x{factor:g}",
            left_gain=1.0 + (self.left_gain - 1.0) * factor,
            right_gain=1.0 + (self.right_gain - 1.0) * factor,
            slip_mean=self.slip_mean * factor,
            slip_sigma=self.slip_sigma * factor,
            motor_lag_s=self.motor_lag_s * factor,
            heading_bias_dps=self.heading_bias_dps * factor,
            heading_noise_dps=self.heading_noise_dps * factor,
            tof_noise_mm=self.tof_noise_mm * factor,
            tof_dropout_p=min(1.0, self.tof_dropout_p * factor),
            tof_max_mm=self.tof_max_mm,
            latency_ms_mean=self.latency_ms_mean * factor,
            latency_ms_sigma=self.latency_ms_sigma * factor,
        )


PERFECT = FidelityProfile(name="perfect")

REALISTIC = FidelityProfile(
    name="realistic",
    left_gain=0.97,
    right_gain=1.03,
    slip_mean=0.04,
    slip_sigma=0.02,
    motor_lag_s=0.08,
    heading_bias_dps=0.15,
    heading_noise_dps=0.4,
    tof_noise_mm=8.0,
    tof_dropout_p=0.02,
    latency_ms_mean=3.0,
    latency_ms_sigma=1.5,
)

HOSTILE = FidelityProfile(
    name="hostile",
    left_gain=0.90,
    right_gain=1.10,
    slip_mean=0.12,
    slip_sigma=0.06,
    motor_lag_s=0.15,
    heading_bias_dps=0.8,
    heading_noise_dps=1.5,
    tof_noise_mm=25.0,
    tof_dropout_p=0.12,
    latency_ms_mean=12.0,
    latency_ms_sigma=8.0,
)

PROFILES = {p.name: p for p in (PERFECT, REALISTIC, HOSTILE)}


def get_profile(name: str) -> FidelityProfile:
    try:
        return PROFILES[name]
    except KeyError:
        raise ValueError(
            f"unknown fidelity profile {name!r}; expected one of {sorted(PROFILES)}"
        ) from None
