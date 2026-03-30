from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np


DEFAULT_OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs_v2"
EPS = 1e-30


@dataclass(slots=True)
class FPEConfig:
    sigma_L: float = 10.0
    rho_L: float = 28.0
    beta_L: float = 8.0 / 3.0

    sigma_x: float = 0.3
    sigma_y: float = 0.3
    sigma_z: float = 0.3

    x_range: tuple[float, float] = (-22.0, 22.0)
    y_range: tuple[float, float] = (-32.0, 32.0)
    z_range: tuple[float, float] = (0.0, 52.0)

    m_x: int = 72
    m_y: int = 72
    m_z: int = 60

    dt: float = 0.005
    T: float = 2.0

    n_ens: int = 6_000
    warmup_dt: float = 0.005
    warmup_steps: int = 400
    seed: int = 42

    enable_gpu: bool = True
    solver_mode: str = "auto"
    direct_n_threshold: int = 250_000
    use_ilu_preconditioner: bool = True
    ilu_drop_tol: float = 1e-4
    ilu_fill_factor: float = 10.0
    gmres_restart: int = 50
    gmres_maxiter: int = 200
    linear_rtol: float = 1e-6
    linear_atol: float = 0.0
    residual_interval: int = 10
    log_interval: int = 25
    matrix_dtype: str = "float32"

    store_every: int = 10
    max_history_frames: int = 240
    support_threshold: float = 5e-7
    animation_quantile: float = 0.995
    output_dir: Path = field(default_factory=lambda: DEFAULT_OUTPUT_DIR)

    def validate(self) -> None:
        positive_ints = (
            "m_x",
            "m_y",
            "m_z",
            "n_ens",
            "warmup_steps",
            "store_every",
            "max_history_frames",
            "gmres_restart",
            "gmres_maxiter",
            "residual_interval",
            "log_interval",
            "direct_n_threshold",
        )
        for name in positive_ints:
            if getattr(self, name) <= 0:
                raise ValueError(f"{name} must be positive.")

        for name in ("dt", "T", "warmup_dt", "ilu_drop_tol", "ilu_fill_factor"):
            if getattr(self, name) <= 0.0:
                raise ValueError(f"{name} must be strictly positive.")

        for axis_name in ("x_range", "y_range", "z_range"):
            left, right = getattr(self, axis_name)
            if left >= right:
                raise ValueError(f"{axis_name} must satisfy min < max.")

        if self.animation_quantile <= 0.0 or self.animation_quantile > 1.0:
            raise ValueError("animation_quantile must be in (0, 1].")

        if self.solver_mode not in {"auto", "direct", "gmres", "bicgstab"}:
            raise ValueError("solver_mode must be one of: auto, direct, gmres, bicgstab.")

        if self.matrix_dtype not in {"float32", "float64"}:
            raise ValueError("matrix_dtype must be float32 or float64.")


@dataclass(slots=True)
class FrameDiagnostics:
    times: list[float]
    boundary_mass: list[float]
    entropy: list[float]
    l2_norm: list[float]
    support_fraction: list[float]
    mean_x: list[float]
    mean_y: list[float]
    mean_z: list[float]
    std_x: list[float]
    std_y: list[float]
    std_z: list[float]
    peak_density: list[float]


@dataclass(slots=True)
class SimulationResult:
    final_density: np.ndarray
    history: list[np.ndarray]
    history_times: list[float]
    mass_log: list[float]
    residual_log: list[float]
    clipped_log: list[int]
    solver_mode_used: str
    assembly_seconds: float
    solve_seconds: float
    nnz: int
    diagnostics: Optional[FrameDiagnostics] = None
