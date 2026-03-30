"""Modular Lorenz Fokker-Planck solver package."""

from .config import DEFAULT_OUTPUT_DIR, EPS, FPEConfig, FrameDiagnostics, SimulationResult
from .solver import FokkerPlanckSolver, LOGGER, configure_logging, normalise_density
from .visualization import FPEVisualizer
from .cli import build_arg_parser, config_from_args, main

__all__ = [
    "DEFAULT_OUTPUT_DIR",
    "EPS",
    "FPEConfig",
    "FrameDiagnostics",
    "SimulationResult",
    "FokkerPlanckSolver",
    "FPEVisualizer",
    "LOGGER",
    "configure_logging",
    "normalise_density",
    "build_arg_parser",
    "config_from_args",
    "main",
]
