from __future__ import annotations

import argparse
from pathlib import Path

from .config import FPEConfig
from .solver import FokkerPlanckSolver, LOGGER, configure_logging
from .visualization import FPEVisualizer


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Solve the Lorenz Fokker-Planck equation on a Cartesian grid.")
    parser.add_argument("--cpu", action="store_true", help="Disable GPU acceleration even if CuPy is installed.")
    parser.add_argument("--solver-mode", choices=("auto", "direct", "gmres", "bicgstab"), help="Override solver mode.")
    parser.add_argument("--no-animation", action="store_true", help="Skip GIF generation.")
    parser.add_argument("--verbose", action="store_true", help="Enable debug logging.")
    parser.add_argument("--dt", type=float, help="Override the time step.")
    parser.add_argument("--T", type=float, help="Override the final time.")
    parser.add_argument("--grid", nargs=3, type=int, metavar=("MX", "MY", "MZ"), help="Override the grid resolution.")
    parser.add_argument("--n-ens", type=int, help="Override the ensemble size used for initialisation.")
    parser.add_argument("--output-dir", type=Path, help="Directory for generated plots and animations.")
    parser.add_argument("--matrix-dtype", choices=("float32", "float64"), help="Storage dtype for sparse matrices and state.")
    return parser


def config_from_args(args: argparse.Namespace) -> FPEConfig:
    cfg = FPEConfig()
    if args.cpu:
        cfg.enable_gpu = False
    if args.solver_mode is not None:
        cfg.solver_mode = args.solver_mode
    if args.dt is not None:
        cfg.dt = args.dt
    if args.T is not None:
        cfg.T = args.T
    if args.grid is not None:
        cfg.m_x, cfg.m_y, cfg.m_z = args.grid
    if args.n_ens is not None:
        cfg.n_ens = args.n_ens
    if args.output_dir is not None:
        cfg.output_dir = args.output_dir
    if args.matrix_dtype is not None:
        cfg.matrix_dtype = args.matrix_dtype
    return cfg


def main() -> None:
    parser = build_arg_parser()
    args = parser.parse_args()
    configure_logging(args.verbose)

    cfg = config_from_args(args)
    solver = FokkerPlanckSolver(cfg)
    visualizer = FPEVisualizer(solver)

    result = solver.run()
    visualizer.plot_performance_summary(result)
    visualizer.plot_marginals(result.history[0], result.final_density)
    visualizer.plot_projection_slices(result.history[0], result.final_density)
    visualizer.plot_pdf_support(result.history[0], result.final_density)
    visualizer.plot_moment_phase_map(result.diagnostics)
    if not args.no_animation:
        visualizer.save_animation(result.history, result.history_times)

    LOGGER.info("Run completed successfully. Outputs written to %s", solver.output_dir)
