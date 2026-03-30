from __future__ import annotations

from dataclasses import fields as dataclass_fields
from pathlib import Path
from typing import Optional

import numpy as np

from .config import EPS, FrameDiagnostics, SimulationResult
from .dependencies import MATPLOTLIB_AVAILABLE, animation, gridspec, mcolors, plt
from .solver import LOGGER, FokkerPlanckSolver


class FPEVisualizer:
    def __init__(self, solver: FokkerPlanckSolver):
        self.solver = solver

    def _require_matplotlib(self) -> bool:
        if MATPLOTLIB_AVAILABLE:
            return True
        LOGGER.warning("matplotlib is unavailable; skipping visualisation output.")
        return False

    def _reshape(self, phi_flat: np.ndarray) -> np.ndarray:
        cfg = self.solver.cfg
        return phi_flat.reshape(cfg.m_x, cfg.m_y, cfg.m_z)

    def _styled_figure(self, figsize: tuple[float, float]) -> plt.Figure:
        plt.style.use("default")
        return plt.figure(figsize=figsize, facecolor="#f7f4ed")

    def marginals(self, phi_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        grid = self._reshape(phi_flat)
        return (
            np.einsum("ijk->i", grid) * self.solver.h_y * self.solver.h_z,
            np.einsum("ijk->j", grid) * self.solver.h_x * self.solver.h_z,
            np.einsum("ijk->k", grid) * self.solver.h_x * self.solver.h_y,
        )

    def projections(self, phi_flat: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        grid = self._reshape(phi_flat)
        p_xy = np.einsum("ijk->ij", grid) * self.solver.h_z
        p_xz = np.einsum("ijk->ik", grid) * self.solver.h_y
        p_yz = np.einsum("ijk->jk", grid) * self.solver.h_x
        return p_xy, p_xz, p_yz

    def _decorate_axis(self, ax: plt.Axes, title: str) -> None:
        ax.set_title(title, fontsize=12, color="#1d2a38", pad=10)
        ax.grid(True, alpha=0.18, color="#6a7b8c")
        ax.set_facecolor("#fffdf8")
        for spine in ax.spines.values():
            spine.set_color("#a0a7af")

    def _format_config_value(self, value: object) -> str:
        if isinstance(value, float):
            return f"{value:.6g}"
        if isinstance(value, Path):
            return str(value)
        if isinstance(value, tuple):
            return " to ".join(self._format_config_value(item) for item in value)
        if isinstance(value, bool):
            return "Enabled" if value else "Disabled"
        return str(value)

    def plot_run_configuration(self) -> None:
        if not self._require_matplotlib():
            return

        output = self.solver.output_dir / "run_configuration.png"
        cfg = self.solver.cfg
        section_styles = (
            ("Dynamics and Noise", "#0f766e", ("sigma_L", "rho_L", "beta_L", "sigma_x", "sigma_y", "sigma_z")),
            ("Domain and Mesh", "#2563eb", ("x_range", "y_range", "z_range", "m_x", "m_y", "m_z")),
            ("Time and Ensemble", "#9333ea", ("dt", "T", "n_ens", "warmup_dt", "warmup_steps", "seed")),
            (
                "Linear Solver",
                "#ea580c",
                (
                    "enable_gpu",
                    "solver_mode",
                    "matrix_dtype",
                    "direct_n_threshold",
                    "use_ilu_preconditioner",
                    "ilu_drop_tol",
                    "ilu_fill_factor",
                    "gmres_restart",
                    "gmres_maxiter",
                    "linear_rtol",
                    "linear_atol",
                    "residual_interval",
                    "log_interval",
                ),
            ),
            ("Output Controls", "#db2777", ("store_every", "max_history_frames", "support_threshold", "animation_quantile", "output_dir")),
        )
        labels = {field.name: field.name.replace("_", " ").title() for field in dataclass_fields(cfg)}

        fig = self._styled_figure((17, 13))
        gs = gridspec.GridSpec(4, 2, figure=fig, height_ratios=(0.44, 0.92, 1.15, 0.72), hspace=0.28, wspace=0.2)

        header_ax = fig.add_subplot(gs[0, :])
        header_ax.set_axis_off()
        header_ax.set_facecolor("#0f172a")
        header_ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=header_ax.transAxes, color="#0f172a"))
        header_ax.add_patch(plt.Rectangle((0.015, 0.18), 0.97, 0.64, transform=header_ax.transAxes, color="#111c34", alpha=0.92))
        header_ax.text(0.03, 0.73, "Run Configuration Overview", fontsize=23, fontweight="bold", color="#f8fafc", ha="left", va="center")
        header_ax.text(
            0.03,
            0.4,
            "Every solver control used for this run, grouped for quick review inside the dashboard.",
            fontsize=11.5,
            color="#cbd5e1",
            ha="left",
            va="center",
        )

        summary_items = (
            ("Grid", f"{cfg.m_x} x {cfg.m_y} x {cfg.m_z}"),
            ("Cells", f"{self.solver.N:,}"),
            ("Time Window", f"dt = {cfg.dt:.6g} | T = {cfg.T:.6g}"),
            ("Solver", f"{cfg.solver_mode} | {cfg.matrix_dtype}"),
        )
        start_x = 0.48
        box_width = 0.115
        for index, (label, value) in enumerate(summary_items):
            x0 = start_x + index * (box_width + 0.015)
            header_ax.add_patch(
                plt.Rectangle((x0, 0.2), box_width, 0.58, transform=header_ax.transAxes, facecolor="#1e293b", edgecolor="#334155", linewidth=1.2)
            )
            header_ax.text(x0 + 0.018, 0.62, label, fontsize=9, color="#93c5fd", ha="left", va="center", fontweight="bold")
            header_ax.text(x0 + 0.018, 0.4, value, fontsize=10.5, color="#f8fafc", ha="left", va="center")

        card_slots = (gs[1, 0], gs[1, 1], gs[2, 0], gs[2, 1], gs[3, :])
        for slot, (title, accent, keys) in zip(card_slots, section_styles):
            ax = fig.add_subplot(slot)

            ax.set_axis_off()
            ax.set_facecolor("#fffdf8")
            ax.add_patch(plt.Rectangle((0, 0), 1, 1, transform=ax.transAxes, facecolor="#fffdf8", edgecolor="#d6d3d1", linewidth=1.1))
            ax.add_patch(plt.Rectangle((0, 0.93), 1, 0.07, transform=ax.transAxes, facecolor=accent, edgecolor=accent))
            ax.text(0.035, 0.89, title, fontsize=13.5, fontweight="bold", color="#1f2937", ha="left", va="top")

            row_height = min(0.1, 0.72 / max(len(keys), 1))
            y = 0.82
            for key in keys:
                ax.text(0.04, y, labels[key], fontsize=10.3, color="#6b7280", ha="left", va="center")
                ax.text(0.53, y, self._format_config_value(getattr(cfg, key)), fontsize=10.6, color="#111827", ha="left", va="center")
                ax.plot([0.04, 0.96], [y - 0.048, y - 0.048], transform=ax.transAxes, color="#e5e7eb", linewidth=0.8)
                y -= row_height

        fig.suptitle("Lorenz Fokker-Planck Run Settings", fontsize=18, color="#12263a", y=0.992)
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("Saved %s", output)

    def plot_performance_summary(self, result: SimulationResult) -> None:
        if not self._require_matplotlib() or result.diagnostics is None:
            return
        output = self.solver.output_dir / "performance_dashboard.png"
        fig = self._styled_figure((16, 10))
        gs = gridspec.GridSpec(3, 4, figure=fig, hspace=0.35, wspace=0.3)

        times = np.arange(1, len(result.mass_log) + 1) * self.solver.cfg.dt
        diag = result.diagnostics

        ax = fig.add_subplot(gs[0, 0])
        ax.plot(times, result.mass_log, color="#0f766e", linewidth=2)
        ax.axhline(1.0, color="#b91c1c", linestyle="--", linewidth=1.2)
        self._decorate_axis(ax, "Mass Before Renormalisation")

        ax = fig.add_subplot(gs[0, 1])
        residuals = np.asarray(result.residual_log, dtype=np.float64)
        mask = np.isfinite(residuals)
        ax.semilogy(times[mask], residuals[mask], color="#7c3aed", linewidth=2)
        self._decorate_axis(ax, "Linear Residual Samples")

        ax = fig.add_subplot(gs[0, 2])
        ax.plot(times, result.clipped_log, color="#ea580c", linewidth=2)
        self._decorate_axis(ax, "Clipped Negative Entries")

        ax = fig.add_subplot(gs[0, 3])
        ax.plot(diag.times, diag.boundary_mass, color="#2563eb", linewidth=2)
        self._decorate_axis(ax, "Boundary Mass")

        ax = fig.add_subplot(gs[1, 0])
        ax.plot(diag.times, diag.entropy, color="#16a34a", linewidth=2)
        self._decorate_axis(ax, "Shannon Entropy")

        ax = fig.add_subplot(gs[1, 1])
        ax.plot(diag.times, diag.support_fraction, color="#db2777", linewidth=2)
        self._decorate_axis(ax, "Support Fraction")

        ax = fig.add_subplot(gs[1, 2])
        ax.plot(diag.times, diag.peak_density, color="#c2410c", linewidth=2)
        self._decorate_axis(ax, "Peak Density")

        ax = fig.add_subplot(gs[1, 3])
        ax.plot(diag.times, diag.l2_norm, color="#0f766e", linewidth=2)
        self._decorate_axis(ax, "L2 Norm")

        ax = fig.add_subplot(gs[2, :2])
        ax.plot(diag.times, diag.mean_x, label="mean x", color="#be123c", linewidth=2)
        ax.plot(diag.times, diag.mean_y, label="mean y", color="#15803d", linewidth=2)
        ax.plot(diag.times, diag.mean_z, label="mean z", color="#1d4ed8", linewidth=2)
        self._decorate_axis(ax, "Moment Trajectories")
        ax.legend(frameon=False, ncol=3)

        ax = fig.add_subplot(gs[2, 2:])
        info = (
            f"Solver path: {result.solver_mode_used}\n"
            f"Grid: {self.solver.cfg.m_x} x {self.solver.cfg.m_y} x {self.solver.cfg.m_z}\n"
            f"Cells: {self.solver.N:,}\n"
            f"NNZ: {result.nnz:,}\n"
            f"Assembly: {result.assembly_seconds:.2f} s\n"
            f"Solve: {result.solve_seconds:.2f} s\n"
            f"History frames: {len(result.history)}\n"
            f"Matrix dtype: {self.solver.cfg.matrix_dtype}\n"
            f"dt: {self.solver.cfg.dt:g}, T: {self.solver.cfg.T:g}"
        )
        ax.text(
            0.04,
            0.96,
            info,
            va="top",
            ha="left",
            fontsize=13,
            color="#1f2937",
            family="monospace",
            bbox={"facecolor": "#fffaf0", "edgecolor": "#d6d3d1", "boxstyle": "round,pad=0.8"},
        )
        ax.set_axis_off()
        ax.set_title("Run Summary", fontsize=14, color="#1d2a38", pad=10)

        fig.suptitle("Lorenz Fokker-Planck Performance Dashboard", fontsize=18, color="#12263a", y=0.98)
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("Saved %s", output)

    def plot_marginals(self, phi_initial: np.ndarray, phi_final: np.ndarray) -> None:
        if not self._require_matplotlib():
            return
        output = self.solver.output_dir / "marginals_comparison.png"
        px0, py0, pz0 = self.marginals(phi_initial)
        pxf, pyf, pzf = self.marginals(phi_final)

        fig = self._styled_figure((14, 11))
        axs = fig.subplots(3, 1)
        items = (
            (self.solver.xc, px0, pxf, "x", "#b91c1c"),
            (self.solver.yc, py0, pyf, "y", "#047857"),
            (self.solver.zc, pz0, pzf, "z", "#1d4ed8"),
        )
        for ax, (coords, start, finish, label, color) in zip(axs, items):
            ax.plot(coords, start, color="#94a3b8", linewidth=2.0, label="initial")
            ax.fill_between(coords, start, color="#cbd5e1", alpha=0.35)
            ax.plot(coords, finish, color=color, linewidth=2.5, label="final")
            ax.fill_between(coords, finish, color=color, alpha=0.18)
            self._decorate_axis(ax, f"Marginal Density P({label})")
            ax.legend(frameon=False, loc="upper right")

        fig.suptitle("Initial vs Final Marginal Densities", fontsize=18, color="#12263a", y=0.98)
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("Saved %s", output)

    def plot_projection_slices(self, phi_initial: np.ndarray, phi_final: np.ndarray) -> None:
        if not self._require_matplotlib():
            return
        output = self.solver.output_dir / "projection_slices.png"
        fig = self._styled_figure((16, 10))
        gs = gridspec.GridSpec(2, 3, figure=fig, hspace=0.25, wspace=0.22)

        titles = ("XY projection", "XZ projection", "YZ projection")
        coords = (
            (self.solver.cfg.x_range, self.solver.cfg.y_range, self.solver.xc, self.solver.yc),
            (self.solver.cfg.x_range, self.solver.cfg.z_range, self.solver.xc, self.solver.zc),
            (self.solver.cfg.y_range, self.solver.cfg.z_range, self.solver.yc, self.solver.zc),
        )

        for row, phi in enumerate((phi_initial, phi_final)):
            for col, (proj, title, coord) in enumerate(zip(self.projections(phi), titles, coords)):
                ax = fig.add_subplot(gs[row, col])
                proj = np.maximum(proj.astype(np.float64), EPS)
                im = ax.imshow(
                    proj.T,
                    origin="lower",
                    aspect="auto",
                    extent=(coord[0][0], coord[0][1], coord[1][0], coord[1][1]),
                    cmap="inferno",
                    norm=mcolors.LogNorm(vmin=max(float(np.min(proj[proj > 0])), EPS), vmax=float(np.max(proj))),
                )
                suffix = "initial" if row == 0 else f"final (t={self.solver.cfg.T:g})"
                self._decorate_axis(ax, f"{title} | {suffix}")
                fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

        fig.suptitle("Probability Projections Across Coordinate Planes", fontsize=18, color="#12263a", y=0.98)
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("Saved %s", output)

    def plot_pdf_support(self, phi_initial: np.ndarray, phi_final: np.ndarray) -> None:
        if not self._require_matplotlib():
            return
        output = self.solver.output_dir / "pdf_support_3d.png"
        fig = self._styled_figure((14, 6.5))
        axes = (fig.add_subplot(121, projection="3d"), fig.add_subplot(122, projection="3d"))
        for ax, phi, title in (
            (axes[0], phi_initial, "Initial Support"),
            (axes[1], phi_final, f"Final Support at t={self.solver.cfg.T:g}"),
        ):
            grid = self._reshape(phi)
            positive = grid[grid > 0.0]
            threshold = max(
                self.solver.cfg.support_threshold,
                float(np.quantile(positive, self.solver.cfg.animation_quantile)) * 0.03 if positive.size else 0.0,
            )
            mask = grid > threshold
            if np.any(mask):
                ix, iy, iz = np.where(mask)
                values = grid[mask]
                sizes = 4.0 + 26.0 * values / values.max()
                scatter = ax.scatter(
                    self.solver.xc[ix],
                    self.solver.yc[iy],
                    self.solver.zc[iz],
                    c=values,
                    cmap="magma",
                    s=sizes,
                    alpha=0.55,
                    edgecolors="none",
                )
                fig.colorbar(scatter, ax=ax, shrink=0.65, pad=0.02)
            ax.set_title(title, fontsize=13, color="#1d2a38")
            ax.set_xlim(self.solver.cfg.x_range)
            ax.set_ylim(self.solver.cfg.y_range)
            ax.set_zlim(self.solver.cfg.z_range)
            ax.xaxis.pane.set_facecolor((0.97, 0.95, 0.91, 0.35))
            ax.yaxis.pane.set_facecolor((0.97, 0.95, 0.91, 0.35))
            ax.zaxis.pane.set_facecolor((0.97, 0.95, 0.91, 0.35))
            ax.view_init(elev=22, azim=35)

        fig.suptitle("3D Probability Support", fontsize=18, color="#12263a", y=0.98)
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("Saved %s", output)

    def plot_moment_phase_map(self, diagnostics: Optional[FrameDiagnostics]) -> None:
        if not self._require_matplotlib() or diagnostics is None:
            return
        output = self.solver.output_dir / "moment_phase_map.png"
        fig = self._styled_figure((14, 6))
        axs = fig.subplots(1, 2)

        sc1 = axs[0].scatter(diagnostics.mean_x, diagnostics.mean_y, c=diagnostics.times, cmap="viridis", s=34, edgecolors="none")
        self._decorate_axis(axs[0], "Mean-State Phase Path in (x, y)")
        axs[0].set_xlabel("mean x")
        axs[0].set_ylabel("mean y")
        fig.colorbar(sc1, ax=axs[0], label="time")

        sc2 = axs[1].scatter(diagnostics.std_x, diagnostics.std_z, c=diagnostics.entropy, cmap="plasma", s=34, edgecolors="none")
        self._decorate_axis(axs[1], "Spread vs Vertical Spread")
        axs[1].set_xlabel("std x")
        axs[1].set_ylabel("std z")
        fig.colorbar(sc2, ax=axs[1], label="entropy")

        fig.suptitle("Reduced-State Diagnostic Maps", fontsize=18, color="#12263a", y=0.98)
        fig.savefig(output, dpi=180, bbox_inches="tight")
        plt.close(fig)
        LOGGER.info("Saved %s", output)

    def save_animation(self, history: list[np.ndarray], history_times: list[float]) -> None:
        if not self._require_matplotlib():
            return
        output = self.solver.output_dir / "fpe_cinematic.gif"
        fig = self._styled_figure((10, 8))
        ax = fig.add_subplot(111, projection="3d")

        def update(frame_idx: int) -> None:
            ax.cla()
            grid = self._reshape(history[frame_idx])
            positive = grid[grid > 0.0]
            threshold = self.solver.cfg.support_threshold
            if positive.size:
                threshold = max(threshold, float(np.quantile(positive, self.solver.cfg.animation_quantile)) * 0.04)

            mask = grid > threshold
            if np.any(mask):
                ix, iy, iz = np.where(mask)
                values = grid[mask]
                sizes = 3.0 + 24.0 * values / values.max()
                ax.scatter(
                    self.solver.xc[ix],
                    self.solver.yc[iy],
                    self.solver.zc[iz],
                    c=values,
                    cmap="magma",
                    s=sizes,
                    alpha=0.62,
                    edgecolors="none",
                )

            ax.set_xlim(self.solver.cfg.x_range)
            ax.set_ylim(self.solver.cfg.y_range)
            ax.set_zlim(self.solver.cfg.z_range)
            ax.set_title(f"FPE Evolution | t = {history_times[frame_idx]:.3f}", fontsize=14, color="#1d2a38")
            ax.xaxis.pane.set_facecolor((0.97, 0.95, 0.91, 0.35))
            ax.yaxis.pane.set_facecolor((0.97, 0.95, 0.91, 0.35))
            ax.zaxis.pane.set_facecolor((0.97, 0.95, 0.91, 0.35))
            ax.view_init(elev=20, azim=28 + frame_idx * 1.7)

        anim = animation.FuncAnimation(fig, update, frames=len(history), interval=100)
        anim.save(output, writer="pillow", fps=10, dpi=110)
        plt.close(fig)
        LOGGER.info("Saved %s", output)
