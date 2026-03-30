from __future__ import annotations

import logging
import math
import time
from typing import Callable, Optional

import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla

from .config import EPS, FPEConfig, FrameDiagnostics, SimulationResult
from .dependencies import CUPY_AVAILABLE, cp, cpsp, cpsplin
from .numerics import build_operator_arrays


LOGGER = logging.getLogger("fpe_solver")


def configure_logging(verbose: bool) -> None:
    level = logging.DEBUG if verbose else logging.INFO
    logging.basicConfig(level=level, format="%(asctime)s | %(levelname)s | %(message)s")


def normalise_density(phi: np.ndarray, cell_volume: float) -> np.ndarray:
    total_mass = float(phi.sum()) * cell_volume
    if not np.isfinite(total_mass) or total_mass <= 0.0:
        raise ValueError("Density mass must stay positive and finite.")
    phi /= total_mass
    return phi


class FokkerPlanckSolver:
    def __init__(self, cfg: FPEConfig):
        cfg.validate()
        self.cfg = cfg
        self.output_dir = cfg.output_dir
        self.output_dir.mkdir(parents=True, exist_ok=True)

        self.real_dtype = np.float32 if cfg.matrix_dtype == "float32" else np.float64
        self.L: Optional[sp.csr_matrix] = None
        self.assembly_seconds: float = 0.0
        self._initialise_mesh()

    def _initialise_mesh(self) -> None:
        c = self.cfg
        dtype = self.real_dtype

        self.h_x = dtype((c.x_range[1] - c.x_range[0]) / c.m_x)
        self.h_y = dtype((c.y_range[1] - c.y_range[0]) / c.m_y)
        self.h_z = dtype((c.z_range[1] - c.z_range[0]) / c.m_z)

        self.xc = np.asarray(c.x_range[0] + (np.arange(c.m_x, dtype=np.float64) + 0.5) * self.h_x, dtype=dtype)
        self.yc = np.asarray(c.y_range[0] + (np.arange(c.m_y, dtype=np.float64) + 0.5) * self.h_y, dtype=dtype)
        self.zc = np.asarray(c.z_range[0] + (np.arange(c.m_z, dtype=np.float64) + 0.5) * self.h_z, dtype=dtype)

        self.xf = np.asarray(c.x_range[0] + np.arange(c.m_x + 1, dtype=np.float64) * self.h_x, dtype=dtype)
        self.yf = np.asarray(c.y_range[0] + np.arange(c.m_y + 1, dtype=np.float64) * self.h_y, dtype=dtype)
        self.zf = np.asarray(c.z_range[0] + np.arange(c.m_z + 1, dtype=np.float64) * self.h_z, dtype=dtype)

        self.N = c.m_x * c.m_y * c.m_z
        self.cell_volume = float(self.h_x * self.h_y * self.h_z)
        self.D_x = dtype(c.sigma_x**2)
        self.D_y = dtype(c.sigma_y**2)
        self.D_z = dtype(c.sigma_z**2)
        self.history_stride = max(c.store_every, math.ceil(max(1, int(round(c.T / c.dt))) / c.max_history_frames))

    def assemble_operator(self) -> sp.csr_matrix:
        LOGGER.info("Assembling sparse transport operator on CPU.")
        c = self.cfg
        start = time.perf_counter()
        rows, cols, data = build_operator_arrays(
            c.m_x,
            c.m_y,
            c.m_z,
            float(self.h_x),
            float(self.h_y),
            float(self.h_z),
            float(self.D_x),
            float(self.D_y),
            float(self.D_z),
            c.sigma_L,
            c.rho_L,
            c.beta_L,
            self.xf.astype(np.float64, copy=False),
            self.yf.astype(np.float64, copy=False),
            self.zf.astype(np.float64, copy=False),
            self.xc.astype(np.float64, copy=False),
            self.yc.astype(np.float64, copy=False),
            self.zc.astype(np.float64, copy=False),
        )

        operator = sp.csr_matrix((data.astype(self.real_dtype, copy=False), (rows, cols)), shape=(self.N, self.N))
        operator.sum_duplicates()
        self.L = operator
        self.assembly_seconds = time.perf_counter() - start
        memory_mb = (operator.data.nbytes + operator.indices.nbytes + operator.indptr.nbytes) / 1024**2
        LOGGER.info(
            "Assembly complete with %s non-zero entries in %.2fs (CSR %.1f MB).",
            operator.nnz,
            self.assembly_seconds,
            memory_mb,
        )
        return operator

    def _lorenz_drift(self, positions: np.ndarray) -> np.ndarray:
        drift = np.empty_like(positions)
        drift[:, 0] = self.cfg.sigma_L * (positions[:, 1] - positions[:, 0])
        drift[:, 1] = positions[:, 0] * (self.cfg.rho_L - positions[:, 2]) - positions[:, 1]
        drift[:, 2] = positions[:, 0] * positions[:, 1] - self.cfg.beta_L * positions[:, 2]
        return drift

    def generate_initial_density(self) -> np.ndarray:
        LOGGER.info("Generating initial density from a warmed stochastic ensemble.")
        c = self.cfg
        rng = np.random.default_rng(c.seed)
        positions = np.column_stack(
            (
                rng.uniform(-5.0, 5.0, c.n_ens),
                rng.uniform(-5.0, 5.0, c.n_ens),
                rng.uniform(10.0, 30.0, c.n_ens),
            )
        ).astype(np.float64, copy=False)

        clip_min = np.array(
            [c.x_range[0] + float(self.h_x), c.y_range[0] + float(self.h_y), c.z_range[0] + float(self.h_z)],
            dtype=np.float64,
        )
        clip_max = np.array(
            [c.x_range[1] - float(self.h_x), c.y_range[1] - float(self.h_y), c.z_range[1] - float(self.h_z)],
            dtype=np.float64,
        )
        noise_scale = np.array([c.sigma_x, c.sigma_y, c.sigma_z], dtype=np.float64) * math.sqrt(c.warmup_dt)

        for _ in range(c.warmup_steps):
            positions += self._lorenz_drift(positions) * c.warmup_dt
            positions += rng.standard_normal(size=positions.shape) * noise_scale
            positions = np.clip(positions, clip_min, clip_max)

        ix = np.clip(((positions[:, 0] - c.x_range[0]) / float(self.h_x)).astype(np.int64), 0, c.m_x - 1)
        iy = np.clip(((positions[:, 1] - c.y_range[0]) / float(self.h_y)).astype(np.int64), 0, c.m_y - 1)
        iz = np.clip(((positions[:, 2] - c.z_range[0]) / float(self.h_z)).astype(np.int64), 0, c.m_z - 1)

        phi = np.zeros(self.N, dtype=self.real_dtype)
        flat = ix * (c.m_y * c.m_z) + iy * c.m_z + iz
        np.add.at(phi, flat, 1.0 / c.n_ens)
        return normalise_density(phi, self.cell_volume)

    def _build_time_steppers(self) -> tuple[sp.csr_matrix, sp.csr_matrix]:
        if self.L is None:
            self.assemble_operator()

        identity = sp.eye(self.N, format="csr", dtype=self.real_dtype)
        lhs = identity - np.asarray(0.5 * self.cfg.dt, dtype=self.real_dtype) * self.L
        rhs = identity + np.asarray(0.5 * self.cfg.dt, dtype=self.real_dtype) * self.L
        return lhs, rhs

    def _resolve_solver_mode(self) -> str:
        if self.cfg.solver_mode != "auto":
            return self.cfg.solver_mode
        if self.N <= self.cfg.direct_n_threshold:
            return "direct"
        return "gmres"

    def run(self) -> SimulationResult:
        lhs, rhs = self._build_time_steppers()
        phi0 = self.generate_initial_density()
        history = [phi0.copy()]
        history_times = [0.0]

        n_steps = int(round(self.cfg.T / self.cfg.dt))
        if not math.isclose(n_steps * self.cfg.dt, self.cfg.T, rel_tol=1e-12, abs_tol=1e-12):
            raise ValueError("T must be an integer multiple of dt.")

        cpu_mode = self._resolve_solver_mode()
        use_gpu = bool(self.cfg.enable_gpu and CUPY_AVAILABLE and cpu_mode in {"gmres", "bicgstab"})
        if self.cfg.enable_gpu and not CUPY_AVAILABLE and cpu_mode in {"gmres", "bicgstab"}:
            LOGGER.warning("CuPy is unavailable; iterative solve will run on CPU.")

        LOGGER.info(
            "Starting integration for %s steps using %s path (%s mode, history stride %s).",
            n_steps,
            "GPU" if use_gpu else "CPU",
            cpu_mode,
            self.history_stride,
        )

        if use_gpu:
            result = self._run_gpu(lhs, rhs, phi0, history, history_times, n_steps, cpu_mode)
        else:
            result = self._run_cpu(lhs, rhs, phi0, history, history_times, n_steps, cpu_mode)

        result.diagnostics = self.compute_frame_diagnostics(result.history, result.history_times)
        return result

    def _cpu_residual(self, lhs: sp.csr_matrix, rhs_vec: np.ndarray, phi_new: np.ndarray, step: int) -> float:
        if step % self.cfg.residual_interval != 0 and step != 1:
            return math.nan
        return float(np.linalg.norm(lhs.dot(phi_new) - rhs_vec) / (np.linalg.norm(rhs_vec) + 1e-16))

    def _setup_cpu_preconditioner(self, lhs: sp.csr_matrix) -> Optional[spla.LinearOperator]:
        if not self.cfg.use_ilu_preconditioner:
            return None
        try:
            LOGGER.info("Building ILU preconditioner for iterative CPU solve.")
            ilu = spla.spilu(lhs.tocsc(), drop_tol=self.cfg.ilu_drop_tol, fill_factor=self.cfg.ilu_fill_factor)
            return spla.LinearOperator(lhs.shape, matvec=ilu.solve)
        except RuntimeError as exc:
            LOGGER.warning("ILU preconditioner failed (%s); continuing without it.", exc)
            return None

    def _iterative_solver(
        self,
        mode: str,
        lhs: sp.csr_matrix,
        preconditioner: Optional[spla.LinearOperator],
    ) -> Callable[[np.ndarray, np.ndarray], tuple[np.ndarray, int]]:
        if mode == "gmres":

            def solve(rhs_vec: np.ndarray, x0: np.ndarray) -> tuple[np.ndarray, int]:
                return spla.gmres(
                    lhs,
                    rhs_vec,
                    x0=x0,
                    M=preconditioner,
                    restart=self.cfg.gmres_restart,
                    maxiter=self.cfg.gmres_maxiter,
                    rtol=self.cfg.linear_rtol,
                    atol=self.cfg.linear_atol,
                )

            return solve

        def solve(rhs_vec: np.ndarray, x0: np.ndarray) -> tuple[np.ndarray, int]:
            return spla.bicgstab(
                lhs,
                rhs_vec,
                x0=x0,
                M=preconditioner,
                rtol=self.cfg.linear_rtol,
                atol=self.cfg.linear_atol,
                maxiter=self.cfg.gmres_maxiter,
            )

        return solve

    def _run_cpu(
        self,
        lhs: sp.csr_matrix,
        rhs: sp.csr_matrix,
        phi0: np.ndarray,
        history: list[np.ndarray],
        history_times: list[float],
        n_steps: int,
        mode: str,
    ) -> SimulationResult:
        phi = phi0.copy()
        mass_log: list[float] = []
        residual_log: list[float] = []
        clipped_log: list[int] = []

        solve_start = time.perf_counter()

        if mode == "direct":
            LOGGER.info("Pre-factorising direct sparse solve.")
            solver = spla.factorized(lhs.tocsc())
            for step in range(1, n_steps + 1):
                rhs_vec = rhs.dot(phi)
                phi_new = np.asarray(solver(rhs_vec), dtype=self.real_dtype)
                residual = self._cpu_residual(lhs, rhs_vec, phi_new, step)
                clipped, mass, phi = self._postprocess_step(phi_new)
                residual_log.append(residual)
                mass_log.append(mass)
                clipped_log.append(clipped)
                self._store_and_log(history, history_times, phi, residual, mass, clipped, step, n_steps)
        else:
            preconditioner = self._setup_cpu_preconditioner(lhs)
            solver = self._iterative_solver(mode, lhs, preconditioner)
            for step in range(1, n_steps + 1):
                rhs_vec = rhs.dot(phi)
                phi_new, info = solver(rhs_vec, phi)
                if info != 0:
                    raise RuntimeError(f"CPU {mode} failed to converge at step {step}: info={info}")
                phi_new = np.asarray(phi_new, dtype=self.real_dtype)
                residual = self._cpu_residual(lhs, rhs_vec, phi_new, step)
                clipped, mass, phi = self._postprocess_step(phi_new)
                residual_log.append(residual)
                mass_log.append(mass)
                clipped_log.append(clipped)
                self._store_and_log(history, history_times, phi, residual, mass, clipped, step, n_steps)

        solve_seconds = time.perf_counter() - solve_start
        return SimulationResult(
            final_density=phi,
            history=history,
            history_times=history_times,
            mass_log=mass_log,
            residual_log=residual_log,
            clipped_log=clipped_log,
            solver_mode_used=mode,
            assembly_seconds=self.assembly_seconds,
            solve_seconds=solve_seconds,
            nnz=0 if self.L is None else self.L.nnz,
        )

    def _run_gpu(
        self,
        lhs: sp.csr_matrix,
        rhs: sp.csr_matrix,
        phi0: np.ndarray,
        history: list[np.ndarray],
        history_times: list[float],
        n_steps: int,
        mode: str,
    ) -> SimulationResult:
        lhs_gpu = cpsp.csr_matrix(lhs)
        rhs_gpu = cpsp.csr_matrix(rhs)
        gpu_dtype = cp.float32 if self.real_dtype == np.float32 else cp.float64
        phi_gpu = cp.asarray(phi0, dtype=gpu_dtype)

        mass_log: list[float] = []
        residual_log: list[float] = []
        clipped_log: list[int] = []
        solve_start = time.perf_counter()

        for step in range(1, n_steps + 1):
            rhs_vec_gpu = rhs_gpu.dot(phi_gpu)
            if mode == "bicgstab":
                phi_new_gpu, info = cpsplin.bicgstab(
                    lhs_gpu,
                    rhs_vec_gpu,
                    x0=phi_gpu,
                    rtol=self.cfg.linear_rtol,
                    atol=self.cfg.linear_atol,
                    maxiter=self.cfg.gmres_maxiter,
                )
            else:
                phi_new_gpu, info = cpsplin.gmres(
                    lhs_gpu,
                    rhs_vec_gpu,
                    x0=phi_gpu,
                    restart=self.cfg.gmres_restart,
                    maxiter=self.cfg.gmres_maxiter,
                    rtol=self.cfg.linear_rtol,
                    atol=self.cfg.linear_atol,
                )
            if info != 0:
                raise RuntimeError(f"GPU {mode} failed to converge at step {step}: info={info}")

            if step % self.cfg.residual_interval == 0 or step == 1:
                residual = float(
                    cp.linalg.norm(lhs_gpu.dot(phi_new_gpu) - rhs_vec_gpu) / (cp.linalg.norm(rhs_vec_gpu) + 1e-16)
                )
            else:
                residual = math.nan

            clipped = int(cp.count_nonzero(phi_new_gpu < 0.0).get())
            phi_new_gpu = cp.maximum(phi_new_gpu, 0.0)
            mass = float((cp.sum(phi_new_gpu) * self.cell_volume).get())
            if not math.isfinite(mass) or mass <= 0.0:
                raise RuntimeError(f"Encountered invalid mass during GPU solve at step {step}: {mass}")
            phi_gpu = phi_new_gpu / mass

            residual_log.append(residual)
            mass_log.append(mass)
            clipped_log.append(clipped)

            if step % self.history_stride == 0 or step == n_steps:
                history.append(cp.asnumpy(phi_gpu))
                history_times.append(step * self.cfg.dt)

            if step == 1 or step % self.cfg.log_interval == 0 or step == n_steps:
                residual_text = f"{residual:.3e}" if np.isfinite(residual) else "skipped"
                LOGGER.info(
                    "Step %s/%s | residual=%s | mass=%.6f | clipped=%s",
                    step,
                    n_steps,
                    residual_text,
                    mass,
                    clipped,
                )

        solve_seconds = time.perf_counter() - solve_start
        return SimulationResult(
            final_density=cp.asnumpy(phi_gpu),
            history=history,
            history_times=history_times,
            mass_log=mass_log,
            residual_log=residual_log,
            clipped_log=clipped_log,
            solver_mode_used=f"gpu-{mode}",
            assembly_seconds=self.assembly_seconds,
            solve_seconds=solve_seconds,
            nnz=0 if self.L is None else self.L.nnz,
        )

    def _postprocess_step(self, phi_new: np.ndarray) -> tuple[int, float, np.ndarray]:
        clipped = int(np.count_nonzero(phi_new < 0.0))
        np.maximum(phi_new, 0.0, out=phi_new)
        mass = float(phi_new.sum()) * self.cell_volume
        return clipped, mass, normalise_density(phi_new, self.cell_volume)

    def _store_and_log(
        self,
        history: list[np.ndarray],
        history_times: list[float],
        phi: np.ndarray,
        residual: float,
        mass: float,
        clipped: int,
        step: int,
        n_steps: int,
    ) -> None:
        if step % self.history_stride == 0 or step == n_steps:
            history.append(phi.copy())
            history_times.append(step * self.cfg.dt)

        if step == 1 or step % self.cfg.log_interval == 0 or step == n_steps:
            residual_text = f"{residual:.3e}" if np.isfinite(residual) else "skipped"
            LOGGER.info(
                "Step %s/%s | residual=%s | mass=%.6f | clipped=%s",
                step,
                n_steps,
                residual_text,
                mass,
                clipped,
            )

    def compute_frame_diagnostics(self, history: list[np.ndarray], history_times: list[float]) -> FrameDiagnostics:
        boundary_mass: list[float] = []
        entropy: list[float] = []
        l2_norm: list[float] = []
        support_fraction: list[float] = []
        mean_x: list[float] = []
        mean_y: list[float] = []
        mean_z: list[float] = []
        std_x: list[float] = []
        std_y: list[float] = []
        std_z: list[float] = []
        peak_density: list[float] = []

        x = self.xc.astype(np.float64)
        y = self.yc.astype(np.float64)
        z = self.zc.astype(np.float64)

        for phi in history:
            grid = phi.reshape(self.cfg.m_x, self.cfg.m_y, self.cfg.m_z).astype(np.float64, copy=False)
            px = np.einsum("ijk->i", grid) * float(self.h_y) * float(self.h_z)
            py = np.einsum("ijk->j", grid) * float(self.h_x) * float(self.h_z)
            pz = np.einsum("ijk->k", grid) * float(self.h_x) * float(self.h_y)

            mx = float(np.dot(x, px))
            my = float(np.dot(y, py))
            mz = float(np.dot(z, pz))

            mean_x.append(mx)
            mean_y.append(my)
            mean_z.append(mz)
            std_x.append(float(np.sqrt(max(np.dot((x - mx) ** 2, px), 0.0))))
            std_y.append(float(np.sqrt(max(np.dot((y - my) ** 2, py), 0.0))))
            std_z.append(float(np.sqrt(max(np.dot((z - mz) ** 2, pz), 0.0))))

            boundary = (np.sum(grid[0, :, :]) + np.sum(grid[-1, :, :])) * self.cell_volume
            boundary += (np.sum(grid[1:-1, 0, :]) + np.sum(grid[1:-1, -1, :])) * self.cell_volume
            boundary += (np.sum(grid[1:-1, 1:-1, 0]) + np.sum(grid[1:-1, 1:-1, -1])) * self.cell_volume
            boundary_mass.append(float(boundary))

            peak_density.append(float(np.max(grid)))
            support_fraction.append(float(np.count_nonzero(grid > self.cfg.support_threshold) / grid.size))
            entropy.append(float(-np.sum((grid * self.cell_volume) * np.log(np.maximum(grid * self.cell_volume, EPS)))))
            l2_norm.append(float(np.sqrt(np.sum(grid * grid) * self.cell_volume)))

        return FrameDiagnostics(
            times=history_times,
            boundary_mass=boundary_mass,
            entropy=entropy,
            l2_norm=l2_norm,
            support_fraction=support_fraction,
            mean_x=mean_x,
            mean_y=mean_y,
            mean_z=mean_z,
            std_x=std_x,
            std_y=std_y,
            std_z=std_z,
            peak_density=peak_density,
        )
