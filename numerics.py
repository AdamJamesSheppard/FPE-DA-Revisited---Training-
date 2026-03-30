from __future__ import annotations

import math

import numpy as np
from numba import njit, prange


@njit
def bernoulli_scalar(w: float) -> float:
    if abs(w) < 1e-4:
        return 1.0 - 0.5 * w + (w * w) / 12.0
    if w > 200.0:
        return 0.0
    if w < -200.0:
        return -w
    return w / math.expm1(w)


@njit(parallel=True)
def build_operator_arrays(
    m_x: int,
    m_y: int,
    m_z: int,
    h_x: float,
    h_y: float,
    h_z: float,
    D_x: float,
    D_y: float,
    D_z: float,
    sigma_L: float,
    rho_L: float,
    beta_L: float,
    xf: np.ndarray,
    yf: np.ndarray,
    zf: np.ndarray,
    xc: np.ndarray,
    yc: np.ndarray,
    zc: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    n_faces_x = (m_x - 1) * m_y * m_z
    n_faces_y = m_x * (m_y - 1) * m_z
    n_faces_z = m_x * m_y * (m_z - 1)
    total_entries = 4 * (n_faces_x + n_faces_y + n_faces_z)

    rows = np.empty(total_entries, dtype=np.int32)
    cols = np.empty(total_entries, dtype=np.int32)
    data = np.empty(total_entries, dtype=np.float64)

    coeff_x = D_x / (2.0 * h_x)
    coeff_y = D_y / (2.0 * h_y)
    coeff_z = D_z / (2.0 * h_z)

    offset_x = 0
    for ix in prange(m_x - 1):
        x_face = xf[ix + 1]
        for iy in range(m_y):
            y_center = yc[iy]
            for iz in range(m_z):
                base = offset_x + 4 * (ix * m_y * m_z + iy * m_z + iz)
                f_face = sigma_L * (y_center - x_face)
                w = f_face * h_x / (0.5 * D_x)
                a_L = coeff_x * bernoulli_scalar(-w)
                a_R = -coeff_x * bernoulli_scalar(w)
                p_L = ix * (m_y * m_z) + iy * m_z + iz
                p_R = (ix + 1) * (m_y * m_z) + iy * m_z + iz

                rows[base] = p_L
                cols[base] = p_L
                data[base] = -a_L / h_x

                rows[base + 1] = p_L
                cols[base + 1] = p_R
                data[base + 1] = -a_R / h_x

                rows[base + 2] = p_R
                cols[base + 2] = p_L
                data[base + 2] = a_L / h_x

                rows[base + 3] = p_R
                cols[base + 3] = p_R
                data[base + 3] = a_R / h_x

    offset_y = 4 * n_faces_x
    for ix in prange(m_x):
        x_center = xc[ix]
        for iy in range(m_y - 1):
            y_face = yf[iy + 1]
            for iz in range(m_z):
                base = offset_y + 4 * (ix * (m_y - 1) * m_z + iy * m_z + iz)
                f_face = x_center * (rho_L - zc[iz]) - y_face
                w = f_face * h_y / (0.5 * D_y)
                a_L = coeff_y * bernoulli_scalar(-w)
                a_R = -coeff_y * bernoulli_scalar(w)
                p_L = ix * (m_y * m_z) + iy * m_z + iz
                p_R = ix * (m_y * m_z) + (iy + 1) * m_z + iz

                rows[base] = p_L
                cols[base] = p_L
                data[base] = -a_L / h_y

                rows[base + 1] = p_L
                cols[base + 1] = p_R
                data[base + 1] = -a_R / h_y

                rows[base + 2] = p_R
                cols[base + 2] = p_L
                data[base + 2] = a_L / h_y

                rows[base + 3] = p_R
                cols[base + 3] = p_R
                data[base + 3] = a_R / h_y

    offset_z = offset_y + 4 * n_faces_y
    for ix in prange(m_x):
        x_center = xc[ix]
        for iy in range(m_y):
            y_center = yc[iy]
            for iz in range(m_z - 1):
                z_face = zf[iz + 1]
                base = offset_z + 4 * (ix * m_y * (m_z - 1) + iy * (m_z - 1) + iz)
                f_face = x_center * y_center - beta_L * z_face
                w = f_face * h_z / (0.5 * D_z)
                a_L = coeff_z * bernoulli_scalar(-w)
                a_R = -coeff_z * bernoulli_scalar(w)
                p_L = ix * (m_y * m_z) + iy * m_z + iz
                p_R = ix * (m_y * m_z) + iy * m_z + (iz + 1)

                rows[base] = p_L
                cols[base] = p_L
                data[base] = -a_L / h_z

                rows[base + 1] = p_L
                cols[base + 1] = p_R
                data[base + 1] = -a_R / h_z

                rows[base + 2] = p_R
                cols[base + 2] = p_L
                data[base + 2] = a_L / h_z

                rows[base + 3] = p_R
                cols[base + 3] = p_R
                data[base + 3] = a_R / h_z

    return rows, cols, data
