from __future__ import annotations

try:
    import matplotlib

    matplotlib.use("Agg")

    import matplotlib.animation as animation
    import matplotlib.colors as mcolors
    import matplotlib.gridspec as gridspec
    import matplotlib.pyplot as plt

    MATPLOTLIB_AVAILABLE = True
except ImportError:
    matplotlib = None
    animation = None
    mcolors = None
    gridspec = None
    plt = None
    MATPLOTLIB_AVAILABLE = False

try:
    import cupy as cp
    import cupyx.scipy.sparse as cpsp
    import cupyx.scipy.sparse.linalg as cpsplin

    CUPY_AVAILABLE = True
except ImportError:
    cp = None
    cpsp = None
    cpsplin = None
    CUPY_AVAILABLE = False

__all__ = [
    "MATPLOTLIB_AVAILABLE",
    "CUPY_AVAILABLE",
    "animation",
    "cp",
    "cpsp",
    "cpsplin",
    "gridspec",
    "mcolors",
    "plt",
]
