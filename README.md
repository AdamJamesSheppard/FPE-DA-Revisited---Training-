# Classical Fokker–Planck evolution

This historical implementation explores the Lorenz probability-density equation using a fitted Cartesian-grid flux and sparse implicit integration. The code is retained unchanged.

For a time-homogeneous Itô diffusion with drift $b$ and diffusion tensor $a=\Sigma\Sigma^T$, the probability density evolves according to

$$\partial_t p = -\nabla\cdot(bp) + \tfrac12\sum_{i,j}\partial_i\partial_j(a_{ij}p).$$

The direct classical approach is to discretise the forward operator $\mathcal A^*$ in space and propagate the resulting system $\dot p_h=A_h p_h$. For an autonomous discretisation, a sparse exponential action $e^{tA_h}p_h$ or an appropriate implicit time integrator can approximate the evolution without training a neural network. Conservative finite-volume fitted fluxes, positivity-preserving finite elements/discontinuous Galerkin methods, adaptive refinement and sparse preconditioned solvers are candidate approaches. The value of each depends on the physical domain, diffusion tensor, boundary conditions, discretisation and requested accuracy.

A direct method should be checked for mass conservation, nonnegativity, resolution and boundary sensitivity, statistical fidelity and computational cost. Normalisation alone does not establish shape accuracy. This note proposes a direction for investigation; no new experiment or solver qualification is claimed.

References: [Chang and Cooper (1970)](https://doi.org/10.1016/0021-9991(70)90001-X); [SciPy sparse exponential action](https://docs.scipy.org/doc/scipy/reference/generated/scipy.sparse.linalg.expm_multiply.html).

The other related research repositories contain the [historical Fokker–Planck work](https://github.com/AdamJamesSheppard/fokker-planck-based-data-assimilation) and the [more recent Lorenz solver and operator-learning evidence](https://github.com/AdamJamesSheppard/lorenz-training-set).

## Mathematical textbook introduction

[Read the mathematical introduction (PDF)](docs/Textbook-Introduction.pdf) · [LaTeX source](docs/Textbook-Introduction.tex).

The companion develops the mathematical foundations, worked examples, figures, implementation changes and limitations.
