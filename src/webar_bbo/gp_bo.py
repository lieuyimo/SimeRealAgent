"""Pure-stdlib RBF Gaussian Process, stable Cholesky solver, Expected Improvement, and LHS sampling."""

from __future__ import annotations

import math
import random

from webar_bbo.protocol import PARAM_BOUNDS, PARAM_NAMES


_INV_SQRT_2PI = 1.0 / math.sqrt(2.0 * math.pi)
_SQRT_2 = math.sqrt(2.0)


def norm_pdf(z: float) -> float:
    return _INV_SQRT_2PI * math.exp(-0.5 * z * z)


def norm_cdf(z: float) -> float:
    return 0.5 * (1.0 + math.erf(z / _SQRT_2))


def expected_improvement(mean: float, std: float, best_y: float, xi: float = 0.01) -> float:
    if std <= 1e-9:
        return max(0.0, mean - best_y - xi)
    imp = mean - best_y - xi
    z = imp / std
    return max(0.0, imp * norm_cdf(z) + std * norm_pdf(z))


def cholesky_decompose(mat: list[list[float]]) -> list[list[float]]:
    """Lower-triangular Cholesky factorization with escalating diagonal jitter fallback."""
    n = len(mat)
    for jitter in (0.0, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2):
        lower = [[0.0] * n for _ in range(n)]
        ok = True
        for i in range(n):
            for j in range(i + 1):
                s = mat[i][j] + (jitter if i == j else 0.0)
                for k in range(j):
                    s -= lower[i][k] * lower[j][k]
                if i == j:
                    if s <= 1e-12:
                        ok = False
                        break
                    lower[i][j] = math.sqrt(s)
                else:
                    lower[i][j] = s / lower[j][j]
            if not ok:
                break
        if ok:
            return lower
    raise ValueError("Matrix is not positive definite even after diagonal jitter")


def cholesky_solve(lower: list[list[float]], rhs: list[float]) -> list[float]:
    """Solve (L L^T) x = rhs via forward and backward substitution."""
    n = len(rhs)
    y = [0.0] * n
    for i in range(n):
        s = rhs[i]
        for k in range(i):
            s -= lower[i][k] * y[k]
        y[i] = s / lower[i][i]

    x = [0.0] * n
    for i in range(n - 1, -1, -1):
        s = y[i]
        for k in range(i + 1, n):
            s -= lower[k][i] * x[k]
        x[i] = s / lower[i][i]
    return x


def _cholesky_solve_vec(lower: list[list[float]], rhs: list[float]) -> list[float]:
    """Forward solve L v = rhs for predictive variance."""
    n = len(rhs)
    v = [0.0] * n
    for i in range(n):
        s = rhs[i]
        for k in range(i):
            s -= lower[i][k] * v[k]
        v[i] = s / lower[i][i]
    return v


class GaussianProcessRBF:
    """Isotropic RBF Gaussian Process over normalized [0, 1]^d vectors."""

    def __init__(self, lengthscale: float = 0.35, noise_var: float = 1e-3, signal_var: float = 1.0) -> None:
        self.lengthscale = lengthscale
        self.noise_var = noise_var
        self.signal_var = signal_var
        self._X: list[list[float]] = []
        self._y_mean: float = 0.0
        self._y_std: float = 1.0
        self._L: list[list[float]] = []
        self._alpha: list[float] = []

    def _kernel(self, a: list[float], b: list[float]) -> float:
        sq = sum((x - y) ** 2 for x, y in zip(a, b))
        return self.signal_var * math.exp(-0.5 * sq / (self.lengthscale * self.lengthscale))

    def fit(self, X: list[list[float]], y: list[float]) -> None:
        self._X = [list(pt) for pt in X]
        if not X:
            return
        n = len(y)
        self._y_mean = sum(y) / n
        var = sum((v - self._y_mean) ** 2 for v in y) / max(1, n)
        self._y_std = math.sqrt(var) if var > 1e-8 else 1.0
        y_norm = [(v - self._y_mean) / self._y_std for v in y]

        k_mat = [[0.0] * n for _ in range(n)]
        for i in range(n):
            for j in range(i + 1):
                val = self._kernel(self._X[i], self._X[j])
                if i == j:
                    val += self.noise_var
                k_mat[i][j] = val
                k_mat[j][i] = val

        self._L = cholesky_decompose(k_mat)
        self._alpha = cholesky_solve(self._L, y_norm)

    def predict(self, x: list[float]) -> tuple[float, float]:
        if not self._X:
            return 0.0, math.sqrt(self.signal_var)
        k_star = [self._kernel(xi, x) for xi in self._X]
        mean_norm = sum(k * a for k, a in zip(k_star, self._alpha))
        v = _cholesky_solve_vec(self._L, k_star)
        var_norm = max(1e-6, self.signal_var - sum(vi * vi for vi in v))
        return self._y_mean + self._y_std * mean_norm, self._y_std * math.sqrt(var_norm)


def _bounds_dict_to_unit(bounds: dict[str, tuple[float, float]] | None) -> list[tuple[float, float]]:
    if bounds is None:
        return [(0.0, 1.0)] * len(PARAM_NAMES)
    out: list[tuple[float, float]] = []
    for pname in PARAM_NAMES:
        g_lo, g_hi = PARAM_BOUNDS[pname]
        b_lo, b_hi = bounds.get(pname, (g_lo, g_hi))
        u_lo = max(0.0, min(1.0, (b_lo - g_lo) / (g_hi - g_lo)))
        u_hi = max(u_lo + 1e-4, min(1.0, (b_hi - g_lo) / (g_hi - g_lo)))
        out.append((u_lo, min(1.0, u_hi)))
    return out


def sample_candidates(
    n: int,
    dim: int,
    rng: random.Random,
    bounds_dict: dict[str, tuple[float, float]] | None = None,
    local_centers: list[list[float]] | None = None,
    subspace_indices: list[int] | None = None,
) -> list[list[float]]:
    """Generate stratified LHS candidates plus local subspace-focused perturbations."""
    unit_bounds = _bounds_dict_to_unit(bounds_dict)
    n_global = n if not local_centers else max(1, n // 2)
    n_local = n - n_global

    # Stratified Latin-Hypercube global pool
    perms = [list(range(n_global)) for _ in range(dim)]
    for p in perms:
        rng.shuffle(p)
    cands: list[list[float]] = []
    for i in range(n_global):
        pt: list[float] = []
        for d in range(dim):
            u_lo, u_hi = unit_bounds[d]
            strata = (perms[d][i] + rng.random()) / n_global
            pt.append(u_lo + strata * (u_hi - u_lo))
        cands.append(pt)

    # Local trust-region / stage-subspace focused samples around centers
    if local_centers and n_local > 0:
        active_dims = set(subspace_indices) if subspace_indices else set(range(dim))
        for i in range(n_local):
            center = local_centers[i % len(local_centers)]
            pt = []
            for d in range(dim):
                u_lo, u_hi = unit_bounds[d]
                radius = 0.16 if d in active_dims else 0.05
                val = center[d] + rng.gauss(0.0, radius)
                pt.append(max(u_lo, min(u_hi, val)))
            cands.append(pt)

    return cands
