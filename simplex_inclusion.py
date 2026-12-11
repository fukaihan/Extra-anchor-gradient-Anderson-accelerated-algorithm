"""Augmented double-simplex inclusion; import the supplied algorithms unchanged.

Run: python simplex_inclusion.py
Edit the constants below or use --help. Only --save-dir writes result files.
The shared stopping quantity and plotted ordinate are the tangent residual.
See README.md for the model, exact rho certificate and the Halpern adapter.
"""

import argparse
import csv
import json
from pathlib import Path
from time import perf_counter

import numpy as np

from geag import geag
from geag_aa import geag_aa
from composite_FEG import Composite_FEG
from inexact_Halpern import inexact_Halpern
from moving_anchor_FBFS import moving_anchor_FBFS


# ========================= Edit parameters here =========================
U_DIM = 50
V_DIM = 50
DIMENSIONS = (500, 1000, 3000, 5000, 8000, 10000)  # full dimension m+n+1
MATRIX_MODE = "structured"       # linear storage; "dense" reproduces the old generator
SEED = 20261210
H_MIN, H_MAX = 0.1, 1.0          # H is positive definite
B_MIN, B_MAX = 0.05, 0.5         # B is positive definite (PSD would also suffice)
K_NORM = 0.5                    # spectral norm of the bilinear coupling
DELTA = 0.01                    # exact signed comonotonicity constant rho=-delta
AUTO_ADJUST_DELTA = True        # shrink delta if the common condition fails
SUPPORT_FRACTION = 0.35         # planted solution has zeros on both simplexes
INACTIVE_SLACK = 0.1            # strict normal-cone slack outside its support
STEP_FRACTION = 0.6             # common theta=eta=STEP_FRACTION/L_F
MAXIT = 1000
TOL = 1e-8                     # absolute tangent residual tolerance
ALPHAS = np.r_[np.linspace(0.01, 1.0, 10), np.linspace(1.0, 2.0, 10)[1:]]
MEMORY = 3
ETA0 = 100.0
FBFS_MU, FBFS_R = 0.5, 10.0
METHODS = ("geag", "aa", "cai", "halpern", "moving_fbfs")
DISPLAY_NAMES = {"geag": "G-EAG", "aa": "G-EAG-AA", "cai": "Composite-FEG",
                 "halpern": "Inexact-Halpern", "moving_fbfs": "Moving-anchor FBFS"}
# =======================================================================


def project_simplex(q):
    """Euclidean projection onto {x >= 0: sum(x)=1}, using sorting."""
    q = np.asarray(q, dtype=float)
    if not np.all(np.isfinite(q)):
        return np.full_like(q, np.nan)
    # Shifting by a constant preserves the projection and avoids cancellation.
    shifted = q - np.max(q)
    ordered = np.sort(shifted)[::-1]
    sums = np.cumsum(ordered) - 1.0
    indices = np.arange(1, q.size + 1)
    active = ordered > sums / indices
    last = np.flatnonzero(active)[-1]
    return np.maximum(shifted - sums[last] / (last + 1), 0.0)


class AugmentedSimplexInclusion:
    r"""0 in F(z)+N_C(z), C=Delta_m x Delta_n x R.

    F(u,v,t)=(H u+K v+b+g*(t-g'u), -K'u+B v+c, t-g'u).
    H>0, B>0, g=sqrt(1+delta)*H d/sqrt(d'Hd), 1'd=0.
    The exact optimal global comonotonicity constant of F+N_C is -delta.
    """

    def __init__(self, u_dim=U_DIM, v_dim=V_DIM, seed=SEED,
                 h_min=H_MIN, h_max=H_MAX, b_min=B_MIN, b_max=B_MAX,
                 k_norm=K_NORM, delta=DELTA, step_fraction=STEP_FRACTION,
                 auto_adjust=AUTO_ADJUST_DELTA,
                 support_fraction=SUPPORT_FRACTION, slack=INACTIVE_SLACK,
                 matrix_mode=MATRIX_MODE):
        if any(not isinstance(n, (int, np.integer)) or n < 2
               for n in (u_dim, v_dim)):
            raise ValueError("Both simplex dimensions must be integers >= 2")
        numbers = (h_min, h_max, b_min, b_max, k_norm, delta,
                   step_fraction, support_fraction, slack)
        if not np.all(np.isfinite(numbers)):
            raise ValueError("Problem parameters must be finite")
        if not (0 < h_min <= h_max and 0 < b_min <= b_max):
            raise ValueError("Require 0 < h_min <= h_max and 0 < b_min <= b_max")
        if k_norm < 0 or delta <= 0 or slack <= 0:
            raise ValueError("Require k_norm >= 0, delta > 0 and slack > 0")
        if not (0 < step_fraction < 1 and 0 < support_fraction <= 1):
            raise ValueError("step_fraction and support_fraction are out of range")
        if matrix_mode not in ("structured", "dense"):
            raise ValueError("matrix_mode must be structured or dense")
        self.matrix_mode = matrix_mode
        self.u_dim, self.v_dim = int(u_dim), int(v_dim)
        self.dim, self.seed = self.u_dim + self.v_dim + 1, int(seed)
        self.requested_delta = float(delta)
        self.generation_parameters = dict(
            h_min=float(h_min), h_max=float(h_max), b_min=float(b_min),
            b_max=float(b_max), k_norm=float(k_norm),
            support_fraction=float(support_fraction), slack=float(slack),
            step_fraction=float(step_fraction), auto_adjust=bool(auto_adjust),
            matrix_mode=matrix_mode)
        rng = np.random.default_rng(self.seed)

        def spd(n, low, high):
            Q, _ = np.linalg.qr(rng.standard_normal((n, n)))
            return (Q * np.geomspace(low, high, n)) @ Q.T

        if matrix_mode == "dense":
            self.H = spd(self.u_dim, h_min, h_max)
            self.B = spd(self.v_dim, b_min, b_max)
            self.K = rng.standard_normal((self.u_dim, self.v_dim))
            self.K *= k_norm / np.linalg.norm(self.K, 2)
        else:
            # Diagonal H,B and a rectangular diagonal K retain the same model,
            # exact rho construction and genuine multivalued normal cones.
            self.H = rng.permutation(np.geomspace(h_min, h_max, self.u_dim))
            self.B = rng.permutation(np.geomspace(b_min, b_max, self.v_dim))
            self.K = rng.uniform(0.1, 1.0, min(self.u_dim, self.v_dim))
            self.K *= k_norm / self.K.max()
        self.d = np.zeros(self.u_dim)
        self.d[:2] = (1 / np.sqrt(2), -1 / np.sqrt(2))
        self.dHd = float(self.d @ self._H(self.d))

        # L depends on delta through g, so recompute it after any adjustment.
        for _ in range(30):
            self.delta = float(delta)
            self.rho = -self.delta
            self.kappa = np.sqrt(1 + self.delta)
            self.g = self.kappa * self._H(self.d) / np.sqrt(self.dHd)
            if matrix_mode == "dense":
                self.matrix = np.block([
                    [self.H - np.outer(self.g, self.g), self.K, self.g[:, None]],
                    [-self.K.T, self.B, np.zeros((self.v_dim, 1))],
                    [-self.g[None, :], np.zeros((1, self.v_dim)), np.ones((1, 1))],
                ])
                self.L_spectral = float(np.linalg.norm(self.matrix, 2))
            else:
                self.matrix = None
                # A coordinate permutation splits the linear map into one 5x5
                # block, 2x2 blocks, and any unmatched scalar coordinates.
                # Thus its exact spectral norm takes only O(m+n) work.
                self.L_spectral = self._structured_spectral_norm()
            self.L = float(np.nextafter(self.L_spectral * (1 + 1e-12), np.inf))
            self.theta = float(step_fraction / self.L)
            self.condition_margin = (1 - step_fraction ** 2
                - 2 * self.delta / self.theta * (1 + step_fraction) ** 2)
            if self.condition_margin > 1e-10:
                break
            if not auto_adjust:
                raise ValueError(
                    "G-EAG common parameter condition fails; reduce delta or "
                    "enable automatic adjustment")
            cap = step_fraction * (1 - step_fraction) / (
                2 * (1 + step_fraction) * self.L)
            delta = min(delta / 2, 0.8 * cap)
        else:
            raise ValueError("Could not obtain admissible delta")

        def planted_block(n):
            count = max(1, int(np.ceil(support_fraction * n)))
            support = rng.choice(n, size=count, replace=False)
            x = np.zeros(n)
            x[support] = rng.uniform(0.5, 1.5, count)
            x /= x.sum()
            s = rng.uniform(slack, 2 * slack, n)
            s[support] = 0
            return x, s

        u_star, s_u = planted_block(self.u_dim)
        v_star, s_v = planted_block(self.v_dim)
        self.b = -self._H(u_star) - self._K(v_star) + s_u
        self.c = self._KT(u_star) - self._B(v_star) + s_v
        self.offset = np.r_[self.b, self.c, 0.0]
        self.solution = np.r_[u_star, v_star, self.g @ u_star]
        self.solution_normal = -np.r_[s_u, s_v, 0.0]

    def _H(self, u):
        return self.H * u if self.matrix_mode == "structured" else self.H @ u

    def _B(self, v):
        return self.B * v if self.matrix_mode == "structured" else self.B @ v

    def _K(self, v):
        if self.matrix_mode == "dense":
            return self.K @ v
        out = np.zeros(self.u_dim)
        out[:self.K.size] = self.K * v[:self.K.size]
        return out

    def _KT(self, u):
        if self.matrix_mode == "dense":
            return self.K.T @ u
        out = np.zeros(self.v_dim)
        out[:self.K.size] = self.K * u[:self.K.size]
        return out

    def _structured_spectral_norm(self):
        g = self.g[:2]
        coupling = np.diag(self.K[:2])
        block = np.block([
            [np.diag(self.H[:2]) - np.outer(g, g), coupling, g[:, None]],
            [-coupling, np.diag(self.B[:2]), np.zeros((2, 1))],
            [-g[None, :], np.zeros((1, 2)), np.ones((1, 1))],
        ])
        p = self.K.size
        h, b, k = self.H[2:p], self.B[2:p], self.K[2:]
        aa, bb, ab = h * h + k * k, b * b + k * k, k * (h - b)
        norms = np.sqrt((aa + bb + np.sqrt((aa - bb) ** 2 + 4 * ab * ab)) / 2)
        return float(max(np.linalg.norm(block, 2), norms.max(initial=0),
                         self.H[p:].max(initial=0), self.B[p:].max(initial=0)))

    def linear_part(self, z):
        z = np.asarray(z, dtype=float)
        if self.matrix_mode == "dense":
            return self.matrix @ z
        u, v = z[:self.u_dim], z[self.u_dim:-1]
        r = z[-1] - self.g @ u
        return np.r_[self._H(u) + self._K(v) + self.g * r,
                     -self._KT(u) + self._B(v), r]

    def F(self, z):
        return self.linear_part(z) + self.offset

    def project(self, z):
        z = np.asarray(z, dtype=float)
        i, j = self.u_dim, self.u_dim + self.v_dim
        return np.r_[project_simplex(z[:i]), project_simplex(z[i:j]), z[j]]

    def resolvent(self, q, step):
        if not np.isfinite(step) or step <= 0:
            raise ValueError("Resolvent step must be positive and finite")
        # J_{step*N_C}=P_C for every positive step.
        return self.project(q)

    def initial_input(self):
        u = np.full(self.u_dim, 1 / self.u_dim)
        v = np.full(self.v_dim, 1 / self.v_dim)
        return np.r_[u, v, self.g @ u + 0.5]

    def natural_residual_sq(self, z, step=None):
        step = self.theta if step is None else step
        difference = (z - self.project(z - step * self.F(z))) / step
        return float(difference @ difference)

    def feasibility_error(self, z):
        return float(np.linalg.norm(z - self.project(z)))

    def graph_error(self, z, a):
        # a in N_C(z) iff P_C(z+a)=z; this also detects infeasible z.
        return float(np.linalg.norm(z - self.project(z + a))
                     / (1 + np.linalg.norm(a)))

    def tangent_residual_sq(self, z, active_tol=1e-12):
        """Exact cone formula with a floating point active-set tolerance.

        At finite infeasible points A(z) is empty: return +infinity. No
        projection of the recorded iterate is substituted. Nonfinite inputs
        return NaN. This quantity controls the shared stopping rule.
        """
        if not np.all(np.isfinite(z)):
            return np.nan
        if self.feasibility_error(z) > 1e-10:
            return np.inf
        force = -self.F(z)
        total = force[-1] ** 2
        for start, stop in ((0, self.u_dim), (self.u_dim, self.dim - 1)):
            x, q = z[start:stop], force[start:stop]
            free = x > active_tol
            if not np.any(free):
                return np.nan
            numerator, count = float(q[free].sum()), int(free.sum())
            for value in np.sort(q[~free])[::-1]:
                if value <= numerator / count:
                    break
                numerator, count = numerator + value, count + 1
            lagrange = numerator / count
            tangent = np.where(free, q - lagrange, np.maximum(q - lagrange, 0))
            total += float(tangent @ tangent)
        return float(total)

    def validate_certificates(self):
        """Check a known zero, resolvent graph pairs and an extremal graph pair."""
        z = self.solution
        zero_error = float(np.linalg.norm(self.F(z) + self.solution_normal))
        zero_graph = self.graph_error(z, self.solution_normal)
        if max(zero_error, zero_graph) > 1e-9:
            raise ArithmeticError("The planted solution certificate failed")

        # At one simplex vertex the difference of two normals is arbitrary.
        # This realizes <dw,dz>/||dw||^2=-delta for the FULL multivalued sum.
        tau = 0.25 / (self.u_dim * np.max(np.abs(self.d)))
        h = tau * self.d
        a = tau * np.sqrt(self.dHd)
        s = self.delta * a / self.kappa
        u0 = np.full(self.u_dim, 1 / self.u_dim) - h / 2
        v0 = np.eye(1, self.v_dim, 0).ravel()
        z0, z1 = np.r_[u0, v0, 0.0], np.r_[u0 + h, v0, s]
        normal_difference = self._KT(h)
        depth = max(0.0, np.max(normal_difference[1:] - normal_difference[0])) + 1
        n0 = np.r_[0.0, np.full(self.v_dim - 1, -depth)]
        n1 = n0 + normal_difference
        c0 = np.r_[np.zeros(self.u_dim), n0, 0.0]
        c1 = np.r_[np.zeros(self.u_dim), n1, 0.0]
        dw = self.linear_part(z1 - z0) + c1 - c0
        inner = float(dw @ (z1 - z0))
        ratio = inner / float(dw @ dw)
        witness_graph = max(self.graph_error(z0, c0), self.graph_error(z1, c1))
        if witness_graph > 1e-9 or inner >= 0 or not np.isclose(
                ratio, self.rho, rtol=1e-6, atol=1e-10):
            raise ArithmeticError("The exact negative-comonotonicity witness failed")
        q = self.initial_input() - self.theta * self.F(self.initial_input())
        projected = self.resolvent(q, self.theta)
        resolvent_error = self.graph_error(projected, (q - projected) / self.theta)
        if resolvent_error > 1e-9:
            raise ArithmeticError("The normal-cone resolvent certificate failed")
        return dict(solution_equation_error=zero_error,
                    solution_graph_error=zero_graph,
                    extremal_graph_ratio=ratio,
                    extremal_inner_product=inner,
                    extremal_graph_error=witness_graph,
                    resolvent_graph_error=resolvent_error)


class TangentResidualMonitor:
    """Adapt the legacy Recorder without changing any algorithm recurrence.

    Recorder, stopping rule and plots all use the actual tangent residual.
    Operator counts exclude all monitoring operations.

    inexact_Halpern calls A(x) ONLY to fill its unused diagnostic c, never to
    update x. Its legacy A hook returns zero, which is in N_C(P_C(x)); it is
    NOT asserted to be in N_C(x) at an infeasible outer iterate. Graph defects
    and feasibility are measured honestly, and c_final is marked diagnostic.
    """

    def __init__(self, problem):
        self.problem = problem
        self.dim, self.L, self.rho = problem.dim, problem.L, problem.rho
        self.F_calls = self.resolvent_calls = 0
        self.F_history, self.projection_history = [], []
        self.feasibility_history = []
        self.tangent_history = []

    def F(self, z):
        self.F_calls += 1
        return self.problem.F(z)

    def resolvent(self, q, step):
        self.resolvent_calls += 1
        return self.problem.resolvent(q, step)

    def A(self, z):
        """Legacy Halpern diagnostic placeholder; never a total-operator oracle."""
        return np.zeros_like(z)

    def tangent_residual_sq(self, z):
        self.F_history.append(self.F_calls)
        self.projection_history.append(self.resolvent_calls)
        self.feasibility_history.append(self.problem.feasibility_error(z))
        res_sq = self.problem.tangent_residual_sq(z)
        self.tangent_history.append(res_sq)
        return res_sq

    def graph_error(self, z, c):
        return self.problem.graph_error(z, c)


def run_experiment(problem=None, *, maxit=MAXIT, alphas=ALPHAS,
                   memory=MEMORY, eta0=ETA0, tol=TOL, methods=METHODS,
                   mu=FBFS_MU, r=FBFS_R):
    problem = AugmentedSimplexInclusion() if problem is None else problem
    if not isinstance(maxit, (int, np.integer)) or maxit < 1:
        raise ValueError("maxit must be a positive integer")
    if not np.isfinite(tol) or tol <= 0:
        raise ValueError("tol must be positive and finite")
    if not isinstance(memory, (int, np.integer)) or memory < 0:
        raise ValueError("memory must be a nonnegative integer")
    if not np.isfinite(eta0) or eta0 <= 0:
        raise ValueError("eta0 must be positive and finite")
    alphas = np.asarray(alphas, dtype=float)
    if alphas.ndim != 1 or not alphas.size or not np.all(np.isfinite(alphas)) or np.any(alphas <= 0):
        raise ValueError("alphas must be positive finite values")
    if not methods or len(set(methods)) != len(methods) or set(methods) - set(METHODS):
        raise ValueError("methods must be distinct names from METHODS")
    if not np.isfinite(mu) or not 0 < mu < 1 or not np.isfinite(r) or r < 1 / mu:
        raise ValueError("Moving FBFS requires 0 < mu < 1 and r >= 1/mu")
    theta = problem.theta
    if not (problem.condition_margin > 0 and 2 * problem.delta < theta < 1 / problem.L):
        raise ValueError("The common problem/step conditions fail")
    gamma = 0.5 * (1 - mu) * (theta - 2 * problem.delta)
    certificates = problem.validate_certificates()
    print(f"Augmented simplex inclusion: m={problem.u_dim}, n={problem.v_dim}, dim={problem.dim}")
    print(f"L_F={problem.L:.8g}, rho={problem.rho:.8g}, theta=eta={theta:.8g}")
    print(f"G-EAG condition margin={problem.condition_margin:.8g} (>0 required)")
    if problem.delta != problem.requested_delta:
        print(f"Adjusted delta: {problem.requested_delta:g} -> {problem.delta:.8g}")
    print(f"Exact-rho witness={certificates['extremal_graph_ratio']:.8g}; known zero verified")
    print(f"Moving FBFS: mu={mu:g}, r={r:g}, gamma={gamma:.8g}")
    print(f"Matrix mode: {problem.matrix_mode}; stopping/plots: actual tangent residual")
    print("F/projection counts exclude monitoring; seconds include monitoring.")
    if "halpern" in methods:
        print("Halpern: original inner/outer updates; diagnostic-only A hook; outer points may be infeasible.")
    print(f"{'Method':<22} {'alpha':>5} {'K':>5} {'r_tan':>11} {'dist(x,sol)':>12} "
          f"{'feas':>9} {'F calls':>9} {'proj':>9} {'AA acc':>7} {'sec':>8} status")

    runs = []
    for key in methods:
        for alpha in (alphas if key in ("geag", "aa") else (None,)):
            monitor = TangentResidualMonitor(problem)
            init = problem.initial_input()
            start = perf_counter()
            options = dict(maxit=maxit, tol=tol)
            if key in ("geag", "aa"):
                eps_f = lambda k, a=float(alpha): a / (theta * (k + 1))
                if key == "aa":
                    options.update(m=memory, eta0=eta0)
                result = {"geag": geag, "aa": geag_aa}[key](
                    init, monitor, eps_f, theta, **options)
            elif key == "cai":
                result = Composite_FEG(init, monitor, theta, rho=problem.rho, **options)
            elif key == "halpern":
                result = inexact_Halpern(init, monitor, theta, rho=problem.rho, **options)
            elif key == "moving_fbfs":
                result = moving_anchor_FBFS(init, monitor, theta, rho=problem.rho,
                                           mu=mu, r=r, gamma=gamma, **options)
            seconds = perf_counter() - start
            residual = np.r_[np.sqrt(result.initial_residual_sq), result.residual]
            k = len(result.iterations)
            if len(monitor.F_history) != k + 1:
                raise ArithmeticError("Recorded residual/cost histories are misaligned")
            distance = float(np.linalg.norm(result.x_final - problem.solution))
            feasibility = problem.feasibility_error(result.x_final)
            tangent = np.sqrt(problem.tangent_residual_sq(result.x_final))
            if result.status == "nonfinite" and np.all(np.isfinite(result.x_final)) and feasibility > 1e-10:
                result.status = "infeasible_tangent"
            result.diagnostics.update(
                stopping_metric="tangent_residual", monitoring_step=theta,
                measured_F_calls=monitor.F_calls,
                measured_resolvent_calls=monitor.resolvent_calls,
                final_feasibility=feasibility, final_tangent_residual=float(tangent),
                final_natural_residual=float(np.sqrt(problem.natural_residual_sq(result.x_final))),
                c_final_role="diagnostic placeholder" if key == "halpern" else "normal-cone graph element")
            run = dict(key=key, name=DISPLAY_NAMES[key],
                       alpha=None if alpha is None else float(alpha),
                       result=result, seconds=seconds, residual=residual,
                       F_counts=np.asarray(monitor.F_history),
                       projection_counts=np.asarray(monitor.projection_history),
                       feasibility=np.asarray(monitor.feasibility_history),
                       tangent_residual=np.sqrt(np.asarray(monitor.tangent_history)),
                       distance=distance)
            runs.append(run)
            alpha_text = "-" if alpha is None else f"{alpha:g}"
            accepted = str(int(result.accepted.sum())) if key == "aa" else "-"
            print(f"{run['name']:<22} {alpha_text:>5} {k:>5} {residual[-1]:>11.3e} "
                  f"{distance:>12.3e} {feasibility:>9.1e} {monitor.F_calls:>9} "
                  f"{monitor.resolvent_calls:>9} {accepted:>7} {seconds:>8.3f} {result.status}", flush=True)
    config = dict(u_dim=problem.u_dim, v_dim=problem.v_dim, dim=problem.dim, dimension=problem.dim,
                  seed=problem.seed, L_F=problem.L, rho=problem.rho, theta=theta,
                  requested_delta=problem.requested_delta, actual_delta=problem.delta,
                  condition_margin=problem.condition_margin, maxit=int(maxit), tol=tol,
                  alphas=alphas.tolist(), memory=int(memory), eta0=eta0,
                  moving_fbfs=dict(mu=mu, r=r, gamma=gamma),
                  problem_parameters=problem.generation_parameters,
                  stopping_metric="tangent residual", certificates=certificates)
    return runs, config


def run_dimension_experiments(dimensions=DIMENSIONS, *, problem_options=None, **run_options):
    """Full dimension N=m+n+1; use balanced simplex blocks for every panel."""
    dimensions = tuple(dimensions)
    if not 1 <= len(dimensions) <= 6:
        raise ValueError("Provide one to six full dimensions for the 2-by-3 figure")
    if any(not isinstance(n, (int, np.integer)) or n < 5 for n in dimensions):
        raise ValueError("Each full dimension must be an integer >= 5")
    experiments = []
    for index, dimension in enumerate(dimensions, 1):
        print(f"\nRunning full dimension N={dimension} ({index}/{len(dimensions)})", flush=True)
        u_dim = (int(dimension) - 1) // 2
        v_dim = int(dimension) - 1 - u_dim
        problem = AugmentedSimplexInclusion(u_dim, v_dim, **(problem_options or {}))
        experiments.append(run_experiment(problem, **run_options))
    return experiments


def make_figure(runs, config=None):
    """Match linear_inclusion: six log-log panels, shared legend and alpha bar.

    Also accept make_figure(runs, config) for one problem in the first panel.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogFormatterMathtext, LogLocator

    experiments = [(runs, config)] if config is not None else list(runs)
    if not 1 <= len(experiments) <= 6:
        raise ValueError("The 2-by-3 figure requires one to six experiments")
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 12})
    alphas = np.concatenate([np.asarray(cfg["alphas"]) for _, cfg in experiments])
    low, high = float(alphas.min()), float(alphas.max())
    norm = Normalize(low, high if high > low else low + 1)
    cmap = LinearSegmentedColormap.from_list("alpha", [(1, .90, 0), (1, .47, 0), (.85, 0, 0)])
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.065, right=.805, bottom=.205, top=.94,
                        wspace=.16, hspace=.24)
    values_seen = []
    maxit = max(2, max(cfg["maxit"] for _, cfg in experiments))
    for panel, (panel_runs, panel_config) in enumerate(experiments):
        ax = axes.flat[panel]
        for key in METHODS:
            for run in panel_runs:
                if run["key"] != key:
                    continue
                result, alpha = run["result"], run["alpha"]
                # Actual residuals at x_1,...,x_K. k=0 is kept in CSV, but
                # omitted on this logarithmic horizontal axis.
                values = result.residual
                valid = np.isfinite(values) & (values >= 0)
                yy = np.maximum(values[valid], 1e-18)
                values_seen.extend(yy.tolist())
                color = {"cai": "black", "halpern": "#2166ac", "moving_fbfs": "#1b9e77"}.get(key)
                if color is None:
                    color = cmap(norm(alpha))
                style = {"geag": (0, (1, 2)), "aa": "-", "cai": "-",
                         "halpern": "-.", "moving_fbfs": "--"}[key]
                width = 2.2 if key in ("cai", "halpern", "moving_fbfs") else 1.7
                ax.loglog(result.iterations[valid], yy, color=color, ls=style,
                          lw=width, alpha=1 if alpha is None else .8)
        kk = np.geomspace(1, max(2, panel_config["maxit"]), 200)
        ax.loglog(kk, 1 / kk, "--", color=".55", lw=1, zorder=0)
        ax.loglog(kk, 1 / kk ** 2, ":", color=".55", lw=1, zorder=0)
        ax.set_title(rf"$N={panel_config['dim']}$", fontsize=16, pad=8)
        ax.tick_params(which="both", direction="in", labelsize=11)
        if panel + 3 >= len(experiments):
            ax.set_xlabel(r"Iteration number $(k)$", fontsize=13)
            ax.tick_params(axis="x", labelbottom=True)
        if panel % 3 == 0:
            ax.set_ylabel(r"Tangent residual $r_{\mathrm{tan}}(x_k)$", fontsize=13)
    for ax in axes.flat[len(experiments):]:
        ax.set_visible(False)
    axes[0, 0].set_xlim(1, maxit)
    if values_seen:
        axes[0, 0].set_ylim(min(min(values_seen), 1 / maxit ** 2) * .5,
                              max(max(values_seen), 1) * 2)
    axes[0, 0].yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    axes[0, 0].yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ticks = sorted({1, *[10 ** p for p in range(int(np.log10(maxit)) + 1)], maxit})
    axes[0, 0].set_xticks(ticks)
    axes[0, 0].xaxis.set_major_formatter(LogFormatterMathtext(base=10))
    color = cmap(norm(1))
    available = {run["key"] for panel_runs, _ in experiments for run in panel_runs}
    handles = []
    for key in ("aa", "geag", "cai", "halpern", "moving_fbfs"):
        if key in available:
            handles.append(Line2D([0], [0],
                color=color if key in ("aa", "geag") else
                      {"cai": "black", "halpern": "#2166ac", "moving_fbfs": "#1b9e77"}[key],
                ls={"aa": "-", "geag": (0, (1, 2)), "cai": "-",
                    "halpern": "-.", "moving_fbfs": "--"}[key],
                lw=2.2, label=DISPLAY_NAMES[key]))
    handles.extend([Line2D([0], [0], color=".55", ls="--", lw=1, label=r"$k^{-1}$ reference"),
                    Line2D([0], [0], color=".55", ls=":", lw=1, label=r"$k^{-2}$ reference")])
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.82, .575),
               fontsize=11.5, handlelength=2.8, borderaxespad=0)
    cax = fig.add_axes([.16, .083, .55, .018])
    sm = ScalarMappable(cmap=cmap, norm=norm)
    sm.set_array([])
    colorbar = fig.colorbar(sm, cax=cax, orientation="horizontal")
    cb_ticks = [low] if low == high else np.linspace(low, high, 7)
    colorbar.set_ticks(cb_ticks)
    colorbar.set_ticklabels([f"{a:.2f}" for a in cb_ticks])
    colorbar.ax.tick_params(labelsize=11)
    colorbar.set_label(r"Different choices of $\alpha$", fontsize=13, labelpad=6)
    return fig


def save_results(directory, experiments, figure):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    configs = [config for _, config in experiments]
    (directory / "config.json").write_text(json.dumps(configs, indent=2), encoding="utf-8")
    fields = ("dimension", "u_dim", "v_dim", "method", "alpha", "iterations", "tangent_residual", "natural_residual",
              "distance_to_solution", "feasibility", "F_calls", "projections",
              "AA_accepted", "seconds", "status")
    with (directory / "summary.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for runs, config in experiments:
            for run in runs:
                result = run["result"]
                writer.writerow(dict(dimension=config["dim"], u_dim=config["u_dim"], v_dim=config["v_dim"],
                    method=run["name"], alpha=run["alpha"], iterations=len(result.iterations),
                    tangent_residual=run["residual"][-1],
                    natural_residual=result.diagnostics["final_natural_residual"],
                    distance_to_solution=run["distance"], feasibility=run["feasibility"][-1],
                    F_calls=run["F_counts"][-1], projections=run["projection_counts"][-1],
                    AA_accepted=int(result.accepted.sum()) if run["key"] == "aa" else "",
                    seconds=run["seconds"], status=result.status))
    with (directory / "histories.csv").open("w", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("dimension", "method", "alpha", "k", "tangent_residual",
                         "feasibility", "F_calls", "projections"))
        for runs, config in experiments:
            for run in runs:
                for k in range(len(run["residual"])):
                    writer.writerow((config["dim"], run["name"], run["alpha"], k, run["residual"][k],
                        run["feasibility"][k], run["F_counts"][k], run["projection_counts"][k]))
    figure.savefig(directory / "comparison.png", dpi=180)
    print(f"Saved results to {directory.resolve()}")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dimensions", type=int, nargs="+", default=None,
                        help="One to six full dimensions N=m+n+1; default: DIMENSIONS")
    parser.add_argument("--u-dim", type=int, default=None, help="Optional single-problem run")
    parser.add_argument("--v-dim", type=int, default=None, help="Optional single-problem run")
    parser.add_argument("--matrix-mode", choices=("structured", "dense"), default=MATRIX_MODE)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--h-min", type=float, default=H_MIN)
    parser.add_argument("--h-max", type=float, default=H_MAX)
    parser.add_argument("--b-min", type=float, default=B_MIN)
    parser.add_argument("--b-max", type=float, default=B_MAX)
    parser.add_argument("--k-norm", type=float, default=K_NORM)
    parser.add_argument("--delta", type=float, default=DELTA)
    parser.add_argument("--strict-delta", action="store_true", default=not AUTO_ADJUST_DELTA,
                        help="Fail instead of shrinking an inadmissible delta")
    parser.add_argument("--support-fraction", type=float, default=SUPPORT_FRACTION)
    parser.add_argument("--slack", type=float, default=INACTIVE_SLACK)
    parser.add_argument("--step-fraction", type=float, default=STEP_FRACTION)
    parser.add_argument("--maxit", type=int, default=MAXIT)
    parser.add_argument("--tol", type=float, default=TOL)
    parser.add_argument("--alphas", type=float, nargs="+", default=ALPHAS)
    parser.add_argument("--memory", type=int, default=MEMORY)
    parser.add_argument("--eta0", type=float, default=ETA0)
    parser.add_argument("--methods", choices=METHODS, nargs="+", default=METHODS)
    parser.add_argument("--save-dir", default=None, help="Opt-in PNG/CSV/JSON output directory")
    parser.add_argument("--no-show", action="store_true")
    args = parser.parse_args(argv)
    single = args.u_dim is not None or args.v_dim is not None
    if single and args.dimensions is not None:
        parser.error("Use --dimensions or --u-dim/--v-dim, not both")
    problem_options = dict(seed=args.seed, h_min=args.h_min, h_max=args.h_max,
        b_min=args.b_min, b_max=args.b_max, k_norm=args.k_norm,
        delta=args.delta, step_fraction=args.step_fraction,
        auto_adjust=not args.strict_delta, support_fraction=args.support_fraction,
        slack=args.slack, matrix_mode=args.matrix_mode)
    run_options = dict(maxit=args.maxit, alphas=args.alphas, memory=args.memory,
                       eta0=args.eta0, tol=args.tol, methods=args.methods)
    if single:
        problem = AugmentedSimplexInclusion(
            U_DIM if args.u_dim is None else args.u_dim,
            V_DIM if args.v_dim is None else args.v_dim, **problem_options)
        experiments = [run_experiment(problem, **run_options)]
    else:
        dimensions = DIMENSIONS if args.dimensions is None else args.dimensions
        experiments = run_dimension_experiments(dimensions,
            problem_options=problem_options, **run_options)
    if not args.no_show or args.save_dir:
        import matplotlib.pyplot as plt
        fig = make_figure(experiments)
        if args.save_dir:
            save_results(args.save_dir, experiments, fig)
        if not args.no_show:
            plt.show()
        else:
            plt.close(fig)
    return experiments


if __name__ == "__main__":
    main()
