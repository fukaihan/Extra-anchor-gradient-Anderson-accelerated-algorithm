import argparse
from time import perf_counter
import numpy as np
from common import initialize
from geag import geag
from geag_aa import geag_aa
from composite_FEG import Composite_FEG
from inexact_Halpern import inexact_Halpern
from moving_anchor_FBFS import moving_anchor_FBFS


# ========================== Edit parameters here ==========================
BLOCKS = 5000                         
DIMENSIONS = (500, 1000, 3000, 5000, 8000, 10000)  # full dimension n = 2*blocks
A_MIN = 7.0
A_MAX = 20.0
MAXIT = 1000
STEP_FRACTION = 0.9                  # theta=eta=STEP_FRACTION/L_F
m = 3                      
ETA0 = 100.0                        
ALPHAS = np.r_[np.linspace(0.01, 1.0, 10), np.linspace(1.0, 2.0, 10)[1:]]
GEAG_ANCHOR = None                  # anchor of G-EAG
MOVING_FBFS_MU = 0.5
MOVING_FBFS_R = 10.0
MOVING_FBFS_GAMMA = 0.1
TOL = 1e-8                          
# ========================================================================

class SkewLinearInclusion:
    """z=(x,y), F(z)=-z, A(z)=(D y,-D x), a_i in [a_min,a_max]."""

    def __init__(self, blocks=50, a_min=2.0, a_max=10.0):
        self.blocks = int(blocks)
        self.dim = 2 * self.blocks
        self.a = np.linspace(a_min, a_max, self.blocks)
        self.L = 1.0                       # Lipschitz constant of F
        self.rho = -1.0 / (1.0 + self.a[0] ** 2)
        self.solution = np.zeros(self.dim)

    def F(self, z):
        return -np.asarray(z)

    def A(self, z):
        x, y = np.asarray(z)[:self.blocks], np.asarray(z)[self.blocks:]
        return np.concatenate((self.a * y, -self.a * x))

    def resolvent(self, q, step):
        
        if step <= 0:
            raise ValueError("The resolvent step must remain positive")
            
        p, r = np.asarray(q)[:self.blocks], np.asarray(q)[self.blocks:]
        ta = step * self.a
        den = 1.0 + ta ** 2
        
        return np.concatenate(((p - ta * r) / den, (r + ta * p) / den))

    def tangent_residual_sq(self, z):
        residual = self.F(z) + self.A(z)
        return float(residual @ residual)

    def graph_error(self, x, c):
        ax = self.A(x)
        return float(np.linalg.norm(c - ax) / (1.0 + np.linalg.norm(ax)))

    def initial_input(self):
        return np.ones(self.dim) / np.sqrt(self.dim)


def print_header(M, theta, maxit, alphas, memory, eta0, tol):
    init = M.initial_input()
    x0, _, _ = initialize(init, M, theta)
    print("\nLinear inclusion: F(z)=-z, A(x,y)=(D*y,-D*x)")
    print(f"dimension={M.dim}, a in [{M.a[0]:g}, {M.a[-1]:g}]")
    print(f"L_F={M.L:g}, rho={M.rho:g}, theta=eta={theta:g}")
    print(f"maxit={maxit}, m={memory}, eta0={eta0:g}")
    print("alpha values:", np.array2string(alphas, precision=4, max_line_width=110))
    margin = 1-theta**2*M.L**2 + 2*M.rho/theta*(1+theta*M.L)**2
    print(f"PDF parameter-condition margin = {margin:.8g} (requires > 0)")
    if margin <= 0:
        print("These parameters fail the condition")
    print("\n{:<19} {:>6} {:>6} {:>12} {:>12} {:>12} {:>8}  {}".format(
        "Algorithm", "alpha", "K", "r_tan(x_K)", "||x_K||", "AA acc/K", "sec", "status"))


def print_run(run):
    r, alpha, key = run["result"], run["alpha"], run["key"]
    name = {"geag": "G-EAG", "aa": "G-EAG-AA", "cai": "Cai AS (2022)",
            "moving_fbfs": "Moving-anchor FBFS",
            "halpern": "Inexact-Halpern"}[key]
    alpha_text = "-" if alpha is None else f"{alpha:g}"
    accepted = f"{int(r.accepted.sum())}/{len(r.iterations)}" if key == "aa" else "-"
    print(f"{name:<19} {alpha_text:>6} {len(r.iterations):>6d} "
          f"{r.residual[-1]:>12.4e} {np.linalg.norm(r.x_final):>12.4e} "
          f"{accepted:>12} {run['seconds']:>8.3f}  {r.status}", flush=True)


def run_experiment(blocks=BLOCKS, maxit=MAXIT, step_fraction=STEP_FRACTION,
                   eta0=ETA0, memory=m, alphas=None, tol=TOL,
                   a_min=A_MIN, a_max=A_MAX):

    M = SkewLinearInclusion(blocks, a_min, a_max)
    alphas = np.asarray(ALPHAS if alphas is None else alphas, dtype=float)
    if alphas.ndim != 1 or len(alphas) == 0 or np.any(alphas <= 0) or not np.all(np.isfinite(alphas)):
        raise ValueError("alphas must be positive finite values")
    if not 0 < step_fraction < 1:
        raise ValueError("Require 0 < step_fraction < 1")
        
    init, theta = M.initial_input(), step_fraction/M.L
    print_header(M, theta, maxit, alphas, memory, eta0, tol)
    runs = []

    start = perf_counter()
    result = Composite_FEG(
        init, M, eta=theta, maxit=maxit, rho=M.rho, tol=tol
    )
    run = {"key": "cai", "alpha": None, "result": result,
           "seconds": perf_counter()-start}
    runs.append(run)
    print_run(run)

    start = perf_counter()
    result = inexact_Halpern(
        init, M, eta=theta, maxit=maxit, rho=M.rho, tol=tol
    )
    run = {"key": "halpern", "alpha": None, "result": result,
           "seconds": perf_counter()-start}
    runs.append(run)
    print_run(run)

    start = perf_counter()
    result = moving_anchor_FBFS(
        init, M, eta=theta, maxit=maxit, rho=M.rho,
        mu=MOVING_FBFS_MU, r=MOVING_FBFS_R, gamma=MOVING_FBFS_GAMMA, tol=tol
    )
    run = {"key": "moving_fbfs", "alpha": None, "result": result,
           "seconds": perf_counter()-start}
    runs.append(run)
    print_run(run)

    for alpha in alphas:
        eps_f = lambda k, alpha=float(alpha): alpha/(theta*(k+1))
        for key, algorithm in [("geag", geag), ("aa", geag_aa)]:
            options = dict(tol=tol)
            if key == "geag":
                options.update(anchor=GEAG_ANCHOR)
            if key == "aa":
                options.update(m=memory, eta0=eta0)
            start = perf_counter()
            result = algorithm(init, M, eps_f, theta, maxit, **options)
            run = {"key": key, "alpha": float(alpha), "result": result,
                   "seconds": perf_counter()-start}
            runs.append(run)
            print_run(run)

    print("\nStatus counts:")
    for key in ["geag", "aa", "cai", "halpern", "moving_fbfs"]:
        subset = [r["result"] for r in runs if r["key"] == key]
        statuses = {s: sum(r.status == s for r in subset)
                    for s in sorted({r.status for r in subset})}
        print(f"  {subset[0].method}: {statuses}")
    print("Results are kept in memory and printed above. No result files are written.", flush=True)
    config = dict(dimension=M.dim, maxit=maxit, theta=theta, alphas=alphas,
                  memory=memory, eta0=eta0, a_min=a_min, a_max=a_max,
                  condition_margin=1-theta**2*M.L**2+2*M.rho/theta*(1+theta*M.L)**2)
    return runs, config


def run_dimension_experiments(dimensions=DIMENSIONS, **options):
    """Run each full dimension independently using the existing experiment."""
    dimensions = tuple(dimensions)
    if not 1 <= len(dimensions) <= 6:
        raise ValueError("Provide between one and six dimensions for the 2-by-3 figure")
    if any(not isinstance(n, (int, np.integer)) or n <= 0 or n % 2
           for n in dimensions):
        raise ValueError("Each full dimension n must be a positive even integer")
    experiments = []
    for index, dimension in enumerate(dimensions, start=1):
        print(f"\nRunning dimension n={dimension} ({index}/{len(dimensions)})", flush=True)
        runs, config = run_experiment(blocks=dimension // 2, **options)
        experiments.append((runs, config))
    return experiments


def make_figure(runs, config=None):
    """2-by-3 panels with one legend and one alpha colorbar; never saves files.

    Pass the list returned by run_dimension_experiments. The existing
    make_figure(runs, config) call is also accepted and fills one panel.
    """
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap, Normalize
    from matplotlib.cm import ScalarMappable
    from matplotlib.lines import Line2D
    from matplotlib.ticker import LogFormatterMathtext, LogLocator

    experiments = [(runs, config)] if config is not None else list(runs)
    if not 1 <= len(experiments) <= 6:
        raise ValueError("The 2-by-3 figure requires between one and six experiments")
    plt.rcParams.update({"font.family": "serif", "mathtext.fontset": "cm", "font.size": 12})
    alphas = np.concatenate([np.asarray(cfg["alphas"]) for _, cfg in experiments])
    low, high = float(alphas.min()), float(alphas.max())
    norm = Normalize(low, high if high > low else low+1)
    cmap = LinearSegmentedColormap.from_list("alpha", [(1,.90,0), (1,.47,0), (.85,0,0)])
    fig, axes = plt.subplots(2, 3, figsize=(17.2, 9.4), sharex=True, sharey=True)
    fig.subplots_adjust(left=.065, right=.805, bottom=.205, top=.94,
                        wspace=.16, hspace=.24)

    values_seen = []
    maxit = max(2, max(cfg["maxit"] for _, cfg in experiments))
    for panel, (panel_runs, panel_config) in enumerate(experiments):
        ax = axes.flat[panel]
        for key in ["geag", "aa", "cai", "halpern", "moving_fbfs"]:
            for run in panel_runs:
                if run["key"] != key:
                    continue
                result, alpha = run["result"], run["alpha"]
                values = result.residual
                valid = np.isfinite(values) & (values > 0)
                values_seen.extend(values[valid].tolist())
                if key == "halpern":
                    ax.loglog(result.iterations[valid], values[valid],
                              color="#2166ac", ls="-.", lw=2.2)
                    continue
                if key == "moving_fbfs":
                    ax.loglog(result.iterations[valid], values[valid],
                              color="#1b9e77", ls="--", lw=2.2)
                    continue
                color = "black" if key == "cai" else cmap(norm(alpha))
                style = {"geag": (0,(1,2)), "aa": "-", "cai": "-"}[key]
                width = 2.2 if key == "cai" else (1.9 if np.isclose(alpha,1) else 1.7)
                ax.loglog(result.iterations[valid], values[valid], color=color, ls=style,
                          lw=width, alpha=1 if key == "cai" else .8)
        kk = np.geomspace(1, max(2, panel_config["maxit"]), 200)
        ax.loglog(kk, 1/kk, "--", color=".65", lw=.9, zorder=0)
        ax.loglog(kk, 1/kk**2, "--", color=".65", lw=.9, zorder=0)
        ax.set_title(rf"$n={panel_config['dimension']}$", fontsize=16, pad=8)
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
        axes[0, 0].set_ylim(min(values_seen)*.5, max(max(values_seen),1)*2)
    axes[0, 0].yaxis.set_major_locator(LogLocator(base=10, numticks=7))
    axes[0, 0].yaxis.set_major_formatter(LogFormatterMathtext(base=10))
    ticks = sorted({1, *[10**p for p in range(int(np.log10(maxit))+1)], maxit})
    axes[0, 0].set_xticks(ticks)
    axes[0, 0].xaxis.set_major_formatter(LogFormatterMathtext(base=10))

    color = cmap(norm(1))
    handles = [Line2D([0],[0],color=color,lw=2,label="G-EAG-AA"),
               Line2D([0],[0],color=color,ls=(0,(1,2)),lw=2,label="G-EAG"),
               Line2D([0],[0],color="black",lw=2.4,label="Composite-FEG"),
               Line2D([0],[0],color="#2166ac",ls="-.",lw=2.4,label="Inexact Halpern"),
               Line2D([0],[0],color="#1b9e77",ls="--",lw=2.4,label="Moving-anchor FBFS"),
               Line2D([0],[0],color=".65",ls="--",lw=1,label=r"$k^{-1},k^{-2}$ references")]
    fig.legend(handles=handles, loc="center left", bbox_to_anchor=(.82, .575),
               fontsize=11.5, handlelength=2.8, borderaxespad=0)
    cax = fig.add_axes([.16, .083, .55, .018])
    sm = ScalarMappable(cmap=cmap,norm=norm)
    sm.set_array([])
    colorbar = fig.colorbar(sm,cax=cax,orientation="horizontal")
    if low == high:
        colorbar.set_ticks([low])
        colorbar.set_ticklabels([f"{low:g}"])
    else:
        cb_ticks = np.linspace(low,high,7)
        colorbar.set_ticks(cb_ticks)
        colorbar.set_ticklabels([f"{x:.2f}" for x in cb_ticks])
    colorbar.ax.tick_params(labelsize=11)
    colorbar.set_label(r"Different choices of $\alpha$", fontsize=13, labelpad=6)
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    group = p.add_mutually_exclusive_group()
    group.add_argument("--dimensions", type=int, nargs="+", default=DIMENSIONS,
                       help="Full dimensions n for the panels (one to six even integers)")
    group.add_argument("--blocks", type=int, default=None,
                       help="Optional single-problem run with full dimension n=2*blocks")
    p.add_argument("--a-min",type=float,default=A_MIN)
    p.add_argument("--a-max",type=float,default=A_MAX)
    p.add_argument("--maxit",type=int,default=MAXIT)
    p.add_argument("--step-fraction",type=float,default=STEP_FRACTION)
    p.add_argument("--eta0",type=float,default=ETA0)
    p.add_argument("--memory",type=int,default=m,
                   help="AA memory length, passed to geag_aa as m")
    p.add_argument("--alphas",type=float,nargs="+",default=ALPHAS.tolist())
    p.add_argument("--tol",type=float,default=TOL)
    a = p.parse_args(argv)
    dimensions = a.dimensions if a.blocks is None else (2 * a.blocks,)
    experiments = run_dimension_experiments(
        dimensions, maxit=a.maxit, step_fraction=a.step_fraction,
        eta0=a.eta0, memory=a.memory, alphas=a.alphas, tol=a.tol,
        a_min=a.a_min, a_max=a.a_max)
    import matplotlib.pyplot as plt
    make_figure(experiments)
    plt.show()
    return experiments


if __name__ == "__main__":
    main()
