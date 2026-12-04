"""Plot the arctan–sine searches, fixed-amplitude map and five trajectories."""
import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap, Normalize, TwoSlopeNorm
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from .grids import LOG_AMPLITUDE, calculate_map
from .physics import evaluate, shape
from .report import EXAMPLES, load_runs


TEAL = "#00685f"
OCHRE = "#ab4919"
INK = "#23313d"
SHORT = "#f3dbc8"
FIELD_LIMIT = 11.2


def calculate_path():
    points = np.asarray(EXAMPLES)
    # Sample the straight segments drawn on the map, including every labelled example.
    b_axis = np.unique(np.concatenate([np.linspace(lo, hi, 101)
                                      for lo, hi in zip(points[:-1, 0], points[1:, 0])]))
    c_axis = np.interp(b_axis, points[:, 0], points[:, 1])
    return pd.DataFrame([dict(c2=b, c3=c, **asdict(evaluate("ats", LOG_AMPLITUDE, b, c)))
                         for b, c in zip(b_axis, c_axis)])


def save_figure(fig, directory, name):
    fig.savefig(directory / f"{name}.pdf", dpi=360,
                metadata={"CreationDate": None, "ModDate": None})
    fig.savefig(directory / f"{name}.png", dpi=280)
    plt.close(fig)


def search_figure(samples, plane):
    b_axis, c_axis, status = plane["c2"], plane["c3"], plane["status"]
    fig = plt.figure(figsize=(8.7, 7.4), layout="constrained")
    grid = fig.add_gridspec(3, 2, height_ratios=[1, .09, 1.62])
    axes = [fig.add_subplot(grid[0, i]) for i in range(2)]
    projected = [samples[group].groupby(["c2", "c3"], as_index=False).log10_c1.median()
                 for group in ("broad", "narrow")]
    scale = Normalize(min(table.log10_c1.min() for table in projected),
                      max(table.log10_c1.max() for table in projected))
    for ax, table, title in zip(axes, projected, ("a   Broad genetic search", "b   Narrow genetic search")):
        dots = ax.scatter(table.c2, table.c3, c=table.log10_c1, norm=scale, cmap="viridis",
                          s=10, linewidths=0)
        ax.set(xlabel=r"$c_2$", ylabel=r"$c_3$")
        ax.set_title(title, loc="left")
    bar = fig.colorbar(dots, cax=fig.add_subplot(grid[1, :]), orientation="horizontal")
    bar.set_label(r"Median $\log_{10}c_1$ among viable triples found at each $(c_2,c_3)$")

    ax = fig.add_subplot(grid[2, :])
    ax.set_facecolor("white")
    cut_map = np.where(status == 1, 8, plane["failed_cuts"])
    colors = [TEAL, "#c1d9ed", "#d7cc91", "#8eaa9f", "#dbd0e9", "#8b95b2",
              "#ba9ea1", "#777380", SHORT]
    labels = ["Viable", r"$n_s$ outside range", r"$r$ above limit",
              r"$n_s$ and $r$ outside ranges", r"Amplitude $m_*$ outside range",
              r"Both $n_s$ and $m_*$ outside ranges", r"$r$ and $m_*$ outside ranges",
              "All three outside ranges", "No usable pivot"]
    ax.pcolormesh(b_axis, c_axis, cut_map, shading="nearest", antialiased=False,
                  cmap=ListedColormap(colors), vmin=-.5, vmax=8.5, rasterized=True)
    b, c = np.asarray(EXAMPLES).T
    ax.plot(b, c, color="white", lw=3, zorder=2)
    ax.plot(b, c, color=INK, lw=1.3, zorder=3)
    offsets = [(-8, 9), (-11, -18), (0, 10), (-2, -18), (0, 10)]
    for i, (x, y, offset) in enumerate(zip(b, c, offsets), 1):
        if evaluate("ats", LOG_AMPLITUDE, x, y).fitness == 0:
            ax.plot(x, y, "o", ms=5, mec="white", mfc=INK, mew=.8, zorder=4)
        else:
            ax.plot(x, y, "x", ms=7, mew=3.0, color="white", zorder=4)
            ax.plot(x, y, "x", ms=7, mew=1.6, color=INK, zorder=5)
        ax.annotate(f"{i}", (x, y), xytext=offset, textcoords="offset points", ha="center",
                    color=INK, fontweight="bold",
                    bbox=dict(boxstyle="round,pad=.15", fc="white", ec="none", alpha=.94))
    # Zoom to all viable cells, leaving space around the marked transect.
    rows, cols = np.where(status == 2)
    ax.set(xlim=(max(0, b_axis[cols].min()-.36), min(7, b_axis[cols].max()+.36)),
           ylim=(max(0, c_axis[rows].min()-.023), min(.4, c_axis[rows].max()+.023)),
           xlabel=r"$c_2$", ylabel=r"$c_3$")
    ax.set_title(r"c   Viability at fixed $\log_{10}c_1=-10.5$", loc="left")
    xmin, xmax = ax.get_xlim()
    ymin, ymax = ax.get_ylim()
    visible = cut_map[np.ix_((c_axis >= ymin) & (c_axis <= ymax),
                             (b_axis >= xmin) & (b_axis <= xmax))]
    codes = np.unique(visible)
    ax.legend(handles=[Patch(color=colors[k], label=labels[k]) for k in (0, 8, *range(1, 8)) if k in codes],
              loc="upper center", bbox_to_anchor=(.5, -.15), ncol=3, frameon=False)
    return fig


def trajectory_figure(path):
    fig = plt.figure(figsize=(9.1, 6.6), layout="constrained")
    outer = fig.add_gridspec(1, 2, width_ratios=[1, 1.55], wspace=.08)
    profiles = outer[0, 0].subgridspec(5, 1, hspace=.05)
    diagnostics = outer[0, 1].subgridspec(2, 1, hspace=.16)
    field = np.linspace(0, FIELD_LIMIT, 600)
    examples = path.set_index("c2").loc[[b for b, _ in EXAMPLES]]
    for i, (b, case) in enumerate(examples.iterrows(), 1):
        ax = fig.add_subplot(profiles[i-1])
        roll = np.linspace(case.end, case.initial, 160)
        def height(x):
            return 10**(LOG_AMPLITUDE+11)*shape("ats", b, case.c3, x)[0]
        ax.plot(field, height(field), color="#afb9bf", lw=1.45)
        ax.plot(roll, height(roll), color=TEAL, lw=3.3, solid_capstyle="round")
        if case.pivot:
            ax.plot(case.pivot, height(case.pivot), "o", ms=5, color=OCHRE, mec="white", mew=.6)
        if case.fitness == 0:
            outcome = "Viable"
        elif not case.pivot:
            outcome = "No pivot"
        else:
            outcome = "Outside cuts"
        ax.text(.025, .84, f"{i}   {outcome}", transform=ax.transAxes, fontsize=9)
        ax.set(xlim=(0, FIELD_LIMIT), ylim=(-.35, 9.4), xticks=[0, 5, 10], yticks=[0, 8])
        if i == 1:
            ax.set_title("Potential and rolling interval", loc="left")
        ax.tick_params(labelbottom=i == len(EXAMPLES))
        if i == 3:
            ax.set_ylabel(r"$V/(10^{-11} M_{\rm Pl}^{4})$")
        if i == len(EXAMPLES):
            ax.set_xlabel(r"Field displacement $\phi/M_{\rm Pl}$")

    ax = fig.add_subplot(diagnostics[0])
    durations = fig.add_subplot(diagnostics[1], sharex=ax)
    # Draw each evaluated interval independently to keep actual jumps visible.
    has_interval = path.initial > path.end
    branches = path.loc[has_interval]
    ax.vlines(branches.c2, branches.end, branches.initial, lw=1.2, color="#98ccc3")
    ax.plot(branches.c2, branches.initial, ".", ms=2, color=TEAL)
    ax.plot(branches.c2, branches.end, ".", ms=2, color=TEAL)
    pivot = path["pivot"] > 0
    ax.plot(path.c2[pivot], path.loc[pivot, "pivot"], ".", ms=2.4, color=OCHRE)
    ax.set(ylabel=r"Field displacement $\phi/M_{\rm Pl}$", ylim=(3.8, 11.5))
    ax.set_title("Where the field rolls", loc="left")
    ax.legend(handles=[Patch(color="#98ccc3", label="Slow roll"),
                       Line2D([], [], marker="o", ls="", color=OCHRE, label="Pivot", ms=5)],
              loc="lower left", frameon=False, ncol=2)
    ax.tick_params(labelbottom=False)
    durations.plot(branches.c2, branches.total, ".", color=TEAL, ms=2.6, label=r"Available $N_{\rm total}$")
    durations.plot(path.c2, path.target.where(has_interval), "--", lw=1.5, color=INK,
                   label=r"Required $N_*$")
    durations.set_yscale("symlog", linthresh=1)
    durations.set(yticks=[0, 1, 10, 100, 1000], yticklabels=["0", "1", "10", "100", "1,000"],
                  ylim=(-.08, 1600), xlabel=r"$c_2$ along the marked path", ylabel="E-folds")
    durations.set_title("Does the interval last long enough?", loc="left")
    durations.legend(loc="center right", frameon=True, framealpha=.92, fontsize=8)
    for n, (b, case) in enumerate(examples.iterrows(), 1):
        for a in (ax, durations):
            a.axvline(b, lw=.6, color=INK, alpha=.22, zorder=0)
        ax.text(b, 11.2, str(n), ha="center", va="center", fontsize=9, fontweight="bold")
        durations.plot(b, case.total, "o", color=TEAL, mec="white", mew=.7, ms=5)
    ax.set_xlim(path.c2.min()-.06, path.c2.max()+.06)
    return fig


def rolling_map(plane):
    b, c = plane["c2"], plane["c3"]
    fig, axes = plt.subplots(2, 2, figsize=(10.0, 7.7), sharex=True, sharey=True,
                             layout="constrained")
    field_colors = plt.get_cmap("viridis").copy()
    duration_colors = plt.get_cmap("RdBu").copy()
    missing = "#d9d6d0"
    field_colors.set_bad(missing)
    duration_colors.set_bad(missing)
    for ax, key, title in zip(axes.flat, ("initial", "end", "pivot"),
                              (r"a   Start of slow roll $\phi_i$", r"b   End of slow roll $\phi_e$",
                               r"c   Field at pivot exit $\phi_*$")):
        mesh = ax.pcolormesh(b, c, plane[key], shading="nearest", rasterized=True,
                             cmap=field_colors, vmin=0, vmax=30)
        ax.set_title(title, loc="left")
        bar = fig.colorbar(mesh, ax=ax, ticks=[0, 10, 20, 30], pad=.02)
        bar.set_label(r"Field displacement / $M_{\rm Pl}$")

    ax = axes[1, 1]
    ratio = plane["total"] / plane["target"]
    # A logarithmic colour scale resolves both sub-e-fold intervals and long plateaux.
    mesh = ax.pcolormesh(b, c, np.log10(ratio), shading="nearest", rasterized=True,
                         cmap=duration_colors, norm=TwoSlopeNorm(vmin=-3, vcenter=0, vmax=2))
    bar = fig.colorbar(mesh, ax=ax, ticks=[-3, -2, -1, 0, 1, 2], extend="both", pad=.02)
    bar.set_ticklabels(["0.001", "0.01", "0.1", "1", "10", "100"])
    bar.set_label(r"Available / required e-folds")
    ax.set_title(r"d   Duration $N_{\rm total}/N_*$", loc="left")
    for ax in axes.flat:
        ax.contour(b, c, plane["status"] == 2, levels=[.5], colors=INK, linewidths=.85)
        ax.set(xlim=(b.min(), b.max()), ylim=(c.min(), c.max()))
    for ax in axes[-1]:
        ax.set_xlabel(r"$c_2$")
    for ax in axes[:, 0]:
        ax.set_ylabel(r"$c_3$")
    fig.suptitle(rf"Field motion at fixed $\log_{{10}}c_1={float(plane['log10_c1']):g}$")
    fig.legend(handles=[Line2D([], [], color=INK, lw=1.1, label="Boundary of viable region"),
                        Patch(color=missing, label="Quantity undefined on the selected branch")],
               loc="outside lower center", ncol=2, frameon=False)
    return fig


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--runs", type=Path, default=Path("results/runs"))
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    samples, _ = load_runs(args.runs, ("broad", "narrow"))
    plane = calculate_map()
    status = plane["status"]
    np.savez_compressed(args.out / "fixed-amplitude-map.npz", **plane)
    path = calculate_path()
    path.to_csv(args.out / "trajectory-path.csv", index=False)
    plt.rcParams.update({"font.size": 10, "axes.titlesize": 12, "axes.titleweight": "bold",
                         "axes.spines.top": False, "axes.spines.right": False,
                         "legend.fontsize": 9, "pdf.fonttype": 42})
    save_figure(search_figure(samples, plane), args.out, "search-and-fixed-amplitude")
    save_figure(trajectory_figure(path), args.out, "field-and-duration")
    save_figure(rolling_map(plane), args.out, "field-and-duration-map")
    print(f"Viable GA triples: broad {len(samples['broad'])}, narrow {len(samples['narrow'])}")
    print(f"Fixed amplitude: {(status == 2).sum()} viable / {status.size} grid points")


if __name__ == "__main__":
    main()
