"""Rebuild the manuscript figures and tables using saved search outputs."""
import argparse
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.offsetbox import AnnotationBbox, HPacker, TextArea
from matplotlib.patches import FancyBboxPatch
import numpy as np
import pandas as pd
import sympy as sp
from scipy.ndimage import label

from .grids import LOG_AMPLITUDE, study_grids
from .physics import evaluate, shape
from .search import CONFIG

OUT = Path("manuscript/figures")
COLORS = ["#1a6284", "#bc562d", "#675091"]
EXAMPLES = [(3.2,.29),(3.6,.31),(4.,.33),(4.5,.35),(5.,.38)]


def save(fig, name, directory=OUT):
    fig.savefig(directory / f"{name}.pdf", metadata={"CreationDate":None, "ModDate":None})
    plt.close(fig)


def load_runs(run_directory=Path("results/runs"), groups=None):
    samples, counts = {}, {}
    group_names = CONFIG.keys() if groups is None else groups
    for group in group_names:
        repeats = CONFIG[group][2]
        tables, records = [], []
        for file in sorted(run_directory.glob(f"{group}-*.json")):
            meta = json.loads(file.read_text())
            csv = file.with_suffix(".csv")
            if hashlib.sha256(csv.read_bytes()).hexdigest() != meta["sha256"]:
                raise ValueError(f"Checksum mismatch for {csv}")
            table = pd.read_csv(csv)
            if len(table) != meta["distinct_viable"] or meta["population"]*meta["generations"] != 10000:
                raise ValueError(f"Incomplete production run {csv}")
            tables.append(table)
            records.append(meta)
        if len(tables) != repeats or len({r['seed'] for r in records}) != repeats:
            raise ValueError(f"Expected {repeats} distinct runs of {group}")
        samples[group] = pd.concat(tables).drop_duplicates(["ia","ib","ic"])
        counts[group] = [len(t) for t in tables]
    return samples, counts


def crossover_figure():
    ink, teal, tint = "#26353c", "#00685f", "#edf6f3"
    outline = dict(boxstyle="round,pad=0.12", facecolor=tint, edgecolor=teal, linewidth=1)
    with plt.rc_context({"mathtext.fontset": "stix", "font.size": 11}):
        fig = plt.figure(figsize=(5.65, 2.13))
        ax = fig.add_axes([0, 0, 1, 1], xlim=(-.05, 5.6), ylim=(-.02, 2.11))
        ax.set_axis_off()
        ax.text(.10, 1.84, "Sinusoidal parent", color=ink, weight="bold")
        ax.text(.10, 1.52, r"$a+b\,\sin(c_3\phi)$", va="center", color=ink, fontsize=15)

        # Each edge joins an operation to one of its arguments.
        nodes = {
            "+": (.23, .82), "a": (.82, 1.25), r"\times": (.82, .48),
            "b": (1.12, 1.01), r"\sin": (1.46, .48),
            "product": (2.01, .48), "c_3": (2.55, .71), r"\phi": (2.55, .22),
        }
        sine_branch = {r"\sin", "product", "c_3", r"\phi"}
        ax.add_patch(FancyBboxPatch((1.23, .05), 1.55, .82, boxstyle="round,pad=0.015",
                                    facecolor=tint, edgecolor=teal, linewidth=1))
        for parent, children in [("+", ("a", r"\times")), (r"\times", ("b", r"\sin")),
                                 (r"\sin", ("product",)), ("product", ("c_3", r"\phi"))]:
            for child in children:
                x, y = zip(nodes[parent], nodes[child])
                ax.plot(x, y, color=teal if parent in sine_branch else ink, lw=1, zorder=2)
        for key, (x, y) in nodes.items():
            selected = key in sine_branch
            label = r"\times" if key == "product" else key
            ax.text(x, y, "$" + label + "$", ha="center", va="center", fontsize=15, zorder=3,
                    color=teal if selected else ink,
                    bbox=dict(facecolor=tint if selected else "white", edgecolor="none", pad=1))

        # Keep the field and its replacement boxed within their respective equations.
        for heading, field, y in [("Arctan parent", r"\phi", 1.84),
                                  ("After substitution", r"\sin(c_3\phi)", .63)]:
            ax.text(3.52, y, heading, color=ink, weight="bold")
            math_style = {"fontsize": 15, "color": ink}
            parts = [TextArea(r"$c_1\,\arctan[\,c_2$", textprops=math_style),
                     TextArea("$" + field + "$", textprops={**math_style, "color": teal, "bbox": outline}),
                     TextArea(r"$]$", textprops=math_style)]
            equation = HPacker(children=parts, align="baseline", pad=0, sep=3)
            ax.add_artist(AnnotationBbox(equation, (3.52, y-.32), xycoords="data",
                                         box_alignment=(0, .5), frameon=False, pad=0))
        ax.annotate("", xy=(4.64, .86), xytext=(4.64, 1.23),
                    arrowprops=dict(arrowstyle="->", lw=1.2, color=ink))
        save(fig, "subtree-crossover")


def parameter_figure(examples, grid):
    amplitudes = grid["broad_log_c1"]
    passed = grid["broad_passed"]  # axes are c3, c2, log10(c1)
    rows, cols = np.where(passed.any(axis=2))
    broad_x, broad_y = grid["broad_c2"][cols], grid["broad_c3"][rows]
    fixed_x, fixed_y = grid["fixed_c2"], grid["fixed_c3"]
    fixed_amplitude, fixed_passed = grid["fixed_log_c1"], grid["fixed_passed"]
    median = [np.median(amplitudes[passed[row, col]]) for row, col in zip(rows, cols)]

    with plt.rc_context({"font.size": 10}):
        fig, (left, right) = plt.subplots(1, 2, figsize=(10, 4.25), layout="constrained",
                                          gridspec_kw={"width_ratios": [1, 1.28]})
        dots = left.scatter(broad_x, broad_y, c=median, cmap="viridis", s=16, linewidths=0)
        left.set(xlim=(-3, 204), ylim=(0, 3.25), xlabel=r"$c_2$", ylabel=r"$c_3$")
        left.set_title("Broad grid", loc="left")
        bar = fig.colorbar(dots, ax=left, orientation="horizontal", shrink=.88, pad=.08, aspect=35)
        bar.set_label(r"Median viable $\log_{10}c_1$")

        right.pcolormesh(fixed_x, fixed_y, fixed_passed, cmap=ListedColormap(["white", "#00796e"]),
                         shading="nearest", rasterized=True, vmin=0, vmax=1)
        right.set(xlim=(2.2, 6.5), ylim=(.235, .4), xlabel=r"$c_2$", ylabel=r"$c_3$")
        right.set_title(rf"Fixed $\log_{{10}}c_1={fixed_amplitude:g}$", loc="left")
        x, y = np.asarray(EXAMPLES).T
        right.plot(x, y, lw=2.8, color="white")
        right.plot(x, y, lw=1, color="#3b3939")
        offsets = [(-4, 8), (-4, -13), (0, 7), (-3, -13), (0, 7)]
        for (number, x, y, evaluation), shift in zip(examples, offsets):
            if evaluation.fitness == 0:
                right.plot(x, y, "o", ms=4.8, mfc="#303336", mec="white", mew=.7)
            else:
                right.plot(x, y, "x", ms=6.7, color="white", mew=3.2)
                right.plot(x, y, "x", ms=6.7, color="#303336", mew=1.4)
            right.annotate(str(number), (x, y), xytext=shift, textcoords="offset points", ha="center",
                           fontsize=9, bbox={"facecolor":"white", "edgecolor":"none", "pad":.8, "alpha":.93})
        save(fig, "viable-regions")
    return {"broadGridPassing": f"{passed.sum():,}", "broadGridShapes": f"{len(rows):,}",
            "sliceSize": f"{fixed_passed.size:,}", "slicePassing": f"{fixed_passed.sum():,}"}


def field_figure():
    fig,axes = plt.subplots(1,5,figsize=(9.4,2.7),sharex=True,sharey=True,layout="constrained")
    rows = []
    for i,(ax,(b,c)) in enumerate(zip(axes,EXAMPLES),1):
        e = evaluate("ats",LOG_AMPLITUDE,b,c)
        x = np.linspace(0,11.2,900)
        def potential(field):
            return 10**(LOG_AMPLITUDE + 11)*shape("ats",b,c,field)[0]
        ax.plot(x,potential(x),color="#a7afb3",lw=1.6)
        roll = np.linspace(e.end,e.initial,200)
        ax.plot(roll,potential(roll),color=COLORS[0],lw=3)
        if e.pivot:
            ax.plot(e.pivot,potential(e.pivot),"o",color=COLORS[1],ms=4)
        ax.set(title=rf"$f_{i}$  ({b:g}, {c:g})",xlabel=r"$\phi$",xticks=[0,5,10])
        rows.append((i,b,c,e))
    axes[0].set_ylabel(r"$V/(10^{-11} M_{\rm Pl}^4)$")
    save(fig,"field-profiles")
    return rows


def sr_figure(ranking):
    # The first three entries differ only by inverting the base or negating the shift.
    arctan_exponent = "pow(Abs(a0),(-atan(a1 - x)))"
    families = ranking.expression.replace({
        "pow(Abs(a0),atan(a1 - x))": arctan_exponent,
        "pow(Abs(a0),atan(a1 + x))": arctan_exponent,
    })
    leading = ranking.loc[~families.duplicated()].head(3)
    power_expression = "pow(Abs(atan(a0*x)),a1)"
    power_fit = ranking.set_index("expression", drop=False).loc[[power_expression]]
    plotted = pd.concat([leading, power_fit]).drop_duplicates("expression")
    field = np.linspace(0, 15, 10000)
    potential = 7.74 * shape("ats", 2.89, .28, field)[0]
    phi = sp.Symbol("phi", real=True)
    fig, ax = plt.subplots(figsize=(6.6, 3.6), layout="constrained")
    ax.plot(field, potential, color="#26383e", lw=2.5, label="Arctan–sine potential")
    for row, color, style in zip(plotted.itertuples(), [*COLORS, "#197459"], ["--", "-.", ":", "-"]):
        equation = sp.sympify(row.expression, locals={"x": phi, "pow": sp.Pow})
        params = {p: getattr(row, str(p)) for p in equation.free_symbols - {phi}}
        curve = sp.lambdify(phi, equation.subs(params), "numpy")(field)
        np.testing.assert_allclose(np.sum((curve - potential)**2), row.shape_loss, rtol=2e-6)
        rounded = {p: sp.Float(f"{v:.4g}") for p, v in params.items()}
        label = sp.latex(equation.subs(rounded), inv_trig_style="full")
        marker = "o" if row.expression == power_expression else None
        ax.plot(field, curve, color=color, ls=style, lw=1.9, label="$" + label + "$",
                marker=marker, markevery=800, ms=3.4, mfc="white")
    ax.set(xlim=(0, 15), xlabel=r"$\phi/M_{\rm Pl}$", ylabel=r"$V/(10^{-11} M_{\rm Pl}^4)$")
    ax.legend(loc="upper left", frameon=False, handlelength=3, fontsize=10)
    save(fig, "symbolic-fits")


def table(name, rows):
    Path("manuscript",name+".tex").write_text("".join(" & ".join(map(str,row))+r" \\"+"\n" for row in rows))


def band_table(grid):
    # Edge-sharing viable cells form a connected band. Order bands by their median c3.
    labels, count = label(grid["fixed_passed"])
    if count != 2:
        raise ValueError(f"Table 2 describes two connected bands, but the scan found {count}.")
    bands = [labels == index for index in range(1, count + 1)]
    bands.sort(key=lambda mask: np.median(grid["fixed_c3"][np.nonzero(mask)[0]]))
    names = [r"Lower (contains \(f_1,f_2\))", r"Upper (contains \(f_4\))"]
    rows = []
    ranges = {}
    for band, name, prefix in zip(bands, names, ("lower", "upper"), strict=True):
        ns, tensor, mass = [grid["fixed_" + key][band] for key in ("ns", "r", "mass")]
        rows.append((name, f"{len(ns):,}", f"{np.median(ns):.4f}",
                     f"{np.median(tensor):.5f}", f"{np.median(mass):.5f}"))
        ranges[prefix + "TensorMin"] = f"{tensor.min():.5f}"
        ranges[prefix + "TensorMax"] = f"{tensor.max():.5f}"
    table("band-rows", rows)
    return ranges


def esr_table(ranking):
    phi, a0, a1 = sp.symbols("phi a0 a1", real=True)
    rows = []
    for fit in ranking.head(12).itertuples():
        expr = sp.sympify(fit.expression, locals={"x": phi, "a0": a0, "a1": a1, "pow": sp.Pow})
        form = sp.latex(expr, inv_trig_style="full", fold_short_frac=True)
        parameters = ["$" + format(getattr(fit, str(a)), "#.4g") + "$" if a in expr.free_symbols else "--"
                      for a in (a0, a1)]
        rows.append((fit.rank, "$" + form + "$", *parameters, f"{fit.description_length:,.2f}"))
    table("esr-rows", rows)


def main():
    argparse.ArgumentParser(description=__doc__).parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    plt.rcParams.update({"font.size":9,"axes.spines.top":False,"axes.spines.right":False,
                         "font.family":"DejaVu Sans","pdf.fonttype":42})
    samples, _ = load_runs()
    crossover_figure()
    examples = field_figure()
    grids = study_grids()
    grid_counts = parameter_figure(examples, grids)
    band_ranges = band_table(grids)
    grid_path = Path("data/arctan-grids.npz")
    grid_path.parent.mkdir(exist_ok=True)
    with TemporaryDirectory(dir=grid_path.parent) as temp:
        staged = Path(temp, grid_path.name)
        np.savez_compressed(staged, **grids)
        staged.replace(grid_path)
    ranking = pd.read_csv("results/esr-ranking.csv").sort_values("rank")
    sr_figure(ranking)
    esr_table(ranking)
    table("example-rows",[(i,f"{b:g}",f"{c:g}",f"{e.total:.2f}",f"{e.ns:.5f}" if e.pivot else "--",
                          f"{e.r:.5f}" if e.pivot else "--",f"{e.mass:.5f}" if e.pivot else "--",
                          "Pass" if e.fitness==0 else "Fail") for i,b,c,e in examples])
    metrics = {**grid_counts, **band_ranges, "esrFinite": f"{len(ranking):,}"}
    sr_meta = json.loads(Path("results/esr-summary.json").read_text())
    metrics["catalogueCount"] = f'{sr_meta["catalogue_expressions"]:,}'
    power_r = samples["power"]["r"]
    metrics["powerTensorMin"] = f"{power_r.min():.4f}"
    metrics["powerTensorMax"] = f"{power_r.max():.4f}"
    with TemporaryDirectory(dir="results") as temp:
        for name, group in samples.items():
            metrics[name + "Count"] = f"{len(group):,}"
            filename = f"{name}-candidates.csv.gz"
            staged = Path(temp, filename)
            group.to_csv(staged, index=False, compression={"method": "gzip", "mtime": 0})
            staged.replace(Path("results", filename))
    Path("manuscript/numbers.tex").write_text("".join(r"\newcommand{"+chr(92)+key+"}{"+str(v)+"}\n" for key,v in metrics.items()))


if __name__ == "__main__":
    main()
