# New Inflationary Potentials with Evolutionary Algorithms

**Chun Hin Ma**

This study uses a genetic algorithm to search for viable arctan–sine inflationary potentials and exhaustive symbolic regression (ESR) to suggest other functional forms. The genetic search locates a viable region. A direct scan at fixed amplitude resolves two bands within it. Along a path between them, the first connected slow-roll interval can shrink to 0.21 e-folds. The arctangent-power expression ranks twelfth in the six-node ESR search. Varying its amplitude and shape yields 480 viable coefficient triples.

[Read the paper](manuscript/study.pdf) · [LaTeX source](manuscript/study.tex) · [Full ESR ranking](results/esr-ranking.csv)

| Genetic search | Runs | Distinct triples passing the adopted criteria |
|---|---:|---:|
| Broad arctan–sine | 13 | 1,641 |
| Narrow arctan–sine | 13 | 3,596 |
| Arctangent power | 1 | 480 |

Each search uses its own 64 × 64 × 64 coefficient grid. Section 2 defines the viability criteria, including the adopted maximum tensor-to-scalar ratio of 0.061.

## Build the paper

Run these commands from the checkout with Python 3.12, [uv](https://docs.astral.sh/uv/) and [Tectonic](https://tectonic-typesetting.github.io/). Tectonic may fetch its TeX bundle on first use.

```sh
uv sync --locked
uv run --locked python -m unittest discover -s tests -v
uv run --locked python -m inflation.report
tectonic manuscript/study.tex
```

The report reads the per-run genetic search tables and ESR ranking. It evaluates all 262,144 broad-grid triples and 79,948 fixed-amplitude pairs, draws Figure 2 from both scans, and computes Table 2 from the connected bands on the fixed-amplitude slice. It also writes the grid data, pooled candidate tables, remaining figures and LaTeX inputs. To compile the supplied figures and tables directly, run just the Tectonic command.

## Run the searches

A quick genetic search uses six generations of 30 individuals per search and writes its results under `.work/pilot/` in the working directory.

```sh
uv run --locked python -m inflation.search --quick
```

For the full genetic and ESR searches, use the workflow below. The Linux ESR environment includes MPICH. On other platforms, supply a compatible MPI implementation. The study used eight MPI ranks on local CPUs.

```sh
uv sync --locked --extra esr
uv run --locked --extra esr bash scripts/run_study.sh
```

The script runs in `.work/study-run/` and builds `manuscript/study.pdf` there. An optional directory argument selects another workspace. Reusing a run directory resumes completed seeds and ESR stages with matching settings. Choose a new directory after changing the search implementation. ESR stage logs are under `.work/esr/logs/` inside the run directory.

The broad and narrow searches use seeds 20230424–20230436 and 20230524–20230536, respectively. The power search uses seed 20230624. Each genetic run starts with 100 individuals and covers 100 generations. NumPy's PCG64 drives rank-weighted selection, one-point crossover, and independent bit flips with probability 0.1. Ties in fitness retain population order. [Genetic-search method](https://doi.org/10.1002/prop.202200161)

## Study data

- The [per-run candidate tables](results/runs/) record the viable triples encountered in each search. The three integer indices identify a point within that search's grid. The amplitude column is base-10 logarithmic, `total` and `target` are e-fold counts, and `end`, `pivot` and `initial` are field coordinates in reduced Planck units. Each run manifest records the settings and the CSV checksum. The pooled tables contain one row per distinct triple in the [broad](results/broad-candidates.csv.gz), [narrow](results/narrow-candidates.csv.gz) and [arctangent-power](results/power-candidates.csv.gz) searches.
- The [arctan–sine grids](data/arctan-grids.npz) contain the axes and viability masks shown in Figure 2. The broad array is indexed by `(c3, c2, log10_c1)` and the fixed-amplitude array by `(c3, c2)`. The latter also records `fixed_ns`, `fixed_r` and `fixed_mass` at each viable point. Table 2 gives the median of each observable over the edge-connected cells in each band.
- The [six-node ESR ranking](results/esr-ranking.csv) gives the expression, fitted parameters, potential-shape loss, expression and parameter costs, and total description length. The field interval is [0, 15] in reduced Planck units, sampled at 10,000 equally spaced points in potential units of 10⁻¹¹ M_Pl⁴. The search uses up to 30 optimizer starts per expression and the diagonal Fisher convention for parameter costs. [Run settings](results/esr-summary.json) · [ESR method](https://arxiv.org/abs/2211.11461) · [ESR implementation](https://github.com/Jaysen-Ma/ESR/tree/e2337cb37329702850900d00b6c0913f2c93c4a4)

## Field and duration diagnostics

`uv run --locked python -m inflation.arctan_figures --out .work/arctan-figures` evaluates a 316 × 253 grid at fixed log₁₀(c₁) = −10.5 and 401 points along the five-example path. The output includes field and duration plots, a CSV of path evaluations, and `fixed-amplitude-map.npz`. Rows in that file vary in `c3` and columns vary in `c2`. The `status` values index `labels`. The `failed_cuts` mask records which pivot observables fall outside their bounds (1 for the tilt, 2 for the tensor ratio and 4 for the amplitude).
