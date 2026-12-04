"""Summarize the raw ESR stage products for the public results directory."""
import hashlib
import json
from pathlib import Path

import numpy as np


def summarize(work, output, ranks):
    library = work / "library/compl_6"
    fitted = work / "output_potential"
    def count_lines(filename):
        with filename.open() as stream:
            return sum(1 for _ in stream)
    unique = count_lines(library / "unique_equations_6.txt")
    losses = np.loadtxt(fitted / "negloglike_comp6.dat", usecols=0)
    if len(losses) != unique:
        raise ValueError("Incomplete ESR fit table")
    target = work / "target.txt"
    finite = count_lines(output / "esr-ranking.csv") - 1
    if not 0 < finite <= unique:
        raise ValueError("Unexpected number of ranked finite expressions")
    summary = {
        "upstream_revision":"e2337cb37329702850900d00b6c0913f2c93c4a4",
        "nodes":6,"catalogue_expressions":unique,"tree_representations":count_lines(library / "all_equations_6.txt"),
        "finite_fits":int(np.isfinite(losses).sum()),"finite_ranked_entries":finite,
        "target_points":len(np.loadtxt(target)), "target_sha256":hashlib.sha256(target.read_bytes()).hexdigest(),
        "mpi_ranks":ranks, "rank_seed_base":20230424,"python_hash_seed":0,
        "fit_seed":"first four big-endian bytes of SHA-256 of 20230424:<stripped expression>",
        "fit_timeout_seconds":60,"generator_seed":1234,
        "max_optimizer_starts":30,"converged_starts":5, "optimizer_initial_range":[0,3],
        "use_det_I":False,"snap_choice":0,
        "plotted_fit_losses_verified_by":"python -m inflation.report",
    }
    temp = output / "esr-summary.tmp"
    temp.write_text(json.dumps(summary,indent=2)+"\n")
    temp.replace(output / "esr-summary.json")
