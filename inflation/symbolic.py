"""Fit six-node ESR expressions to the centred arctan–sine potential."""
import argparse
import csv
import hashlib
import os
from pathlib import Path
from unittest.mock import patch

import numpy as np
from mpi4py import MPI
from esr.generation import duplicate_checker, generator
from esr.fitting import combine_dl, match, test_all, test_all_fisher
from esr.fitting.likelihood import Likelihood
from .esr_summary import summarize

BASIS = [["x", "a"], ["inv", "sin", "atan"], ["+", "-", "*", "/", "pow"]]
ROOT = Path(".work/esr").resolve()
COMM = MPI.COMM_WORLD


def target(x):
    return 7.74 * (np.arctan(2.89) - np.arctan(2.89 * np.cos(.28 * x)))


class ShapeLoss(Likelihood):
    """Weighted sum of squared potential differences in units of 10^-11 M_Pl^4."""
    def __init__(self):
        super().__init__("target.txt", "target.txt", "potential", data_dir=str(ROOT),
                         fn_dir=str(ROOT / "library"), base_out_dir=str(ROOT))
        self.xvar, self.yvar, self.weights = np.loadtxt(self.data_file).T

    def negloglike(self, a, eq_numpy, **kwargs):
        pred = self.get_pred(self.xvar, np.atleast_1d(a), eq_numpy)
        if not np.all(np.isreal(pred)):
            return np.inf
        loss = np.sum(self.weights * (pred - self.yvar)**2)
        return float(loss) if np.isfinite(loss) else np.inf


def run(stage):
    if COMM.rank == 0:
        ROOT.mkdir(parents=True, exist_ok=True)
        x = np.linspace(0, 15, 10000)
        w = np.ones_like(x)
        np.savetxt(ROOT / "target.txt", np.column_stack([x, target(x), w]))
        (ROOT / "fitting").mkdir(exist_ok=True)
    COMM.Barrier()
    np.random.seed(20230424 + COMM.rank)
    like = ShapeLoss()
    if stage == "generate":
        # ESR's catalogue entry point exposes named bases only. Substitute the
        # published basis at the generation boundary, leaving ESR internals intact.
        generate = generator.generate_equations
        def potential_equations(complexity, default_basis, directory):
            return generate(complexity, BASIS, directory)
        with patch.object(generator, "generate_equations", potential_equations):
            duplicate_checker.main("osc_maths", 6, fn_dir=like.fn_dir)
    elif stage == "fit":
        # Independent starts prevent an early failure on one expression from
        # changing every subsequent optimizer start assigned to the same rank.
        optimize = test_all.optimise_fun
        def fit_expression(expression, *args, **kwargs):
            key = hashlib.sha256(("20230424:" + expression.strip()).encode()).digest()
            np.random.seed(int.from_bytes(key[:4], "big"))
            return optimize(expression, *args, **kwargs)
        with patch.object(test_all, "optimise_fun", fit_expression):
            test_all.main(6, like, tmax=60, Niter_params=[30], Nconv_params=[5],
                          ignore_previous_eqns=False, dynamic=False, print_frequency=100)
    elif stage == "fisher":
        test_all_fisher.main(6, like, use_det_I=False, snap_choice=0)
    elif stage == "match":
        match.main(6, like, use_det_I=False, snap_choice=0)
    elif stage == "rank":
        combine_dl.main(6, like)
        if COMM.rank == 0:
            source = Path(like.out_dir) / "final_6.dat"
            rows = list(csv.reader(source.open(), delimiter=";"))
            if not rows or not np.isfinite(float(rows[0][2])):
                raise ValueError(f"No finite ranking in {source}")
            dest = Path("results/esr-ranking.csv")
            temp = dest.with_suffix(".tmp")
            with temp.open("w") as out:
                writer = csv.writer(out)
                writer.writerow(["rank", "expression", "description_length", "relative_weight",
                                 "shape_loss", "parameter_cost", "tree_cost", "a0", "a1", "a2", "a3"])
                for row in rows:
                    if np.isfinite(float(row[2])):
                        writer.writerow([int(row[0])+1, *row[1:]])
            os.replace(temp, dest)
            summarize(ROOT, dest.parent, COMM.size)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["generate", "fit", "fisher", "match", "rank"])
    run(parser.parse_args().stage)
