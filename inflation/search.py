"""Search inflationary-potential coefficient grids with a seeded genetic algorithm."""
import argparse
import csv
from dataclasses import astuple, fields
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import time

import numpy as np
from .physics import Evaluation, evaluate

CONFIG = {
    "broad": ("ats", ((-13, -9), (0, 200), (0, 5)), 13),
    "narrow": ("ats", ((-11, -9), (0, 7), (0, .4)), 13),
    "power": ("power", ((-10, -8), (.2, 1), (6, 9)), 1),
}
COLS = ["ia", "ib", "ic", "log10_c1", "c2", "c3"] + [f.name for f in fields(Evaluation)]


def decode(words):
    """De-interleave the three six-bit parameters. The fourth lane is neutral."""
    lanes = []
    for lane in (3, 2, 1):
        value = np.zeros_like(words)
        for shift in range(20, -1, -4):
            value = (value << 1) | ((words >> (shift+lane)) & 1)
        lanes.append(value)
    return zip(*lanes)


def run_search(name, seed, population=100, generations=100):
    family, ranges, _ = CONFIG[name]
    grids = [np.linspace(*bounds, 64) for bounds in ranges]
    rng = np.random.default_rng(seed)
    words = rng.integers(0, 2**24, population)
    weights = 1 + 2.5*np.arange(population-1, -1, -1)/(population-1)
    weights /= weights.sum()
    observed = {}

    for generation in range(generations):
        scores = []
        for key in decode(words):
            if key not in observed:
                coeff = tuple(float(g[i]) for g, i in zip(grids, key))
                observed[key] = (*coeff, *astuple(evaluate(family, *coeff)))
            scores.append(observed[key][3])
        if generation+1 == generations:
            break
        ranked = words[np.argsort(-np.array(scores), kind="stable")]
        parents = rng.choice(ranked, size=(2, population), p=weights)
        mask = (1 << rng.integers(1, 24, population)) - 1
        words = (parents[0] & ~mask) | (parents[1] & mask)
        flips = rng.random((population, 24)) < .1
        words ^= flips.astype(int) @ (1 << np.arange(24))
    return [(*key, *vals) for key, vals in sorted(observed.items()) if vals[3] == 0], len(observed)


def fingerprint():
    files = [Path(__file__), Path(__file__).with_name("physics.py")]
    return hashlib.sha256(b"".join(p.read_bytes() for p in files)).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    out = Path(".work/pilot" if args.quick else "results/runs")
    out.mkdir(parents=True, exist_ok=True)
    for index, (name, (_, _, n_runs)) in enumerate(CONFIG.items()):
        for i in range(1 if args.quick else n_runs):
            seed = 20230424 + index*100 + i
            stem = out / f"{name}-{seed}"
            meta, table = stem.with_suffix(".json"), stem.with_suffix(".csv")
            if meta.exists() and table.exists():
                old = json.loads(meta.read_text())
                if old["source"] == fingerprint() and old["sha256"] == hashlib.sha256(table.read_bytes()).hexdigest():
                    continue
                raise RuntimeError(f"Run settings or output checksum differ for {stem}. Use a fresh output directory.")
            start = time.monotonic()
            pop, ngen = (30, 6) if args.quick else (100, 100)
            rows, visited = run_search(name, seed, pop, ngen)
            tmp = table.with_suffix(".tmp")
            with tmp.open("w") as f:
                writer = csv.writer(f)
                writer.writerow(COLS)
                writer.writerows(rows)
            tmp.replace(table)
            metadata = dict(search=name, seed=seed, population=pop, generations=ngen,
                            distinct_visited=visited, distinct_viable=len(rows), source=fingerprint(),
                            sha256=hashlib.sha256(table.read_bytes()).hexdigest())
            tmp.write_text(json.dumps(metadata, indent=2)+"\n")
            tmp.replace(meta)
            print(name, seed, visited, len(rows), f"{time.monotonic()-start:.2f}s", flush=True)


if __name__ == "__main__":
    main()
