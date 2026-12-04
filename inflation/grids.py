"""Direct arctan–sine scans for the study and field-trajectory diagnostics."""
import numpy as np

from .physics import branch, evaluate
from .search import CONFIG


LOG_AMPLITUDE = -10.5


def calculate_map(log_amplitude=LOG_AMPLITUDE):
    # Subdivision preserves the grid points of the narrow genetic search.
    b_axis = np.linspace(*CONFIG["narrow"][1][1], 5 * 63 + 1)
    c_axis = np.linspace(*CONFIG["narrow"][1][2], 4 * 63 + 1)
    size = (c_axis.size, b_axis.size)
    status = np.empty(size, dtype=np.uint8)
    fields = {name: np.full(size, np.nan) for name in
              ("end", "initial", "total", "target", "pivot", "ns", "r", "mass")}
    for row, c in enumerate(c_axis):
        for col, b in enumerate(b_axis):
            fit = evaluate("ats", log_amplitude, b, c)
            if fit.initial > fit.end:
                for name in ("end", "initial", "total", "target"):
                    fields[name][row, col] = getattr(fit, name)
            if fit.pivot > 0:
                for name in ("pivot", "ns", "r", "mass"):
                    fields[name][row, col] = getattr(fit, name)
            if fit.fitness == 0:
                status[row, col] = 2
            elif fit.pivot == 0:
                status[row, col] = 1
            else:
                status[row, col] = 0
        # Each shape is evaluated at a single amplitude. Its field arrays can be released.
        branch.cache_clear()
    # One bit per failed pivot criterion; a point can miss more than one.
    cuts = np.zeros(size, dtype=np.uint8)
    cuts[np.log10(1+abs(fields["ns"]-.9649)/.0042) > .3] |= 1
    cuts[fields["r"] > .061] |= 2
    cuts[np.log10(1+abs(fields["mass"]-.027)/.0027) > .3] |= 4
    if not np.array_equal(cuts != 0, status == 0):
        raise ValueError("Observable masks disagree with the fitness function.")
    return dict(c2=b_axis, c3=c_axis, log10_c1=log_amplitude, status=status, **fields,
                failed_cuts=cuts, cut_bits=np.array([1, 2, 4]), cut_names=["ns", "r", "mass"],
                labels=["Outside observable ranges", "No usable pivot", "Viable"])


def study_grids():
    """Evaluate every broad-grid triple and every pair on the fixed-amplitude slice."""
    amplitudes, shapes, frequencies = [np.linspace(*bounds, 64) for bounds in CONFIG["broad"][1]]
    broad_passed = np.empty((len(frequencies), len(shapes), len(amplitudes)), dtype=bool)
    for row, frequency in enumerate(frequencies):
        for col, shape in enumerate(shapes):
            broad_passed[row, col] = [
                evaluate("ats", amplitude, shape, frequency).fitness == 0
                for amplitude in amplitudes
            ]
        branch.cache_clear()

    plane = calculate_map()
    passed = plane["status"] == 2
    return {
        "broad_log_c1": amplitudes, "broad_c2": shapes, "broad_c3": frequencies,
        "broad_passed": broad_passed,
        "fixed_log_c1": plane["log10_c1"], "fixed_c2": plane["c2"], "fixed_c3": plane["c3"],
        "fixed_passed": passed,
        **{"fixed_" + key: np.where(passed, plane[key], np.nan) for key in ("ns", "r", "mass")},
    }
