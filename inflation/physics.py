"""Single-field slow roll in reduced Planck units, along the first uphill branch."""
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
from scipy.integrate import cumulative_trapezoid

STEP = 0.003
LIMIT = 30.


def shape(family, b, c, x):
    """Return the centred, unit-amplitude potential and its two derivatives."""
    if family == "power":
        z = np.arctan(b*x)
        dz = b / (1 + (b*x)**2)
        ddz = -2*b*x*dz**2
        return z**c, c*z**(c-1)*dz, c*z**(c-2)*((c-1)*dz**2 + z*ddz)
    if family != "ats":
        raise ValueError(f"Unknown potential family {family}")
    phase = -min(np.pi/2, LIMIT*c)
    t = phase + c*x
    z = b*np.sin(t)
    dz = b*c*np.cos(t)
    denom = 1 + z*z
    return (np.arctan(z) - np.arctan(b*np.sin(phase)), dz/denom,
            -c*c*z/denom - 2*z*(dz/denom)**2)


@dataclass
class Branch:
    field: np.ndarray
    efolds: np.ndarray
    classical_limit: np.ndarray
    end_height: float


@lru_cache(maxsize=2048)
def branch(family, b, c):
    if b <= 0 or c <= 0:
        return None
    top = (np.pi/2 + min(np.pi/2, LIMIT*c))/c if family == "ats" else np.inf
    bound = min(top, LIMIT)
    x = np.arange(STEP, bound, STEP)
    if top <= LIMIT:
        # Resolve the diffusion boundary on a flat hilltop before the pole of V/V'.
        tail = top - np.geomspace(min(top/2, 0.3), top*1e-12, 1200)
        x = np.unique(np.r_[x, tail])
    else:
        x = np.r_[x, bound]
    w, dw, ddw = shape(family, b, c, x)
    with np.errstate(divide="ignore", invalid="ignore"):
        slow = (w > 0) & (dw > 0) & (0.5*(dw/w)**2 < 0.5) & (abs(ddw/w) < 0.5)
    indices = np.flatnonzero(slow)
    if not len(indices):
        return None
    first = indices[0]
    failures = np.flatnonzero(~slow[first:])
    stop = first + failures[0] if len(failures) else len(x)
    x, w, dw = x[first:stop], w[first:stop], dw[first:stop]
    if len(x) < 2:
        return None
    n = cumulative_trapezoid(w/dw, x, initial=0)
    cap = (2*np.pi**2*dw/(np.sqrt(3)*w**1.5))**2
    return Branch(x, n, -np.minimum.accumulate(cap), w[0])


@dataclass(frozen=True)
class Evaluation:
    fitness: float
    total: float = 0.
    target: float = 0.
    ns: float = 0.
    r: float = 0.
    mass: float = 0.
    end: float = 0.
    pivot: float = 0.
    initial: float = 0.


def score(total, target, ns, r, mass):
    penalties = [max(target-total, 0)/10, max(0., np.log10(r/.061))]
    for value, centre, scale in [(ns, .9649, .0042), (mass, .027, .0027)]:
        residual = np.log10(1 + abs(value-centre)/scale)
        penalties.append(residual if residual > .3 else 0.)
    return -sum(penalties)


def evaluate(family, loga, b, c):
    path = branch(family, b, c)
    if path is None:
        return Evaluation(-25.)
    amplitude = 10.**loga
    end = path.field[0]
    target = 58 + np.log(amplitude*path.end_height)/6
    i = int(np.searchsorted(path.classical_limit, -amplitude))
    if i == 0:
        return Evaluation(-3., end=end)
    initial, total = path.field[i-1], path.efolds[i-1]
    if i < len(path.field):
        frac = (-amplitude - path.classical_limit[i-1]) / (path.classical_limit[i]-path.classical_limit[i-1])
        initial += frac*(path.field[i]-initial)
        total += frac*(path.efolds[i]-total)
    if total < target:
        return Evaluation(-3., total, target, end=end, initial=initial)
    crossing = np.interp(target, path.efolds, path.field)
    # Evaluate the pivot one grid step beyond the first crossing of the target duration.
    pivot = (np.ceil(crossing/STEP) + 1)*STEP
    if pivot >= initial:
        return Evaluation(-3., total, target, end=end, initial=initial)
    w, dw, ddw = shape(family, b, c, pivot)
    eps = .5*(dw/w)**2
    ns, r, mass = 1-6*eps+2*ddw/w, 16*eps, (amplitude*w/eps)**.25
    return Evaluation(score(total, target, ns, r, mass), total, target, ns, r,
                      mass, end, pivot, initial)
