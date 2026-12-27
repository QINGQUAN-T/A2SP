"""Molecular-machine family: the second A2SP application (introduced in v0.2.0; hardened in v0.2.1).

A two-station molecular machine (a minimal fuel-driven shuttle model) captures
two fuel particles sequentially from the same fuel pool to complete one pass.
The rate change after priming is a phenomenological kinetic gate; structural
allostery, directional motion, and a microscopic ratcheting constant require
additional physics and are not inferred from this reduced model alone.

    idle machine x0 --(capture, 2k per free fuel)--> primed machine x1
    primed machine x1 --(gated capture, alpha*k per free fuel)--> completed x2

The priming capture changes the second-capture rate: alpha > 1 is positive
kinetic gating relative to the intrinsic single-site rate k, alpha < 1 is
negative kinetic gating / auto-inhibition, and alpha = 1 is the
independent-station Flory limit. These are effective kinetic labels, not
independent evidence for a structural allosteric mechanism. Two equivalent stations carry the statistical factor 2 (the
molecular first-step constant is k1 = 2k), exactly as for the two-site
kinetic scheme of the polymer channel; the asymmetry parameter alpha = k2/k
uses the same convention as ``models.polymer``, so the kernel parameter is
kappa = alpha/2 in both families.

The free-fuel pool is the *carrier*: both channel rates are proportional to
the free-fuel fraction sigma = 2(r - p), and the ratio d x1 / d x0 cancels
sigma exactly, recovering the A2SP kernel

    d x1 / d x0 = -1 + (alpha/2) * x1 / x0 .

State variables (fractions of the machine population): x0 idle (both stations
empty), x1 primed (one station loaded — the activated/paused inventory),
x2 = 1 - x0 - x1 completed. Per-site completion p = x2 + x1/2 = 1 - x0 - x1/2;
feed ratio r = N_fuel0 / (2 N_machine0) counts fuel particles per *capture
site* (so each machine consumes exactly 2 fuel particles per cycle and the
stoichiometric critical line sits at r = 1, as in the polymer family).

Terminal laws (identical functional forms to ``models.polymer``; only the
reading changes — machines pause instead of chains freezing):

- r < 1 (fuel-poor): fuel exhausts while machines are part-primed. Kinetic
  freezing traps a resumable frozen population: idle fraction x0f solves the
  freezing equation (1 - alpha) x0f + x0f**(alpha/2) = (2 - alpha)(1 - r),
  and the *paused (primed) inventory* is x1f = 2(1 - r - x0f). This is an
  ensemble-averaged terminal population fraction from which alpha can be
  inverted under the model assumptions (``alpha_invert``).
- r > 1 (fuel-rich): every machine completes its pass; the terminal state
  (x0f, x1f, x2f) = (0, 0, 1) is strictly alpha-independent (the machine
  analog of the alpha-free terminal branch). Reactive machine states are
  exhausted, not the fuel; spare fuel per site is r - 1.
- r = 1: stoichiometric critical line (reached only asymptotically in the
  mean field).

Attribution — the shared core: the reduced trajectory equation and its
closed form were first derived for the reactive-intermediate polycondensation
by Kihara, N.; Komatsu, S.; Takata, T.; Endo, T., *Macromolecules* 1999, 32,
4776-4783 (Appendix, Eq. (15); their kappa coincides with the kernel kappa
used here). The toolkit implements it as the conceded, chemistry-neutral
core; see ``core/reduced`` and ``models/polymer``.
"""

from __future__ import annotations

import math

import numpy as np

from ..core import reduced_solution

__all__ = [
    "primed_trajectory",
    "completion",
    "freeze_x0f",
    "terminal_frozen",
    "terminal_exhausted",
    "alpha_invert",
    "two_station_rhs",
]


# ----------------------------------------------------------------------
# Trajectory law (carrier = free-fuel pool, cancels exactly)
# ----------------------------------------------------------------------


def primed_trajectory(x0, alpha: float):
    """Primed-fraction trajectory x1(x0; alpha), IC x1(1) = 0.

    Reduced law dx1/dx0 = -1 + (alpha/2) * x1 / x0, i.e. the A2SP kernel
    with kappa = alpha/2:

        x1 = 2 (x0**(alpha/2) - x0) / (2 - alpha)   (alpha != 2)
        x1 = -x0 ln x0                              (alpha == 2, log branch)

    Interpretation: x1 is the ensemble fraction of machines holding exactly
    one fuel particle (primed/paused), x0 the fraction still idle. Relative
    to the intrinsic single-site rate k, alpha > 1 denotes positive kinetic
    gating and alpha < 1 negative gating. The primed state's total capture
    rate exceeds the idle state's total rate only when alpha > 2, because
    the idle state has two equivalent stations.
    """
    return reduced_solution(x0, alpha / 2.0, 1.0, 0.0)


def completion(x0: float, x1: float) -> float:
    """Per-site completion p = x2 + x1/2 = 1 - x0 - x1/2 (SI eq. S7.3 analog).

    p counts completed captures per capture site; the machine-level mean
    number of captures per machine is 2p. The free-fuel availability is
    sigma = 2(r - p) (see ``two_station_rhs``).
    """
    return 1.0 - x0 - x1 / 2.0


# ----------------------------------------------------------------------
# Terminal states (r < 1 fuel-exhaustion freezing; r > 1 complete conversion)
# ----------------------------------------------------------------------


def freeze_x0f(alpha: float, r: float, tol: float = 1e-15, max_iter: int = 200) -> float:
    """Terminal idle fraction x0f for 0 < r < 1, freezing equation:

        (1 - alpha) x0f + x0f**(alpha/2) = (2 - alpha) (1 - r)

    Algebraically identical to the polymer arrest equation (Eqs. 13-17 of the
    kernel paper's theory; here the fuel balance replaces the A-group
    balance). alpha == 2 is a degenerate point of the closed form; obtain it
    as the numerical limit alpha -> 2 (handled by :func:`terminal_frozen`).
    """
    if not 0.0 < r < 1.0:
        raise ValueError("fuel-exhaustion freezing requires 0 < r < 1 (fuel per capture site)")
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError(
            "alpha must be a positive finite number: alpha <= 0 has no "
            "gated second capture and the freezing equation has no physical root"
        )
    if abs(alpha - 2.0) < 1e-12:
        raise ValueError("alpha = 2 is degenerate here; use terminal_frozen")
    rhs = (2.0 - alpha) * (1.0 - r)

    def f(b: float) -> float:
        return (1.0 - alpha) * b + b ** (alpha / 2.0) - rhs

    lo, hi = 1e-300, 1.0
    flo, fhi = f(lo), f(hi)
    if flo == 0.0:
        return lo
    if fhi == 0.0:
        return hi
    if (flo < 0.0) == (fhi < 0.0):
        raise ValueError(
            "freezing equation has no sign change on (0, 1) for these parameters "
            "(defensive check)"
        )
    for _ in range(max_iter):
        mid = 0.5 * (lo + hi)
        fm = f(mid)
        if fm == 0.0 or hi - lo < tol:
            return mid
        if (fm < 0.0) == (flo < 0.0):
            lo, flo = mid, fm
        else:
            hi = mid
    return 0.5 * (lo + hi)


def terminal_frozen(alpha: float, r: float) -> dict:
    """Terminal observables for the fuel-poor freezing regime (0 < r < 1).

    Returns x0f (idle), x1f = 2(1 - r - x0f) (paused/primed inventory),
    x2f = 1 - x0f - x1f (completed machines), the per-site completion at
    freeze p_f = r (all fuel consumed), the mean captures per machine
    2r, and the paused share of the unfinished population. alpha = 2 is
    obtained as the numerical limit alpha -> 2.
    """
    eps = 1e-8
    if abs(alpha - 2.0) < 1e-12:
        b_lo = freeze_x0f(2.0 - eps, r)
        b_hi = freeze_x0f(2.0 + eps, r)
        x0f = 0.5 * (b_lo + b_hi)
    else:
        x0f = freeze_x0f(alpha, r)
    x1f = 2.0 * (1.0 - r - x0f)
    if x1f <= 1e-12:
        raise ValueError(
            f"r={r:g} is too close to the critical line r=1: the paused "
            "inventory x1f vanishes at the terminal state (physical critical "
            "behaviour); interpret single-machine statistics with care."
        )
    unfinished = x0f + x1f
    return {
        "x0f": x0f,
        "x1f": x1f,
        "x2f": 1.0 - x0f - x1f,
        "completion_f": r,
        "mean_captures_per_machine_f": 2.0 * r,
        "paused_share_of_unfinished": x1f / unfinished,
    }


def terminal_exhausted(alpha: float, r: float) -> dict:
    """Terminal observables for fuel-rich complete conversion (r > 1).

    Every machine completes its pass: (x0f, x1f, x2f) = (0, 0, 1), strictly
    alpha-independent. Reactive machine states are exhausted, whereas spare
    fuel remains: r - 1 per capture site (2(r - 1) particles per machine).
    The historical function name is retained for API compatibility.
    """
    if not (math.isfinite(alpha) and alpha > 0.0):
        raise ValueError("alpha must be a positive finite number")
    if not (math.isfinite(r) and r > 1.0):
        raise ValueError("fuel-rich complete conversion requires finite r > 1 (fuel per capture site)")
    return {
        "x0f": 0.0,
        "x1f": 0.0,
        "x2f": 1.0,
        "spare_fuel_per_site": r - 1.0,
    }


def alpha_invert(
    x0f: float,
    r: float,
    tol: float = 1e-12,
    *,
    alpha_min: float = 1e-6,
    alpha_max: float = 1e6,
    grid_points: int = 7001,
) -> float:
    """Invert the effective kinetic gate from an ensemble terminal state.

    Given the measured idle fraction x0f at fuel exhaustion (0 < r < 1),
    solve h(alpha) = x1(x0f; alpha) - 2(1 - r - x0f) = 0. The search is
    explicitly finite: it locates sign changes on a dense log grid over
    [alpha_min, alpha_max], then refines them by bisection. A root is returned
    only when exactly one is found. No claim of global uniqueness outside the
    scanned interval is made. No-root and multiple-root outcomes raise
    ValueError rather than leaking an implementation-level IndexError.
    """
    if not (math.isfinite(r) and 0.0 < r < 1.0):
        raise ValueError("inversion requires 0 < r < 1 (fuel per capture site)")
    if not (math.isfinite(x0f) and 0.0 < x0f < 1.0):
        raise ValueError("x0f must lie strictly inside (0, 1)")
    if not (math.isfinite(alpha_min) and math.isfinite(alpha_max) and 0.0 < alpha_min < alpha_max):
        raise ValueError("require finite 0 < alpha_min < alpha_max")
    if not isinstance(grid_points, (int, np.integer)) or grid_points < 2:
        raise ValueError("grid_points must be an integer >= 2")
    if not (math.isfinite(tol) and tol > 0.0):
        raise ValueError("tol must be positive and finite")
    target = 2.0 * (1.0 - r - x0f)
    if target <= 0.0:
        raise ValueError(
            "1 - r - x0f must be positive: the measured idle fraction exceeds "
            "the fuel budget 1 - r and no primed inventory can exist"
        )

    def h(a: float) -> float:
        return float(primed_trajectory(x0f, a)) - target

    grid = np.logspace(math.log10(alpha_min), math.log10(alpha_max), grid_points)
    vals = np.array([h(a) for a in grid])
    brackets = []
    for i in range(len(grid) - 1):
        v0, v1 = vals[i], vals[i + 1]
        if v0 == 0.0:
            brackets.append((grid[i], grid[i]))
        if v0 * v1 < 0.0:
            brackets.append((grid[i], grid[i + 1]))
        if i == len(grid) - 2 and v1 == 0.0:
            brackets.append((grid[i + 1], grid[i + 1]))

    roots = []
    for lo, hi in brackets:
        if hi == lo:
            roots.append(float(lo))
            continue
        flo = h(lo)
        for _ in range(200):
            mid = 0.5 * (lo + hi)
            fm = h(mid)
            if fm == 0.0 or hi - lo <= tol * max(1.0, abs(mid)):
                break
            if (fm < 0.0) == (flo < 0.0):
                lo, flo = mid, fm
            else:
                hi = mid
        roots.append(0.5 * (lo + hi))

    if not roots:
        raise ValueError(
            f"no alpha root was found in [{alpha_min:g}, {alpha_max:g}] for "
            f"(x0f={x0f:g}, r={r:g}); the input may be inconsistent with the "
            "terminal ledger, or a root may lie outside the documented search interval"
        )

    uniq = [roots[0]]
    for rr in roots[1:]:
        if abs(rr - uniq[-1]) > 1e-6 * max(1.0, abs(rr)):
            uniq.append(rr)
    if len(uniq) != 1:
        raise ValueError(
            f"alpha inversion is non-identifiable from (x0f={x0f:g}, r={r:g}): "
            f"{len(uniq)} candidate roots {['%.6g' % u for u in uniq]} — "
            "report the terminal ledger jointly with an independent gating bound"
        )
    return uniq[0]


# ----------------------------------------------------------------------
# Two-station kinetics in real time (carrier sigma included)
# ----------------------------------------------------------------------


def two_station_rhs(t, y, alpha: float, r: float, k: float = 1.0):
    """Two-station ODEs in reduced time tau = 2 k N_machine0 t.

    The argument ``k`` is retained for backward API compatibility but is not
    used: k has already been absorbed into the reduced time tau.

    State y = (x0, x1) with x2 = 1 - x0 - x1; per-site completion
    p = 1 - x0 - x1/2; free-fuel availability sigma = 2(r - p).

        dx0/dtau = -sigma * x0
        dx1/dtau =  sigma * (x0 - (alpha/2) x1)

    The algebra is identical to ``models.polymer.two_site_rhs`` (BB units ->
    machines, [A] -> free fuel); only the interpretation changes — which is
    the statement that three domains share one kernel. Dividing dx1/dx0
    cancels sigma exactly, recovering the reduced law
    d x1/d x0 = -1 + (alpha/2) x1/x0.
    """
    x0, x1 = y
    p = 1.0 - x0 - x1 / 2.0
    sigma = 2.0 * (r - p)
    return [-sigma * x0, sigma * (x0 - 0.5 * alpha * x1)]
