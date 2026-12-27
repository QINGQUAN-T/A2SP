"""Regression tests for the molecular-machine channel (v0.2.1).

The machine channel shares the A2SP kernel with the polymer family
(kappa = alpha/2), so two classes of expectations coexist here:

- *Shared-core identities*: every published polymer anchor (paper B SI /
  symer README) must reproduce identically in machine variables — the same
  frozen state (alpha=3, r=0.9) must come out with x0f = b0f = 0.05676 and
  x1f = b1f = 0.08648, and the machine trajectory must equal the polymer
  trajectory function-for-function. This is the "three domains, one core"
  regression.
- *Machine-specific laws*: fuel-exhaustion bookkeeping (paused inventory,
  completion at freeze), the alpha-free complete-conversion branch (r > 1), the
  effective kinetic-gating inversion (with the alpha = 2 degenerate path), and the
  carrier-cancellation check of the real-time two-station ODE.

Run:  python tests/test_machine.py   (or pytest tests/test_machine.py)
"""

from __future__ import annotations

import math
import os
import pathlib
import sys

if os.environ.get("A2SP_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

import numpy as np  # noqa: E402

from a2sp.core import integrate, reduced_rk4, reduced_solution  # noqa: E402
from a2sp.models import machine as mac  # noqa: E402
from a2sp.models import polymer as poly  # noqa: E402

RESULTS: list[tuple[str, float, float, float, bool]] = []


def check(name: str, expected: float, computed: float, tol: float) -> None:
    diff = abs(computed - expected)
    ok = diff <= tol
    RESULTS.append((name, expected, computed, diff, ok))
    # Direct execution prints the table; pytest must also fail on a mismatch.
    assert ok, f"{name}: expected {expected}, computed {computed}, |diff|={diff} > {tol}"


# ---------------------------------------------- shared-core identities


def test_kernel_identity_anchor() -> None:
    """x1(x0=0.3025, alpha=1) = 0.495 — the published polymer/SI anchor value.

    The kernel is domain-independent, so the published anchor must hold in
    machine variables to machine precision.
    """
    check("x1(x0=0.3025, alpha=1) [kernel identity]", 0.495, mac.primed_trajectory(0.3025, 1.0), 1e-12)


def test_trajectory_equals_polymer() -> None:
    """Machine trajectory == polymer trajectory, function-for-function."""
    grid = np.logspace(-3, 0, 64)
    worst = 0.0
    for a in (0.25, 0.5, 1.0, 1.5, 2.0, 3.0, 10.0):
        m = np.asarray(mac.primed_trajectory(grid, a), dtype=float)
        p = np.asarray(poly.b1_trajectory(grid, a), dtype=float)
        worst = max(worst, float(np.max(np.abs(m - p))))
    check("max |machine traj - polymer traj| over grid", 0.0, worst, 1e-15)


def test_frozen_state_matches_polymer_anchor() -> None:
    """Frozen state (alpha=3, r=0.9): x0f=b0f=0.05676, x1f=b1f=0.08648."""
    t = mac.terminal_frozen(3.0, 0.9)
    check("x0f (alpha=3, r=0.9) [shared anchor]", 0.05676, t["x0f"], 5e-6)
    check("x1f (alpha=3, r=0.9) [shared anchor]", 0.08648, t["x1f"], 5e-6)
    p = poly.terminal_arrest(3.0, 0.9)
    check("x0f == polymer b0f", p["b0f"], t["x0f"], 1e-15)
    check("x1f == polymer b1f", p["b1f"], t["x1f"], 1e-15)


def test_freeze_identity_on_root() -> None:
    """Exact identity on the freezing root: x1(x0f; a) = 2(1 - r - x0f)."""
    alpha, r = 3.0, 0.9
    x0f = mac.freeze_x0f(alpha, r)
    lhs = mac.primed_trajectory(x0f, alpha)
    rhs = 2.0 * (1.0 - r - x0f)
    check("freeze identity x1(x0f)=2(1-r-x0f)", rhs, lhs, 1e-12)


def test_flory_limit_independent_stations() -> None:
    """alpha = 1 (independent stations): 1 - p = sqrt(x0) along the trajectory."""
    worst = 0.0
    for k in range(1, 100):
        x0 = k / 100.0
        x1 = mac.primed_trajectory(x0, 1.0)
        p = mac.completion(x0, x1)
        worst = max(worst, abs(1.0 - p - math.sqrt(x0)))
    check("Flory identity max|1-p-sqrt(x0)| (alpha=1)", 0.0, worst, 1e-12)


# ---------------------------------------------- machine-specific laws


def test_freeze_bookkeeping() -> None:
    """At freeze the fuel budget closes exactly: p_f = r, captures = 2r."""
    alpha, r = 3.0, 0.9
    t = mac.terminal_frozen(alpha, r)
    p_at_freeze = mac.completion(t["x0f"], t["x1f"])
    check("per-site completion at freeze == r", r, p_at_freeze, 1e-12)
    check("reported completion_f == r", r, t["completion_f"], 1e-15)
    check("mean captures per machine == 2r", 2.0 * r, t["mean_captures_per_machine_f"], 1e-12)
    check(
        "paused share of unfinished population",
        t["x1f"] / (t["x0f"] + t["x1f"]),
        t["paused_share_of_unfinished"],
        1e-15,
    )


def test_exhaustion_alpha_free() -> None:
    """r > 1: every machine completes; terminal state independent of alpha."""
    r = 1.4
    for a in (0.5, 1.0, 3.0):
        e = mac.terminal_exhausted(a, r)
        check(f"completed fraction x2f (alpha={a}, r={r})", 1.0, e["x2f"], 1e-15)
    e = mac.terminal_exhausted(3.0, r)
    check("spare fuel per site (r=1.4)", r - 1.0, e["spare_fuel_per_site"], 1e-15)
    check("complete-conversion x0f", 0.0, e["x0f"], 0.0)
    check("complete-conversion x1f", 0.0, e["x1f"], 0.0)


def test_alpha_invert_roundtrip() -> None:
    """Measure the frozen state, invert the gating alpha back."""
    for alpha, r in [(3.0, 0.9), (0.5, 0.7), (1.5, 0.8), (5.0, 0.5)]:
        x0f = mac.freeze_x0f(alpha, r)
        alpha_hat = mac.alpha_invert(x0f, r)
        check(f"alpha inversion (alpha={alpha}, r={r})", alpha, alpha_hat, 1e-6)
    # the alpha = 2 degenerate path: frozen state from the limit, inversion
    # through the log-branch-continuous objective
    x0f = mac.terminal_frozen(2.0, 0.8)["x0f"]
    check("alpha inversion (alpha=2 limit path)", 2.0, mac.alpha_invert(x0f, 0.8), 1e-4)


def test_alpha_invert_no_root_is_value_error() -> None:
    """An inconsistent terminal observation must not leak IndexError."""
    try:
        mac.alpha_invert(0.1, 0.2)
    except ValueError as exc:
        assert "no alpha root" in str(exc)
    else:
        raise AssertionError("a no-root inversion must raise ValueError")


def test_alpha_invert_beyond_original_scan() -> None:
    """The default interval covers roots outside the former 1e-3--1e4 grid."""
    x0f = mac.terminal_frozen(1e5, 0.8)["x0f"]
    check("alpha inversion beyond original scan", 1e5, mac.alpha_invert(x0f, 0.8), 1e-3)


def test_alpha_invert_rejects_bad_interval() -> None:
    for kwargs in ({"alpha_min": 0.0}, {"alpha_min": 2.0, "alpha_max": 1.0}, {"grid_points": 1}):
        try:
            mac.alpha_invert(0.1, 0.8, **kwargs)
        except ValueError:
            continue
        raise AssertionError(f"invalid inversion controls must raise: {kwargs}")


def test_terminal_complete_rejects_nonfinite_r() -> None:
    for r in (float("nan"), float("inf")):
        try:
            mac.terminal_exhausted(1.0, r)
        except ValueError:
            continue
        raise AssertionError(f"r={r} must raise ValueError")


def test_two_station_residuals() -> None:
    """RK4 vs closed form along the machine trajectory (incl. log branch)."""
    for alpha in (3.0, 0.5):
        y_ana = mac.primed_trajectory(0.05, alpha)
        y_num = reduced_rk4(alpha / 2.0, 1.0, 0.0, 0.05, n=200000)
        check(f"machine trajectory residual (alpha={alpha})", y_ana, y_num, 1e-9)
    y_ana = mac.primed_trajectory(0.05, 2.0)  # alpha = 2 -> kappa = 1, log branch
    y_num = reduced_rk4(1.0, 1.0, 0.0, 0.05, n=200000)
    check("machine trajectory residual (alpha=2, log)", y_ana, y_num, 1e-7)


def test_ode_carrier_cancellation() -> None:
    """Real-time two-station ODE converges to the frozen state and lies on
    the reduced closed-form curve — the carrier sigma cancelled exactly."""
    alpha, r = 3.0, 0.9
    ts, Y = integrate(
        lambda t, y: mac.two_station_rhs(t, y, alpha, r), [1.0, 0.0], 0.0, 200.0, 40_000
    )
    st = mac.terminal_frozen(alpha, r)
    check("ODE endpoint x0 vs frozen state", st["x0f"], Y[-1, 0], 5e-3)
    check("ODE endpoint x1 vs frozen state", st["x1f"], Y[-1, 1], 5e-3)
    curve_dev = float(
        max(
            abs(y1 - float(reduced_solution(x0, alpha / 2.0, 1.0, 0.0)))
            for x0, y1 in zip(Y[:, 0], Y[:, 1])
        )
    )
    check("reduced-curve max dev (carrier cancelled)", 0.0, curve_dev, 1e-7)


# ----------------------------------------------------------------- runner


def _main() -> int:
    for fn in [v for k, v in sorted(globals().items()) if k.startswith("test_")]:
        fn()
    width = max(len(r[0]) for r in RESULTS)
    failed = 0
    print(f"{'anchor':<{width}}  {'expected':>14}  {'computed':>16}  {'|diff|':>10}  verdict")
    print("-" * (width + 60))
    for name, exp, comp, diff, ok in RESULTS:
        if not ok:
            failed += 1
        print(f"{name:<{width}}  {exp:>14.6g}  {comp:>16.10g}  {diff:>10.2e}  {'PASS' if ok else 'FAIL'}")
    print("-" * (width + 60))
    print(f"{len(RESULTS) - failed}/{len(RESULTS)} anchors PASS")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(_main())
