"""Example 3 — molecular machines: the second application of the A2SP kernel.

Run:  python examples/ex3_machine.py          (~10 s)
      python examples/ex3_machine.py --quick

What it shows
-------------
1. Three domains, one core: a two-station molecular machine (capture fuel,
   then fire the gated second capture) reduces to the SAME kernel as the
   polymer family — kappa = alpha/2 — with the fuel pool as the carrier.
   alpha > 1: positive kinetic gating relative to the intrinsic single-site rate;
   alpha < 1: auto-inhibition; alpha = 1: independent stations (Flory limit).
   The primed and idle total rates cross only at alpha = 2.
2. Fuel-poor freezing (r < 1): fuel exhaustion traps a resumable frozen
   population with a measurable paused (primed) inventory x1f = 2(1-r-x0f),
   x0f solving (1 - alpha) x0f + x0f**(alpha/2) = (2 - alpha)(1 - r).
3. Fuel-rich complete conversion (r > 1): every machine completes its pass
   with spare fuel remaining, and the terminal state is alpha-independent.
4. Effective kinetic-gating inversion: the ensemble frozen idle fraction x0f reads alpha
   back out (alpha_invert), including the alpha = 2 degenerate path.
5. The real-time two-station ODE lies on the reduced closed-form curve (the
   carrier cancellation, verified) and converges to the closed-form frozen
   state.

Outputs: printed tables + examples/output/ex3_machine.png + ex3_machine_results.json.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

if os.environ.get("A2SP_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from a2sp.core import integrate, reduced_solution  # noqa: E402
from a2sp.models import machine as mac  # noqa: E402

OUT = Path(__file__).resolve().parent / "output"
R = 0.9  # fuel-poor: freezing demonstration (fuel per capture site)
R_RICH = 1.4  # fuel-rich: complete-conversion demonstration


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--quick", action="store_true")
    args = ap.parse_args()
    alphas = [0.5, 2.0, 3.0] if args.quick else [0.5, 1.0, 2.0, 3.0, 10.0]

    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.0, 4.4))

    # ---- panel A: primed trajectories + freeze endpoints -------------------
    x0 = np.logspace(-3, 0, 400)
    for a in alphas:
        x1 = mac.primed_trajectory(x0, a)
        ax1.plot(x0, x1, lw=1.8, label=f"$\\alpha={a}$")
    for a in alphas:
        if abs(a - 2.0) < 1e-9:
            continue
        st = mac.terminal_frozen(a, R)
        ax1.plot(st["x0f"], st["x1f"], "o", color="black", ms=5)
    ax1.set_xlim(1, 0)  # the fuel burns right -> left
    ax1.set_xlabel("$x_0$ (idle machines)")
    ax1.set_ylabel("$x_1$ (primed / paused machines)")
    ax1.set_title(f"Primed trajectories, freeze at $r={R}$ (dots)")
    ax1.legend(frameon=False, fontsize=8)

    # ---- panel B: real-time ODEs — freezing vs complete conversion ----------
    a = 3.0
    ts, Y = integrate(
        lambda t, y: mac.two_station_rhs(t, y, a, R), [1.0, 0.0], 0.0, 200.0, 40_000
    )
    _, Yr = integrate(
        lambda t, y: mac.two_station_rhs(t, y, a, R_RICH), [1.0, 0.0], 0.0, 200.0, 40_000
    )
    st = mac.terminal_frozen(a, R)
    ax2.plot(ts, Y[:, 1], lw=1.8, label=r"$x_1(\tau)$, freeze ($r=0.9$)")
    ax2.axhline(st["x1f"], ls=":", color="gray")
    ax2.plot(ts, 1.0 - Yr[:, 0] - Yr[:, 1], lw=1.8, ls="--", label=r"$x_2(\tau)$, complete conversion ($r=1.4$)")
    ax2.plot(ts, Yr[:, 1], lw=1.2, ls="--", color="gray", label=r"$x_1(\tau)$, complete conversion")
    ax2.set_xlabel(r"$\tau = 2k N_{\mathrm{mach}} t$")
    ax2.set_ylabel("fraction")
    ax2.set_title(f"Two-station kinetics, $\\alpha={a}$: freeze vs complete conversion")
    ax2.legend(frameon=False, fontsize=8)
    dx0 = abs(Y[-1, 0] - st["x0f"])
    dx1 = abs(Y[-1, 1] - st["x1f"])
    x2_end = float(1.0 - Yr[-1, 0] - Yr[-1, 1])

    # ---- carrier-cancellation check: the real-time ODE trajectory must lie --
    # exactly on the reduced closed-form curve x1 = f(x0; alpha) — that is the
    # statement that the fuel carrier sigma has cancelled (shared core).
    curve_dev = float(
        max(
            abs(y1 - float(reduced_solution(x0v, a / 2.0, 1.0, 0.0)))
            for x0v, y1 in zip(Y[:, 0], Y[:, 1])
        )
    )

    fig.tight_layout()
    OUT.mkdir(parents=True, exist_ok=True)
    fig.savefig(OUT / "ex3_machine.png", dpi=150)

    # ---- anchors -----------------------------------------------------------
    print("=" * 72)
    print("Machine-channel regression anchors (shared core + machine laws)")
    print("=" * 72)
    inv = mac.alpha_invert(st["x0f"], R)
    checks = [
        ("kernel identity x1(0.3025, a=1)", mac.primed_trajectory(0.3025, 1.0), 0.495, 1e-12),
        ("frozen x0f (a=3, r=0.9) [shared anchor]", st["x0f"], 0.05676, 5e-6),
        ("frozen x1f (a=3, r=0.9) [shared anchor]", st["x1f"], 0.08648, 5e-6),
        ("completion at freeze == r", mac.completion(st["x0f"], st["x1f"]), R, 1e-12),
        ("complete-conversion x2f (a=3, r=1.4)", x2_end, 1.0, 5e-3),
        ("gating inversion a=3 (from frozen x0f)", inv, 3.0, 1e-6),
        ("ODE endpoint x1 vs frozen state", Y[-1, 1], st["x1f"], 5e-3),
        ("reduced-curve max dev (carrier cancelled)", curve_dev, 0.0, 1e-7),
    ]
    failed = 0
    for name, got, want, tol in checks:
        ok = abs(got - want) <= tol
        failed += 0 if ok else 1
        print(f"  [{'PASS' if ok else 'FAIL'}] {name:<44} got {got: .8g}  want {want: .8g}")

    payload = {
        "r": R,
        "r_rich": R_RICH,
        "ode_endpoint": {"x0": float(Y[-1, 0]), "x1": float(Y[-1, 1])},
        "frozen_closed_form": {k: float(v) for k, v in st.items()},
        "exhaustion_x2_end": x2_end,
        "alpha_inverted": float(inv),
        "reduced_curve_max_dev": curve_dev,
        "anchors": {name: {"got": float(g), "want": float(w)} for name, g, w, _ in checks},
    }
    (OUT / "ex3_machine_results.json").write_text(
        json.dumps(
            payload,
            indent=1,
            default=lambda o: bool(o) if isinstance(o, np.bool_) else float(o),
        )
    )
    print(f"  saved {OUT / 'ex3_machine.png'} and ex3_machine_results.json")
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
