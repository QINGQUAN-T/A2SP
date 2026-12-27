"""Fast stochastic smoke tests (SSA + network) against the frozen inventory law."""

from __future__ import annotations

import os
import pathlib
import sys

if os.environ.get("A2SP_TEST_INSTALLED") != "1":
    sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))

from a2sp.sim import network as netsim  # noqa: E402
from a2sp.sim import wellmixed as wm  # noqa: E402


def test_ssa_frozen_inventory() -> None:
    r = wm.gillespie_wellmixed(2.0, 1.0, N=4_000, eps=1e-3, seed=11)
    assert not r["truncated"]
    assert r["saturated"], "mu = 1 must saturate the ignorant pool"
    assert abs(r["x2"] - 2.0 / 3.0) < 0.06, r
    assert r["reach"] > 0.90, r


def test_ssa_second_point() -> None:
    r = wm.gillespie_wellmixed(0.5, 2.0, N=4_000, eps=1e-3, seed=12)
    assert not r["truncated"]
    assert abs(r["x2"] - 0.5 / 2.5) < 0.05, r


def test_network_smoke() -> None:
    adj = netsim.configuration_model(600, mean_degree=8.0, seed=5)
    r = netsim.network_ctmc(adj, 2.0, 1.0, eps=0.01, seed=7)
    assert not r["truncated"]
    assert r["events"] > 0 and 0.0 < r["reach"] <= 1.0
    assert abs(r["x2"] - 2.0 / 3.0) < 0.15, r


def test_natural_end_at_budget_is_not_truncated() -> None:
    full = wm.gillespie_wellmixed(2.0, 1.0, N=500, eps=0.02, seed=23)
    replay = wm.gillespie_wellmixed(2.0, 1.0, N=500, eps=0.02, seed=23, max_events=full["events"])
    assert not full["truncated"] and not replay["truncated"]
    assert replay["events"] == full["events"]

    adj = netsim.configuration_model(120, mean_degree=8.0, seed=31)
    full_net = netsim.network_ctmc(adj, 2.0, 1.0, eps=0.05, seed=37)
    replay_net = netsim.network_ctmc(adj, 2.0, 1.0, eps=0.05, seed=37, max_events=full_net["events"])
    assert not full_net["truncated"] and not replay_net["truncated"]
    assert replay_net["events"] == full_net["events"]


def test_nonfinite_rates_are_rejected() -> None:
    for engine in ("wellmixed", "network"):
        for bad in (float("inf"), float("nan")):
            try:
                if engine == "wellmixed":
                    wm.gillespie_wellmixed(bad, 1.0, N=100, eps=0.05)
                else:
                    netsim.network_ctmc([[], []], bad, 1.0, eps=0.05)
            except ValueError:
                continue
            raise AssertionError(f"{engine} accepted non-finite alpha={bad}")


if __name__ == "__main__":
    test_ssa_frozen_inventory()
    test_ssa_second_point()
    test_network_smoke()
    test_natural_end_at_budget_is_not_truncated()
    test_nonfinite_rates_are_rejected()
    print("5/5 simulation smoke tests PASS")
