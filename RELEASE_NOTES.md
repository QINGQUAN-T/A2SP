# A2SP v0.2.1

This corrective release preserves the v0.2.0 public models and examples while clarifying the limits of cross-domain reuse and hardening the public API.

## Scientific and documentation corrections

- Reframed the toolkit as one pairing kernel for domains that explicitly satisfy the two-step pairing structure.
- Separated trajectory reuse from domain-specific terminal theories. The extension guide now requires state definitions, carrier-cancellation derivation, kappa normalization, conservation ledgers, terminal criteria, observable mappings, and independent anchors.
- Corrected machine-channel language:
  - alpha > 1 denotes positive kinetic gating relative to the intrinsic single-site rate; primed and idle total rates cross at alpha = 2.
  - terminal inventories are ensemble-averaged population fractions, not single-molecule observables.
  - r > 1 denotes fuel-rich complete conversion with spare fuel, not fuel exhaustion.
  - the reduced model provides effective kinetic gating, not independent evidence of structural allostery or microscopic directionality.
- Clarified that shared-kernel tests are implementation checks, not independent third-party or experimental validation.

## Code corrections

- `alpha_invert` now supports a configurable search interval (default 1e-6 to 1e6), handles roots beyond the former grid, validates its controls, and raises informative `ValueError`s for no-root and multiple-root cases instead of leaking `IndexError`.
- `reduced_solution` avoids intermediate overflow from extreme `x/x0` ratios by using logarithmic differences and rejects non-finite array inputs.
- `reduced_rk4` and `integrate` validate non-finite values, integration endpoints, integer step counts, and recording controls consistently.
- `terminal_composition_ode` validates seeding, time horizon, tolerance, and round controls before integration.
- Stochastic engines reject non-finite rates, report the realized seed count, and no longer mark a natural termination as truncated when the event budget equals exactly the natural event count.
- Polymer reachability and Carothers inputs use explicit physical domains; the numerical reachability message no longer implies a physical conversion cap.
- The two reduced-time RHS docstrings explain why their legacy `k` arguments do not alter the reduced trajectory.

## Tests and packaging

- Every anchor `check()` now asserts numeric mismatches under pytest as well as the table-printing runner.
- Added regressions for no-root and out-of-old-grid inversion, non-finite controls, extreme-but-finite rescaling, natural termination at budget, and the assertion behavior itself.
- Added `dev = ["pytest>=7"]` and an `A2SP_TEST_INSTALLED=1` mode for installed-package testing.
- CI now runs the complete pytest suite after installation, not only an import smoke test.
- Release metadata and maintainer instructions are synchronized at version 0.2.1.
