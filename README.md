# A2SP — Asymmetric Two-Step Pairing

**One pairing kernel for domains sharing the two-step pairing structure.**

`a2sp` is the reference implementation of the **Asymmetric Two-Step Pairing (A2SP)** framework — a minimal, exact structure for two-step processes in which every channel rate carries a common *carrier factor* (a partner pool: a fuel balance, a spreader pool, …) that cancels **exactly** in the reduced trajectory equations, leaving closed-form, fit-free laws in the asymmetry parameters alone.

- **Kernel provenance (attribution):** the reduced trajectory equation and its closed form were first derived for the reactive-intermediate polycondensation by Kihara, N.; Komatsu, S.; Takata, T.; Endo, T., *Macromolecules* **1999**, *32*, 4776–4783 (Appendix, Eq. (15); their κ is the kernel κ used here). The toolkit implements that conceded two-step core as a chemistry-neutral building block; the domain-specific terminal-state, distributional and design theory built on it is this project's own layer.
- **Kernel source (theory):** Q. Tang, *A Theory for Generalized AA+BB Step-Growth Polymerization: From Flory's Equal-Reactivity to Kinetic Symmetry-Breaking* (ChemRxiv preprint **10.26434/chemrxiv.15009468/v1**). The polymerization "two-site kinetic scheme" is the mathematical origin of the framework.
- **First application:** Q. Tang, *Terminal-state theorems for a two-stage Maki–Thompson rumor model: final size, stifler composition, and non-identifiability from pooled statistics* (preprint; **arXiv:2610.41206**).
- **Second application (v0.2.0):** two-station molecular machines with effective kinetic gating.
- **Citation line:** *Reference implementation of the A2SP framework introduced in [arXiv:2610.41206]; kernel: Kihara et al. (1999), conceded core; theory source: the generalized step-growth polymerization theory (ChemRxiv 10.26434/chemrxiv.15009468/v1).*

The same kernel serves any domain whose dynamics fit the two-step pairing structure — polymerization, rumor spreading, molecular machines, and by extension fields such as finance or management science (see *Extend A2SP to your domain* below).

## What's new in v0.2.1

- Clarified the domain-extension contract: a shared reduced trajectory does not by itself establish a domain-specific terminal theory. State definitions, ledgers, terminal rules, observable mappings, and independent anchors are now explicit requirements.
- Corrected machine-channel terminology: alpha > 1 is positive kinetic gating relative to a single site, whereas the primed and idle total rates cross at alpha = 2; terminal inventories are ensemble observables; r > 1 denotes fuel-rich complete conversion rather than fuel exhaustion.
- Hardened `alpha_invert`: the documented search interval is configurable (default 1e-6 to 1e6), no-root and multiple-root outcomes raise informative `ValueError`s, and roots outside the former 1e-3 to 1e4 grid are supported.
- Added finite-input and integration-control validation, corrected exact-budget natural termination flags in stochastic engines, and made every numeric anchor check fail properly under pytest as well as `run_tests.py`.

## What's new in v0.2.0

- **Third domain: molecular machines.** `a2sp/models/machine.py` instantiates the kernel for a two-station machine that captures fuel sequentially: priming changes the second-capture rate (α > 1 positive kinetic gating relative to one site, α < 1 auto-inhibition, α = 1 independent stations). The fuel pool is the carrier and cancels exactly; κ = α/2 as in the polymer family.
- Machine-specific exact laws: the **ensemble-averaged paused (primed) inventory** at fuel exhaustion `x1f = 2(1 − r − x0f)` with `x0f` solving the freezing equation `(1 − α)x0f + x0f^(α/2) = (2 − α)(1 − r)`, the **α-free complete-conversion branch** (r > 1: every machine completes while spare fuel remains), and the **gating inversion** `alpha_invert(x0f, r)` (including the α = 2 degenerate path).
- Kernel attribution documented in the code and metadata (`core/reduced.py`, `.zenodo.json`, `CITATION.cff`); CITATION.cff now carries the record DOI.
- New example `examples/ex3_machine.py` and an expanded machine regression suite, including shared-core identities, terminal laws, and inversion edge cases.

---

## The kernel in one equation

After the carrier factor cancels exactly, every A2SP trajectory obeys the one-parameter reduced law

$$\frac{dY}{dX} = -1 + \kappa\, \frac{Y}{X}, \qquad \kappa > 0,$$

with the **resonance line κ = 1** (exact logarithmic branch). Four instances of the same law:

| family | carrier | κ | resonance |
|---|---|---|---|
| step-growth polymerization (kernel source) | fuel balance [A] (consumed) | α/2 | α = 2 (log tail) |
| rumor, merged layer | spreader pool S (catalytic) | μ | μ = 1 (log-critical) |
| rumor, senior (re-activated) layer | spreader pool S | γ = α + μ | γ = 1 (log branch) |
| molecular machine, priming layer (v0.2.0) | free-fuel pool (consumed) | α/2 | α = 2 (log tail) |

Closed forms in this package: `b1(b0; α) = 2(b0^(α/2) − b0)/(2 − α)`, Carothers `X̄n = (1+r)/(1+r−2pB)`, terminal arrest `(1−α)b0f + b0f^(α/2) = (2−α)(1−r)`, frozen inventory `(x1, x2) = (μ, α)/(α+μ)`, fingerprint inversion `α = μ·x2/x1`, machine laws `x1f = 2(1−r−x0f)` with freezing equation and gating inversion (see `a2sp/models`).

> **Terminology:** *arrest* (the kernel paper's term) denotes the stoichiometric freezing of growth when the limiting A-groups are exhausted (r < 1) — every channel rate vanishes at once, trapping a **resumable** frozen state with a residual activated inventory (b0f, b1f > 0). It is deliberately **not** called "termination": in step-growth kinetics there is no termination reaction and no active center is destroyed (re-adding A-monomer resumes the reaction); "termination" is chain-growth vocabulary for a mechanistic destruction event. "Terminate(s)" appears only as an ordinary verb. In the machine family the same mathematics reads as **fuel-exhaustion pausing**: primed machines wait for fuel that never comes.

## Install (≈ 2 minutes)

```bash
git clone https://github.com/QINGQUAN-T/A2SP.git
cd A2SP
pip install -r requirements.txt   # everything: numpy + matplotlib (examples plot figures)
# or, library only (numpy alone; matplotlib is an optional extra):
pip install .
# (or `pip install a2sp` once on PyPI.)
```

## Quickstart — three examples, one command each

```bash
python examples/ex2_polymer.py     # kernel source: step-growth polymerization (~10 s)
python examples/ex1_rumor.py       # first application: rumor spreading (~40 s)
python examples/ex3_machine.py     # second application: molecular machines (~10 s)
```

Each example prints validation tables against published numbers, saves figures to `examples/output/`, and writes a results JSON with every random seed recorded. Add `--quick` for a seconds-long smoke run.

**What "works in 30 minutes" means (measured on a clean machine):** install ≈ 2 min; `python run_tests.py` ≈ 1 min (four regression suites); `ex2_polymer.py` ≈ 10 s; `ex3_machine.py` ≈ 10 s; `ex1_rumor.py` ≈ 1 min including figures. No external data downloads, no compilation, no accounts.

## What the examples show

- `ex2_polymer.py` — 8/8 PASS: Carothers, Flory, the X̄w dual-path anchor (721/239 = 3.016736…), the frozen-state anchor (α=3, r=0.9), ODE↔closed-form arrest agreement, and the real-time two-site ODE lying on the reduced curve to ~1e-10 (the carrier cancellation, verified).
- `ex3_machine.py` — 8/8 PASS: the machine channel reproduces the shared-core anchors identically (kernel identity x1(0.3025, α=1) = 0.495; frozen state α=3, r=0.9), the completion-at-freeze bookkeeping (p_f = r), the α-free complete-conversion branch (r = 1.4 → every machine completes), the gating inversion α = 3 recovered from the frozen idle fraction, and the two-station ODE on the reduced curve (carrier cancelled).
- `ex1_rumor.py` — 3/3 PASS: the frozen-inventory law (Theorem 2) is confirmed two independent ways — exact layer quadrature through the closed-form layers (agrees with the theorem to ~1e-12) and adaptive ODE integration with Richardson-validated convergence (<1e-9) — and well-mixed Gillespie SSA (N = 6×10⁴, pair self-correction) and a configuration-model network cascade (⟨k⟩ = 8) converge to the same terminal composition (x1, x2) = (μ, α)/(α+μ).

## Extend A2SP to your domain

For a **trajectory calculation**, derive the reduced law and supply its initial point and positive asymmetry parameter:

```python
from a2sp.core import reduced_solution, residual

# Derive dY/dX = -1 + kappa*Y/X from the channel rates.
kappa = ...  # positive finite asymmetry combination
Y = reduced_solution(X, kappa, X0, Y0)
dev = residual(kappa, X0, Y0, X_end)  # numerical RK4-vs-closed-form check
```

For a **new domain-specific terminal theory**, the trajectory alone is not sufficient. A valid adapter must also document:

1. the physical state variables, their normalization, initial condition, and admissible domain;
2. the common carrier factor and an explicit derivation of its cancellation;
3. the definition and rate normalization of kappa, including statistical factors;
4. the conservation ledger and the terminal, arrest, or complete-conversion criterion;
5. the mapping from model states to ensemble or single-entity observables, with finite-time and measurement limitations;
6. at least one anchor independent of simply calling `reduced_solution` again—for example a literature value, an independently integrated ODE, a stochastic simulation, or experimental data.

The three model files (`a2sp/models/polymer.py`, `a2sp/models/rumor.py`, `a2sp/models/machine.py`) are worked templates. Shared-kernel equality establishes implementation consistency, not independent physical validation. A consumed carrier (like [A] or fuel) and a catalytic carrier (like S) can lead to the same reduced trajectory while requiring different terminal ledgers and observables.

## Validation

Run both supported entry points:

```bash
python run_tests.py
python -m pytest -q
```

The four suites cover published numerical anchors, shared-kernel identities, machine-specific terminal laws and inversion edge cases, stochastic smoke tests, and robustness regressions. Every numeric check now asserts under pytest as well as under the table-printing runner. To test an installed wheel rather than the source checkout, set `A2SP_TEST_INSTALLED=1` before running pytest.

Validation has three distinct levels:

- **Implementation checks:** closed form versus RK4, conservation ledgers, input guards, and reproducible stochastic smoke tests.
- **Shared-kernel checks:** polymer, rumor, and machine adapters reproduce the same reduced trajectories where their definitions coincide. These checks detect adapter drift but do not independently prove the shared physics.
- **Published anchors:** numerical expectations transcribed from the author's manuscripts and the author's symer reproduction package. They are self-published cross-checks, not independent third-party or experimental verification.

Cross-validation target: [symer v0.1.3](https://github.com/QINGQUAN-T/symer) (Zenodo: 10.5281/zenodo.23282847) — the paper-specific reproduction package for the rumor paper. `symer` archives that paper's figures and data pipelines; `a2sp` is the portable framework core. They are independent and link to each other.

## Repository layout

```
a2sp/                 the package
  core/reduced.py     the reduced law dY/dX = -1 + κY/X (+ RK4 verification; Kihara attribution)
  core/integrate.py   small RK4 workhorse
  models/polymer.py   kernel source family (paper B closed forms)
  models/rumor.py     first application family (paper A closed forms + mean field)
  models/machine.py   second application family (v0.2.0: molecular machines, effective kinetic gating)
  sim/wellmixed.py    exact Gillespie SSA, pair self-correction (S−1)
  sim/network.py      configuration-model CTMC
tests/                anchors + machine channel + stochastic smoke + audit regressions
examples/             ex1_rumor.py, ex2_polymer.py, ex3_machine.py (one command each)
PUBLISH.md            maintainer checklist (GitHub + Zenodo release chain)
.github/workflows/    CI (Python 3.9–3.12)
```

## How to cite

See `CITATION.cff`. Please cite the toolkit's Zenodo record (concept DOI **10.5281/zenodo.23883288**, which always resolves to the latest release) together with the founding kernel paper (Kihara et al., Macromolecules 1999, 10.1021/ma981835l), the theory source (ChemRxiv preprint above) and/or the first application (arXiv:2610.41206).

## License

MIT — see `LICENSE`.
