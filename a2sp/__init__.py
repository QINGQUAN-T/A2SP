"""a2sp — Asymmetric Two-Step Pairing (A2SP) framework toolkit.

One pairing kernel for domains sharing the two-step pairing structure. The kernel — the reduced trajectory equation
dY/dX = -1 + kappa*Y/X with its closed form — was first derived for the
reactive-intermediate polycondensation by Kihara, Komatsu, Takata & Endo
(Macromolecules 1999, 32, 4776-4783, Appendix Eq. (15); their kappa is the
kernel kappa used here). The toolkit implements that conceded core as a
chemistry-neutral building block and instantiates it in three domains:
step-growth polymerization (the kernel source, Tang), two-stage rumor
spreading (Tang, arXiv preprint), and two-station molecular machines
(effective kinetic gating; introduced in v0.2.0). Any system whose channel rates carry a common
carrier factor that cancels exactly in the reduced trajectory equations can
use this toolkit.
"""

__version__ = "0.2.1"
