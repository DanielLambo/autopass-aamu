"""Commit-test thresholds.

Reports 2 and 3 commit to a door when the fused margin clears a fixed multiple of its
standard error:

    PASS if  m_hat - b >= z * sigma_m,  z = 2

and claim P(wrong PASS) <= Phi(-z) = 2.3% per decision. That bound is for a *single*
look. The robot tests after every sweep and stops the first time the test passes, so
the error compounds (Armitage, McPherson & Rowe 1969, doi:10.2307/2343787). Measured in
simulation at the worst-case null, the fixed rule reaches ~11.6% after 20 looks with
independent sweeps and ~30% with lag-1 correlation 0.3.

This module replaces the constant z with a threshold that is a function of the evidence
collected so far, so the error bound holds at every stopping time.

Setup.  With  z_i = w + beta_i + eps_i,  |beta_i| <= B_i,  eps_i sub-Gaussian(sigma_i):

    S_t = sum_i (z_i - w_A - B_i) / sigma_i^2        [1/cm]
    V_t = sum_i 1 / sigma_i^2                        [1/cm^2]   = 1 / sigma_m^2

Under the unsafe null (w <= w_A) and any admissible bias, S_t is sub-Gaussian with
variance process V_t, since Var(S_t) = sum sigma_i^2 / sigma_i^4 = V_t.  S_t / V_t is
exactly the fused (m_hat - b) the existing code already computes.

Modes
  fixed        z = const (Report 2/3 behaviour; the default, so nothing changes unless asked)
  bonferroni   z = Phi^-1(1 - alpha/K), valid for at most K pre-declared looks
  mixture      z_t = u(V_t)/sqrt(V_t), anytime-valid for any number of looks
  exact        one-sided (half-normal) mixture. With one_sided=True, "mixture" is the two-sided
               boundary at 2*alpha, whose one-sided error is only guaranteed to be at most alpha
               plus half the chance of crossing both sides. "exact" removes that gap, and its
               multiplier differs by under 0.001 (Report 5.1)

The mixture boundary is the sub-Gaussian conjugate (normal) mixture of Robbins (1970),
as given by Howard, Ramdas, McAuliffe & Sekhon (2021), Ann. Statist. 49(2), Eq. 14
(doi:10.1214/20-AOS1991):

    u_alpha(v) = sqrt( (v + rho) * ln( (v + rho) / (rho * alpha^2) ) )

    P( exists t >= 1 : S_t >= u_alpha(V_t) ) <= alpha

In one line: mixing exp(lam*S - lam^2*V/2) over lam ~ N(0, 1/rho) gives the nonnegative
supermartingale M_t = sqrt(rho/(V_t+rho)) * exp(S_t^2 / (2(V_t+rho))) with M_0 <= 1, and
Ville's inequality finishes it.

NOTE (verify before the manuscript): Eq. 14 and Props. 3 and 6 were read through an
automatic summary of the paper's full text, not the typeset paper. Check the equation
and the Lambert-W tuning relation against the published version before citing them.

Two-sided vs one-sided.  Eq. 14 is the two-sided boundary.  Used at alpha it is
conservative for our one-sided question; their Prop. 6 gives a one-sided boundary that is
nearly the two-sided one at 2*alpha, which is what mode "mixture" uses by default
(one_sided=True).  Set one_sided=False for the strictly conservative version.
"""
from __future__ import annotations

import math

__all__ = ["z_threshold", "rho_from_tuning", "alpha_from_z", "variance_inflation",
           "route_alpha", "route_error_bound", "MODES"]

MODES = ("fixed", "bonferroni", "mixture", "exact")


def alpha_from_z(z: float) -> float:
    """Nominal one-sided error of a fixed-z rule: Phi(-z).  z=2 -> 0.02275."""
    return 0.5 * math.erfc(z / math.sqrt(2.0))


def _probit(p: float) -> float:
    """Phi^-1(p) by bisection on erfc.  Avoids a scipy dependency in the sim core."""
    if not 0.0 < p < 1.0:
        raise ValueError(f"probit needs 0 < p < 1, got {p}")
    lo, hi = -40.0, 40.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if 0.5 * math.erfc(-mid / math.sqrt(2.0)) < p:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def _lambert_wm1(x: float) -> float:
    """Lower branch W_{-1}(x) for x in (-1/e, 0).  Newton on w*exp(w) = x."""
    if not -1.0 / math.e < x < 0.0:
        raise ValueError(f"W_-1 needs -1/e < x < 0, got {x}")
    w = math.log(-x) - math.log(-math.log(-x))     # standard asymptotic start
    for _ in range(100):
        ew = math.exp(w)
        f = w * ew - x
        step = f / (ew * (w + 1.0) - (w + 2.0) * f / (2.0 * w + 2.0))
        w -= step
        if abs(step) < 1e-14 * max(1.0, abs(w)):
            break
    return w


def rho_from_tuning(n_tune: float, sigma_ref: float, alpha: float) -> float:
    """rho that makes the mixture boundary tightest after `n_tune` sweeps of quality `sigma_ref`.

    rho carries the units of the variance process (1/cm^2), so the tuning point is given
    as a sweep count at a reference per-sweep sigma in cm, not as a bare number:

        m = n_tune / sigma_ref^2          information after n_tune such sweeps
        m / rho = -W_{-1}(-alpha^2 / e) - 1        (Howard et al. 2021, Prop. 3)

    Being off by orders of magnitude costs little: u(v)/sqrt(v) grows very slowly past the
    tuned point, so prefer a conservatively low n_tune.
    """
    if n_tune <= 0 or sigma_ref <= 0:
        raise ValueError("n_tune and sigma_ref must be positive")
    m = n_tune / (sigma_ref ** 2)
    return m / (-_lambert_wm1(-(alpha ** 2) / math.e) - 1.0)


def _u_mixture(v: float, rho: float, alpha: float) -> float:
    """Normal-mixture boundary, Howard et al. (2021) Eq. 14."""
    return math.sqrt((v + rho) * math.log((v + rho) / (rho * alpha * alpha)))


def _x_exact(v: float, rho: float, alpha: float) -> float:
    """x = s/sqrt(v+rho) solving 2*sqrt(rho/(v+rho))*exp(x^2/2)*Phi(x) = 1/alpha.

    Mixing exp(lam*S - lam^2*V/2) over lam ~ |N(0, 1/rho)| gives the left side, a
    supermartingale for every mean <= 0 because lam >= 0; Ville's inequality finishes it.
    """
    c = math.log(1.0 / (2.0 * alpha)) + 0.5 * math.log((v + rho) / rho)
    lo, hi = 0.0, math.sqrt(2.0 * (c + 1.0)) + 1.0
    for _ in range(100):
        x = 0.5 * (lo + hi)
        if 0.5 * x * x + math.log(0.5 * math.erfc(-x / math.sqrt(2.0))) < c:
            lo = x
        else:
            hi = x
    return hi


def z_threshold(V: float, mode: str = "fixed", z: float = 2.0, alpha: float | None = None,
                K: int = 20, n_tune: float = 5.0, sigma_ref: float = 2.0,
                one_sided: bool = True) -> float:
    """Multiplier to apply to sigma_m for the PASS / FAIL test, given information V = 1/sigma_m^2.

    `alpha` defaults to Phi(-z), so every mode is compared at the same nominal per-decision
    error as the Report 2/3 rule.
    """
    if mode not in MODES:
        raise ValueError(f"mode must be one of {MODES}, got {mode!r}")
    if mode == "fixed":
        return z
    a = alpha_from_z(z) if alpha is None else alpha
    if not 0.0 < a < 0.5:
        raise ValueError(f"alpha must be in (0, 0.5), got {a}")
    if mode == "bonferroni":
        if K < 1:
            raise ValueError("K must be >= 1")
        return _probit(1.0 - a / K)
    # mixture
    if not V > 0:
        return float("inf")           # no evidence yet: nothing can pass
    if mode == "exact":
        rho = rho_from_tuning(n_tune, sigma_ref, 2.0 * a)
        return _x_exact(V, rho, a) * math.sqrt((V + rho) / V)
    a_eff = 2.0 * a if one_sided else a
    rho = rho_from_tuning(n_tune, sigma_ref, a_eff)
    return _u_mixture(V, rho, a_eff) / math.sqrt(V)


def variance_inflation(phi: float) -> float:
    """Variance inflation factor for an AR(1) sequence with lag-1 correlation phi.

    Var(mean of n) -> (sigma^2 / n) * (1 + phi) / (1 - phi) as n grows, so dividing the
    per-sweep information by this factor is the same as using an effective sample size
    n_eff = n * (1 - phi) / (1 + phi).

    Dr. Fu's guidance gives the equicorrelated form Var = (sigma^2/n)[1 + (n-1)rho]; that is
    the other limit, appropriate for an error shared across a whole dwell rather than a
    decaying temporal correlation. The bias bound B already carries errors of that kind,
    which never average down.

    Caveat: AR(1) increments are not martingale differences, so inflating the variance does
    not by itself transfer the confidence-sequence proof. It is verified empirically in S1
    (holds at phi = 0.3 and 0.6). The rigorous alternative is to batch sweeps over several
    correlation lengths and treat batch means as the observations.
    """
    if not -1.0 < phi < 1.0:
        raise ValueError(f"phi must be in (-1, 1), got {phi}")
    return (1.0 + phi) / (1.0 - phi)


# --------------------------------------------------------------------------- routes

def route_alpha(alpha: float, n_features: int) -> float:
    """Per-feature error budget so that a whole ROUTE is certified at level `alpha`.

    A route is passable only if *every* opening on it is, so the route's claim is a
    conjunction (Dr. Fu's guidance, section 4: Acc(tau, A) = AND over features). A rule
    that is wrong at most alpha of the time per feature is wrong far more often than that
    over a route: the chance of at least one wrong PASS on n features runs up to
    1 - (1 - alpha)^n, which for alpha = Phi(-2) and n = 6 is about 13%, not 2.3%.

    Bonferroni (alpha / n) is the allocation used here. The Sidak allocation
    1 - (1 - alpha)^(1/n) is slightly tighter but needs the per-feature errors to be
    independent, and they are not: every feature is measured by the same robot through the
    same calibration, so a calibration error moves all of them together. Bonferroni needs
    no independence assumption and costs very little at these n.

    The result is meant to be passed to `z_threshold` as its `alpha`, which gives a bound
    valid over repeated looks AND over the features of the route at once.
    """
    if n_features < 1:
        raise ValueError("a route has at least one feature")
    if not 0.0 < alpha < 0.5:
        raise ValueError(f"alpha must be in (0, 0.5), got {alpha}")
    return alpha / n_features


def route_error_bound(alpha_per_feature: float, n_features: int, allocated: bool = False) -> float:
    """Worst-case probability that a certified route contains an impassable feature.

    allocated=False: each feature was tested at `alpha_per_feature` with no route
    correction, so the route bound is 1 - (1 - alpha)^n -- what the naive rule actually
    delivers. allocated=True: the budget was already split, so the bound is alpha itself.
    """
    if n_features < 1:
        raise ValueError("a route has at least one feature")
    if allocated:
        return alpha_per_feature
    return 1.0 - (1.0 - alpha_per_feature) ** n_features
