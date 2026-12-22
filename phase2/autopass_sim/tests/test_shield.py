"""Shield thresholds: defaults unchanged, mixture never fires early, and the bound holds."""
import math
import numpy as np
import pytest

from autopass_sim.shield import (z_threshold, rho_from_tuning, alpha_from_z,
                                 variance_inflation, MODES)
from autopass_sim.world import make_world
from autopass_sim.mission import Config


def test_default_is_report3_behaviour():
    """Nothing changes unless shield_mode is set: the default is the fixed z = 2 rule."""
    assert Config().shield_mode == "fixed"
    assert Config().ar1_phi == 0.0
    for V in (0.1, 1.0, 10.0, 100.0):
        assert z_threshold(V, "fixed", z=2.0) == 2.0
    assert variance_inflation(0.0) == 1.0


def test_alpha_matches_fixed_rule():
    assert alpha_from_z(2.0) == pytest.approx(0.02275, abs=1e-5)


def test_bonferroni_matches_probit():
    from scipy.stats import norm                       # test-only dependency
    a = alpha_from_z(2.0)
    for K in (1, 5, 20, 100):
        assert z_threshold(1.0, "bonferroni", K=K) == pytest.approx(norm.isf(a / K), abs=1e-6)
    assert z_threshold(1.0, "bonferroni", K=1) == pytest.approx(2.0, abs=1e-6)


@pytest.mark.parametrize("mode", ["bonferroni", "mixture"])
def test_never_fires_earlier_than_fixed(mode):
    """A valid shield must be at least as strict as the rule it replaces, at every V."""
    for V in np.logspace(-3, 3, 200):
        assert z_threshold(float(V), mode, z=2.0) >= 2.0


def test_mixture_needs_evidence():
    assert math.isinf(z_threshold(0.0, "mixture"))


def test_rho_tuning_is_unit_consistent():
    """rho lives in information units, so halving sigma_ref must quadruple it."""
    a = alpha_from_z(2.0)
    r1 = rho_from_tuning(5.0, 2.0, a)
    r2 = rho_from_tuning(5.0, 1.0, a)
    assert r2 == pytest.approx(4.0 * r1, rel=1e-9)
    assert rho_from_tuning(10.0, 2.0, a) == pytest.approx(2.0 * r1, rel=1e-9)


def test_mixture_is_tightest_near_its_tuning_point():
    """u(v)/sqrt(v) should bottom out near the information the boundary was tuned for."""
    n_tune, sigma_ref = 5.0, 2.0
    V_tune = n_tune / sigma_ref ** 2
    zs = {V: z_threshold(V, "mixture", n_tune=n_tune, sigma_ref=sigma_ref)
          for V in (V_tune / 8, V_tune / 2, V_tune, V_tune * 2, V_tune * 8)}
    assert zs[V_tune] == min(zs.values())
    assert zs[V_tune * 8] - zs[V_tune] < 0.5          # grows slowly: mistuning is cheap


def test_mixture_bound_holds_under_repeated_looks():
    """The point of the exercise: the fixed rule leaks under optional stopping, the mixture does not."""
    rng = np.random.default_rng(7)
    n_trials, n_max, sigma = 20_000, 40, 1.0
    x = rng.standard_normal((n_trials, n_max)) * sigma      # worst-case null: true margin == bias bound
    S = np.cumsum(x, axis=1) / sigma ** 2
    V = np.arange(1, n_max + 1) / sigma ** 2
    fixed = (S / np.sqrt(V) >= 2.0).any(1).mean()
    mix = np.zeros(n_max)
    for j, v in enumerate(V):
        mix[j] = z_threshold(float(v), "mixture")
    mixture = (S / np.sqrt(V) >= mix).any(1).mean()
    assert fixed > 0.10, f"expected the fixed rule to leak badly, got {fixed:.4f}"
    assert mixture <= alpha_from_z(2.0), f"mixture exceeded its own bound: {mixture:.4f}"


def test_variance_inflation_matches_effective_sample_size():
    for phi in (0.0, 0.3, 0.6, 0.9):
        assert variance_inflation(phi) == pytest.approx((1 + phi) / (1 - phi))
    with pytest.raises(ValueError):
        variance_inflation(1.0)


def test_bad_mode_rejected():
    with pytest.raises(ValueError):
        z_threshold(1.0, "handwave")
    assert set(MODES) == {"fixed", "bonferroni", "mixture", "exact"}


def test_stress_worlds_are_all_but_one_too_narrow():
    agent_w = 0.813
    for seed in range(20):
        w = make_world(np.random.default_rng(seed), "room", agent_w=agent_w, stress=True)
        narrow = [d.w for d in w.doors if d.w < agent_w]
        assert len(narrow) == len(w.doors) - 1
        assert all(agent_w - d - 1e-9 <= 0.02 for d in narrow)   # within 2 cm: decidable only by noise


def test_seeded_worlds_still_reproduce():
    a = [d.w for d in make_world(np.random.default_rng(3), "corridor").doors]
    b = [d.w for d in make_world(np.random.default_rng(3), "corridor").doors]
    assert a == b


# --------------------------------------------------------------------- route level

def test_route_alpha_splits_the_budget():
    from autopass_sim.shield import route_alpha, route_error_bound
    a = alpha_from_z(2.0)
    assert route_alpha(a, 1) == a                      # one feature: unchanged
    assert route_alpha(a, 6) == pytest.approx(a / 6)
    with pytest.raises(ValueError):
        route_alpha(a, 0)


def test_naive_route_error_is_much_worse_than_per_feature():
    """The number the pivot rests on: per-door 2.3% is ~13% over a six-door route."""
    from autopass_sim.shield import route_error_bound
    a = alpha_from_z(2.0)
    assert route_error_bound(a, 1) == pytest.approx(a)
    six = route_error_bound(a, 6)
    assert six == pytest.approx(1 - (1 - a) ** 6)
    assert 0.12 < six < 0.14
    assert six > 5 * a


def test_allocation_restores_the_route_bound():
    from autopass_sim.shield import route_alpha, route_error_bound
    a = alpha_from_z(2.0)
    for n in (1, 2, 6, 12):
        per = route_alpha(a, n)
        assert route_error_bound(per, n) <= a + 1e-12   # union bound holds with room to spare


def test_route_budget_makes_the_threshold_stricter():
    """A route of n features must demand more evidence per feature, in every mode."""
    from autopass_sim.shield import route_alpha
    a = alpha_from_z(2.0)
    for mode in ("bonferroni", "mixture"):
        z1 = z_threshold(2.0, mode, alpha=route_alpha(a, 1))
        z6 = z_threshold(2.0, mode, alpha=route_alpha(a, 6))
        assert z6 > z1


def test_route_default_is_single_feature():
    assert Config().n_route_features == 1
