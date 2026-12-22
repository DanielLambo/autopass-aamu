import math
import numpy as np
from autopass_sim.shield import z_threshold, alpha_from_z


def test_exact_close_to_mixture_and_below_strict():
    a = alpha_from_z(2.0)
    for V in (0.25, 1.25, 5.0, 100.0):
        e = z_threshold(V, "exact", alpha=a)
        assert abs(e - z_threshold(V, "mixture", alpha=a)) < 0.05
        assert e < z_threshold(V, "mixture", alpha=a, one_sided=False)


def test_exact_holds_at_worst_case_null():
    rng = np.random.default_rng(1); a = 0.05; s = 2.0
    z = np.array([z_threshold(n / s ** 2, "exact", alpha=a) for n in range(1, 201)])
    Z = rng.standard_normal((20000, 200)).cumsum(1) / np.sqrt(np.arange(1, 201))
    assert (Z >= z).any(1).mean() < a
