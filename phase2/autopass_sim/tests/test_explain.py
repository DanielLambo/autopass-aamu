"""Verdicts carry their reasons, and the three kinds of FLAG stay apart."""
import numpy as np
import pytest

from autopass_sim.mission import Config, Obs, _decide, _verdict
from autopass_sim.explain import Verdict, describe, binding_feature, describe_route, REASONS


class M:
    """Minimal stand-in for ObsModel; _verdict must not need more than the rule does."""
    b_res, d_max, density, psi_safe = 0.5, 4.0, False, 12.5


def ob(m, sig=0.2, psi=0.0, trusted=True, geom_ok=True, d=1.0):
    return Obs(m=m, sig=sig, d=d, psi=psi, trusted=trusted, b=0.5, geom_ok=geom_ok)


def test_decide_still_returns_the_old_triple():
    """The wrapper must not have changed under the existing callers."""
    obs = [ob(0.6)] * 4
    out, m, O = _decide(obs, Config(protocol="trusted"), M)
    assert out == "FLAG" and m == pytest.approx(0.6)


def test_pass_explains_itself_in_measured_numbers():
    v = _verdict([ob(5.0)] * 4, Config(protocol="trusted"), M, feature_id=3)
    assert (v.outcome, v.reason) == ("PASS", "clears")
    assert v.width_cm == pytest.approx(86.3)       # 81.3 + 5.0
    s = v.sentence()
    assert "Opening 3" in s and "86.3 cm" in s and "81.3 cm" in s
    assert not v.needs_a_human and not v.needs_a_better_view


def test_fail_reports_the_shortfall():
    v = _verdict([ob(-5.0)] * 4, Config(protocol="trusted"), M)
    assert (v.outcome, v.reason) == ("FAIL", "too_narrow")
    assert "Short by 5.0 cm" in v.sentence()


def test_borderline_flag_asks_for_a_human_not_another_look():
    v = _verdict([ob(0.6)] * 4, Config(protocol="trusted"), M)
    assert (v.outcome, v.reason) == ("FLAG", "borderline")
    assert v.needs_a_human and not v.needs_a_better_view
    assert "tape measure" in v.sentence()


def test_bad_angle_flag_is_about_the_robot_not_the_door():
    """No view was square enough: the robot fixes this by moving, not by asking a person."""
    obs = [ob(0.0, psi=28.0, trusted=False, geom_ok=False),
           ob(0.0, psi=23.0, trusted=False, geom_ok=False)]
    v = _verdict(obs, Config(protocol="trusted"), M)
    assert (v.outcome, v.reason) == ("FLAG", "bad_angle")
    assert v.needs_a_better_view and not v.needs_a_human
    assert v.best_psi == 23.0
    s = v.sentence()
    assert "23°" in s and "12" in s


def test_occluded_flag_is_distinguished_from_bad_angle():
    """Angle was fine, both jambs never visible at once -- a different problem."""
    obs = [ob(0.0, psi=4.0, trusted=False, geom_ok=True)]
    v = _verdict(obs, Config(protocol="trusted"), M)
    assert (v.outcome, v.reason) == ("FLAG", "occluded")
    assert "in the way" in v.sentence()


def test_no_view_at_all():
    v = _verdict([], Config(protocol="trusted"), M)
    assert (v.outcome, v.reason) == ("FLAG", "no_view")
    assert v.n_obs == 0


def test_every_reason_renders():
    for r in REASONS:
        s = describe(Verdict(reason=r, width_cm=80.0, requirement_cm=81.3, margin_cm=-1.3,
                             sigma_cm=0.5, bias_cm=0.5, z=2.0, best_psi=20.0, psi_safe=12.5))
        assert isinstance(s, str) and len(s) > 20


def test_route_names_the_opening_that_decides_it():
    cfg = Config(protocol="trusted")
    vs = [_verdict([ob(9.0)] * 4, cfg, M, feature_id=i) for i in (1, 2)]
    vs.insert(1, _verdict([ob(-6.0)] * 4, cfg, M, feature_id=99))
    assert binding_feature(vs).feature_id == 99
    s = describe_route(vs)
    assert "opening 99" in s and "3" in s          # 1 of 3 openings decides it


def test_a_fail_outranks_a_flag_as_the_binding_feature():
    cfg = Config(protocol="trusted")
    flag = _verdict([ob(0.6)] * 4, cfg, M, feature_id="A")
    fail = _verdict([ob(-6.0)] * 4, cfg, M, feature_id="B")
    assert binding_feature([flag, fail]).feature_id == "B"


def test_all_clear_route_reports_the_tightest():
    cfg = Config(protocol="trusted")
    vs = [_verdict([ob(9.0)] * 4, cfg, M, feature_id="wide"),
          _verdict([ob(4.0)] * 4, cfg, M, feature_id="tight")]
    s = describe_route(vs)
    assert "passable" in s and "tight" in s


def test_geom_ok_defaults_true_for_old_callers():
    assert Obs(m=0.0, sig=1.0, d=1.0, psi=0.0, trusted=True).geom_ok is True
