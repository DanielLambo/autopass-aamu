"""One survey, many agents: the Record holds geometry, the query holds the profile."""
import pytest

from autopass_sim.mission import Config, Obs
from autopass_sim.survey import (Record, AGENTS, survey_feature, query, query_route,
                                 decisive_for_all)


class M:
    b_res, d_max, density, psi_safe = 0.5, 4.0, False, 12.5


def ob(m, sig=0.3, psi=0.0, trusted=True, geom_ok=True, d=1.0):
    return Obs(m=m, sig=sig, d=d, psi=psi, trusted=trusted, b=0.5, geom_ok=geom_ok)


CFG = Config(protocol="trusted")        # agent_w = 81.3 cm


def test_record_holds_geometry_not_a_verdict():
    r = survey_feature([ob(2.7)] * 4, CFG, M, feature_id="d1")
    assert r.measured and r.width_cm == pytest.approx(84.0)     # 81.3 + 2.7
    assert not hasattr(r, "outcome")                            # no verdict is stored
    assert r.n_trusted == 4 and r.V > 0


def test_one_survey_answers_every_agent_differently():
    """84 cm clear: fine for a walker, fine for ADA, not for a hospital bed."""
    r = survey_feature([ob(2.7)] * 9, CFG, M, feature_id="d1")
    assert query(r, "walker", CFG, M).outcome == "PASS"
    assert query(r, "manual-wheelchair", CFG, M).outcome == "PASS"
    assert query(r, "hospital-bed", CFG, M).outcome == "FAIL"


def test_querying_does_not_consume_the_record():
    r = survey_feature([ob(2.7)] * 9, CFG, M)
    first = query(r, "walker", CFG, M).outcome
    query(r, "hospital-bed", CFG, M)
    assert query(r, "walker", CFG, M).outcome == first          # still answerable
    assert r.measured


def test_a_query_states_its_own_requirement():
    r = survey_feature([ob(2.7)] * 9, CFG, M)
    v = query(r, "hospital-bed", CFG, M)
    assert v.requirement_cm == pytest.approx(106.7)
    assert v.margin_cm == pytest.approx(84.0 - 106.7)
    assert "106.7 cm" in v.sentence()


def test_an_unmeasurable_entry_stays_unmeasurable_for_everyone():
    r = survey_feature([ob(0.0, psi=28.0, trusted=False, geom_ok=False)], CFG, M)
    assert r.status == "bad_angle" and not r.measured
    for a in AGENTS:
        v = query(r, a, CFG, M)
        assert v.outcome == "FLAG" and v.reason == "bad_angle"


def test_decisive_for_all_finds_the_entries_worth_more_looking():
    """A margin decisive for one profile can sit inside the noise for another."""
    r = survey_feature([ob(AGENTS["ada-default"] - CFG.agent_w + 0.4, sig=0.8)] * 4, CFG, M)
    d = decisive_for_all(r, ["walker", "ada-default", "hospital-bed"], CFG, M)
    assert d["walker"] == "PASS" and d["hospital-bed"] == "FAIL"
    assert d["ada-default"] == "FLAG"            # the one that needed another look


def test_route_query_returns_one_verdict_per_opening():
    rs = [survey_feature([ob(m)] * 9, CFG, M, feature_id=i) for i, m in enumerate([5.0, -6.0, 5.0])]
    vs = query_route(rs, "ada-default", CFG, M)
    assert [v.outcome for v in vs] == ["PASS", "FAIL", "PASS"]
    from autopass_sim.explain import binding_feature
    assert binding_feature(vs).feature_id == 1


def test_agent_can_be_given_in_cm():
    r = survey_feature([ob(2.7)] * 9, CFG, M)
    assert query(r, 60.0, CFG, M).outcome == "PASS"
    assert query(r, 120.0, CFG, M).outcome == "FAIL"


# -------------------------------------------------- when has it looked enough?

from autopass_sim.survey import band, when_to_stop


def test_a_clear_opening_is_done_immediately():
    """Most openings sit nowhere near a profile boundary; the robot should not dwell."""
    r = survey_feature([ob(2.7)] * 4, CFG, M)        # 84.0 cm, nearest profile 2.4 cm away
    a = when_to_stop(r, ["ada-default", "walker"], CFG, M)
    assert a.action == "done" and not a.keep_looking and a.undecided == ()


def test_a_requirement_inside_the_bias_bound_is_irreducible():
    """sigma shrinks with scanning, b does not, so this can never be decided by looking."""
    r = survey_feature([ob(0.2, sig=0.05)] * 30, CFG, M)    # 81.5 cm, ADA at 81.3, b = 0.5
    a = when_to_stop(r, ["ada-default"], CFG, M)
    assert a.action == "irreducible" and a.nearest_gap_cm < a.floor_cm
    assert "tape measure" in a.reason


def test_scanning_cannot_beat_the_bias_floor():
    """However many sweeps, the band never closes past the bias bound."""
    few = survey_feature([ob(0.2, sig=0.3)] * 2, CFG, M)
    many = survey_feature([ob(0.2, sig=0.3)] * 200, CFG, M)
    assert band(many) < band(few)
    assert band(many) > many.bias_cm
    assert band(many) == pytest.approx(many.bias_cm, abs=0.15)   # converged onto the floor


def test_a_reachable_gap_says_how_many_more_sweeps():
    r = survey_feature([ob(2.0, sig=1.5)] * 2, CFG, M)
    a = when_to_stop(r, ["ada-default"], CFG, M)
    assert a.action == "continue" and a.keep_looking
    assert 0 < a.extra_sweeps < 1e4
    assert "sweeps" in a.reason


def test_the_prediction_is_roughly_right():
    """Scan the predicted number of extra sweeps and the entry should come out decided."""
    r = survey_feature([ob(2.0, sig=1.5)] * 2, CFG, M)
    a = when_to_stop(r, ["ada-default"], CFG, M)
    n = 2 + int(a.extra_sweeps) + 1
    after = when_to_stop(survey_feature([ob(2.0, sig=1.5)] * n, CFG, M), ["ada-default"], CFG, M)
    assert after.action == "done"


def test_a_budget_converts_continue_into_stop():
    r = survey_feature([ob(2.0, sig=1.5)] * 2, CFG, M)
    assert when_to_stop(r, ["ada-default"], CFG, M, max_sweeps=0).action == "irreducible"


def test_an_unmeasurable_entry_is_not_a_scanning_problem():
    r = survey_feature([ob(0.0, psi=28.0, trusted=False, geom_ok=False)], CFG, M)
    a = when_to_stop(r, ["ada-default"], CFG, M)
    assert a.action == "unmeasurable" and a.reason == "bad_angle"
