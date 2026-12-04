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
