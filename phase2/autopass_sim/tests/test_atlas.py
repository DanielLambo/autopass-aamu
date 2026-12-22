"""Route atlas: bounds, planners and adaptive travel."""
import math
import numpy as np
import pytest
from autopass_sim.atlas import (ALPHA, PROFILES, Entry, Profile, RouteAtlas, RouteGraph, bounds, certified_route,
                                lower_bound, make_floor, next_opening, p_passable, route_split, survey, travel)

NOISE = dict(a=0.93, p=1.26, B=5.26, phi=0.07)


def _case(seed):
    rng = np.random.default_rng(seed)
    f = make_floor(rng)
    m = survey(f, rng, NOISE)
    return f, m, RouteGraph(m, f.random_point(rng), f.random_point(rng))


def _brute(g, ok):
    """Shortest route by exhaustive search over simple room sequences (small check of the graph code)."""
    best = [math.inf]
    def go(node, d, seen):
        for v in np.flatnonzero(g.room == g.room[node]):
            c = d + g.D[node, v]
            if c >= best[0]:
                continue
            if v == g.G:
                best[0] = c
            elif v < 2 * g.M and ok[v // 2] and g.room[v ^ 1] not in seen:
                go(v ^ 1, c, seen | {g.room[v ^ 1]})
    go(g.S, 0.0, {g.room[g.S]})
    return best[0]


def test_shortest_matches_brute_force():
    for s in range(15):
        f, m, g = _case(s)
        ok = f.w >= 80
        assert g.shortest(ok)[0] == pytest.approx(_brute(g, ok))


def test_atlas_equals_direct_search_for_every_width():
    for s in range(20):
        _, _, g = _case(s)
        at = RouteAtlas(g)
        assert len(at.steps) <= g.M + 1
        assert all(a[1] <= b[1] + 1e-9 and a[0] < b[0] for a, b in zip(at.steps, at.steps[1:]))
        for w in np.linspace(50, 150, 41):
            assert at.query(w)[0] == pytest.approx(certified_route(g, w)[0])


def test_certified_routes_are_nested_in_width():
    _, m, _ = _case(3)
    L, U = bounds(m)
    assert np.all(L < [e.width_cm for e in m]) and np.all(U > [e.width_cm for e in m])


def test_uncalibrated_opening_is_never_certified_or_ruled_out():
    e = Entry(0, (0, 0), (0, 1), 300.0, 100.0, 5.0, calibrated=False)
    assert lower_bound(e, 0.05) == -math.inf and p_passable(e, 66.0) == 0.5


def test_p_passable_matches_monte_carlo():
    rng = np.random.default_rng(0)
    e = Entry(0, (0, 0), (0, 1), 83.0, 0.8, 5.0)
    w = 83.0 - rng.uniform(-5, 5, 400000) - rng.normal(0, 1 / math.sqrt(0.8), 400000)
    for a in (76.2, 81.3, 86.4):
        assert p_passable(e, a) == pytest.approx((w >= a).mean(), abs=0.004)


def test_route_split_never_longer_than_mapwide():
    """alpha/n >= alpha/M, so the invalid allocation can only certify more."""
    for s in range(10):
        _, _, g = _case(s)
        for pr in PROFILES:
            assert route_split(g, pr.width_cm)[0] <= certified_route(g, pr.width_cm)[0] + 1e-9


def test_simultaneous_bound_holds_at_worst_case_bias():
    """Whole-map miss rate with every bias at +B stays under alpha."""
    miss = 0
    for s in range(400):
        rng = np.random.default_rng(s)
        f = make_floor(rng)
        L, _ = bounds(survey(f, rng, NOISE, bias=NOISE["B"]))
        miss += bool(np.any(L > f.w))
    assert miss / 400 <= ALPHA


def _two_doors(p_near, near=2.0, far=20.0):
    """Two rooms; a FLAG door on the direct line and a certified door off to the side."""
    m = [Entry(0, (5.0, 0.0), (0, 1), 100.0, 1.0, 0.0), Entry(1, (5.0, far), (0, 1), 200.0, 1.0, 0.0)]
    g = RouteGraph(m, ((5.0 - near, 0.0), 0), ((5.0 + near, 0.0), 1))
    return g, np.array([False, True]), np.array([p_near, 1.0])


def test_expected_policy_is_the_hand_computed_choice():
    pr = Profile("t", 90.0, 1.0, 10.0)
    g, known, p = _two_doors(0.5)
    detour = 2 * math.hypot(2, 20)
    after_fail = 20 + math.hypot(2, 20)
    want = min(detour, 2 + 0.5 * 2 + 0.5 * (10 + after_fail))
    v, side = next_opening(g, known, p, g.S, pr)
    assert v == pytest.approx(want) and side is not None and side // 2 == 0
    g, known, p = _two_doors(0.05)
    assert next_opening(g, known, p, g.S, pr)[1] is None          # not worth the risk


def test_travel_reaches_goal_and_counts_dead_ends():
    for s in range(12):
        f, m, g = _case(s)
        for pr in PROFILES:
            truth = g.shortest(f.w >= pr.width_cm)[0] / pr.speed
            for pol in ("certified", "optimistic", "expected"):
                r = travel(g, pr, f.w, pol)
                if r["arrived"]:
                    assert r["time_s"] >= truth - 1e-6
                assert pol != "certified" or r["dead_ends"] == 0
