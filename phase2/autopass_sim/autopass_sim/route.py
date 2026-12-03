"""Route-level passability: certify a whole path, not one opening.

Reports 1-3 ask whether the robot can measure *a door*. That is the sensing layer, not
the question anyone outside robotics asks. The question a facilities office asks is
whether a given person can get from A to B, and a route is passable only if every
opening on it is:

    Acc(tau, A) = AND over features E_i on tau of P(E_i, A)        [guidance, section 4]

The statistical consequence is the point. A commit test that is wrong at most alpha of
the time *per feature* is wrong up to 1 - (1 - alpha)^n of the time over an n-feature
route -- about 13% for the z = 2 rule over six openings, against the 2.3% the rule
advertises. So a robot "95% sure about every door" is not 95% sure about the trip, and
nothing in the per-door literature has had to confront that, because nothing was
certifying routes.

`shield.route_alpha` splits the budget across features; this module runs routes and
scores them.

Composition. A route here is a sequence of single-wall worlds traversed in order, so the
existing world generator, sensing model and mission executor are reused unchanged and the
Report 2 / Report 3 reproductions are untouched. A route's verdict is the conjunction of
its segments' verdicts.
"""
from dataclasses import dataclass, field

from .mission import run_mission

__all__ = ["RouteResult", "run_route", "score_routes"]


@dataclass
class RouteResult:
    outcome: str = ""                 # certified | unsafe | unresolved | no_route
    n_features: int = 0
    segments: list = field(default_factory=list)   # the per-segment mission Results
    time: float = 0.0
    path_len: float = 0.0
    dwell_scans: int = 0
    unsafe_features: int = 0

    @property
    def certified(self):
        """True when the robot claims the whole route is passable for the agent."""
        return self.outcome in ("certified", "unsafe")   # it committed all the way through

    @property
    def wrong(self):
        """A certified route that actually contains an impassable feature."""
        return self.outcome == "unsafe"


def run_route(worlds, cfg, model, rng):
    """Traverse `worlds` in order under one agent profile; stop at the first failure.

    The route is certified only if the robot committed its way through every segment.
    It is `unsafe` if any commit was to a feature the agent cannot actually pass -- that
    is the event the route-level error budget is supposed to bound.
    """
    res = RouteResult(n_features=len(worlds))
    for w in worlds:
        seg = run_mission(w, cfg, model, rng)
        res.segments.append(seg)
        res.time += seg.time
        res.path_len += seg.path_len
        res.dwell_scans += seg.dwell_scans
        if seg.outcome == "unsafe":
            res.unsafe_features += 1
        if seg.outcome not in ("success", "unsafe"):
            res.outcome = "unresolved" if seg.outcome == "no_route" else seg.outcome
            return res
    res.outcome = "unsafe" if res.unsafe_features else "certified"
    return res


def score_routes(results):
    """Summary of a batch of routes: how often a certified route was wrong, and its cost."""
    n = len(results)
    if n == 0:
        return {}
    cert = [r for r in results if r.certified]
    wrong = [r for r in results if r.wrong]
    return dict(
        routes=n,
        certified=len(cert) / n,
        route_error=len(wrong) / n,                                  # over all attempted routes
        error_given_certified=(len(wrong) / len(cert)) if cert else float("nan"),
        unresolved=sum(r.outcome == "unresolved" for r in results) / n,
        mean_time=sum(r.time for r in results) / n,
        mean_scans=sum(r.dwell_scans for r in results) / n,
    )
