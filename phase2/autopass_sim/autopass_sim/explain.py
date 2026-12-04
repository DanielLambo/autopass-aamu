"""Why the robot said what it said.

The pipeline computes everything needed to justify a verdict and then returns one word.
This keeps the numbers and turns them into a sentence.

The useful part is FLAG. "I am not sure" has causes that need opposite responses:

  borderline   the opening really is near the requirement and the margin sits inside the
               measurement error. No amount of further looking settles it. Send a person
               with a tape measure.
  bad_angle    never got square enough to the opening for the measurement to be trusted.
  occluded     the angle was fine but both jambs were never visible at once.

The last two are about the robot's vantage point, not the door, and the robot fixes them
itself by moving. Collapsing all three into "FLAG" throws that away.

What this module will not do is attribute a measurement to construction the robot cannot
see. The door stop is occluded at every angle -- that is the whole reason the bias bound
exists -- so "narrow because the stop is deep" would be a claim about something never
observed. Explanations here attribute to measured geometry only.
"""
from dataclasses import dataclass, field

__all__ = ["Verdict", "describe", "binding_feature", "describe_route"]

REASONS = ("measured", "clears", "too_narrow", "borderline", "bad_angle", "occluded", "no_view")
#  "measured" = fused but no agent applied yet (a survey record); the rest are decided


@dataclass
class Verdict:
    outcome: str = "FLAG"             # PASS | FAIL | FLAG
    reason: str = "no_view"           # one of REASONS
    width_cm: float = float("nan")    # measured clear width
    requirement_cm: float = float("nan")
    margin_cm: float = float("nan")   # width - requirement, calibrated
    bias_cm: float = 0.0              # bound on systematic error; never averages down
    sigma_cm: float = float("nan")    # standard error of the fused estimate
    z: float = float("nan")           # evidence multiplier the shield demanded
    V: float = float("nan")           # information collected, 1/sigma^2
    n_obs: int = 0
    n_trusted: int = 0
    best_psi: float = float("nan")    # squarest view achieved, deg
    best_d: float = float("nan")      # distance of that view, m
    psi_safe: float = float("nan")    # angle the model will trust, deg
    O: float = 0.0
    feature_id: object = None

    @property
    def needs_a_human(self):
        """True when more looking cannot settle it and someone should measure by hand."""
        return self.reason == "borderline"

    @property
    def needs_a_better_view(self):
        """True when the robot can fix this itself by repositioning."""
        return self.reason in ("bad_angle", "occluded", "no_view")

    def sentence(self):
        return describe(self)


def _cm(x):
    return f"{x:.1f} cm"


def describe(v):
    """One plain sentence for a verdict, in the numbers the robot actually measured."""
    where = "" if v.feature_id is None else f"Opening {v.feature_id}: "
    if v.reason == "measured":
        return (f"{where}{_cm(v.width_cm)} ± {_cm(v.sigma_cm)} clear. "
                f"No agent applied yet.")
    if v.reason == "clears":
        return (f"{where}PASS — {_cm(v.width_cm)} clear against a {_cm(v.requirement_cm)} "
                f"requirement. Clears by {_cm(v.margin_cm)}, which is outside the "
                f"{_cm(v.bias_cm + v.z * v.sigma_cm)} of error I have to allow.")
    if v.reason == "too_narrow":
        return (f"{where}FAIL — {_cm(v.width_cm)} clear against a {_cm(v.requirement_cm)} "
                f"requirement. Short by {_cm(-v.margin_cm)}, and the shortfall is larger "
                f"than my error allowance.")
    if v.reason == "borderline":
        return (f"{where}NOT SURE — {_cm(v.width_cm)} ± {_cm(v.sigma_cm)} against a "
                f"{_cm(v.requirement_cm)} requirement. The margin is inside my measurement "
                f"error, so looking again will not settle it. This one needs a tape measure.")
    if v.reason == "bad_angle":
        return (f"{where}NOT SURE — no trustworthy view. The squarest I managed was "
                f"{v.best_psi:.0f}° off the opening's normal and I only trust "
                f"{v.psi_safe:.0f}° or less. Not a hard opening, a bad vantage point.")
    if v.reason == "occluded":
        return (f"{where}NOT SURE — I got square enough ({v.best_psi:.0f}°) but never saw "
                f"both sides of the opening at once. Something was in the way.")
    return f"{where}NOT SURE — never got a look at this one."


def binding_feature(verdicts):
    """The feature that decides a route: the first that fails, else the least certain.

    A route is only as passable as its worst opening, so this is the one worth acting on.
    """
    if not verdicts:
        return None
    for v in verdicts:
        if v.outcome == "FAIL":
            return v
    unsure = [v for v in verdicts if v.outcome == "FLAG"]
    if unsure:
        return min(unsure, key=lambda v: abs(v.margin_cm) if v.margin_cm == v.margin_cm else -1)
    return min(verdicts, key=lambda v: v.margin_cm)


def describe_route(verdicts):
    """Plain summary of a route, naming the opening that decides it."""
    n = len(verdicts)
    if n == 0:
        return "No openings on this route."
    b = binding_feature(verdicts)
    if all(v.outcome == "PASS" for v in verdicts):
        tight = min(verdicts, key=lambda v: v.margin_cm)
        return (f"Route passable — all {n} openings clear. Tightest is opening "
                f"{tight.feature_id} at {_cm(tight.width_cm)}, "
                f"{_cm(tight.margin_cm)} to spare.")
    where = f"opening {b.feature_id}" if b.feature_id is not None else "one opening"
    head = ("Route not passable" if b.outcome == "FAIL" else "Route not certified")
    return f"{head} — {where} of {n} decides it. {describe(b)}"
