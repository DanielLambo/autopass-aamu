"""A survey is agent-independent. A verdict is not.

Up to now the agent was baked in at measurement time -- `Obs` stores `est - agent_w`, so
one walk of a building answers for one wheelchair, and a walker, a hospital bed or a
delivery robot each need their own walk. That is a verdict machine.

A map is the other shape. Walk once, store what was measured about each opening and how
well it was seen, and apply an agent profile when somebody asks:

    survey:  observations ------> Record(width, sigma, bias, information, provenance)
    query:   Record + profile --> PASS / FAIL / NOT SURE, with its reasons

Nothing in a Record depends on who is asking, so one survey serves every profile, now and
later. That is what makes an indoor accessibility map a thing you can build and then query,
rather than a thing you rebuild per user.

It also raises a question the single-agent version never had to answer: **when should the
robot stop looking, if it does not know who will ask?** A margin that is decisive for a
walker can be inside the noise for a wheelchair. `decisive_for_all` finds those entries;
an agent-agnostic stopping rule is the obvious next piece of work and is not here yet.

What a Record deliberately does NOT hold: a pass/fail. Storing a verdict would freeze one
agent's answer into the map and lose the uncertainty that lets a later query state its own
confidence.
"""
from dataclasses import dataclass, field, replace

from .mission import _fuse, _threshold
from .explain import describe, binding_feature

__all__ = ["Record", "AGENTS", "survey_feature", "query", "query_route", "decisive_for_all",
           "band", "StopAdvice", "when_to_stop"]

# Clear-width requirements in cm. ADA 404.2.3 is 32 in = 81.3 cm; the rest are typical
# published figures and should be replaced with the profiles the study actually adopts.
AGENTS = {
    "ada-default": 81.3,
    "manual-wheelchair": 76.2,
    "power-wheelchair": 86.4,
    "walker": 66.0,
    "hospital-bed": 106.7,
}


@dataclass
class Record:
    """What a survey stores about one opening. No agent, no verdict."""
    feature_id: object = None
    width_cm: float = float("nan")     # fused clear-width estimate
    sigma_cm: float = float("nan")     # standard error of that estimate
    bias_cm: float = 0.0               # bound on systematic error; never averages down
    V: float = float("nan")            # information collected, 1/sigma^2
    z: float = float("nan")            # shield multiplier at that information
    n_obs: int = 0
    n_trusted: int = 0
    best_psi: float = float("nan")     # squarest view achieved, deg
    best_d: float = float("nan")
    status: str = "measured"           # measured | bad_angle | occluded | no_view
    _v: object = field(default=None, repr=False)   # the fused verdict, for querying

    @property
    def measured(self):
        return self.status == "measured"


def survey_feature(obs, cfg, model, feature_id=None):
    """Fuse observations of one opening into a Record, applying no agent profile."""
    v = _fuse(obs, cfg, model, feature_id)
    return Record(feature_id=feature_id, width_cm=v.width_cm, sigma_cm=v.sigma_cm,
                  bias_cm=v.bias_cm, V=v.V, z=v.z, n_obs=v.n_obs, n_trusted=v.n_trusted,
                  best_psi=v.best_psi, best_d=v.best_d,
                  status="measured" if v.reason == "measured" else v.reason, _v=v)


def query(record, agent, cfg, model=None):
    """Answer one agent profile from a stored Record. `agent` is a name in AGENTS or cm."""
    w = AGENTS[agent] if isinstance(agent, str) else float(agent)
    if record._v is None:
        raise ValueError("this Record carries no measurement to query")
    return _threshold(replace(record._v), cfg, model, agent_w=w)


def query_route(records, agent, cfg, model=None):
    """Answer a whole route for one agent: a verdict per opening, worst one first."""
    return [query(r, agent, cfg, model) for r in records]


def decisive_for_all(record, agents, cfg, model=None):
    """Which profiles this entry already answers, and which it leaves unresolved.

    An entry decisive for every profile is finished. One decisive for some is where an
    agent-agnostic stopping rule would have kept the robot looking a little longer.
    """
    out = {}
    for a in agents:
        try:
            out[a] = query(record, a, cfg, model).outcome
        except ValueError:
            out[a] = "FLAG"
    return out


# ------------------------------------------------------- when has it looked enough?

def band(record):
    """Half-width of the indecision band around the measured width, in cm.

    An entry is undecided for an agent exactly when that agent's requirement falls inside
    it: |w_hat - w_a| < b + z*sigma. Scanning shrinks sigma. It does not shrink b.
    """
    return record.bias_cm + record.z * record.sigma_cm


@dataclass
class StopAdvice:
    action: str = "continue"       # done | irreducible | continue | unmeasurable
    reason: str = ""
    nearest_agent: object = None   # the profile that decides whether to keep looking
    nearest_gap_cm: float = float("nan")   # |w_hat - w_a| for it
    band_cm: float = float("nan")
    floor_cm: float = float("nan")         # the band's limit as sigma -> 0, i.e. the bias bound
    extra_sweeps: float = float("nan")     # predicted sweeps still needed, if reachable
    undecided: tuple = ()

    @property
    def keep_looking(self):
        return self.action == "continue"


def when_to_stop(record, agents=None, cfg=None, model=None, max_sweeps=None):
    """Should the robot keep scanning this opening, not knowing who will query it?

    Three cases, and which one holds is a fact about the measurement, not a tuning knob:

    done          the nearest requirement lies outside the band, so every profile already
                  has a decisive answer. Most openings are nowhere near a profile
                  boundary, so this fires at once and the robot moves on.
    irreducible   the nearest requirement lies within the bias bound. sigma shrinks with
                  scanning and b does not, so the band can never close past b: no amount
                  of further looking will decide it. Stop now and flag it for a person --
                  scanning here is strictly wasted effort.
    continue      the target sigma < (d - b)/z is reachable, and extra_sweeps says roughly
                  how many more it takes, so "keep looking" can be weighed against the
                  rest of the survey instead of being open-ended.

    The prediction treats z as fixed: it varies only between about 3.1 and 3.4 across the
    useful range of information, so the error in extra_sweeps is small next to the
    variation between viewpoints.
    """
    agents = list(AGENTS) if agents is None else list(agents)
    reqs = {a: (AGENTS[a] if isinstance(a, str) else float(a)) for a in agents}
    if not record.measured:
        return StopAdvice(action="unmeasurable", reason=record.status, undecided=tuple(agents))

    w, b, z, sig = record.width_cm, record.bias_cm, record.z, record.sigma_cm
    nearest = min(reqs, key=lambda a: abs(w - reqs[a]))
    d = abs(w - reqs[nearest])
    unresolved = tuple(a for a in agents if abs(w - reqs[a]) < b + z * sig)

    if not unresolved:
        return StopAdvice("done", "every profile already has a decisive answer",
                          nearest, d, b + z * sig, b, 0.0, ())
    if d <= b:
        return StopAdvice("irreducible",
                          "the nearest requirement is inside the bias bound, which scanning "
                          "cannot shrink; this one needs a tape measure or a new viewpoint",
                          nearest, d, b + z * sig, b, float("inf"), unresolved)

    # reachable: how much more information closes the band past the nearest requirement?
    sig_target = (d - b) / z
    V_target = 1.0 / (sig_target ** 2)
    per_sweep_var = (record.n_trusted / record.V) if record.V > 0 and record.n_trusted else float("nan")
    extra = max(0.0, (V_target - record.V) * per_sweep_var)
    if max_sweeps is not None and extra > max_sweeps:
        return StopAdvice("irreducible",
                          f"would need about {extra:.0f} more sweeps, over the budget of {max_sweeps}",
                          nearest, d, b + z * sig, b, extra, unresolved)
    return StopAdvice("continue", f"about {extra:.0f} more sweeps closes it for every profile",
                      nearest, d, b + z * sig, b, extra, unresolved)
