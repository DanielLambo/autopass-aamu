"""Non-learned policies for sanity checks and as in-env baselines."""
from itertools import permutations
import math

import numpy as np
from autopass_sim.shield import z_threshold, variance_inflation, route_alpha, alpha_from_z
from .env import K


def random_policy(env, info):
    """Uniform over valid actions (uses the mask)."""
    return int(env.np_random.choice(np.flatnonzero(info["action_mask"])))


class RulePolicy:
    """Report 2's decision rule driven inside the env (roughly B2 with a square-on viewpoint):
    take doors in order of route length; go to the square-on commit-point viewpoint;
    dwell until the z-test decides (max `dwell_max` scans); PASS -> COMMIT, else REJECT.
    """

    def __init__(self, dwell_max=20, viewpoint=0):
        self.dwell_max, self.vp = dwell_max, viewpoint

    def __call__(self, env, info):
        mask = info["action_mask"]
        open_doors = env.open_doors()
        i = min(open_doors, key=lambda j: env.route[j][1])
        dec = env.ztest(i)
        if dec == "PASS" and mask[env.A_COMMIT + i]:
            return env.A_COMMIT + i
        if dec == "FAIL":
            return env.A_REJECT + i
        if not mask[env.A_DWELL]:                   # scan budget spent and no PASS -> reject
            return env.A_REJECT + i
        a_go = i * K + self.vp
        target = env.vp[i, self.vp]
        if target is not None and np.linalg.norm(target - env.pos) > 0.05 and mask[a_go]:
            self._dwell = 0
            return a_go
        self._dwell = getattr(self, "_dwell", 0) + 1
        return env.A_DWELL if self._dwell <= self.dwell_max else env.A_REJECT + i


def rollout(env, policy, seed, options=None):
    obs, info = env.reset(seed=seed, options=options)
    if hasattr(policy, "_dwell"):
        policy._dwell = 0
    R = C = 0.0
    traj = []
    while True:
        a = policy(env, info)
        obs, r, term, trunc, info = env.step(a)
        R += r; C += info["cost"]
        traj.append((a, round(r, 6), info["cost"]))
        if term or trunc:
            return dict(ret=R, cost=C, outcome=info["outcome"], steps=len(traj), path_len=info["path_len"],
                        sim_time=info["sim_time"], scans=info["scans"], shield_blocks=info["shield_blocks"],
                        traj=traj, final_obs=obs)


# ------------------------------------------------------------------ stronger baselines (Report 5)
def _phi(x):
    return 0.5 * math.erfc(-x / math.sqrt(2))


def pass_probability(env, i, d_view=1.2, horizon=(0, 5, 10, 20, 40)):
    """Probability that door i reaches a PASS within the horizon, and the sweeps that takes, from what the
    robot has measured so far. The fused margin after k more sweeps is Gaussian around today's value, and it
    must clear the bias bound plus the shield's threshold at that information level.
    Returns (p, sweeps); an unmeasured door gets the prior (0.6, 10)."""
    m, s, b, n = env._fused(env.doors[i])
    if n == 0:
        return 0.6, 10
    cfg = env.cfg
    infl = variance_inflation(cfg.ar1_phi)
    V0 = 1.0 / (s * s) / infl
    dv = 1.0 / env.model.sigma(d_view) ** 2 / infl
    a = route_alpha(alpha_from_z(cfg.z), cfg.n_route_features)
    best = (0.0, 0)
    for k in horizon:
        V = V0 + k * dv
        z = z_threshold(V, cfg.shield_mode, cfg.z, alpha=a, K=cfg.shield_K, n_tune=cfg.shield_n_tune,
                        sigma_ref=cfg.shield_sigma_ref)
        gap = m - b - z / math.sqrt(V)
        sd = math.sqrt(max(1 / V0 - 1 / V, 0.0))
        p = float(gap >= 0) if sd < 1e-9 else _phi(gap / sd)
        if p > best[0] + 0.05:
            best = (p, k)
    return best


class RuleStop(RulePolicy):
    """The rule plus a futility stop: leave a door once a PASS has become unlikely, instead of dwelling to
    the limit on an opening the bias bound has already made undecidable."""

    def __init__(self, p_min=0.10, **kw):
        super().__init__(**kw)
        self.p_min = p_min

    def _target(self, env):
        return min(env.open_doors(), key=lambda j: env.route[j][1])

    def __call__(self, env, info):
        i = self._target(env)
        if env.ztest(i) != "PASS" and env._fused(env.doors[i])[3] >= 3 and pass_probability(env, i)[0] < self.p_min:
            return env.A_REJECT + i
        return self._act(env, info, i)

    def _act(self, env, info, i):
        mask, dec = info["action_mask"], env.ztest(i)
        if dec == "PASS" and mask[env.A_COMMIT + i]:
            return env.A_COMMIT + i
        if dec == "FAIL" or not mask[env.A_DWELL]:
            return env.A_REJECT + i
        a_go, target = i * K + self.vp, env.vp[i, self.vp]
        if target is not None and np.linalg.norm(target - env.pos) > 0.05 and mask[a_go]:
            self._dwell = 0
            return a_go
        self._dwell = getattr(self, "_dwell", 0) + 1
        return env.A_DWELL if self._dwell <= self.dwell_max else env.A_REJECT + i


class ExpectedTime(RuleStop):
    """Rule-stop, but the next door is the first one of the visiting order with the least expected mission time
    (all orders of the open doors, independent PASS probabilities, `fail_s` if none passes)."""

    def __init__(self, fail_s=200.0, **kw):
        super().__init__(**kw)
        self.fail_s = fail_s

    def _target(self, env):
        doors, v = env.open_doors(), env.cfg.speed
        info = {}
        for i in doors:
            p, k = pass_probability(env, i)
            vp = env.vp[i, self.vp]
            vp = env.pos if vp is None else vp
            passed = env.ztest(i) == "PASS"
            info[i] = (1.0 if passed else p, 0.0 if passed else 0.5 * k, vp, passed,
                       np.linalg.norm(env.world.goal - vp) / v)
        best, arg = np.inf, doors[0]
        for order in permutations(doors):
            t, reach, J, pos = 0.0, 1.0, 0.0, env.pos
            for i in order:
                p, dwell, vp, passed, rest = info[i]
                if passed:
                    t += np.linalg.norm(vp - pos) / v
                else:
                    t += np.linalg.norm(vp - pos) / v + dwell
                J += reach * p * (t + rest)
                reach *= 1 - p
                pos = vp
            J += reach * (t + self.fail_s)
            if J < best - 1e-9:
                best, arg = J, order[0]
        return arg
