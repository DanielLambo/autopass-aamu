"""Information audit of the Report 3/4 simulator.

A. Can the true door width be read from the policy's input?  Solve w = 2 (|dx| - tan(psi)(r + dy)) from the
   first observation (one sweep, before any trusted measurement), with r fixed at its mean over frames.
B. Did the trained policy use it?  Run v2-A as in Report 3 but compute the psi feature from a nominal 90 cm
   opening (features only; sensing, trust gate and shield untouched).
C. Can a policy win without measuring?  Under the agent-centred width generator exactly one door is clearly
   wide, so elimination works. Report how often a passable door exists in each generator.

Run: python tools/report5/leak_audit.py            (about 1 min on 2 cores)
"""
import json, os, sys
os.environ.setdefault("OMP_NUM_THREADS", "1")
from dataclasses import replace
from multiprocessing import Pool
import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
from autopass_rl.env import AutoPassEnv, OBS_GLOBAL, OBS_DOOR     # noqa: E402
from autopass_rl.robot_env import RobotEnv                        # noqa: E402
from autopass_rl.evaluate import load_agent, run_episode          # noqa: E402
from autopass_sim.sensor import view_geometry                     # noqa: E402

R_MEAN = 0.041          # m, mean rabbet over the generator's steel and wood frames
OUT = "results/report5/leaks"


class NominalPsi(AutoPassEnv):
    def _obs(self):
        o = super()._obs()
        for i, d in enumerate(self.doors):
            o[OBS_GLOBAL + i * OBS_DOOR + 5] = view_geometry(replace(d, w=0.90), self.pos)[1] / 90
        return o


def _line(f):
    """One observation of one door gives w/2 + tan(psi) r = |dx| - tan(psi) dy. Returns (tan psi, rhs) or None."""
    psi = f[5] * 90
    if not 0 < psi < 89:
        return None
    t = np.tan(np.radians(float(psi)))
    return t, abs(float(f[2])) * 10 - t * float(f[3]) * 10


def decode(seed):
    """Width of every door from the policy input alone: from one observation (r = mean frame) and from the
    observations of two poses (w and r both solved). The second pose is reached by walking to door 0's far
    viewpoint. No measured width is used."""
    env = AutoPassEnv(); o1, info = env.reset(seed=seed)
    a = next((a for a in (2, 1, 0, 7, 6, 5) if info["action_mask"][a]), None)
    o2 = env.step(a)[0] if a is not None else o1
    out = []
    for i, d in enumerate(env.doors):
        L = [_line(o[OBS_GLOBAL + i * OBS_DOOR:][:OBS_DOOR]) for o in (o1, o2)]
        n0 = float(o1[OBS_GLOBAL + i * OBS_DOOR + 7])
        one = 200 * (L[0][1] - R_MEAN * L[0][0]) if L[0] else np.nan
        two = np.nan
        if L[0] and L[1] and abs(L[0][0] - L[1][0]) > 0.05:
            r = (L[0][1] - L[1][1]) / (L[0][0] - L[1][0]); two = 200 * (L[0][1] - r * L[0][0])
        out.append((one, two, d.w * 100, env.w_A, n0))
    return out


def policy_job(a):
    torch.set_num_threads(1)
    cls, s, seeds = a
    env = {"legacy": AutoPassEnv, "nominal": NominalPsi}[cls](shield=True)
    ag = load_agent(f"results_rl/v2/A_mask_budget_s{s}/agent.pt")
    return [dict(run_episode(env, ag, k), seed_=k, cls=cls, s=s, n=len(env.doors)) for k in seeds]


def exists_job(a):
    w, seed = a
    env = RobotEnv(widths=w, detect=False, geom="true", noise=dict(a=1, p=1, B=5, phi=0)); env.reset(seed=seed)
    return w, len(env.passable()), len(env.doors)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with Pool(2) as pool:
        d = np.array([x for r in pool.map(decode, range(5000, 5600), chunksize=20) for x in r])
        res = dict(A=dict(doors=len(d), measured_before_first=float((d[:, 4] > 0).mean())))
        for c, name in ((0, "one_observation"), (1, "two_observations")):
            g = d[np.isfinite(d[:, c])]; err = np.abs(g[:, c] - g[:, 2])
            res["A"][name] = dict(n=len(g), median_err_cm=float(np.median(err)), p95_err_cm=float(np.percentile(err, 95)),
                                  verdict_correct=float(((g[:, c] >= g[:, 3]) == (g[:, 2] >= g[:, 3])).mean()))
        jobs = [(c, s, range(k, k + 25)) for c in ("legacy", "nominal") for s in range(3) for k in range(5000, 5300, 25)]
        E = [e for r in pool.imap_unordered(policy_job, jobs) for e in r]
        res["B"] = {c: {m: float(np.mean([f(e) for e in E if e["cls"] == c])) for m, f in
                        dict(success=lambda e: e["outcome"] == "success", timeout=lambda e: e["outcome"] == "timeout",
                             scans_per_door=lambda e: e["scans"] / e["n"], time_s=lambda e: e["time_s"]).items()} | dict(n=900)
                    for c in ("legacy", "nominal")}
        key = {(e["cls"], e["s"], e["seed_"]): (e["outcome"], e["scans"], round(e["time_s"], 6)) for e in E}
        res["B"]["episodes_changed"] = sum(key["legacy", s, k] != key["nominal", s, k] for s in range(3) for k in range(5000, 5300))
        X = pool.map(exists_job, [(w, s) for w in ("agent", "independent") for s in range(5000, 5600)], chunksize=20)
        res["C"] = {w: dict(n=600, any_passable=float(np.mean([p > 0 for g, p, _ in X if g == w])),
                            passable_share=float(sum(p for g, p, _ in X if g == w) / sum(n for g, _, n in X if g == w)))
                    for w in ("agent", "independent")}
    json.dump(res, open(OUT + "/leaks.json", "w"), indent=1); print(json.dumps(res, indent=1))
