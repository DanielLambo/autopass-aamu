"""Why the RL policy lost its edge, and what beats the rule. All runs use fixed episode seeds, paired.

diag    v2-A (Report 3 weights) and the rule in the Report 4 setting, turning on one part of the measured noise
        at a time (sigma, bias bound, correlation), plus v2-A with its bias feature put back in the trained range.
final   rule, two stronger baselines, v2-A zero-shot and the two retrained policies, in both information settings.
Both report the ceiling: episodes where at least one door can be certified even with endless sweeps.

python tools/report5/rl_eval.py diag --procs 4;  python tools/report5/rl_eval.py final --procs 4
"""
import argparse, json, os, sys
for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(v, "1")
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "../..")
sys.path[:0] = [ROOT, os.path.dirname(os.path.abspath(__file__))]
from autopass_rl.env import OBS_GLOBAL, OBS_DOOR                              # noqa: E402
from autopass_rl.evaluate import load_agent                                   # noqa: E402
from autopass_rl.policies import RulePolicy, RuleStop, ExpectedTime           # noqa: E402
from autopass_rl.robot_env import RobotEnv                                    # noqa: E402
from rl_configs import CONFIGS, NOISE                                         # noqa: E402

OUT = "results/report5/rl"
SIM = dict(a=1.0, p=0.0, B=0.5, phi=0.0)      # flat stand-in for the Report 3 sensor: 1 cm floor, 0.5 cm bias bound
DIAG = {"none": SIM, "sigma": dict(SIM, a=NOISE["a"], p=NOISE["p"]), "bias": dict(SIM, B=NOISE["B"]),
        "phi": dict(SIM, phi=NOISE["phi"]), "all": NOISE}
RULES = {"rule": RulePolicy, "rule+stop": RuleStop, "expected-time": ExpectedTime}


def agent_action(ag, obs, mask, fix_bias):
    if fix_bias:
        obs = obs.copy(); obs[OBS_GLOBAL + 10::OBS_DOOR][:3] = np.minimum(obs[OBS_GLOBAL + 10::OBS_DOOR][:3], 0.6)
    with torch.no_grad():
        q = ag.pi(torch.as_tensor(obs[None, :ag.n_obs]))[0].masked_fill(~torch.as_tensor(mask), -torch.inf)
    return int(torch.argmax(q))


def job(a):
    torch.set_num_threads(1)
    tag, envkw, pol, path, seeds = a
    env = RobotEnv(shield=True, **envkw)
    out = []
    for s in seeds:
        obs, info = env.reset(seed=s)
        P = RULES[pol]() if pol in RULES else load_agent(path)
        res, goable, passable = env.resolvable(), 0, info["passable"]
        while True:
            act = P(env, info) if pol in RULES else agent_action(P, obs, info["action_mask"], pol.endswith("fixb"))
            goable += act < env.A_DWELL
            obs, r, term, trunc, info = env.step(act)
            if term or trunc:
                break
        B = env.noise["B"]
        n = {d.id: sum(o.trusted for o in env.memory[d.id]) for d in env.doors}
        dead = [d.id for d in env.doors if abs(d.w * 100 + env._meas[d.id][0] - env.w_A) < B]
        out.append(dict(tag=tag, policy=pol, path=path or "", seed=s, outcome=info["outcome"], scans=info["scans"],
                        time_s=info["sim_time"], path_m=info["path_len"], n_doors=len(env.doors), gotos=goable,
                        cap=bool(res), passable=bool(passable), swept=sum(n.values()),
                        swept_undecidable=sum(n[k] for k in dead)))
    return out


def boot(x, rng, n=2000):
    x = np.asarray(x, float)
    return [float(np.percentile(x[rng.integers(0, len(x), (n, len(x)))].mean(1), q)) for q in (2.5, 97.5)]


def summarise(ep, ref="rule"):
    rng, rows = np.random.default_rng(0), []
    ep["ok"] = (ep.outcome == "success").astype(float)
    ep["right"] = ((ep.outcome == "success") | ((ep.outcome == "flag") & ~ep.passable)).astype(float)
    ep["spd"] = ep.scans / ep.n_doors
    for (tag, pol), g in ep.groupby(["tag", "policy"], sort=False):
        per = g.groupby("seed")[["ok", "right", "spd", "time_s", "gotos"]].mean()        # average training seeds first
        r = ep[(ep.tag == tag) & (ep.policy == ref)].groupby("seed")[["ok", "right", "spd", "time_s", "gotos"]].mean()
        row = dict(tag=tag, policy=pol, episodes=int(len(per)), runs=int(g.path.nunique()),
                   ceiling=float(g.cap.mean()), unsafe=float((g.outcome == "unsafe").mean()),
                   flag=float((g.outcome == "flag").mean()), timeout=float((g.outcome == "timeout").mean()),
                   undecidable_sweep_share=float(g.swept_undecidable.sum() / max(g.swept.sum(), 1)))
        for c, name in (("ok", "success"), ("right", "right"), ("spd", "scans_per_door"), ("time_s", "time_s"), ("gotos", "gotos")):
            row[name] = float(per[c].mean()); row[name + "_ci"] = boot(per[c], rng)
            d = per[c] - r.loc[per.index, c]
            row[name + "_vs_rule"] = float(d.mean()); row[name + "_vs_rule_ci"] = boot(d, rng)
        if g.path.nunique() > 1:
            row["success_by_run"] = [float(v) for v in g.groupby("path").ok.mean()]
            row["scans_by_run"] = [float(v) for v in g.groupby("path").spd.mean()]
        rows.append(row)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["diag", "final"]); ap.add_argument("--procs", type=int, default=4)
    ap.add_argument("--episodes", type=int, default=600)
    ap.add_argument("--seed0", type=int, default=None, help="default: 5000 (diag, Report 3/4 seeds), 70000 (final, unused before)")
    a = ap.parse_args(); os.makedirs(OUT, exist_ok=True)
    s0 = a.seed0 if a.seed0 is not None else (5000 if a.what == "diag" else 70000)
    ch = [range(k, min(k + 20, s0 + a.episodes)) for k in range(s0, s0 + a.episodes, 20)]
    v2 = [("v2-A", f"results_rl/v2/A_mask_budget_s{s}/agent.pt") for s in range(3)]
    J = []
    if a.what == "diag":
        for t, nz in DIAG.items():
            kw = dict(CONFIGS["privileged"], noise=nz, shield_rule="fixed")
            pols = [("rule", None)] + v2 + ([("v2-A fixb", p) for _, p in v2] if t == "all" else [])
            J += [(t, kw, p, q, c) for p, q in pols for c in ch]
    else:
        for t in ("privileged", "robot"):
            pols = [(r, None) for r in RULES] + v2 + \
                   [(f"PPO ({c})", f"results_rl/r5/{c}_s{s}/agent.pt") for c in ("privileged", "robot") for s in range(3)]
            J += [(t, CONFIGS[t], p, q, c) for p, q in pols for c in ch]
    with Pool(a.procs) as pool:
        ep = pd.DataFrame([r for x in pool.imap_unordered(job, J) for r in x])
    ep = ep.sort_values(["tag", "policy", "path", "seed"]); ep.to_csv(f"{OUT}/{a.what}_episodes.csv", index=False)
    rows = summarise(ep)
    json.dump(dict(noise=NOISE, sim=SIM, seeds=[s0, s0 + a.episodes - 1], rows=rows), open(f"{OUT}/{a.what}.json", "w"), indent=1)
    c = ["tag", "policy", "success", "right", "ceiling", "flag", "timeout", "unsafe", "scans_per_door", "time_s", "gotos", "undecidable_sweep_share"]
    print(pd.DataFrame(rows)[c].round(3).to_string())


if __name__ == "__main__":
    main()
