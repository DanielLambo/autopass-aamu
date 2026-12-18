"""S4: rerun the Report 3 evaluation (episode seeds 5000-5599, 4 settings, Rule and v2-A zero-shot with the mask
shield) with the simulator's sigma, B and phi replaced by the values measured on the real Go2 static data.

  before  : the simulator as in Report 3 (simulated lidar scan + calib.json / calib_rho.json model, phi = 0)
  measured: each sweep of a visible door returns  w + beta_door + sigma_w(d) * e_t,
            beta_door ~ U(-B, B) fixed per door per episode, e_t unit-variance AR(1) with lag-1 phi over that
            door's successive sweeps; the shield/policy model uses the same sigma_w(d), b = B and ar1_phi = phi.
Both under shield_mode fixed (z = 2) and mixture.  Visibility / trust (range, angle, line of sight) unchanged.

Run: env -u PYTHONPATH ~/venvs/apsim/bin/python tools/report4/s4_measured.py --p1 results/report4/p1.json
"""
import os
for _v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import argparse, json, sys, time
from multiprocessing import Pool
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
import torch                                                       # noqa: E402
import autopass_rl.env as E                                        # noqa: E402
from autopass_rl.evaluate import SETTINGS, run_episode, load_agent  # noqa: E402
from autopass_rl.policies import RulePolicy                        # noqa: E402
from autopass_sim.mission import Obs, _observe as _sim_observe     # noqa: E402
from autopass_sim.sensor import view_geometry, jambs_visible       # noqa: E402

MEAS = {}


class MeasuredModel:
    """Same interface as ObsModel (non-density branch) with the measured sigma_w(d) and bias bound."""
    density = False

    def __init__(self, a, p, B, base):
        self.a_w, self.p_w, self.b_res, self.b_max = a, p, B, B
        self.psi_safe, self.d_max, self.floor = base.psi_safe, base.d_max, 0.0
        self.q_max = 1.0 / self.sigma(0.75) ** 2

    def sigma(self, d):
        return float(self.a_w * max(float(d), 0.3) ** self.p_w)

    def b0(self, d):
        return 0.0

    def trusted(self, d, psi):
        return d <= self.d_max and psi <= self.psi_safe

    def q(self, d, psi):
        return 1.0 / self.sigma(d) ** 2 if self.trusted(d, psi) else 0.0

    def q_grid(self, d, psi):
        d = np.asarray(d, float)
        sig = self.a_w * np.maximum(d, 0.3) ** self.p_w
        return np.where((np.asarray(psi) <= self.psi_safe) & (d <= self.d_max), 1 / sig ** 2, 0.0)


def _measured_observe(world, pos, rng, cfg, model, memory, vmap):
    st = world.__dict__.setdefault('_meas_state', {})
    phi = MEAS['phi']
    for d in world.doors:
        if not (pos[1] < d.yw - 0.05 and view_geometry(d, pos)[0] <= model.d_max):
            continue
        dist, psi = view_geometry(d, pos)
        if d.id not in st:
            st[d.id] = dict(beta=float(rng.uniform(-model.b_res, model.b_res)), e=float(rng.standard_normal()))
        else:
            s = st[d.id]
            s['e'] = phi * s['e'] + np.sqrt(1 - phi * phi) * float(rng.standard_normal())
        sig = model.sigma(dist)
        est = d.w * 100 + st[d.id]['beta'] + sig * st[d.id]['e']
        geom_ok = bool(model.trusted(dist, psi))
        trusted = geom_ok and jambs_visible(world, d, pos)
        memory[d.id].append(Obs(est - cfg.agent_w, sig, dist, psi, trusted, model.b_res, geom_ok))


def _job(args):
    torch.set_num_threads(1)
    cond, mode, setting, pol, agent_path, seeds, meas = args
    MEAS.update(meas)
    E._observe = _measured_observe if cond == 'measured' else _sim_observe
    env = E.AutoPassEnv(shield=True, shield_mode='mask', **SETTINGS[setting])
    env.cfg.shield_mode = mode
    if cond == 'measured':
        env.model = MeasuredModel(meas['a'], meas['p'], meas['B'], env.model)
        env.cfg.ar1_phi = meas['phi']
    policy = RulePolicy() if agent_path is None else load_agent(agent_path)
    out = []
    for s in seeds:
        r = run_episode(env, policy, s)
        r.update(cond=cond, shield=mode, setting=setting, policy=pol, n_doors=len(env.doors))
        out.append(r)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--p1', default='results/report4/p1.json')
    ap.add_argument('--episodes', type=int, default=600)
    ap.add_argument('--seed0', type=int, default=5000)
    ap.add_argument('--procs', type=int, default=18)
    ap.add_argument('--out', default='results/report4/s4')
    a = ap.parse_args()
    p1 = json.load(open(a.p1))
    meas = dict(a=p1['sigma_w_fit']['a'], p=p1['sigma_w_fit']['p'], B=p1['B_cm'], phi=p1['phi'])
    print('measured', meas, flush=True)
    os.makedirs(a.out, exist_ok=True)
    seeds = list(range(a.seed0, a.seed0 + a.episodes))
    chunks = [seeds[i:i + 25] for i in range(0, len(seeds), 25)]
    pols = [('rule', None)] + [(f'v2-A_s{s}', f'results_rl/v2/A_mask_budget_s{s}/agent.pt') for s in range(3)]
    jobs = [(c, m, st, pn, pp, ch, meas) for c in ('before', 'measured') for m in ('fixed', 'mixture')
            for st in SETTINGS for pn, pp in pols for ch in chunks]
    t0 = time.time()
    with Pool(a.procs) as pool:
        rows = [r for rs in pool.imap_unordered(_job, jobs, chunksize=1) for r in rs]
    ep = pd.DataFrame(rows)
    ep.to_csv(os.path.join(a.out, 'episodes.csv'), index=False)
    ep['group'] = np.where(ep.policy == 'rule', 'Rule', 'v2-A (3 seeds)')
    ep['scans_per_door'] = ep.scans / ep.n_doors
    for o in ('success', 'unsafe', 'flag', 'timeout'):
        ep[o] = (ep.outcome == o).astype(float)
    summ = ep.groupby(['setting', 'group', 'shield', 'cond'])[['success', 'unsafe', 'flag', 'timeout', 'scans_per_door', 'time_s']].mean().reset_index()
    summ.to_csv(os.path.join(a.out, 'summary.csv'), index=False)
    json.dump(dict(measured=meas, episodes=a.episodes, seeds=[a.seed0, a.seed0 + a.episodes - 1], n=len(ep),
                   runtime_s=time.time() - t0, rows=summ.to_dict('records')), open(os.path.join(a.out, 's4.json'), 'w'), indent=1)
    print(summ.to_string(), flush=True)
    print(f'{len(ep)} episodes in {time.time() - t0:.0f}s')


if __name__ == '__main__':
    main()
