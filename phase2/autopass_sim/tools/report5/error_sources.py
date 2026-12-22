"""Report 5.1: split the Report 4 width error into random noise, systematic bias and geometric failure.

Input: ONLY the saved Report 4 per-sweep widths (results/report4/p1.json, p2.json). No raw bags.
-> results/report5/uncertainty/error_sources.json

Gates use sweeps only, never tape:
  G1 spread     per-sweep SD of a visit > 5 cm. 5 cm is the project's accuracy target since the original plan: an
                estimator that moves by more than the target between back-to-back sweeps is not measuring one object.
  G2 agreement  visits to the same opening differ by more than 2 x 5 cm.
  G3 detection  fewer than half the visits to the opening were detected (same 50 % rule Report 4 uses inside a visit).
An opening that trips a gate is stored as 'measured, not trusted' and every query on it returns FLAG.
The gates were written after Report 4's failures were known, so on this data they are DEVELOPMENT results.
"""
import json, math, sys
from pathlib import Path
import numpy as np
from scipy import stats

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from autopass_sim.shield import variance_inflation, z_threshold   # noqa: E402
R4, OUT = ROOT / 'results/report4', ROOT / 'results/report5/uncertainty'
OUT.mkdir(parents=True, exist_ok=True)
p1, p2, p4 = (json.load(open(R4 / f'{k}.json')) for k in ('p1', 'p2', 'p4'))
A, P, PHI, B4 = p1['sigma_w_fit']['a'], p1['sigma_w_fit']['p'], p1['phi'], p1['B_cm']
VIF = variance_inflation(PHI)
sig = lambda d: A * np.asarray(d, float) ** P
TARGET = 5.0
GAP, COR = ['F01', 'F03', 'F04'], ['F02', 'F05a', 'F05b', 'F05c']
TAPE = {v['feature']: v['tape_cm'] for v in p2['visits']}
PROF = {'hospital_bed': 106.7, 'power_wheelchair': 86.4, 'ada_default': 81.3, 'manual_wheelchair': 76.2, 'walker': 66.0}

# ---------------------------------------------------------------- visits
rows = []
for s in p1['segments']:
    rows.append(dict(feature='F01', visit=f"static_{s['label']}", static=True, w=(lambda x: x[np.isfinite(x)])(np.array(s['widths_cm'], float)), d=s['d_m']))
for v in p2['visits']:
    if v['detected']:
        rows.append(dict(feature=v['feature'], visit=f"{v['walk']}_G{v['group']}", static=False, w=np.array(v['widths_cm']), d=v['d_m'],
                         ds=np.array(v['d_sweeps'])))
for r in rows:
    n = len(r['w'])
    r.update(n=n, mean=float(r['w'].mean()), sd=float(r['w'].std(ddof=1)), err=float(r['w'].mean() - TAPE[r['feature']]), sd_pred=float(sig(r['d'])))
    r['ratio'] = r['sd'] / r['sd_pred']; r['se'] = r['sd'] / math.sqrt(n) * math.sqrt(VIF); r['G1'] = r['sd'] > TARGET

# ---------------------------------------------------------------- gates per opening
gates = {}
for f in GAP + COR:
    vis = [v for v in p2['visits'] if v['feature'] == f]; det = [r for r in rows if r['feature'] == f and not r['static']]
    steady = [r for r in det if not r['G1']]
    spread = max(r['mean'] for r in steady) - min(r['mean'] for r in steady) if len(steady) > 1 else 0.0
    g = dict(visits=len(vis), detected=len(det), steady=len(steady), steady_range_cm=spread,
             G1_any_unsteady=len(steady) < len(det), G2_disagree=spread > 2 * TARGET, G3_missed=len(det) < 0.5 * len(vis))
    g['trusted'] = len(steady) > 0 and not (g['G1_any_unsteady'] or g['G2_disagree'] or g['G3_missed'])
    gates[f] = g

# ---------------------------------------------------------------- variance components, gap openings (random effects, REML)
gv = [r for r in rows if r['feature'] in GAP]
y = np.array([r['err'] for r in gv]); se2 = np.array([r['se'] ** 2 for r in gv]); F = np.array([r['feature'] for r in gv])
Zf = (F[:, None] == F[None, :]).astype(float)
def nll(lsf, lsv):
    V = np.diag(se2 + math.exp(2 * lsv)) + math.exp(2 * lsf) * Zf; Vi = np.linalg.inv(V); o = np.ones(len(y))
    c = o @ Vi @ o; mu = o @ Vi @ y / c; r = y - mu
    return 0.5 * (np.linalg.slogdet(V)[1] + math.log(c) + r @ Vi @ r), mu, c
gr = np.log(np.geomspace(0.05, 60, 140))
L = np.array([[nll(a, b)[0] for b in gr] for a in gr]); i, j = np.unravel_index(L.argmin(), L.shape)
def prof(ax):
    m = L.min(axis=ax); ok = m <= L.min() + 1.92; return [float(np.exp(gr[ok][0])), float(np.exp(gr[ok][-1]))]
_, mu, c = nll(gr[i], gr[j])
comp = dict(n_visits=len(y), n_openings=3, sweep_sd_pooled_cm=float(np.sqrt(np.average([r['sd'] ** 2 for r in gv], weights=[r['n'] - 1 for r in gv]))),
            se_of_visit_mean_median_cm=float(np.median(np.sqrt(se2))),
            between_visit_sd_cm=float(np.exp(gr[j])), between_visit_ci95=prof(0), between_opening_sd_cm=float(np.exp(gr[i])), between_opening_ci95=prof(1),
            mean_bias_cm=float(mu), mean_bias_se_cm=float(1 / math.sqrt(c)))
tot = comp['between_opening_sd_cm'] ** 2 + comp['between_visit_sd_cm'] ** 2 + comp['se_of_visit_mean_median_cm'] ** 2
comp['share_opening'], comp['share_visit'], comp['share_noise'] = (comp['between_opening_sd_cm'] ** 2 / tot, comp['between_visit_sd_cm'] ** 2 / tot, comp['se_of_visit_mean_median_cm'] ** 2 / tot)

# ---------------------------------------------------------------- error mass by source, all 18 detected walk visits (squared error)
walk = [r for r in rows if not r['static']]
sse = sum(r['err'] ** 2 for r in walk); cor_sse = sum(r['err'] ** 2 for r in walk if not gates[r['feature']]['trusted'])
mass = dict(total_sq=sse, untrusted_share=cor_sse / sse, n_untrusted=sum(not gates[r['feature']]['trusted'] for r in walk), n=len(walk),
            mae_all=float(np.mean([abs(r['err']) for r in walk])), mae_trusted=float(np.mean([abs(r['err']) for r in walk if gates[r['feature']]['trusted']])))

# ---------------------------------------------------------------- leave-one-opening-out bias bound, coverage
def lofo_B(f): return max(abs(r['err']) for r in gv if r['feature'] != f)
Bout = {f: lofo_B(f) for f in GAP}
cov = {}
for z, nom in ((1.0, '68'), (1.96, '95')):
    a = [dict(f=r['feature'], ok4=abs(r['err']) <= z * sig(r['d']) / math.sqrt(r['n']) * math.sqrt(VIF) + B4,
              ok5=abs(r['err']) <= z * r['se'] + Bout[r['feature']], h=z * r['se'] + Bout[r['feature']]) for r in walk if r['feature'] in GAP]
    k4, k5, n = sum(x['ok4'] for x in a), sum(x['ok5'] for x in a), len(a)
    ci = lambda k, n: [float(x) for x in stats.binomtest(k, n).proportion_ci(method='exact')]
    r4 = p2['visits']; allk = sum(abs(r['err']) <= z * sig(r['d']) / math.sqrt(r['n']) * math.sqrt(VIF) + B4 for r in walk)
    cov[nom] = dict(report4_all=[int(allk), len(walk)], report4_all_ci=ci(int(allk), len(walk)), report4_gap=[int(k4), n], lofo_gap=[int(k5), n], lofo_gap_ci=ci(int(k5), n),
                    mean_half_width_cm=float(np.mean([x['h'] for x in a])), openings_all_covered=[sum(all(x['ok5'] for x in a if x['f'] == f) for f in GAP), 3])
need = dict(level_from_3_openings=3 / 4, openings_for_90=9, openings_for_95=19)       # max of k exchangeable scores covers the next with prob k/(k+1)

# ---------------------------------------------------------------- 35 queries + route, Report 4 rule vs the three-part rule
ALPHA = p4['alpha']
def robust_factors():                         # 95 % upper limits, from sweeps only (same definitions as sequential.py)
    num = nu = 0
    for r in rows:
        if r['static']:
            K = r['n'] // 10; num += (K - 1) * 10 * r['w'][:K * 10].reshape(K, 10).mean(1).var(ddof=1) / r['w'].var(ddof=1); nu += K - 1
    g = [r for r in rows if r['feature'] in GAP and not r['static']]; m = sum(r['n'] - 1 for r in g)
    return float(max(1, num / stats.chi2.ppf(.05, nu))), float(max(1, sum((r['n'] - 1) * r['ratio'] ** 2 for r in g) / stats.chi2.ppf(.05, m)))
VIF_R, SD2_R = robust_factors()
def fuse(f, nroute=1, new=True):
    vs = [r for r in walk if r['feature'] == f]
    if not vs: return None
    w = np.concatenate([r['w'] for r in vs]); d = np.concatenate([r['ds'] for r in vs]); q = 1 / sig(d) ** 2
    V = q.sum() / (VIF_R * SD2_R if new else VIF); z = z_threshold(V, 'exact' if new else 'mixture', alpha=ALPHA / nroute)
    return dict(w=float((q * w).sum() / q.sum()), se=1 / math.sqrt(V), z=z)
def verdict(f, req, new, nroute=1):
    r = fuse(f, nroute, new)
    if r is None or (new and not gates[f]['trusted']): return 'FLAG'
    B = Bout.get(f, B4) if new else B4; m = r['w'] - req; h = B + r['z'] * r['se']
    return 'PASS' if m >= h else 'FAIL' if m <= -h else 'FLAG'
def score(new):
    grid, c = {}, dict(wrong_PASS=0, wrong_FAIL=0, FLAG=0, correct_PASS=0, correct_FAIL=0)
    for f in GAP + COR:
        grid[f] = {}
        for k, req in PROF.items():
            v = verdict(f, req, new); t = 'PASS' if TAPE[f] > req else 'FAIL'; grid[f][k] = v
            c['FLAG' if v == 'FLAG' else ('correct_' if v == t else 'wrong_') + v] += 1
    rt = {}
    for k, req in PROF.items():
        vs = [verdict(f, req, new, 4) for f in p4['route']]
        rt[k] = dict(verdict='FAIL' if 'FAIL' in vs else 'PASS' if all(x == 'PASS' for x in vs) else 'FLAG', per=vs,
                     truth='PASS' if all(TAPE[f] > req for f in p4['route']) else 'FAIL')
    return dict(counts=c, grid=grid, route=rt)
q4, q5 = score(False), score(True)
assert q4['counts'] == {k: p4['counts'][k] for k in q4['counts']}, 'must reproduce Report 4 exactly'

# ---------------------------------------------------------------- replay the stopping rule on trusted visits, sweep by sweep
rep = []
for r in walk:
    if r['feature'] not in GAP: continue
    B = Bout[r['feature']]
    for k, req in PROF.items():
        out, at = 'FLAG', None
        for n in range(1, r['n'] + 1):
            q = 1 / sig(r['ds'][:n]) ** 2; V = q.sum() / (VIF_R * SD2_R); m = (q * r['w'][:n]).sum() / q.sum() - req; h = B + z_threshold(V, 'exact', alpha=ALPHA) / math.sqrt(V)
            if abs(m) >= h: out, at = ('PASS' if m > 0 else 'FAIL'), n; break
        t = 'PASS' if TAPE[r['feature']] > req else 'FAIL'
        rep.append(dict(feature=r['feature'], visit=r['visit'], profile=k, out=out, at=at, right=None if out == 'FLAG' else out == t,
                        irreducible=out == 'FLAG' and abs(r['mean'] - req) <= B))
dec = [x for x in rep if x['at']]
replay = dict(n=len(rep), decided=len(dec), right=sum(x['right'] for x in dec), wrong=[x for x in dec if not x['right']],
              median_sweeps=float(np.median([x['at'] for x in dec])), max_sweeps=max(x['at'] for x in dec),
              flagged=len(rep) - len(dec), flagged_irreducible=sum(x['irreducible'] for x in rep), rows=rep)

# ---------------------------------------------------------------- map with one guaranteed-side bound per opening, alpha split over all 7
M = []
for f in GAP + COR:
    r = fuse(f, len(GAP + COR)); B = max(abs(x['err']) for x in gv)
    M.append(dict(id=f, type='gap' if f in GAP else 'corridor', width_cm=r['w'], se_robust_cm=r['se'], z=r['z'], bias_bound_cm=B, trusted=gates[f]['trusted'],
                  lower_bound_cm=r['w'] - B - r['z'] * r['se'] if gates[f]['trusted'] else None, upper_bound_cm=r['w'] + B + r['z'] * r['se'] if gates[f]['trusted'] else None, tape_cm=TAPE[f]))
json.dump(dict(alpha_map=ALPHA, alpha_per_opening=ALPHA / 7, note='lower_bound_cm is null where the entry is measured but not trusted; treat as unknown, never as passable. B here is the largest error over ALL three gap openings, so it has seen these openings: use for planning, not as a held-out result.', entries=M), open(OUT / 'map_v2.json', 'w'), indent=1, default=lambda o: o.item())

out = dict(robust_factors=dict(vif=VIF_R, noise_var=SD2_R), source='saved Report 4 per-sweep widths only', visits=[{k: v for k, v in r.items() if k not in ('w', 'ds')} for r in rows], gates=gates, components=comp,
           error_mass=mass, B_lofo=Bout, B_deploy=max(abs(r['err']) for r in gv), B_report4=B4, coverage=cov, calibration_size=need, queries_report4=q4, queries_report5=q5, replay=replay)
json.dump(out, open(OUT / 'error_sources.json', 'w'), indent=1, default=lambda o: o.item())
if __name__ == '__main__':
    for r in rows: print(f"{r['feature']:5}{r['visit']:15} n={r['n']:3} mean={r['mean']:6.1f} err={r['err']:+6.1f} sd={r['sd']:5.2f} pred={r['sd_pred']:4.2f} ratio={r['ratio']:5.1f} G1={r['G1']}")
    for f, g in gates.items(): print(f, g)
    for k in ('components', 'error_mass', 'B_lofo', 'B_deploy', 'coverage'): print(k, json.dumps(out[k]))
    print(q4['counts'], q5['counts']); print(json.dumps(q5['grid'])); print({k: (q4['route'][k]['verdict'], v['verdict'], v['truth']) for k, v in q5['route'].items()})
    print({k: v for k, v in replay.items() if k != 'rows'})
