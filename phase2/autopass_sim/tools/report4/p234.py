"""P2 widths per (feature, visit), P3 calibration coverage, P4 map + agent queries, F06 ramp check.
Frozen estimator/config; sigma_w(d), phi, B from p1.json (static data only).  Visit = one stop group of a walk
(walks A/B/C: one per feature; walk_F05b/F05c: one per pass).
-> results/report4/{p2.json, p3.json, p4.json, map.json, ramp.json}"""
import csv, json, math, sys
from pathlib import Path
from types import SimpleNamespace
import numpy as np
sys.path.insert(0, str(Path(__file__).parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from widthest import Bag, estimate, load_config, heading_frame, yaw_of, floor_z
from autopass_sim.mission import Config, Obs
from autopass_sim.survey import survey_feature, query
from autopass_sim.shield import variance_inflation, _probit

ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'results/report4'; DATA = Path.home() / 'autopass/data/2026-12-17'
cfg = load_config(); assert cfg['status'] == 'FROZEN'
p1 = json.load(open(OUT / 'p1.json')); MAP = json.load(open(OUT / 'mapping.json')); GR = json.load(open(OUT / 'stop_groups.json'))
GT = {r['id']: r for r in csv.DictReader(open(DATA / 'ground_truth.csv'))}
A, P, PHI, B = p1['sigma_w_fit']['a'], p1['sigma_w_fit']['p'], p1['phi'], p1['B_cm']
VIF = variance_inflation(PHI)
sig_w = lambda d: A * d ** P
WIDTH_FEATURES = ['F01', 'F02', 'F03', 'F04', 'F05a', 'F05b', 'F05c']
bags = {}


def bag(name):
    if name not in bags:
        bags[name] = Bag(DATA / 'cache' / f'{name}.npz')
    return bags[name]


def visit_sweeps(walk, g):
    b = bag(walk)
    for w in GR[walk][g - 1]['windows']:
        yield from b.sweeps(w[0], w[1], cfg['sweep_msgs'])


# ------------------------------------------------------------------ P2
visits = []
for fid in WIDTH_FEATURES:
    mode = cfg['mode_by_geometry'][GT[fid]['geometry']]
    tape = float(GT[fid]['mean_cm'])
    for walk, gs in MAP[fid].items():
        for g in gs:
            R = [estimate(Pt, pos, q, mode, cfg) for _, Pt, pos, q in visit_sweeps(walk, g)]
            w = np.array([r['width'] * 100 if r['width'] is not None else np.nan for r in R])
            d = np.array([r.get('d', np.nan) for r in R], float)
            ok = np.isfinite(w)
            det = len(R) > 0 and ok.mean() >= cfg['window_fusion']['detect_min_frac']
            reasons = {k: int(sum(r['reason'] == k for r in R)) for k in set(r['reason'] for r in R)}
            v = dict(feature=fid, mode=mode, walk=walk, group=g, tape_cm=tape, n_sweeps=len(R), n_ok=int(ok.sum()),
                     detected=bool(det), reasons=reasons)
            if det:
                dm = float(np.nanmean(d[ok]))
                v.update(width_cm=float(w[ok].mean()), sd_sweep_cm=float(w[ok].std(ddof=1)) if ok.sum() > 1 else None,
                         d_m=dm, error_cm=float(w[ok].mean() - tape), widths_cm=w[ok].round(2).tolist(), d_sweeps=d[ok].round(3).tolist())
            visits.append(v)

per_feat = []
for fid in WIDTH_FEATURES:
    vs = [v for v in visits if v['feature'] == fid]
    dv = [v for v in vs if v['detected']]
    row = dict(feature=fid, mode=vs[0]['mode'], tape_cm=vs[0]['tape_cm'], visits=len(vs), detected=len(dv),
               not_visited=MAP['not_visited'].get(fid, []))
    if dv:
        ws = np.array([v['width_cm'] for v in dv])
        row.update(mean_width_cm=float(ws.mean()), error_cm=float(ws.mean() - row['tape_cm']),
                   sd_across_visits_cm=float(ws.std(ddof=1)) if len(ws) > 1 else None)
    per_feat.append(row)
errs = np.array([v['error_cm'] for v in visits if v['detected']])
walk_errs = np.array([v['error_cm'] for v in visits if v['detected'] and v['walk'] in ('walk_A', 'walk_B', 'walk_C')])
p2 = dict(visits=visits, per_feature=per_feat,
          overall=dict(n_visits=len(visits), n_detected=int(sum(v['detected'] for v in visits)),
                       detection_rate=float(np.mean([v['detected'] for v in visits])),
                       MAE_cm=float(np.abs(errs).mean()) if len(errs) else None, bias_cm=float(errs.mean()) if len(errs) else None,
                       laps_only=dict(n_visits=sum(v['walk'] in ('walk_A', 'walk_B', 'walk_C') for v in visits),
                                      n_detected=len(walk_errs),
                                      MAE_cm=float(np.abs(walk_errs).mean()) if len(walk_errs) else None,
                                      bias_cm=float(walk_errs.mean()) if len(walk_errs) else None),
                       per_feature_MAE_cm=float(np.mean([abs(r['error_cm']) for r in per_feat if 'error_cm' in r]))))
json.dump(p2, open(OUT / 'p2.json', 'w'), indent=1)

# ------------------------------------------------------------------ P3
Z = cfg['p3_z']
ints = []
for v in visits:
    if not v['detected']:
        continue
    n = len(v['widths_cm'])
    se = sig_w(v['d_m']) / math.sqrt(n) * math.sqrt(VIF)
    row = dict(feature=v['feature'], walk=v['walk'], group=v['group'], width_cm=v['width_cm'], tape_cm=v['tape_cm'],
               err_cm=v['error_cm'], n=n, d_m=v['d_m'], se_cm=se)
    for k, z in Z.items():
        h = z * se + B
        row[f'half_{k}'] = h
        row[f'cover_{k}'] = bool(abs(v['error_cm']) <= h)
    ints.append(row)
p3 = dict(intervals=ints, B_cm=B, phi=PHI, vif=VIF, sigma_fit=dict(a=A, p=P))
for k, z in Z.items():
    nom = int(k) / 100
    cov = float(np.mean([r[f'cover_{k}'] for r in ints]))
    e = np.array([abs(r['err_cm']) for r in ints]); se = np.array([r['se_cm'] for r in ints])
    B_need = float(np.quantile(np.maximum(0, e - z * se), nom))                # B so that a fraction nom is covered
    k_need = float(np.quantile(np.maximum(0, e - B) / (z * se), nom))          # sigma inflation with B fixed
    sig0_need = float(np.quantile(e / (z * se), nom))                          # sigma inflation if B were 0
    p3[f'nominal_{k}'] = dict(nominal=nom, coverage=cov, n=len(ints), mean_half_width_cm=float(np.mean([r[f'half_{k}'] for r in ints])),
                              B_needed_cm=B_need, sigma_factor_needed_with_B=k_need, sigma_factor_needed_if_B0=sig0_need)
json.dump(p3, open(OUT / 'p3.json', 'w'), indent=1)

# ------------------------------------------------------------------ P4
alpha = cfg['p4']['alpha']; zA = _probit(1 - alpha)
model = SimpleNamespace(density=False, d_max=99.0, psi_safe=np.nan)


def records(n_route=1):
    rec = {}
    for fid in WIDTH_FEATURES:
        obs = []
        for v in visits:
            if v['feature'] == fid and v['detected']:
                obs += [Obs(m=w, sig=sig_w(d), d=d, psi=0.0, trusted=True, b=B) for w, d in zip(v['widths_cm'], v['d_sweeps'])]
        c = Config(protocol='trusted', shield_mode='mixture', z=zA, ar1_phi=PHI, agent_w=0.0, n_route_features=n_route)
        rec[fid] = (survey_feature(obs, c, model, fid) if obs else None, c)
    return rec


rec = records()
mp = []
for fid in WIDTH_FEATURES:
    r, _ = rec[fid]
    vs = [v for v in visits if v['feature'] == fid]
    mp.append(dict(id=fid, type=vs[0]['mode'], width_cm=None if r is None else r.width_cm, SE_cm=None if r is None else r.sigma_cm,
                   bias_bound_cm=B, n_sweeps=0 if r is None else r.n_obs,
                   n_walks=len({v['walk'] for v in vs if v['detected']}) if fid not in ('F05b', 'F05c') else 1,
                   n_visits=sum(v['detected'] for v in vs), tape_cm=vs[0]['tape_cm'],
                   z_mixture=None if r is None else r.z))
json.dump(mp, open(OUT / 'map.json', 'w'), indent=1)
PROF = cfg['p4']['profiles_cm']
grid, counts = {}, dict(wrong_PASS=0, wrong_FAIL=0, FLAG=0, correct_PASS=0, correct_FAIL=0, no_entry=0)
for fid in WIDTH_FEATURES:
    r, c = rec[fid]; tape = float(GT[fid]['mean_cm']); grid[fid] = {}
    for pn, pw in PROF.items():
        truth = 'PASS' if tape > pw else 'FAIL'
        out = 'FLAG' if r is None else query(r, pw, c, model).outcome
        grid[fid][pn] = dict(verdict=out, truth=truth)
        if r is None: counts['no_entry'] += 1
        if out == 'FLAG': counts['FLAG'] += 1
        elif out == 'PASS': counts['correct_PASS' if truth == 'PASS' else 'wrong_PASS'] += 1
        else: counts['correct_FAIL' if truth == 'FAIL' else 'wrong_FAIL'] += 1
route = cfg['p4']['route']
rrec = records(n_route=len(route))
rq = {}
for pn, pw in PROF.items():
    vs = []
    for fid in route:
        r, c = rrec[fid]
        vs.append('FLAG' if r is None else query(r, pw, c, model).outcome)
    verdict = 'FAIL' if 'FAIL' in vs else ('PASS' if all(x == 'PASS' for x in vs) else 'FLAG')
    truth = 'PASS' if all(float(GT[f]['mean_cm']) > pw for f in route) else 'FAIL'
    rq[pn] = dict(per_feature=dict(zip(route, vs)), verdict=verdict, truth=truth,
                  z_route=rrec[route[0]][0].z if rrec[route[0]][0] else None)
p4 = dict(alpha=alpha, z_alpha=zA, route_alpha=alpha / len(route), grid=grid, counts=counts, route=route, route_query=rq,
          single_feature_z={f: rec[f][0].z for f in WIDTH_FEATURES if rec[f][0]})
json.dump(p4, open(OUT / 'p4.json', 'w'), indent=1)

# ------------------------------------------------------------------ F06 ramp (bonus; post-hoc method, not frozen)
rng = np.random.default_rng(0)
ramp = []
for walk, gs in MAP['F06'].items():
    for g in gs:
        b = bag(walk)
        w = max(GR[walk][g - 1]['windows'], key=lambda w: w[1] - w[0])
        i0, i1 = np.searchsorted(b.tc, w); Q = b.pts[b.off[i0]:b.off[i1]].astype(float)
        j = np.searchsorted(b.to, sum(w) / 2); pos, q = b.p[j], b.q[j]
        H = heading_frame(Q, pos, yaw_of(q)); fz = floor_z(np.c_[H[:, :2], Q[:, 2] - pos[2]], cfg)
        h = Q[:, 2] - pos[2] - fz
        m = (h > 0.015) & (h < 0.15) & (H[:, 0] > 0.3) & (H[:, 0] < 2.5) & (np.abs(H[:, 1]) < 0.8)
        X = np.c_[H[m, :2], h[m]]
        best = None
        for _ in range(800):
            if len(X) < 50: break
            s = X[rng.choice(len(X), 3, replace=False)]; n = np.cross(s[1] - s[0], s[2] - s[0]); nn = np.linalg.norm(n)
            if nn < 1e-9: continue
            n /= nn; tilt = np.degrees(np.arccos(abs(n[2])))
            if not 5 <= tilt <= 40: continue
            inl = np.abs((X - s[0]) @ n) < 0.01
            if best is None or inl.sum() > best[1].sum(): best = (n, inl, tilt)
        row = dict(walk=walk, group=g, n_low_pts=int(m.sum()))
        if best is not None and best[1].sum() >= 150:
            n, inl, _ = best; Y = X[inl]; c = Y.mean(0); _, _, Vt = np.linalg.svd(Y - c); n = Vt[2]
            tilt = float(np.degrees(np.arccos(abs(n[2]))))
            hh = Y[:, 2]; lo, hi = np.percentile(hh, [5, 95])
            gdir = n[:2] / np.linalg.norm(n[:2]); along = Y[:, :2] @ gdir; across = Y[:, :2] @ np.array([-gdir[1], gdir[0]])
            row.update(visible=True, n_inliers=int(inl.sum()), slope_deg=tilt, rise_cm=float((hi - lo) * 100 + 1.5),
                       slope_face_len_cm=float((np.percentile(along, 95) - np.percentile(along, 5)) * 100 / max(np.cos(np.radians(tilt)), 1e-6)),
                       width_extent_cm=float((np.percentile(across, 97.5) - np.percentile(across, 2.5)) * 100),
                       centre_u_m=float(c[0]), centre_v_m=float(c[1]))
        else:
            row.update(visible=False)
        ramp.append(row)
json.dump(dict(rows=ramp, expected=dict(rise_cm=8.9, slope_face_cm=30.5, width_cm=73.7, slope_deg=17.0),
               method='post-hoc (not frozen): RANSAC plane tilted 5-40 deg in points 1.5-15 cm above floor, 0.3-2.5 m ahead, |v|<0.8 m; rise = p95-p5 height of inliers + 1.5 cm cut'),
          open(OUT / 'ramp.json', 'w'), indent=1)

# ------------------------------------------------------------------ print
print('P2 visits'); [print(' ', v['feature'], v['walk'], f"G{v['group']}", v['n_ok'], '/', v['n_sweeps'], 'DET' if v['detected'] else 'MISS',
                           f"{v.get('width_cm', float('nan')):.1f}", f"err {v.get('error_cm', float('nan')):+.1f}", f"d={v.get('d_m', float('nan')):.2f}", v['reasons']) for v in visits]
print('per feature'); [print(' ', r) for r in per_feat]; print('overall', p2['overall'])
print('P3', {k: p3[k] for k in p3 if k.startswith('nominal')})
print('P4 counts', counts); [print(' ', f, {p: g[p]['verdict'] + ('' if g[p]['verdict'] in ('FLAG', g[p]['truth']) else '(WRONG)') for p in g}) for f, g in grid.items()]
print('route', {p: (v['verdict'], v['truth'], v['per_feature']) for p, v in rq.items()})
print('ramp', ramp)
