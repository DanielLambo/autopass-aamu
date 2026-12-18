"""P2c: help the stop->feature mapping: 2D ICP (rotation search) of each stop group's local scan against
walk_A's groups and two references (static_F01 1m+2m = F01 door, walk_F05b G1 = panel hallway). No widths."""
import json, sys
from pathlib import Path
import numpy as np
from scipy.spatial import cKDTree
sys.path.insert(0, str(Path(__file__).parent))
from widthest import Bag, load_config
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'results/report4'; DATA = Path.home() / 'autopass/data/2026-12-17'
cfg = load_config(); G = json.load(open(OUT / 'stop_groups.json'))
bags = {k: Bag(DATA / 'cache' / f'{k}.npz') for k in ['walk_A', 'walk_B', 'walk_C', 'walk_F05b', 'static_F01']}

def local(bag, w, R=4.0):
    b = bags[bag]; i0, i1 = np.searchsorted(b.tc, w); P = b.pts[b.off[i0]:b.off[i1]].astype(float)
    j = np.searchsorted(b.to, (w[0] + w[1]) / 2); pos = b.p[j]
    fz = pos[2] - (0.31 if pos[2] > 0.2 else 0.08)
    P = P[(P[:, 2] > fz + 0.15) & (P[:, 2] < fz + 1.5)][:, :2] - pos[:2]
    P = P[np.hypot(*P.T) < R]
    k = np.floor(P / 0.05).astype(int); _, u = np.unique(k, axis=0, return_index=True); return P[u]

def score(S, T):
    tt = cKDTree(T); best = 0
    for a0 in np.radians(np.arange(-180, 180, 10)):
        th, t = a0, np.zeros(2)
        for _ in range(15):
            c, s = np.cos(th), np.sin(th); X = S @ np.array([[c, s], [-s, c]]) + t
            d, i = tt.query(X); m = d < 0.3
            if m.sum() < 10: break
            A, B = X[m], T[i[m]]; ca, cb = A.mean(0), B.mean(0); H = (A - ca).T @ (B - cb)
            U, _, Vt = np.linalg.svd(H); Rm = Vt.T @ U.T
            if np.linalg.det(Rm) < 0: continue
            dth = np.arctan2(Rm[1, 0], Rm[0, 0]); th += dth
            t = Rm @ (t - ca) + cb if False else (cb - (Rm @ ca)) + Rm @ t
        c, s = np.cos(th), np.sin(th); X = S @ np.array([[c, s], [-s, c]]) + t
        f = (tt.query(X)[0] < 0.07).mean()
        best = max(best, f)
    return best

refs = {'F01ref(static 2m)': local('static_F01', [70, 131]), 'F01ref(static 1m)': local('static_F01', [2, 51]),
        'F05ref(F05b G1)': local('walk_F05b', G['walk_F05b'][0]['windows'][-1])}
for k, g in enumerate(G['walk_A'], 1):
    refs[f'A-G{k}'] = local('walk_A', max(g['windows'], key=lambda w: w[1] - w[0]))
for bag in ['walk_A', 'walk_B', 'walk_C', 'walk_F05b']:
    print('==', bag)
    for k, g in enumerate(G[bag], 1):
        S = local(bag, max(g['windows'], key=lambda w: w[1] - w[0]))
        sc = {n: score(S, T) * 0.5 + score(T, S) * 0.5 for n, T in refs.items() if not (bag == 'walk_A' and n == f'A-G{k}')}
        top = sorted(sc.items(), key=lambda x: -x[1])[:3]
        print(f"  G{k:<3d} t={g['t0']:5.0f} dur={g['dur']:5.1f}  " + '  '.join(f'{n}:{v:.2f}' for n, v in top))
