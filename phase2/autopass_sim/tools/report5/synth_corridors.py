"""Synthetic check of the v2 clearance estimator against Report 4's v1. SYNTHETIC scenes only: this tests the logic, not the robot.
Scenes: knee-high free-standing panels with tall room walls behind them, cabinet gaps, full-height corridors.
dev seeds 0-59 (used while writing the code); test seeds 1000-1299 (run once on the first frozen config, commit 51099ef);
test2 seeds 2000-2299 (run once on the final config, after the face-direction check was added from the real F05b stops)."""
import json, math, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'report4'))
from clearance import clearance, CFG
from widthest import estimate, load_config
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'results/report5/uncertainty'; V1 = load_config()


def scene(rng, kind):
    w = rng.uniform(.62, 1.05) if kind != 'cabinets' else rng.uniform(.75, 1.2); u0 = rng.uniform(.7, 2.0); L = rng.uniform(1.0, 2.2) if kind != 'cabinets' else rng.uniform(.4, 1.0)
    top = rng.uniform(.35, .55) if kind == 'panels' else rng.uniform(1.5, 2.2); sk = math.radians(rng.uniform(-10, 10)); off = rng.uniform(-.12, .12); q = []
    def wall(p, r, z1, z0=0.0): q.append((np.array(p, float), np.array(r, float), z0, z1))
    d = np.array([math.cos(sk), math.sin(sk)]); nrm = np.array([-d[1], d[0]]); c = np.array([u0, off])
    for s in (1, -1):
        a = c + s * nrm * w / 2; j = rng.uniform(-.1, .1); a = a + d * j; b = a + d * L; wall(a, b, top, .05 if kind == 'panels' else 0)
        o = nrm * s * (.03 if kind == 'panels' else rng.uniform(.4, .9)); wall(a, a + o, top); wall(a + o, b + o, top)
    for s, x in ((1, rng.uniform(1.2, 2.0)), (-1, rng.uniform(1.2, 2.0))): wall([-1, s * x], [6, s * x + rng.uniform(-.3, .3)], 2.6)
    wall([rng.uniform(4.6, 6), -3], [rng.uniform(4.6, 6), 3], 2.6)
    return q, w * 100


def scan(rng, walls, hs, n):
    az = rng.uniform(-math.pi, math.pi, n); el = np.arcsin(rng.uniform(-.75, .85, n)); D = np.c_[np.cos(el) * np.cos(az), np.cos(el) * np.sin(az), np.sin(el)]; o = np.array([.28, 0]); t = np.where(D[:, 2] < 0, hs / -np.minimum(D[:, 2], -1e-9), 1e9)
    for a, b, z0, z1 in walls:
        e = b - a; den = D[:, 0] * e[1] - D[:, 1] * e[0]; den = np.where(abs(den) < 1e-9, 1e-9, den); r = a - o
        k = (r[0] * e[1] - r[1] * e[0]) / den; s = (r[0] * D[:, 1] - r[1] * D[:, 0]) / den; z = hs + k * D[:, 2]; t = np.where((k > .05) & (s >= 0) & (s <= 1) & (z >= z0) & (z <= z1) & (k < t), k, t)
    m = t < 8; t = t[m] + rng.normal(0, .02, m.sum()); return np.c_[o[0] + t * D[m, 0], t * D[m, 1], hs + t * D[m, 2] - .30]


def run(seeds):
    rows = []
    for sd in seeds:
        rng = np.random.default_rng(sd); kind = ('panels', 'cabinets', 'walls')[sd % 3]; q, w = scene(rng, kind); hs = rng.choice([.15, .38]); S = [scan(rng, q, hs, 5500) for _ in range(int(rng.integers(8, 26)))]
        pos = np.zeros(3); r1 = [estimate(s, pos, [0, 0, 0, 1], 'corridor', V1) for s in S]; ok = [r['width'] * 100 for r in r1 if r['width'] is not None]
        v1 = float(np.mean(ok)) if len(ok) >= .5 * len(S) else None; r2 = clearance(S, pos, 0.0)
        rows.append(dict(seed=sd, kind=kind, true=w, v1=v1, v2=r2['width_cm'], trusted=r2['trusted'], se=r2.get('se_cm'), low=r2.get('low_obstacle'), why=r2['reasons']))
    return rows


def summ(rows, k):
    g = [r for r in rows if k in ('all', r['kind'])]; o = dict(n=len(g))
    for v in ('v1', 'v2', 'v2_trusted'):
        e = np.array([r[v[:2]] - r['true'] for r in g if r[v[:2]] is not None and (v != 'v2_trusted' or r['trusted'])]); o[v] = dict(n=len(e), mae=float(abs(e).mean()), median_abs=float(np.median(abs(e))), bias=float(e.mean()), over10=int((abs(e) > 10).sum())) if len(e) else dict(n=0)
    return o


if __name__ == '__main__':
    which = sys.argv[1]; rows = run({'dev': range(60), 'test': range(1000, 1300), 'test2': range(2000, 2300)}[which]); S = {k: summ(rows, k) for k in ('all', 'panels', 'cabinets', 'walls')}
    for k, v in S.items(): print(k, json.dumps(v))
    if which == 'dev': [print(r) for r in rows if r['v2'] is None or abs(r['v2'] - r['true']) > 4][:20]
    json.dump(dict(set=which, cfg=CFG, summary=S, rows=rows), open(OUT / f'synthetic_{which}.json', 'w'), indent=1)
