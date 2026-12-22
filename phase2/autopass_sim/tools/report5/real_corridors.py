"""Run the v2 clearance estimator on the real Dec 17 stops extracted by extract_dec17_bags.ipynb.
usage: real_corridors.py <extract_dir> dev|test     dev = F05b only; test = F02, F05a, F05c (+ F01, F03, F04 as a cross-check).
Rule: the config is frozen and committed after dev and BEFORE test is run. Windows and stop-to-feature mapping are Report 4's."""
import glob, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).parent)); sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'report4'))
from clearance import clearance, CFG
from widthest import estimate, load_config, yaw_of
ROOT = Path(__file__).resolve().parents[2]; R4 = ROOT / 'results/report4'; OUT = ROOT / 'results/report5/uncertainty'; V1 = load_config()


class Extract:
    def __init__(self, d, bag):
        Z = [np.load(f) for f in sorted(glob.glob(f'{d}/{bag}_p*.npz'))]; self.t = np.concatenate([z['t'] for z in Z]); self.n = np.concatenate([z['n'] for z in Z])
        self.o = np.concatenate([z['origin'] for z in Z]); self.x = np.concatenate([z['xyz_mm'] for z in Z]); self.e = np.r_[0, np.cumsum(self.n)]; self.odom = np.load(f'{d}/{bag}_odom.npz')['odom']
    def msg(self, i): return self.x[self.e[i]:self.e[i + 1]] / 1000.0 + self.o[i]
    def sweeps(self, t0, t1, k=7):
        a, b = np.searchsorted(self.t, [t0, t1])
        for i in range(a, b - k + 1, k):
            j = min(np.searchsorted(self.odom[:, 0], self.t[i + k // 2]), len(self.odom) - 1); yield np.concatenate([self.msg(m) for m in range(i, i + k)]), self.odom[j, 1:4], self.odom[j, 4:8]


def main(d, which):
    MAP = json.load(open(R4 / 'mapping.json')); GR = json.load(open(R4 / 'stop_groups.json')); p2 = json.load(open(R4 / 'p2.json'))['visits']; ex = {}; rows = []
    for v in p2:
        if (v['feature'] == 'F05b') != (which == 'dev'): continue
        if v["walk"] not in ex: ex[v["walk"]] = Extract(d, v["walk"])
        E = ex[v["walk"]]
        S = [s for w in GR[v['walk']][v['group'] - 1]['windows'] for s in E.sweeps(*w)]; mid = S[len(S) // 2]; r = clearance([s[0] for s in S], mid[1], float(yaw_of(mid[2])))
        r1 = [estimate(s[0], s[1], s[2], v['mode'], V1) for s in S]; ok = [x['width'] * 100 for x in r1 if x['width'] is not None]
        rows.append(dict(feature=v['feature'], walk=v['walk'], group=v['group'], tape=v['tape_cm'], report4=v.get('width_cm'), v1_rerun=float(np.mean(ok)) if len(ok) >= .5 * len(S) else None, v2=r))
        f = lambda x: '  miss' if x is None else f'{x:6.1f}'
        print(v['feature'], v['walk'], v['group'], 'tape', v['tape_cm'], 'R4', f(v.get('width_cm')), 'v1 rerun', f(rows[-1]['v1_rerun']), 'v2', f(r['width_cm']), r['trusted'], r['reasons'], r.get('sides'))
    json.dump(dict(set=which, cfg=CFG, rows=rows), open(OUT / f'real_{which}.json', 'w'), indent=1)


if __name__ == '__main__': main(*sys.argv[1:3])
