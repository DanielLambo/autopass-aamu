"""P2a: find stops from odom (frozen rule) and draw a top-down PNG per walk with numbered stops.
-> results/report4/stops_<bag>.png, results/report4/stops.json  (no widths, no errors)"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from widthest import Bag, load_config, yaw_of

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/report4'
DATA = Path.home() / 'autopass/data/2026-12-17'
cfg = load_config()
BAGS = sys.argv[1:] or ['walk_A', 'walk_B', 'walk_C', 'walk_F05b']


def find_stops(b):
    c = cfg['stops']
    t, v, P = b.speed(c['speed_dt_s'])
    still = v < c['speed_thr_mps']
    out, i = [], 0
    while i < len(t):
        if still[i]:
            j = i
            while j + 1 < len(t) and still[j + 1]:
                j += 1
            if t[j] - t[i] >= c['min_dur_s']:
                t0, t1 = t[i] + c['trim_s'], t[j] - c['trim_s']
                k = np.searchsorted(b.to, (t0 + t1) / 2)
                out.append(dict(t0=float(t0), t1=float(t1), dur=float(t1 - t0), x=float(b.p[k, 0]), y=float(b.p[k, 1]),
                                z=float(b.p[k, 2]), yaw_deg=float(np.degrees(yaw_of(b.q[k])))))
            i = j + 1
        else:
            i += 1
    return out, (t, P)


def main():
    allst = {}
    for bag in BAGS:
        b = Bag(DATA / 'cache' / f'{bag}.npz')
        st, (t, P) = find_stops(b)
        allst[bag] = st
        pts = b.pts[::4].astype(float)
        fz = np.percentile(b.p[:, 2], 50) - 0.31          # standing base height above floor ~0.31 m
        m = (pts[:, 2] > fz + 0.2) & (pts[:, 2] < fz + 1.5)
        pts = pts[m]
        fig, ax = plt.subplots(figsize=(13, 13))
        ax.scatter(pts[:, 0], pts[:, 1], s=0.05, c='0.55', rasterized=True)
        ax.plot(P[:, 0], P[:, 1], '-', color='#3b6ea5', lw=1.2, label='odom path')
        ax.plot(P[0, 0], P[0, 1], 'g^', ms=12, label='start')
        for i, s in enumerate(st, 1):
            ax.plot(s['x'], s['y'], 'o', color='#c0504d', ms=9)
            a = np.radians(s['yaw_deg'])
            ax.arrow(s['x'], s['y'], 0.6 * np.cos(a), 0.6 * np.sin(a), color='#c0504d', width=0.03)
            ax.annotate(f"{i}", (s['x'], s['y']), textcoords='offset points', xytext=(8, 8), fontsize=14, weight='bold',
                        color='#c0504d', bbox=dict(boxstyle='round,pad=0.15', fc='white', alpha=0.8, lw=0))
        ax.set_aspect('equal'); ax.grid(alpha=0.3); ax.legend(loc='upper right')
        ax.set_title(f'{bag}: top-down (deskewed points 0.2-1.5 m above floor, whole lap, odom frame; drift visible)\n'
                     f'{len(st)} stops: speed < {cfg["stops"]["speed_thr_mps"]} m/s for >= {cfg["stops"]["min_dur_s"]} s; arrow = heading')
        fig.tight_layout(); fig.savefig(OUT / f'stops_{bag}.png', dpi=75); plt.close(fig)
        print(f'== {bag}: {len(st)} stops')
        for i, s in enumerate(st, 1):
            print(f"  {i:2d}  t={s['t0']:6.1f}-{s['t1']:6.1f}  ({s['dur']:4.1f}s)  x={s['x']:6.2f} y={s['y']:6.2f} z={s['z']:5.2f} yaw={s['yaw_deg']:7.1f}")
    json.dump(allst, open(OUT / 'stops.json', 'w'), indent=1)


if __name__ == '__main__':
    main()
