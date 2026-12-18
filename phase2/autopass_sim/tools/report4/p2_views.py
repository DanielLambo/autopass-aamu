"""P2b: group adjacent stops (same place, lie/stand transitions) and draw a local heading-frame view per group.
No widths or errors computed. -> results/report4/stopviews_<bag>.png, stop_groups.json"""
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from widthest import Bag, load_config, heading_frame, yaw_of, floor_z

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'results/report4'
DATA = Path.home() / 'autopass/data/2026-12-17'
cfg = load_config()
GROUP_DIST, GROUP_GAP = 0.5, 5.0
stops = json.load(open(OUT / 'stops.json'))
groups_all = {}
for bag, st in stops.items():
    b = Bag(DATA / 'cache' / f'{bag}.npz')
    groups = []
    for i, s in enumerate(st, 1):
        if groups and np.hypot(s['x'] - groups[-1]['x'], s['y'] - groups[-1]['y']) < GROUP_DIST and s['t0'] - groups[-1]['t1'] < GROUP_GAP:
            g = groups[-1]; g['stops'].append(i); g['t1'] = s['t1']; g['windows'].append([s['t0'], s['t1']]); g['dur'] += s['dur']
        else:
            groups.append(dict(stops=[i], t0=s['t0'], t1=s['t1'], windows=[[s['t0'], s['t1']]], x=s['x'], y=s['y'], dur=s['dur']))
    groups_all[bag] = groups
    n = len(groups); nc = 4; nr = int(np.ceil(n / nc)) + 1
    fig = plt.figure(figsize=(4.2 * nc, 4.2 * nr))
    ax0 = fig.add_subplot(nr, 1, 1)
    t, v, P = b.speed(0.5)
    pts = b.pts[::6].astype(float)
    fz = np.median(b.p[:, 2]) - 0.31
    m = (pts[:, 2] > fz + 0.2) & (pts[:, 2] < fz + 1.5)
    ax0.scatter(pts[m, 0], pts[m, 1], s=0.03, c='0.6', rasterized=True)
    ax0.plot(P[:, 0], P[:, 1], color='#3b6ea5', lw=1)
    for k, g in enumerate(groups, 1):
        ax0.plot(g['x'], g['y'], 'o', color='#c0504d')
        ax0.annotate(f'G{k}', (g['x'], g['y']), xytext=(5, 5), textcoords='offset points', color='#c0504d', weight='bold')
    pad = 2
    ax0.set_xlim(P[:, 0].min() - pad, P[:, 0].max() + pad); ax0.set_ylim(P[:, 1].min() - pad, P[:, 1].max() + pad)
    ax0.set_aspect('equal'); ax0.set_title(f'{bag}: stop groups G1..G{n} in time order (odom frame)')
    for k, g in enumerate(groups, 1):
        ax = fig.add_subplot(nr, nc, nc + k)
        # use the longest standing window of the group for the view
        w = max(g['windows'], key=lambda w: w[1] - w[0])
        i0, i1 = np.searchsorted(b.tc, w)
        Q = b.pts[b.off[i0]:b.off[i1]].astype(float)
        j = np.searchsorted(b.to, (w[0] + w[1]) / 2)
        pos, q = b.p[j], b.q[j]
        H = heading_frame(Q, pos, yaw_of(q))
        fzz = floor_z(np.c_[H[:, :2], Q[:, 2] - pos[2]], cfg)
        h = Q[:, 2] - pos[2] - (fzz if fzz is not None else -0.3)
        mm = (h > 0.15) & (h < 1.5)
        ax.scatter(-H[mm, 1], H[mm, 0], s=0.4, c=h[mm], cmap='viridis', vmin=0, vmax=1.5)
        ax.plot(0, 0, 'r^', ms=10)
        ax.set_xlim(-2.5, 2.5); ax.set_ylim(-0.5, 4.5); ax.set_aspect('equal'); ax.grid(alpha=0.3)
        ax.set_title(f"G{k} stops {g['stops']}  t={g['t0']:.0f}-{g['t1']:.0f}s ({g['dur']:.0f}s)\nbase z={pos[2]:.2f}", fontsize=9)
    fig.suptitle('Local views: robot at red triangle facing up; right of plot = robot right; colour = height 0.15-1.5 m', y=0.995)
    fig.tight_layout(); fig.savefig(OUT / f'stopviews_{bag}.png', dpi=60); plt.close(fig)
    print(bag, [(f"G{k}", g['stops'], round(g['t0']), round(g['dur'], 1)) for k, g in enumerate(groups, 1)])
json.dump(groups_all, open(OUT / 'stop_groups.json', 'w'), indent=1)
