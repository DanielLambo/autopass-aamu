"""P2d: low points (2-20 cm above floor) ahead of each stop group, to spot the F06 wedge ramp. No widths."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from widthest import Bag, load_config, heading_frame, yaw_of, floor_z
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'results/report4'; DATA = Path.home() / 'autopass/data/2026-12-17'
cfg = load_config(); G = json.load(open(OUT / 'stop_groups.json'))
for bag in ['walk_A', 'walk_B', 'walk_C']:
    b = Bag(DATA / 'cache' / f'{bag}.npz'); gs = G[bag]; nc = 6; nr = int(np.ceil(len(gs) / nc))
    fig, axs = plt.subplots(nr, nc, figsize=(3.3 * nc, 3.6 * nr)); axs = axs.ravel()
    for k, g in enumerate(gs):
        w = max(g['windows'], key=lambda w: w[1] - w[0]); i0, i1 = np.searchsorted(b.tc, w)
        Q = b.pts[b.off[i0]:b.off[i1]].astype(float); j = np.searchsorted(b.to, sum(w) / 2); pos, q = b.p[j], b.q[j]
        H = heading_frame(Q, pos, yaw_of(q)); fz = floor_z(np.c_[H[:, :2], Q[:, 2] - pos[2]], cfg)
        h = Q[:, 2] - pos[2] - (fz if fz is not None else -0.3)
        m = (h > 0.02) & (h < 0.20) & (H[:, 0] > 0) & (H[:, 0] < 3.5) & (np.abs(H[:, 1]) < 2)
        axs[k].scatter(-H[m, 1], H[m, 0], s=0.5, c=h[m], cmap='plasma', vmin=0.02, vmax=0.2)
        axs[k].set_xlim(-2, 2); axs[k].set_ylim(0, 3.5); axs[k].set_aspect('equal'); axs[k].grid(alpha=.3)
        axs[k].set_title(f"G{k+1} t={g['t0']:.0f} ({g['dur']:.0f}s) n={m.sum()}", fontsize=8)
    for a in axs[len(gs):]: a.axis('off')
    fig.suptitle(f'{bag}: points 2-20 cm above floor ahead of each stop (colour = height); looking for the 9 cm wedge ramp')
    fig.tight_layout(); fig.savefig(OUT / f'lowview_{bag}.png', dpi=60); plt.close(fig)
