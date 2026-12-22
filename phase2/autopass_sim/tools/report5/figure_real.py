"""Real-recording figure for the corridor section. usage: figure_real.py [extract_dir]
With an extract folder it first saves the plan-view points of one development stop (F05b stop 3) to plan_F05b_stop3.json."""
import json, math, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
ROOT = Path(__file__).resolve().parents[2]; OUT = ROOT / 'results/report5/uncertainty'
sys.path[:0] = [str(ROOT / 'tools/report5'), str(ROOT / 'tools/report4')]
try: apply_figure_style
except NameError:
    apply_figure_style = lambda **k: plt.rcParams.update({'font.size': 8, 'axes.spines.top': False, 'axes.spines.right': False, 'savefig.dpi': 300, 'legend.frameon': False})
    panel_letter = lambda ax, s, **k: ax.text(-.16, 1.03, s, transform=ax.transAxes, weight='bold', fontsize=10); check_figure = lambda *a, **k: None
if len(sys.argv) > 1 and Path(sys.argv[1]).is_dir():
    import clearance as C, real_corridors as RC
    E = RC.Extract(sys.argv[1], 'walk_F05b'); w = json.load(open(RC.R4 / 'stop_groups.json'))['walk_F05b'][2]['windows']; S = [s for x in w for s in E.sweeps(*x)]; mid = S[len(S) // 2]; yaw = float(RC.yaw_of(mid[2]))
    A = np.concatenate([C.to_heading(s[0], mid[1], yaw) for s in S]); fz = C.floor_height(A, C.CFG['floor']); z = A[:, 2] - fz; X = np.c_[A[:, :2], z][(z > .08) & (z < 1.5)]
    F = X[(X[:, 0] > .2) & (X[:, 0] < 4.5) & (abs(X[:, 1]) < 2.2)]; p = C._find_pair(F, C.CFG); q = C._refine(F, p, C.CFG); u = np.array(p['u']); c, s = math.cos(p['th']), math.sin(p['th']); L = []
    for k in 'lr': b = q['L'][k][0] + q['L'][k][1] * u; L.append([(u * c - b * s).tolist(), (u * s + b * c).tolist()])
    V = X[(X[:, 0] > -.6) & (X[:, 0] < 4.6) & (abs(X[:, 1]) < 2.3)]; V = V[np.random.default_rng(0).permutation(len(V))[:6000]]
    json.dump(dict(points=np.round(V, 3).tolist(), faces=L, width_cm=q['width'] * 100), open(OUT / 'plan_F05b_stop3.json', 'w'))
P = json.load(open(OUT / 'plan_F05b_stop3.json')); rows = [dict(r, dev=s == 'dev') for s in ('dev', 'test') for r in json.load(open(OUT / f'real_{s}.json'))['rows'] if r['feature'] in ('F02', 'F05a', 'F05b', 'F05c')]
BLUE, RED, GREY = '#1F5FA8', '#C0452B', '#6B6B6B'

# Shows: Real corridor recordings: plan view of one stop between knee-high panels, and width error by visit for both estimators. Report 5.1 errors span -29.2 to 13.9 cm, Report 4 errors -26.8 to 95.3 cm.
# Methods:
# 1. Left: all lidar returns 8 to 150 cm above the floor from one development stop, added together, seen from above; a random 6,000 are drawn.
# 2. Right: width error against tape for each stop; the 78.5 cm panels were used for development, the other three were scored once.
# 3. Filled circles passed the estimator's own check, open circles failed it; Report 4 values are the published ones.
# 4. Stops where an estimator returned no width are counted at the right.
apply_figure_style(sizes=(9, 8, 7)); fig, (a, b) = plt.subplots(1, 2, figsize=(7.2, 3.3), gridspec_kw=dict(width_ratios=[1.05, 1], wspace=.62))
X = np.array(P['points']); sc = a.scatter(X[:, 0], X[:, 1], c=X[:, 2], s=1.2, cmap='viridis', vmin=0, vmax=1, lw=0, rasterized=True)
for x, y in P['faces']: a.plot(x, y, color=RED, lw=2)
a.plot(0, 0, '>', color='k', ms=7); a.text(0, -.48, 'robot', ha='center', fontsize=8); a.set_aspect('equal'); a.set_xlim(-.7, 4.7); a.set_ylim(-2.4, 2.4); a.set_xlabel('Forward (m)'); a.set_ylabel('Left (m)')
a.text(2.2, 0, f"{P['width_cm']:.1f} cm", color=RED, fontsize=8, va='center', ha='center'); a.set_title('The panels show up once a stop is added up'); cb = fig.colorbar(sc, ax=a, orientation='horizontal', shrink=.8, pad=.2); cb.set_label('Height above floor (m)'); panel_letter(a, 'a')
NAME = [('F05b', 'Panels 78.5 cm\n(development)'), ('F02', 'Cabinet gap\n98.5 cm'), ('F05a', 'Panels\n65.5 cm'), ('F05c', 'Panels\n84.5 cm')]
b.axvspan(-5, 5, color='#E6E6E6', zorder=0); b.axvline(0, color=GREY, lw=.7, zorder=1)
for i, (f, nm) in enumerate(NAME):
    g = [r for r in rows if r['feature'] == f]; y = 3 - i
    for dy, col, v in ((.17, BLUE, 'v2'), (-.17, RED, 'r4')):
        pts = [((r['v2']['width_cm'], r['v2']['trusted']) if v == 'v2' else (r['report4'], True)) for r in g]; n = sum(w is None for w, _ in pts); pts = [(w - g[0]['tape'], t) for w, t in pts if w is not None]
        for k, (e, t) in enumerate(pts): b.scatter(e, y + dy, s=26, marker='o' if v == 'v2' else '^', facecolor=col if t else 'white', edgecolor=col, lw=1, zorder=3)
        b.text(112, y + dy, f'{n}/{len(g)}', fontsize=7, va='center', color='k')
b.text(112, 3.52, 'missed', fontsize=7); b.set_yticks([3, 2, 1, 0], [n for _, n in NAME]); b.set_xlim(-38, 108); b.set_ylim(-.5, 3.5); b.set_xlabel('Width error against tape (cm)')
for m, fc, ec, l in (('o', BLUE, BLUE, 'Report 5.1, trusted'), ('o', 'white', BLUE, 'Report 5.1, flagged'), ('^', RED, RED, 'Report 4')): b.scatter([], [], marker=m, facecolor=fc, edgecolor=ec, s=26, lw=1, label=l)
b.legend(loc='upper center', bbox_to_anchor=(.45, -.2), ncol=2, fontsize=7, handletextpad=.2, columnspacing=1); b.set_title('No more jumps to the wall behind', pad=14); panel_letter(b, 'b', dx=-.45, dy=1.09)
fig.savefig(OUT / 'fig_real_corridors.png', dpi=300); check_figure(fig, str(OUT / 'fig_real_corridors.png'), final_width_in=7.2, min_pt=7); plt.close(fig)
