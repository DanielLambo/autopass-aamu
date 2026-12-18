"""Run the estimator on the dev segment only; diagnostics (no tape comparison)."""
import json, sys
from pathlib import Path
import numpy as np, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
sys.path.insert(0, str(Path(__file__).parent))
from widthest import Bag, estimate, load_config, heading_frame, yaw_of
cfg = load_config(); D = Path.home() / 'autopass/data/2026-12-17/cache'
b = Bag(D / 'static_F01.npz'); t0, t1 = cfg['dev_segment']['t_rel_s']
R = [estimate(P, pos, q, 'gap', cfg) | {'t': tm} for tm, P, pos, q in b.sweeps(t0, t1, cfg['sweep_msgs'])]
w = np.array([r['width'] if r['width'] is not None else np.nan for r in R])
print('sweeps', len(R), 'detected', np.isfinite(w).sum(), 'reasons', {k: sum(r['reason'] == k for r in R) for k in set(r['reason'] for r in R)})
print('SD %.2f cm  range %.1f-%.1f cm  d %.2f m' % (np.nanstd(w, ddof=1) * 100, np.nanmin(w) * 100, np.nanmax(w) * 100, np.nanmean([r.get('d', np.nan) for r in R])))
print('edges left/right', np.nanmean([r.get('left', np.nan) for r in R]), np.nanmean([r.get('right', np.nan) for r in R]), 'wall angle', np.nanmean([r.get('wall_angle_deg', np.nan) for r in R]))
