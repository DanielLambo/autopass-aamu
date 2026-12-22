"""Summarise the real-recording test of the v2 clearance estimator (real_dev.json, real_test.json) -> real_summary.json.
Report 4 widths are the published ones; the v1 rerun on the extracted clouds is only a check of the extraction.
The query block is AFTER THE FACT: it was written once the held-out widths were known, and does not change map_v2.json."""
import json
from pathlib import Path
import numpy as np
O = Path(__file__).resolve().parents[2] / 'results/report5/uncertainty'
rows = [dict(r, split=s) for s in ('dev', 'test') for r in json.load(open(O / f'real_{s}.json'))['rows']]
COR = ('F02', 'F05a', 'F05b', 'F05c'); PROF = {'hospital_bed': 106.7, 'power_wheelchair': 86.4, 'ada_default': 81.3, 'manual_wheelchair': 76.2, 'walker': 66.0}


def stat(e, n):
    e = np.array(e, float)
    return dict(visits=n, returned=len(e), mae_cm=float(abs(e).mean()) if len(e) else None, mean_error_cm=float(e.mean()) if len(e) else None, over10=int((abs(e) > 10).sum()), errors=[round(float(x), 1) for x in e])


def block(g):
    f = lambda k: [k(r) - r['tape'] for r in g if k(r) is not None]
    return dict(report4=stat(f(lambda r: r['report4']), len(g)), v2_all=stat(f(lambda r: r['v2']['width_cm']), len(g)), v2_trusted=stat(f(lambda r: r['v2']['width_cm'] if r['v2']['trusted'] else None), len(g)))


out = {'dev_F05b': block([r for r in rows if r['split'] == 'dev'])}
T = [r for r in rows if r['split'] == 'test']
out['held_out_corridors'] = block([r for r in T if r['feature'] in COR])
for f in ('F02', 'F05a', 'F05c'): out[f'held_out_{f}'] = block([r for r in T if r['feature'] == f])
out['wall_openings_cross_check'] = block([r for r in T if r['feature'] not in COR])
d = [(r['feature'], r['walk'], r['group'], r['report4'], r['v1_rerun']) for r in rows]
both = [abs(a - b) for *_, a, b in d if a is not None and b is not None]
out['extraction_check'] = dict(n_both=len(both), median_abs_diff_cm=float(np.median(both)), max_abs_diff_cm=max(both), detection_differs=[x for x in d if (x[3] is None) != (x[4] is None)])
# what the trusted readings would answer, bias bound = largest error on the OTHER openings (Report 4 widths for walls, trusted v2 for corridors)
err = {}
for r in rows:
    w = r['report4'] if r['feature'] not in COR else r['v2']['width_cm'] if r['v2']['trusted'] else None
    if w is not None: err.setdefault(r['feature'], []).append(abs(w - r['tape']))
Q = {}
for f in COR:
    g = [r for r in rows if r['feature'] == f]; t = [r for r in g if r['v2']['trusted']]; tape = g[0]['tape']
    if len(t) < .5 * len(g) or np.ptp([r['v2']['width_cm'] for r in t]) > 10: Q[f] = dict(trusted_visits=[len(t), len(g)], usable=False); continue
    w = float(np.mean([r['v2']['width_cm'] for r in t])); se = float(np.sqrt(sum(r['v2']['se_cm'] ** 2 for r in t)) / len(t)); B = max(max(v) for k, v in err.items() if k != f); h = B + 2 * se
    v = {k: 'PASS' if w - q >= h else 'FAIL' if q - w >= h else 'FLAG' for k, q in PROF.items()}
    Q[f] = dict(trusted_visits=[len(t), len(g)], usable=True, width_cm=w, error_cm=w - tape, bias_bound_cm=B, half_width_cm=h, bound_covers_tape=bool(abs(w - tape) <= h), verdicts=v,
                wrong=[k for k in v if v[k] != 'FLAG' and v[k] != ('PASS' if tape > PROF[k] else 'FAIL')])
out['queries_after_the_fact'] = Q
json.dump(out, open(O / 'real_summary.json', 'w'), indent=1)
print(json.dumps(out, indent=None))
