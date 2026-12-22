"""Collect every quotable number (with n, interval, data source, dev/held-out label) into the shared Report 5.1 folder."""
import json, math, shutil, subprocess, sys
from pathlib import Path
ROOT = Path(__file__).resolve().parents[2]; O = ROOT / 'results/report5/uncertainty'; D = Path(sys.argv[1])
E, S, C, T = (json.load(open(O / f)) for f in ('error_sources.json', 'sequential.json', 'config_clearance.json', 'synthetic_test.json'))
R4 = json.load(open(ROOT / 'results/report4/p2.json')); c = E['components']; SAVED = 'saved Report 4 sweeps'
def q(v, n, src, status, ci=None, **k): return dict(value=v, n=n, interval95=ci, source=src, status=status, **k)
A = S['audit']; rob = E['robust_factors']; mult = math.sqrt(rob['vif'] * rob['noise_var'] / ((1 + .0743) / (1 - .0743)))
res = dict(
    commit=subprocess.run(['git', 'rev-parse', 'HEAD'], cwd=ROOT, capture_output=True, text=True).stdout.strip(), branch='report5-uncertainty',
    before_report4=dict(mae_all_cm=q(R4['overall']['MAE_cm'], 18, 'raw bags, Report 4', 'as published'), coverage=q(8 / 18, 18, 'raw bags, Report 4', 'as published', E['coverage']['95']['report4_all_ci']), queries=q(E['queries_report4']['counts'], 35, SAVED, 'reproduced exactly')),
    error_sources=dict(share_of_squared_error_on_flagged_openings=q(E['error_mass']['untrusted_share'], 18, SAVED, 'development'), mae_trusted_cm=q(E['error_mass']['mae_trusted'], 8, SAVED, 'development'),
        between_opening_sd_cm=q(c['between_opening_sd_cm'], '3 openings, 10 visits', SAVED, 'descriptive', c['between_opening_ci95']), between_visit_sd_cm=q(c['between_visit_sd_cm'], '10 visits', SAVED, 'descriptive', c['between_visit_ci95']),
        averaged_sweep_noise_cm=q(c['se_of_visit_mean_median_cm'], '10 visits', SAVED, 'descriptive'), single_sweep_sd_cm=q(c['sweep_sd_pooled_cm'], '431 sweeps', SAVED, 'descriptive'), variance_shares=[c['share_opening'], c['share_visit'], c['share_noise']]),
    bias_bound=dict(leave_one_opening_out_cm=E['B_lofo'], deploy_cm=E['B_deploy'], coverage_gap_openings=q(6 / 8, 8, SAVED, 'held out by opening', E['coverage']['95']['lofo_gap_ci'], mean_half_width_cm=E['coverage']['95']['mean_half_width_cm'], openings_covered='2 of 3'), openings_needed={'75%': 3, '90%': 9, '95%': 19}),
    queries=q(E['queries_report5']['counts'], 35, SAVED, 'development: the self-checks were written after the Report 4 failures were known', grid=E['queries_report5']['grid'], route=E['queries_report5']['route']),
    stopping_replay={k: v for k, v in E['replay'].items() if k != 'rows'},
    guarantee=dict(alpha=S['alpha'], trials=S['trials'], wrong_pass=A, robust_factors=S['robust'], half_width_multiplier_vs_report4=mult, z_multipliers=S['cost_z'],
        proven=['exact one-sided boundary: Gaussian independent sweeps, any stopping time, |bias| <= B', 'exact boundary with end correction: Gaussian AR(1) with known correlation in [0,1), equal sweep noise within a visit, any stopping time, |bias| <= B', 'splitting alpha over openings (union bound)', 'total wrong PASS <= alpha + P(|bias| > B) + P(undetected geometric failure) (union bound)'],
        simulated_only=['Report 4 inflated rule under AR(1)', 'robust rule', 'wrong correlation, slow drift, shared visit error, heavy tails, wrong noise level', 'resampled real residuals']),
    clearance_v2_synthetic=dict(T['summary'], source='synthetic scenes', status='held out (300 seeds, run once after freezing)'), sweep_diagnostics=S['diagnostics'], map_v2='map_v2.json')
for w in ('dev', 'test'):
    f = O / f'real_{w}.json'
    if f.exists(): res[f'clearance_v2_real_{w}'] = dict(json.load(open(f)), source='raw bags', status='development' if w == 'dev' else 'held out')
res['clearance_v2_synthetic']['status'] = 'held out for the first frozen config (commit 51099ef), 300 seeds'
res['clearance_v2_synthetic_final'] = dict(json.load(open(O / 'synthetic_test2.json'))['summary'], source='synthetic scenes', status='held out: final config (commit 0432bb0), 300 fresh seeds, run once')
res['clearance_v2_real_summary'] = dict(json.load(open(O / 'real_summary.json')), source='raw bags')
json.dump(res, open(D / 'results.json', 'w'), indent=1)
for f in ('map_v2.json', 'config_clearance.json', *[p.name for p in O.glob('fig_*.png')]): shutil.copy(O / f, D / f)
print('multiplier', mult); print(json.dumps(T['summary'], indent=0))
