"""S1: how often the commit rule wrongly PASSes an impassable feature, under repeated looks.

Reports 2 and 3 commit when (m_hat - b) >= z * sigma_m with z = 2 and claim
P(wrong PASS) <= Phi(-2) = 2.3%. That is a single-look bound. The robot tests after every
sweep and stops the first time it passes, so the real error is the probability that the
statistic EVER crosses -- which is larger, and grows with the number of looks
(Armitage, McPherson & Rowe 1969).

This drives mission.py's own `_decide`, not a reimplementation of it, so what is measured
is the rule that actually ships, bias bound and trusted-pose filter included.

The worst-case null: a feature exactly at the agent's requirement (true margin 0) seen
from a trusted pose, with the systematic error sitting at its bound and pointing the way
that favours PASS. Every sweep is then an honest draw and no rule can do better than its
own guarantee, so this is where a rule's bound is tested rather than flattered.

  fixed        z = 2                    (Reports 2 and 3)
  bonferroni   z = Phi^-1(1 - alpha/K)  valid for at most K looks
  mixture      z_t = u(V)/sqrt(V)       valid for any number of looks

phi is the lag-1 correlation of within-dwell sweep noise; the rules see the variance
inflation (1+phi)/(1-phi), so this also tests whether that correction is enough.

Run:  python tools/s1_false_pass.py --trials 20000 --out results_shield
"""
import argparse, json, os, sys, time

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autopass_sim.observability import ObsModel                    # noqa: E402
from autopass_sim.mission import Config, Obs, _decide              # noqa: E402
from autopass_sim.shield import alpha_from_z                       # noqa: E402


def ar1(rng, n_trials, n, phi):
    """Unit-marginal-variance AR(1) noise, shape (n_trials, n)."""
    e = rng.standard_normal((n_trials, n))
    if phi == 0.0:
        return e
    x = np.empty_like(e)
    x[:, 0] = e[:, 0]
    s = np.sqrt(1.0 - phi * phi)
    for t in range(1, n):
        x[:, t] = phi * x[:, t - 1] + s * e[:, t]
    return x


def run_case(model, mode, phi, n_max, trials, d, psi, rng, **cfg_kw):
    """Fraction of trials in which the rule PASSes at least once, at the worst-case null."""
    if model.density:                       # same branch mission.py's _observe takes
        rho = float(model.rho_hat(d, psi))
        sig, b = float(model.sigma_rho(rho, psi)), float(model.bias_rho(rho))
    else:
        sig, b = float(model.sigma(d)), float(model.b_res)
    noise = ar1(rng, trials, n_max, phi) * sig
    cfg = Config(protocol="trusted", shield_mode=mode, ar1_phi=phi, **cfg_kw)
    first = np.full(trials, np.nan)
    for t in range(trials):
        obs = []
        for i in range(n_max):
            # true margin 0, systematic error at its bound and pointing toward PASS
            obs.append(Obs(m=b + noise[t, i], sig=sig, d=d, psi=psi, trusted=True, b=b))
            if _decide(obs, cfg, model)[0] == "PASS":
                first[t] = i + 1
                break
    crossed = np.isfinite(first)
    return dict(mode=mode, phi=phi, n_max=n_max, d=d, psi=psi, sigma_cm=sig, bias_cm=b,
                false_pass=float(crossed.mean()),
                se=float(np.sqrt(crossed.mean() * (1 - crossed.mean()) / trials)),
                median_look=float(np.nanmedian(first)) if crossed.any() else float("nan"))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--trials", type=int, default=20000)
    ap.add_argument("--looks", type=int, nargs="+", default=[1, 5, 10, 20, 40])
    ap.add_argument("--phi", type=float, nargs="+", default=[0.0, 0.3, 0.6])
    ap.add_argument("--modes", nargs="+", default=["fixed", "bonferroni", "mixture"])
    ap.add_argument("--d", type=float, default=2.0, help="viewing distance, m")
    ap.add_argument("--psi", type=float, default=0.0, help="incidence angle, deg")
    ap.add_argument("--calib", default="calib.json")
    ap.add_argument("--rho-calib", default="calib_rho.json")
    ap.add_argument("--floor", type=float, default=1.0)
    ap.add_argument("--K", type=int, default=None, help="Bonferroni K (default: max looks)")
    ap.add_argument("--out", default="results_shield")
    a = ap.parse_args()

    model = ObsModel(a.calib, floor=a.floor, rho_calib=a.rho_calib or None)
    alpha = alpha_from_z(2.0)
    print(f"worst-case null at d={a.d} m, psi={a.psi} deg; nominal single-look error {alpha:.4f}")
    print(f"{'mode':>11} {'phi':>5} {'looks':>6} {'false PASS':>11} {'+/- SE':>8} {'median look':>12}")
    rows, t0 = [], time.time()
    for mode in a.modes:
        for phi in a.phi:
            for n in a.looks:
                r = run_case(model, mode, phi, n, a.trials, a.d, a.psi,
                             np.random.default_rng(hash((mode, phi, n)) % 2**32), shield_K=a.K or max(a.looks))
                rows.append(r)
                print(f"{mode:>11} {phi:>5.1f} {n:>6} {r['false_pass']:>11.4f} "
                      f"{r['se']:>8.4f} {r['median_look']:>12.1f}", flush=True)

    os.makedirs(a.out, exist_ok=True)
    path = os.path.join(a.out, "s1_false_pass.json")
    with open(path, "w") as f:
        json.dump(dict(args=vars(a), alpha=alpha, rows=rows), f, indent=1)
    print(f"\n{len(rows)} rows -> {path}   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
