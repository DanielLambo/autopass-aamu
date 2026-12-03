"""S6: what a per-feature commit test costs you at the level of a whole route.

A route is passable only if every opening on it is. A commit rule wrong at most alpha
per feature is wrong up to 1 - (1-alpha)^n over an n-feature route. This measures that
in the simulator, and measures what fixing it costs.

  naive       every feature tested at alpha = Phi(-z)        (Reports 2 and 3)
  allocated   every feature tested at alpha / n              (shield.route_alpha)

Routes are composed by drawing n single-feature missions from a pool run under the same
config, which assumes the features' errors are independent. They are not quite --
every feature goes through the same calibration -- which is exactly why the allocation
is Bonferroni rather than Sidak. The composed figure is therefore the optimistic case,
and the real route error is at least this bad.

What a smoke run already shows (pool 60, so treat the numbers as directional only):
the measured route error is 0 at every n, with the noise floor at 1 cm and at 3 cm. That
is not a refutation -- it is that the per-feature error in this simulator is itself 0,
as Report 2 found (the confidence rule took unsafe commits to 0/600). The union bound is
a WORST-CASE statement and this simulator sits nowhere near the worst case, because its
sensing model is optimistic: Gaussian noise, independent sweeps by construction, and a
bias bound that holds everywhere.

So the risk side of this result has to come from the worst-case null (doors exactly at
the requirement with bias at its bound), which is what S1 measures, composed over n
features; and the cost side from here. Whether the correction is actually needed on the
robot is an empirical question the physical calibration settles, not this script.

Run:  python tools/s6_route_error.py --pool 600 --routes 4000 --out results_route
      python tools/s6_route_error.py --quick                  (small, for a smoke test)
"""
import argparse, json, os, sys, time
from multiprocessing import Pool

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from autopass_sim.world import make_world                      # noqa: E402
from autopass_sim.observability import ObsModel                # noqa: E402
from autopass_sim.mission import Config, run_mission           # noqa: E402
from autopass_sim.shield import alpha_from_z, route_error_bound  # noqa: E402

_MODEL = None


def _init(calib, floor, rho_calib):
    global _MODEL
    _MODEL = ObsModel(calib, floor=floor, rho_calib=rho_calib or None)


def _one(args):
    wseed, layout, kw = args
    world = make_world(np.random.default_rng(wseed), layout, stress=True)
    cfg = Config(planner="astar", lam=4.0, protocol="trusted", **kw)
    r = run_mission(world, cfg, _MODEL, np.random.default_rng(wseed * 101 + 7))
    return dict(outcome=r.outcome, time=r.time, scans=r.dwell_scans)


def pool_run(pool, n_worlds, kw, layouts=("room", "corridor")):
    jobs = [(i, layouts[i % len(layouts)], kw) for i in range(n_worlds)]
    return pool.map(_one, jobs)


def compose(missions, n, n_routes, rng):
    """Draw n missions per route; a route is certified only if every segment committed."""
    idx = rng.integers(0, len(missions), size=(n_routes, n))
    out = dict(certified=0, wrong=0, unresolved=0, time=0.0, scans=0)
    for row in idx:
        segs = [missions[j] for j in row]
        out["time"] += sum(s["time"] for s in segs)
        out["scans"] += sum(s["scans"] for s in segs)
        if any(s["outcome"] not in ("success", "unsafe") for s in segs):
            out["unresolved"] += 1
            continue
        out["certified"] += 1
        if any(s["outcome"] == "unsafe" for s in segs):
            out["wrong"] += 1
    for k in ("time", "scans"):
        out[k] /= n_routes
    for k in ("certified", "wrong", "unresolved"):
        out[k + "_frac"] = out[k] / n_routes
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pool", type=int, default=600, help="missions per config")
    ap.add_argument("--routes", type=int, default=4000)
    ap.add_argument("--n", type=int, nargs="+", default=[1, 2, 4, 6, 8])
    ap.add_argument("--shield", default="fixed", choices=["fixed", "bonferroni", "mixture"])
    ap.add_argument("--calib", default="calib.json")
    ap.add_argument("--rho-calib", default="calib_rho.json")
    ap.add_argument("--floor", type=float, default=1.0)
    ap.add_argument("--out", default="results_route")
    ap.add_argument("--procs", type=int, default=os.cpu_count())
    ap.add_argument("--quick", action="store_true")
    a = ap.parse_args()
    if a.quick:
        a.pool, a.routes, a.n = 60, 500, [1, 4, 8]

    os.makedirs(a.out, exist_ok=True)
    alpha = alpha_from_z(2.0)
    rng = np.random.default_rng(0)
    t0 = time.time()
    rows = []
    with Pool(a.procs, initializer=_init, initargs=(a.calib, a.floor, a.rho_calib)) as pool:
        naive = pool_run(pool, a.pool, dict(shield_mode=a.shield, n_route_features=1))
        for n in a.n:
            alloc = naive if n == 1 else pool_run(
                pool, a.pool, dict(shield_mode=a.shield, n_route_features=n))
            for label, miss in (("naive", naive), ("allocated", alloc)):
                s = compose(miss, n, a.routes, rng)
                rows.append(dict(shield=a.shield, allocation=label, n_features=n,
                                 bound=route_error_bound(alpha, n,
                                                         allocated=(label == "allocated")),
                                 **s))
                print(f"{a.shield:>10} {label:>9} n={n:<2} "
                      f"certified {s['certified_frac']:.3f}  "
                      f"route error {s['wrong_frac']:.4f}  "
                      f"unresolved {s['unresolved_frac']:.3f}  "
                      f"scans {s['scans']:.1f}  time {s['time']:.1f}s", flush=True)

    path = os.path.join(a.out, f"route_error_{a.shield}.json")
    with open(path, "w") as f:
        json.dump(dict(args=vars(a), alpha=alpha, rows=rows), f, indent=1)
    print(f"\n{len(rows)} rows -> {path}   ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
