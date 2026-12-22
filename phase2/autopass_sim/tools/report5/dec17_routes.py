"""Route query on the real Dec 17 map: lab door F01 -> cabinet gap F02 -> cage gate F04 -> panel hallway F05a.

Before: the Report 4 verdicts (every opening trusted, alpha split over the route). After: one bound per opening
over all seven map entries, and no certificate for an opening type without a valid bias bound.
The bias bound in map_v2.json was set on these same openings, so this shows how the planner uses the map. It is
not a held-out test.     python tools/report5/dec17_routes.py /path/to/map_v2.json"""
import json, math, os, sys
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "../.."))
from autopass_sim.atlas import PROFILES                        # noqa: E402
from autopass_sim.shield import z_threshold                    # noqa: E402

ROUTE = ["F01", "F02", "F04", "F05a"]
new = {e["id"]: e for e in json.load(open(sys.argv[1]))["entries"]}
old = {e["id"]: e for e in json.load(open("results/report4/map.json"))}


def verdict(lo_hi, w):
    st = ["PASS" if lo >= w else "FAIL" if hi < w else "FLAG" for lo, hi in lo_hi]
    return "FAIL" if "FAIL" in st else "FLAG" if "FLAG" in st else "PASS", st


rows = []
for p in PROFILES:
    b_old = []
    for i in ROUTE:
        e = old[i]; h = e["bias_bound_cm"] + z_threshold(1 / e["SE_cm"] ** 2, "mixture", alpha=0.05 / len(ROUTE)) * e["SE_cm"]
        b_old.append((e["width_cm"] - h, e["width_cm"] + h))
    b_new = [(new[i]["lower_bound_cm"] if new[i]["lower_bound_cm"] is not None else -math.inf,
              new[i]["upper_bound_cm"] if new[i]["upper_bound_cm"] is not None else math.inf) for i in ROUTE]
    truth = "PASS" if all(new[i]["tape_cm"] >= p.width_cm for i in ROUTE) else "FAIL"
    vn, sn = verdict(b_new, p.width_cm)
    rows.append(dict(agent=p.name, width_cm=p.width_cm, before=verdict(b_old, p.width_cm)[0], after=vn, tape=truth,
                     openings=dict(zip(ROUTE, sn)), check_next=[i for i, s in zip(ROUTE, sn) if s == "FLAG"] if vn == "FLAG" else []))
os.makedirs("results/report5/routes", exist_ok=True)
json.dump(dict(route=ROUTE, alpha=0.05, held_out=False, rows=rows), open("results/report5/routes/dec17.json", "w"), indent=1)
for r in rows: print(r)
