"""Merge every Report 5 result file into one results.json.   python tools/report5/collect.py OUT.json"""
import json, os, sys
R, o = "results/report5", {}
for f in ("routes/select", "routes/static", "routes/travel", "routes/checks", "routes/dec17", "leaks/leaks", "rl/diag", "rl/final"):
    o[f] = json.load(open(f"{R}/{f}.json"))
o["_about"] = dict(branch="report5-routes", simulated=[k for k in o if k != "routes/dec17"], real_map=["routes/dec17"],
                   not_held_out=["routes/dec17"], intervals="95%, resampling floors (routes) or episodes (rl)")
json.dump(o, open(sys.argv[1], "w"), indent=1)
