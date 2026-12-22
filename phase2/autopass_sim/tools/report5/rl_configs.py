"""Environment settings shared by the Report 5 RL experiments. `python tools/report5/rl_configs.py NAME` prints
the JSON for ppo_lag --robot."""
import json, os, sys

_P1 = json.load(open(os.path.join(os.path.dirname(__file__), "../../results/report4/p1.json")))
NOISE = dict(a=_P1["sigma_w_fit"]["a"], p=_P1["sigma_w_fit"]["p"], B=_P1["B_cm"], phi=_P1["phi"])
CONFIGS = {
    # Report 4 S4 conditions: measured noise, but the policy still gets the privileged inputs
    "privileged": dict(noise=NOISE, geom="true", detect=False, widths="agent", shield_rule="mixture"),
    # what the Go2 can know: believed geometry, openings detected on the way, widths independent of the agent
    "robot": dict(noise=NOISE, geom="belief", detect=True, widths="independent", shield_rule="mixture"),
}

if __name__ == "__main__":
    print(json.dumps(CONFIGS[sys.argv[1]]))
