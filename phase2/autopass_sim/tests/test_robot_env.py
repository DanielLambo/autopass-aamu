"""RobotEnv: no privileged information, measured noise, and the stronger baselines."""
import numpy as np
import pytest
from autopass_rl.env import OBS_GLOBAL, OBS_DOOR
from autopass_rl.policies import ExpectedTime, RulePolicy, RuleStop, pass_probability, random_policy, rollout
from autopass_rl.robot_env import RobotEnv

NOISE = dict(a=0.93, p=1.26, B=5.26, phi=0.07)


def make(**kw):
    return RobotEnv(noise=NOISE, shield=True, **kw)


def test_undetected_doors_are_hidden_and_masked():
    env, seen = make(), 0
    for s in range(30):
        obs, info = env.reset(seed=s)
        assert env.detected or info["outcome"] is None
        for i, d in enumerate(env.doors):
            if d.id not in env.detected:
                seen += 1
                assert not obs[OBS_GLOBAL + i * OBS_DOOR:][:OBS_DOOR].any()
                assert not info["action_mask"][i * 5:(i + 1) * 5].any() and not info["action_mask"][env.A_COMMIT + i]
    assert seen > 0


def test_observation_does_not_depend_on_true_width_before_measuring():
    """Same seed, all true widths shifted: with no sweep fused, the door geometry features must not move."""
    env = make(detect=False)
    env.reset(seed=3); env.memory = {k: [] for k in env.memory}; env._raw = {k: [] for k in env._raw}
    a = env._obs()
    for d in env.world.doors:
        d.w += 0.02
    assert np.array_equal(a, env._obs())


def test_seeded_runs_repeat_exactly():
    env = make()
    a, b = rollout(env, random_policy, 11), rollout(env, random_policy, 11)
    assert a["traj"] == b["traj"] and a["outcome"] == b["outcome"]


@pytest.mark.parametrize("policy", [RulePolicy, RuleStop, ExpectedTime])
def test_no_policy_beats_the_ceiling_or_commits_unsafely(policy):
    env = make()
    for s in range(40):
        r = rollout(env, policy(), s)
        assert r["outcome"] in ("success", "flag", "timeout")
        assert r["outcome"] != "success" or env.resolvable()


def test_pass_probability_is_sensible():
    env = make(detect=False)
    env.reset(seed=1)
    assert pass_probability(env, 0) == (0.6, 10) or 0 <= pass_probability(env, 0)[0] <= 1
    from autopass_sim.mission import Obs
    did = env.doors[0].id
    for m, lo, hi in ((20.0, 0.99, 1.0), (-1.0, 0.0, 0.05)):
        env.memory[did] = [Obs(m, 1.2, 1.2, 0.0, True, NOISE["B"]) for _ in range(12)]
        assert lo <= pass_probability(env, 0)[0] <= hi
