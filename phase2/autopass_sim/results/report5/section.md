# Agent-specific routes from one map, and why RL lost its edge

Report 4 measured openings and answered pass or fail. This section uses the same kind of map to generate routes: one survey, then a different safe route for each person or robot who asks. It also follows up on Report 4's RL result, using stronger baselines and a simulator that no longer hands the policy information the robot wouldn't have.

**What the data are.** Everything here is simulated, using the noise measured on the Go2 on Dec 17 (width noise, sweep correlation and the 5.3 cm bias bound). The one exception is the Dec 17 map example, which is real. The simulated buildings have 20 rooms and an assumed mix of door widths. They aren't a model of ETB.

## Routes

### The map stores widths, and the agent comes later

Each opening keeps one number for planning, a lower bound on its width. An agent brings its required width, and the planner returns the shortest route whose every opening has a bound above that width. Nothing in the map depends on who is asking.

For a given start and goal, the best route only changes when the required width passes the narrowest opening on it. So a handful of stored routes covers every possible width. In the simulated buildings the average was 1.7 routes per trip, and the most was 5.

![One survey, several routes](fig_atlas.png)

*Left: one simulated floor and trip. Right: the shortest certified route for any required width. The hospital bed has no certified route here.*

### The error budget has to cover the whole map

Report 4 split the allowed error over the openings on the route. That's right for a route fixed in advance. It isn't right when the planner picks the route from the same measurements, because it tends to pick the openings that happened to read too wide.

The fix is to split the error over every opening in the map. The argument is short:

1. Give each of the M openings a lower bound that fails with probability at most α/M, at any stopping time.
2. Then with probability at least 1 − α, no bound in the map is above its true width.
3. Whenever that holds, every route built from openings whose bounds clear the agent's width is passable. This covers every agent, start and goal at once, however the route was chosen.

This depends on two assumptions: the bias bound is valid for every opening, and the noise model is right.

![Wrong routes against the number of openings to choose from](fig_selection.png)

*Worst case: every candidate opening is exactly at the requirement and reads wide by the full bias bound. 20,000 simulated surveys per point.*

| Parallel openings | Split over the route | Split over the map |
|---|---|---|
| 1 | 1.5% | 1.5% |
| 4 | 5.8% | 1.2% |
| 8 | 11.0% | 1.0% |
| 16 | 20.9% | 1.1% |

The promised limit is 5%. The correct version costs very little: in ordinary simulated buildings it certified a route on 58.9% of the trips that had one, against 59.5% for the route split.

### Compared with simpler maps

The table covers 200 buildings, 5 trips each and 5 agents. "Wrong" means the route includes an opening the agent doesn't fit through.

| Map used for planning | Wrong routes | Passable trips answered correctly |
|---|---|---|
| Measured widths, no error bars | 10.3% (8.8 to 11.8) | 85.4% (83.6 to 87.1) |
| One frozen ADA pass/fail map for everyone | 20.8% (18.5 to 23.1) | 20.4% (17.2 to 23.7) |
| Certified, split over the map | 0 of 1,385 | 58.9% (57.0 to 60.8) |

The frozen ADA map fails in both directions. It sends 81% of hospital beds and 23% of power wheelchairs down routes they can't use, and it finds a route on only 13% of the walker trips that have one. The map with bounds finds one on 92%.

The zero comes from a simulator where the bias always stays inside its bound. When I made the real biases up to 1.5 and 2 times larger than the bound, 0.9% and 3.8% of the certified routes were wrong.

### When nothing is certified, choose what to try

Certified routes alone leave 41% to 43% of passable trips without an answer, mostly because many openings sit within the bias bound of what the agent needs. For those openings the map still gives a probability that this agent fits. The planner uses it to choose between a longer certified route and trying an uncertain opening, counting the time that a dead end costs that agent. This is a version of the Canadian Traveller Problem (Papadimitriou and Yannakakis, 1991).

![Three ways to travel](fig_travel.png)

*300 buildings, 4 trips each, 5 agents. Trip time is relative to the best possible route, over the trips that arrived.*

| Policy | Reaches the goal when it's possible | Dead ends per trip |
|---|---|---|
| Certified routes only | 57.5% (55.8 to 59.3) | 0 |
| Try the shortest route, replan at a dead end | 100% | 0.33 (0.31 to 0.35) |
| Least expected time (new) | 98.3% (97.7 to 98.7) | 0.13 (0.12 to 0.14) |

The new policy has 62% fewer dead ends than the optimistic one, and its average cost is 4.3 s lower per trip (95% interval 2.8 to 5.8). That cost charges 600 s for not arriving. It gives up on 1.7% of the trips that were possible, when the only openings left look very unlikely to fit.

The size of the time advantage depends on which trips are counted. In my first run I left out trips with no passable route, and there the new policy cost 6.4 s *more* than the optimistic one. The robot can't know in advance which trips are impossible, so I now count them all. The drop in dead ends shows up both ways.

The probabilities it relies on are close to what happens: openings given about 30%, 50% and 70% turned out passable 37%, 56% and 72% of the time.

### Which openings to measure next

The planner can also say which openings are worth checking by hand, by how much each one holds back the routes people want.

![Hand checks](fig_checks.png)

With 8 checks per building (about 24 openings on average), trips with a certified route rise from 59.3% to 82.4%. Checking the openings closest to a threshold reaches 78.0%, and random checks reach 69.3%. The openings were chosen on one set of trips and scored on another.

### On the real Dec 17 map

I ran the route from the lab door to the panel hallway (F01, F02, F04, F05a) on the updated map from the uncertainty section. Its bias bound was set using these same openings, so this shows how the planner behaves. It isn't a validation.

| Agent | Report 4 | Now | Tape | What to check next |
|---|---|---|---|---|
| Walker | PASS (wrong) | FLAG | FAIL | F02, F05a |
| Manual wheelchair | FLAG | FLAG | FAIL | F02, F04, F05a |
| ADA default | FLAG | FLAG | FAIL | all four |
| Power wheelchair | FAIL | FLAG | FAIL | all four |
| Hospital bed | FAIL | FAIL | FAIL | none |

The wrong walker PASS is gone, but so is the correct power wheelchair FAIL. No agent gets a certified route on this map, because neither corridor-type opening can be trusted yet. There was also only one way through, so choosing between routes still has to be tested on a real floor.

## Why RL no longer beats the rule

In Report 4, putting the measured noise into the simulator cost the RL policy its advantage. These runs find the cause, test stronger baselines and retrain the policy.

### The cause is the bias bound

I turned on one part of the measured noise at a time, using the policy trained in Report 3 and the same 600 episodes as before.

![Scans and moves for each part of the noise](fig_rl_why.png)

*The RL policy is averaged over three training seeds.*

| Noise added | Rule, scans per door | RL, scans per door | RL minus rule |
|---|---|---|---|
| None (Report 3 sensor) | 12.9 | 12.2 | −0.7 (−1.5 to 0.2) |
| Sweep correlation | 13.0 | 12.3 | −0.7 (−1.6 to 0.1) |
| Noise that grows with range | 13.3 | 12.9 | −0.3 (−1.2 to 0.6) |
| Bias bound of 5.3 cm | 19.6 | 23.0 | +3.4 (1.3 to 5.4) |
| All three | 20.1 | 24.5 | +4.4 (2.2 to 6.6) |

Two things happen once the bias bound is large:

- **Many doors can't be decided.** More sweeps shrink the random noise but not the bias. With all three parts on, 75% of the rule's usable sweeps and 69% of the RL policy's go to doors that no amount of scanning can settle.
- **The policy sees numbers it never saw in training.** The bias bound is one of its inputs, and it jumps to about ten times its usual value. When I held that one input in its old range, most of the extra scanning went away (24.5 down to 20.7 scans per door). The policy had also learned to move to a better viewpoint when unsure, which doesn't help when the bias stays the same from every viewpoint. In this simulator it does, by assumption.

Even the Report 3 advantage was small. Without the measured noise, its interval includes zero.

### Information the policy shouldn't have had

| Leak in the Report 3 and 4 simulator | What I found | Fix |
|---|---|---|
| The viewing angle was computed from the door's true width | Two observations are enough to solve for the true width, with a median error under 0.001 cm | Use the width measured so far |
| Door positions known before detection | Named in Report 4 | Doors stay hidden until the robot sees both edges |
| Planning grid cut with the true door widths | Found by reading the code | Every opening drawn at 90 cm |
| Door widths generated around the agent's width | Every episode had a passable door, so a policy could work by elimination | Widths no longer depend on the agent, and 5.8% of episodes have no passable door |

The Report 3 policy never used the first leak. Replacing that input with one based on a standard 90 cm door changed none of 900 episodes.

Walls and furniture are still known in advance, like a floor plan.

### Stronger baselines and a retrained policy

I added two baselines. **Early stop** is the rule plus one check: leave a door once a PASS has become unlikely. **Expected time** also chooses the order of doors by expected mission time. I retrained the RL policy under the measured noise with the Report 3 network and settings, three seeds each, for 250,000 steps instead of 500,000. Reward gains were small and uneven over the last 100,000 steps.

![Final comparison](fig_rl_final.png)

*600 new episodes that weren't used for any development. The dashed line is the share of episodes with at least one door that endless scanning could certify.*

With only the information a robot has:

| Policy | Missions completed | Scans per door | Time (s) |
|---|---|---|---|
| Rule | 81.2% (78.2 to 84.3) | 20.4 | 33.7 |
| Rule with early stop | 80.8% (77.7 to 83.8) | 15.8 | 28.1 |
| Expected time | 80.8% (77.7 to 83.8) | 15.6 | 28.0 |
| RL, Report 3 weights | 75.0% (71.9 to 78.3) | 27.4 | 42.3 |
| RL, retrained | 80.0% (76.9 to 83.1) | 18.5 | 31.4 |
| Limit set by the bias bound | 84.3% | | |

- **Retraining helps.** The new policy uses 1.8 fewer scans per door than the rule (1.1 to 2.6 fewer), and completes 1.2 points fewer missions (0.4 to 1.9 fewer).
- **Early stop is still better than RL.** It uses 2.8 fewer scans per door than the retrained policy (2.0 to 3.5) and completes slightly more missions.
- **Success is close to its limit.** The rule completes 81.2% against a limit of 84.3%. Better planning can save time, but only a smaller bias bound can raise the limit.
- **With the Report 4 inputs, early stop also wins.** It uses 14.6 scans per door against 21.2 for the rule, with about the same success (84.0% and 84.2%).

No policy made an unsafe commit. The simulator keeps the bias inside its bound, so that is built in and isn't evidence of safety on the robot.

## What this means for the paper

The two halves point the same way. The useful step is knowing which openings can't be settled by more scanning, then routing around them or having them checked. That gives a focused claim: **one survey can give every agent its own safe route, and it can say which openings to check next.** I'd leave RL out of the main claim and report it as a baseline.

## Limits

- All results except the Dec 17 map example are simulated.
- The guarantee needs a valid bias bound. The uncertainty section shows that three calibrated openings support only about 75% confidence in one, so this is the main thing Report 5.2 has to fix.
- The mix of door widths, travel speeds, dead-end costs and the 0.5 cm hand-check error are assumed.
- Rooms are empty and convex in the route experiments, and width is the only constraint. Turning space, slopes and thresholds aren't included.
- The route policy learns an opening's true width when the agent reaches it. On the robot that would need a person or a closer measurement.
- The retrained RL used one network and one set of training settings, so it doesn't show that no RL policy could win.

## Reference

Papadimitriou, C. H. and Yannakakis, M. (1991). Shortest paths without a map. *Theoretical Computer Science*, 84(1), 127–150. doi:10.1016/0304-3975(91)90263-2

Code: branch `report5-routes`, scripts in `phase2/autopass_sim/tools/report5/`.
