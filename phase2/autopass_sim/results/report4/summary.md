# Report 4: real Go2 data, 2026-12-17 (branch `report4-seq`)

Real LiDAR data from the Go2 (`/utlidar/cloud_deskewed`, odom frame, zero padding stripped), not simulated, except S1 and S4, which are simulations driven by the numbers measured here. The width estimator and every threshold were frozen on one development segment (static_F01, 2 m) and committed (`b28d6c8`) before any other segment or walk was scored. Tape was not used to choose any value.

## Step −1 / 0: data

| bag | duration (s) | deskewed msgs | odom msgs | size (GB) | status |
|---|---|---|---|---|---|
| static_F01 | 149.15 | 2291 | 22471 | 1.14 | ok |
| walk_A | 479.36 | 7346 | 71692 | 3.71 | ok |
| walk_B | 449.46 | 6879 | 67198 | 3.48 | ok |
| walk_C | 449.36 | 6861 | 67371 | 3.45 | ok |
| walk_C_earlier | 449.35 | 6850 | 67474 | 3.42 | ok |
| walk_F05b | 119.33 | 1825 | 17856 | 0.91 | ok |
| walk_F05c | 119.39 | 1828 | 17897 | 0.90 | ok |

- Every bag was found as a loose `.db3` (renamed by Drive) or inside Drive zip parts -005/-007. No `metadata.yaml` or `.log` was downloaded, so each `metadata.yaml` is **reconstructed** from its db3. All bags open in rosbags, pass sqlite quick_check, and deserialise the first and last message of every topic.
- `walk_C_earlier` is a second, distinct recording named `walk_C_0.db3` (10 min before walk_C), probably the renamed walk_C_interrupted. It is unused.
- Not available: walk_C_interrupted (by that name), static_F02, .log files. Odom is one continuous frame across all bags (drift accumulates).

## Step 1: estimator (frozen)

- Sweep = 7 consecutive deskewed messages (~0.46 s). Heading frame from odom yaw; floor = z-mode below the base; height band 0.15–1.0 m.
- **gap** (F01, F03, F04): RANSAC facing plane (2 cm, normal within 40° of heading). **Deviation from the spec:** the dev door has a stepped facing wall (left face ~35 cm in front of the right), so points are taken within **±40 cm** of the plane, not a few cm. Width = largest lateral gap overlapping ±0.8 m of the heading ray.
- **corridor** (F02, F05a/b/c): sequential RANSAC lines within 30° of heading in a 0.3–3.5 m box; innermost line on each side; width = minimum perpendicular distance over the shared length. There was no corridor dev segment (static_F02 missing). Only code bugs found on synthetic walls were fixed.
- Visit estimate = mean of per-sweep widths; detected if ≥ 50 % of sweeps return a width. Config: `results/report4/config.json`.

## Step 2 / P1: static noise (static_F01)

| segment | role | t (s) | d (m) | sweeps (det.) | mean (cm) | bias vs tape (cm) | SD σ (cm) | lag-1 φ |
|---|---|---|---|---|---|---|---|---|
| 1m | held-out | 1.0–51.5 | 1.05 | 110 (110) | 91.0 | +5.3 | 0.99 | 0.01 |
| 2m | dev | 64.5–132.5 | 2.08 | 149 (147) | 89.3 | +3.6 | 2.36 | 0.14 |

Tape 85.7 cm. Only two still segments exist (1 m, 2 m). The bag ends while walking back, so there is no 3 m segment. The frozen still-segment rule (2D speed) starts the 2 m segment at 64.5 s, during the lie-down. On the dev window alone (70–131 s), SD = 2.27 cm.

| range | wall-plane scatter std (cm) | robust MAD σ (cm) | Tuesday (cm) |
|---|---|---|---|
| <2 m | 2.09 | 1.60 | 0.78 |
| 2-4 m | 2.12 | 2.07 | 1.75 |
| 4-8 m | 1.88 | 2.03 | 2.7 |

Point scatter is ~2 cm and flat with range (fit 2.63·r^-0.21). It does **not** reproduce Tuesday's 0.8 → 2.7 cm range trend. Width noise model: **σ_w(d) = 0.933·d^1.26 cm** (two points, so the fit is exact). **φ = 0.074** (mean of the segments). **B = 5.26 cm** = max |bias| over the static segments. This comes from **one feature (F01) only**, at two distances, one of which is the dev segment.

![sigma vs range](fig_sigma_range.png)

## Step 3 / P2: survey walks

Stops: speed < 0.05 m/s for ≥ 2 s, grouped when within 0.5 m and 5 s (lie/stand transitions). Mapping confirmed by the operator (`mapping.json`). F01 was not visited in walk_C. F06 (ramp) stops are excluded from width stats. walk_F05b/F05c: each stop group is one pass (transits < 3 s dropped).

| feature | geometry | walk | group | sweeps ok/total | detected | width (cm) | error (cm) | d (m) |
|---|---|---|---|---|---|---|---|---|
| F01 | gap | walk_A | G1 | 22/22 | yes | 88.3 | +2.5 | 1.99 |
| F01 | gap | walk_B | G1 | 36/36 | yes | 87.9 | +2.2 | 1.94 |
| F02 | corridor | walk_A | G2 | 21/21 | yes | 80.2 | -18.3 | 1.03 |
| F02 | corridor | walk_B | G3 | 18/23 | yes | 71.7 | -26.8 | 1.47 |
| F02 | corridor | walk_C | G2 | 27/33 | yes | 104.4 | +5.9 | 1.07 |
| F03 | gap | walk_A | G4 | 20/20 | yes | 92.7 | +5.2 | 2.00 |
| F03 | gap | walk_B | G6 | 30/31 | yes | 90.1 | +2.6 | 2.04 |
| F03 | gap | walk_C | G4 | 19/19 | yes | 89.8 | +2.3 | 1.98 |
| F04 | gap | walk_A | G6 | 10/10 | yes | 82.1 | -4.4 | 0.95 |
| F04 | gap | walk_B | G10 | 23/23 | yes | 79.6 | -6.9 | 1.25 |
| F04 | gap | walk_C | G6 | 14/14 | yes | 79.1 | -7.4 | 1.33 |
| F05a | corridor | walk_A | G8 | 0/11 | **MISS** | — | — | — |
| F05a | corridor | walk_B | G11 | 12/25 | **MISS** | — | — | — |
| F05a | corridor | walk_C | G7 | 4/5 | yes | 88.9 | +23.4 | 0.64 |
| F05b | corridor | walk_F05b | G1 | 1/20 | **MISS** | — | — | — |
| F05b | corridor | walk_F05b | G2 | 19/19 | yes | 79.7 | +1.2 | 1.29 |
| F05b | corridor | walk_F05b | G3 | 24/27 | yes | 173.8 | +95.3 | 1.76 |
| F05b | corridor | walk_F05b | G5 | 4/19 | **MISS** | — | — | — |
| F05c | corridor | walk_F05c | G1 | 3/12 | **MISS** | — | — | — |
| F05c | corridor | walk_F05c | G2 | 15/15 | yes | 88.1 | +3.6 | 1.56 |
| F05c | corridor | walk_F05c | G3 | 21/21 | yes | 91.7 | +7.2 | 1.02 |
| F05c | corridor | walk_F05c | G4 | 14/14 | yes | 165.5 | +81.0 | 0.64 |
| F05c | corridor | walk_F05c | G6 | 72/73 | yes | 167.2 | +82.7 | 1.35 |

| feature | tape (cm) | detection | mean width (cm) | error (cm) | SD across visits (cm) |
|---|---|---|---|---|---|
| F01 | 85.7 | 2/2 (not visited: walk_C) | 88.1 | +2.4 | 0.3 |
| F02 | 98.5 | 3/3 | 85.4 | -13.1 | 17.0 |
| F03 | 87.5 | 3/3 | 90.9 | +3.4 | 1.6 |
| F04 | 86.5 | 3/3 | 80.3 | -6.2 | 1.6 |
| F05a | 65.5 | 1/3 | 88.9 | +23.4 | — |
| F05b | 78.5 | 2/4 | 126.7 | +48.2 | 66.6 |
| F05c | 84.5 | 4/5 | 128.1 | +43.6 | 44.2 |

**Overall (all 23 visits):** detection 18/23 (78 %), MAE **21.0 cm**, signed bias **+14.0 cm**. Laps A/B/C only (14 visits): detection 12/14, MAE 9.0 cm, bias -1.6 cm. Mean |per-feature error| 20.0 cm.

Gap mode (F01, F03, F04) detects every visit, with errors +2.4, +3.4, -6.2 cm. Corridor mode is the failure: F02 swings from −27 to +6 cm across walks. F05a is detected in 1 of 3 visits. Several F05b/F05c passes return 165–174 cm, where the estimator locks onto the room walls behind the panels. These are reported as measured. Nothing was hand-fixed.

![width error](fig_width_error.png)

**F06 ramp (bonus, post-hoc method, not frozen):**

| walk | group | visible | slope (°) | rise (cm) | slope face (cm) |
|---|---|---|---|---|---|
| walk_A | G10 | doubtful | 4.4 | 5.4 | 49.6 |
| walk_B | G12 | yes | 13.4 | 9.9 | 35.5 |
| walk_C | G8 | yes | 14.3 | 11.3 | 39.9 |

Expected: rise 8.9 cm, slope face 30.5 cm, ≈ 17°. The ramp is visible in walks B and C (13–14°, rise 10–11 cm, face 35–40 cm). In walk A the best tilted plane is only 4°, which is not distinguishable from floor or clutter.

## Step 4 / P3: calibration coverage (walks as held-out test)

Interval = visit estimate ± (z·SE + B), SE = σ_w(d)/√n · √((1+φ)/(1−φ)) (inflation factor 1.161), B = 5.26 cm. σ, φ and B come from static data only.

| nominal | coverage | n | mean half-width (cm) | B needed for nominal (cm) | σ factor needed (B fixed) |
|---|---|---|---|---|---|
| 68 % | **44 %** | 18 | 5.6 | 13.2 | ×35 |
| 95 % | **44 %** | 18 | 5.9 | 84.2 | ×232 |

**Coverage is far below nominal: 44 % at both levels.** The intervals are about ±6 cm wide, and SE is small (many sweeps), so B does almost all the work. Static-derived B (5.3 cm) is much too small for the corridor features. Reaching 68 % would need B ≈ 13 cm. Reaching 95 % would need B ≈ 84 cm, set by the gross corridor failures. The main result is unchanged.

![coverage](fig_coverage.png)

## Step 5 / P4: map and agent queries

| id | type | width (cm) | SE (cm) | B (cm) | n sweeps | n walks/passes | tape (cm) |
|---|---|---|---|---|---|---|---|
| F01 | gap | 88.0 | 0.31 | 5.3 | 58 | 2 | 85.7 |
| F02 | corridor | 96.7 | 0.10 | 5.3 | 66 | 3 | 98.5 |
| F03 | gap | 90.8 | 0.29 | 5.3 | 69 | 3 | 87.5 |
| F04 | gap | 80.4 | 0.18 | 5.3 | 47 | 3 | 86.5 |
| F05a | corridor | 91.1 | 0.28 | 5.3 | 4 | 1 | 65.5 |
| F05b | corridor | 113.9 | 0.25 | 5.3 | 43 | 2 | 78.5 |
| F05c | corridor | 152.1 | 0.09 | 5.3 | 122 | 4 | 84.5 |

Queries: `survey.survey_feature` / `survey.query`, mixture shield, α = 0.05, φ = 0.074.

| feature | hospital_bed (106.7) | power_wheelchair (86.4) | ada_default (81.3) | manual_wheelchair (76.2) | walker (66.0) |
|---|---|---|---|---|---|
| F01 | FAIL | FLAG | PASS | PASS | PASS |
| F02 | FAIL | PASS | PASS | PASS | PASS |
| F03 | FAIL | FLAG | PASS | PASS | PASS |
| F04 | FAIL | FAIL ✗ | FLAG | FLAG | PASS |
| F05a | FAIL | FLAG | PASS ✗ | PASS ✗ | PASS ✗ |
| F05b | PASS ✗ | PASS ✗ | PASS ✗ | PASS | PASS |
| F05c | PASS ✗ | PASS ✗ | PASS | PASS | PASS |

✗ = wrong vs tape. **Wrong PASS 8, wrong FAIL 1, FLAG 5** (correct PASS 16, correct FAIL 5) of 35 queries. Every wrong PASS is on a corridor feature (F05a/b/c) whose estimate is off by far more than B.

**Route F01 → F02 → F04 → F05a**, route_alpha = α/4 = 0.0125:

| profile | F01 | F02 | F04 | F05a | route verdict | tape truth |
|---|---|---|---|---|---|---|
| hospital_bed | FAIL | FAIL | FAIL | FAIL | **FAIL** | FAIL |
| power_wheelchair | FLAG | PASS | FAIL | FLAG | **FAIL** | FAIL |
| ada_default | PASS | PASS | FLAG | PASS | **FLAG** | FAIL |
| manual_wheelchair | PASS | PASS | FLAG | PASS | **FLAG** | FAIL |
| walker | PASS | PASS | PASS | PASS | **PASS** ✗ | FAIL |

The walker route PASS is wrong: F05a (65.5 cm) is narrower than the walker (66.0 cm), but the single detected F05a estimate was 88.9 cm.

![profile grid](fig_profile_grid.png)

## Step 6 / S1: worst-case false-PASS audit (simulated, 20,000 trials)

`tools/s1_false_pass.py`, worst-case null at d = 2 m (simulator's σ and bias at their bound), Bonferroni K = 20.

| shield | φ | 1 checks | 5 checks | 20 checks | 80 checks |
|---|---|---|---|---|---|
| fixed | 0 | 2.14 % | 6.73 % | 11.55 % | 17.09 % |
| fixed | 0.0743 (measured) | 1.52 % | 5.36 % | 10.36 % | 15.37 % |
| fixed | 0.3 | 0.30 % | 2.99 % | 7.47 % | 12.45 % |
| fixed | 0.6 | 0.01 % | 0.74 % | 3.97 % | 8.73 % |
| bonferroni | 0 | 0.11 % | 0.39 % | 0.91 % | 1.26 % |
| bonferroni | 0.0743 (measured) | 0.03 % | 0.23 % | 0.70 % | 1.16 % |
| bonferroni | 0.3 | 0.00 % | 0.12 % | 0.40 % | 0.85 % |
| bonferroni | 0.6 | 0.00 % | 0.00 % | 0.15 % | 0.56 % |
| mixture | 0 | 0.13 % | 0.29 % | 0.57 % | 0.76 % |
| mixture | 0.0743 (measured) | 0.01 % | 0.29 % | 0.52 % | 0.69 % |
| mixture | 0.3 | 0.00 % | 0.07 % | 0.29 % | 0.39 % |
| mixture | 0.6 | 0.00 % | 0.01 % | 0.17 % | 0.33 % |

Nominal α = Φ(−2) = 2.28 %. At the measured φ = 0.074, the fixed z = 2 rule reaches 15.4 % after 80 checks. Mixture and Bonferroni stay under α at every check count (Bonferroni is only guaranteed up to K = 20).

## Step 7 / S4: Report 3 evaluation with measured σ, B, φ (simulated)

600 fixed episodes (seeds 5000–5599) × 4 settings. Rule and v2-A zero-shot (3 seeds pooled, mask shield). 'measured' = per-sweep width w + β_door + σ_w(d)·AR(1)(φ), with β_door ~ U(−B, B), and the shield uses the same σ_w, B and φ (σ_w = 0.933·d^1.26, B = 5.26, φ = 0.074). 38400 episodes, 530 s.

| setting | policy | shield | success before → measured | unsafe | FLAG before → measured | scans/door before → measured |
|---|---|---|---|---|---|---|
| budget12 | Rule | fixed | 30.0 → 17.2 % | 0.0 → 0.0 % | 70.0 → 82.8 % | 4.9 → 5.0 |
| budget12 | Rule | mixture | 27.0 → 13.8 % | 0.0 → 0.0 % | 73.0 → 86.2 % | 4.9 → 5.0 |
| budget12 | v2-A (3 seeds) | fixed | 32.4 → 17.6 % | 0.0 → 0.0 % | 67.6 → 82.4 % | 4.8 → 4.9 |
| budget12 | v2-A (3 seeds) | mixture | 29.7 → 13.7 % | 0.0 → 0.0 % | 70.3 → 86.3 % | 4.8 → 5.0 |
| budget20 | Rule | fixed | 50.5 → 33.3 % | 0.0 → 0.0 % | 49.5 → 66.7 % | 7.5 → 7.8 |
| budget20 | Rule | mixture | 45.5 → 29.8 % | 0.0 → 0.0 % | 54.5 → 70.2 % | 7.5 → 7.8 |
| budget20 | v2-A (3 seeds) | fixed | 52.8 → 33.6 % | 0.0 → 0.0 % | 47.2 → 66.4 % | 7.2 → 8.0 |
| budget20 | v2-A (3 seeds) | mixture | 48.3 → 28.9 % | 0.0 → 0.0 % | 51.7 → 71.1 % | 7.3 → 8.0 |
| main | Rule | fixed | 97.5 → 86.5 % | 0.0 → 0.0 % | 2.5 → 13.5 % | 13.4 → 20.0 |
| main | Rule | mixture | 97.5 → 84.8 % | 0.0 → 0.0 % | 2.5 → 15.2 % | 14.3 → 20.9 |
| main | v2-A (3 seeds) | fixed | 97.8 → 85.2 % | 0.0 → 0.0 % | 1.2 → 10.9 % | 12.3 → 26.0 |
| main | v2-A (3 seeds) | mixture | 97.6 → 82.7 % | 0.0 → 0.0 % | 1.4 → 12.7 % | 13.1 → 28.8 |
| uniform | Rule | fixed | 97.7 → 86.7 % | 0.0 → 0.0 % | 2.3 → 13.3 % | 13.4 → 20.0 |
| uniform | Rule | mixture | 97.7 → 84.5 % | 0.0 → 0.0 % | 2.3 → 15.5 % | 14.4 → 21.0 |
| uniform | v2-A (3 seeds) | fixed | 97.6 → 85.5 % | 0.0 → 0.0 % | 1.1 → 10.4 % | 12.2 → 25.9 |
| uniform | v2-A (3 seeds) | mixture | 97.3 → 83.2 % | 0.0 → 0.0 % | 1.3 → 12.2 % | 13.2 → 28.6 |

Unsafe commits stay at 0, but **only because the simulated bias never leaves ±B**. The real walks above show errors well beyond the static B, so this 0 does not carry over to the real robot. With the measured B (5.3 cm vs the simulator's 0.5 cm), success drops by 11–15 points in main/uniform. The robot flags more and scans 1.5–2.3× more per door.

## Caveats

- B and φ come from one feature at two distances (no static_F02, no 3 m segment). σ_w(d) is an exact two-point fit.
- Corridor mode had no development data. Its failures (F02 spread, F05 misses and outer-wall locks) dominate MAE, coverage and the wrong PASS count.
- The gap slab is ±40 cm, not "a few cm" (stepped dev wall). The still-segment rule includes the lie-down at the start of the 2 m segment.
- The stop-to-feature mapping was confirmed by the operator. The F06 ramp method is post hoc.
