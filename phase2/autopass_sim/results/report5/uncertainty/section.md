# Corridor widths and the uncertainty model

Report 4 had two problems on its corridors and one on its error bars. The corridor estimator read low panels as much as 95 cm too wide, the error bars held the tape width 44% of the time, and 8 of 35 queries came back as a wrong PASS. This section finds out where those errors came from, gives each kind its own treatment, and rebuilds the corridor estimator.

**What the data are.** The noise, bias and guarantee numbers come from the per-sweep widths saved in Report 4. The new corridor estimator was run on the raw Dec 17 recordings. I developed it on the 78.5 cm panels only, committed the settings, and then scored the other three corridor features once.

## Three kinds of error

A stored width can be wrong in three ways, and each needs a different fix.

| Kind | What it looks like | What reduces it | Size in the Dec 17 data |
|---|---|---|---|
| Random noise | Sweeps from one stop scatter | More sweeps | 2.1 cm for one sweep, about 0.4 cm after averaging a stop |
| Systematic bias | Every sweep is off the same way | Different openings and viewpoints to calibrate on | 5.5 cm SD between openings (95% interval 2.5 to 22.8), 1.4 cm between visits (0.9 to 2.7) |
| Geometric failure | The estimator measured the wrong surface | Detecting it and refusing to answer | Up to 95 cm |

The noise and bias figures come from a random-effects fit to 10 visits of the three wall openings (lab door, block-wall opening, cage gate). With only three openings, the 5.5 cm is a rough figure, which is why its interval is so wide.

![Where the error comes from](fig_error_sources.png)

*Left: error of each of the 18 detected walk visits. The grey band is the ±5 cm target. Right: size of each error source for the three openings that pass the self-checks. Bars are 95% intervals.*

### Catching geometric failure without a tape

I added three checks that use only the robot's own sweeps. An opening is marked "measured, not trusted" if:

- sweeps within one stop scatter by more than 5 cm,
- visits to the same opening disagree by more than 10 cm, or
- fewer than half the visits detected it.

The 5 cm is the project's accuracy target. Every query on an untrusted opening returns FLAG.

The checks flag all four corridor-type features and none of the three wall openings. The flagged features carry 99.3% of the total squared error. Mean absolute error is 4.2 cm on the 8 trusted visits, against 21.0 cm over all 18. One check would not have been enough: one visit to the 78.5 cm panels read 173.8 cm with a scatter of only 0.9 cm. It was very repeatable and very wrong, and only the comparison between visits caught it.

| 35 feature-by-profile queries | Report 4 | Report 5.1 |
|---|---|---|
| Wrong PASS | 8 | 0 |
| Wrong FAIL | 1 | 0 |
| Correct PASS | 16 | 6 |
| Correct FAIL | 5 | 3 |
| FLAG | 5 | 26 |

The walker route that Report 4 wrongly passed now returns FLAG. The price is 26 FLAGs out of 35, 20 of them on the four corridor features. The new corridor estimator below is a first step towards winning those back, but it is not accurate enough yet to change this table. The wrong FAIL disappears by a hair: the cage gate is 0.1 cm wider than the power wheelchair needs, and in the sweep-by-sweep replay two single visits to it still give that wrong FAIL.

**This is a development result.** I wrote the checks after seeing Report 4's failures, so they still have to prove themselves on new openings in Report 5.2.

### How big should the bias bound be?

Report 4 took its bias bound (5.3 cm) from one door. I now set the bound for each wall opening from the other two. That covers 6 of 8 visits (95% interval 35% to 97%) and 2 of 3 openings. It misses the cage gate, which reads narrow while the other two read wide. Report 4's bound also covers 6 of these 8 visits, so this is a fairer test, not a better score.

If the bound is the largest error seen on *k* calibrated openings, and the next opening is of the same kind, the bound holds with probability at least k/(k+1). Three openings support 75%. **A 90% claim needs 9 calibrated openings and a 95% claim needs 19.** For Report 5.2 this means taping more openings is worth much more than standing longer at each one.

## Does the guarantee survive correlated sweeps?

The rule promises that a wrong PASS happens at most 2.28% of the time, however often the robot checks. I separated what is proven from what I have only simulated.

**Proven**

1. *One-sided boundary.* Report 4's default used the two-sided boundary at twice the error rate, which is only nearly a one-sided bound. I replaced it with an exact one-sided one (a half-normal mixture). It costs nothing in practice: the multiplier after 20 sweeps is 3.165 either way. The strict two-sided version would be 3.400, so I recommend the exact one.
2. *Correlated sweeps.* If noise is Gaussian and follows an AR(1) pattern with known correlation φ, the guarantee holds at any stopping time once a small correction is added to the running sum. With Yₙ the n-th width reading, the identity is

   Σ Xₜ = (Σ eₜ)/(1−φ) − (φ/(1−φ))·(Xₙ − X₀)

   The first term is a martingale whose variance is exactly the inflated variance Report 4 used. The second term is observable, because Xₙ − X₀ = Yₙ − Y₀. This closes the gap Report 4 left open.
3. *Total error.* P(wrong PASS) ≤ α + P(bias exceeds its bound) + P(a geometric failure goes unnoticed). The sweep rule controls only the first term. No number of sweeps shrinks the other two.
4. *Many openings.* Splitting α over every opening in the map keeps the guarantee for any route chosen later from the same data.

**Only simulated** (20,000 trials per case, true width exactly at the worst case)

| Wrong PASS after 80 / 400 sweeps | Fixed z = 2 | Report 4 rule | Report 5.1 rule |
|---|---|---|---|
| AR(1), φ = 0.3, known | 12.4% / 18.9% | 0.6% / 0.8% | 0.1% / 0.1% |
| Real walk noise, block-wall opening | 41.8% / 51.2% | 15.5% / 17.7% | 0.4% / 0.6% |
| Slow drift, 7% of the noise | 28.0% / 47.0% | 8.2% / 19.3% | 1.1% / 5.0% |
| Error shared by a whole visit, 20% | 35.0% / 44.4% | 21.0% / 34.8% | 10.8% / 27.7% |

![Wrong PASS against number of sweeps](fig_guarantee.png)

*The second panel resamples real residuals from the block-wall opening, with the noise setting taken from the other two openings. The others are simulated noise.*

The Report 5.1 rule is the exact boundary from point 1 with a wider noise term. Its behaviour under correlated or mis-modelled noise is simulated, not proven.

Correlation of the size I measured is not what breaks the rule. Two other things do:

- **The noise level was set too low.** Walking sweeps have 1.4 times the variance the static recording predicts (95% upper limit 1.7), which pushed Report 4's rule to 17.7% on the block-wall opening. The Report 5.1 rule widens the noise part of the interval by 1.5 times, using upper limits for noise level and correlation. Noise is the smallest error source, so this costs little.
- **Error shared by a whole stop.** A slow drift or a constant offset barely shows in the sweep-to-sweep correlation, and more sweeps make the rule more confident, not more correct. This has to be covered by the bias bound. The static recording shows no sign of drift (variance of 10-sweep blocks is 0.9 times what independent sweeps would give, upper limit 1.6), but 257 sweeps are too few to rule out a small one.

The Report 5.1 rule is not proof against everything. With strong correlation (φ = 0.6) it reaches 3.9% after 400 sweeps, and with φ = 0.9 it reaches 35%. The measured value was 0.07.

## A corridor estimator that sees low panels

Report 4's estimator fitted walls one half-second sweep at a time. The saved top-down views show the panels clearly once a whole stop is added together, but a single sweep puts few points on them, so the estimator either found nothing or settled on the room walls behind. The new one:

- **adds up the whole stop** before looking for surfaces,
- **is height-aware**: anything from 8 to 150 cm above the floor counts as an obstacle, each side reports how tall it is, and clearance is given separately for three height bands,
- **takes the narrowest pair of faces** with empty space between them that the robot is facing, not the best-supported pair,
- **checks itself** by splitting the stop in half and measuring twice.

### On the real recordings

The recordings confirm why Report 4 failed. Once a stop is added up, the panels stand out clearly at about 30 cm tall, with the room walls behind them (left plot).

![Real corridor recordings](fig_real_corridors.png)

*Left: one development stop from above, with the two faces the estimator picked in red. Right: width error at every corridor stop. The grey band is the ±5 cm target.*

| Mean absolute error (widths returned / stops) | Report 4 | Report 5.1, all | Report 5.1, trusted only |
|---|---|---|---|
| Development: panels 78.5 cm | 48.2 cm (2/4) | **1.5 cm (4/4)** | 1.5 cm (4/4) |
| Held out: cabinet gap 98.5 cm | 17.0 cm (3/3) | 15.1 cm (3/3) | 10.4 cm (2/3) |
| Held out: panels 65.5 cm | 23.4 cm (1/3) | 25.5 cm (1/3) | none (0/3) |
| Held out: panels 84.5 cm | 43.6 cm (4/5) | 12.3 cm (4/5) | 6.4 cm (1/5) |
| **All held out** | **31.1 cm (8/11)** | **15.0 cm (8/11)** | **9.1 cm (3/11)** |

**What improved.** Held-out error halved, and the worst held-out reading went from 82.7 cm off to 29.2 cm off. The two readings of the wall behind the panels are gone. Of the four held-out readings that were still more than 10 cm off, the estimator flagged three itself.

**What did not.** The 5 cm target is met on the development panels only. The three held-out readings the estimator trusted are all too wide, by 6.4, 7.0 and 13.9 cm, and too wide is the unsafe direction. The self-check catches an unstable answer, but it cannot catch a steady bias. So corridor entries stay "not trusted" in the map, and the query table above does not change.

I looked at the held-out stops afterwards to see why, and changed nothing:

- *Panels 65.5 cm.* In two of the three stops there is no facing pair of panels ahead of the robot, so no estimator could read this width from there. That is about where the robot stood.
- *Panels 84.5 cm.* The panels are visible in every stop. At one stop the search skipped them for a narrower pair of surfaces further away. It flagged that reading. At another it returned nothing.
- *Cabinet gap.* Both trusted stops read wide at every height band that had enough points (106 to 114 cm). The tape value itself is in doubt here: the operator recalls that the tape may have been off and that the robot faced the gap at an odd angle. The recordings agree about the angle. The gap sat 12 to 13° off the robot's heading at both trusted stops, and the robot turned by 55° during the second and 177° during the third, whose reading was flagged. The first stop turned by only 3° and still read 112 cm, so turning alone does not explain the wide reading. The result stays in the table as scored, and this gap should be taped again in Report 5.2.

The new estimator is for corridors only. On the wall openings it returned 4 of 8 widths, so Report 4's estimator stays in use there (4.2 cm error).

### On synthetic corridors

The final settings were also run once on 300 new made-up corridors.

| 300 held-out synthetic corridors | Report 4 estimator | Report 5.1 estimator |
|---|---|---|
| Returned a width | 258 | 300 |
| Off by more than 10 cm | 29 | 0 |
| Low panels: missed / off by more than 10 cm | 31 / 20 of 100 | 0 / 0 of 100 |

![Synthetic corridor test](fig_synthetic.png)

These have flat faces, clean 2 cm noise and a robot that always faces the opening. The gap between this perfect score and the real result shows how little a synthetic test says about accuracy. It only shows the logic is sound. An earlier version of the settings was scored on a different 300 (2 readings off by more than 10 cm, both flagged). The real development stops then showed one more flaw, a slice across a slanted panel being read as a face, and fixing it gave the final version.

## Limits

- Three trusted openings and one static recording carry the whole noise and bias model.
- The self-checks were designed on the same data they are reported on.
- The corridor result rests on 11 held-out stops at three features, and only three of those readings were trusted.
- The bias bound from the wall openings (7.4 cm) does not cover the cabinet gap, which reads 10.4 cm wide on average. Corridors need their own bound.
- The bias bound assumes new openings resemble the calibrated ones. The cage gate already shows that netting and posts behave differently from walls.

## For Report 5.2

Freeze this configuration (`config_clearance.json`), tape at least 9 wall openings and as many corridors as the building allows, visit each at least twice, and score everything once. The corridor recordings add three rules for the robot: stop 1 to 2 m before the opening, face it, and do not turn during the stop. For each corridor, mark on the wall exactly where the tape was held.

*Code: branch `report5-uncertainty`, `phase2/autopass_sim/tools/report5/`. All numbers with their n, interval and source are in `results.json`. `map_v2.json` stores one lower bound per opening with α split over all seven; the bias bound in it has seen these openings, so use it for planning, not as a test result.*
