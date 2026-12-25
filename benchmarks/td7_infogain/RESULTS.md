# Paying TD7 per step for information (`cleanrl/td7/infogain/`, HalfCheetah-v4, seed 1)

**Dropped.** Five versions gained nothing that stands out from the controls. The proved bonus shape was studied on saved policies and not trained.

Evaluations within 20k steps of the mark. Life reward is all pay collected while learning.

| run | job | 200k | 500k | 1M | life reward at 1M |
|---|---|---|---|---|---|
| td7_selves_v1_control | | 13.2k | 16.9k | 17.6k | 14.75M |
| v1_control (bonus logged only) | 46345 | 13.8k | 16.4k | 16.4k | 14.09M |
| v4_control (bonus logged only) | 46470 | 12.8k | 16.9k | 17.8k | 14.66M |
| v1, log bonus, encoder features | 46344 | -0.6k | stopped | | |
| v2, sd bonus | 46346 | 13.2k | 17.2k | 17.5k | 14.67M |
| v3, v1 with actions kept in the box | 46358 | 12.9k | 16.4k | 17.2k | 13.79M |
| v4, v3 with 2,048 fixed random features | 46372 | 12.6k | 16.0k | 17.3k | 13.61M |
| v5, v4's belief, sd bonus | 46373 | 12.8k | 15.9k | 16.6k | 13.81M |
| v4 at ten times the price | 46501 | -0.4k | stopped at 470k | | |

(46471 was the first try of the last row. It crawled under a 2 GB memory cap and was cancelled and restarted.)

- v2 beat v1_control by about 1,000, its written criterion. The controls differ from each other by 1,400, so that criterion was too weak.
- v4 did collect more information than its control, 1.9 times at 100k and 1.34 times at 1M. It did not turn into pay, and v3 to v5 lost about 1M of life reward to it.
- Finer physics (step divided by 1, 2, 4, 8): v4_control 17,971 / 8,543 / 7,632 / 7,361; v1_control 16,671 / 9,110 / 8,491 / 8,220; v2 17,570 / 8,999 / 7,825 / 7,477;
  v3 17,053 / 8,792 / 7,740 / 7,229; v4 17,449 / 9,273 / 8,193 / 7,895; v5 17,222 / 9,059 / 7,975 / 7,668. No run rolled, and the order changes with the step.
- Encoder features hardly notice new behaviour: rolling had 1.7 to 2.8 times the doubt of the running gait, against 5 to 33 times with separate random features.

## Why the proved shape was not trained (`v6_study.py`, `v6_study2.py`, jobs 46540, 46553)
The simulator was reset to chosen states for measurement only.

| belief from | pay per step | proved bonus per step |
|---|---|---|
| v4_control, 100k | 10.2 | 2.69 |
| v4_control, 300k | 15.6 | 0.39 |
| v4_control, 900k | 17.2 | 0.05 |

- It would be gone by the time a skill pays. Practised pitch gave up 4 to 7 of pay per step for about 25,000 to 30,000 of its own steps before it drew level.
  With the 300k beliefs, pay plus bonus of that behaviour falls below running after 1 to 3 repeated episodes (about 10 with the 100k beliefs, before the skill existed).
  A learner that varies would keep the bonus somewhat longer than this test does.
- The simulator has almost no noise, so the belief's noise term is really misfit. Predicted and real error agree poorly along the agent's path (rank correlation 0.07 to 0.47), and in rolling and
  upside-down states the prediction is up to 9 times too small.

**What this says about the theory.** The proofs take the world's law as fixed and the features as known: one visit gives one piece of evidence, and doubt about a step falls as it is visited. What holds back the learner here is a
behaviour that must be practised for tens of thousands of steps before its worth can be seen. That doubt is about what practice leads to, not about the next state, and a per-step bonus on dynamics does not carry it.

Limits: one seed, one environment. v3 to v5 were not independently reviewed. An untrained shape could still behave differently from the offline prediction.
