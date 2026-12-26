# Toy problems with a known optimum

Small problems that score how close an agent comes to the Bayes-adaptive optimum: the most reward any agent could collect over one
life in one unknown world. 0% is never learning, 100% is the exact optimum. No agent can beat 100%, but chance moves
the two `luck` scores by about one point.

## Score an agent

Write one function in any file and run it from the repo root:

```python
def my_agent(o):              # called at every step, for many lives at once
    return actions            # one action per life
```

```bash
mlq submit --name my_agent --max-parallel-runs 8 --vram 8G --cwd "$PWD" -- \
  .venv/bin/python -u benchmarks/bamdp_toys_v1/run.py my_file.py:my_agent greedy one_ep_draw
```

What the agent gets (`o.q`, `o.s`, `o.w`, ...) is listed at the top of `toys.py`; `agents.py` has nine examples. In `climb_wrong_prior` it must
not read `o.w.w`, the true prior. An agent that wants to build its own
belief, or learn one, can use `o.history` instead of `o.q`.

Options: `members=climb,clues` runs some members, `members=all` adds `climb_ensemble`, `life=2` doubles every life, `draw=1` takes 8 other instances, `seed=2` other chance, `out=scores.json` saves the scores.

## The members

| Member | What it asks | What goes wrong without it |
|---|---|---|
| `climb` | Improve a behaviour that already pays, when every change costs pay first | An agent can look good by finding goals only |
| `clues` | Combine three facts that are useless alone, and ignore three that never matter | Betting on the most promising guess, or judging one behaviour at a time, looks fine |
| `luck` | Repeat a trial whose outcome is partly chance; all rewards in an episode are one piece of evidence | Rules that stop after one trial look fine |
| `clues_far` (only when named) | `clues`, keeping only layouts where the three clues cannot all be seen in one episode | A rule that looks one episode ahead looks perfect whenever they can |
| `practice` (only when named, like the three below) | Pay for up to four episodes of practice before the first sign, when most skills lead nowhere | A rule that prices one episode at a time looks fine |
| `practice_linked` | `practice` with a cheap drill that moves two skills on at once and shows nothing | A step that helps several skills and pays for none of them goes unnoticed |
| `practice_probe` | `practice` with a test that shows which skill leads somewhere | A rule can buy the answer and then never act on it |
| `practice_wrong_prior` | `practice`, but the belief has the odds of a good skill three times too low in half the instances and three times too high in the rest | Dependence on the prior stays hidden |
| `climb_wrong_prior` | `climb`, but the belief starts from a rate of good changes that is off by 0.3, too low in half the instances and too high in the rest | Dependence on the prior stays hidden |
| `climb_ensemble` (only with `members=all`) | `climb`, but the belief is ten guesses that fit the data so far | Little: it ranks the current agents as `climb` does |
| `luck_overcount` | `luck`, but the belief counts every reward in an episode as separate evidence | Overconfidence stays hidden |

In the members with a wrong belief the score is still against the exact optimum with the right belief, which an agent could reach through `o.history`.

## Rules the instances obey

- **Learning never pays within the episode it happens in.** A life of one episode is worth exactly 0 in every instance. So an agent that plans
  only for the current episode scores about 0 unless its belief is wrong.
- **The clues are needed.** In `clues`, hiding all three relevant clues brings the optimum down to 0, and hiding two leaves 6% of it.
- **No layout or tie can decide a result.** Each member is 8 instances with sizes, costs, chances and positions drawn from ranges, and the
  actions are shuffled. The standard error is over instances, on the same lives for every agent.
- **Nothing is sampled that can be computed.** Worlds without chance are lived once per hypothesis. Only `luck`, `thompson` and the ensemble use
  random numbers, and those are shared between agents.

## Files

- `solver.py`: the exact optimum of any world with finitely many hypotheses.
- `toys.py`: the worlds, the ways a belief can be wrong, and the scoring.
- `agents.py`: existing agents. `run.py`: the table.
- `check.py`: compares the solver with a plain recursion that shares no code with it, and with the numbers in `../bamdp_reference_v1/leaf_exact.json`.
- `lives.py`: the loss of every decision against the optimum, and single lives next to the optimal ones. `lives.py one_ep_draw clues`.
- `audit.py`: re-runs `../bamdp_reference_v1/bonus.py` and `multistep.py` with another action order (`order`), and shows what their uneven goals do (`goals`).
- `rules.py DRAW`: exact versions of the proved rules (time scales, campaigns) next to rules that plan 1, 2 or 3 episodes ahead. Its criteria are at the top.
  `judge_rules.py` applies them to draws 4 and 5. `why.py` tests what makes the rules fail.
- `belief_only_blocks.py`: the rows of clues of `../bamdp_reference_v1/belief_only_run1.py` with three sets of shares.
- `blocks.py DRAW [members] [rules]`: drawn plans that are kept for a whole block, and planning with few plans. Its expectations are at the top; `judge_rules.py blocks` and
  `judge_rules.py fresh` apply the criteria. `blocks_clues.py` runs the blocks on the rows of clues, `blocks_cost.py` counts the work for one decision.
- `level_index.py toys DRAW | skills | finds`: follow the goal with the largest index, with a fixed or a best stopping time. Criteria and forecasts are at the top, scores in `shape_scores/index_*.json`.
- `look_index.py`: the same index, but the look may end in following any goal. `fair_rule.py`: the rule `Fair` of `BamdpBuild.lean`. Forecasts at the top, scores in `shape_scores/look_*.json` and `fair_*.json`.
- `gauss.py`, `shapes.py`, `judge.py`: the bonus of `BamdpFrozen.lean` and its rivals, on small worlds with a true Gaussian belief and on this suite.
  The judge criteria were written at the top of `gauss.py` before the first run; what changed afterwards is marked there and in `judge.py`.
  Scores are in `shape_scores/`. `check_gauss.py` checks the exact optimum of the Gaussian worlds.

## What it cannot tell you

The agents are handed a correct model of every hypothesis. The suite therefore says nothing about learning features, learning a model, fitting
a value function, continuous actions, or compute. No score here has been compared with a HalfCheetah result yet, so it is not known whether they agree.
