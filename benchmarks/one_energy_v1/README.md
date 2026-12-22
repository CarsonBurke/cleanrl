# One energy

A blank learner for Bayes-adaptive problems, with no optimizer and no learner above the learner.

- **Learning is belief updating.** Hidden causes are fast unknowns and weights are slow ones, in one energy F = -log p(outcomes, causes, weights | acts). Evidence counts act as the learning rate. A prior is what remains at the top.
- **Worth is a max of linear readouts of belief**, one per plan, computed backward through the same weights that carry belief forward.
- **Acts are not sampled.** Before a room the learner picks the plan with the largest pay now + rooms left x expected gain from choosing better afterwards. Random draws of the weights only approximate that expectation.

Told: the acts and possible outcomes, that felt pay is good, when rooms start and how long they last, how many rooms remain, and caps on causes (C) and stages (M). v8 and v9 also assume an act always moves the stage the same way.

## Run

    uv run --script benchmarks/one_energy_v1/one_energy_v9.py world=0 chain=1 rooms=600 lives=4 life=5 seed=9000

Worlds: `world=0 chain=0 H=10` sign room, `world=0 chain=1` lamp then sign, `world=0 chain=2 M=3` two lamps in order, `world=2` useless sign, `world=3 K=4 H=10 C=20` two half-signs. `life=5` plans for five times the rooms left.

## Results (seeds 9000 and up, not used for choosing anything)

| World | v9 pay, last window | Doors-only Bayes | Informed | Lives |
|---|---|---|---|---|
| Sign | 7.09 (rooms 200-300) | 5.03 | 7.20 | 4 |
| Lamp then sign | 6.80 (rooms 300-600) | 6.46 | 8.00 | 12 |
| Two half-signs | 5.55 (rooms 200-300) | 6.03 | 6.40 | 4 |
| Two lamps | 5.53 (rooms 300-400) | 6.46 | 7.20 | 4 |

Lamp room, rooms 300-600, same seeds: v7 6.38, earlier surprise network (`same_connections2`, room-end fix) 5.19. The v7 to v9 gap is within noise. In v9, 6 of 12 lives reach 7.3 to 8.0. The doors-only and informed players are told the rules; the learner is not.

## What each version showed

| Version | Change | Finding |
|---|---|---|
| v1 | flat hidden causes | told the causes it reaches 7.84 of 8.00; left to find them it fails. Discovery is the bottleneck |
| v2 | shared response types, learned relevance | finds the causes; never tests the lamp |
| v3 | explicit stage rules, most promising of several draws | no gain: favours lucky doors, not useful tests |
| v4 | relevance per stage | no gain alone |
| v5 | information priced over the remaining life | sign read in 93% of rooms, 72% in v4 (tuning seeds); lamp still untested |
| v6 | prior for listed but unmet outcomes | no gain, dropped |
| v7 | acts may give each case its own answer | first lives to solve the lamp room from blank |
| v8 | stage computed from own acts; prior fixed | rule found, often not used: the pool of worlds was stale |
| v9 | fresh worlds every room | rule used much earlier |

## Known gaps

- Lamp lives are unreliable. By the end 11 of 12 know the sign depends on the stage, but only about half use it fully.
- Two lamps are never solved. The first lamp shows nothing and helps only through the second, so no single-room test looks worthwhile.
- Half-signs are abandoned: 16 combinations are treated as unrelated causes. Causes need to be built from parts.
- Price ignores learning what an unfelt outcome pays, and is noisy (`sims=2`).
- `mode=mean` in v5 to v7 silently runs `full`.
- Tables, not features: nothing here applies to MuJoCo yet.
