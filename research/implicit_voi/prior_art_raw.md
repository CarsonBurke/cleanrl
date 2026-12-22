# Prior art: implicit / endpoint-sensitivity VOI with Laplace belief (raw notes, 2026-12-17)

Idea under test: VOI bonus = sensitivity of converged learner theta* to the data z an action produces,
d theta*/dz = -H^{-1} d2L/(dtheta dz); H^{-1} (GGN + prior) doubles as linearized-Laplace covariance;
Neumann series interpolates one-step lookahead -> endpoint; in the linearized regime E[shift]=0 under own
predictive, so VOI = variance of shift x convexity of decision value = knowledge gradient (KG) with
linearized-Laplace neural belief, online (T-t) factor; larger aim BAMDP with answer-knowing teacher.

Verdict up front: no paper found that does exactly "linearized-Laplace / GGN neural posterior + KG (or
implicit endpoint-sensitivity VOI) as an exploration bonus" for neural bandits or deep RL. The idea is
however a composition of well-established pieces, and two lines come very close:
(1) Powell/Ryzhov KG for linear-Gaussian beliefs incl. Laplace-GLM and basis-function value functions in ADP
    (the user's idea == this with NTK/GGN features), and
(2) GOIMDA (2026), signed influence-function acquisition through H^{-1} toward a goal incl. an
    optimizer-recommended design, explicitly "without a posterior".

## A. Direct overlaps

- **GOIMDA**: Yao, Dumitrascu, Goldsmith, Wang. "Goal-Oriented Influence-Maximizing Data Acquisition for
  Learning and Optimization", arXiv 2602.19578 (Feb 2026, preprint). Score = E_{y~p_phi}[ grad G(theta)^T
  H^{-1} grad_theta l(theta;(x,y)) ] (Eq. 17-18). Goals include test loss, predictive entropy, and
  G_opt = true value at the model's recommended argmin (gradient via implicit diff of the argmin).
  Signed first-order influence; H = empirical training-loss Hessian solved with CG or LiSSA (no GGN/K-FAC/
  Laplace framing). Crucially the label expectation is under a *separate jackknife ensemble* p_phi, not the
  model's own predictive -- because under the model's own predictive the expected first-order term is ~0
  (exactly the user's observation). Benchmarks against GP-UCB/EI/PI/MES/KG; no bandits/RL. CLOSEST
  influence-function analogue; it is the "term-0 mean" route the user's derivation argues is degenerate,
  patched with an external disagreement signal instead of a variance/convexity (KG) term.
- **Wang, Wang, Powell** KG with Laplace-approximated Bayesian logistic/GLM beliefs:
  "The Knowledge Gradient with Logistic Belief Models for Binary Classification" arXiv 1510.02354;
  "Optimal Learning for Sequential Decision Making for Expensive Cost Functions with Stochastic Binary
  Feedbacks" arXiv 1709.05216 (online Laplace classifier for general links + KG, extended to contextual
  bandits, asymptotic optimality); "An optimal learning method for developing personalized treatment
  regimes" arXiv 1607.01462 (contextual KG with online Bayesian logistic regression). == KG with a Laplace
  posterior, but on linear-in-features models. The user's method is this lifted to NTK/GGN features.
- **Ryzhov & Powell, "Bayesian active learning with basis functions"** (ADPRL 2011) and **Ryzhov, Mes,
  Powell, van den Berg, "Bayesian Exploration for Approximate Dynamic Programming"**, Operations Research
  67(1):198-214, 2019 (doi 10.1287/opre.2018.1772). KG/VOI exploration for RL/ADP with Bayesian beliefs on
  (linear basis-function or nonparametric) value functions; correlated beliefs propagate. The closest RL
  ancestor: substitute basis functions -> network Jacobian features and you have the linearized version.
- **Zhang et al., "Contextual Gaussian Process Bandits with Neural Networks"**, NeurIPS 2023: NN-accompanied
  GP; supplement Sec. 6 gives a contextual KG acquisition on the GP posterior. Neural-feature KG but GP
  posterior, no Laplace/implicit diff, KG only an appendix alternative to UCB.
- **NeuralUCB** (Zhou, Li, Gu, ICML 2020, arXiv 1911.04462) / **NeuralTS** (Zhang, Zhou, Li, Gu, ICLR 2021,
  arXiv 2010.00827): Z = lambda I + sum g g^T over network gradients = (scaled) GGN precision of the
  linearized model, i.e. a linearized-Laplace covariance. They use it only for UCB width / TS variance,
  NOT a KG/VOI quantity. Xu et al. ICLR 2022 (arXiv 2012.01780) same with last layer.
- **Linearized Laplace**: Immer, Korzepa, Bauer AISTATS 2021 (arXiv 2008.08400); Laplace Redux, Daxberger
  et al. NeurIPS 2021 (arXiv 2106.14806) -- no bandit/KG content. Kristiadi, Immer, Eschenhagen, Fortuin,
  "Promises and Pitfalls of the Linearized Laplace in Bayesian Optimization", AABI 2023, arXiv 2304.08309:
  LLA as a BoTorch surrogate (github wiseodd/laplace-bayesopt); pitfall: unbounded domains / ReLU MAP
  extrapolation + non-stationary NTK. Because it is a BoTorch Model, qKnowledgeGradient with an LLA
  surrogate is essentially available off the shelf -- I found no paper reporting it, but treat
  "LLA + KG" as low novelty in the BO setting; novelty must come from online-RL/BAMDP use, horizon,
  scalability, and the teacher.
- **Information-Directed Sampling**: Russo & Van Roy (arXiv 1403.5556, OR 2018) -- also gives examples where
  KG fails; Nikolov et al. ICLR 2019 "Information-Directed Exploration for Deep RL" (arXiv 1812.07544,
  bootstrap+distributional proxies); Hao, Lattimore, Qin ICML 2022 "Contextual IDS" (arXiv 2205.10895, NN
  actor-critic approximation). Info-ratio, not KG, no Laplace.
- **Influence functions in RL**: "A Snapshot of Influence: local data attribution for online RL"
  (arXiv 2505.19281, 2025) -- gradient-alignment attribution of rollout records for filtering, not an
  exploration bonus. EE-Net (Ban et al., arXiv 2305.03784) learns a "potential gain" network -- learned, not
  derived VOI. Learning-progress bonuses (LPM arXiv 2509.25438; Linke, Ady, White JAIR 2019) reward
  realised model improvement after the fact, not expected endpoint change.
- **Active learning lookahead family** (term-0 analogues): Expected Gradient Length (Settles, Craven, Ray,
  NeurIPS 2008); expected model change; Influence Selection for AL (Liu et al. ICCV 2021); Direct
  Acquisition Optimization (arXiv 2402.06045, influence-approximated retraining); EPIG (Bickford Smith,
  Kirsch, Farquhar, Gal, Foster, Rainforth, AISTATS 2023, arXiv 2304.08151) -- prediction-oriented info
  gain; myopic Bayesian decision theory / EER (arXiv 2510.09877); loss-driven Bayesian AL (arXiv 2604.11995).
  These are decision-/target-aware acquisition but in supervised AL.
- Not found: any "neural knowledge gradient" / "deep knowledge gradient" paper for bandits or RL;
  any "NTK knowledge gradient"; any paper using DEQ/iMAML-style implicit differentiation for an exploration
  bonus.

## B. Myopic VOI in RL
- Dearden, Friedman, Russell, "Bayesian Q-learning", AAAI 1998: Normal-Gamma beliefs over Q, myopic VPI
  bonus (upper bound on one-step VOI; ~0 when confident). Dearden, Friedman, Andre UAI 1999 "Model-based
  Bayesian exploration" (arXiv 1301.6690): VPI with posterior over MDP models.
- Deep descendants: Plataniotis et al., "Value of Information-Enhanced Exploration", IJCNN 2025,
  arXiv 2511.02969 -- EVOI from Bootstrapped-DQN head disagreement. Sledge & Principe (arXiv 2212.11083)
  use an information-theoretic "VoI" (different concept). Neither uses Laplace/implicit sensitivity.
  VPI is *perfect* information (value of learning Q exactly); KG is value of *one sample* -- the user's
  object is KG-type (sample-based), which is tighter but suffers KG's non-concavity (F).

## C. Meta-RL / BAMDP / adaptive design
| method | exploration credit | privileged task info? | implicit diff? |
|---|---|---|---|
| RL^2 (Duan 2016, 1611.02779) | multi-episode return through RNN | no | no |
| E-MAML (Stadie 2018, 1803.01118) | post-update return credited to pre-update sampling (one unrolled step) | no | no |
| ProMP (Rothfuss, ICLR 2019, 1810.06784) | same, correct pre-update credit with low-variance curvature estimator (LVC) | no | no |
| MAME (Gurumurthy, 1911.04024) | separate exploration policy credited by post-update return | no | no |
| VariBAD (Zintgraf, ICLR 2020, 1910.08348) | BAMDP return conditioned on VAE belief; no bonus | no (decoder trained on rollouts) | no |
| HyperX (Zintgraf, ICML 2021, 2010.01062) | return + hyper-state novelty + VAE-error bonuses | no | no |
| BOReL (Dorfman, Shenfeld, Tamar, NeurIPS 2021, 2008.02598) | offline VariBAD; reward relabelling | no | no |
| DREAM (Liu, Raghunathan, Liang, Finn, ICML 2021, 2008.02790) | exploration rewarded by info gain about a bottlenecked encoding of the *true task ID* (decoder improvement) | YES -- closest to answer-knowing teacher | no |
| MetaCURE (Zhang et al., ICML 2021, 2006.08170) | intrinsic reward = info gain on task identity (uses task ID in training) | YES | no |
| DAD (Foster et al., ICML 2021, 2103.02438) | design policy trained on sPCE bound on EIG with theta sampled from prior | YES (simulated true params) | no (reparam grads) |
| iDAD (Ivanova et al., NeurIPS 2021, 2111.02329) | InfoNCE/NWJ EIG bounds, implicit likelihood | YES (simulated) | no |
Takeaway: post-update-return credit (E-MAML/ProMP) is the one-step (Neumann term 0) analogue of
endpoint sensitivity; info-gain credit uses the privileged task; none uses implicit differentiation to the
learner endpoint, and none supervises a Laplace belief with the true task. iMAML (Rajeswaran et al.,
NeurIPS 2019, 1909.04630) supplies implicit meta-gradients but was not used for exploration credit.

## D. Endpoint-like meta targets
- Bootstrapped meta-learning (Flennerhag et al., ICLR 2022, arXiv 2109.04504): meta-target = learner
  parameters after K further steps (+ gradient step), matched under a (KL) metric -- "endpoint" via
  bootstrapping rather than implicit diff.
- LIRPG (Zheng, Oh, Singh, NeurIPS 2018, arXiv 1804.06459): intrinsic reward params by meta-gradient of
  extrinsic return through ONE policy update (term-0 lookahead).
- Zheng et al., "What can learned intrinsic rewards capture?", ICML 2020, arXiv 1912.05500: lifetime
  return across episodes, truncated-unroll meta-gradients; learned rewards capture exploration knowledge.
- Meta Pseudo Labels (Pham et al., CVPR 2021, arXiv 2003.10580): teacher updated by student's one-step
  improvement -- term-0 analogue (and the answer-knowing-teacher pattern on the supervised side).
- Implicit-diff machinery: Koh & Liang ICML 2017 (1703.04730); Lorraine, Vicol, Duvenaud AISTATS 2020
  (1911.02590, Neumann-series IFT); DEQ (Bai, Kolter, Koltun, NeurIPS 2019, 1909.01377).
- CAVEATS for the endpoint claim: Basu, Pope, Feizi ICLR 2021 "Influence functions in deep learning are
  fragile" (2006.14651); Bae et al. NeurIPS 2022 "If influence functions are the answer, then what is the
  question?" (2209.05364): damped GGN influence approximates the *proximal Bregman response function*, not
  the retrained endpoint -- i.e. the user's GGN+prior object is exactly a PBRF/Laplace object, which is
  consistent with the KG-with-linearized-Laplace reading, but should not be called the "true endpoint".

## E. BED via influence / implicit gradients
- GOIMDA (above) is the main hit. Ao & Li, arXiv 2308.09888 (gradient of EIG w.r.t. design via posterior
  expectations, no influence functions). DAO arXiv 2402.06045. No paper found computing BED EIG/VOI via
  implicit differentiation through a trained neural learner beyond these.

## F. KG failure modes
- KG policy: Frazier, Powell, Dayanik, SIAM J. Control Optim. 2008 (offline R&S, asymptotically optimal);
  correlated KG: Frazier, Powell, Dayanik, INFORMS JoC 2009.
- Online KG: Ryzhov, Powell, Frazier, Operations Research 60(1):180-195, 2012 -- index = mu_x + (N - t) nu_x^KG
  (the (T - t) horizon factor in the user's derivation is exactly this).
- Non-concavity / zero KG when one sample cannot flip the argmax: Frazier & Powell, "Paradoxes in learning
  and the marginal value of information", Decision Analysis 7(4):378-403, 2010; KG(*) fix = max_m nu(m)/m
  (value of m repeated samples per sample): Ryzhov, Frazier, Powell, "On the robustness of a one-period
  look-ahead policy in multi-armed bandit problems", Procedia CS 2010. Radner & Stiglitz 1984 for the
  general nonconcavity of VOI.
- Russo & Van Roy (IDS, 1403.5556) give explicit examples where KG/one-step lookahead under-explores
  (information only valuable in aggregate / revealing actions with no immediate decision change).
- Finite-time analysis: Wang & Powell, arXiv 1606.04624 (SICON 2018).
- Relevance to the wheel bandit: a single sample in the outer region rarely flips argmax when the prior
  mean is ~1 vs 1.2 under small noise -> KG ~ 0 unless the belief variance on mu3 is large; expect KG*/
  multi-sample lookahead to matter at delta >= 0.95.

## G. Wheel bandit numbers
Definition (Riquelme, Tucker, Snoek, ICLR 2018, arXiv 1802.09127, Sec 5.4): d=2, contexts uniform in unit
disk, k=5 arms. a1 ~ N(mu1, s^2) always; inside ||X|| <= delta others ~ N(mu2, s^2); outside, the arm
matching the sign quadrant of (X1, X2) ~ N(mu3, s^2), others mu2. Paper: mu1=1.2, mu2=1.0, mu3=50, s=0.01.
P(high-reward region) = 1 - delta^2. Each arm initially pulled 3 times round-robin. 50 trials.
- Number of contexts: NOT stated in the paper. Reference code (tensorflow/models
  research/deep_contextual_bandits/example_main.py) uses num_contexts = 2000 and, for wheel,
  mean_v=[1.0,1.0,1.0,1.0,1.2], std_v=[0.05]*5, mu_large=50, std_large=0.01 (i.e. code noise 0.05 on the
  small arms vs 0.01 in the paper text). Zhu & Rigotti's unnormalized Uniform regrets are consistent with
  ~2000 contexts (Uniform regret/step ~ delta^2*0.16 + (1-delta^2)*39.16).
- Riquelme Table 9, cumulative regret, Uniform = 100, mean +- SEM over 50 trials (delta = .5/.7/.9/.95/.99):
  NeuralLinear     1.10 / 1.77 / 4.32 / 11.42 / 52.64
  NeuralLinear-MR  0.95 / 1.60 / 4.65 /  9.56 / 49.63
  LinDiagPost      1.12 / 1.80 / 5.06 /  8.99 / 37.77
  LinPost          1.10 / 1.73 / 4.95 / 10.31 / 42.59
  LinFullPost      1.63 / 2.11 / 5.28 / 10.65 / 57.86
  SGFS             7.59 / 10.40 / 19.31 / 25.55 / 45.55
  GP               3.51 / 4.82 / 36.06 / 65.31 / 96.22
  BBB              8.36 / 19.51 / 74.67 / 102.35 / 102.85
  BBB-MR           1.37 / 3.32 / 34.42 / 59.04 / 97.38
  BootstrappedNN   5.87 / 28.47 / 90.62 / 102.59 / 101.76
  Dropout         43.83 / 60.62 / 101.12 / 108.21 / 104.25
  ParamNoise      22.39 / 48.22 / 94.57 / 110.10 / 103.16
  RMS (greedy NN) 25.10 / 44.89 / 89.85 / 104.72 / 104.23
  EpsGreedyRMS     5.18 / 27.33 / 73.30 / 85.43 / 101.42
  LinGreedy(eps=.05) 7.86 / 9.58 / 19.42 / 33.06 / 74.17
- Riquelme Table 10, simple regret (last 500 steps), Uniform=100: NeuralLinear 0.31/0.68/2.18/5.44/46.42;
  NeuralLinear-MR 0.33/0.79/2.17/4.08/35.89; SGFS 4.57/7.15/13.34/17.76/35.03; GP 2.80/3.86/34.61/66.53/96.94.
- VBLL (Harrison, Willes, Snoek, ICLR 2024, arXiv 2404.11599) Table 5 cumulative: 0.46/0.89/2.54/4.82/24.44;
  simple: 0.27/0.69/2.28/4.16/21.05 (baselines copied from Riquelme).
- Rich-BLL (Calvo-Ordonez et al., arXiv 2602.01279, 2026), 10 seeds, cumulative: Rich-BLL 0.48/0.92/2.60/
  4.70/21.80 (current best at 0.99 that I found); Rich-BLL(S) 0.50/0.88/2.63/4.76/22.30; NNGP(BLL) 1.20/1.95/
  5.30/12.10/55.80. Notes last-layer/linearized baselines underestimate epistemic uncertainty at high delta.
- Deep Bandits Show-Off (Zhu & Rigotti, 2021, arXiv 2105.04683) Table 2 -- DIFFERENT re-run, numbers not
  comparable to Riquelme's (their NeuralLinear is far worse): NeuralLinear 18.71/26.63/45.47/65.44/86.03;
  SAU-Neural-S 12.49/13.72/36.54/63.30/106.89; SAU-Linear-S 34.74/42.69/54.88/71.37/87.38; NeuralGreedy
  35.00/56.65/72.04/83.97/91.18. Raw Uniform cum. regret 82053/39625/15238/8020/1992.
- NeuralTS / NeuralUCB / Epinet: no wheel-bandit numbers found in their papers (NeuralTS/UCB use UCI-style
  bandits; ENN/epinet use the Neural Testbed). Show-Off skipped NeuralUCB for cost.

Sources: arxiv.org/abs/{2602.19578,1709.05216,1510.02354,1607.01462,1911.04462,2010.00827,2304.08309,
1802.09127,2105.04683,2404.11599,2602.01279,2511.02969,1812.07544,2205.10895,2304.08151,1606.04624};
doi 10.1287/opre.2018.1772; doi 10.1287/deca.1100.0190; NeurIPS 2023 supplement 5526c73e...;
github tensorflow/models deep_contextual_bandits/example_main.py. Meta-RL/meta-gradient entries in C/D
are from the known literature (ids listed) and were not re-fetched.
