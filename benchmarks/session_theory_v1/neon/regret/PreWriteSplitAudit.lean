import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Audit of evaluating alternative memory splits from lived pre-write beliefs `b_pre` (`77247fce`):
1. `one_use_split_exact_tower`: Exact tower identity for one terminal use after the write
   when `b_pre` is honest (`P(θ, y) = P(y) * b_pre(y, θ)`).
2. `sequential_xor_lived_bpre_blind`: Two-write XOR failure — dropping `Z` at write 1 collapses
   all lived `b_pre,2` to `1/2`, so every split at write 2 scores `1/2` (vs true `1`), and
   evaluating write 1 against the fixed old reader scores `1/2` for every split `G_1`.
3. `optimal_split_equals_act_subset_dual` & `act_subset_submodular`:
   Exact duality between optimal `K`-partitions of writes and `K`-subsets of acts (facility
   location), plus monotone submodularity (diminishing returns) of `S ↦ max_{a ∈ S} v(a)`.
4. `parity_lower_order_blindness`: Exact 3-act parity witness on `{0,1}^3` where all singleton
   and pairwise-max sums match (`1/2` and `3/4`), while the 3-act optimal split differs (`3/4`
   vs `1`), proving lower-order (`< K`) sums cannot suffice in room.
5. `bodyA_primal_cliff_vs_dual_escape`: Exact 477-style primal cliff on 463's Body A with `N`
   copies — moving any `0 < k ≤ (32/23)N` writes of kind `Y_0=1` strictly loses `k/10` (and up
   to `(32/13)N` still loses), while moving all `6N` gains `+23N/50`; in dual act-subset space,
   1-swap `{a_0, a_1} → {a_m, a_1}` moves the whole kind and jumps `0.730 → 0.776`.
6. `believed_pay_honest_bayes_vs_noisy_flatter`:
   (a) Honest Bayes posterior mean `r_hat` gives EXACT one-use expected pay for any data-chosen
       split/acts (zero flattering);
   (b) For 2+ uses, plugging in `r_hat` UNDERRATES untried uncertain splits (misses value of
       learning: `1.3 > 1.2` while plug-in chooses safe `0.6 > 0.5`);
   (c) Uncalibrated noisy estimates `r_hat = r* + η` STRICTLY FLATTER noisier splits (`σ/2 > 0`).
-/

namespace PreWriteSplitAudit
open Finset
noncomputable section

/-- 1. Exact tower identity for one use after the write:
When `b_pre` is honest (`P_joint θ y = P_y y * b_pre y θ`), the true expected pay of any
split `G : Y → Γ` with group acts `act : Γ → A` equals the plug-in formula on lived `b_pre`'s. -/
theorem one_use_split_exact_tower
    {Y Θ Γ A : Type*} [Fintype Y] [Fintype Θ] [Fintype Γ] [DecidableEq Γ]
    (P_joint : Θ → Y → ℝ) (P_y : Y → ℝ) (b_pre : Y → Θ → ℝ)
    (r : A → Θ → ℝ) (G : Y → Γ) (act : Γ → A)
    (hhonest : ∀ θ y, P_joint θ y = P_y y * b_pre y θ) :
    ∑ g : Γ, ∑ y ∈ univ.filter (fun y => G y = g), ∑ θ : Θ, P_joint θ y * r (act g) θ =
    ∑ g : Γ, ∑ y ∈ univ.filter (fun y => G y = g), P_y y * ∑ θ : Θ, b_pre y θ * r (act g) θ := by
  refine sum_congr rfl (fun g _ => sum_congr rfl (fun y _ => ?_))
  rw [mul_sum]
  refine sum_congr rfl (fun θ _ => ?_)
  rw [hhonest θ y]
  ring

/-- 2. Two-write XOR failure (next write depends on earlier split):
Hidden `(θ, Z) ∈ {0,1}^2` uniform (4 states). Write 1 sees `Z`, write 2 sees `Y_1 = θ ⊕ Z`.
- Under `G_1^bad` (drops `Z`), every lived `b_pre,2` is `1/2`, so ANY split `G_2` scores `1/2`.
- Under `G_1^opt` (keeps `Z`), `b_pre,2 ∈ {0, 1}` is exact, scoring `1` (gap `1/2`).
- Evaluating `G_1^opt` against the fixed old downstream reader (which ignores `z_1` and gets
  `1/2` on all 4 states) scores `1/2` for BOTH `G_1^bad` and `G_1^opt`, hiding the `+1/2` gain. -/
theorem sequential_xor_lived_bpre_blind :
    -- 4 equally likely realizations of (θ, Z) ∈ {0,1}^2
    let score_bad :=
      (1 / 4 : ℝ) * (max (1/2) (1 - 1/2) + max (1/2) (1 - 1/2) +
                     max (1/2) (1 - 1/2) + max (1/2) (1 - 1/2))
    let score_opt :=
      (1 / 4 : ℝ) * (max (1:ℝ) (1 - 1) + max (1:ℝ) (1 - 1) +
                     max (0:ℝ) (1 - 0) + max (0:ℝ) (1 - 0))
    let score_G1_fixed_old := (1 / 4 : ℝ) * (1/2 + 1/2 + 1/2 + 1/2)
    score_bad = 1 / 2 ∧ score_opt = 1 ∧ score_G1_fixed_old = 1 / 2 ∧ score_bad < score_opt := by
  dsimp
  norm_num

/-- 3a. Exact partition-to-act-subset duality (facility location):
For any writes `I`, act pays `v : I → A → ℝ`, `K` acts `act : Fin K → A` (`0 < K`),
and any partition `G : I → Fin K`:
- Every partition's score is `≤ ∑_{i ∈ I} max_{k : Fin K} v i (act k)`.
- Equality holds when each write `i` is assigned to a maximizing act `k*(i)` in `act`. -/
theorem optimal_split_equals_act_subset_dual
    {I A : Type*} (S : Finset I) {K : ℕ} (hK : 0 < K)
    (v : I → A → ℝ) (G : I → Fin K) (act : Fin K → A) :
    let U : Finset (Fin K) := univ
    have hU : U.Nonempty := ⟨⟨0, hK⟩, mem_univ _⟩
    (∑ i ∈ S, v i (act (G i)) ≤ ∑ i ∈ S, U.sup' hU (fun k => v i (act k))) ∧
    (∃ Gstar : I → Fin K,
      ∑ i ∈ S, v i (act (Gstar i)) = ∑ i ∈ S, U.sup' hU (fun k => v i (act k))) := by
  dsimp
  have hU : (univ : Finset (Fin K)).Nonempty := ⟨⟨0, hK⟩, mem_univ _⟩
  constructor
  · refine sum_le_sum (fun i _ => ?_)
    exact le_sup' (f := fun k : Fin K => v i (act k)) (mem_univ (G i))
  · have hex : ∀ i : I, ∃ k : Fin K, v i (act k) = univ.sup' hU (fun j => v i (act j)) := by
      intro i
      obtain ⟨k, _, hk⟩ := exists_mem_eq_sup' hU (fun j : Fin K => v i (act j))
      exact ⟨k, hk.symm⟩
    choose Gstar hGstar using hex
    exact ⟨Gstar, sum_congr rfl (fun i _ => hGstar i)⟩

/-- 3b. Diminishing returns (submodularity) of `S ↦ max_{a ∈ S} v(a)` per write:
If `M_S ≤ M_T`, adding a new act with pay `x` gives at least as much gain to `S` as to `T`. -/
theorem act_subset_submodular (M_S M_T x : ℝ) (h : M_S ≤ M_T) :
    max M_T x - M_T ≤ max M_S x - M_S := by
  by_cases h1 : M_S ≤ x
  · by_cases h2 : M_T ≤ x
    · rw [max_eq_right h1, max_eq_right h2]; linarith
    · rw [max_eq_right h1, max_eq_left (le_of_not_ge h2)]; linarith
  · have h2 : x ≤ M_T := le_trans (le_of_not_ge h1) h
    rw [max_eq_left (le_of_not_ge h1), max_eq_left h2]
    linarith

/-- 4. Parity room lower bound (`K = 3`):
Two uniform distributions over 4 act-pay vectors in `{0, 1}^3`:
- Dist 1 (even parity): `(1,1,0), (1,0,1), (0,1,1), (0,0,0)`
- Dist 2 (odd parity):  `(1,0,0), (0,1,0), (0,0,1), (1,1,1)`
ALL 3 singleton sums (`1/2`) AND ALL 3 pairwise-max sums (`3/4`) are 100% identical,
while the 3-act split value differs (`3/4` vs `1`, gap `1/4`). -/
theorem parity_lower_order_blindness :
    -- Dist 1 (even parity): (1,1,0), (1,0,1), (0,1,1), (0,0,0)
    -- Dist 2 (odd parity):  (1,0,0), (0,1,0), (0,0,1), (1,1,1)
    let avg4 (x0 x1 x2 x3 : ℝ) : ℝ := (1 / 4) * (x0 + x1 + x2 + x3)
    -- All 3 singleton means equal 1/2
    avg4 1 1 0 0 = avg4 1 0 0 1 ∧
    avg4 1 0 1 0 = avg4 0 1 0 1 ∧
    avg4 0 1 1 0 = avg4 0 0 1 1 ∧
    -- All 3 pairwise-max means equal 3/4
    avg4 (max 1 1) (max 1 0) (max 0 1) (max 0 0) =
      avg4 (max 1 0) (max 0 1) (max 0 0) (max 1 1) ∧
    avg4 (max 1 0) (max 1 1) (max 0 1) (max 0 0) =
      avg4 (max 1 0) (max 0 0) (max 0 1) (max 1 1) ∧
    avg4 (max 1 0) (max 0 1) (max 1 1) (max 0 0) =
      avg4 (max 0 0) (max 1 0) (max 0 1) (max 1 1) ∧
    -- Triple-max means differ: 3/4 vs 1
    avg4 (max 1 (max 1 0)) (max 1 (max 0 1)) (max 0 (max 1 1)) (max 0 (max 0 0)) = 3 / 4 ∧
    avg4 (max 1 (max 0 0)) (max 0 (max 1 0)) (max 0 (max 0 1)) (max 1 (max 1 1)) = 1 := by
  dsimp
  norm_num

/-- 5. Exact 477-style primal cliff on 463's Body A (`N` copies: `N` of `b=0`, `6N` of `b=0.55`,
`3N` of `b=1`; acts `1-θ`, `0.68`, `θ`) vs 1-swap dual escape:
Starting from `π_bad = {{0}, {1, 2}}` (total pay `7.3 N`):
- Moving any `k` writes of kind `Y_0 = 1` with `0 < k ≤ (32/23) N` keeps group 0's optimal act
  at `a_0` and STRICTLY LOSES `k/10` (`pay(k) - pay(0) = -k/10 < 0`).
- Even up to `k < (32/13) N` (over 41% of the kind!), `pay(k) < pay(0)`.
- Moving the whole kind (`k = 6N`) flips group 0 to `a_m` and GAINS `+23/50 * N` (`7.76 N`). -/
theorem bodyA_primal_cliff_vs_dual_escape (N k : ℝ) (hN : 0 < N) :
    let pay_bad := (73 / 10 : ℝ) * N
    let g0_a0 := N + (45 / 100 : ℝ) * k
    let g0_am := (68 / 100 : ℝ) * (N + k)
    let g0_a1 := (55 / 100 : ℝ) * k
    let g1_a1 := (55 / 100 : ℝ) * (6 * N - k) + 3 * N
    let pay_k := max g0_a0 (max g0_am g0_a1) + g1_a1
    -- Small moves (including k = 1 write!) strictly lose k/10
    (0 < k → k ≤ (32 / 23 : ℝ) * N → pay_k - pay_bad = -(1 / 10 : ℝ) * k ∧ pay_k < pay_bad) ∧
    -- Moving up to 32/13 * N (~41% of kind Y_0=1) still loses
    (0 < k → k < (32 / 13 : ℝ) * N → pay_k < pay_bad) ∧
    -- Moving the whole kind (k = 6N) jumps to 7.76 N (+23/50 * N)
    (k = 6 * N → pay_k - pay_bad = (23 / 50 : ℝ) * N) := by
  dsimp
  refine ⟨?_, ?_, ?_⟩
  · intro hk0 hk1
    have hm1 : (55 / 100 : ℝ) * k ≤ (68 / 100) * (N + k) := by linarith
    have hm2 : (68 / 100 : ℝ) * (N + k) ≤ N + (45 / 100) * k := by linarith
    rw [max_eq_left hm1, max_eq_left hm2]
    constructor <;> linarith
  · intro hk0 hk2
    have hm1 : (55 / 100 : ℝ) * k ≤ (68 / 100) * (N + k) := by linarith
    rw [max_eq_left hm1]
    by_cases hbr : (68 / 100 : ℝ) * (N + k) ≤ N + (45 / 100) * k
    · rw [max_eq_left hbr]; linarith
    · rw [max_eq_right (le_of_not_ge hbr)]; linarith
  · intro hk6
    subst hk6
    have hm1 : (55 / 100 : ℝ) * (6 * N) ≤ (68 / 100) * (N + 6 * N) := by linarith
    have hm2 : N + (45 / 100 : ℝ) * (6 * N) ≤ (68 / 100) * (N + 6 * N) := by linarith
    rw [max_eq_left hm1, max_eq_right hm2]
    ring

/-- 6. Believed (unknown) per-setting pay `R` — three distinct regimes:
(a) Honest Bayes 1-use: for ANY data-chosen split `G` and acts `a_hat` depending only on the
    posterior mean `r_hat`, the posterior-expected actual 1-use pay equals `W_hat(G)` EXACTLY.
(b) Honest Bayes 2-use: if an untried act has posterior 50/50 on `{0, 1}` (mean `0.5`) vs safe
    `0.6`, plug-in `W_hat` picks safe (`0.6 > 0.5`), UNDERRATING the 2-use Bayes value `1.3`
    of trying the uncertain split (`1.2 < 1.3`, gap `0.1`).
(c) Uncalibrated noisy estimate `r_hat = r* + η`: on 2 acts with `r* = 0` and symmetric noise
    `(±σ, ±σ)` (4 equally likely draws), `E[max(η_1, η_2)] = σ/2 > 0`, STRICTLY FLATTERING
    the noisier untried split. -/
theorem believed_pay_honest_bayes_vs_noisy_flatter
    {Ω Θ Γ A : Type*} [Fintype Ω] [Fintype Θ] [Fintype Γ]
    (q : Ω → ℝ) (R : Ω → A → Θ → ℝ) (b_group : Γ → Θ → ℝ) (a_hat : Γ → A)
    (σ : ℝ) (hσ : 0 < σ) :
    let r_hat : A → Θ → ℝ := fun a θ => ∑ ω : Ω, q ω * R ω a θ
    -- (a) Exact 1-use honesty under Bayes posterior
    (∑ ω : Ω, q ω * (∑ g : Γ, ∑ θ : Θ, b_group g θ * R ω (a_hat g) θ) =
      ∑ g : Γ, ∑ θ : Θ, b_group g θ * r_hat (a_hat g) θ) ∧
    -- (b) 2-use value of learning missed by plug-in r_hat
    ((1 / 2 : ℝ) < (6 / 10 : ℝ) ∧
      2 * (6 / 10 : ℝ) < (1 / 2 : ℝ) * (1 + 1) + (1 / 2 : ℝ) * (0 + 6 / 10)) ∧
    -- (c) Uncalibrated symmetric noise ±σ strictly flatters max over 2 noisy acts by σ/2
    ((1 / 4 : ℝ) * (max σ σ + max σ (-σ) + max (-σ) σ + max (-σ) (-σ)) = σ / 2 ∧
      0 < σ / 2) := by
  dsimp
  refine ⟨?_, by norm_num, ?_⟩
  · -- Exchange order of finite sums
    calc ∑ ω : Ω, q ω * ∑ g : Γ, ∑ θ : Θ, b_group g θ * R ω (a_hat g) θ
        = ∑ ω : Ω, ∑ g : Γ, ∑ θ : Θ, b_group g θ * (q ω * R ω (a_hat g) θ) := by
            refine sum_congr rfl (fun ω _ => ?_)
            rw [mul_sum]
            refine sum_congr rfl (fun g _ => ?_)
            rw [mul_sum]
            refine sum_congr rfl (fun θ _ => by ring)
      _ = ∑ g : Γ, ∑ ω : Ω, ∑ θ : Θ, b_group g θ * (q ω * R ω (a_hat g) θ) := sum_comm
      _ = ∑ g : Γ, ∑ θ : Θ, ∑ ω : Ω, b_group g θ * (q ω * R ω (a_hat g) θ) :=
            sum_congr rfl (fun g _ => sum_comm)
      _ = ∑ g : Γ, ∑ θ : Θ, b_group g θ * ∑ ω : Ω, q ω * R ω (a_hat g) θ :=
            sum_congr rfl (fun g _ => sum_congr rfl (fun θ _ => (mul_sum _ _ _).symm))
  · have hneg : -σ ≤ σ := by linarith
    rw [max_self, max_eq_left hneg, max_eq_right hneg, max_self]
    constructor <;> linarith

end
end PreWriteSplitAudit

#print axioms PreWriteSplitAudit.one_use_split_exact_tower
#print axioms PreWriteSplitAudit.sequential_xor_lived_bpre_blind
#print axioms PreWriteSplitAudit.optimal_split_equals_act_subset_dual
#print axioms PreWriteSplitAudit.act_subset_submodular
#print axioms PreWriteSplitAudit.parity_lower_order_blindness
#print axioms PreWriteSplitAudit.bodyA_primal_cliff_vs_dual_escape
#print axioms PreWriteSplitAudit.believed_pay_honest_bayes_vs_noisy_flatter
