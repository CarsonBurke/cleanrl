import BamdpSmallSteps

/-!
# The target after the write, and before it

The setting is that of `BamdpSmallSteps`. A claim reads what is seen now and a memory (`now`). The memory is written at every act. The usual target of an act is its pay and the claim after it, with the memory **after** the write. `held` is the same claim with the memory **before** the write, and `write` is the difference: what the write is worth, by the claims themselves. Any world, any memory, any claims.

* `claim_lost`: claims that are right by the target before the write are off by the sum, over the own life, of what the writes are worth. Exactly.
* `act_lost`: let the claims be right for a policy `σ`, a best one say, by the target after the write. What `π` earns less than `σ` is the sum, on the way of `π`, of (worth of the write of the act of `σ` - worth of the write of the own act) - (what the own act is better by the target before the write). Exactly. `act_lost_le`: so who acts best by the target before the write loses no more than what better writes are worth.
* `whole_gain`: a world where the target before the write earns nothing at any length of life, and the one after it nearly all that one who knows would earn.
* `stubborn`: a world where the target before the write claims **too much**: each failure passes for bad luck, and what may never come is expected almost surely.

**So the worth of a write has both signs.** If what is seen next says nothing of the world but by the memory, and the claim is the best value, it is at least 0 (Jensen, by hand). If the write tells that a chance is gone it is below 0. A learner with the target before the write tries too little where one act tells, and goes on too long where failures should tell.

What it does not say.
* The target before the write is the best plan in a world that is drawn afresh from the memory at every act (certainty equivalence, the mean model; by hand). An ordinary recurrent critic is **not** that: its target reads the state after the next input, so it is after the write.
* `act_lost` takes claims that are right for `σ`. The claims that a learner gets from the target before the write are other claims, and its acts are best by those. For them the first line of the loss is `claim_lost`.
* One life shows one world. The means here are over the law of worlds, and in one life they are only as good as that life's own variety.
* Not new: this is the difference between the Bayes-adaptive and the mean model, and the performance difference identity.
-/

open MeasureTheory ProbabilityTheory Finset
open scoped ENNReal
set_option linter.unusedSectionVars false
namespace Bamdp
namespace WholeLife
namespace AfterWrite
universe u
variable {Θ S A O : Type u} [mΘ : MeasurableSpace Θ] [mS : MeasurableSpace S] [mA : MeasurableSpace A] [mO : MeasurableSpace O]
  {μ : Measure (Θ × S)} {q : World Θ S A O} {π σ : Policy S A O} [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] [∀ t, IsMarkovKernel (π t)] [∀ t, IsMarkovKernel (σ t)]
  {X B : Type*} {see : ∀ t, Past S A O t → X} {mem : ∀ t, Past S A O t → B} {v : ℕ → X × B → ℝ} {g : ∀ t, Past S A O (t + 1) → ℝ} {N : ℕ} {K C : ℝ}

/-- The claim: what is seen now and the memory now are read. -/
def now (see : ∀ t, Past S A O t → X) (mem : ∀ t, Past S A O t → B) (v : ℕ → X × B → ℝ) (t : ℕ) (h : Past S A O t) : ℝ := v t (see t h, mem t h)

/-- The same claim one act later, of what is seen then but with the memory as it was before the act was written. -/
def held (see : ∀ t, Past S A O t → X) (mem : ∀ t, Past S A O t → B) (v : ℕ → X × B → ℝ) (t : ℕ) (h : Past S A O (t + 1)) : ℝ := v (t + 1) (see (t + 1) h, mem t h.1)

/-- **What a write is worth**: the claim after it less the claim before it, at the same place. -/
def write (see : ∀ t, Past S A O t → X) (mem : ∀ t, Past S A O t → B) (v : ℕ → X × B → ℝ) (t : ℕ) (h : Past S A O (t + 1)) : ℝ := now see mem v (t + 1) h - held see mem v t h

section Life
variable (hg : ∀ t, Measurable (g t)) (hgK : ∀ t h, |g t h| ≤ K) (hV : ∀ t, Measurable (now see mem v t)) (hH : ∀ t, Measurable (held see mem v t)) (hC : ∀ t y, |v t y| ≤ C) (hN : ∀ y, v N y = 0)
include hg hgK hV hH hC

lemma split (π : Policy S A O) [∀ t, IsMarkovKernel (π t)] (t : ℕ) : mean μ q π (t + 1) (drop g (now see mem v) t) = mean μ q π (t + 1) (fun h => g t h + held see mem v t h - now see mem v t h.1) + mean μ q π (t + 1) (write see mem v t) := by
  have i1 := int_bd (μ := μ) (q := q) (π := π) (hg t) (hgK t)
  have i2 := int_bd (μ := μ) (q := q) (π := π) (hH t) fun h => hC _ _
  have i3 := int_bd (μ := μ) (q := q) (π := π) (hV (t + 1)) fun h => hC _ _
  have i4 := int_bd (μ := μ) (q := q) (π := π) ((hV t).comp (past_meas t)) fun h => hC _ _
  rw [← mean_add (a := fun h => g t h + held see mem v t h - now see mem v t h.1) (b := write see mem v t) ((i1.add i2).sub i4) (i3.sub i2)]
  congr 1; funext h; simp only [drop, write]; ring

include hN

/-- **What the claims lose.** Claims that are right by the target taken before the write are off by the sum of what the writes along the own life are worth, by these same claims. Any world, policy, and memory. -/
theorem claim_lost (hB : ∀ t < N, mean μ q π (t + 1) (fun h => g t h + held see mem v t h - now see mem v t h.1) = 0) :
    worth μ q π g N = mean μ q π 0 (now see mem v 0) + ∑ t ∈ range N, mean μ q π (t + 1) (write see mem v t) := by
  rw [telescope hg hgK hV (fun t h => hC t _) N]
  have h0 : mean μ q π N (now see mem v N) = 0 := by simp [mean, now, hN]
  rw [h0, sub_zero]; congr 1
  exact sum_congr rfl fun t ht => by rw [split hg hgK hV hH hC π t, hB t (mem_range.1 ht), zero_add]

/-- `π`, but the act at `t` is by `σ`. -/
def turn (π σ : Policy S A O) (t : ℕ) : Policy S A O := fun s => if s = t then σ s else π s

omit hg hgK hV hH hC hN [IsProbabilityMeasure μ] [∀ t, IsMarkovKernel (q t)] in
lemma turn_markov (t s : ℕ) : IsMarkovKernel (turn π σ t s) := by
  by_cases h : s = t
  · have : turn π σ t s = σ s := ite_eq_left h
    rw [this]; infer_instance
  · have : turn π σ t s = π s := ite_eq_right h
    rw [this]; infer_instance

/-- **What the acts lose.** `v` is right for a policy `σ`, a best one say, by the target after the write: from the start, and if `σ` acts once on the way of `π`. Then all that `π` earns less is, act by act on its own way,
(what the write of the act of `σ` is worth, less what the write of the own act is worth) less (what the own act is better by the target before the write). -/
theorem act_lost (hσ : ∀ t < N, mean μ q σ (t + 1) (drop g (now see mem v) t) = 0) (hπσ : ∀ t < N, mean μ q (turn π σ t) (t + 1) (drop g (now see mem v) t) = 0) :
    worth μ q σ g N - worth μ q π g N = ∑ t ∈ range N, ((mean μ q (turn π σ t) (t + 1) (write see mem v t) - mean μ q π (t + 1) (write see mem v t))
      - (mean μ q π (t + 1) (fun h => g t h + held see mem v t h) - mean μ q (turn π σ t) (t + 1) (fun h => g t h + held see mem v t h))) := by
  have h0 : ∀ (π : Policy S A O), mean μ q π N (now see mem v N) = 0 := fun π => by simp [mean, now, hN]
  rw [telescope hg hgK hV (fun t h => hC t _) N (π := σ), telescope hg hgK hV (fun t h => hC t _) N (π := π), h0, h0, sum_eq_zero fun t ht => hσ t (mem_range.1 ht)]
  have h1 : mean μ q σ 0 (now see mem v 0) = mean μ q π 0 (now see mem v 0) := rfl
  rw [h1, add_zero, sub_zero, sub_add_cancel_left, ← sum_neg_distrib]
  refine sum_congr rfl fun t ht => ?_
  have hM := turn_markov (π := π) (σ := σ) t
  have cut : ∀ (π : Policy S A O) [∀ t, IsMarkovKernel (π t)], mean μ q π (t + 1) (fun h => g t h + held see mem v t h - now see mem v t h.1) = mean μ q π (t + 1) (fun h => g t h + held see mem v t h) - mean μ q π t (now see mem v t) := fun π _ => by
    rw [← mean_past (hV t)]
    exact mean_sub (a := fun h => g t h + held see mem v t h) (b := fun h : Past S A O (t + 1) => now see mem v t h.1) ((int_bd (hg t) (hgK t)).add (int_bd (hH t) fun h => hC _ _)) (int_bd ((hV t).comp (past_meas t)) fun h => hC _ _)
  have h2 := split (μ := μ) (q := q) hg hgK hV hH hC π t
  have h3 := split (μ := μ) (q := q) hg hgK hV hH hC (turn π σ t) t
  rw [hπσ t (mem_range.1 ht), cut] at h3
  rw [cut] at h2
  have h4 : mean μ q (turn π σ t) t (now see mem v t) = mean μ q π t (now see mem v t) := by
    rw [mean, mean, life_congr (π := π) (π' := turn π σ t) fun s hs => (ite_eq_right hs.ne : turn π σ t s = π s).symm]
  rw [h4] at h3; linarith

/-- So a learner that acts at least as well as `σ` by the target before the write loses no more than what better writes are worth. -/
theorem act_lost_le (hσ : ∀ t < N, mean μ q σ (t + 1) (drop g (now see mem v) t) = 0) (hπσ : ∀ t < N, mean μ q (turn π σ t) (t + 1) (drop g (now see mem v) t) = 0)
    (hB : ∀ t < N, mean μ q (turn π σ t) (t + 1) (fun h => g t h + held see mem v t h) ≤ mean μ q π (t + 1) (fun h => g t h + held see mem v t h)) :
    worth μ q σ g N - worth μ q π g N ≤ ∑ t ∈ range N, (mean μ q (turn π σ t) (t + 1) (write see mem v t) - mean μ q π (t + 1) (write see mem v t)) := by
  rw [act_lost hg hgK hV hH hC hN hσ hπσ]
  exact sum_le_sum fun t ht => by linarith [hB t (mem_range.1 ht)]

end Life

/-! ### Where it is the whole gain -/

/-- What is known of a thing never tried, one that is good, and one that is bad. -/
inductive Mem | unsure | good | bad

/-- The chance that it is good. -/
def Mem.p (p : ℝ) : Mem → ℝ
  | unsure => p
  | good => 1
  | bad => 0

/-- What `n + 1` acts will earn if this one is a try: 1 if it is good, `-c` if not, and then the claim `V` at the memory that `w` makes of it. -/
noncomputable def try' (p c : ℝ) (V : Mem → ℝ) (w : Mem → Bool → Mem) (m : Mem) : ℝ := m.p p * (1 + V (w m true)) + (1 - m.p p) * (-c + V (w m false))

/-- The claims by the target **after** the write: a try shows what it is. Not to try pays 0. -/
noncomputable def after (p c : ℝ) : ℕ → Mem → ℝ
  | 0, _ => 0
  | n + 1, m => max (after p c n m) (try' p c (after p c n) (fun _ b => if b then .good else .bad) m)

/-- The claims by the target **before** the write. -/
noncomputable def before (p c : ℝ) : ℕ → Mem → ℝ
  | 0, _ => 0
  | n + 1, m => max (before p c n m) (try' p c (before p c n) (fun m _ => m) m)

/-- **The difference is the whole gain.** One try costs more than it brings, `p < (1 - p) c`, and shows for ever what it is. By the target before the write a try is always worse than not to try, at any length of life: it is never made and nothing is ever earned. By the one after the write the life earns at least `p n - (1 - p) c`, where one who knows earns `p n`. -/
theorem whole_gain {p c : ℝ} (hp : 0 ≤ p) (hc : 0 ≤ c) (h : p < (1 - p) * c) : ∀ n, before p c n .unsure = 0 ∧ try' p c (before p c n) (fun m _ => m) .unsure < before p c n .unsure ∧ p * (n + 1 : ℕ) - (1 - p) * c ≤ after p c (n + 1) .unsure := by
  have hb : ∀ n, before p c n .unsure = 0 := fun n => by
    induction n with
    | zero => rfl
    | succ n ih => rw [before, try', ih, Mem.p]; exact max_eq_left (by linarith)
  have hG : ∀ n : ℕ, (n : ℝ) ≤ after p c n .good := fun n => by
    induction n with
    | zero => simp [after]
    | succ n ih => refine le_trans ?_ (le_max_right _ _); simp only [try', Mem.p, ite_true]; push_cast; linarith
  have hB : ∀ n, 0 ≤ after p c n .bad := fun n => by
    induction n with
    | zero => rfl
    | succ n ih => exact ih.trans (le_max_left _ _)
  intro n
  refine ⟨hb n, by rw [try', hb, Mem.p]; linarith, ?_⟩
  by_cases hp1 : 1 < p
  · nlinarith
  refine le_trans ?_ (le_max_right _ _)
  have h1 := mul_le_mul_of_nonneg_left (hG n) hp
  have h2 := mul_nonneg (sub_nonneg.2 (not_lt.1 hp1)) (hB n)
  simp only [try', Mem.p, ite_true, Bool.false_eq_true, ite_false]; push_cast; nlinarith

/-! ### Where it claims too much -/

/-- A door opens at every push or never, each with the chance 1/2, and pays 1. The claim for `n` pushes by the target before the write: a push that failed is forgotten. -/
noncomputable def pushBefore : ℕ → ℝ
  | 0 => 0
  | n + 1 => 1 / 2 * 1 + 1 / 2 * pushBefore n

/-- The claim after the write: a door that did not open stays shut. -/
noncomputable def pushAfter : ℕ → ℝ
  | 0 => 0
  | _ + 1 => 1 / 2 * 1 + 1 / 2 * 0

/-- **The target before the write is not only too low.** It takes each failure for bad luck, so what may never come is claimed to come almost surely, if only there is time. Offered `s` between 1/2 and `1 - 1 / 2 ^ n` for the door, it holds on to the door and gets 1/2. -/
theorem stubborn (n : ℕ) : pushBefore n = 1 - (1 / 2) ^ n ∧ pushAfter (n + 1) = 1 / 2 := by
  refine ⟨?_, by norm_num [pushAfter]⟩
  induction n with
  | zero => norm_num [pushBefore]
  | succ n ih => rw [pushBefore, ih, pow_succ]; ring
end AfterWrite
end WholeLife
end Bamdp

#print axioms Bamdp.WholeLife.AfterWrite.claim_lost
#print axioms Bamdp.WholeLife.AfterWrite.act_lost
#print axioms Bamdp.WholeLife.AfterWrite.act_lost_le
#print axioms Bamdp.WholeLife.AfterWrite.whole_gain
#print axioms Bamdp.WholeLife.AfterWrite.stubborn
