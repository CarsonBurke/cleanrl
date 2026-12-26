import BamdpWholeSum
import Mathlib.Analysis.SpecialFunctions.Log.Basic

/-!
# A reading of `BamdpWholeSum`

**The second mean isn't needed, nor the stages, nor the factor.** `pairs`: ways lived as `x + S j` and `x - S j`, of each pair only the difference of the answers read, tell just what the strays are priced for, wherever `x` lay, with noise of just that size. So what goes into the mean goes by the clock though the ways don't. `one_mean`: then ONE mean, lived by while it is written, is careful with what is held, its ways by any answers or by the truth. `beside_by_one`: `7 V* + 3 N tail` and the slack, no `1 + d`, `d` numbers and the clock. `share_read`: the ways of `ways` are such a life. `thin`: any day that tells at least the share can be read down to it, pairs or not; the reading then hangs on the day's keys, and that it stays careful (the noise is new to them) is by hand.

So what `fooled` needs isn't that one asks by the mean one writes. It needs that HOW MUCH goes in, and what is let go, hangs on the answers.

**In the file's own write the factor is real.** All that a day tells goes in there, while what is held goes by the clock. Computed (job 47986, 4000 lives, by hand why): the first of `d` weights counts, nothing can be asked, living tells much for nothing; keys by the mean lived by alone turn the error into the first weight. Held says 1; true at the change-overs up to 1.8, 6.2, 22 for `d` = 2, 8, 32. With ways by the mean and even strays there was no such thing: all that is told, read, lost .65 to .93 of what is said, the pairs alone 1.0. So pairs throw away what living tells.

**The rival pays for what its living tells, and that is a root against a log.** One act, and a pay that comes with key `√g` whatever one does: the plan's own asks cost at least `√(2 M) / 4 - 1 / 2` in a stage of `M` days (`pays_a_root`); living by the mean and no ask loses `1 + (1 + log N) / g` (`living_tells`). No rival in `beside` may do that. `beside_by_one` is no better there.

**The whole sum's store forgets less than its reading.** `forgets` asks `J ≥ i > 0` in every direction. `same_store`: the same sum and key, `J` laid only on what doesn't count, or no `s` in the reading: the first weight is known as by the plain erase. `bias_more`: the bias can pass what was lost at the start by any factor, if the start isn't alike in all directions.

**A mean that lags.** Computed (job 47987, 2000 lives, the rule of `fooled`, held never says above 2) at `N` = 10², 10³, 10⁴: no lag 17, 222, 2406; a lag of 10 days 3.8, 46, 541; of 100 days 1.7, 5.3, 53; a lag as long as the life so far 1.5, 2.3, 3.2; three times that 1.2, 1.4, 1.7. So a fixed lag doesn't cure it, one that grows with the age leaves about a log.

Not here: kicks that differ within a pair; how to use what living tells and stay honest with a small store.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory ProbabilityTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace WholeSum
open PricedEpisodes (Under undo form_swap inv_under inv_form_ge)
open HonestErase
namespace Checks

variable {ι : Type*} [Fintype ι] [DecidableEq ι]

/-! ### One mean, lived by while it is written -/

section One
variable {α ρ : Type*} [Fintype α] [DecidableEq α] [Fintype ρ] [DecidableEq ρ]

/-- A day's keys: pairs of ways, `x j + S j` and `x j - S j`. Where a pair strays from, `x j`, and what the body adds, `c j`, are anything. -/
def met (Z : ρ → Matrix ι α ℝ) (c : α → ρ → ι → ℝ) (S : Matrix α α ℝ) (x : α → α → ℝ) : Matrix (α × Bool × ρ) ι ℝ :=
  of fun q => c q.1 q.2.2 + Z q.2.2 *ᵥ (x q.1 + (if q.2.1 then (1 : ℝ) else -1) • S q.1)

/-- What is read of a day's answers: of each pair the difference alone, times the stray's key. It hangs on the strays only. -/
def apart (Z : ρ → Matrix ι α ℝ) (S : Matrix α α ℝ) : Matrix ι (α × Bool × ρ) ℝ :=
  of fun i q => (if q.2.1 then (1 : ℝ) else -1) * (Z q.2.2 *ᵥ S q.1) i

/-- **Read by differences, a day tells just what its strays are priced for**, wherever the pairs stray from; and the noise in it is of just that size. -/
theorem pairs (Z : ρ → Matrix ι α ℝ) (c : α → ρ → ι → ℝ) (S : Matrix α α ℝ) (x : α → α → ℝ) :
    apart Z S * met Z c S x = (2 : ℝ) • ∑ l, Z l * (Sᵀ * S) * (Z l)ᵀ ∧ apart Z S * (apart Z S)ᵀ = (2 : ℝ) • ∑ l, Z l * (Sᵀ * S) * (Z l)ᵀ := by
  have e : ∀ l i i', (Z l * (Sᵀ * S) * (Z l)ᵀ) i i' = ∑ j, (Z l *ᵥ S j) i * (Z l *ᵥ S j) i' := fun l i i' => by
    have : Z l * (Sᵀ * S) * (Z l)ᵀ = (Z l * Sᵀ) * (Z l * Sᵀ)ᵀ := by rw [transpose_mul, transpose_transpose]; simp only [Matrix.mul_assoc]
    rw [this, Matrix.mul_apply]; rfl
  constructor <;> refine Matrix.ext fun i i' => ?_
  all_goals
    rw [Matrix.mul_apply, Matrix.smul_apply, Matrix.sum_apply, Fintype.sum_prod_type]
    simp only [e, Fintype.sum_prod_type, Fintype.sum_bool, apart, met, of_apply, transpose_apply, Pi.add_apply, mulVec_add, mulVec_smul, Pi.smul_apply, smul_eq_mul, ite_true, Bool.false_eq_true, ite_false]
    rw [sum_comm (s := univ) (t := univ) (f := fun l j => (Z l *ᵥ S j) i * (Z l *ᵥ S j) i'), mul_sum]
    refine sum_congr rfl fun j _ => ?_
    rw [← sum_add_distrib, mul_sum]
    exact sum_congr rfl fun l _ => by ring

variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P] {D L₀ : Matrix ι ι ℝ}

/-- **A life by one mean.** `m n` is lived by on day `n` and written at its end. The keys `Z n` may hang on `m n`, on every answer so far, on the truth, in any way at all. Of the answers `Z v + x` only `W n` is read, set by the clock, that makes of any day's keys the clock's share `T n`. -/
structure One (P : Measure Ω) (L₀ : Matrix ι ι ℝ) (G T : ℕ → Matrix ι ι ℝ) (W : ℕ → Matrix ι ρ ℝ) (v : Ω → ι → ℝ) (m : ℕ → Ω → ι → ℝ) (Z : ℕ → Ω → Matrix ρ ι ℝ) (x : ℕ → Ω → ρ → ℝ) : Prop where
  first : Careful P (fun ω => v ω - m 0 ω) L₀⁻¹
  size : ∀ n, Careful P (x n) 1
  new₀ : ∀ n a b, ∫ ω, (a ⬝ᵥ (v ω - m 0 ω)) * (b ⬝ᵥ x n ω) ∂P = 0
  new : ∀ n j, n < j → ∀ a b, ∫ ω, (a ⬝ᵥ x n ω) * (b ⬝ᵥ x j ω) ∂P = 0
  told : ∀ n ω, W n * Z n ω = T n
  thin : ∀ n, Under (W n * (W n)ᵀ) (T n)
  next : ∀ n ω, m (n + 1) ω = m n ω + (L₀ + G n + T n)⁻¹ *ᵥ (W n *ᵥ (Z n ω *ᵥ v ω + x n ω) - T n *ᵥ m n ω)

/-- **It is honest, with no factor**, though it lives by the mean its answers go into. No stages, no second mean. -/
theorem one_mean {G T : ℕ → Matrix ι ι ℝ} {W : ℕ → Matrix ι ρ ℝ} {v : Ω → ι → ℝ} {m : ℕ → Ω → ι → ℝ} {Z : ℕ → Ω → Matrix ρ ι ℝ} {x : ℕ → Ω → ρ → ℝ}
    (h₀ : L₀.PosDef) (g0 : G 0 = 0) (hG : ∀ n, (G n).PosSemidef) (hT : ∀ n, (T n).PosSemidef) (less : ∀ n, Under (G (n + 1)) (G n + T n)) (h : One P L₀ G T W v m Z x) (n : ℕ) :
    Careful P (fun ω => v ω - m n ω) (L₀ + G n)⁻¹ := by
  have d : ∀ n (y : ι → ℝ) (z : ρ → ℝ), y ⬝ᵥ W n *ᵥ z = ((W n)ᵀ *ᵥ y) ⬝ᵥ z := fun n y z => by rw [dotProduct_mulVec, ← mulVec_transpose]
  refine careful_life (ν := fun n ω => W n *ᵥ x n ω) h₀ hG hT less (by rw [g0, add_zero]; exact h.first) (fun n => ⟨fun i => lp (h.size n).1 (W n i), fun y => ?_⟩) (fun n a b => ?_) (fun n j hj a b => ?_) (fun n ω => ?_) n
  · simp only [d]
    refine ((h.size n).2 _).trans (le_trans (le_of_eq ?_) (h.thin n y))
    rw [one_mulVec, ← mulVec_mulVec, d]
  · simp only [d]; exact h.new₀ n a _
  · simp only [d]; exact h.new n j hj _ _
  · rw [h.next, mulVec_add, mulVec_mulVec, h.told]
end One

/-! ### A whole life by it -/

section Life
variable {D L₀ : Matrix ι ι ℝ} {𝒞 : Set (Matrix ι ι ℝ × ℝ)} {k : ℕ} {η : ℕ → ℝ} {ask : ℕ → Matrix ι ι ℝ × ℝ} {keep : ℕ → Matrix ι ι ℝ}

/-- A held doubt between two is at most the mean of theirs. -/
lemma lies_mix (hD : D.PosSemidef) (h₀ : L₀.PosDef) {A B : Matrix ι ι ℝ} (hA : A.PosSemidef) (hB : B.PosSemidef) {t : ℝ} (t0 : 0 ≤ t) (t1 : t ≤ 1) :
    lies D L₀ ((1 - t) • A + t • B) ≤ (1 - t) * lies D L₀ A + t * lies D L₀ B := by
  have s0 : 0 ≤ 1 - t := by linarith
  have pA := h₀.add_posSemidef hA
  have pB := h₀.add_posSemidef hB
  have pM := h₀.add_posSemidef ((hA.smul s0).add (hB.smul t0))
  have u : Under (L₀ + ((1 - t) • A + t • B))⁻¹ ((1 - t) • (L₀ + A)⁻¹ + t • (L₀ + B)⁻¹) := fun x => by
    set y := (L₀ + ((1 - t) • A + t • B))⁻¹ *ᵥ x with hy
    have e : (L₀ + ((1 - t) • A + t • B)) *ᵥ y = x := (undo pM x).1
    have e1 : y ⬝ᵥ (L₀ + ((1 - t) • A + t • B)) *ᵥ y = x ⬝ᵥ y := by rw [e, dotProduct_comm]
    have a := inv_form_ge pA x y
    have b := inv_form_ge pB x y
    simp only [add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul] at a b e1 ⊢
    nlinarith [mul_le_mul_of_nonneg_left a s0, mul_le_mul_of_nonneg_left b t0]
  have := tr_mono hD u
  rwa [Matrix.mul_add, Matrix.mul_smul, Matrix.mul_smul, trace_add, trace_smul, trace_smul, smul_eq_mul, smul_eq_mul] at this

/-- The stage day `n` lies in, and the day's place in it. They set the clock; no agent stops for them. -/
def stage (n : ℕ) : ℕ := Nat.log 2 (n + 1)
def into (n : ℕ) : ℕ := n + 1 - 2 ^ stage n

def before (keep : ℕ → Matrix ι ι ℝ) : ℕ → Matrix ι ι ℝ
  | 0 => 0
  | e + 1 => keep e

/-- What is held on day `n`: from the last stage's keys to this one's, in even steps. -/
noncomputable def held (keep : ℕ → Matrix ι ι ℝ) (n : ℕ) : Matrix ι ι ℝ := (1 - (into n : ℝ) / 2 ^ stage n) • before keep (stage n) + ((into n : ℝ) / 2 ^ stage n) • keep (stage n)
/-- What is taken in on day `n`: an even share of the stage's ask. -/
noncomputable def share (ask : ℕ → Matrix ι ι ℝ × ℝ) (n : ℕ) : Matrix ι ι ℝ := ((2 : ℝ) ^ stage n)⁻¹ • (ask (stage n)).1

lemma stage_is {e i n : ℕ} (hi : i < 2 ^ e) (hn : n + 1 = 2 ^ e + i) : stage n = e ∧ into n = i := by
  have : stage n = e := by rw [stage, hn]; exact (Nat.log_eq_iff (Or.inr ⟨by norm_num, by positivity⟩)).2 ⟨by omega, by rw [pow_succ]; omega⟩
  exact ⟨this, by rw [into, this]; omega⟩

lemma stage_has (n : ℕ) : ∃ e i, i < 2 ^ e ∧ n + 1 = 2 ^ e + i := by
  have h1 := Nat.pow_log_le_self 2 (n.succ_ne_zero)
  have h2 := Nat.lt_pow_succ_log_self (b := 2) (by norm_num) (n + 1)
  rw [pow_succ] at h2
  exact ⟨Nat.log 2 (n + 1), n + 1 - 2 ^ Nat.log 2 (n + 1), by omega, by simp only [Nat.succ_eq_add_one] at h1; omega⟩

lemma before_semi (pl : Plan k D L₀ 𝒞 η ask keep) : ∀ e, (before keep e).PosSemidef
  | 0 => .zero
  | e + 1 => pl.semi e

lemma held_semi (pl : Plan k D L₀ 𝒞 η ask keep) (n) : (held keep n).PosSemidef := by
  obtain ⟨e, i, hi, hn⟩ := stage_has n
  obtain ⟨h1, h2⟩ := stage_is hi hn
  have e0 : (0 : ℝ) < 2 ^ e := by positivity
  have : (i : ℝ) / 2 ^ e ≤ 1 := (div_le_one e0).2 (by exact_mod_cast hi.le)
  rw [held, h1, h2]
  exact ((before_semi pl e).smul (by linarith)).add ((pl.semi e).smul (by positivity))

lemma held_less (pl : Plan k D L₀ 𝒞 η ask keep) (n) : Under (held keep (n + 1)) (held keep n + share ask n) := fun y => by
  obtain ⟨e, i, hi, hn⟩ := stage_has n
  obtain ⟨h1, h2⟩ := stage_is hi hn
  have e0 : (0 : ℝ) < 2 ^ e := by positivity
  have a := form_nn (before_semi pl e) y
  have b := pl.less e y
  have go : y ⬝ᵥ ((1 - ((i : ℝ) + 1) / 2 ^ e) • before keep e + (((i : ℝ) + 1) / 2 ^ e) • keep e) *ᵥ y ≤ y ⬝ᵥ (held keep n + share ask n) *ᵥ y := by
    rw [held, share, h1, h2]
    simp only [add_mulVec, smul_mulVec, dotProduct_add, dotProduct_smul, smul_eq_mul]
    have c := mul_le_mul_of_nonneg_left (b.trans (le_add_of_nonneg_right a)) (inv_pos.2 e0).le
    rw [add_div, one_div]; linarith
  refine le_trans (le_of_eq ?_) go
  rcases lt_or_ge (i + 1) (2 ^ e) with h | h
  · obtain ⟨g1, g2⟩ := stage_is (n := n + 1) h (by omega)
    rw [held, g1, g2]; push_cast; rfl
  · obtain ⟨g1, g2⟩ := stage_is (n := n + 1) (e := e + 1) (i := 0) (by positivity) (by rw [pow_succ]; omega)
    have : (i : ℝ) + 1 = 2 ^ e := by exact_mod_cast (by omega : i + 1 = 2 ^ e)
    rw [held, g1, g2, this, div_self e0.ne']; simp [before]

lemma by_stages (c : ℕ → ℝ) (m : ℕ) : ∑ n ∈ range (2 ^ (m + 1) - 1), c n = ∑ e ∈ range (m + 1), ∑ i ∈ range (2 ^ e), c (2 ^ e - 1 + i) := by
  induction m with
  | zero => simp
  | succ m ih =>
    have p : 0 < 2 ^ (m + 1) := by positivity
    rw [sum_range_succ, ← ih, ← sum_range_add]; congr 2; rw [pow_succ 2 (m + 1)]; omega

/-- What is held over a stage says, summed over its days. -/
lemma stage_says (hD : D.PosSemidef) (h₀ : L₀.PosDef) (pl : Plan k D L₀ 𝒞 η ask keep) (e : ℕ) :
    ∑ i ∈ range (2 ^ e), lies D L₀ (held keep (2 ^ e - 1 + i)) ≤ (2 ^ e + 1) / 2 * lies D L₀ (before keep e) + 2 ^ e / 2 * lies D L₀ (keep e) := by
  have e0 : (0 : ℝ) < 2 ^ e := by positivity
  have p : 0 < 2 ^ e := by positivity
  have a := lies_nn hD h₀ (before_semi pl e)
  have b := lies_nn hD h₀ (pl.semi e)
  have s : ∑ i ∈ range (2 ^ e), (i : ℝ) = 2 ^ e * (2 ^ e - 1) / 2 := by
    have := Finset.sum_range_id_mul_two (2 ^ e)
    have h : (∑ i ∈ range (2 ^ e), (i : ℝ)) * 2 = 2 ^ e * (2 ^ e - 1) := by
      have h := congrArg (Nat.cast (R := ℝ)) this
      push_cast [Nat.cast_sub (Nat.one_le_iff_ne_zero.2 p.ne')] at h; exact h
    linarith
  calc _ ≤ ∑ i ∈ range (2 ^ e), ((1 - (i : ℝ) / 2 ^ e) * lies D L₀ (before keep e) + (i : ℝ) / 2 ^ e * lies D L₀ (keep e)) := sum_le_sum fun i hi => by
        have hi := mem_range.1 hi
        obtain ⟨h1, h2⟩ := stage_is (n := 2 ^ e - 1 + i) hi (by omega)
        rw [held, h1, h2]
        exact lies_mix hD h₀ (before_semi pl e) (pl.semi e) (by positivity) ((div_le_one e0).2 (by exact_mod_cast hi.le))
    _ = (2 ^ e + 1) / 2 * lies D L₀ (before keep e) + (2 ^ e - 1) / 2 * lies D L₀ (keep e) := by
        rw [sum_add_distrib, ← sum_mul, ← sum_mul, sum_sub_distrib, ← sum_div, s]; simp; field_simp; ring
    _ ≤ _ := by gcongr; linarith

variable {ρ : Type*} [Fintype ρ] [DecidableEq ρ] {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- **The whole life by one mean**: the bound of `lived` without its factor `1 + d`, with `3` for `2` at the tail. Each day pays its share of the price and its true loss. -/
theorem lived_by_one (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hη : ∀ e, 0 ≤ η e) (pl : Plan k D L₀ 𝒞 η ask keep) {W : ℕ → Matrix ι ρ ℝ} {v : Ω → ι → ℝ} {m : ℕ → Ω → ι → ℝ} {Z : ℕ → Ω → Matrix ρ ι ℝ} {x : ℕ → Ω → ρ → ℝ}
    (h : One P L₀ (held keep) (share ask) W v m Z x) (j : ℕ) {N : ℕ} (hN : 2 ^ j ≤ N) :
    ∑ n ∈ range (2 ^ (j + 1) - 1), ((2 ^ stage n)⁻¹ * (ask (stage n)).2 + ∫ ω, (v ω - m n ω) ⬝ᵥ D *ᵥ (v ω - m n ω) ∂P) ≤ lies D L₀ 0 + 6 * least D L₀ 𝒞 N + 3 * N * tail k D L₀⁻¹ + 4 * ∑ e ∈ range (j + 1), η e := by
  have care := one_mean h₀ (by have := stage_is (n := 0) (e := 0) (i := 0) (by simp) (by simp); rw [held, this.1, this.2]; simp [before]) (held_semi pl)
    (fun n => (hK.semi _ (pl.ask_mem _)).smul (by positivity)) (held_less pl) h
  have t0 := tail_nn (k := k) hD h₀.inv.posSemidef
  have p0 := fun e => hK.nn _ (pl.ask_mem e)
  have l0 := fun e => lies_nn hD h₀ (pl.semi e)
  have a0 := fun e => lies_nn hD h₀ (hK.semi _ (pl.ask_mem e))
  refine (sum_le_sum fun n _ => add_le_add le_rfl (loss_said hD (care n)).2).trans ?_
  have one : ∀ e : ℕ, ∑ i ∈ range (2 ^ e), ((2 ^ stage (2 ^ e - 1 + i))⁻¹ * (ask (stage (2 ^ e - 1 + i))).2 + (D * (L₀ + held keep (2 ^ e - 1 + i))⁻¹).trace) ≤ (ask e).2 + ((2 ^ e + 1) / 2 * lies D L₀ (before keep e) + 2 ^ e / 2 * lies D L₀ (keep e)) := fun e => by
    rw [sum_add_distrib]
    refine add_le_add (le_of_eq ?_) (stage_says hD h₀ pl e)
    have p : 0 < 2 ^ e := by positivity
    rw [sum_congr rfl fun i hi => by rw [(stage_is (n := 2 ^ e - 1 + i) (mem_range.1 hi) (by omega)).1]]
    simp
  rw [by_stages]
  refine (sum_le_sum fun e _ => one e).trans ?_
  have L : ∀ j : ℕ, ∑ e ∈ range (j + 1), ((ask e).2 + ((2 ^ e + 1) / 2 * lies D L₀ (before keep e) + 2 ^ e / 2 * lies D L₀ (keep e))) ≤
      lies D L₀ 0 + 2 * ∑ e ∈ range j, least D L₀ 𝒞 (2 ^ e) + 2 * (2 ^ j - 1) * tail k D L₀⁻¹ + 4 * ∑ e ∈ range j, η e + (ask j).2 + 2 ^ j / 2 * lies D L₀ (keep j) := fun j => by
    induction j with
    | zero => simp [before]; linarith
    | succ j ih =>
      rw [sum_range_succ]
      refine (add_le_add ih le_rfl).trans ?_
      have q : (1 : ℝ) ≤ 2 ^ j := one_le_pow₀ (by norm_num)
      have h2 := pl.close j
      have h3 := pl.near j
      have h4 : (2 ^ (j + 1) + 1) / 2 * lies D L₀ (keep j) ≤ 3 / 2 * (2 ^ j * lies D L₀ (keep j)) := by
        rw [← mul_assoc]; refine mul_le_mul_of_nonneg_right ?_ (l0 j); rw [pow_succ]; linarith
      rw [sum_range_succ, sum_range_succ (fun e => η e)]
      simp only [before]
      have e1 : (2 : ℝ) ^ (j + 1) = 2 * 2 ^ j := by ring
      nlinarith [p0 j]
  refine (L j).trans ?_
  have hN' : (2 : ℝ) ^ j ≤ N := by exact_mod_cast hN
  have s := stages_sum hK hD h₀ j
  have mo := least_mono hK hD h₀ (by positivity) hN'
  have nr := pl.near j
  have cl := pl.close j
  have a1 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 ^ j) (l0 j)
  have a2 := mul_nonneg (by positivity : (0 : ℝ) ≤ 2 ^ j) t0
  have t1 : (2 : ℝ) ^ j * tail k D L₀⁻¹ ≤ N * tail k D L₀⁻¹ := by gcongr
  rw [sum_range_succ]
  linarith [hη j]

/-- **Beside any agent on its whole record**, that asks by all its answers at the same prices: `7 V + 3 N tail + 4 slack`, no factor. The store is one mean and the clock. -/
theorem beside_by_one {Ω' : Type*} [MeasurableSpace Ω'] {Q : Measure Ω'} [IsProbabilityMeasure Q] (hK : Priced 𝒞) (hD : D.PosSemidef) (h₀ : L₀.PosDef) (hη : ∀ e, 0 ≤ η e) (pl : Plan k D L₀ 𝒞 η ask keep) {W : ℕ → Matrix ι ρ ℝ} {v : Ω → ι → ℝ} {m : ℕ → Ω → ι → ℝ} {Z : ℕ → Ω → Matrix ρ ι ℝ} {x : ℕ → Ω → ρ → ℝ}
    (h : One P L₀ (held keep) (share ask) W v m Z x) (j : ℕ) {N : ℕ} (hN : 2 ^ j ≤ N) {r : Ω' → ℕ → Matrix ι ι ℝ × ℝ} (hr : ∀ ω n, r ω n ∈ 𝒞) (i : Integrable (fun ω => ∑ n ∈ range N, ((r ω n).2 + lies D L₀ (∑ i ∈ range n, (r ω i).1))) Q) :
    ∑ n ∈ range (2 ^ (j + 1) - 1), ((2 ^ stage n)⁻¹ * (ask (stage n)).2 + ∫ ω, (v ω - m n ω) ⬝ᵥ D *ᵥ (v ω - m n ω) ∂P) ≤
      7 * ∫ ω, ∑ n ∈ range N, ((r ω n).2 + lies D L₀ (∑ i ∈ range n, (r ω i).1)) ∂Q + 3 * N * tail k D L₀⁻¹ + 4 * ∑ e ∈ range (j + 1), η e := by
  refine (lived_by_one hK hD h₀ hη pl h j hN).trans ?_
  have low : ∀ b : ℝ, (∀ ω, b ≤ ∑ n ∈ range N, ((r ω n).2 + lies D L₀ (∑ i ∈ range n, (r ω i).1))) → b ≤ ∫ ω, ∑ n ∈ range N, ((r ω n).2 + lies D L₀ (∑ i ∈ range n, (r ω i).1)) ∂Q := fun b hb => by
    simpa using integral_mono (integrable_const b) i hb
  have f1 := low _ fun ω => (any_floor hK hD h₀ (hr ω) N).1
  have f2 := low _ fun ω => (any_floor hK hD h₀ (hr ω) N).2 (lt_of_lt_of_le (by positivity) hN)
  linarith

/-- The share of an ask by strays is read by differences: so ways `x ± S j` about the lived mean, scaled so that `Sᵀ S` is the day's part, are such a life. `X e` the strays of stage `e`. -/
lemma share_read {α ρ : Type*} [Fintype α] [DecidableEq α] [Fintype ρ] [DecidableEq ρ] (B : ρ → Matrix ι α ℝ) (H : Matrix α α ℝ) {X : ℕ → Matrix α α ℝ} (n : ℕ) (hX : (X (stage n)).PosSemidef)
    (ha : ask (stage n) = ((2 : ℝ) • ∑ l, B l * X (stage n) * (B l)ᵀ, (H * X (stage n)).trace)) :
    ∃ S : Matrix α α ℝ, (∀ c x, apart B S * met B c S x = share ask n) ∧ apart B S * (apart B S)ᵀ = share ask n ∧ (H * (Sᵀ * S)).trace = (2 ^ stage n)⁻¹ * (ask (stage n)).2 := by
  obtain ⟨S, hS⟩ := HeldPrice.root (hX.smul (inv_pos.2 (by positivity : (0 : ℝ) < 2 ^ stage n)).le)
  have e : (2 : ℝ) • ∑ l, B l * (Sᵀ * S) * (B l)ᵀ = share ask n := by
    rw [← hS, share, ha]; simp only [Matrix.mul_smul, Matrix.smul_mul, ← smul_sum]; rw [smul_comm]
  exact ⟨S, fun c x => (pairs B c S x).1.trans e, (pairs B (fun _ _ => 0) S (fun _ => 0)).2.trans e, by rw [← hS, ha, Matrix.mul_smul, trace_smul, smul_eq_mul]⟩
end Life

/-! ### The whole sum: what is the reading's fault and not the store's -/

section Whole
variable {Ω : Type*} [MeasurableSpace Ω] {P : Measure Ω} [IsProbabilityMeasure P]

/-- **The store of `forgets` hasn't forgotten.** The same sum, the same key `g`, the same three weights: laid by a measure that spares what counts, `J = diag 0 1 1`, the bracket holds, and with any `s` in the reading, none too, the first weight is known as well as the plain erase knows it. `forgets` asks `J ≥ i > 0` in every direction. -/
theorem same_store {g n s : ℝ} (hg : 0 ≤ g) (hs : 0 ≤ s) {v W : Ω → Fin 3 → ℝ} (hv : MemLp (fun ω => v ω 0) 2 P) (hW : MemLp (fun ω => W ω 0) 2 P)
    (one : ∫ ω, v ω 0 ^ 2 ∂P = 1) (size : ∫ ω, W ω 0 ^ 2 ∂P = g) (new : ∫ ω, v ω 0 * W ω 0 ∂P = 0) :
    (n ≤ s → Under (diagonal ![g, n, n]) (diagonal ![g, 0, 0] + s • diagonal ![0, 1, 1])) ∧
    ∫ ω, (v ω 0 - ((1 + diagonal ![g, 0, 0] + s • diagonal ![0, 1, 1])⁻¹ *ᵥ (diagonal ![g, n, n] *ᵥ v ω + W ω)) 0) ^ 2 ∂P = 1 / (1 + g) := by
  have g1 : 0 < 1 + g := by linarith
  have s1 : 0 < 1 + s := by linarith
  constructor
  · intro h y
    rw [add_mulVec, dotProduct_add, smul_mulVec, dotProduct_smul]
    simp only [dotProduct, mulVec_diagonal, Fin.sum_univ_three, smul_eq_mul]
    simp; nlinarith [mul_nonneg (sub_nonneg.2 h) (sq_nonneg (y 1)), mul_nonneg (sub_nonneg.2 h) (sq_nonneg (y 2))]
  · have e : (1 + diagonal ![g, 0, 0] + s • diagonal ![0, 1, 1] : Matrix (Fin 3) (Fin 3) ℝ)⁻¹ = diagonal ![1 / (1 + g), 1 / (1 + s), 1 / (1 + s)] := by
      refine inv_eq_right_inv (Matrix.ext fun p q => ?_)
      fin_cases p <;> fin_cases q <;> simp [Matrix.mul_apply, diagonal, g1.ne', s1.ne']
    have f : ∀ ω, (v ω 0 - ((1 + diagonal ![g, 0, 0] + s • diagonal ![0, 1, 1])⁻¹ *ᵥ (diagonal ![g, n, n] *ᵥ v ω + W ω)) 0) ^ 2 = (1 / (1 + g) ^ 2) * (v ω 0 ^ 2 - 2 * (v ω 0 * W ω 0) + W ω 0 ^ 2) := fun ω => by
      rw [e, mulVec_diagonal, Pi.add_apply, mulVec_diagonal]; simp only [cons_val_zero]; field_simp; ring
    have i1 := hv.integrable_sq
    have i2 : Integrable (fun ω => 2 * (v ω 0 * W ω 0)) P := (hv.integrable_mul hW).const_mul 2
    simp only [f]
    rw [integral_const_mul, integral_add (show Integrable (fun ω => v ω 0 ^ 2 - 2 * (v ω 0 * W ω 0)) P from i1.sub i2) hW.integrable_sq, integral_sub i1 i2, integral_const_mul, one, size, new]
    field_simp; ring

/-- **The bias can pass what one lost at the start**, and by any factor. Two weights, the first counts and is known to `1 / n` from the start; told `n` along both at once, no key held, `s = 2 n`: the bracket holds, `a` is the exact mean for the sum `z (n, n)`, and on the first weight the reading is off by `z (1 / 3 - 1 / (n + 2))`: for `z` of size one, as it is, that is a ninth or so in the square, against `1 / n` lost at the start. -/
theorem bias_more {n z : ℝ} (hn : 0 < n) :
    Under (of ![![n, n], ![n, n]]) (0 + (2 * n) • (1 : Matrix (Fin 2) (Fin 2) ℝ)) ∧
    (diagonal ![n, 1] + of ![![n, n], ![n, n]]) *ᵥ ![z / (n + 2), z * n / (n + 2)] = ![z * n, z * n] ∧
    lies (diagonal ![1, 0]) (diagonal ![n, 1]) 0 = 1 / n ∧
    ((diagonal ![n, 1] + 0 + (2 * n) • (1 : Matrix (Fin 2) (Fin 2) ℝ))⁻¹ *ᵥ ![z * n, z * n]) 0 - (![z / (n + 2), z * n / (n + 2)] : Fin 2 → ℝ) 0 = z * (1 / 3 - 1 / (n + 2)) := by
  have h2 : n + 2 ≠ 0 := by positivity
  have h3 : 1 + 2 * n ≠ 0 := by positivity
  have h4 : n + 2 * n ≠ 0 := by positivity
  refine ⟨fun y => ?_, ?_, ?_, ?_⟩
  · rw [zero_add, smul_mulVec, one_mulVec, dotProduct_smul]
    simp only [dotProduct, mulVec, Fin.sum_univ_two, of_apply, smul_eq_mul]; simp
    nlinarith [mul_nonneg hn.le (sq_nonneg (y 0 - y 1))]
  · ext p; fin_cases p <;> simp [mulVec, dotProduct, Fin.sum_univ_two, diagonal] <;> field_simp <;> ring
  · have : (diagonal ![n, 1] : Matrix (Fin 2) (Fin 2) ℝ)⁻¹ = diagonal ![1 / n, 1] := by
      refine inv_eq_right_inv (Matrix.ext fun p q => ?_)
      fin_cases p <;> fin_cases q <;> simp [Matrix.mul_apply, diagonal, hn.ne']
    rw [lies, add_zero, this, diagonal_mul_diagonal, trace_diagonal]; simp [Fin.sum_univ_two]
  · have : (diagonal ![n, 1] + 0 + (2 * n) • (1 : Matrix (Fin 2) (Fin 2) ℝ))⁻¹ = diagonal ![1 / (n + 2 * n), 1 / (1 + 2 * n)] := by
      refine inv_eq_right_inv (Matrix.ext fun p q => ?_)
      fin_cases p <;> fin_cases q <;> simp [Matrix.mul_apply, diagonal, h3, h4]
    rw [this, mulVec_diagonal]; simp; field_simp; ring
end Whole

/-! ### What living tells for nothing -/

section Free

/-- One act, one weight, `v a - a² / 2`: strays `x` cost `x` and tell `2 x`. The best single ask for `M` days costs a root. -/
def acts : Set (Matrix Unit Unit ℝ × ℝ) := strays (fun _ : Unit => (1 : Matrix Unit Unit ℝ)) 1

lemma acts_say {p : Matrix Unit Unit ℝ × ℝ} (hp : p ∈ acts) : 0 ≤ p.2 ∧ lies 1 1 p.1 = 1 / (1 + 2 * p.2) := by
  obtain ⟨X, hX, rfl⟩ := hp
  have x0 : 0 ≤ X () () := by simpa using hX.diag_nonneg (i := ())
  refine ⟨by simpa [trace] using x0, ?_⟩
  have : (1 + (2 : ℝ) • ∑ l : Unit, (1 : Matrix Unit Unit ℝ) * X * (1 : Matrix Unit Unit ℝ)ᵀ)⁻¹ = diagonal fun _ => 1 / (1 + 2 * X () ()) := by
    refine inv_eq_right_inv (Matrix.ext fun p q => ?_)
    have : 1 + 2 * X () () ≠ 0 := by positivity
    simp [Matrix.mul_apply, this]
  rw [lies, this]; simp [trace]

/-- **The agent of `lived` pays a root wherever the strays are priced so**, whatever living tells beside: its own ask for `M` days, if near the best (the slack at most a quarter of the root), costs at least a quarter of `√(2 M)`, less a half. -/
theorem pays_a_root {M η : ℝ} (hM : 0 < M) (hη : 4 * η ≤ √(2 * M)) {p : Matrix Unit Unit ℝ × ℝ} (hp : p ∈ acts) (near : p.2 + M * lies 1 1 p.1 ≤ least 1 1 acts M + η) : √(2 * M) / 4 - 1 / 2 ≤ p.2 := by
  obtain ⟨p0, pl⟩ := acts_say hp
  have r0 : 0 < √(2 * M) := Real.sqrt_pos.2 (by linarith)
  set r := √(2 * M) with hr
  have rr : r * r = 2 * M := Real.mul_self_sqrt (by linarith)
  by_contra hc
  push Not at hc
  have r2 : 2 < r := by linarith
  have up : least 1 1 acts M ≤ r - 1 / 2 := by
    have mem : ((2 : ℝ) • ∑ l : Unit, (1 : Matrix Unit Unit ℝ) * (((r - 1) / 2) • 1) * (1 : Matrix Unit Unit ℝ)ᵀ, ((1 : Matrix Unit Unit ℝ) * (((r - 1) / 2) • 1)).trace) ∈ acts := ⟨((r - 1) / 2) • 1, PosSemidef.one.smul (by linarith), rfl⟩
    have h := least_le (strays_priced (fun _ : Unit => (1 : Matrix Unit Unit ℝ)) .one) (D := 1) (L₀ := 1) .one .one hM.le mem
    have e := (acts_say mem).2
    refine h.trans (le_of_eq ?_)
    rw [e]
    have t : ((1 : Matrix Unit Unit ℝ) * (((r - 1) / 2) • 1)).trace = (r - 1) / 2 := by simp [trace]
    simp only [t]
    rw [show 1 + 2 * ((r - 1) / 2) = r by ring]
    field_simp; nlinarith
  rw [pl] at near
  set u := 1 + 2 * p.2 with hu
  have u0 : 0 < u := by linarith
  have h1 : (u - 1) / 2 + M / u ≤ r - 1 / 2 + η := by have := near.trans (add_le_add up le_rfl); rw [mul_one_div] at this; rw [show (u - 1) / 2 = p.2 by rw [hu]; ring]; exact this
  have h2 : u / 2 + M / u ≤ r + η := by linarith
  have h3 : u * u / 2 + M ≤ (r + η) * u := by
    have := mul_le_mul_of_nonneg_right h2 u0.le
    have e : (u / 2 + M / u) * u = u * u / 2 + M := by field_simp
    linarith
  have h4 : u < r / 2 := by linarith
  nlinarith [mul_pos u0 r0, mul_nonneg u0.le (sub_nonneg.2 hη)]

/-- **An agent that only lives by its mean loses a log there**, if each day tells `g` by itself (a pay that comes with key `√g` whatever one does): its doubt summed over the days. `beside` has no word on it. -/
theorem living_tells {g : ℝ} (hg : 0 < g) (N : ℕ) : ∑ n ∈ range (N + 1), 1 / (1 + n * g) ≤ 1 + (1 + Real.log N) / g := by
  induction N with
  | zero => simp; positivity
  | succ N ih =>
    rw [sum_range_succ]
    rcases Nat.eq_zero_or_pos N with rfl | hN
    · have : 1 / (1 + g) ≤ 1 / g := one_div_le_one_div_of_le hg (by linarith)
      simpa using this
    · have n0 : (0 : ℝ) < N := by exact_mod_cast hN
      have n1 : (0 : ℝ) < N + 1 := by positivity
      have l := Real.one_sub_inv_le_log_of_pos (div_pos n1 n0)
      rw [Real.log_div n1.ne' n0.ne', inv_div] at l
      have a : 1 - (N : ℝ) / (N + 1) = 1 / (N + 1) := by field_simp; ring
      have b : 1 / (1 + ((N + 1 : ℕ) : ℝ) * g) ≤ 1 / (N + 1) / g := by
        rw [div_div]; push_cast; exact one_div_le_one_div_of_le (by positivity) (by linarith)
      have c : 1 / ((N : ℝ) + 1) / g ≤ (Real.log (N + 1) - Real.log N) / g := by rw [← a]; gcongr
      push_cast at ih b ⊢
      have : (1 + Real.log (N + 1)) / g = (1 + Real.log N) / g + (Real.log (N + 1) - Real.log N) / g := by ring
      linarith
end Free

/-! ### Any day that tells at least the share can be read so -/

section Thin
variable {ρ : Type*} [Fintype ρ] [DecidableEq ρ]

/-- **Read down to the share.** Whatever a day's keys `Z`, if they tell at least `T` there is a reading of the answers that tells just `T`, with noise no larger. For ways that don't come in pairs. -/
theorem thin {Z : Matrix ρ ι ℝ} {T : Matrix ι ι ℝ} (hT : T.PosSemidef) (h : Under T (Zᵀ * Z)) : ∃ W : Matrix ι ρ ℝ, W * Z = T ∧ Under (W * Wᵀ) T := by
  obtain ⟨R, hR⟩ := HeldPrice.root hT
  obtain ⟨F, s, i, r⟩ := reach Z
  have sq0 : ∀ u : ι → ℝ, 0 ≤ u ⬝ᵥ u := fun u =>
    sum_nonneg fun i _ => mul_self_nonneg _
  have sq1 : ∀ u : ρ → ℝ, 0 ≤ u ⬝ᵥ u := fun u => sum_nonneg fun i _ => mul_self_nonneg _
  have fz : ∀ y, y ⬝ᵥ (Zᵀ * Z) *ᵥ y = (Z *ᵥ y) ⬝ᵥ (Z *ᵥ y) := fun y => by rw [← mulVec_mulVec, dotProduct_mulVec, vecMul_transpose]
  have le : ∀ y, (R *ᵥ y) ⬝ᵥ (R *ᵥ y) ≤ (Z *ᵥ y) ⬝ᵥ (Z *ᵥ y) := fun y => by have := h y; rwa [hR, HeldPrice.form_root, fz] at this
  have e : R * (F * Z) = R := by
    have : ∀ y, R *ᵥ ((F * Z) *ᵥ y - y) = 0 := fun y => by
      have z : Z *ᵥ ((F * Z) *ᵥ y - y) = 0 := by rw [mulVec_sub, mulVec_mulVec, ← Matrix.mul_assoc, r, sub_self]
      have := le ((F * Z) *ᵥ y - y)
      rw [z, dotProduct_zero] at this
      exact dotProduct_self_eq_zero.1 (le_antisymm this (sq0 _))
    refine Matrix.ext_of_mulVec_single fun j => ?_
    have := this (Pi.single j 1)
    rw [mulVec_sub, mulVec_mulVec] at this; exact sub_eq_zero.1 this
  have c : ∀ u, (R *ᵥ (F *ᵥ u)) ⬝ᵥ (R *ᵥ (F *ᵥ u)) ≤ u ⬝ᵥ u := fun u => by
    refine (le _).trans ?_
    rw [mulVec_mulVec]
    have a : ((Z * F) *ᵥ u) ⬝ᵥ ((Z * F) *ᵥ u) = u ⬝ᵥ (Z * F) *ᵥ u := by
      rw [dotProduct_mulVec, ← mulVec_transpose, s, mulVec_mulVec, i, dotProduct_comm]
    have b := sq1 ((Z * F) *ᵥ u - u)
    rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, a, dotProduct_comm ((Z * F) *ᵥ u) u] at b; linarith
  refine ⟨Rᵀ * (R * F), by rw [Matrix.mul_assoc, Matrix.mul_assoc, e, ← hR], fun y => ?_⟩
  set w := R *ᵥ y with hw
  set q := (R * F)ᵀ *ᵥ w with hq
  have a1 : y ⬝ᵥ (Rᵀ * (R * F) * (Rᵀ * (R * F))ᵀ) *ᵥ y = q ⬝ᵥ q := by
    have : (Rᵀ * (R * F))ᵀ *ᵥ y = q := by rw [transpose_mul, transpose_transpose, ← mulVec_mulVec]
    rw [← mulVec_mulVec, this, dotProduct_mulVec, ← mulVec_transpose, this]
  have a2 : y ⬝ᵥ T *ᵥ y = w ⬝ᵥ w := by rw [hR, HeldPrice.form_root]
  have a3 : q ⬝ᵥ q = w ⬝ᵥ (R * F) *ᵥ q := by rw [dotProduct_mulVec w, ← mulVec_transpose]
  have a4 := c q
  rw [mulVec_mulVec] at a4
  have a5 := sq0 (w - (R * F) *ᵥ q)
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, dotProduct_comm ((R * F) *ᵥ q) w, ← a3] at a5
  rw [a1, a2]; linarith
end Thin

end Checks
end WholeSum
end Bamdp

#print axioms Bamdp.WholeSum.Checks.pairs
#print axioms Bamdp.WholeSum.Checks.one_mean
#print axioms Bamdp.WholeSum.Checks.lies_mix
#print axioms Bamdp.WholeSum.Checks.held_less
#print axioms Bamdp.WholeSum.Checks.stage_says
#print axioms Bamdp.WholeSum.Checks.lived_by_one
#print axioms Bamdp.WholeSum.Checks.beside_by_one
#print axioms Bamdp.WholeSum.Checks.share_read
#print axioms Bamdp.WholeSum.Checks.same_store
#print axioms Bamdp.WholeSum.Checks.bias_more
#print axioms Bamdp.WholeSum.Checks.pays_a_root
#print axioms Bamdp.WholeSum.Checks.living_tells
#print axioms Bamdp.WholeSum.Checks.thin

