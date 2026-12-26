import BamdpSlowCritic

/-!
# A reading of `BamdpSlowCritic`

The theorems are true as written. What they ask is less, or other, than the words say.

**The falls are counted from more than the critic**: from `(1 + 2 / (m + 1)) W`, not from `W`. From `W` itself the fall while living by the mean may be nought or below, since `W` grows with `m`.

**A best way's fall is known without any critic** (`best_fall`): it lies between what that way loses now and three times that, in every body. So the falls hold nothing new but which way is a best one, and `Tells` comes to one share (`one_share`; `told_short` is the other way round): by each way TAKEN the exact critic falls by at least a share `s` of what is lost now. `K / θ` is `1 / s`, but for a factor 3.

**What the agent needs** is the numbers `v`, the pays by its own belief and one `θ`; for `θ` a lower bound will do (`lower_price`). The exact critic, `cert` and `d` aren't in the choice, only in what is asked of it.

**`near_by_life` by itself says little** (`any_meets`, `mean_meets`). With `F` free every agent meets it with no shortfall, and what is asked of `R` is then what was to be shown. With `F = (m + 1) cert`, which can be reckoned, who never asks meets it at every record. So the shortfalls along one's own life don't tell the two apart; the bound on `F` by what the best agent loses does, and that can't be read off a life.

**The factor `K / θ` is needed** (`factor_needed`): in a body with nothing to learn the loss is just that factor. The rest, `6 e² (log₂ N + 3)`, isn't shown to be.

**To count what is lost now at `1 / f` cures errors of the falls, not of the critic** (`no_cure`): a critic within `1` and `K` times the exact one at every record, and no price from `0` to `1` makes the agent ask.

Not here: a body where the falls are wrong at asks only; a rule for stay-or-go with a proof.
-/

set_option linter.unusedSectionVars false
open Finset Matrix MeasureTheory
open scoped ENNReal NNReal
namespace Bamdp
namespace SlowCritic
open Gaussian PricedEpisodes KeepLiving LeastPlan ByDone OneLine Lists OwnCritic
namespace Checks

section Falls
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {F : ℕ → H → ℝ≥0∞} {act : ℕ → H → U} {d : ℕ → H → ℝ≥0∞} {v : ℕ → H → U → ℝ≥0∞} {r θ θ' K s : ℝ≥0}

/-- What the fall is taken from, `(1 + 2 / (m + 1)) F`, is by any way no more than what it loses now, `F` after it, and two `cert`. -/
lemma level (hO : Own B M top F) (m h) (u : U) : (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h ≤ now B M top F m h u + 2 * cert B M top h := by
  have a1 : F m h ≤ now B M top F m h u := (hO m h).trans_le ((min_le_right _ _).trans (iInf_le _ u))
  have a2 : F m h ≤ (m + 1 : ℕ) * cert B M top h := (hO m h).trans_le (min_le_left _ _)
  have i0 : ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (m + 1 : ℕ) = 1 := ENNReal.inv_mul_cancel (by simp) (ENNReal.natCast_ne_top _)
  rw [add_mul, one_mul]
  refine add_le_add a1 ?_
  calc _ ≤ ((2 : ℝ≥0) : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * ((m + 1 : ℕ) * cert B M top h) := by gcongr
    _ = 2 * (((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (m + 1 : ℕ)) * cert B M top h := by push_cast; ring
    _ = _ := by rw [i0, mul_one]

/-- **By a best way the exact critic falls by what that way loses now, but for a factor 3.** So the falls hold nothing that the agent doesn't know, but which way is a best one. -/
theorem best_fall (hO : Own B M top F) {m h} {u : U} (hu : now B M top F m h u ≤ (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h) :
    lacks B M top h u + next B M (F (m + 1)) h u ≤ (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h ∧
    (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h ≤ 3 * lacks B M top h u + next B M (F (m + 1)) h u := by
  refine ⟨hu, (level hO m h u).trans ?_⟩
  calc _ ≤ now B M top F m h u + 2 * lacks B M top h u := by gcongr; exact iInf_le _ u
    _ = _ := by rw [now]; ring

open Classical in
/-- **All that `Tells` asks is one share**: that by each way the agent TAKES the exact critic falls by at least a share `s` of what is lost now, but for `d`. Then there are numbers `v` by which it picks, told with `θ = 1`, `K = 3 / s`. The other way round it is `told_short`, with `s = θ / K`. So it says that the ways taken pay for themselves, by the exact critic. -/
theorem one_share [Finite U] [Nonempty U] (hY : 0 < Y) (ht : Measurable top) (hO : Own B M top F) (s0 : 0 < s) (hS : Short B M top F 2 s d act) :
    ∃ v : ℕ → H → U → ℝ≥0∞, Picks B M top 1 v (fun _ _ => 0) act ∧ Tells B M top F 2 1 (3 / s) v (fun m h => 3 * (s : ℝ≥0∞)⁻¹ * d m h) act := by
  have s0' : (s : ℝ≥0∞) ≠ 0 := by exact_mod_cast s0.ne'
  refine ⟨fun m h u => if u = act m h then (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h else 3 * lacks B M top h (act m h) + next B M (F (m + 1)) h u, fun m h u => ?_, fun m h => ?_⟩
  · simp only [ENNReal.coe_one, one_mul, add_zero, ite_true]
    by_cases e : u = act m h
    · subst e; simp
    · rw [ite_eq_right e]
      calc _ ≤ lacks B M top h (act m h) + (now B M top F m h u + 2 * lacks B M top h (act m h)) := by gcongr; exact (level hO m h u).trans (by gcongr; exact iInf_le _ _)
        _ = _ := by rw [now]; ring
  · obtain ⟨u, hu⟩ := exists_eq_ciInf_of_finite (f := now B M top F m h)
    have hu' : now B M top F m h u ≤ (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h := by
      have := own_sound hY ht hO m h
      rw [ENNReal.coe_zero, zero_mul, add_zero] at this
      exact hu.trans_le this
    set A := (1 + (2 : ℝ≥0) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h
    refine ⟨3 * lacks B M top h (act m h) + A, u, hu', ?_, ?_⟩
    · simp only [ENNReal.coe_one, one_mul]
      refine le_trans ?_ le_self_add
      by_cases e : u = act m h
      · rw [ite_eq_left e, ← e]
        calc A + A ≤ A + (3 * lacks B M top h u + next B M (F (m + 1)) h u) := by gcongr; exact (best_fall hO hu').2
          _ = _ := by ring
      · rw [ite_eq_right e]; exact le_of_eq (by ring)
    · have h1 := hS m h
      simp only [ite_true]
      have e3 : ((3 / s : ℝ≥0) : ℝ≥0∞) = 3 * (s : ℝ≥0∞)⁻¹ := by rw [ENNReal.coe_div s0.ne', div_eq_mul_inv]; rfl
      have ss : (s : ℝ≥0∞)⁻¹ * s = 1 := ENNReal.inv_mul_cancel s0' ENNReal.coe_ne_top
      rw [e3]
      calc _ = A + 3 * (s : ℝ≥0∞)⁻¹ * (s * lacks B M top h (act m h) + next B M (F (m + 1)) h (act m h)) := by
            rw [mul_add, show 3 * (s : ℝ≥0∞)⁻¹ * (s * lacks B M top h (act m h)) = 3 * ((s : ℝ≥0∞)⁻¹ * s) * lacks B M top h (act m h) by ring, ss]; ring
        _ ≤ A + 3 * (s : ℝ≥0∞)⁻¹ * (A + d m h) := by gcongr
        _ = _ := by ring

/-- A price lower than right does too: what is told at no less than `θ` of the true fall is so at no less than `θ' ≤ θ`. So the agent needs a lower bound only, and pays `K / θ'`. -/
theorem lower_price (fF : ∀ m h, F m h ≠ ⊤) (le : θ' ≤ θ) (hT : Tells B M top F r θ K v d act) : Tells B M top F r θ' K v d act := fun m h => by
  obtain ⟨C, u, h1, h2, h3⟩ := hT m h
  refine ⟨C, u, h1, ?_, h3⟩
  have it := part_le m
  set A := (1 + r * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * F m h
  have At : A ≠ ⊤ := by have := fF m h; finiteness
  obtain ⟨x, rfl⟩ := exists_add_of_le le
  refine (ENNReal.add_le_add_iff_right (ENNReal.mul_ne_top (ENNReal.coe_ne_top (r := x)) At)).1 ?_
  have hn : next B M (F (m + 1)) h u ≤ A := le_add_self.trans h1
  push_cast at h2
  calc _ = v m h u + (θ' + x) * A := by ring
    _ ≤ C + (θ' + x) * next B M (F (m + 1)) h u + d m h := h2
    _ = C + θ' * next B M (F (m + 1)) h u + d m h + x * next B M (F (m + 1)) h u := by ring
    _ ≤ _ := by gcongr
end Falls

section Life
variable {k H U O : Type*} [Fintype k] [DecidableEq k] [MeasurableSpace H] [MeasurableSpace U] [Fintype O] {L : ℕ} {Y : ℝ}
variable {B : Body k U O L} {M : Mind k H Y} {top : (k → ℝ) → ℝ} {act : ℕ → H → U}

/-- **Every agent meets all of `near_by_life` but what is asked of `R`**, with no shortfall at all: for `F` take what it still loses in its own life of `N`. Then `F` says at the start and the doublings no more than a log times what the agent loses, and to bound that by `R` times the best is what was to be shown. So the condition on the shortfalls is worth as much as the bound on `F`. -/
theorem any_meets (ht : Measurable top) (ha : ∀ m, Measurable (act m)) {N : ℕ} (hN : 0 < N) (h : H) : ∃ (F d : ℕ → H → ℝ≥0∞), (∀ m, Measurable (F m)) ∧ (∀ m, Measurable (d m)) ∧ Short B M top F 0 1 d act ∧ owed B M act d N 0 h = 0 ∧
    heard B M act F (Nat.log 2 N + 1) h ≤ (Nat.log 2 N + 2 : ℕ) * lost B M top act N 0 h := by
  let F : ℕ → H → ℝ≥0∞ := fun m => lost B M top act (N - m) m
  let d : ℕ → H → ℝ≥0∞ := fun m h => if m < N then 0 else lacks B M top h (act m h)
  refine ⟨F, d, fun m => lost_meas ht ha _ _, fun m => ?_, fun m h => ?_, ?_, ?_⟩
  · by_cases hm : m < N
    · simp only [d, hm, ite_true]; exact measurable_const
    · simp only [d, hm, ite_false]; exact lacks_meas_by ht (ha m)
  · simp only [ENNReal.coe_one, one_mul, ENNReal.coe_zero, zero_mul, add_zero]
    by_cases hm : m < N
    · simp only [F, d, hm, ite_true, add_zero]
      rw [show N - m = (N - (m + 1)) + 1 by omega, lost]
    · simp only [F, d, hm, ite_false]
      rw [show N - (m + 1) = 0 by omega, show N - m = 0 by omega]
      have : next B M (lost B M top act 0 (m + 1)) h (act m h) = 0 := by
        have := next_mul B M (f := fun _ => 0) (c := 0) (by simp) h (act m h)
        simpa [lost] using this
      rw [this, add_zero]; exact le_add_self
  · have z : ∀ n m h, m + n ≤ N → owed B M act d n m h = 0 := fun n => by
      induction n with
      | zero => intro m h _; rfl
      | succ n ih =>
        intro m h hm
        have e : owed B M act d n (m + 1) = fun _ => 0 := funext fun h => ih (m + 1) h (by omega)
        have := next_mul B M (f := fun _ => 0) (c := 0) (by simp) h (act m h)
        rw [owed, e]; simp only [d, show m < N by omega, ite_true, zero_add]
        simpa using this
    exact z N 0 h (by omega)
  · have one : ∀ i ∈ range (Nat.log 2 N + 1), along B M act (F (2 ^ i)) (2 ^ i) 0 h ≤ lost B M top act N 0 h := fun i hi => by
      have : 2 ^ i ≤ N := (Nat.pow_le_pow_right two_pos (Nat.lt_succ_iff.1 (mem_range.1 hi))).trans (Nat.pow_log_le_self 2 hN.ne')
      have c := lost_cut (B := B) (M := M) ht ha (2 ^ i) (N - 2 ^ i) 0 h
      rw [Nat.add_sub_cancel' this, Nat.zero_add] at c
      rw [c]; exact le_add_self
    calc _ ≤ lost B M top act N 0 h + ∑ _i ∈ range (Nat.log 2 N + 1), lost B M top act N 0 h := add_le_add (le_of_eq rfl) (sum_le_sum one)
      _ = _ := by rw [sum_const, card_range, nsmul_eq_mul]; push_cast; ring

/-- **Who lives by the mean for ever meets it too**, in every body, by the critic `(m + 1) cert`, which it can reckon: no shortfall at any record. So what an agent can read off its own life doesn't tell one that never asks from a good one; `R` alone does. -/
theorem mean_meets (hY : 0 < Y) (ht : Measurable top) (ha : ∀ m h, lacks B M top h (act m h) = cert B M top h) : Short B M top (fun m h => (m + 1 : ℕ) * cert B M top h) 2 1 (fun _ _ => 0) act := fun m h => by
  have i0 : ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (m + 1 : ℕ) = 1 := ENNReal.inv_mul_cancel (by simp) (ENNReal.natCast_ne_top _)
  rw [ha, next_mul B M (ENNReal.natCast_ne_top _), ENNReal.coe_one, one_mul, add_zero]
  calc _ ≤ cert B M top h + (m + 1 + 1 : ℕ) * cert B M top h := by gcongr; exact cert_next hY ht h _
    _ = (m + 1 : ℕ) * cert B M top h + ((2 : ℝ≥0) : ℝ≥0∞) * 1 * cert B M top h := by push_cast; ring
    _ = (m + 1 : ℕ) * cert B M top h + ((2 : ℝ≥0) : ℝ≥0∞) * (((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (m + 1 : ℕ)) * cert B M top h := by rw [i0]
    _ = _ := by ring
end Life

/-! ### The factor `K / θ` is needed -/

section Idle
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y}

/-- Two ways that tell nothing. One pays nothing, the other costs `c`. -/
def idle (c : ℝ) : Body Unit Bool Unit 1 where
  p _ _ := 1
  key _ _ _ _ := 0
  fare u := if u then c else 0
  nn _ _ := zero_le_one
  one _ := by simp
  mp _ := measurable_const
  mkey _ _ := measurable_of_countable _
  mfare := measurable_of_countable _

lemma idle_lacks {c : ℝ} (h : H) (u : Bool) : lacks (idle c) M (fun _ => 1) h u = if u then ENNReal.ofReal (1 + c) else 1 := by
  have e : ∀ w, (1 : ℝ) - (idle c).pay w u = if u then 1 + c else 1 := fun w => by cases u <;> simp [Body.pay, Body.keys, idle, dotProduct]
  change ∫⁻ w, M.bel h w * ENNReal.ofReal (1 - (idle c).pay w u) = _
  simp only [e, bel_const]
  cases u <;> simp

lemma idle_cert {c : ℝ} (c0 : 0 ≤ c) (h : H) : cert (idle c) M (fun _ => 1) h = 1 := by
  refine le_antisymm ((iInf_le _ false).trans_eq (by rw [idle_lacks]; rfl)) (le_iInf fun u => ?_)
  rw [idle_lacks]; cases u
  · exact le_rfl
  · simp only [ite_true]; rw [← ENNReal.ofReal_one]; exact ENNReal.ofReal_le_ofReal (by linarith)

lemma idle_lost {c : ℝ} (hY : 0 < Y) (u : Bool) (n : ℕ) : ∀ m (h : H), lost (idle c) M (fun _ => 1) (fun _ _ => u) n m h = n * if u then ENNReal.ofReal (1 + c) else 1 := by
  induction n with
  | zero => intro m h; simp [lost]
  | succ n ih => intro m h; rw [lost, funext (ih (m + 1)), next_const _ M hY, idle_lacks]; push_cast; ring

/-- **The factor `K / θ` can't be done without**: for any `θ` and `K` with `θ ≤ K` there is a body, and told falls within these two of the exact ones, with nothing beyond them, by which the agent loses `K / θ` times what another does, for every `N`. -/
theorem factor_needed (hY : 0 < Y) (θ0 : 0 < θ) (le : θ ≤ K) : ∃ (c : ℝ) (W : ℕ → H → ℝ≥0∞) (v : ℕ → H → Bool → ℝ≥0∞), Own (idle c) M (fun _ => 1) W ∧
    Picks (idle c) M (fun _ => 1) θ v (fun _ _ => 0) (fun _ _ => true) ∧ Tells (idle c) M (fun _ => 1) W 2 θ K v (fun _ _ => 0) (fun _ _ => true) ∧
    ∀ N h, lost (idle c) M (fun _ => 1) (fun _ _ => true) N 0 h = (K / θ : ℝ≥0) * lost (idle c) M (fun _ => 1) (fun _ _ => false) N 0 h := by
  have θ' : (0 : ℝ) < θ := by exact_mod_cast θ0
  have q1 : (1 : ℝ) ≤ K / θ := by rw [le_div_iff₀ θ', one_mul]; exact_mod_cast le
  have c0 : (0 : ℝ) ≤ (K / θ : ℝ) - 1 := by linarith
  have ec : ENNReal.ofReal (1 + ((K / θ : ℝ) - 1)) = ((K / θ : ℝ≥0) : ℝ≥0∞) := by
    rw [show (1 : ℝ) + (K / θ - 1) = ((K / θ : ℝ≥0) : ℝ) by push_cast; ring, ENNReal.ofReal_coe_nnreal]
  have tk : (θ : ℝ≥0∞) * ((K / θ : ℝ≥0) : ℝ≥0∞) = K := by rw [← ENNReal.coe_mul, mul_div_cancel₀ _ θ0.ne']
  have le' : (θ : ℝ≥0∞) ≤ K := by exact_mod_cast le
  have lev : ∀ m : ℕ, (1 + ((2 : ℝ≥0) : ℝ≥0∞) * ((m + 1 : ℕ) : ℝ≥0∞)⁻¹) * ((m + 1 : ℕ) : ℝ≥0∞) = (m + 1 + 1 : ℕ) + 1 := fun m => by
    have i0 : ((m + 1 : ℕ) : ℝ≥0∞)⁻¹ * (m + 1 : ℕ) = 1 := ENNReal.inv_mul_cancel (by simp) (ENNReal.natCast_ne_top _)
    rw [add_mul, mul_assoc, i0]; push_cast; ring
  refine ⟨(K / θ : ℝ) - 1, fun m _ => (m + 1 : ℕ), fun _ _ u => if u then 0 else K - θ, fun m h => ?_, fun m h u => ?_, fun m h => ?_, fun N h => ?_⟩
  · rw [idle_cert c0, mul_one]
    refine (min_eq_left (le_iInf fun u => ?_)).symm
    rw [now, next_const _ M hY]
    exact (by exact_mod_cast Nat.le_succ _ : ((m + 1 : ℕ) : ℝ≥0∞) ≤ (m + 1 + 1 : ℕ)).trans le_add_self
  · rw [idle_lacks, idle_lacks, ec]
    cases u
    · simp only [ite_true, Bool.false_eq_true, ite_false, tk, add_zero, mul_one]
      rw [add_tsub_cancel_of_le le']
    · simp
  · refine ⟨K, false, ?_, ?_, ?_⟩
    · rw [now, next_const _ M hY, idle_lacks, lev]; simp only [Bool.false_eq_true, ite_false]; exact le_of_eq (add_comm _ _)
    · rw [next_const _ M hY, lev]; simp only [Bool.false_eq_true, ite_false, add_zero]
      calc _ = (K - θ + θ) + θ * ((m + 1 + 1 : ℕ) : ℝ≥0∞) := by ring
        _ = _ := by rw [tsub_add_cancel_of_le le']
        _ ≤ _ := le_rfl
    · rw [next_const _ M hY, lev]; simp only [ite_true, add_zero, zero_add]; exact le_of_eq (by ring)
  · rw [idle_lost hY, idle_lost hY, ec]; simp only [ite_true, Bool.false_eq_true, ite_false, mul_one]; exact mul_comm _ _
end Idle

/-! ### A lower price doesn't cure an error of the critic itself -/

section Cure
variable {H : Type*} [MeasurableSpace H] {Y : ℝ} {M : Mind Unit H Y} {act : ℕ → H → Bool} {z : ℝ} {K θ : ℝ≥0} {W : ℕ → H → ℝ≥0∞}

/-- It never goes, whatever share of its price it counts what is lost now at. -/
lemma still_stays (hY : 0 < Y) (hz : 0 ≤ z) (hO : Own dare M better W) (hW : ∀ m, Measurable (W m)) (later : ∀ m h a, next dare M (W m) h a ≤ W m h) (grows : ∀ m h, W (m + 1) h ≤ W m h + cert dare M better h) (t1 : θ ≤ 1)
    (hf : Picks dare M better θ (fun m h u => next dare M (fun h => gloom M z K h * W (m + 1) h) h u) (fun _ _ => 0) act) (m : ℕ) (h : H) (f : Far M z h) (hK : 2 * slight z + ENNReal.ofReal z + ENNReal.ofReal Y + next dare M (cert dare M better) h true < K * next dare M (cert dare M better) h true) (K1 : 1 ≤ K) : act m h = false := by
  by_contra g
  rw [Bool.not_eq_false] at g
  have h0 := hf m h false
  rw [g, add_zero] at h0
  set G := next dare M (W (m + 1)) h true with hG
  set g0 := next dare M (cert dare M better) h true with hg0
  have ct : slight z ≠ ⊤ := ne_top_of_le_ne_top ENNReal.ofReal_ne_top (slight_le f)
  have Gt : G ≠ ⊤ := by
    refine ne_top_of_le_ne_top (b := (m + 1 + 1 : ℕ) * cert dare M better h) (ENNReal.mul_ne_top (ENNReal.natCast_ne_top _) (by rw [far_cert hY hz f]; exact ct)) ?_
    exact (later _ _ _).trans ((hO _ _).trans_le (min_le_left _ _))
  have cW : ∀ m h, cert dare M better h ≤ W m h := fun m h => by
    rw [hO m h]
    exact le_min (le_mul_of_one_le_left' (by exact_mod_cast Nat.succ_le_succ (Nat.zero_le m))) (le_iInf fun u => (iInf_le _ u).trans le_self_add)
  have gG : g0 ≤ G := next_mono dare M (cW _) h true
  have h2 : W (m + 1) h ≤ slight z + ENNReal.ofReal z + (G + ENNReal.ofReal Y) := by
    refine ((hO _ _).trans_le (min_le_right _ _)).trans ((iInf_le _ true).trans ?_)
    rw [now, far_go hY hz f]
    refine add_le_add le_rfl ((next_mono dare M (grows (m + 1)) h true).trans ?_)
    rw [next_add dare M (hW _)]
    refine add_le_add le_rfl ((next_goes dare M (g := fun _ => ENNReal.ofReal Y) fun o h' g => ?_).trans (next_const dare M hY _ _ _).le)
    cases o; exact went_cert hY g
  have h3 : K * G ≤ next dare M (fun h => gloom M z K h * W (m + 1) h) h true := by
    rw [hG, ← next_mul dare M ENNReal.coe_ne_top]
    refine next_goes dare M fun o h' g => ?_
    cases o; rw [gloom_not (gone hY f g)]
  have h4 : next dare M (fun h => gloom M z K h * W (m + 1) h) h false ≤ W (m + 1) h := by
    refine (next_goes dare M (g := W (m + 1)) fun o h' g => ?_).trans (later _ _ _)
    obtain ⟨y, rfl⟩ : ∃ y, h' = M.nx h (dare.key 0 false ()) y := by obtain ⟨y, e⟩ := g; exact ⟨y, by cases o; exact e⟩
    rw [gloom_far (far_same f (stay M h y)), ENNReal.coe_one, one_mul]
  have h6 : K * G ≤ (2 * slight z + ENNReal.ofReal z + ENNReal.ofReal Y) + G := by
    calc _ ≤ θ * lacks dare M better h true + next dare M (fun h => gloom M z K h * W (m + 1) h) h true := h3.trans le_add_self
      _ ≤ θ * lacks dare M better h false + next dare M (fun h => gloom M z K h * W (m + 1) h) h false := h0
      _ ≤ 1 * slight z + (slight z + ENNReal.ofReal z + (G + ENNReal.ofReal Y)) := by rw [far_stay f]; gcongr; exacts [by exact_mod_cast t1, h4.trans h2]
      _ = _ := by ring
  obtain ⟨k, hk⟩ : ∃ k : ℝ≥0, K = k + 1 := ⟨K - 1, (tsub_add_cancel_of_le K1).symm⟩
  rw [hk] at h6 hK
  push_cast at h6 hK
  rw [add_mul, one_mul] at h6 hK
  have h7 := (ENNReal.add_le_add_iff_right Gt).1 h6
  have h8 := (ENNReal.add_lt_add_iff_right (ne_top_of_le_ne_top Gt gG)).1 hK
  exact absurd (h7.trans_lt h8) (not_lt.2 (by gcongr))

/-- **An error of the critic within a factor isn't cured by any price.** In one `dare` a critic that is nowhere below the exact one and nowhere above `K` times it: whatever share `θ ≤ 1` of its price the agent counts what is lost now at, `1 / K` as well, it stays for ever, and loses in the end more than any power of the log times what another does. The cure is for errors of the FALLS within a factor. -/
theorem no_cure (hY : 0 < Y) (Y1 : Y ≤ 1) : ∃ (K : ℝ≥0) (κ : ({P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ)) → ℝ≥0) (W : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → ℝ≥0∞), 1 ≤ K ∧ (∀ h, 1 ≤ κ h ∧ κ h ≤ K) ∧ Own dare (plain hY) better W ∧ (∃ h, Far (plain hY) 2 h) ∧
    ∀ θ : ℝ≥0, θ ≤ 1 → ∀ act, (∀ m, Measurable (act m)) → Picks dare (plain hY) better θ (fun m h u => next dare (plain hY) (fun h => κ h * W (m + 1) h) h u) (fun _ _ => 0) act → ∀ h, Far (plain hY) 2 h → ∀ X : ℝ, 0 ≤ X → ∀ p : ℕ,
      ∃ (N : ℕ) (σ' : ℕ → {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) → Bool), 0 < N ∧ (∀ n, Measurable (σ' n)) ∧
        ENNReal.ofReal (X * (1 + Real.log N) ^ p) * ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better σ' N w h < ∫⁻ w, (plain hY).bel h w * dare.lose (plain hY) better (run act N) N w h := by
  have z0 : (0 : ℝ) ≤ 2 := by norm_num
  obtain ⟨W, hO, hW, later, grows, -⟩ := least_own (B := dare) (M := plain hY) hY better_meas
  let h₀ : {P : Matrix Unit Unit ℝ // P.PosDef} × (Unit → ℝ) := (⟨1, PosDef.one⟩, fun _ => -2)
  have f₀ : Far (plain hY) 2 h₀ := ⟨rfl, rfl⟩
  have g0 : 0 < next dare (plain hY) (cert dare (plain hY) better) h₀ true := next_pos hY (cert_meas_of better_meas) (cert_pos hY) h₀ true
  have ct : slight 2 ≠ ⊤ := ne_top_of_le_ne_top ENNReal.ofReal_ne_top (slight_le f₀)
  have gt : next dare (plain hY) (cert dare (plain hY) better) h₀ true ≠ ⊤ := ne_top_of_le_ne_top (by rw [far_cert hY z0 f₀]; exact ct) (cert_next hY better_meas h₀ true)
  obtain ⟨n, hn⟩ := ENNReal.exists_nat_mul_gt g0.ne' (ENNReal.add_ne_top.2 ⟨ENNReal.add_ne_top.2 ⟨ENNReal.add_ne_top.2 ⟨ENNReal.mul_ne_top (by norm_num : (2 : ℝ≥0∞) ≠ ⊤) ct, ENNReal.ofReal_ne_top (r := 2)⟩, ENNReal.ofReal_ne_top (r := Y)⟩, gt⟩)
  have n1 : 1 ≤ n := by
    rcases Nat.eq_zero_or_pos n with rfl | k
    · simp at hn
    · exact k
  have K1 : (1 : ℝ≥0) ≤ (n : ℝ≥0) := by exact_mod_cast n1
  refine ⟨n, gloom (plain hY) 2 n, W, K1, fun h => ⟨gloom_one K1 h, gloom_le K1 h⟩, hO, ⟨h₀, f₀⟩, fun θ t1 act ha hf h f X hX p => ?_⟩
  refine stays_lose hY Y1 (by norm_num) ha (fun m h f => still_stays hY z0 hO hW later grows t1 hf m h f ?_ K1) f hX p
  have e : next dare (plain hY) (cert dare (plain hY) better) h true = next dare (plain hY) (cert dare (plain hY) better) h₀ true := next_flat dare (plain hY) cert_flat true h h₀ ⟨f.1.trans f₀.1.symm, f.2.trans f₀.2.symm⟩
  rw [e]; simpa using hn
end Cure


end Checks
end SlowCritic
end Bamdp

#print axioms Bamdp.SlowCritic.Checks.best_fall
#print axioms Bamdp.SlowCritic.Checks.one_share
#print axioms Bamdp.SlowCritic.Checks.lower_price
#print axioms Bamdp.SlowCritic.Checks.any_meets
#print axioms Bamdp.SlowCritic.Checks.mean_meets
#print axioms Bamdp.SlowCritic.Checks.factor_needed
#print axioms Bamdp.SlowCritic.Checks.no_cure

