import Mathlib.Algebra.BigOperators.Field
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.FieldSimp

/-! A belief kept as a list of whole readings may throw readings away for good. `w θ h` is the joint chance of reading
`θ` and whole record `h` (acts may depend on the record in any way). At row `t` only `pre t h` has been seen, and the
readings `D t (pre t h)` are dropped. If along every record the dropped belief adds up to at most `ε`, the true reading
is ever dropped with chance at most `ε` under the prior, and at most `ε / π θ` when `θ` is the truth. -/

namespace PruneBudget
open Finset

variable {Θ H : Type*} [Fintype Θ] [Fintype H] [DecidableEq Θ] {T : ℕ} {U : Fin T → Type*}
  [∀ t, Fintype (U t)] [∀ t, DecidableEq (U t)]

/-- joint chance of a reading and what has been seen by row `t` -/
def seen (w : Θ → H → ℝ) (pre : ∀ t, H → U t) (t : Fin T) (θ : Θ) (u : U t) : ℝ :=
  ∑ h ∈ univ.filter (fun h => pre t h = u), w θ h

/-- belief dropped at row `t` -/
noncomputable def dropped (w : Θ → H → ℝ) (pre : ∀ t, H → U t) (D : ∀ t, U t → Finset Θ) (t : Fin T) (u : U t) : ℝ :=
  (∑ θ ∈ D t u, seen w pre t θ u) / ∑ θ, seen w pre t θ u

/-- the chance that the truth is dropped at row `t` is the mean belief dropped there -/
theorem chance_row (w : Θ → H → ℝ) (hw : ∀ θ h, 0 ≤ w θ h) (pre : ∀ t, H → U t) (D : ∀ t, U t → Finset Θ) (t : Fin T) :
    ∑ h, ∑ θ, (if θ ∈ D t (pre t h) then w θ h else 0) = ∑ h, (∑ θ, w θ h) * dropped w pre D t (pre t h) := by
  classical
  rw [← sum_fiberwise univ (pre t) (fun h => ∑ θ, (if θ ∈ D t (pre t h) then w θ h else 0)),
    ← sum_fiberwise univ (pre t) (fun h => (∑ θ, w θ h) * dropped w pre D t (pre t h))]
  refine sum_congr rfl fun u _ => ?_
  have e1 : ∑ h ∈ univ.filter (fun h => pre t h = u), ∑ θ, (if θ ∈ D t (pre t h) then w θ h else 0)
      = ∑ θ ∈ D t u, seen w pre t θ u := by
    have : ∀ h ∈ univ.filter (fun h => pre t h = u), ∑ θ, (if θ ∈ D t (pre t h) then w θ h else 0)
        = ∑ θ ∈ D t u, w θ h := by
      intro h hh; rw [(mem_filter.mp hh).2, sum_ite_mem, univ_inter]
    rw [sum_congr rfl this, sum_comm]; rfl
  have e2 : ∑ h ∈ univ.filter (fun h => pre t h = u), (∑ θ, w θ h) * dropped w pre D t (pre t h)
      = (∑ θ, seen w pre t θ u) * dropped w pre D t u := by
    have : ∀ h ∈ univ.filter (fun h => pre t h = u), (∑ θ, w θ h) * dropped w pre D t (pre t h)
        = (∑ θ, w θ h) * dropped w pre D t u := by
      intro h hh; rw [(mem_filter.mp hh).2]
    rw [sum_congr rfl this, ← sum_mul, sum_comm]; rfl
  rw [e1, e2]
  have nn : ∀ θ, 0 ≤ seen w pre t θ u := fun θ => sum_nonneg fun h _ => hw θ h
  by_cases z : ∑ θ, seen w pre t θ u = 0
  · have : ∀ θ, seen w pre t θ u = 0 := fun θ => (sum_eq_zero_iff_of_nonneg fun θ _ => nn θ).mp z θ (mem_univ θ)
    simp [this]
  · unfold dropped; field_simp

/-- total dropped belief at most `ε` on every record: the truth is ever dropped with chance at most `ε` -/
theorem chance_ever (w : Θ → H → ℝ) (hw : ∀ θ h, 0 ≤ w θ h) (one : ∑ h, ∑ θ, w θ h = 1) (pre : ∀ t, H → U t)
    (D : ∀ t, U t → Finset Θ) (ε : ℝ) (hε : ∀ h, ∑ t, dropped w pre D t (pre t h) ≤ ε) :
    ∑ h, ∑ θ, (if ∃ t, θ ∈ D t (pre t h) then w θ h else 0) ≤ ε := by
  classical
  calc ∑ h, ∑ θ, (if ∃ t, θ ∈ D t (pre t h) then w θ h else 0)
      ≤ ∑ h, ∑ θ, ∑ t, (if θ ∈ D t (pre t h) then w θ h else 0) := by
        refine sum_le_sum fun h _ => sum_le_sum fun θ _ => ?_
        have nn : ∀ t ∈ (univ : Finset (Fin T)), 0 ≤ (if θ ∈ D t (pre t h) then w θ h else 0) := by
          intro t _; split_ifs; exacts [hw θ h, le_rfl]
        split_ifs with c
        · obtain ⟨t, ht⟩ := c
          have := single_le_sum nn (mem_univ t); simpa [ht] using this
        · exact sum_nonneg nn
    _ = ∑ t, ∑ h, ∑ θ, (if θ ∈ D t (pre t h) then w θ h else 0) := by
        rw [sum_comm (s := (univ : Finset (Fin T)))]; refine sum_congr rfl fun h _ => ?_; rw [sum_comm (s := (univ : Finset Θ))]
    _ = ∑ h, (∑ θ, w θ h) * ∑ t, dropped w pre D t (pre t h) := by
        simp_rw [chance_row w hw pre D, mul_sum]; rw [sum_comm]
    _ ≤ ∑ h, (∑ θ, w θ h) * ε := sum_le_sum fun h _ => mul_le_mul_of_nonneg_left (hε h) (sum_nonneg fun θ _ => hw θ h)
    _ = ε := by rw [← sum_mul, one, one_mul]

/-- the same for one given truth `θ` of prior weight `π = ∑ h, w θ h` -/
theorem chance_given (w : Θ → H → ℝ) (hw : ∀ θ h, 0 ≤ w θ h) (one : ∑ h, ∑ θ, w θ h = 1) (pre : ∀ t, H → U t)
    (D : ∀ t, U t → Finset Θ) (ε : ℝ) (hε : ∀ h, ∑ t, dropped w pre D t (pre t h) ≤ ε) (θ : Θ) (hπ : 0 < ∑ h, w θ h) :
    (∑ h, (if ∃ t, θ ∈ D t (pre t h) then w θ h else 0)) / ∑ h, w θ h ≤ ε / ∑ h, w θ h := by
  classical
  refine div_le_div_of_nonneg_right (le_trans ?_ (chance_ever w hw one pre D ε hε)) hπ.le
  refine sum_le_sum fun h _ => ?_
  refine single_le_sum (f := fun θ => if ∃ t, θ ∈ D t (pre t h) then w θ h else 0) (fun θ _ => ?_) (mem_univ θ)
  show (0 : ℝ) ≤ if ∃ t, θ ∈ D t (pre t h) then w θ h else 0
  split_ifs; exacts [hw θ h, le_rfl]

/-- pricing a dropped set by its share of what is still kept never undercharges -/
theorem price_kept (d kept all : ℝ) (hd : 0 ≤ d) (hk : 0 < kept) (h : kept ≤ all) : d / all ≤ d / kept :=
  div_le_div_of_nonneg_left hd hk h

end PruneBudget
