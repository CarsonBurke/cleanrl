import Mathlib.Tactic
import Mathlib.LinearAlgebra.FiniteDimensional.Lemmas

/-!
# A greedy learner on a sure body loses in few episodes, if better is always near

A body without luck: act `x` at `s` pays `r s x` and lands at `f s x`. Each
episode the learner makes claims `C h s x` for `h` turns left and takes the act
claimed best. Three premises:

* `Consistent`: the claims' own inconsistency is a linear reading of features
  `φ h s x` in a space of dimension `d`, and it is nought on every lived row;
* `near`: whenever an episode shows no new direction of the features, either it
  was best, or some better way uses only directions already lived;
* the landing and pay are sure.

Then all but `d` episodes are best, however many are lived. Nothing is added
to the pay and nothing is tried on purpose. `near` is a premise on body and
features together, and is where a body that hides its better ways fails.
-/

open Submodule Module Finset
namespace NearbyBetter

variable {S X E : Type*} [AddCommGroup E] [Module ℝ E]
variable (f : S → X → S) (r : S → X → ℝ) (φ : ℕ → S → X → E)

/-- Pay really had over `h` turns by the way `π` (told the turns left). -/
def val (π : ℕ → S → X) : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => r s (π (h + 1) s) + val π h (f s (π (h + 1) s))

/-- Every row of the walk has its features in `W`. -/
def Within (W : Submodule ℝ E) (π : ℕ → S → X) : ℕ → S → Prop
  | 0, _ => True
  | h + 1, s => φ (h + 1) s (π (h + 1) s) ∈ W ∧ Within W π h (f s (π (h + 1) s))

/-- The claim at the act taken; nought with no turns left. -/
def top (C : ℕ → S → X → ℝ) (π : ℕ → S → X) : ℕ → S → ℝ
  | 0, _ => 0
  | h + 1, s => C (h + 1) s (π (h + 1) s)

/-- Inconsistency is one linear reading, nought on the lived directions. -/
def Consistent (W : Submodule ℝ E) (C : ℕ → S → X → ℝ) (π : ℕ → S → X) : Prop :=
  ∃ l : E →ₗ[ℝ] ℝ, (∀ e ∈ W, l e = 0) ∧
    ∀ h s x, C (h + 1) s x - (r s x + top C π h (f s x)) = l (φ (h + 1) s x)

lemma row {W : Submodule ℝ E} {C : ℕ → S → X → ℝ} {π : ℕ → S → X}
    (hc : Consistent f r φ W C π) {h : ℕ} {s : S} {x : X} (hx : φ (h + 1) s x ∈ W) :
    C (h + 1) s x = r s x + top C π h (f s x) := by
  obtain ⟨l, h0, hl⟩ := hc
  have := hl h s x
  rw [h0 _ hx] at this
  linarith

theorem own_kept {W : Submodule ℝ E} {C : ℕ → S → X → ℝ} {π : ℕ → S → X}
    (hc : Consistent f r φ W C π) :
    ∀ h s, Within f φ W π h s → val f r π h s = top C π h s := by
  intro h
  induction h with
  | zero => intro s _; rfl
  | succ h ih =>
    intro s hs
    rw [val, top, row f r φ hc hs.1, ih _ hs.2]

theorem other_not_underclaimed {W : Submodule ℝ E} {C : ℕ → S → X → ℝ} {π π' : ℕ → S → X}
    (hc : Consistent f r φ W C π) (hg : ∀ h s x, C h s x ≤ C h s (π h s)) :
    ∀ h s, Within f φ W π' h s → val f r π' h s ≤ top C π h s := by
  intro h
  induction h with
  | zero => intro s _; exact le_rfl
  | succ h ih =>
    intro s hs
    have h1 := ih _ hs.2
    have h2 := row f r φ hc hs.1
    have h3 := hg (h + 1) s (π' (h + 1) s)
    rw [val, top]
    linarith

/-- No lived direction left out: no way inside them is better. -/
theorem none_better {W : Submodule ℝ E} {C : ℕ → S → X → ℝ} {π π' : ℕ → S → X}
    (hc : Consistent f r φ W C π) (hg : ∀ h s x, C h s x ≤ C h s (π h s)) {H : ℕ} {s : S}
    (own : Within f φ W π H s) (other : Within f φ W π' H s) :
    val f r π' H s ≤ val f r π H s := by
  rw [own_kept f r φ hc H s own]
  exact other_not_underclaimed f r φ hc hg H s other

section life
variable [FiniteDimensional ℝ E] (W : ℕ → Submodule ℝ E) (π : ℕ → ℕ → S → X)
  (H : ℕ) (s : ℕ → S)
open Classical in
/-- Episodes that show a new direction are at most the dimension. -/
theorem few_new (mono : Monotone W) (lived : ∀ k, Within f φ (W (k + 1)) (π k) H (s k)) (K : ℕ) :
    ((range K).filter fun k => ¬ Within f φ (W k) (π k) H (s k)).card ≤ finrank ℝ E := by
  suffices h : ((range K).filter fun k => ¬ Within f φ (W k) (π k) H (s k)).card
      ≤ finrank ℝ (W K) from h.trans (finrank_le _)
  induction K with
  | zero => simp
  | succ K ih =>
    rw [range_add_one, filter_insert]
    split
    · rename_i hn
      rw [card_insert_of_notMem (by simp)]
      have hlt : W K < W (K + 1) :=
        lt_of_le_of_ne (mono K.le_succ) fun he => hn (he ▸ lived K)
      exact (Nat.succ_le_succ ih).trans (finrank_lt_finrank_of_lt hlt)
    · exact ih.trans (finrank_mono (mono K.le_succ))

open Classical in
/-- Total loss is at most the dimension times the most one episode can lose. -/
theorem loss_bounded (mono : Monotone W) (lived : ∀ k, Within f φ (W (k + 1)) (π k) H (s k))
    (C : ℕ → ℕ → S → X → ℝ) (hc : ∀ k, Consistent f r φ (W k) (C k) (π k))
    (hg : ∀ k h t x, C k h t x ≤ C k h t (π k h t))
    (best : S → ℝ) {R : ℝ} (hR : ∀ k, best (s k) - val f r (π k) H (s k) ≤ R) (hR0 : 0 ≤ R)
    (near : ∀ k, Within f φ (W k) (π k) H (s k) → val f r (π k) H (s k) < best (s k) →
      ∃ π', Within f φ (W k) π' H (s k) ∧ val f r (π k) H (s k) < val f r π' H (s k))
    (K : ℕ) :
    ∑ k ∈ range K, (best (s k) - val f r (π k) H (s k)) ≤ finrank ℝ E * R := by
  have each : ∀ k, best (s k) - val f r (π k) H (s k)
      ≤ if ¬ Within f φ (W k) (π k) H (s k) then R else 0 := by
    intro k
    split
    · exact hR k
    · rename_i hw
      have hw := not_not.1 hw
      by_contra hlt
      obtain ⟨π', h1, h2⟩ := near k hw (by linarith)
      exact absurd (none_better f r φ (hc k) (hg k) hw h1) (not_le.2 h2)
  calc _ ≤ ∑ k ∈ range K, if ¬ Within f φ (W k) (π k) H (s k) then R else 0 :=
        sum_le_sum fun k _ => each k
    _ = ((range K).filter fun k => ¬ Within f φ (W k) (π k) H (s k)).card * R := by
        rw [← sum_filter, sum_const, nsmul_eq_mul]
    _ ≤ _ := mul_le_mul_of_nonneg_right
        (by exact_mod_cast few_new f φ W π H s mono lived K) hR0
end life

/-- Why a fully linear law is too strong on a sure body: if every worth of the
landing is a linear reading of the features, rows that land apart have
independent features, so the dimension is at least the number of landings. -/
theorem linear_law_counts_landings {ι T : Type*} [DecidableEq T] (land : ι → T)
    (inj : Function.Injective land) (g : ι → E)
    (law : ∀ V : T → ℝ, ∃ l : E →ₗ[ℝ] ℝ, ∀ i, l (g i) = V (land i)) :
    LinearIndependent ℝ g := by
  classical
  rw [linearIndependent_iff']
  intro u a hu i hi
  obtain ⟨l, hl⟩ := law fun t => if t = land i then 1 else 0
  have := congrArg l hu
  simpa [map_sum, hl, inj.eq_iff, hi] using this

end NearbyBetter

#print axioms NearbyBetter.none_better
#print axioms NearbyBetter.few_new
#print axioms NearbyBetter.loss_bounded
#print axioms NearbyBetter.linear_law_counts_landings
