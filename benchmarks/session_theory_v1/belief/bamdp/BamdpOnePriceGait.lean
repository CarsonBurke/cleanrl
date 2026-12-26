import BamdpGait
import BamdpOnePrice

/-!
# The one price, for ways that keep moving

`gait_owes`: in the body of `BamdpGait` too, no agent gets below the equation of `BamdpOnePrice`, with the swing `s2` of the keys where the kicks were. `Λ` is what all acts lack in the mean over the prior, `I` any of the circles, `s` how much may be strayed in one act; with `s = #I / m` the factor is 3.5 and what is added at most 1 / 4, for every `s2 ≥ 0` and `N`. It is `BamdpGait.floor` put into `OnePrice.least` and nothing more.

One direction only: no agent is given here that comes near it for all `s2`. It is one equation for all of `I` together, not one for each circle, and `s2` is a bound on the swing, so where the body swings less the floor is too low.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp.Gait
open Ladder LossyMemory HeldPlan NearBest
variable {G U X H : Type*} [Fintype X] {m : ℕ} {Q : Map G U X} {φ α : G → U → Fin m × Bool → ℝ} {Y s2 : ℝ} {b : H → G} {nx : H → U → X × Bool → H} (hm : 0 < m) (K : Small φ Y)

/-- **No agent gets below the equation**, whether the body swings or not. -/
theorem gait_owes (hα : ∀ g u, α g u ⬝ᵥ α g u ≤ 1) (I : Finset (Fin m)) (hI : 0 < #I) (hs : ∀ g u, ∑ i ∈ I, on (φ g u - α g u) i ≤ s2) (h2 : 0 ≤ s2) (σ : ℕ → H → U) (N : ℕ) (h₀ : H) {s : ℝ} (hs0 : 0 < s) :
    OnePrice.owe (fun _ => 1) (fun _ => 1) (3 / 64 * (#I * Y) ^ 2) (fun _ => s2) s N (3 / 16 * #I * m * Y ^ 2) ≤
      (3 + #I / (2 * m * s)) * lacked hm K Q α b nx σ N h₀ + #I / (4 * m) := by
  have hY := K.pos
  have hm' : (0 : ℝ) < m := Nat.cast_pos.2 hm
  have hI' : (0 : ℝ) < #I := Nat.cast_pos.2 hI
  have h := floor hm K (Q := Q) (b := b) (nx := nx) hα I hI hs h2 σ N h₀
  have h1 := OnePrice.least (q := fun _ => 1) (w := fun _ => 1) (r := 3 / 64 * (#I * Y) ^ 2) (f := fun _ => s2) (s := s) (fun _ => zero_le_one) (fun _ => zero_le_one) (by positivity) (fun _ => h2) hs0 monotone_const (p := 1) (fun _ => le_rfl) (N := N)
    (P := 3 / 16 * #I * m * Y ^ 2) (a := 2) (κ := 1) (by positivity) (by norm_num) one_pos (lacked_nn hm K hα σ N h₀) (by
      rw [one_mul, OnePrice.run_sum]; refine le_trans (le_of_eq (sum_congr rfl fun J _ => ?_)) h
      rw [sum_const, card_range, nsmul_eq_mul, one_mul]; congr 1; ring)
  refine h1.trans (le_of_eq ?_)
  field_simp; ring
end Bamdp.Gait
#print axioms Bamdp.Gait.gait_owes
