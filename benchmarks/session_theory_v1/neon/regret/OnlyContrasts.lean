import SelfBootstrapRegret

/-!
# Only differences between ways of acting give learning its worth

Add to every act's pay a level `h ω` that depends on the unknown world but not on the act.  What is seen stays the same.
Then `G`, the worth of going on learning, does not change at all (`levelled_G`), however unsure the level and however much
an act tells of it.  So how new an act is, how far it narrows what is known of *pay*, is not the thing to read:
only how far it narrows the *contrasts* between ways of acting can matter.

This is what separates Astra's two problems, alike in every mean, variance and squared covariance of the pays: in one the
reading tells `A - B`, in the other only what `A` and `B` share.

Taken for granted: the level is the same for every act open, and pay itself is seen only through the observation.
In a body, a level shared at one place need not be shared by the ways of acting that lead elsewhere.
-/

open scoped BigOperators
open Finset

set_option linter.unusedSectionVars false

namespace SelfBootstrapRegret
namespace EpisodicBayesModel

variable {Ω X O : Type*}
  [Fintype Ω] [Fintype X] [Fintype O]
  [Nonempty Ω] [Nonempty X] [Nonempty O]
  [DecidableEq Ω] [DecidableEq X] [DecidableEq O]

variable (M : EpisodicBayesModel Ω X O)

/-- The same problem with a level added that the world sets and no act changes. -/
def levelled (h : Ω → ℝ) : EpisodicBayesModel Ω X O where
  pay ω x := M.pay ω x + h ω
  lik := M.lik
  lik_nonneg := M.lik_nonneg
  lik_sum := M.lik_sum

/-- Mean of the level under a belief. -/
def level (h : Ω → ℝ) (b : Belief Ω) : ℝ := ∑ ω, b.p ω * h ω

lemma levelled_meanPay (h : Ω → ℝ) (b : Belief Ω) (x : X) :
    (M.levelled h).meanPay b x = M.meanPay b x + level h b := by
  simp only [meanPay, levelled, level, mul_add, sum_add_distrib]

lemma levelled_obsProb (h : Ω → ℝ) (b : Belief Ω) (x : X) (o : O) :
    (M.levelled h).obsProb b x o = M.obsProb b x o := rfl

lemma levelled_post (h : Ω → ℝ) (b : Belief Ω) (x : X) (o : O) :
    (M.levelled h).post b x o = M.post b x o := rfl

lemma sup'_add_const (f : X → ℝ) (c : ℝ) :
    univ.sup' univ_nonempty (fun x => f x + c) = univ.sup' univ_nonempty f + c := by
  apply le_antisymm
  · exact sup'_le _ _ fun x hx => by linarith [le_sup' f hx]
  · obtain ⟨x, hx, he⟩ := exists_mem_eq_sup' univ_nonempty f
    rw [he]
    exact le_sup' (fun x => f x + c) hx

lemma levelled_greedyPay (h : Ω → ℝ) (b : Belief Ω) :
    (M.levelled h).greedyPay b = M.greedyPay b + level h b := by
  simp only [greedyPay, levelled_meanPay]
  exact sup'_add_const _ _

/-- What is believed of the level is, in the mean, left where it was by any act. -/
lemma level_martingale (h : Ω → ℝ) (b : Belief Ω) (x : X) :
    ∑ o, M.obsProb b x o * level h (M.post b x o) = level h b := by
  have h1 := (M.levelled h).posterior_martingale_pay b x x
  simp only [levelled_obsProb, levelled_post, levelled_meanPay, mul_add, sum_add_distrib] at h1
  have h2 := M.posterior_martingale_pay b x x
  linarith

theorem levelled_W (h : Ω → ℝ) : ∀ (L : ℕ) (b : Belief Ω),
    (M.levelled h).W L b = M.W L b + L * level h b
  | 0, b => by simp [W]
  | L + 1, b => by
      simp only [W]
      rw [← sup'_add_const]
      congr 1
      funext x
      simp only [levelled_obsProb, levelled_post, levelled_meanPay, levelled_W h L, mul_add, sum_add_distrib]
      have hm := M.level_martingale h b x
      have : ∑ o, M.obsProb b x o * ((L : ℝ) * level h (M.post b x o)) = L * level h b := by
        rw [← hm, mul_sum]
        exact sum_congr rfl fun o _ => by ring
      rw [this]
      push_cast
      ring

/-- **A level shared by all acts, however unknown, adds nothing to the worth of learning.** -/
theorem levelled_G (h : Ω → ℝ) (L : ℕ) (b : Belief Ω) : (M.levelled h).G L b = M.G L b := by
  simp only [G, levelled_W, levelled_greedyPay]
  ring

/-- So pay may be read against any one act of reference, in every world: only contrasts count. -/
theorem G_of_contrasts (x₀ : X) (L : ℕ) (b : Belief Ω) :
    (M.levelled fun ω => -M.pay ω x₀).G L b = M.G L b := M.levelled_G _ L b

end EpisodicBayesModel
end SelfBootstrapRegret
