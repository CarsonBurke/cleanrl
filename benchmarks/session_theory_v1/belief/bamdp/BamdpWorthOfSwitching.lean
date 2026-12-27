import BamdpWorthOfLearning
import Mathlib.Data.Finset.Lattice.Fold

/-!
# What is learnt is worth the switch it allows

`BamdpWorthOfLearning` priced what an act teaches by a bend of the value in the weights. Where the best thing to do jumps, the value has a corner and no bend beside it, and that price is nought however near the corner is. Here is the price without any bend. The idea, and the body of `rare_flag`, are Astra's.

Let `j` run over what the agent might do from here on, each a whole course of behaviour, learning and all where `x` is the whole belief. Under a belief it brings the mean of what it brings in each body, so it is linear in the belief: `g j x`, `x` the belief. With a KDA memory, `x` can be the readout `m` for courses that don't lean on what they learn, or that are told in surprises (`BamdpInSurprises`): `g j m = c j + F j · m`, `F j` the sum of keys the course goes through. `V x` is the best of them. A look leaves `x` at `y o` with chance `p o`, and the mean of `y` is `x`.

* `switch`: the look is worth the mean of how much the best course after it beats the one that was best before, exactly.
* `switch_used`: where the look also changes what each course brings beside its line, as it lowers `P`, what the old course loses by that comes off. `switch`, `no_switch` and `some_switch` are for constants that stay, as in the whole belief, or where the old course is rest or heeds no news.
* `no_switch`: worth nought if the old course stays best whatever is seen, however much is learnt.
* `some_switch`: worth more than nought as soon as one thing that may be seen makes another course better.
* `all_there_is`: two values give every look at one belief the same worth only if they differ by something linear (and a constant). So this is all of `V` that looking hangs on, and no less will do for all looks.
* `rare_flag`: a look that tells more, by the spread of the belief it leaves, is worth nought, and one that tells less is worth `1/16`, in a body where the value is flat of bend at the belief held.

**Reading.** What has to be known of the value is not what the weights are worth, but by how much another course would beat the present one if the weights came out so. The bend `M` should be what this comes to where there are very many courses, each a little apart from the next.

## Limits

* The courses and what they bring are given. How one life learns the difference between two of them is open, and with nothing alike lived before no agent can: one act left, one act never tried that brings `1` or `-1`.
* The look is taken to change nothing but the belief. An act that also moves the body has that beside it.
* That a course that goes on learning is linear in the BELIEF holds; in the readout `m` alone it holds at one `P`, for courses told in surprises, and a look changes `P`: there use `switch_used`. A list of courses can then price a look below nought, which the true value can't.
* `all_there_is` lets beliefs be anywhere in a space without edges. Chances have edges: there it needs a belief inside them and looks that seldom tell much (Astra, by hand). And a body offers only some looks, for which less than all of `V` may do.
* That `M` is what this comes to with very many courses isn't proved.
-/

namespace BamdpWorthOfSwitching

open Finset

variable {E O J : Type*} [AddCommGroup E] [Module ℝ E] [Fintype O] [Fintype J] [Nonempty J]

/-- The best of the courses at belief `x`. -/
noncomputable def best (g : J → E → ℝ) (x : E) : ℝ := univ.sup' univ_nonempty fun j => g j x

/-- A look: chances `p`, beliefs `y` it leaves, with mean `x`. -/
structure Look (p : O → ℝ) (y : O → E) (x : E) : Prop where
  pos : ∀ o, 0 ≤ p o
  one : ∑ o, p o = 1
  mean : ∑ o, p o • y o = x

/-- What a look is worth to who has the value `V`. -/
def worth (V : E → ℝ) (p : O → ℝ) (y : O → E) (x : E) : ℝ := ∑ o, p o * V (y o) - V x

variable {p : O → ℝ} {y : O → E} {x : E}

/-- A course is worth the same in the mean after a look as before. -/
lemma stays (h : Look p y x) (c : ℝ) (F : E →ₗ[ℝ] ℝ) : ∑ o, p o * (c + F (y o)) = c + F x := by
  simp_rw [mul_add, sum_add_distrib, ← sum_mul, h.one, ← h.mean, map_sum, map_smul, smul_eq_mul,
    one_mul]

omit [AddCommGroup E] [Module ℝ E] in
lemma le_best (g : J → E → ℝ) (j : J) (x : E) : g j x ≤ best g x :=
  le_sup' (fun j => g j x) (mem_univ j)

/-- **A look is worth the mean of what switching brings.** -/
theorem switch (h : Look p y x) (c : J → ℝ) (F : J → E →ₗ[ℝ] ℝ) {j₀ : J}
    (h0 : best (fun j x => c j + F j x) x = c j₀ + F j₀ x) :
    worth (best fun j x => c j + F j x) p y x
      = ∑ o, p o * (best (fun j x => c j + F j x) (y o) - (c j₀ + F j₀ (y o))) := by
  simp_rw [mul_sub, sum_sub_distrib]
  rw [stays h, worth, h0]

/-- **Where the look changes the constants too**, from `c` to `c'`, it is charged for what the old course
loses by that. For courses told in surprises `c` is what heeding news gains, and a look uses some of it up. -/
theorem switch_used (h : Look p y x) (c c' : J → ℝ) (F : J → E →ₗ[ℝ] ℝ) {j₀ : J}
    (h0 : best (fun j x => c j + F j x) x = c j₀ + F j₀ x) :
    ∑ o, p o * best (fun j x => c' j + F j x) (y o) - best (fun j x => c j + F j x) x
      = ∑ o, p o * (best (fun j x => c' j + F j x) (y o) - (c' j₀ + F j₀ (y o)))
        - (c j₀ - c' j₀) := by
  simp_rw [mul_sub, sum_sub_distrib]
  rw [stays h, h0]
  ring

/-- **If the old course stays best whatever is seen, nothing learnt is worth anything.** -/
theorem no_switch (h : Look p y x) (c : J → ℝ) (F : J → E →ₗ[ℝ] ℝ) {j₀ : J}
    (h0 : best (fun j x => c j + F j x) x = c j₀ + F j₀ x)
    (hs : ∀ o, best (fun j x => c j + F j x) (y o) = c j₀ + F j₀ (y o)) :
    worth (best fun j x => c j + F j x) p y x = 0 := by
  rw [switch h c F h0]
  exact sum_eq_zero fun o _ => by rw [hs, sub_self, mul_zero]

/-- **If one thing that may be seen makes another course better, the look is worth something.** -/
theorem some_switch (h : Look p y x) (c : J → ℝ) (F : J → E →ₗ[ℝ] ℝ) {j₀ j : J}
    (h0 : best (fun j x => c j + F j x) x = c j₀ + F j₀ x) {o : O} (ho : 0 < p o)
    (hj : c j₀ + F j₀ (y o) < c j + F j (y o)) :
    0 < worth (best fun j x => c j + F j x) p y x := by
  rw [switch h c F h0]
  refine sum_pos' (fun o _ => mul_nonneg (h.pos o)
    (sub_nonneg.2 (le_best (fun j x => c j + F j x) j₀ (y o)))) ⟨o, mem_univ o, mul_pos ho ?_⟩
  exact sub_pos.2 (hj.trans_le (le_best (fun j x => c j + F j x) j (y o)))

/-- **Two values that give every look at one belief the same worth differ by something that keeps all
means.** Looks of three outcomes are enough to tell. -/
theorem all_there_is (V W : E → ℝ) (x : E)
    (same : ∀ (p : Fin 3 → ℝ) (y : Fin 3 → E), Look p y x → worth V p y x = worth W p y x)
    {a : ℝ} (a0 : 0 ≤ a) (a1 : a ≤ 1) (s t : E) :
    (V - W) (a • s + (1 - a) • t) = a * (V - W) s + (1 - a) * (V - W) t := by
  set q := a • s + (1 - a) • t with hq
  set z := (2 : ℝ) • x - q with hz
  have h1 := same ![1 / 2, 1 / 2, 0] ![q, z, 0]
    ⟨by intro o; fin_cases o <;> norm_num, by simp [Fin.sum_univ_three]; norm_num, by
      simp only [Fin.sum_univ_three, Matrix.cons_val]
      rw [hz]; module⟩
  have h2 := same ![a / 2, (1 - a) / 2, 1 / 2] ![s, t, z]
    ⟨by intro o; fin_cases o <;> simp <;> linarith, by simp [Fin.sum_univ_three]; ring, by
      simp only [Fin.sum_univ_three, Matrix.cons_val]
      rw [hz, hq]; module⟩
  simp only [worth, Fin.sum_univ_three, Matrix.cons_val] at h1 h2
  simp only [Pi.sub_apply]
  linarith

/-- To guess a hidden bit that is `1` with chance `b`. -/
noncomputable def guess (b : ℝ) : ℝ := max b (1 - b)

/-- **More told, worth nothing; less told, worth something.** The belief is `3/4`. One look leaves `1` or
`1/2`, alike in chance; the other `0` with chance `1/16` and else `4/5`. Between them: the spread of the
belief each leaves, what each is worth, and that the value has no bend near `3/4`. -/
theorem rare_flag :
    (1 / 2 * (1 - 3 / 4) ^ 2 + 1 / 2 * (1 / 2 - 3 / 4) ^ 2 : ℝ)
        > 1 / 16 * (0 - 3 / 4) ^ 2 + 15 / 16 * (4 / 5 - 3 / 4) ^ 2 ∧
      (1 / 2 * guess 1 + 1 / 2 * guess (1 / 2)) - guess (3 / 4) = 0 ∧
      (1 / 16 * guess 0 + 15 / 16 * guess (4 / 5)) - guess (3 / 4) = 1 / 16 ∧
      ∀ b : ℝ, 1 / 2 ≤ b → guess b = b := by
  refine ⟨by norm_num, by norm_num [guess], by norm_num [guess], fun b hb => ?_⟩
  exact max_eq_left (by linarith)

end BamdpWorthOfSwitching

#print axioms BamdpWorthOfSwitching.switch
#print axioms BamdpWorthOfSwitching.switch_used
#print axioms BamdpWorthOfSwitching.no_switch
#print axioms BamdpWorthOfSwitching.some_switch
#print axioms BamdpWorthOfSwitching.all_there_is
#print axioms BamdpWorthOfSwitching.rare_flag
