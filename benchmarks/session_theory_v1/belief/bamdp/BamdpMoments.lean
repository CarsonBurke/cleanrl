import BamdpReading

/-!
# What one life can teach about finding out

One life is one path, and no latent of it need come twice. When can it learn from itself at which moments it pays to try something out? Moment `j` is of kind `k j`; kinds are what trying depends on. `g` is lost at a moment if one doesn't try and it would pay, `c` if one tries in vain.

**At least.**
* `blind`: each kind is met blind once. In the mean over a prior with chances `p`, whatever the learner, its latent and its objective, it loses at least `min (p g) ((1 - p) c)` for every kind that it meets.
* `nothing_back`: if all moments are of different kinds, no learner does better in the mean than choices fixed before the life by the prior. What it does well there was built in.
* `never_tried`: if only trying shows what a kind is, a learner that doesn't try kind `κ` where it is no good doesn't try it where it is good, however often it comes back. The first try can't come out of the life; it has to be there before, as chance in the acts or as a high claim.

**Enough.**
* `once_each`: one try for each kind, then going by it, loses at most `c` a kind, in every world.
* `moments`: with noise, and latents that are only alike. *Likeness* is that the mean pay of a conduct at a moment is one linear function, up to `ζ`, of features of latent and conduct, all life long. Then the loss over `E` moments grows like `Γ √E`, `Γ` about `p log E`, `p` the directions in which the conducts lived differ. No latent has to be met twice.

So what counts is neither the length of the life nor the number of states, but how many *different questions of whether to try* it holds. A latent under which all moments of not knowing look alike makes them one.

What it does not say.
* A moment is a stretch with its own pay, and what a conduct does to later stretches isn't counted. Finding out that pays only later than that isn't covered by `moments`.
* The learner of `moments` adds widths to its claims. In the mean over a prior the Bayes optimum of `BamdpLatent`, which has no such part, does no worse than this or any other rule (`pay_le_best`). Whether gradient steps on the one objective find it is not shown.
* `blind` is for kinds that are independent under the prior. A prior that ties them makes them fewer.
* Moments that show only by chance or with noise need more tries each: `BamdpTrips.price`; and about `1 / gap²` of them (known, not shown here).
* Not new: contextual bandits with linear pay, lower bounds by worlds that differ where one hasn't looked.
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace Moments
open Finset

/-! ### How few moments can do -/

section Blind
variable {K : Type*} [Fintype K] [DecidableEq K]

/-- What is lost at a moment: `c` if one tries and it is no good, `g` if one doesn't and it is. -/
def lost (g c : ℝ) (try' good : Bool) : ℝ := if try' then (if good then 0 else c) else if good then g else 0

/-- How likely a world is: each kind of moment is good with its own chance `p`, whatever the others are. -/
def odds (p : K → ℝ) (b : K → Bool) : ℝ := ∏ κ, if b κ then p κ else 1 - p κ

lemma odds_nonneg {p : K → ℝ} (h : ∀ κ, 0 ≤ p κ ∧ p κ ≤ 1) (b : K → Bool) : 0 ≤ odds p b := prod_nonneg fun κ _ => by split_ifs <;> linarith [(h κ).1, (h κ).2]

lemma odds_one (p : K → ℝ) : ∑ b : K → Bool, odds p b = 1 := by
  have := (prod_univ_sum (fun _ : K => (univ : Finset Bool)) fun κ x => if x then p κ else 1 - p κ).symm
  rw [Fintype.piFinset_univ] at this
  unfold odds; rw [this]; simp

/-- To average over worlds, average first over what one kind is. -/
lemma one_kind (p : K → ℝ) (κ : K) (F : (K → Bool) → ℝ) : ∑ b, odds p b * F b = ∑ b, odds p b * (p κ * F (Function.update b κ true) + (1 - p κ) * F (Function.update b κ false)) := by
  have flip : ∀ G : (K → Bool) → ℝ, ∑ b, G b = ∑ b, G (Function.update b κ (!b κ)) := fun G =>
    (Equiv.sum_comp (Function.Involutive.toPerm (fun b : K → Bool => Function.update b κ (!b κ)) fun b => by simp) G).symm
  have off : ∀ b : K → Bool, ∀ x, odds p (Function.update b κ x) = (if x then p κ else 1 - p κ) * ∏ l ∈ univ.erase κ, if b l then p l else 1 - p l := fun b x => by
    rw [odds, ← mul_prod_erase _ _ (mem_univ κ), Function.update_self]
    congr 1; exact prod_congr rfl fun l hl => by rw [Function.update_of_ne (ne_of_mem_erase hl)]
  have own : ∀ b, odds p b = (if b κ then p κ else 1 - p κ) * ∏ l ∈ univ.erase κ, if b l then p l else 1 - p l := fun b => by
    have := off b (b κ); rwa [Function.update_eq_self] at this
  have two : ∀ G H : (K → Bool) → ℝ, (∀ b, G b + G (Function.update b κ (!b κ)) = H b + H (Function.update b κ (!b κ))) → ∑ b, G b = ∑ b, H b := fun G H h => by
    have h1 := sum_congr rfl fun b (_ : b ∈ (univ : Finset (K → Bool))) => h b
    rw [sum_add_distrib, sum_add_distrib, ← flip G, ← flip H] at h1; linarith
  refine two _ _ fun b => ?_
  rw [own b, off b]
  simp only [Function.update_idem]
  rcases hb : b κ with _ | _
  · have e : Function.update b κ false = b := by rw [← hb, Function.update_eq_self]
    simp only [e, Bool.not_false, if_true, Bool.false_eq_true, if_false]; ring
  · have e : Function.update b κ true = b := by rw [← hb, Function.update_eq_self]
    simp only [e, Bool.not_true, if_true, Bool.false_eq_true, if_false]; ring

/-- **Each kind of moment is met blind once.** A life of `E` moments, moment `j` of kind `k j`. If trying pays is a question of its own for each kind. The learner (`x j b`: does it try at moment `j` in world `b`) may use all it wants of the kinds met before, and may even be told what those were, tried or not. In the mean over the prior `p` it loses, against one who knows, at least the lesser of the two blind errors once for every kind met. -/
theorem blind {p g c : K → ℝ} (hp : ∀ κ, 0 ≤ p κ ∧ p κ ≤ 1) (hg : ∀ κ, 0 ≤ g κ) (hc : ∀ κ, 0 ≤ c κ) (k : ℕ → K) (x : ℕ → (K → Bool) → Bool) (hx : ∀ j b b', (∀ i < j, b (k i) = b' (k i)) → x j b = x j b') (E : ℕ) :
    ∑ κ ∈ (range E).image k, min (p κ * g κ) ((1 - p κ) * c κ) ≤ ∑ b, odds p b * ∑ j ∈ range E, lost (g (k j)) (c (k j)) (x j b) (b (k j)) := by
  have l0 : ∀ j b, 0 ≤ lost (g (k j)) (c (k j)) (x j b) (b (k j)) := fun j b => by unfold lost; split_ifs <;> first | exact hg _ | exact hc _ | exact le_rfl
  have first : ∀ j, (∀ i < j, k i ≠ k j) → min (p (k j) * g (k j)) ((1 - p (k j)) * c (k j)) ≤ ∑ b, odds p b * lost (g (k j)) (c (k j)) (x j b) (b (k j)) := fun j hj => by
    rw [one_kind p (k j)]
    calc _ = ∑ b, odds p b * min (p (k j) * g (k j)) ((1 - p (k j)) * c (k j)) := by rw [← sum_mul, odds_one, one_mul]
      _ ≤ _ := sum_le_sum fun b _ => mul_le_mul_of_nonneg_left ?_ (odds_nonneg hp b)
    have h1 : ∀ y, x j (Function.update b (k j) y) = x j b := fun y => hx j _ _ fun i hi => Function.update_of_ne (hj i hi) _ _
    rw [h1, h1, Function.update_self, Function.update_self]
    cases x j b
    · simp only [lost, Bool.false_eq_true, if_false, if_true, mul_zero, add_zero]; exact min_le_left _ _
    · simp only [lost, Bool.false_eq_true, if_false, if_true, mul_zero, zero_add]; exact min_le_right _ _
  induction E with
  | zero => simp
  | succ E ih =>
    simp only [sum_range_succ, mul_add, sum_add_distrib]
    rw [range_add_one, image_insert]
    by_cases h : k E ∈ (range E).image k
    · rw [insert_eq_of_mem h]
      exact ih.trans (le_add_of_nonneg_right (sum_nonneg fun b _ => mul_nonneg (odds_nonneg hp b) (l0 E b)))
    · rw [sum_insert h, add_comm]
      exact add_le_add ih (first E fun i hi e => h (mem_image.2 ⟨i, mem_range.2 hi, e⟩))

/-- **Where nothing comes back, living teaches nothing.** If no two moments are of one kind, no learner does better in the mean than the choices that were fixed before the life began, by the prior alone. -/
theorem nothing_back {p g c : K → ℝ} (hp : ∀ κ, 0 ≤ p κ ∧ p κ ≤ 1) (hg : ∀ κ, 0 ≤ g κ) (hc : ∀ κ, 0 ≤ c κ) (k : ℕ → K) (E : ℕ) (hk : Set.InjOn k (range E : Finset ℕ)) (x : ℕ → (K → Bool) → Bool) (hx : ∀ j b b', (∀ i < j, b (k i) = b' (k i)) → x j b = x j b') :
    ∑ b, odds p b * ∑ j ∈ range E, lost (g (k j)) (c (k j)) (decide ((1 - p (k j)) * c (k j) ≤ p (k j) * g (k j))) (b (k j)) ≤ ∑ b, odds p b * ∑ j ∈ range E, lost (g (k j)) (c (k j)) (x j b) (b (k j)) := by
  refine le_trans (le_of_eq ?_) (blind hp hg hc k x hx E)
  rw [sum_image hk]
  simp only [mul_sum]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [one_kind p (k j) fun b => lost (g (k j)) (c (k j)) (decide ((1 - p (k j)) * c (k j) ≤ p (k j) * g (k j))) (b (k j))]
  simp only [Function.update_self]
  rw [← sum_mul, odds_one, one_mul]
  by_cases h : (1 - p (k j)) * c (k j) ≤ p (k j) * g (k j)
  · simp [lost, h]
  · simp [lost, h, (not_le.1 h).le]

/-- **Once for each kind is also enough**: who tries at the first moment of each kind, and then goes by what that showed, loses at most `c` once for each kind met, in every world. -/
theorem once_each {g c : K → ℝ} (hc : ∀ κ, 0 ≤ c κ) (k : ℕ → K) (b : K → Bool) (E : ℕ) :
    ∑ j ∈ range E, lost (g (k j)) (c (k j)) (if k j ∈ (range j).image k then b (k j) else true) (b (k j)) ≤ ∑ κ ∈ (range E).image k, c κ := by
  induction E with
  | zero => simp
  | succ E ih =>
    rw [sum_range_succ, range_add_one, image_insert]
    by_cases h : k E ∈ (range E).image k
    · rw [insert_eq_of_mem h, if_pos h]
      have : lost (g (k E)) (c (k E)) (b (k E)) (b (k E)) = 0 := by unfold lost; cases b (k E) <;> simp
      rw [this, add_zero]; exact ih
    · rw [sum_insert h, if_neg h, add_comm]
      refine add_le_add ?_ ih
      unfold lost; cases b (k E) <;> simp [hc]

/-- **The first try has to be built in.** Now only trying shows what a kind is. If the learner never tries kind `κ` in a world where it is no good, it never tries it in the same world with `κ` good, and loses `g` at each of its moments, however often they come back. -/
theorem never_tried {g c : K → ℝ} (k : ℕ → K) (x : ℕ → (K → Bool) → Bool) (hx : ∀ j b b', (∀ i < j, x i b = true → b (k i) = b' (k i)) → (∀ i < j, x i b = x i b') → x j b = x j b') (κ : K) (b : K → Bool) (E : ℕ) (never : ∀ j < E, k j = κ → x j b = false) :
    (∀ j < E, x j (Function.update b κ true) = x j b) ∧ #{j ∈ range E | k j = κ} * g κ ≤ ∑ j ∈ range E with k j = κ, lost (g (k j)) (c (k j)) (x j (Function.update b κ true)) (Function.update b κ true (k j)) := by
  have h1 : ∀ j < E, x j (Function.update b κ true) = x j b := fun j => by
    induction j using Nat.strong_induction_on with
    | _ j ih =>
      intro hj
      refine (hx j b _ (fun i hi ht => ?_) fun i hi => (ih i hi (hi.trans hj)).symm).symm
      have : k i ≠ κ := fun e => by rw [never i (hi.trans hj) e] at ht; exact absurd ht (by decide)
      rw [Function.update_of_ne this]
  refine ⟨h1, ?_⟩
  rw [← nsmul_eq_mul, ← sum_const]
  refine sum_le_sum fun j hj => ?_
  obtain ⟨hj, e⟩ := mem_filter.1 hj
  rw [h1 j (mem_range.1 hj), never j (mem_range.1 hj) e, e, Function.update_self]; simp [lost]

end Blind

/-! ### How many moments are enough when they are alike but never the same -/

section Alike
open Reading Trips
variable {M C k : Type*} [Fintype C] [Nonempty C] [Fintype k] [DecidableEq k] {lam H ρ : ℝ} {φ : M × C → k → ℝ} {η : ℕ → ℝ}

/-- What is hoped of conduct `x` at a moment with latent `m`: the reading of the record and `β` widths. -/
noncomputable def hoped (lam β ζ H : ℝ) (φ : M × C → k → ℝ) (η : ℕ → ℝ) (pay : M → C → ℝ) (K : List (M × C)) (m : M) (x : C) : ℝ :=
  min H (reads lam φ η (fun e => pay e.1 e.2) K (φ (m, x)) + β * √(width lam φ K (φ (m, x))) + ζ)

/-- **What is learnt of moments met once each.** Moment `j` finds the latent at `s j`, whatever that is and however it came about. The learner goes through it by some conduct `x j` (to look first, say, or not) and is shown its pay, `pay (s j) (x j)` in the mean, and noise. *Likeness*: this mean is linear, up to `ζ`, in features of latent and conduct, the same all life long, and the conducts lived stay in `p` directions but for `τ`. No latent need come twice. Then over `E` moments it loses against the best conduct at each at most as much as below; the last term is how far it goes from its own hope. -/
theorem moments {pay : M → C → ℝ} {θ : k → ℝ} {b ζ c L τ : ℝ} (h : 0 < lam) (hc : 0 < c) (hr : ∀ m x, 0 ≤ pay m x ∧ pay m x ≤ H) (hθ : θ ⬝ᵥ θ ≤ b) (hζ : 0 ≤ ζ) (alike : ∀ e : M × C, |pay e.1 e.2 - φ e ⬝ᵥ θ| ≤ ζ)
    (s : ℕ → M) (x : ℕ → C) (E : ℕ) (hρ : 0 ≤ ρ) (quiet : ∀ j < E, Quiet lam ρ φ η (taped (fun t => (s t, x t)) j)) (hL : 0 ≤ L) (J : Finset k) (hJ : J.Nonempty) (h1 : ∀ j < E, ∑ i ∈ J, φ (s j, x j) i ^ 2 ≤ L) (h2 : ∀ j < E, ∑ i ∈ Jᶜ, φ (s j, x j) i ^ 2 ≤ τ) :
    let Γ := J.card * Real.log (1 + E * L / (J.card * lam)) + E * (τ / lam)
    let β := √(lam * b + E * ζ ^ 2) + ρ
    let hope := fun j => hoped lam β ζ H φ η pay (taped (fun t => (s t, x t)) j) (s j)
    ∑ j ∈ range E, (univ.sup' univ_nonempty (pay (s j)) - pay (s j) (x j)) ≤
      (H * (Γ / c) + 2 * β * √(E * (Γ * ((Real.exp c - 1) / c)))) + E * (2 * ζ) + ∑ j ∈ range E, (univ.sup' univ_nonempty (hope j) - hope j (x j)) := by
  intro Γ β hope
  have hβ0 : 0 ≤ β := add_nonneg (Real.sqrt_nonneg _) hρ
  let f : M → C → M := fun m _ => m
  let W := byWorth lam β ζ φ η f pay fun _ _ _ => H
  let act : ℕ → ℕ → M → C := fun j _ _ => x j
  have hB : ∀ j, before f act 1 s [] j = taped (fun t => (s t, x t)) j := fun j => by
    induction j with
    | zero => rfl
    | succ j ih => rw [before, ih]; rfl
  have hW : ∀ j, ∀ e ∈ whole f act 1 s j, ∃ i < j, e = (s i, x i) := fun j => by
    induction j with
    | zero => intro e he; simp [whole] at he
    | succ j ih =>
      intro e he
      rcases List.mem_append.1 he with he | he
      · exact ⟨j, j.lt_succ_self, by simpa [lived, act] using he⟩
      · obtain ⟨i, hi, e1⟩ := ih e he; exact ⟨i, hi.trans j.lt_succ_self, e1⟩
  have main := life_few (W := W) (f := f) (r := pay) (H := H) (T := 1) hc h rfl hβ0 rfl hζ hr act s [] E (fun j hj => ?_) hL J hJ
    (fun e he => by obtain ⟨i, hi, rfl⟩ := hW E e he; exact h1 i hi) (fun e he => by obtain ⟨i, hi, rfl⟩ := hW E e he; exact h2 i hi)
  · simp only [hB] at main
    have e1 : ∀ j, Loops.best f pay 1 (s j) - paid f pay (act j) 1 (s j) = univ.sup' univ_nonempty (pay (s j)) - pay (s j) (x j) := fun j => by simp [Loops.best, paid, act]
    have e2 : ∀ j, W.lag f (taped (fun t => (s t, x t)) j) (act j) 1 (s j) = univ.sup' univ_nonempty (hope j) - hope j (x j) := fun j => by
      have q : ∀ y, W.q (taped (fun t => (s t, x t)) j) 0 (W.hope (taped (fun t => (s t, x t)) j) 0) (s j) y = hope j y := fun y => by
        simp only [Way.q, hope, hoped, W, byWorth, Way.hope, add_zero]
      rw [Way.lag, Way.lag, add_zero, Way.top, q]; congr 1; exact sup'_congr _ rfl fun y _ => q y
    simp only [e1, e2, Nat.cast_one, mul_one, one_mul] at main
    exact main
  · refine worth_right (n := E) (b := b) h rfl (fun m hm s a => ?_) (by rw [hB, taped_length]; exact hj.le) (by rw [hB]; exact quiet j hj) fun m hm => ⟨θ, hθ, fun e => ?_⟩
    · obtain rfl : m = 0 := by omega
      simpa [Loops.best] using (hr s a).2
    · obtain rfl : m = 0 := by omega
      simpa [Way.hope] using alike e
end Alike
end Moments
end Bamdp

#print axioms Bamdp.Moments.odds_one
#print axioms Bamdp.Moments.blind
#print axioms Bamdp.Moments.nothing_back
#print axioms Bamdp.Moments.once_each
#print axioms Bamdp.Moments.never_tried
#print axioms Bamdp.Moments.moments
