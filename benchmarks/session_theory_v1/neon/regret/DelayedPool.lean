import Mathlib.Tactic

/-!
# Delayed forecasts of one payment

This is the upper bound of DelayedPool.md. We use zero-based time and
j = d - 1. The forecast on turn t has the first t - j labels available
(natural subtraction). All scores refer to forecasts actually issued.
Each reader may learn on the same tape, changing its features every turn.
The result is deterministic, with no independence or stationarity needed.
-/

namespace DelayedPool
noncomputable section
open Finset Real

def miss (η m f y : ℝ) := η*((m-y)^2 - (f-y)^2)

variable {η : ℝ} {j : ℕ}

private theorem debt {m f y : ℝ}
    (hm : m ∈ Set.Icc (0:ℝ) 1) (hf : f ∈ Set.Icc (0:ℝ) 1)
    (hy : y ∈ Set.Icc (0:ℝ) 1) (he : 0 < η) :
    |miss η m f y| ≤ η * |m-f| * (2-|m-f|) := by
  have h : |m+f-2*y| ≤ 2-|m-f| := by
    rcases le_total m f with h | h
    · rw [abs_of_nonpos (sub_nonpos.mpr h)]
      exact abs_le.mpr ⟨by linarith [hm.1, hy.2], by linarith [hf.2, hy.1]⟩
    · rw [abs_of_nonneg (sub_nonneg.mpr h)]
      exact abs_le.mpr ⟨by linarith [hf.1, hy.2], by linarith [hm.2, hy.1]⟩
  rw [show miss η m f y = η*(m-f)*(m+f-2*y) by unfold miss; ring,
    abs_mul, abs_mul, abs_of_pos he]
  exact mul_le_mul_of_nonneg_left h (by positivity)

private theorem reserve {x u : ℝ} (he : 0 < η) (hx : 0 ≤ x)
    (h : x ≤ η*u*(2-u)) (rate : (4*(j:ℝ)+2)*η ≤ 1) :
    (j+1/2 : ℝ)*x^2 + (2*(j:ℝ)^2+2*j+1/2)*x^3 ≤ η*u^2 := by
  let a : ℝ := 4*j+2
  have ha : 0 ≤ a := by unfold a; positivity
  have h₁ : a*x ≤ u*(2-u) := by
    calc
      _ ≤ a*(η*u*(2-u)) := mul_le_mul_of_nonneg_left h ha
      _ = (a*η)*(u*(2-u)) := by ring
      _ ≤ _ := mul_le_of_le_one_left
        (nonneg_of_mul_nonneg_right (by linarith only [hx,h] : 0 ≤ η*(u*(2-u))) he)
        rate
  have h₂ : (a*x)^2 ≤ (u*(2-u))^2 :=
    pow_le_pow_left₀ (by positivity) h₁ _
  have hn := (show 0 ≤ a*x by positivity).trans h₁
  have h₃ := mul_le_mul h₁ h hx hn
  have h₄ := mul_le_mul h₂ h hx (sq_nonneg _)
  have poly : 0 ≤ η * u^4 * ((u-3)^2+1) := by positivity
  unfold a at h₃ h₄
  linarith only [h₃,h₄,poly]

private theorem small_exp {x : ℝ} (hx : |x| ≤ 1/4) :
    exp x ≤ 4/3 ∧ |exp x - 1| ≤ 4/3*|x| ∧
    |exp x - 1 - x| ≤ 3/4*|x|^2 := by
  have h := Real.exp_bound (by linarith : |x| ≤ 1) (n := 2) (by decide)
  norm_num [sum_range_succ, Nat.factorial] at h
  have hh : |exp x - 1 - x| ≤ 3/4*|x|^2 := by
    rw [show exp x - 1 - x = exp x - (1+x) by ring, sq_abs]
    linarith only [h]
  have h₁ : |exp x - 1| ≤ 4/3*|x| := by
    have h₀ := abs_sub_abs_le_abs_sub (exp x - 1) x
    nlinarith only [h₀,hh,mul_le_mul_of_nonneg_left hx (abs_nonneg x),abs_nonneg x]
  exact ⟨by linarith [le_abs_self (exp x - 1)], h₁, hh⟩

private theorem expand {B z : ℝ} (hb : |B| ≤ 1/4) (hz : |z| ≤ 1/2) :
    exp B * (exp z-1) ≤ z + z*B + z^2/2 + |z|^3/3 +
                              3/4*(|z| *B^2 + z^2*|B|) := by
  obtain ⟨hb₁,hb₂,hb₃⟩ := small_exp hb
  have h := Real.exp_bound (by linarith : |z| ≤ 1) (n := 3) (by decide)
  norm_num [sum_range_succ, Nat.factorial] at h
  have h₁ : exp B * (exp z-(1+z+z^2/2)) ≤ |z|^3/3 := by
    apply le_trans (mul_le_mul_of_nonneg_left
      ((le_abs_self _).trans h) (exp_pos B).le)
    nlinarith only [mul_le_mul_of_nonneg_right hb₁ (pow_nonneg (abs_nonneg z) 3),
      pow_nonneg (abs_nonneg z) 3]
  have h₂ : z*(exp B-1-B) ≤ |z| *(3/4*B^2) := by
    rw [sq_abs] at hb₃
    apply le_trans (le_abs_self _)
    rw [abs_mul]
    gcongr
  have h₃ : z^2*(exp B-1) ≤ z^2*(4/3*|B|) := by
    exact mul_le_mul_of_nonneg_left ((le_abs_self _).trans hb₂) (sq_nonneg _)
  linarith only [h₁,h₂,h₃, mul_nonneg (sq_nonneg z) (abs_nonneg B)]

/-- The losses between the latest update that can inform t and t itself. -/
def pending (j t : ℕ) := Ico (t-j) t
def block (j : ℕ) (v : ℕ → ℝ) (t : ℕ) := ∑ s ∈ pending j t, v s
def factor (j : ℕ) (z : ℕ → ℝ) (t : ℕ) := exp (∑ s ∈ range (t-j), z s)

variable {z : ℕ → ℝ}

private theorem count (j t : ℕ) : ((pending j t).card : ℝ) ≤ j := by
  unfold pending
  rw [Nat.card_Ico]
  exact_mod_cast (show t-(t-j) ≤ j by omega)

private theorem chunk (rate : (4*(j:ℝ)+2)*η ≤ 1) (he : 0 < η)
    (hm : ∀ t, |z t| ≤ η) (t : ℕ) :
    |block j z t| ≤ block j (fun i => |z i|) t ∧ block j (fun i => |z i|) t ≤ 1/4 := by
  unfold block
  refine ⟨abs_sum_le_sum_abs _ _, ?_⟩
  calc
    _ ≤ ∑ _ ∈ pending j t, η := sum_le_sum fun i _ => hm i
    _ = ((pending j t).card:ℝ) * η := by simp
    _ ≤ j*η := mul_le_mul_of_nonneg_right (count j t) he.le
    _ ≤ _ := by linarith

private theorem factor_bound (rate : (4*(j:ℝ)+2)*η ≤ 1) (he : 0 < η)
    (hm : ∀ t, |z t| ≤ η) {t s : ℕ} (hs : s ∈ pending j t) :
    factor j z t ≤ (4/3)*factor j z s ∧
    factor j z t ≤ factor j z s * (1+4/3*block j (fun i => |z i|) s) := by
  obtain ⟨l,u⟩ := mem_Ico.mp hs
  have hh : s-j ≤ t-j := by omega
  have hsub : Ico (s-j) (t-j) ⊆ pending j s :=
    fun i hi => mem_Ico.mpr ⟨(mem_Ico.mp hi).1, lt_of_lt_of_le (mem_Ico.mp hi).2 l⟩
  let a := ∑ i ∈ Ico (s-j) (t-j), z i
  have ha : |a| ≤ block j (fun i => |z i|) s :=
    (abs_sum_le_sum_abs _ _).trans (sum_le_sum_of_subset_of_nonneg hsub (by intros; apply abs_nonneg))
  obtain ⟨h1,h2,_⟩ := small_exp (ha.trans (chunk rate he hm s).2)
  have h3 : factor j z t = factor j z s * exp a := by
    unfold factor a
    rw [← exp_add, sum_range_add_sum_Ico _ hh]
  have hp : 0 < factor j z s := exp_pos _
  rw [h3]
  constructor
  · rw [mul_comm]
    exact mul_le_mul_of_nonneg_right h1 hp.le
  · apply mul_le_mul_of_nonneg_left _ hp.le
    linarith only [h2, ha, le_abs_self (exp a - 1)]

/-- Each past label belongs to at most j pending sets. W is an upper
bound on the later factors, indexed by the earlier turn. -/
private theorem overlap (w W v : ℕ → ℝ) (n : ℕ)
    (hw : ∀ s, 0 ≤ W s) (hv : ∀ s, 0 ≤ v s)
    (h : ∀ t s, s ∈ pending j t → w t ≤ W s) :
    ∑ t ∈ range n, w t * block j v t ≤ j * ∑ s ∈ range n, W s * v s := by
  have eq (t : ℕ) (ht : t ∈ range n) :
      w t * block j v t =
        ∑ s ∈ range n, if s ∈ pending j t then w t * v s else 0 := by
    have cut : (range n).filter (· ∈ pending j t) = pending j t := by
      ext s
      rw [mem_filter, mem_range]
      exact and_iff_right_of_imp fun hs => lt_trans (mem_Ico.mp hs).2 (mem_range.mp ht)
    rw [← sum_filter, cut, block, mul_sum]
  rw [sum_congr rfl eq, sum_comm, mul_sum]
  refine sum_le_sum fun s _ => ?_
  let I := (range n).filter (fun t => s ∈ pending j t)
  have hc : (I.card:ℝ) ≤ j := by
    have hi : I ⊆ Ico (s+1) (s+1+j) := by
      intro t ht
      obtain ⟨h₁,h₂⟩ := mem_Ico.mp (mem_filter.mp ht).2
      exact mem_Ico.mpr ⟨by omega,by omega⟩
    have := card_le_card hi
    rw [Nat.card_Ico] at this
    exact_mod_cast (show I.card ≤ j by omega)
  rw [← sum_filter]
  calc
    _ ≤ ∑ _ ∈ I, W s * v s := sum_le_sum fun t ht =>
      mul_le_mul_of_nonneg_right (h t s (mem_filter.mp ht).2) (hv s)
    _ = (I.card:ℝ)*(W s * v s) := by simp
    _ ≤ _ := mul_le_mul_of_nonneg_right hc (mul_nonneg (hw s) (hv s))

private theorem triple₁ {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    3*x^2*y ≤ 2*x^3 + y^3 := by
  linarith only [mul_nonneg (sq_nonneg (x-y)) (show 0 ≤ 2*x+y by positivity)]

private theorem triple₂ {x y : ℝ} (hx : 0 ≤ x) (hy : 0 ≤ y) :
    3*x*y^2 ≤ x^3 + 2*y^3 := by linarith only [triple₁ hy hx]

def moment (j : ℕ) (z : ℕ → ℝ) (n k : ℕ) :=
  ∑ t ∈ range n, factor j z t * |z t|^k

private theorem triple_bound (rate : (4*(j:ℝ)+2)*η ≤ 1) (he : 0 < η)
    (hm : ∀ t, |z t| ≤ η) (n : ℕ) :
    (∑ t ∈ range n, factor j z t * (z t)^2 * block j (fun s => |z s|) t)
        ≤ (4/3)*j*moment j z n 3 ∧
    (∑ t ∈ range n, factor j z t * |z t| * block j z t ^2)
        ≤ (4/3)*j^2*moment j z n 3 := by
  let a := factor j z
  let X := fun t => |z t|^3
  have ap : ∀ t, 0 ≤ a t := fun _ => (exp_pos _).le
  have hp : 0 ≤ moment j z n 3 :=
    sum_nonneg fun t _ => mul_nonneg (ap t) (by positivity)
  have cov : (∑ t ∈ range n, a t * block j X t) ≤ (4/3)*j*moment j z n 3 := by
    have h₀ := overlap (j := j) a (fun s => 4/3*a s) X n
      (fun i => mul_nonneg (by norm_num) (ap i)) (fun i => by unfold X; positivity)
      (fun _ _ hs => (factor_bound rate he hm hs).1)
    apply h₀.trans_eq
    unfold moment
    rw [mul_sum, mul_sum]
    exact sum_congr rfl fun i _ => by unfold a X; ring
  constructor
  · have one (t : ℕ) :
        3 * (z t)^2 * block j (fun s => |z s|) t ≤
          j*(2*X t) + block j X t := by
      unfold block
      rw [mul_sum]
      calc
        _ ≤ ∑ s ∈ pending j t, (2*X t + X s) := by
          exact sum_le_sum fun s _ => by
            simpa only [X, sq_abs] using triple₁ (abs_nonneg (z t)) (abs_nonneg (z s))
        _ ≤ _ := by
          rw [sum_add_distrib, sum_const, nsmul_eq_mul]
          exact add_le_add_left (mul_le_mul_of_nonneg_right (count j t)
            (by unfold X; positivity)) _
    have e :
        3*(∑ t ∈ range n, a t * (z t)^2 * block j (fun s => |z s|) t) ≤
        (2*j)*moment j z n 3 + ∑ t ∈ range n, a t * block j X t := by
      unfold moment
      rw [mul_sum, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun t _ => ?_
      change 3*(a t * _ * _) ≤ (2*j)*(a t * X t)+_
      linarith only [mul_le_mul_of_nonneg_left (one t) (ap t)]
    linarith only [e, cov, mul_nonneg (Nat.cast_nonneg (α := ℝ) j) hp]
  · have one (t : ℕ) : 3*|z t| * block j z t ^2 ≤
          j*(j*X t + 2*block j X t) := by
      have cs : block j z t ^2 ≤ j * ∑ s ∈ pending j t, (z s)^2 := by
        have h := Finset.sum_mul_sq_le_sq_mul_sq (pending j t) (fun _ => (1:ℝ)) z
        simp only [one_pow, one_mul, sum_const, nsmul_eq_mul, mul_one] at h
        exact h.trans (mul_le_mul_of_nonneg_right (count j t)
          (sum_nonneg fun _ _ => sq_nonneg _))
      have ht : 3*|z t| * (∑ s ∈ pending j t, (z s)^2) ≤ j*X t + 2*block j X t := by
        unfold block
        rw [mul_sum]
        calc
          _ ≤ ∑ s ∈ pending j t, (X t + 2*X s) := by
            exact sum_le_sum fun s _ => by
              simpa only [X, sq_abs] using triple₂ (abs_nonneg (z t)) (abs_nonneg (z s))
          _ ≤ _ := by
            rw [sum_add_distrib, sum_const, nsmul_eq_mul, ← mul_sum]
            exact add_le_add_left (mul_le_mul_of_nonneg_right (count j t)
              (by unfold X; positivity)) _
      linarith only [mul_le_mul_of_nonneg_left cs (abs_nonneg (z t)),
        mul_le_mul_of_nonneg_left ht (Nat.cast_nonneg (α := ℝ) j)]
    have e :
        3*(∑ t ∈ range n, a t * |z t| * block j z t^2) ≤
        (j:ℝ)^2*moment j z n 3 + 2*j*(∑ t ∈ range n, a t * block j X t) := by
      unfold moment
      rw [mul_sum, mul_sum, mul_sum, ← sum_add_distrib]
      refine sum_le_sum fun t _ => ?_
      change 3*(a t * _ * _) ≤ (j:ℝ)^2*(a t * X t)+_
      linarith only [mul_le_mul_of_nonneg_left (one t) (ap t)]
    linarith only [e, mul_le_mul_of_nonneg_left cov (Nat.cast_nonneg (α := ℝ) j),
      mul_nonneg (sq_nonneg (j:ℝ)) hp]

private theorem pair_bound (rate : (4*(j:ℝ)+2)*η ≤ 1) (he : 0 < η)
    (hm : ∀ t, |z t| ≤ η) (n : ℕ) :
    (∑ t ∈ range n, factor j z t * z t * block j z t) ≤
      j*moment j z n 2 + j^2 * moment j z n 3 := by
  let a := factor j z
  let u := fun t => block j (fun i => |z i|) t
  let X := fun t => (z t)^2
  let W := fun s => a s * (1+4/3*u s)
  have ap : ∀ t, 0 ≤ a t := fun _ => (exp_pos _).le
  have wp (s : ℕ) : 0 ≤ W s := by
    have hu : 0 ≤ u s := sum_nonneg fun _ _ => abs_nonneg _
    unfold W
    exact mul_nonneg (ap s) (by positivity)
  have cov := overlap (j := j) a W X n wp (fun _ => sq_nonneg _)
    (fun _ _ hs => (factor_bound rate he hm hs).2)
  have aux : (∑ t ∈ range n, W t * X t) =
      moment j z n 2 + 4/3 * (∑ t ∈ range n, a t * (z t)^2 * u t) := by
    unfold moment
    rw [mul_sum, ← sum_add_distrib]
    refine sum_congr rfl fun t _ => ?_
    rw [sq_abs]
    unfold W X a
    ring
  rw [aux] at cov
  have one (t : ℕ) : 2*z t*block j z t ≤ (j:ℝ)*(z t)^2 + block j X t := by
    unfold block
    rw [mul_sum]
    calc
      _ ≤ ∑ s ∈ pending j t, ((z t)^2 + X s) := by
        exact sum_le_sum fun s _ => by unfold X; nlinarith only [sq_nonneg (z t-z s)]
      _ ≤ _ := by
        rw [sum_add_distrib, sum_const, nsmul_eq_mul]
        exact add_le_add_left (mul_le_mul_of_nonneg_right (count j t) (sq_nonneg _)) _
  have e : 2 * (∑ t ∈ range n, a t * z t * block j z t) ≤
      j*moment j z n 2 + ∑ t ∈ range n, a t * block j X t := by
    unfold moment
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    refine sum_le_sum fun t _ => ?_
    rw [sq_abs]
    change 2*(a t * _ * _) ≤ (j:ℝ)*(a t * (z t)^2)+_
    linarith only [mul_le_mul_of_nonneg_left (one t) (ap t)]
  have hp : 0 ≤ moment j z n 3 :=
    sum_nonneg fun t _ => mul_nonneg (ap t) (by positivity)
  have tri := (triple_bound rate he hm n).1
  unfold a u at cov
  linarith only [e, cov, mul_le_mul_of_nonneg_left tri (Nat.cast_nonneg (α := ℝ) j),
    mul_nonneg (sq_nonneg (j:ℝ)) hp]

private theorem potential_step (j : ℕ) (z : ℕ → ℝ) (t : ℕ) :
    exp (∑ i ∈ range (t+1), z i) - exp (∑ i ∈ range t, z i) =
      factor j z t * (exp (block j z t) * (exp (z t)-1)) := by
  rw [sum_range_succ, exp_add, ← mul_sub_one, ← mul_assoc, factor, block,
    pending, ← exp_add, sum_range_add_sum_Ico _ (Nat.sub_le t j)]

/-- Bound for a single sequence of weighted excess losses. -/
private theorem potential (rate : (4*(j:ℝ)+2)*η ≤ 1) (he : 0 < η)
    (hm : ∀ t, |z t| ≤ η) (n : ℕ) :
    exp (∑ t ∈ range n, z t) - 1 ≤
      (∑ t ∈ range n, factor j z t*z t) + (j+1/2:ℝ)*moment j z n 2
        + (2*(j:ℝ)^2+2*j+1/2)*moment j z n 3 := by
  let a := factor j z
  have step (t : ℕ) :
      exp (∑ i ∈ range (t+1), z i) - exp (∑ i ∈ range t, z i) ≤
      a t*z t + a t*z t*block j z t + 1/2*(a t*|z t|^2) + 1/3*(a t*|z t|^3) +
      3/4*(a t*|z t| * block j z t^2 + a t*(z t)^2*block j (fun s => |z s|) t) := by
    rw [potential_step j, sq_abs]
    have ap : 0 ≤ a t := (exp_pos _).le
    obtain ⟨hb,hb'⟩ := chunk rate he hm t
    have hz : |z t| ≤ 1/2 := by
      linarith only [rate, hm t, mul_nonneg (Nat.cast_nonneg (α := ℝ) j) he.le]
    have b := expand (hb.trans hb') hz
    have w := mul_le_mul_of_nonneg_left hb (mul_nonneg ap (sq_nonneg (z t)))
    linarith only [mul_le_mul_of_nonneg_left b ap, w]
  have e := sum_le_sum (s := range n) fun t _ => step t
  rw [sum_range_sub (fun k => exp (∑ i ∈ range k, z i)) n, range_zero, sum_empty, exp_zero] at e
  simp only [sum_add_distrib, ← mul_sum] at e
  obtain ⟨h₁,h₂⟩ := triple_bound rate he hm n
  have h₃ := pair_bound rate he hm n
  have hp : 0 ≤ moment j z n 3 :=
    sum_nonneg fun t _ => mul_nonneg (exp_pos _).le (by positivity)
  unfold a at e
  unfold moment at *
  linarith only [e, h₁, h₂, h₃, hp, mul_nonneg (Nat.cast_nonneg (α := ℝ) j) hp]

def loss (f y : ℕ → ℝ) (n : ℕ) :=
  ∑ t ∈ range n, (f t-y t)^2

private theorem one_reader (rate : (4*(j:ℝ)+2)*η ≤ 1) (he : 0 < η)
    {m f y : ℕ → ℝ} (hm : ∀ t, m t ∈ Set.Icc (0:ℝ) 1)
    (hf : ∀ t, f t ∈ Set.Icc (0:ℝ) 1) (hy : ∀ t, y t ∈ Set.Icc (0:ℝ) 1) (n : ℕ) :
    exp (η*(loss m y n-loss f y n))-1 ≤
      ∑ t ∈ range n, exp (η*loss m y (t-j)) * (-2*η*(m t-y t)) *
        (exp (-η*loss f y (t-j)) * (f t-m t)) := by
  let z := fun t => miss η (m t) (f t) (y t)
  have hd := fun t => debt (hm t) (hf t) (hy t) he
  have hz : ∀ t, |z t| ≤ η := by
    intro t
    exact (hd t).trans (by
      linarith only [mul_nonneg he.le (sq_nonneg (1-|m t-f t|))])
  have sumz (t : ℕ) : ∑ s ∈ range t, z s = η*(loss m y t-loss f y t) := by
    unfold loss z miss
    rw [← mul_sum, sum_sub_distrib]
  rw [← sumz n]
  apply (potential rate he hz n).trans
  unfold moment
  rw [mul_sum, mul_sum, ← sum_add_distrib, ← sum_add_distrib]
  refine sum_le_sum fun t _ => ?_
  have hv := reserve he (abs_nonneg _) (hd t) rate
  have ht := mul_le_mul_of_nonneg_left hv (show 0 ≤ factor j z t from (exp_pos _).le)
  have hv' : exp (η*loss m y (t-j)) * (-2*η*(m t-y t)) *
        (exp (-η*loss f y (t-j)) * (f t-m t)) =
      factor j z t * (z t + η*|m t-f t|^2) := by
    rw [factor, sumz, mul_sub η, exp_sub, neg_mul η, exp_neg, sq_abs, div_eq_mul_inv]
    unfold z miss
    ring
  rw [hv']
  unfold z at *
  linarith only [ht]

variable {I : Type*} [Fintype I]

/-- Positive mass on expert i is updated on exactly the labels that have
already arrived. The corresponding delay j has j+1 pending slots when
the just-issued forecast is included. -/
def weight (j : ℕ) (η : ℝ) (prior : I → ℝ) (f : I → ℕ → ℝ) (y : ℕ → ℝ)
    (t : ℕ) (i : I) := prior i * exp (-η*loss (f i) y (t-j))

def pooled (j : ℕ) (η : ℝ) (prior : I → ℝ) (f : I → ℕ → ℝ) (y : ℕ → ℝ) (t : ℕ) :=
  (∑ i, weight j η prior f y t i * f i t) / ∑ i, weight j η prior f y t i

private theorem weighted_mean {w g : I → ℝ} (nn : ∀ k, 0 ≤ w k)
    (mass : 0 < ∑ k, w k) (hf : ∀ k, g k ∈ Set.Icc (0:ℝ) 1) :
    let m := (∑ k, w k * g k) / ∑ k, w k
    m ∈ Set.Icc (0:ℝ) 1 ∧ ∑ k, w k * (g k - m) = 0 := by
  dsimp only
  have lo : 0 ≤ ∑ k, w k * g k := sum_nonneg fun k _ => mul_nonneg (nn k) (hf k).1
  refine ⟨⟨div_nonneg lo mass.le, (div_le_iff₀ mass).mpr ?_⟩, ?_⟩
  · rw [one_mul]
    exact sum_le_sum fun k _ => mul_le_of_le_one_right (nn k) (hf k).2
  · simp only [mul_sub, sum_sub_distrib, ← sum_mul, mul_div_cancel₀ _ mass.ne', sub_self]

private theorem bill {prior score : I → ℝ} (hp : ∀ i, 0 ≤ prior i)
    (h1 : ∑ i, prior i = 1) (i : I) (hi : 0 < prior i)
    (h : ∑ k, prior k * (exp (score k) - 1) ≤ 0) :
    score i ≤ log (1/prior i) := by
  simp only [mul_sub, mul_one, sum_sub_distrib, h1] at h
  have upper : ∑ k, prior k * exp (score k) ≤ 1 := sub_nonpos.mp h
  have single : prior i * exp (score i) ≤ 1 :=
    (single_le_sum (f := fun k => prior k * exp (score k))
      (fun k _ => mul_nonneg (hp k) (exp_pos _).le) (mem_univ i)).trans upper
  have le : exp (score i) ≤ 1/prior i := (le_div_iff₀ hi).mpr (by rw [mul_comm]; exact single)
  simpa only [Real.log_exp] using Real.log_le_log (exp_pos _) le

private theorem aggregate {prior : I → ℝ} (hp : ∀ i, 0 ≤ prior i)
    {f : I → ℕ → ℝ} {y m : ℕ → ℝ} {n : ℕ}
    (zero : ∀ t, ∑ k, weight j η prior f y t k * (f k t-m t) = 0)
    (hr : ∀ k, exp (η*(loss m y n-loss (f k) y n))-1 ≤
      ∑ t ∈ range n, exp (η*loss m y (t-j)) * (-2*η*(m t-y t)) *
        (exp (-η*loss (f k) y (t-j)) * (f k t-m t))) :
    ∑ k, prior k * (exp (η*(loss m y n-loss (f k) y n)) - 1) ≤ 0 := by
  apply le_trans (sum_le_sum (s := univ) fun k _ => mul_le_mul_of_nonneg_left (hr k) (hp k))
  simp_rw [mul_sum]
  rw [sum_comm]
  refine sum_nonpos fun t _ => ?_
  let a := exp (η*loss m y (t-j)) * (-2*η*(m t-y t))
  apply le_of_eq
  apply Eq.trans _ (show a * (∑ k, weight j η prior f y t k * (f k t-m t)) = 0 by
    rw [zero t, mul_zero])
  rw [mul_sum]
  exact sum_congr rfl fun k _ => by unfold a weight; ring

/-- The bound holds simultaneously for every tape length and every
positive-mass reader. No oracle or future losses enter the prediction. -/
theorem guarantee (rate : (4*(j:ℝ)+2)*η ≤ 1) (he : 0 < η)
    {prior : I → ℝ} (hp : ∀ i, 0 ≤ prior i) (h1 : ∑ i, prior i = 1)
    {f : I → ℕ → ℝ} {y : ℕ → ℝ}
    (hf : ∀ i t, f i t ∈ Set.Icc (0:ℝ) 1) (hy : ∀ t, y t ∈ Set.Icc (0:ℝ) 1)
    (n : ℕ) (i : I) (hi : 0 < prior i) :
    loss (pooled j η prior f y) y n ≤ loss (f i) y n + log (1/prior i)/η := by
  let w := weight j η prior f y
  let m := pooled j η prior f y
  have nn (t : ℕ) (k : I) : 0 ≤ w t k := mul_nonneg (hp k) (exp_pos _).le
  have mass (t : ℕ) : 0 < ∑ k, w t k :=
    sum_pos' (fun k _ => nn t k) ⟨i, mem_univ _, mul_pos hi (exp_pos _)⟩
  have wm (t : ℕ) := weighted_mean (g := fun k => f k t) (nn t) (mass t) (fun k => hf k t)
  have hm (t : ℕ) : m t ∈ Set.Icc (0:ℝ) 1 := (wm t).1
  have zero (t : ℕ) : ∑ k, w t k * (f k t-m t) = 0 := (wm t).2
  have hr := aggregate (n := n) hp zero (fun k => one_reader rate he hm (hf k) hy n)
  have hlog := bill (score := fun k => η*(loss m y n-loss (f k) y n)) hp h1 i hi hr
  apply (sub_le_iff_le_add').mp
  apply (le_div_iff₀ he).mpr
  rw [mul_comm]
  exact hlog

/-- At the endpoint the excess is at most (4j+2) units of square loss
per nat needed to describe a reader, independent of the tape length. -/
theorem endpoint (j : ℕ) {prior : I → ℝ} (hp : ∀ i, 0 ≤ prior i)
    (h1 : ∑ i, prior i = 1) {f : I → ℕ → ℝ} {y : ℕ → ℝ}
    (hf : ∀ i t, f i t ∈ Set.Icc (0:ℝ) 1) (hy : ∀ t, y t ∈ Set.Icc (0:ℝ) 1)
    (n : ℕ) (i : I) (hi : 0 < prior i) :
    loss (pooled j (1/(4*(j:ℝ)+2)) prior f y) y n ≤
      loss (f i) y n + (4*(j:ℝ)+2)*log (1/prior i) := by
  have hd : 0 < 4*(j:ℝ)+2 := by positivity
  have hr : (4*(j:ℝ)+2)*(1/(4*(j:ℝ)+2)) ≤ 1 := by
    rw [mul_div_cancel₀ _ hd.ne']
  apply (guarantee hr (by positivity) hp h1 hf hy n i hi).trans_eq
  congr 1
  rw [div_div_eq_mul_div, div_one, mul_comm]

end
end DelayedPool

#print axioms DelayedPool.guarantee
#print axioms DelayedPool.endpoint
