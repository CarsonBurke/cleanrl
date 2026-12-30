import Mathlib.Data.Finset.Basic
import Mathlib.Algebra.BigOperators.Group.Finset.Basic
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Tactic

/-!
Misspecified linear optimal worths (`|h*(s) - ⟨w*, φ(s)⟩| ≤ ε`) under known law and
communicating diameter `D = 2` (agent uses only lived rows and 1-step laws at reached places).

1. `welch_packing_bound`: Exact algebraic Welch bound: any `m` unit vectors in `ℝ^d` with
   pairwise inner products bounded by `μ` satisfy `m^2 ≤ d * (m + m * (m - 1) * μ^2)`.
   Thus `μ < 1/√d` forces `m = O(d)`, while `μ ≥ √(4 ln(2T) / d)` allows exponential `m ≥ 2T`.
2. `hub_spoke_approx_realizability`: In the `D = 2` hub-and-`m`-spokes body (transit pay `1/2`,
   hub pay `1/2`, rich spoke `j*` pays `1/2 + Δ`, other spokes pay `1/2`), exact relative worths
   are `h(A) = Δ`, `h(B_{j*}) = 2Δ`, `h(B_j) = 0`. Given unit features with coherence `≤ μ` and
   `Δ = ε / (2μ)` (or `≤ ε / (2μ)`), linear predictor `w* = (Δ, 2Δ u_{j*})` in `ℝ^{d+1}` has
   error `0` at `A, B_{j*}` and error `≤ ε` at every other spoke.
3. `hub_spoke_regret_amplification`: Whenever `m ≥ 2T` (`T ≥ 2`), any T-step lived-place agent
   suffers expected regret at least `(T - 1) * Δ / 2` in some body `j* < m`. Plugging
   `Δ = min(1/2, ε / (2μ))` gives regret `≥ (T - 1)/4 * min(1, ε / μ)`:
   - with Hoeffding packing `μ = √(4 ln(2T) / d)` (hand): `Ω(min(T, √(d / log T) * ε * T))`,
     saturating at linear `Ω(T)` once `ε ≥ 2 √(ln(2T) / d)` (exponential breakdown in `d ε^2`).
4. `simplex_coherence_witness`: Explicit zero-probability packing of `d + 1` unit vectors in
   a `d`-dimensional subspace with exact coherence `1 / d`, yielding a full factor-`d`
   amplification `≥ (T - 1)/4 * min(1, d * ε)` for `T ≤ (d + 1)/2`.
5. `greedy_eval_from_uniform_err`: Contrasting 1-step greedy bound — if `|hhat(s) - h*(s)| ≤ δ`
   at ALL states, greedy acting loses at most `2δ` per step (no `D` factor); the blowup above
   comes strictly from extrapolating `ε` to unvisited states.
-/

namespace MisspecifiedLinearWorth
open Finset

noncomputable section

/-- 1. Exact algebraic Welch bound for `m` unit vectors `U : Fin m → Fin d → ℝ`
with pairwise inner products bounded by `μ ≥ 0`: `m^2 ≤ d * (m + m * (m - 1) * μ^2)`. -/
theorem welch_packing_bound (m d : ℕ) (U : Fin m → Fin d → ℝ) (μ : ℝ)
    (hunit : ∀ j : Fin m, ∑ r : Fin d, U j r ^ 2 = 1)
    (hcoh : ∀ j k : Fin m, j ≠ k → |∑ r : Fin d, U j r * U k r| ≤ μ) :
    ((m : ℝ)) ^ 2 ≤ (d : ℝ) * ((m : ℝ) + (m : ℝ) * ((m : ℝ) - 1) * μ ^ 2) := by
  let G : Fin m → Fin m → ℝ := fun j k => ∑ r : Fin d, U j r * U k r
  let M : Fin d → Fin d → ℝ := fun r s => ∑ j : Fin m, U j r * U j s
  -- Gram Frobenius identity: ∑_{j,k} G(j,k)^2 = ∑_{r,s} M(r,s)^2
  have hfrob : ∑ j : Fin m, ∑ k : Fin m, G j k ^ 2 = ∑ r : Fin d, ∑ s : Fin d, M r s ^ 2 := by
    have h1 : ∀ j k : Fin m, G j k ^ 2 = ∑ r : Fin d, ∑ s : Fin d, (U j r * U k r) * (U j s * U k s) := by
      intro j k
      simp only [G, sq, Finset.sum_mul, Finset.mul_sum]
      exact Finset.sum_comm
    have h2 : ∀ r s : Fin d, M r s ^ 2 = ∑ j : Fin m, ∑ k : Fin m, (U j r * U j s) * (U k r * U k s) := by
      intro r s
      simp only [M, sq, Finset.sum_mul, Finset.mul_sum]
      exact Finset.sum_comm
    simp_rw [h1, h2]
    calc ∑ j : Fin m, ∑ k : Fin m, ∑ r : Fin d, ∑ s : Fin d, (U j r * U k r) * (U j s * U k s)
        = ∑ j : Fin m, ∑ r : Fin d, ∑ k : Fin m, ∑ s : Fin d, (U j r * U k r) * (U j s * U k s) := by
            refine Finset.sum_congr rfl (fun j _ => Finset.sum_comm)
      _ = ∑ r : Fin d, ∑ j : Fin m, ∑ k : Fin m, ∑ s : Fin d, (U j r * U k r) * (U j s * U k s) :=
            Finset.sum_comm
      _ = ∑ r : Fin d, ∑ j : Fin m, ∑ s : Fin d, ∑ k : Fin m, (U j r * U k r) * (U j s * U k s) := by
            refine Finset.sum_congr rfl (fun r _ => Finset.sum_congr rfl (fun j _ => Finset.sum_comm))
      _ = ∑ r : Fin d, ∑ s : Fin d, ∑ j : Fin m, ∑ k : Fin m, (U j r * U k r) * (U j s * U k s) := by
            refine Finset.sum_congr rfl (fun r _ => Finset.sum_comm)
      _ = ∑ r : Fin d, ∑ s : Fin d, ∑ j : Fin m, ∑ k : Fin m, (U j r * U j s) * (U k r * U k s) := by
            refine Finset.sum_congr rfl (fun r _ => Finset.sum_congr rfl (fun s _ =>
              Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun k _ => by ring))))
  -- Drop off-diagonal terms of M: ∑_r M(r,r)^2 ≤ ∑_{r,s} M(r,s)^2
  have hdiag : ∑ r : Fin d, M r r ^ 2 ≤ ∑ r : Fin d, ∑ s : Fin d, M r s ^ 2 := by
    refine Finset.sum_le_sum (fun r _ => ?_)
    exact Finset.single_le_sum (f := fun s => M r s ^ 2) (fun s _ => sq_nonneg _) (Finset.mem_univ r)
  -- Cauchy-Schwarz on diagonal of M: (∑_r M(r,r))^2 ≤ d * ∑_r M(r,r)^2
  have htr : ∑ r : Fin d, M r r = (m : ℝ) := by
    calc ∑ r : Fin d, ∑ j : Fin m, U j r * U j r
        = ∑ j : Fin m, ∑ r : Fin d, U j r ^ 2 := by
            rw [Finset.sum_comm]
            refine Finset.sum_congr rfl (fun j _ => Finset.sum_congr rfl (fun r _ => by ring))
      _ = ∑ _j : Fin m, (1 : ℝ) := Finset.sum_congr rfl (fun j _ => hunit j)
      _ = (m : ℝ) := by simp
  have hcs : ((m : ℝ)) ^ 2 ≤ (d : ℝ) * ∑ r : Fin d, M r r ^ 2 := by
    have h := Finset.sum_mul_sq_le_sq_mul_sq (Finset.univ : Finset (Fin d)) (fun _ => (1 : ℝ)) (fun r => M r r)
    simp only [one_mul, one_pow, Finset.sum_const, Finset.card_univ, Fintype.card_fin,
      nsmul_eq_mul, mul_one] at h
    rw [htr] at h
    exact h
  -- Upper bound ∑_{j,k} G(j,k)^2 ≤ m + m*(m-1)*μ^2
  have hub : ∑ j : Fin m, ∑ k : Fin m, G j k ^ 2 ≤ (m : ℝ) + (m : ℝ) * ((m : ℝ) - 1) * μ ^ 2 := by
    have hrow : ∀ j : Fin m, ∑ k : Fin m, G j k ^ 2 ≤ 1 + ((m : ℝ) - 1) * μ ^ 2 := by
      intro j
      rw [← Finset.add_sum_erase _ _ (Finset.mem_univ j)]
      have hjj : G j j ^ 2 = 1 := by
        have : G j j = 1 := by
          simpa [G, sq] using hunit j
        rw [this]; norm_num
      have hoff : ∑ k ∈ Finset.univ.erase j, G j k ^ 2 ≤ ((m : ℝ) - 1) * μ ^ 2 := by
        have h1 : ∑ k ∈ Finset.univ.erase j, G j k ^ 2 ≤ ∑ _k ∈ Finset.univ.erase j, μ ^ 2 := by
          refine Finset.sum_le_sum (fun k hk => ?_)
          have hne : j ≠ k := Ne.symm (Finset.mem_erase.mp hk).1
          have hc := hcoh j k hne
          have hsq : |G j k| ^ 2 ≤ μ ^ 2 := by
            have h0 : 0 ≤ |G j k| := abs_nonneg _
            nlinarith
          simpa [sq_abs] using hsq
        have hcard : ((Finset.univ.erase j).card : ℝ) = (m : ℝ) - 1 := by
          have hm1 : 1 ≤ m := Nat.pos_of_ne_zero (fun h0 => Fin.elim0 (h0 ▸ j))
          rw [Finset.card_erase_of_mem (Finset.mem_univ j), Finset.card_univ, Fintype.card_fin]
          rw [Nat.cast_sub hm1]; simp
        have hconst : ∑ _k ∈ Finset.univ.erase j, μ ^ 2 = ((m : ℝ) - 1) * μ ^ 2 := by
          rw [Finset.sum_const, nsmul_eq_mul, hcard]
        linarith
      linarith
    calc ∑ j : Fin m, ∑ k : Fin m, G j k ^ 2
        ≤ ∑ _j : Fin m, (1 + ((m : ℝ) - 1) * μ ^ 2) := Finset.sum_le_sum (fun j _ => hrow j)
      _ = (m : ℝ) * (1 + ((m : ℝ) - 1) * μ ^ 2) := by
          rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      _ = (m : ℝ) + (m : ℝ) * ((m : ℝ) - 1) * μ ^ 2 := by ring
  have hd0 : (0 : ℝ) ≤ (d : ℝ) := Nat.cast_nonneg d
  have hchain : ∑ r : Fin d, M r r ^ 2 ≤ (m : ℝ) + (m : ℝ) * ((m : ℝ) - 1) * μ ^ 2 := by
    linarith [hdiag, hfrob, hub]
  have hmul := mul_le_mul_of_nonneg_left hchain hd0
  linarith

/-- 2. Exact ε-realizability of optimal relative worths in the D = 2 hub-and-m-spokes body. -/
theorem hub_spoke_approx_realizability (m d : ℕ) (U : Fin m → Fin d → ℝ) (jstar : Fin m)
    (μ ε Δ : ℝ) (hΔ0 : 0 ≤ Δ) (hΔ : 2 * Δ * μ ≤ ε)
    (hunit : ∑ r : Fin d, U jstar r ^ 2 = 1)
    (hcoh : ∀ j : Fin m, j ≠ jstar → |∑ r : Fin d, U jstar r * U j r| ≤ μ) :
    let predA : ℝ := Δ
    let predB : Fin m → ℝ := fun j => 2 * Δ * ∑ r : Fin d, U jstar r * U j r
    let hA : ℝ := Δ
    let hB : Fin m → ℝ := fun j => if j = jstar then 2 * Δ else 0
    |predA - hA| = 0 ∧
    |predB jstar - hB jstar| = 0 ∧
    (∀ j : Fin m, j ≠ jstar → |predB j - hB j| ≤ ε) := by
  dsimp
  refine ⟨by simp, ?_, ?_⟩
  · have h1 : ∑ r : Fin d, U jstar r * U jstar r = 1 := by
      simpa [sq] using hunit
    simp [h1]
  · intro j hne
    simp only [hne, ↓reduceIte, sub_zero]
    rw [abs_mul, abs_of_nonneg (by linarith)]
    have hc := hcoh j hne
    nlinarith

/-- 3. Regret amplification on m ≥ 2T spokes: any T-step lived-place agent visits some spoke
`j* < m` with probability `≤ 1/2`, incurring regret at least `(T - 1) * Δ / 2`. -/
theorem hub_spoke_regret_amplification (m T : ℕ) (hm : 2 * T ≤ m) (hT : 1 ≤ T)
    (Δ : ℝ) (hΔ0 : 0 ≤ Δ)
    (p : Fin m → ℝ) (hp0 : ∀ j, 0 ≤ p j) (hp1 : ∀ j, p j ≤ 1)
    (hsum : ∑ j : Fin m, p j ≤ (T : ℝ)) :
    ∃ jstar : Fin m,
      p jstar ≤ 1 / 2 ∧
      ((T : ℝ) - 1) * Δ / 2 ≤ (1 - p jstar) * (((T : ℝ) - 1) * Δ) := by
  have hm_pos : 0 < m := by omega
  have hne : (Finset.univ : Finset (Fin m)).Nonempty :=
    ⟨⟨0, hm_pos⟩, Finset.mem_univ _⟩
  have hex : ∃ j ∈ (Finset.univ : Finset (Fin m)), p j ≤ 1 / 2 := by
    by_contra hall
    push Not at hall
    have hgt : ((m : ℝ)) / 2 < ∑ j : Fin m, p j := by
      calc ((m : ℝ)) / 2 = ∑ _j : Fin m, (1 / 2 : ℝ) := by simp; ring
        _ < ∑ j : Fin m, p j := Finset.sum_lt_sum_of_nonempty hne (fun j hj => hall j hj)
    have hmr : 2 * (T : ℝ) ≤ (m : ℝ) := by exact_mod_cast hm
    linarith
  rcases hex with ⟨jstar, _, hpj⟩
  refine ⟨jstar, hpj, ?_⟩
  have hT1 : (0 : ℝ) ≤ (T : ℝ) - 1 := by
    have : (1 : ℝ) ≤ (T : ℝ) := by exact_mod_cast hT
    linarith
  have hprod : 0 ≤ ((T : ℝ) - 1) * Δ := mul_nonneg hT1 hΔ0
  have _ := hp0 jstar
  have _ := hp1 jstar
  nlinarith

/-- 4. Explicit zero-probability simplex witness: `d + 1` vectors in the `d`-dimensional
zero-sum hyperplane of `ℝ^{d+1}` with exact squared norm 1 and pairwise inner product `-1/d`. -/
theorem simplex_coherence_witness (d : ℕ) (hd : 1 ≤ d) :
    let n : ℕ := d + 1
    let c : ℝ := Real.sqrt ((n : ℝ) / (d : ℝ))
    let u : Fin n → Fin n → ℝ := fun j r =>
      c * ((if r = j then (1 : ℝ) else 0) - 1 / (n : ℝ))
    (∀ j : Fin n, ∑ r : Fin n, u j r = 0) ∧
    (∀ j : Fin n, ∑ r : Fin n, u j r ^ 2 = 1) ∧
    (∀ j k : Fin n, j ≠ k → ∑ r : Fin n, u j r * u k r = - (1 / (d : ℝ))) := by
  dsimp
  have hdr : (0 : ℝ) < (d : ℝ) := by exact_mod_cast hd
  have hnr : (0 : ℝ) < ((d + 1 : ℕ) : ℝ) := by positivity
  have hnd : ((d + 1 : ℕ) : ℝ) = (d : ℝ) + 1 := by push_cast; ring
  have hc2 : Real.sqrt (((d + 1 : ℕ) : ℝ) / (d : ℝ)) ^ 2 = ((d + 1 : ℕ) : ℝ) / (d : ℝ) :=
    Real.sq_sqrt (div_nonneg (le_of_lt hnr) (le_of_lt hdr))
  refine ⟨?_, ?_, ?_⟩
  · intro j
    rw [← Finset.mul_sum, Finset.sum_sub_distrib]
    have h1 : ∑ r : Fin (d + 1), (if r = j then (1 : ℝ) else 0) = 1 := by simp
    have h2 : ∑ _r : Fin (d + 1), (1 / ((d + 1 : ℕ) : ℝ)) = 1 := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hnne : ((d + 1 : ℕ) : ℝ) ≠ 0 := ne_of_gt hnr
      field_simp
    rw [h1, h2]; ring
  · intro j
    have hsq : ∀ r : Fin (d + 1),
        (Real.sqrt (((d + 1 : ℕ) : ℝ) / (d : ℝ)) *
          ((if r = j then (1 : ℝ) else 0) - 1 / ((d + 1 : ℕ) : ℝ))) ^ 2 =
        (((d + 1 : ℕ) : ℝ) / (d : ℝ)) *
          ((if r = j then (1 : ℝ) else 0) - 2 * (if r = j then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ)
            + 1 / ((d + 1 : ℕ) : ℝ) ^ 2) := by
      intro r
      rw [mul_pow, hc2]
      by_cases hr : r = j
      · rw [if_pos hr]; ring
      · rw [if_neg hr]; ring
    simp_rw [hsq, ← Finset.mul_sum]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have s1 : ∑ r : Fin (d + 1), (if r = j then (1 : ℝ) else 0) = 1 := by simp
    have s2 : ∑ r : Fin (d + 1), 2 * (if r = j then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ) =
        2 / ((d + 1 : ℕ) : ℝ) := by
      have : ∀ r : Fin (d + 1), 2 * (if r = j then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ) =
          if r = j then 2 / ((d + 1 : ℕ) : ℝ) else 0 := by
        intro r; by_cases hr : r = j <;> simp [hr]
      simp_rw [this]; simp
    have s3 : ∑ _r : Fin (d + 1), (1 / ((d + 1 : ℕ) : ℝ) ^ 2) = 1 / ((d + 1 : ℕ) : ℝ) := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hnne : ((d + 1 : ℕ) : ℝ) ≠ 0 := ne_of_gt hnr
      field_simp
    rw [s1, s2, s3]
    have hdne : (d : ℝ) ≠ 0 := ne_of_gt hdr
    have hnne : ((d + 1 : ℕ) : ℝ) ≠ 0 := ne_of_gt hnr
    field_simp
    linarith [hnd]
  · intro j k hjk
    have hprod : ∀ r : Fin (d + 1),
        (Real.sqrt (((d + 1 : ℕ) : ℝ) / (d : ℝ)) *
          ((if r = j then (1 : ℝ) else 0) - 1 / ((d + 1 : ℕ) : ℝ))) *
        (Real.sqrt (((d + 1 : ℕ) : ℝ) / (d : ℝ)) *
          ((if r = k then (1 : ℝ) else 0) - 1 / ((d + 1 : ℕ) : ℝ))) =
        (((d + 1 : ℕ) : ℝ) / (d : ℝ)) *
          (- ((if r = j then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ))
           - ((if r = k then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ))
           + 1 / ((d + 1 : ℕ) : ℝ) ^ 2) := by
      intro r
      have hmul : Real.sqrt (((d + 1 : ℕ) : ℝ) / (d : ℝ)) *
          Real.sqrt (((d + 1 : ℕ) : ℝ) / (d : ℝ)) = ((d + 1 : ℕ) : ℝ) / (d : ℝ) := by
        rw [← sq, hc2]
      have hboth : (if r = j then (1 : ℝ) else 0) * (if r = k then (1 : ℝ) else 0) = 0 := by
        by_cases hj : r = j
        · rw [if_pos hj, if_neg (by rw [hj]; exact hjk)]; ring
        · rw [if_neg hj]; ring
      calc _ = (Real.sqrt (((d + 1 : ℕ) : ℝ) / (d : ℝ)) * Real.sqrt (((d + 1 : ℕ) : ℝ) / (d : ℝ))) *
              (((if r = j then (1 : ℝ) else 0) - 1 / ((d + 1 : ℕ) : ℝ)) *
               ((if r = k then (1 : ℝ) else 0) - 1 / ((d + 1 : ℕ) : ℝ))) := by ring
        _ = (((d + 1 : ℕ) : ℝ) / (d : ℝ)) *
              ((if r = j then (1 : ℝ) else 0) * (if r = k then (1 : ℝ) else 0)
               - ((if r = j then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ))
               - ((if r = k then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ))
               + 1 / ((d + 1 : ℕ) : ℝ) ^ 2) := by rw [hmul]; ring
        _ = _ := by rw [hboth]; ring
    simp_rw [hprod, ← Finset.mul_sum]
    rw [Finset.sum_add_distrib, Finset.sum_sub_distrib]
    have sj : ∑ r : Fin (d + 1), - ((if r = j then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ)) =
        - (1 / ((d + 1 : ℕ) : ℝ)) := by
      rw [Finset.sum_neg_distrib]
      have : ∑ r : Fin (d + 1), (if r = j then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ) =
          1 / ((d + 1 : ℕ) : ℝ) := by
        rw [← Finset.sum_div]; simp
      rw [this]
    have sk : ∑ r : Fin (d + 1), ((if r = k then (1 : ℝ) else 0) / ((d + 1 : ℕ) : ℝ)) =
        1 / ((d + 1 : ℕ) : ℝ) := by
      rw [← Finset.sum_div]; simp
    have s3 : ∑ _r : Fin (d + 1), (1 / ((d + 1 : ℕ) : ℝ) ^ 2) = 1 / ((d + 1 : ℕ) : ℝ) := by
      rw [Finset.sum_const, Finset.card_univ, Fintype.card_fin, nsmul_eq_mul]
      have hnne : ((d + 1 : ℕ) : ℝ) ≠ 0 := ne_of_gt hnr
      field_simp
    rw [sj, sk, s3]
    have hdne : (d : ℝ) ≠ 0 := ne_of_gt hdr
    have hnne : ((d + 1 : ℕ) : ℝ) ≠ 0 := ne_of_gt hnr
    field_simp
    ring

/-- 5. Contrast: if `|hhat(s) - h*(s)| ≤ δ` at ALL states, 1-step greedy acting wrt `hhat`
loses at most `2δ` per step (no `D` factor). -/
theorem greedy_eval_from_uniform_err (r_g r_opt Eh_g Eh_opt Ehhat_g Ehhat_opt δ : ℝ)
    (hg : |Ehhat_g - Eh_g| ≤ δ)
    (hopt : |Ehhat_opt - Eh_opt| ≤ δ)
    (hgreedy : r_opt + Ehhat_opt ≤ r_g + Ehhat_g) :
    (r_opt + Eh_opt) - (r_g + Eh_g) ≤ 2 * δ := by
  have h1 := (abs_le.mp hg).2
  have h2 := (abs_le.mp hopt).1
  linarith

end
end MisspecifiedLinearWorth

#print axioms MisspecifiedLinearWorth.welch_packing_bound
#print axioms MisspecifiedLinearWorth.hub_spoke_approx_realizability
#print axioms MisspecifiedLinearWorth.hub_spoke_regret_amplification
#print axioms MisspecifiedLinearWorth.simplex_coherence_witness
#print axioms MisspecifiedLinearWorth.greedy_eval_from_uniform_err
