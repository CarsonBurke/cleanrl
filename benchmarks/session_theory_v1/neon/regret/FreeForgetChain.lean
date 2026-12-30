import Mathlib.Tactic
import Mathlib.Analysis.InnerProductSpace.Projection.Basic

/-!
# Free-Forgetting Chain Break (Item 297) and Stagewise Telescoping Identity

Formalizes the two exact results of Item 297 in Lean 4 (zero `sorry`, standard axioms only):

1. **The Free-Forgetting Chain (`L >= 2`, `alpha : ℝ`, budget `B = 1`, fixed rank-1 read `c = e_0`):**
   Rows arrive sequentially:
     z_t = e_t + alpha e_{t+1}   (0 <= t < L - 1),
     z_{L-1} = e_{L-1}.
   - **Myopic 285-bill compression (`B = 1`):** Keeps `v_0 = z_0` and updates
       v_{t+1} = v_t - ((v_t · z_{t+1}) / (z_{t+1} · z_{t+1})) • z_{t+1}.
     We prove:
     (a) At every step `1 <= t <= L - 1`, `v_t in span(v_{t-1}, z_t)`, `v_t · e_0 = 1`, and
         `v_t · z_t = 0` (so `v_t / ||v_t||` is the exact orthogonal projection of `e_0` onto
         `span(v_{t-1}, z_t)`), while the dropped unit direction `u_t = z_t / ||z_t||` has
         **exact 285-bill `(e_0 · u_t)^2 = 0` at every single drop**.
     (b) Exact closed-form squared norm and final posterior error for all `L >= 2`, `alpha : ℝ`:
           ||v_{L-1}||^2 = 1 + alpha^6 (1 - q^{L-2}) / (1 + alpha^2 + alpha^4),
           err(L, alpha) = 1 - 1 / ||v_{L-1}||^2
                         = alpha^6 (1 - q^{L-2}) / (1 + alpha^2 + alpha^4 + alpha^6 (1 - q^{L-2})),
         where `q = alpha^2 / (1 + alpha^2)^2`.
     (c) Concrete values (`L = 2 -> 0`, `L = 3, alpha = 1 -> 1 / 5`) and error arbitrarily close to 1
         as `alpha -> +infinity` for `L = 3` (and every `L >= 3`).
   - **One-reading (`B = 1`) lookahead elimination ending with exact error 0:**
       w_0 = z_0,   w_{t+1} = w_t - (-1)^t alpha^{t+1} z_{t+1}
     stays strictly in `span(w_t, z_{t+1})` (budget `B = 1`) and ends at `w_{L-1} = e_0`,
     achieving exact final error `0`.

2. **Exact Backward-Optimal Stagewise Telescoping Identity:**
   In any real Hilbert space `H` with bounded linear operators `L0, P : H →L[ℝ] H`, a decreasing
   chain of closed subspaces `A (j + 1) ≤ A j` with orthogonal projections `A j |>.starProjection`,
   exact Bellman recursion `Q 0 = 0`, `Q (m + 1) = r + P (Q m)`, and stagewise `L_j`-optimal fits `Qhat`:
     ||L_0 (Q_k - Qhat_k)||^2
       = ||(I - P_{A_0}) L_0 Q_k||^2 + sum_{j=1}^{k-1} ||(P_{A_{j-1}} - P_{A_j}) L_0 P^j Q_{k-j}||^2.
   In particular, when `A j = A 0` for all `j < k`, every excess term vanishes (zero compounding).
-/

namespace FreeForgetChain
open BigOperators
noncomputable section

/-! ## Section 1: The Free-Forgetting Chain (`B = 1`, `c = e_0`) -/

/-- Standard Euclidean inner product on ℝ^L. -/
def dotL {L : ℕ} (x y : Fin L → ℝ) : ℝ := ∑ i : Fin L, x i * y i

/-- Squared Euclidean norm on ℝ^L. -/
def normSqL {L : ℕ} (x : Fin L → ℝ) : ℝ := dotL x x

/-- Standard basis vector e_j in ℝ^L (0 if j >= L). -/
def basisE (L : ℕ) (j : ℕ) : Fin L → ℝ := fun i => if i.val = j then 1 else 0

/-- Chain row z_t in ℝ^L: e_t + alpha e_{t+1} for t < L - 1, and e_{L-1} for t = L - 1. -/
def zChain (L : ℕ) (α : ℝ) (t : ℕ) : Fin L → ℝ :=
  if t + 1 < L then fun i => basisE L t i + α * basisE L (t + 1) i
  else basisE L t

/-- Target vector c = e_0 in ℝ^L. -/
def targetC (L : ℕ) : Fin L → ℝ := basisE L 0

/-- Exact unnormalized myopic 285-bill sequence v_t in ℝ^L (normalized by e_0 · v_t = 1). -/
def v285 (L : ℕ) (α : ℝ) : ℕ → (Fin L → ℝ)
  | 0 => zChain L α 0
  | t + 1 =>
    let v := v285 L α t
    let z := zChain L α (t + 1)
    let coeff := dotL v z / normSqL z
    fun i => v i - coeff * z i

/-- Contraction parameter q(alpha) = alpha^2 / (1 + alpha^2)^2. -/
def qParam (α : ℝ) : ℝ := α ^ 2 / (1 + α ^ 2) ^ 2

/-- Last active coordinate a_t = (-1)^t * alpha^(t+1) / (1 + alpha^2)^t of v285 at index t+1. -/
def lastCoord (α : ℝ) (t : ℕ) : ℝ := (-1 : ℝ) ^ t * α ^ (t + 1) / (1 + α ^ 2) ^ t

private lemma one_add_sq_pos (α : ℝ) : 0 < 1 + α ^ 2 := by positivity

private lemma dotL_basisE_left {L : ℕ} {j : ℕ} (hj : j < L) (x : Fin L → ℝ) :
    dotL (basisE L j) x = x ⟨j, hj⟩ := by
  simp only [dotL, basisE]
  rw [Finset.sum_eq_single ⟨j, hj⟩]
  · simp
  · intro i _ hne
    have : i.val ≠ j := fun h => hne (Fin.ext h)
    simp [this]
  · intro h; exact absurd (Finset.mem_univ _) h

private lemma dotL_basisE_right {L : ℕ} {j : ℕ} (hj : j < L) (x : Fin L → ℝ) :
    dotL x (basisE L j) = x ⟨j, hj⟩ := by
  have hcomm : dotL x (basisE L j) = dotL (basisE L j) x := by
    simp only [dotL]; refine Finset.sum_congr rfl fun i _ => mul_comm _ _
  rw [hcomm, dotL_basisE_left hj]

private lemma zChain_interior {L : ℕ} (α : ℝ) {t : ℕ} (ht : t + 1 < L) :
    zChain L α t = fun i => basisE L t i + α * basisE L (t + 1) i := by
  simp [zChain, ht]

private lemma zChain_last {L : ℕ} (α : ℝ) (hL : 1 ≤ L) :
    zChain L α (L - 1) = basisE L (L - 1) := by
  have hnot : ¬(L - 1 + 1 < L) := by omega
  simp [zChain, hnot]

private lemma dotL_zChain_interior {L : ℕ} (α : ℝ) {t : ℕ} (ht : t + 1 < L) (x : Fin L → ℝ) :
    dotL x (zChain L α t) = x ⟨t, by omega⟩ + α * x ⟨t + 1, ht⟩ := by
  have ht0 : t < L := by omega
  rw [zChain_interior α ht]
  simp only [dotL, mul_add, Finset.sum_add_distrib]
  have h1 : ∑ i : Fin L, x i * basisE L t i = x ⟨t, ht0⟩ := dotL_basisE_right ht0 x
  have h2 : ∑ i : Fin L, x i * (α * basisE L (t + 1) i) = α * x ⟨t + 1, ht⟩ := by
    have hmul : (∑ i : Fin L, x i * (α * basisE L (t + 1) i)) =
        α * dotL x (basisE L (t + 1)) := by
      simp only [dotL, Finset.mul_sum]; refine Finset.sum_congr rfl fun i _ => by ring
    rw [hmul, dotL_basisE_right ht x]
  linarith

private lemma normSqL_zChain_interior {L : ℕ} (α : ℝ) {t : ℕ} (ht : t + 1 < L) :
    normSqL (zChain L α t) = 1 + α ^ 2 := by
  unfold normSqL
  rw [dotL_zChain_interior α ht, zChain_interior α ht]
  simp only [basisE]
  simp
  ring

private lemma normSqL_zChain_last {L : ℕ} (α : ℝ) (hL : 1 ≤ L) :
    normSqL (zChain L α (L - 1)) = 1 := by
  have hlt : L - 1 < L := by omega
  rw [normSqL, zChain_last α hL, dotL_basisE_right hlt]
  simp [basisE]

private lemma normSqL_sub_smul {L : ℕ} (v z : Fin L → ℝ) (c : ℝ) :
    normSqL (fun i => v i - c * z i) = normSqL v - 2 * c * dotL v z + c ^ 2 * normSqL z := by
  simp only [normSqL, dotL]
  have hsum : ∀ i : Fin L, (v i - c * z i) * (v i - c * z i) =
      v i * v i - 2 * c * (v i * z i) + c ^ 2 * (z i * z i) := fun i => by ring
  simp_rw [hsum, Finset.sum_add_distrib, Finset.sum_sub_distrib, ← Finset.mul_sum]

private lemma dotL_sub_smul_right {L : ℕ} (v z : Fin L → ℝ) (c : ℝ) :
    dotL (fun i => v i - c * z i) z = dotL v z - c * normSqL z := by
  simp only [dotL, normSqL]
  have hsum : ∀ i : Fin L, (v i - c * z i) * z i = v i * z i - c * (z i * z i) := fun i => by ring
  simp_rw [hsum, Finset.sum_sub_distrib, ← Finset.mul_sum]

private lemma geom_sum_shift (q : ℝ) (hq : 1 - q ≠ 0) (m : ℕ) :
    (∑ k ∈ Finset.range m, q ^ (k + 1)) = q * (1 - q ^ m) / (1 - q) := by
  have h2 : (∑ k ∈ Finset.range m, q ^ k) * (1 - q) = 1 - q ^ m := by
    induction m with
    | zero => simp
    | succ n ihn =>
      rw [Finset.sum_range_succ, add_mul, ihn]
      ring
  have h1 : (∑ k ∈ Finset.range m, q ^ (k + 1)) = q * ∑ k ∈ Finset.range m, q ^ k := by
    rw [Finset.mul_sum]; refine Finset.sum_congr rfl fun k _ => by ring
  rw [h1, eq_div_iff hq, mul_assoc, h2]

/-- Explicit coordinate characterization of v285 for t < L - 1. -/
private lemma v285_coords_and_norm {L : ℕ} (α : ℝ) (hL : 2 ≤ L) :
    ∀ t : ℕ, ∀ (ht : t + 1 < L),
      v285 L α t ⟨0, by omega⟩ = 1 ∧
      v285 L α t ⟨t + 1, ht⟩ = lastCoord α t ∧
      (∀ i : Fin L, t + 1 < i.val → v285 L α t i = 0) ∧
      normSqL (v285 L α t) = (1 + α ^ 2) * (1 - ∑ m ∈ Finset.range t, qParam α ^ (m + 1)) := by
  intro t
  induction t with
  | zero =>
    intro ht
    refine ⟨?_, ?_, ?_, ?_⟩
    · simp [v285, zChain_interior α ht, basisE]
    · simp [v285, zChain_interior α ht, basisE, lastCoord]
    · intro i hi
      simp only [v285, zChain_interior α ht, basisE]
      have h0i : i.val ≠ 0 := by omega
      have h1i : i.val ≠ 1 := by omega
      simp [h0i, h1i]
    · simp only [v285, Finset.range_zero, Finset.sum_empty, sub_zero, mul_one]
      exact normSqL_zChain_interior α ht
  | succ k ih =>
    intro ht
    have hk_lt : k + 1 < L := by omega
    obtain ⟨h0k, hlastk, hzerok, hnormk⟩ := ih hk_lt
    have h1a : 0 < 1 + α ^ 2 := one_add_sq_pos α
    have hk2_zero : v285 L α k ⟨k + 2, ht⟩ = 0 := hzerok ⟨k + 2, ht⟩ (by simp)
    have hdot_vz : dotL (v285 L α k) (zChain L α (k + 1)) = lastCoord α k := by
      rw [dotL_zChain_interior α ht, hlastk, hk2_zero]
      ring
    have hnorm_z : normSqL (zChain L α (k + 1)) = 1 + α ^ 2 :=
      normSqL_zChain_interior α ht
    have hcoeff : dotL (v285 L α k) (zChain L α (k + 1)) / normSqL (zChain L α (k + 1)) =
        lastCoord α k / (1 + α ^ 2) := by
      rw [hdot_vz, hnorm_z]
    refine ⟨?_, ?_, ?_, ?_⟩
    · change v285 L α k ⟨0, by omega⟩ - _ * zChain L α (k + 1) ⟨0, by omega⟩ = 1
      have hz0 : zChain L α (k + 1) ⟨0, by omega⟩ = 0 := by
        rw [zChain_interior α ht]; simp [basisE]
      rw [h0k, hz0]; ring
    · change v285 L α k ⟨k + 2, ht⟩ -
          (dotL (v285 L α k) (zChain L α (k + 1)) / normSqL (zChain L α (k + 1))) *
          zChain L α (k + 1) ⟨k + 2, ht⟩ = lastCoord α (k + 1)
      rw [hk2_zero, hcoeff]
      have hz2 : zChain L α (k + 1) ⟨k + 2, ht⟩ = α := by
        rw [zChain_interior α ht]
        simp [basisE]
      rw [hz2]
      simp only [lastCoord, pow_succ]
      field_simp [h1a.ne']
      ring
    · intro i hi
      change v285 L α k i - _ * zChain L α (k + 1) i = 0
      have hvi : v285 L α k i = 0 := hzerok i (by omega)
      have hzi : zChain L α (k + 1) i = 0 := by
        rw [zChain_interior α ht]
        simp only [basisE]
        have h1 : i.val ≠ k + 1 := by omega
        have h2 : i.val ≠ k + 2 := by omega
        simp [h1, h2]
      rw [hvi, hzi]; ring
    · have hpyth : normSqL (v285 L α (k + 1)) =
          normSqL (v285 L α k) -
          (dotL (v285 L α k) (zChain L α (k + 1))) ^ 2 / normSqL (zChain L α (k + 1)) := by
        set v := v285 L α k
        set z := zChain L α (k + 1)
        have hnz : normSqL z ≠ 0 := by rw [hnorm_z]; exact h1a.ne'
        change normSqL (fun i => v i - (dotL v z / normSqL z) * z i) = _
        rw [normSqL_sub_smul]
        field_simp [hnz]
        ring
      rw [hpyth, hnormk, hdot_vz, hnorm_z, Finset.sum_range_succ]
      have hqterm : lastCoord α k ^ 2 / (1 + α ^ 2) = (1 + α ^ 2) * qParam α ^ (k + 1) := by
        simp only [lastCoord, qParam, div_pow, mul_pow]
        have hneg : ((-1 : ℝ) ^ k) ^ 2 = 1 := by rw [← pow_mul, mul_comm, pow_mul]; norm_num
        rw [hneg, one_mul]
        have hpow_a : (α ^ (k + 1)) ^ 2 = (α ^ 2) ^ (k + 1) := by rw [← pow_mul, ← pow_mul, mul_comm]
        have hpow_b : ((1 + α ^ 2) ^ k) ^ 2 = (1 + α ^ 2) ^ (2 * k) := by rw [← pow_mul, mul_comm]
        have hpow_c : ((1 + α ^ 2) ^ 2) ^ (k + 1) = (1 + α ^ 2) ^ (2 * k + 2) := by
          rw [← pow_mul]; ring_nf
        rw [hpow_a, hpow_b, hpow_c]
        field_simp [h1a.ne']
        ring
      rw [hqterm]
      ring

/-- Theorem 1 (Zero 285-bill at every drop):
    For every L >= 2 and every step 1 <= t <= L - 1:
    1. v285 t lies in span(v285 (t-1), z_t) with e_0 · v285 t = 1 and v285 t · z_t = 0
       (so v285 t / ||v285 t|| is the exact projection of e_0 onto span(v285 (t-1), z_t));
    2. the dropped direction z_t is orthogonal to v285 t AND to e_0, so its exact 285-bill
       (e_0 · z_t)^2 / ||z_t||^2 is identically 0 at every drop. -/
theorem chain_285_zero_bill_every_step {L : ℕ} (α : ℝ) (hL : 2 ≤ L) :
    ∀ t : ℕ, 1 ≤ t → t < L →
      let v_now := v285 L α t
      let z_now := zChain L α t
      0 < normSqL z_now ∧
      dotL (targetC L) v_now = 1 ∧
      dotL v_now z_now = 0 ∧
      (dotL (targetC L) z_now) ^ 2 / normSqL z_now = 0 := by
  intro t ht1 htL
  obtain ⟨k, rfl⟩ : ∃ k, t = k + 1 := ⟨t - 1, by omega⟩
  have h1a : 0 < 1 + α ^ 2 := one_add_sq_pos α
  have hnz : 0 < normSqL (zChain L α (k + 1)) := by
    by_cases hlast : k + 1 + 1 < L
    · rw [normSqL_zChain_interior α hlast]; exact h1a
    · have hk : k + 1 = L - 1 := by omega
      rw [hk, normSqL_zChain_last α (by omega)]; norm_num
  have hdot_cz : dotL (targetC L) (zChain L α (k + 1)) = 0 := by
    simp only [targetC]
    rw [dotL_basisE_left (by omega : 0 < L)]
    by_cases hlast : k + 1 + 1 < L
    · rw [zChain_interior α hlast]; simp [basisE]
    · have hk : k + 1 = L - 1 := by omega
      rw [hk, zChain_last α (by omega)]
      simp only [basisE]
      have hne : (0 : ℕ) ≠ L - 1 := by omega
      simp [hne]
  have hdot_cv : dotL (targetC L) (v285 L α (k + 1)) = 1 := by
    simp only [targetC]
    rw [dotL_basisE_left (by omega : 0 < L)]
    by_cases hlast : k + 1 + 1 < L
    · exact (v285_coords_and_norm α hL (k + 1) hlast).1
    · have hk_prev : k + 1 < L := by omega
      have h0k := (v285_coords_and_norm α hL k hk_prev).1
      change v285 L α k ⟨0, by omega⟩ - _ * zChain L α (k + 1) ⟨0, by omega⟩ = 1
      have hz0 : zChain L α (k + 1) ⟨0, by omega⟩ = 0 := by
        simpa only [targetC, dotL_basisE_left (by omega : 0 < L)] using hdot_cz
      rw [h0k, hz0]; ring
  have hdot_vz0 : dotL (v285 L α (k + 1)) (zChain L α (k + 1)) = 0 := by
    set v := v285 L α k
    set z := zChain L α (k + 1)
    change dotL (fun i => v i - (dotL v z / normSqL z) * z i) z = 0
    rw [dotL_sub_smul_right]
    field_simp [hnz.ne']
    ring
  refine ⟨hnz, hdot_cv, hdot_vz0, ?_⟩
  rw [hdot_cz]; simp

/-- Theorem 2 (Exact closed-form final error of myopic 285-bill on the chain):
    For ALL L >= 2 and ALL α : ℝ, with q = α^2 / (1 + α^2)^2:
      ||v_{L-1}||^2 = 1 + α^6 (1 - q^{L-2}) / (1 + α^2 + α^4)
    and exact final posterior variance 1 - (e_0 · v_{L-1})^2 / ||v_{L-1}||^2 is
      α^6 (1 - q^{L-2}) / (1 + α^2 + α^4 + α^6 (1 - q^{L-2})). -/
theorem chain_285_exact_final_error {L : ℕ} (α : ℝ) (hL : 2 ≤ L) :
    let v_end := v285 L α (L - 1)
    let q := qParam α
    let A := α ^ 6 * (1 - q ^ (L - 2))
    normSqL v_end = 1 + A / (1 + α ^ 2 + α ^ 4) ∧
    1 - (dotL (targetC L) v_end) ^ 2 / normSqL v_end = A / (1 + α ^ 2 + α ^ 4 + A) := by
  intro v_end q A
  obtain ⟨m, rfl⟩ : ∃ m, L = m + 2 := ⟨L - 2, by omega⟩
  have hprev := v285_coords_and_norm (L := m + 2) α (by omega) m (by omega)
  have h1a : 0 < 1 + α ^ 2 := one_add_sq_pos α
  have hpoly : 0 < 1 + α ^ 2 + α ^ 4 := by positivity
  have hnorm_zlast : normSqL (zChain (m + 2) α (m + 1)) = 1 := by
    have h := normSqL_zChain_last (L := m + 2) α (by omega)
    simpa only [show m + 2 - 1 = m + 1 from rfl] using h
  have hdot_vlast : dotL (v285 (m + 2) α m) (zChain (m + 2) α (m + 1)) = lastCoord α m := by
    have hz : zChain (m + 2) α (m + 1) = basisE (m + 2) (m + 1) := by
      have h := zChain_last (L := m + 2) α (by omega)
      simpa only [show m + 2 - 1 = m + 1 from rfl] using h
    rw [hz, dotL_basisE_right (by omega : m + 1 < m + 2)]
    exact hprev.2.1
  have hpyth : normSqL (v285 (m + 2) α (m + 1)) =
      normSqL (v285 (m + 2) α m) - lastCoord α m ^ 2 := by
    set v := v285 (m + 2) α m
    set z := zChain (m + 2) α (m + 1)
    have hcoeff : dotL v z / normSqL z = lastCoord α m := by rw [hdot_vlast, hnorm_zlast, div_one]
    change normSqL (fun i => v i - (dotL v z / normSqL z) * z i) = _
    rw [hcoeff, normSqL_sub_smul, hdot_vlast, hnorm_zlast]
    ring
  have h1q : 1 - q = (1 + α ^ 2 + α ^ 4) / (1 + α ^ 2) ^ 2 := by
    simp only [q, qParam]; field_simp [h1a.ne']; ring
  have h1q_pos : 0 < 1 - q := by rw [h1q]; positivity
  have hgeom : (∑ k ∈ Finset.range m, q ^ (k + 1)) = q * (1 - q ^ m) / (1 - q) :=
    geom_sum_shift q h1q_pos.ne' m
  have hlast_sq : lastCoord α m ^ 2 = (1 + α ^ 2) ^ 2 * q ^ (m + 1) := by
    simp only [lastCoord, q, qParam, div_pow, mul_pow]
    have hneg : ((-1 : ℝ) ^ m) ^ 2 = 1 := by rw [← pow_mul, mul_comm, pow_mul]; norm_num
    rw [hneg, one_mul]
    have hpa : (α ^ (m + 1)) ^ 2 = (α ^ 2) ^ (m + 1) := by rw [← pow_mul, ← pow_mul, mul_comm]
    have hpb : ((1 + α ^ 2) ^ m) ^ 2 = (1 + α ^ 2) ^ (2 * m) := by rw [← pow_mul, mul_comm]
    have hpc : ((1 + α ^ 2) ^ 2) ^ (m + 1) = (1 + α ^ 2) ^ (2 * m + 2) := by
      rw [← pow_mul]; ring_nf
    rw [hpa, hpb, hpc]
    field_simp [h1a.ne']
    ring
  have hnorm_exact : normSqL v_end = 1 + A / (1 + α ^ 2 + α ^ 4) := by
    have hve : v_end = v285 (m + 2) α (m + 1) := rfl
    rw [hve, hpyth, hprev.2.2.2, hgeom, hlast_sq]
    have hA : A = α ^ 6 * (1 - q ^ m) := rfl
    rw [hA]
    have hqm : q ^ (m + 1) = q * q ^ m := by ring
    rw [hqm, h1q]
    simp only [q, qParam]
    field_simp [h1a.ne', hpoly.ne']
    ring
  have hdot_c : dotL (targetC (m + 2)) v_end = 1 :=
    (chain_285_zero_bill_every_step α (by omega) (m + 1) (by omega) (by omega)).2.1
  have hq_le : q ≤ 1 := by
    simp only [q, qParam]
    rw [div_le_one (sq_pos_of_pos h1a)]
    nlinarith [sq_nonneg α]
  have hq_nn : 0 ≤ q := by simp only [q, qParam]; positivity
  have hqm_le : q ^ m ≤ 1 := pow_le_one₀ hq_nn hq_le
  have hA_nn : 0 ≤ A := by
    have : A = α ^ 6 * (1 - q ^ m) := rfl
    rw [this]
    exact mul_nonneg (by positivity) (by linarith)
  have hden_pos : 0 < 1 + α ^ 2 + α ^ 4 + A := by linarith
  refine ⟨hnorm_exact, ?_⟩
  rw [hdot_c, hnorm_exact]
  field_simp [hpoly.ne', hden_pos.ne']
  ring

/-- Concrete instances and error arbitrarily close to 1 (approaching total failure as α → ∞). -/
theorem chain_285_concrete_and_unbounded :
    (1 - (dotL (targetC 2) (v285 2 1 1)) ^ 2 / normSqL (v285 2 1 1) = 0) ∧
    (1 - (dotL (targetC 3) (v285 3 1 2)) ^ 2 / normSqL (v285 3 1 2) = 1 / 5) ∧
    (∀ eps : ℝ, 0 < eps → ∃ α : ℝ,
      1 - eps < 1 - (dotL (targetC 3) (v285 3 α 2)) ^ 2 / normSqL (v285 3 α 2)) := by
  refine ⟨?_, ?_, ?_⟩
  · have h := (chain_285_exact_final_error (L := 2) 1 (by omega)).2
    simpa [qParam] using h
  · have h := (chain_285_exact_final_error (L := 3) 1 (by omega)).2
    norm_num [qParam] at h
    exact h
  · intro eps heps
    set α := max 2 (2 / eps + 1)
    have hα : 2 ≤ α := le_max_left _ _
    have hα_eps : 2 / eps + 1 ≤ α := le_max_right _ _
    have hα_pos : 0 < α := by linarith
    refine ⟨α, ?_⟩
    have h := (chain_285_exact_final_error (L := 3) α (by omega)).2
    rw [h]
    have h1a : 0 < 1 + α ^ 2 := one_add_sq_pos α
    have hpoly : 0 < 1 + α ^ 2 + α ^ 4 := by positivity
    have h1q : 1 - qParam α = (1 + α ^ 2 + α ^ 4) / (1 + α ^ 2) ^ 2 := by
      simp only [qParam]; field_simp [h1a.ne']; ring
    have hsimp : α ^ 6 * (1 - qParam α ^ (3 - 2)) /
        (1 + α ^ 2 + α ^ 4 + α ^ 6 * (1 - qParam α ^ (3 - 2))) =
        α ^ 6 / ((1 + α ^ 2) ^ 2 + α ^ 6) := by
      have h32 : 3 - 2 = 1 := rfl
      rw [h32, pow_one, h1q]
      have hd1 : 0 < (1 + α ^ 2) ^ 2 + α ^ 6 := by positivity
      field_simp [h1a.ne', hpoly.ne', hd1.ne']
    rw [hsimp]
    have hd : 0 < (1 + α ^ 2) ^ 2 + α ^ 6 := by positivity
    rw [lt_div_iff₀ hd]
    have hsq_bound : (1 + α ^ 2) ^ 2 ≤ 2 * α ^ 4 := by nlinarith [sq_nonneg (α ^ 2 - 2)]
    have hα_gt : 2 < eps * α := by
      have h1 : 2 / eps < α := by linarith
      have h2 := (div_lt_iff₀ heps).mp h1
      linarith
    have hα5 : 2 * α ^ 4 < eps * α ^ 5 := by nlinarith [pow_pos hα_pos 4]
    have hα6 : 2 * α ^ 4 < eps * α ^ 6 := by nlinarith [pow_pos hα_pos 4]
    nlinarith [sq_nonneg (1 + α ^ 2)]

/-- Lookahead one-reading (B = 1) Gaussian elimination sequence on the SAME chain:
    w_0 = z_0,   w_{t+1} = w_t - (-1)^t α^{t+1} z_{t+1}. -/
def wLookahead (L : ℕ) (α : ℝ) : ℕ → (Fin L → ℝ)
  | 0 => zChain L α 0
  | t + 1 =>
    let w := wLookahead L α t
    let z := zChain L α (t + 1)
    fun i => w i - ((-1 : ℝ) ^ t * α ^ (t + 1)) * z i

/-- Theorem 3 (One reading `B = 1` ends with EXACT error 0):
    At every step t < L - 1, wLookahead L α t = e_0 + (-1)^t α^{t+1} e_{t+1} (in span(w_{t-1}, z_t));
    at the final step t = L - 1, wLookahead L α (L - 1) = e_0, giving exact posterior error 0. -/
theorem chain_lookahead_B1_zero_error {L : ℕ} (α : ℝ) (hL : 2 ≤ L) :
    (∀ t : ℕ, t + 1 < L →
      wLookahead L α t = fun i => basisE L 0 i + ((-1 : ℝ) ^ t * α ^ (t + 1)) * basisE L (t + 1) i) ∧
    wLookahead L α (L - 1) = targetC L ∧
    1 - (dotL (targetC L) (wLookahead L α (L - 1))) ^ 2 / normSqL (wLookahead L α (L - 1)) = 0 := by
  have hind : ∀ t : ℕ, t + 1 < L →
      wLookahead L α t = fun i => basisE L 0 i + ((-1 : ℝ) ^ t * α ^ (t + 1)) * basisE L (t + 1) i := by
    intro t
    induction t with
    | zero =>
      intro ht
      ext i
      simp [wLookahead, zChain_interior α ht]
    | succ k ih =>
      intro ht
      ext i
      have hprev := ih (by omega)
      change wLookahead L α k i - ((-1 : ℝ) ^ k * α ^ (k + 1)) * zChain L α (k + 1) i = _
      rw [hprev, zChain_interior α ht]
      simp only [pow_succ]
      ring
  have hend : wLookahead L α (L - 1) = targetC L := by
    obtain ⟨m, rfl⟩ : ∃ m, L = m + 2 := ⟨L - 2, by omega⟩
    have hprev := hind m (by omega)
    have hz : zChain (m + 2) α (m + 1) = basisE (m + 2) (m + 1) := by
      have h := zChain_last (L := m + 2) α (by omega)
      simpa only [show m + 2 - 1 = m + 1 from rfl] using h
    ext i
    change wLookahead (m + 2) α m i - ((-1 : ℝ) ^ m * α ^ (m + 1)) * zChain (m + 2) α (m + 1) i = _
    rw [hprev, hz]
    simp only [targetC]
    ring
  refine ⟨hind, hend, ?_⟩
  rw [hend]
  have h1 : dotL (targetC L) (targetC L) = 1 := by
    simp only [targetC]
    rw [dotL_basisE_left (by omega : 0 < L)]
    simp [basisE]
  simp only [normSqL, h1]
  norm_num


/-! ## Section 2: Exact Backward-Optimal Stagewise Telescoping Identity -/

section Telescoping

variable {H : Type*} [NormedAddCommGroup H] [InnerProductSpace ℝ H]

/-- Orthogonal projection onto a complete subspace `S ≤ H` as a continuous linear map `H →L[ℝ] H`. -/
def orthProj (S : Submodule ℝ H) [S.HasOrthogonalProjection] : H →L[ℝ] H :=
  S.starProjection

private lemma orthProj_mem (S : Submodule ℝ H) [S.HasOrthogonalProjection] (x : H) :
    orthProj S x ∈ S := S.starProjection_apply_mem x

private lemma orthProj_sub_mem_orth (S : Submodule ℝ H) [S.HasOrthogonalProjection] (x : H) :
    x - orthProj S x ∈ Sᗮ := S.sub_starProjection_mem_orthogonal x

private lemma orthProj_eq_self (S : Submodule ℝ H) [S.HasOrthogonalProjection] {x : H} (hx : x ∈ S) :
    orthProj S x = x := S.starProjection_eq_self_iff.mpr hx

private lemma orthProj_comp_of_le {S T : Submodule ℝ H}
    [S.HasOrthogonalProjection] [T.HasOrthogonalProjection] (hST : S ≤ T) (x : H) :
    orthProj S (orthProj T x) = orthProj S x := by
  have hdiff : x - orthProj T x ∈ Sᗮ :=
    Submodule.orthogonal_le hST (orthProj_sub_mem_orth T x)
  have hzero : orthProj S (x - orthProj T x) = 0 :=
    (S.starProjection_apply_eq_zero_iff).mpr hdiff
  rw [map_sub] at hzero
  exact (sub_eq_zero.mp hzero).symm

private lemma pythagoras_orthProj (S : Submodule ℝ H) [S.HasOrthogonalProjection] (x : H) :
    ‖x‖ ^ 2 = ‖x - orthProj S x‖ ^ 2 + ‖orthProj S x‖ ^ 2 := by
  have horth : inner ℝ (orthProj S x) (x - orthProj S x) = 0 :=
    (Submodule.mem_orthogonal S (x - orthProj S x)).mp (orthProj_sub_mem_orth S x)
      (orthProj S x) (orthProj_mem S x)
  have hsum : x = orthProj S x + (x - orthProj S x) := by abel
  conv_lhs => rw [hsum]
  rw [norm_add_sq_real, horth]
  ring

/-- Recursive backward-optimal operators L_0 = L0, L_{j+1} = P_{A_j} ∘ L0 ∘ P^{j+1}. -/
def stageOp (L0 P : H →L[ℝ] H) (A : ℕ → Submodule ℝ H)
    [∀ j, (A j).HasOrthogonalProjection] : ℕ → (H →L[ℝ] H)
  | 0 => L0
  | j + 1 => (orthProj (A j)).comp (L0.comp (P ^ (j + 1)))

/-- Exact backward-optimal stagewise Pythagorean telescoping identity (Item 297):
    For any real Hilbert space H, bounded linear operators L0, P, decreasing chain of complete
    subspaces A (j + 1) ≤ A j, exact Bellman sequence Q 0 = 0, Q (m + 1) = r + P (Q m), and
    stagewise L_j-optimal projections Qhat (k - j) satisfying
      L_j (Qhat (k - j)) = P_{A_j} (L_j (r + P (Qhat (k - j - 1))))   (0 <= j < k),
      Qhat 0 = 0,
    we have for every k >= 1:
      ‖L_0 (Q_k - Qhat_k)‖^2
        = ‖(I - P_{A_0}) L_0 Q_k‖^2
          + ∑ j ∈ Finset.Ico 1 k, ‖(P_{A_{j-1}} - P_{A_j}) L_0 P^j Q_{k - j}‖^2. -/
theorem stagewise_telescoping_identity
    (L0 P : H →L[ℝ] H) (r : H)
    (A : ℕ → Submodule ℝ H) [∀ j, (A j).HasOrthogonalProjection]
    (hdec : ∀ j, A (j + 1) ≤ A j)
    (Q Qhat : ℕ → H)
    (hQ0 : Q 0 = 0) (hQrec : ∀ m, Q (m + 1) = r + P (Q m))
    (hQh0 : Qhat 0 = 0)
    (k : ℕ) (hk : 1 ≤ k)
    (hopt : ∀ j, j < k →
      stageOp L0 P A j (Qhat (k - j)) =
        orthProj (A j) (stageOp L0 P A j (r + P (Qhat (k - j - 1))))) :
    ‖L0 (Q k - Qhat k)‖ ^ 2 =
      ‖L0 (Q k) - orthProj (A 0) (L0 (Q k))‖ ^ 2 +
      ∑ j ∈ Finset.Ico 1 k,
        ‖orthProj (A (j - 1)) (L0 ((P ^ j) (Q (k - j)))) -
          orthProj (A j) (L0 ((P ^ j) (Q (k - j))))‖ ^ 2 := by
  have hstep : ∀ j, j < k →
      ‖stageOp L0 P A j (Q (k - j) - Qhat (k - j))‖ ^ 2 =
        ‖stageOp L0 P A j (Q (k - j)) - orthProj (A j) (stageOp L0 P A j (Q (k - j)))‖ ^ 2 +
        ‖stageOp L0 P A (j + 1) (Q (k - j - 1) - Qhat (k - j - 1))‖ ^ 2 := by
    intro j hj
    set x := stageOp L0 P A j (Q (k - j) - Qhat (k - j))
    have hpyth := pythagoras_orthProj (A j) x
    have hqhat_in : stageOp L0 P A j (Qhat (k - j)) ∈ A j := by
      rw [hopt j hj]; exact orthProj_mem (A j) _
    have hproj_qhat : orthProj (A j) (stageOp L0 P A j (Qhat (k - j))) =
        stageOp L0 P A j (Qhat (k - j)) :=
      orthProj_eq_self (A j) hqhat_in
    have hperp_eq : x - orthProj (A j) x =
        stageOp L0 P A j (Q (k - j)) - orthProj (A j) (stageOp L0 P A j (Q (k - j))) := by
      simp only [x, map_sub, hproj_qhat]
      abel
    have hkj : k - j = (k - j - 1) + 1 := by omega
    have hbell : Q (k - j) = r + P (Q (k - j - 1)) := by
      conv_lhs => rw [hkj]
      exact hQrec (k - j - 1)
    have hpar_eq : orthProj (A j) x =
        stageOp L0 P A (j + 1) (Q (k - j - 1) - Qhat (k - j - 1)) := by
      have h1 : orthProj (A j) x =
          orthProj (A j) (stageOp L0 P A j (P (Q (k - j - 1) - Qhat (k - j - 1)))) := by
        have hsub : orthProj (A j) (stageOp L0 P A j (Q (k - j) - Qhat (k - j))) =
            orthProj (A j) (stageOp L0 P A j (r + P (Q (k - j - 1)))) -
            orthProj (A j) (stageOp L0 P A j (r + P (Qhat (k - j - 1)))) := by
          rw [map_sub, map_sub, hproj_qhat, hopt j hj, hbell]
        rw [show x = stageOp L0 P A j (Q (k - j) - Qhat (k - j)) from rfl, hsub]
        simp only [map_add, map_sub]
        abel
      rw [h1]
      cases j with
      | zero =>
        simp [stageOp, pow_one]
      | succ m =>
        simp only [stageOp, ContinuousLinearMap.comp_apply]
        rw [orthProj_comp_of_le (hdec m)]
        have hp : (P ^ (m + 1)) (P (Q (k - (m + 1) - 1) - Qhat (k - (m + 1) - 1))) =
            (P ^ (m + 2)) (Q (k - (m + 1) - 1) - Qhat (k - (m + 1) - 1)) := by
          rw [pow_succ]; rfl
        rw [hp]
    rw [hpyth, hperp_eq, hpar_eq]
  have htail : ∀ d : ℕ, d ≤ k - 1 →
      ‖stageOp L0 P A (k - 1 - d) (Q (d + 1) - Qhat (d + 1))‖ ^ 2 =
        ∑ j ∈ Finset.Ico (k - 1 - d) k,
          ‖stageOp L0 P A j (Q (k - j)) - orthProj (A j) (stageOp L0 P A j (Q (k - j)))‖ ^ 2 := by
    intro d
    induction d with
    | zero =>
      intro _
      have hs := hstep (k - 1) (by omega)
      have h1 : k - (k - 1) = 1 := by omega
      rw [h1] at hs
      simp only [Nat.sub_self, hQ0, hQh0, sub_self, map_zero, norm_zero, zero_pow two_ne_zero, add_zero] at hs
      have hico : Finset.Ico (k - 1 - 0) k = {k - 1} := by
        ext j; simp only [Finset.mem_Ico, Finset.mem_singleton]; omega
      rw [hico, Finset.sum_singleton]
      simpa only [Nat.sub_zero, h1] using hs
    | succ m ihm =>
      intro hm
      have hidx : k - 1 - (m + 1) < k := by omega
      have hs := hstep (k - 1 - (m + 1)) hidx
      have hsub1 : k - (k - 1 - (m + 1)) = m + 2 := by omega
      have hsucc : k - 1 - (m + 1) + 1 = k - 1 - m := by omega
      have hstep' :
          ‖stageOp L0 P A (k - 1 - (m + 1)) (Q (m + 2) - Qhat (m + 2))‖ ^ 2 =
            ‖stageOp L0 P A (k - 1 - (m + 1)) (Q (m + 2)) -
              orthProj (A (k - 1 - (m + 1))) (stageOp L0 P A (k - 1 - (m + 1)) (Q (m + 2)))‖ ^ 2 +
            ‖stageOp L0 P A (k - 1 - m) (Q (m + 1) - Qhat (m + 1))‖ ^ 2 := by
        simpa only [hsub1, hsucc, show m + 2 - 1 = m + 1 from rfl] using hs
      have hico : Finset.Ico (k - 1 - (m + 1)) k =
          insert (k - 1 - (m + 1)) (Finset.Ico (k - 1 - m) k) := by
        ext j; simp only [Finset.mem_Ico, Finset.mem_insert]; omega
      have hnotmem : k - 1 - (m + 1) ∉ Finset.Ico (k - 1 - m) k := by
        simp only [Finset.mem_Ico]; omega
      rw [show m + 1 + 1 = m + 2 from rfl, hstep', ihm (by omega), hico,
          Finset.sum_insert hnotmem, hsub1]
  have hfull := htail (k - 1) le_rfl
  have hz0 : k - 1 - (k - 1) = 0 := by omega
  have hzk : k - 1 + 1 = k := by omega
  rw [hz0, hzk] at hfull
  have hsplit : Finset.Ico 0 k = insert 0 (Finset.Ico 1 k) := by
    ext j; simp only [Finset.mem_Ico, Finset.mem_insert]; omega
  have h0not : (0 : ℕ) ∉ Finset.Ico 1 k := by simp
  rw [hsplit, Finset.sum_insert h0not, Nat.sub_zero] at hfull
  simp only [stageOp] at hfull
  rw [hfull]
  congr 1
  refine Finset.sum_congr rfl fun j hj => ?_
  have hj1 : 1 ≤ j := (Finset.mem_Ico.mp hj).1
  obtain ⟨m, rfl⟩ : ∃ m, j = m + 1 := ⟨j - 1, by omega⟩
  simp only [ContinuousLinearMap.comp_apply, Nat.add_sub_cancel]
  rw [orthProj_comp_of_le (hdec m)]

/-- Corollary (Zero compounding when A_j = A_0 for all j < k):
    Every excess sum term vanishes, achieving the exact LUCK floor ‖(I - P_{A_0}) L_0 Q_k‖^2. -/
theorem stagewise_zero_compounding
    (L0 P : H →L[ℝ] H) (r : H)
    (A : ℕ → Submodule ℝ H) [∀ j, (A j).HasOrthogonalProjection]
    (hconst : ∀ j, A j = A 0)
    (Q Qhat : ℕ → H)
    (hQ0 : Q 0 = 0) (hQrec : ∀ m, Q (m + 1) = r + P (Q m))
    (hQh0 : Qhat 0 = 0)
    (k : ℕ) (hk : 1 ≤ k)
    (hopt : ∀ j, j < k →
      stageOp L0 P A j (Qhat (k - j)) =
        orthProj (A j) (stageOp L0 P A j (r + P (Qhat (k - j - 1))))) :
    ‖L0 (Q k - Qhat k)‖ ^ 2 = ‖L0 (Q k) - orthProj (A 0) (L0 (Q k))‖ ^ 2 := by
  have hdec : ∀ j, A (j + 1) ≤ A j := fun j => by rw [hconst (j + 1), hconst j]
  rw [stagewise_telescoping_identity L0 P r A hdec Q Qhat hQ0 hQrec hQh0 k hk hopt]
  have hsum0 : ∑ j ∈ Finset.Ico 1 k,
      ‖orthProj (A (j - 1)) (L0 ((P ^ j) (Q (k - j)))) -
        orthProj (A j) (L0 ((P ^ j) (Q (k - j))))‖ ^ 2 = 0 := by
    refine Finset.sum_eq_zero fun j _ => ?_
    have hproj_eq : orthProj (A (j - 1)) = orthProj (A j) := by
      ext x
      have h1 : A (j - 1) = A j := by rw [hconst (j - 1), hconst j]
      have hle1 : A (j - 1) ≤ A j := h1.le
      have hle2 : A j ≤ A (j - 1) := h1.ge
      have ha : orthProj (A (j - 1)) x ∈ A j := hle1 (orthProj_mem (A (j - 1)) x)
      have hb : x - orthProj (A (j - 1)) x ∈ (A j)ᗮ :=
        Submodule.orthogonal_le hle2 (orthProj_sub_mem_orth (A (j - 1)) x)
      have hzero : orthProj (A j) (x - orthProj (A (j - 1)) x) = 0 :=
        ((A j).starProjection_apply_eq_zero_iff).mpr hb
      have hself : orthProj (A j) (orthProj (A (j - 1)) x) = orthProj (A (j - 1)) x :=
        orthProj_eq_self (A j) ha
      rw [map_sub, hself] at hzero
      exact (sub_eq_zero.mp hzero).symm
    rw [hproj_eq, sub_self, norm_zero, sq, zero_mul]
  rw [hsum0, add_zero]

end Telescoping

/-- Concrete non-vacuity witness for `stagewise_telescoping_identity` on `H = ℝ` with `k = 2`,
    `A 0 = ⊤`, `A (j + 1) = ⊥`, showing a strictly nonzero compounding term (`1 = 0 + 1`). -/
theorem stagewise_telescoping_nonvacuous :
    let L0 : ℝ →L[ℝ] ℝ := ContinuousLinearMap.id ℝ ℝ
    let P : ℝ →L[ℝ] ℝ := ContinuousLinearMap.id ℝ ℝ
    let A : ℕ → Submodule ℝ ℝ := fun j => if j = 0 then ⊤ else ⊥
    let Q : ℕ → ℝ := fun m => (m : ℝ)
    let Qhat : ℕ → ℝ := fun m => if m ≤ 1 then 0 else 1
    ‖L0 (Q 2 - Qhat 2)‖ ^ 2 = 1 ∧
    ‖L0 (Q 2) - orthProj (A 0) (L0 (Q 2))‖ ^ 2 = 0 ∧
    (∑ j ∈ Finset.Ico 1 2,
      ‖orthProj (A (j - 1)) (L0 ((P ^ j) (Q (2 - j)))) -
        orthProj (A j) (L0 ((P ^ j) (Q (2 - j))))‖ ^ 2) = 1 ∧
    ‖L0 (Q 2 - Qhat 2)‖ ^ 2 =
      ‖L0 (Q 2) - orthProj (A 0) (L0 (Q 2))‖ ^ 2 +
        ∑ j ∈ Finset.Ico 1 2,
          ‖orthProj (A (j - 1)) (L0 ((P ^ j) (Q (2 - j)))) -
            orthProj (A j) (L0 ((P ^ j) (Q (2 - j))))‖ ^ 2 := by
  intro L0 P A Q Qhat
  let r : ℝ := 1
  have htop : ∀ x : ℝ, orthProj (⊤ : Submodule ℝ ℝ) x = x := fun x =>
    orthProj_eq_self ⊤ trivial
  have hbot : ∀ x : ℝ, orthProj (⊥ : Submodule ℝ ℝ) x = 0 := fun x =>
    (Submodule.mem_bot ℝ).mp (orthProj_mem ⊥ x)
  have hdec : ∀ j, A (j + 1) ≤ A j := fun j => by
    simp only [A, Nat.succ_ne_zero, ↓reduceIte]; exact bot_le
  have hopt : ∀ j, j < 2 →
      stageOp L0 P A j (Qhat (2 - j)) =
        orthProj (A j) (stageOp L0 P A j (r + P (Qhat (2 - j - 1)))) := by
    intro j hj
    interval_cases j
    · simp only [stageOp, A, ↓reduceIte, L0, P, Qhat, r, ContinuousLinearMap.id_apply]
      rw [htop]; norm_num
    · simp only [stageOp, A, one_ne_zero, ↓reduceIte, L0, P, Qhat, r,
        ContinuousLinearMap.comp_apply, ContinuousLinearMap.id_apply]
      rw [hbot, htop]
      norm_num
  have hid := stagewise_telescoping_identity L0 P r A hdec Q Qhat (by simp [Q])
    (fun m => by simp [Q, r, P]; ring) (by simp [Qhat]) 2 (by omega) hopt
  refine ⟨?_, ?_, ?_, hid⟩
  · simp [L0, Q, Qhat]; norm_num
  · simp only [A, ↓reduceIte, L0, Q, ContinuousLinearMap.id_apply]
    rw [htop]; simp
  · have hico : Finset.Ico 1 2 = {1} := rfl
    rw [hico, Finset.sum_singleton]
    simp only [A, Nat.sub_self, ↓reduceIte, one_ne_zero, L0, P, Q, pow_one,
      ContinuousLinearMap.id_apply]
    rw [htop, hbot]; norm_num

end
end FreeForgetChain

#print axioms FreeForgetChain.chain_285_zero_bill_every_step
#print axioms FreeForgetChain.chain_285_exact_final_error
#print axioms FreeForgetChain.chain_285_concrete_and_unbounded
#print axioms FreeForgetChain.chain_lookahead_B1_zero_error
#print axioms FreeForgetChain.stagewise_telescoping_identity
#print axioms FreeForgetChain.stagewise_zero_compounding
#print axioms FreeForgetChain.stagewise_telescoping_nonvacuous
