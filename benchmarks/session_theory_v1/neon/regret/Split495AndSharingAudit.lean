import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Algebra.BigOperators.Ring.Finset
import Mathlib.Basic.Real.Basic
import Mathlib.Tactic.Linarith
import Mathlib.Tactic.NormNum
import Mathlib.Tactic.Ring

/-!
Formalization of item 495 (3-part split + Jensen for max of straight lines) and the sharing side
of `E[V*_0 - H_0]` via 485's restricted row-span test (`d8adf340`):
1. `split_495_telescoping`: Exact 3-part identity on a finite horizon `m` with `H_pre m = 0`:
   `V*_0 - ∑ R = (V*_0 - H_pre 0) + ∑ (H_pre - H_post) + ∑ (H_post - R - H_pre')`.
2. `max_linear_jensen_nonneg`: Exact Jensen inequality `P_g * H(β_g) ≤ ∑_{i ∈ g} p_i * H(b_i)`
   for `H(b) = max_{k : Fin K} <b, α_k>` when `P_g * β_g = ∑_{i ∈ g} p_i * b_i` (`p_i ≥ 0`),
   proving term 2 of 495 is always nonnegative.
3. `row_span_485_sound_and_silent`: Restricted 485 test on a law family `P`:
   (a) If `F = Lᵀ c`, then `∑_y c(y) (Lp)(y) = ∑_λ F(λ) p(λ)` for every prior `p` on `P`.
   (b) If two laws `p1, p2` on `P` give identical `Lp` but different `F·p`, no score `c` exists.
4. `sharing_479_one_vs_two_lived_doors`:
   (a) Hard sharing (`q = 1`, 1 lived door): `c(y) = y` identifies unlived Door 2 exactly.
   (b) Unknown `q ∈ [0, 1]`, 1 lived door (`μ = 1/2`): `shared` and `indep` give identical
       record law `(1/2, 1/2)` while Door 2 after `y_1 = 1` pays `1` vs `1/2` (silence).
   (c) Exchangeable binary triple (stronger than `(q, μ)` — holds for EVERY exchangeable triple!):
       linear score `c(match) = 1`, `c(mismatch) = 1/4` matches the unconditional expected pay
       of `π_3` on all count strata `S ∈ {0, 1, 2, 3}` (and for all `(q, μ)`).
5. `unverified_membership_and_cold_start_silence`:
   (a) `all 3 shared` vs `only 1&2 shared, 3 indep fair` induce identical 2-door records
       `(1/2, 1/2, 0)` while `π_3` pays `1` vs `1/2` (always guesses since `y_1 = y_2` always!).
   (b) 465 cold-start: safe-only lived records (`1` for every law) leave unlived options silent.
-/

namespace Split495AndSharingAudit
open Finset
noncomputable section

/-- 1. Exact 3-part split of item 495 (telescoping), plus nonnegativity of term 3 under closure. -/
theorem split_495_telescoping (m : ℕ) (V0 : ℝ) (H_pre H_post R : ℕ → ℝ)
    (hend : H_pre m = 0) :
    (V0 - ∑ t ∈ range m, R t =
      (V0 - H_pre 0) +
      ∑ t ∈ range m, (H_pre t - H_post t) +
      ∑ t ∈ range m, (H_post t - R t - H_pre (t + 1))) ∧
    ((∀ t < m, R t + H_pre (t + 1) ≤ H_post t) →
      0 ≤ ∑ t ∈ range m, (H_post t - R t - H_pre (t + 1))) := by
  have htel : ∀ n, ∑ t ∈ range n, (H_pre t - H_post t) +
      ∑ t ∈ range n, (H_post t - R t - H_pre (t + 1)) =
      H_pre 0 - H_pre n - ∑ t ∈ range n, R t := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [sum_range_succ, sum_range_succ, sum_range_succ]
      linarith
  constructor
  · have hm := htel m
    rw [hend] at hm
    linarith
  · intro hclose
    refine sum_nonneg (fun t ht => ?_)
    have h := hclose t (mem_range.mp ht)
    linarith

/-- 2. Exact Jensen inequality for a max of straight lines `H(b) = max_{k : Fin K} <b, α_k>`:
For any group `I_g` of pre-drop beliefs `b i` with nonnegative masses `p i ≥ 0` and honest
merged belief `P_g * β_g ω = ∑_{i ∈ I_g} p i * b i ω` (`P_g ≥ 0`),
`P_g * H(β_g) ≤ ∑_{i ∈ I_g} p i * H(b i)`. -/
theorem max_linear_jensen_nonneg
    {I Ω : Type*} [Fintype Ω] (Ig : Finset I) {K : ℕ} (hK : 0 < K)
    (p : I → ℝ) (b : I → Ω → ℝ) (α : Fin K → Ω → ℝ)
    (Pg : ℝ) (βg : Ω → ℝ)
    (hp : ∀ i ∈ Ig, 0 ≤ p i)
    (hβ : ∀ ω, Pg * βg ω = ∑ i ∈ Ig, p i * b i ω) :
    let U : Finset (Fin K) := univ
    have hU : U.Nonempty := ⟨⟨0, hK⟩, mem_univ _⟩
    let H : (Ω → ℝ) → ℝ := fun u => U.sup' hU (fun k => ∑ ω : Ω, u ω * α k ω)
    Pg * H βg ≤ ∑ i ∈ Ig, p i * H (b i) := by
  dsimp
  have hU : (univ : Finset (Fin K)).Nonempty := ⟨⟨0, hK⟩, mem_univ _⟩
  obtain ⟨kstar, _, hkstar⟩ :=
    exists_mem_eq_sup' hU (fun k : Fin K => ∑ ω : Ω, βg ω * α k ω)
  rw [hkstar]
  have hlin : Pg * ∑ ω : Ω, βg ω * α kstar ω =
      ∑ i ∈ Ig, p i * ∑ ω : Ω, b i ω * α kstar ω := by
    calc Pg * ∑ ω : Ω, βg ω * α kstar ω
        = ∑ ω : Ω, (Pg * βg ω) * α kstar ω := by
            rw [mul_sum]
            refine sum_congr rfl (fun ω _ => by ring)
      _ = ∑ ω : Ω, (∑ i ∈ Ig, p i * b i ω) * α kstar ω :=
            sum_congr rfl (fun ω _ => by rw [hβ ω])
      _ = ∑ ω : Ω, ∑ i ∈ Ig, p i * (b i ω * α kstar ω) := by
            refine sum_congr rfl (fun ω _ => ?_)
            rw [sum_mul]
            refine sum_congr rfl (fun i _ => by ring)
      _ = ∑ i ∈ Ig, ∑ ω : Ω, p i * (b i ω * α kstar ω) := sum_comm
      _ = ∑ i ∈ Ig, p i * ∑ ω : Ω, b i ω * α kstar ω :=
            sum_congr rfl (fun i _ => (mul_sum _ _ _).symm)
  rw [hlin]
  refine sum_le_sum (fun i hi => ?_)
  have hle : ∑ ω : Ω, b i ω * α kstar ω ≤
      univ.sup' hU (fun k : Fin K => ∑ ω : Ω, b i ω * α k ω) :=
    le_sup' (f := fun k : Fin K => ∑ ω : Ω, b i ω * α k ω) (mem_univ kstar)
  exact mul_le_mul_of_nonneg_left hle (hp i hi)

/-- 3. Restricted 485 row-span test on an allowed law family `Λ`:
(a) Soundness: `F = Lᵀ c` yields an exact unbiased linear score on lived records for every `p`.
(b) Silence: if `p1, p2` have identical `Lp` and different `F · p`, NO score `c` exists. -/
theorem row_span_485_sound_and_silent
    {Y Λ : Type*} [Fintype Y] [Fintype Λ]
    (L : Y → Λ → ℝ) (F : Λ → ℝ) :
    (∀ c : Y → ℝ, (∀ lam, F lam = ∑ y : Y, c y * L y lam) →
      ∀ p : Λ → ℝ, ∑ y : Y, c y * (∑ lam : Λ, L y lam * p lam) = ∑ lam : Λ, F lam * p lam) ∧
    (∀ p1 p2 : Λ → ℝ,
      (∀ y : Y, ∑ lam : Λ, L y lam * p1 lam = ∑ lam : Λ, L y lam * p2 lam) →
      (∑ lam : Λ, F lam * p1 lam ≠ ∑ lam : Λ, F lam * p2 lam) →
      ¬ ∃ c : Y → ℝ, ∀ lam, F lam = ∑ y : Y, c y * L y lam) := by
  have hsound : ∀ c : Y → ℝ, (∀ lam, F lam = ∑ y : Y, c y * L y lam) →
      ∀ p : Λ → ℝ, ∑ y : Y, c y * (∑ lam : Λ, L y lam * p lam) = ∑ lam : Λ, F lam * p lam := by
    intro c hc p
    calc ∑ y : Y, c y * ∑ lam : Λ, L y lam * p lam
        = ∑ y : Y, ∑ lam : Λ, (c y * L y lam) * p lam := by
            refine sum_congr rfl (fun y _ => ?_)
            rw [mul_sum]
            refine sum_congr rfl (fun lam _ => by ring)
      _ = ∑ lam : Λ, ∑ y : Y, (c y * L y lam) * p lam := sum_comm
      _ = ∑ lam : Λ, (∑ y : Y, c y * L y lam) * p lam :=
            sum_congr rfl (fun lam _ => (sum_mul _ _ _).symm)
      _ = ∑ lam : Λ, F lam * p lam :=
            sum_congr rfl (fun lam _ => by rw [← hc lam])
  refine ⟨hsound, ?_⟩
  intro p1 p2 hLp hne ⟨c, hc⟩
  have h1 := hsound c hc p1
  have h2 := hsound c hc p2
  have heq : ∑ y : Y, c y * ∑ lam : Λ, L y lam * p1 lam =
      ∑ y : Y, c y * ∑ lam : Λ, L y lam * p2 lam :=
    sum_congr rfl (fun y _ => by rw [hLp y])
  exact hne (by linarith)

/-- 4. Exact small sums for 479 sharing (unlived Door 2 / Door 3, safe pay `3/4`):
(a) Hard sharing (`q = 1`, 1 lived door): `c(y) = y` matches Door 2 `(0, 1)` on `{(0,0), (1,1)}`.
(b) Unknown `q`, 1 lived door (`μ = 1/2`): `shared` and `indep` both give `(1/2, 1/2)` on `y_1 ∈ {0, 1}`,
    while policy `guess Door 2 = y_1` pays `1` vs `1/2` — NO linear score `(c0, c1)` fits both!
(c) Exchangeable binary triple (2 lived doors, unlived Door 3): linear score `c(match) = 1`,
    `c(mismatch) = 1/4` matches the unconditional expected pay of `π_3` ("match if y1=y2, else
    safe 3/4") on EVERY exchangeable binary triple (`S ∈ {0, 3}` pays `1`, `S ∈ {1, 2}` has
    match prob `1/3` giving pay `0` and mismatch prob `2/3` giving safe `3/4`, mean `1/2` =
    `(1 + 2*(1/4))/3`), and in particular for all `(q, μ)` (`(5 + 3q)/8` at `μ = 1/2`). -/
theorem sharing_479_one_vs_two_lived_doors (q μ p03 p12 : ℝ) :
    -- (a) Hard sharing: c(0)=0, c(1)=1 fits both shared worlds
    ((0 : ℝ) * 1 + 1 * 0 = 0 ∧ (0 : ℝ) * 0 + 1 * 1 = 1) ∧
    -- (b) Unknown q, 1 lived door: no linear score (c0, c1) fits both shared (1) and indep (1/2)
    (¬ ∃ c0 c1 : ℝ, (1 / 2 : ℝ) * c0 + (1 / 2) * c1 = 1 ∧ (1 / 2 : ℝ) * c0 + (1 / 2) * c1 = 1 / 2) ∧
    -- (c1) General exchangeable binary triple (prob p03 on S∈{0,3}, p12 on S∈{1,2})
    (p03 * 1 + p12 * ((1 / 3 : ℝ) * 1 + (2 / 3) * (1 / 4)) =
     p03 * 1 + p12 * ((1 / 3 : ℝ) * 0 + (2 / 3) * (3 / 4))) ∧
    -- (c2) Specializing to (q, μ) model
    (let p_11 := q * μ + (1 - q) * μ ^ 2
     let p_00 := q * (1 - μ) + (1 - q) * (1 - μ) ^ 2
     let p_ne := 2 * (1 - q) * μ * (1 - μ)
     let pay_door3 :=
       (q * μ + (1 - q) * μ ^ 3) +
       (q * (1 - μ) + (1 - q) * (1 - μ) ^ 3) +
       (3 / 4 : ℝ) * p_ne
     1 * p_11 + 1 * p_00 + (1 / 4 : ℝ) * p_ne = pay_door3 ∧
     (3 / 4 < (5 + 3 * q) / 8 ↔ 1 / 3 < q) ∧
     ((5 + 3 * (1 / 2 : ℝ)) / 8 = 13 / 16)) := by
  dsimp
  refine ⟨⟨by norm_num, by norm_num⟩, ?_, by ring, by ring, ?_, by norm_num⟩
  · rintro ⟨c0, c1, h1, h2⟩
    linarith
  · constructor <;> intro h <;> linarith

/-- 5. Exact silence when Door-3 membership is unverified OR at 465 cold start:
(a) `all 3 shared` vs `only 1&2 shared, 3 indep fair` give identical 2-door record law `(1/2, 1/2, 0)`
    while `π_3` always guesses (since `y_1 = y_2` always) and pays `1` vs `1/2` — NO linear score
    on lived Doors 1&2 fits both!
(b) 465 cold start: safe-only record (mass `1` for every law) cannot separate `μ1 ≠ μ2`. -/
theorem unverified_membership_and_cold_start_silence (μ1 μ2 : ℝ) (hne : μ1 ≠ μ2) :
    (¬ ∃ c11 c00 cne : ℝ,
      (1 / 2 : ℝ) * c11 + (1 / 2) * c00 + 0 * cne = 1 ∧
      (1 / 2 : ℝ) * c11 + (1 / 2) * c00 + 0 * cne = 1 / 2) ∧
    (¬ ∃ csafe : ℝ, 1 * csafe = μ1 ∧ 1 * csafe = μ2) := by
  constructor
  · rintro ⟨c11, c00, cne, h1, h2⟩; linarith
  · rintro ⟨cs, h1, h2⟩; exact hne (by linarith)

end
end Split495AndSharingAudit

#print axioms Split495AndSharingAudit.split_495_telescoping
#print axioms Split495AndSharingAudit.max_linear_jensen_nonneg
#print axioms Split495AndSharingAudit.row_span_485_sound_and_silent
#print axioms Split495AndSharingAudit.sharing_479_one_vs_two_lived_doors
#print axioms Split495AndSharingAudit.unverified_membership_and_cold_start_silence
