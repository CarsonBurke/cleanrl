import BamdpFewKept

/-!
# A reading of `BamdpFewKept`

* `tail_true`: `arms_lose` with keys of length `s`. All squares of all keys come to `s² N`, so `T ≤ s² N`, and the agent is behind by `s N m / (m + 1) - (7 v + s²) / s`, at least of the order of `√(T N)`. So the root in `kept` is the truth for this agent, for a tail as thin as one likes, once `s² N` is some times `v`.
* `narrow`: the wide range isn't needed. It is enough that the top of the range told, and the size told, are above the truth by a part `ε`.
* `some_doubt`: with `m` rows, HOWEVER chosen, the doubts of `d` arms at right angles, squared, add up to `d - m` at least. So going back isn't about dropping the least row.
* `by_clock`: if the keys on offer are known and always the same, and no chance, `d` pays and a clock are enough, with no direction kept: behind by `d R`, whatever the tail. What was asked is read off the clock. So neither the tail nor `span_needs` puts a price on small memories.
* By hand and computed, not Lean: put the squares dropped, `Δ`, on the ridge, `(v + Δ) 1 + SᵀS`, with the mean solved from it and `S² (v + Δ)` for `S² v` in the doubt. The doubt is still never too small. On the same arms the share lost goes from `m / (m + 1)` to `m / (m + (S / (S - 1))²)`: far less if the size told is near the truth, still linear if it is above it (job 47912).
-/

set_option linter.unusedSectionVars false
set_option linter.unusedSimpArgs false
open Finset Matrix
namespace Bamdp
namespace UntilWrongKept
open Ladder
open LossyMemory hiding told
open Account hiding far
open HeldPlan FewKept

section Arms
variable {m : ℕ} {s v Y S lo R H : ℝ} {N : ℕ}

/-- The first arm pays `s`, the others nothing. No chance. -/
def thin (m : ℕ) (s : ℝ) : World (still m) Unit where
  p _ _ _ := 1
  pay _ a _ := if a = 0 then s else 0
  come _ _ _ := ()
  nn _ _ _ := zero_le_one
  one _ _ := by simp
  moves _ _ f := by simp [still]

/-- Their keys: at right angles, of length `s`. -/
def keys (m : ℕ) (s : ℝ) (_ : Unit) (a : Fin (m + 1)) : Fin (m + 1) → ℝ := Pi.single a s

lemma keys_sq (a : Fin (m + 1)) : keys m s () a ⬝ᵥ keys m s () a = s ^ 2 := by simp [keys, sq]

lemma more_keys (S : Matrix (Fin m) (Fin (m + 1)) ℝ) (a : Fin (m + 1)) : (more S (keys m s () a))ᵀ * more S (keys m s () a) = Sᵀ * S + diagonal (Pi.single a (s ^ 2)) := by
  have h : (more S (keys m s () a))ᵀ * more S (keys m s () a) = Sᵀ * S + vecMulVec (keys m s () a) (keys m s () a) := by
    ext x y
    exact (more_sum S (keys m s () a) fun r => r x * r y).trans (add_comm _ _)
  rw [h]; congr 1
  ext x y
  simp only [vecMulVec_apply, keys, diagonal_apply, Pi.single_apply]
  split_ifs <;> simp_all [sq]

/-- `drop_axis`, for length `s`. -/
lemma drop_keys {S : Matrix (Fin m) (Fin (m + 1)) ℝ} (hS : Sᵀ * S = diagonal (holds S)) (a : Fin (m + 1)) :
    let S' := drop (more S (keys m s () a))
    S'ᵀ * S' = diagonal (holds S') ∧ (∀ i, holds S' i = holds S i + (if i = a then s ^ 2 else 0) - lost (more S (keys m s () a))) ∧ size S' = size S + s ^ 2 - (m + 1) * lost (more S (keys m s () a)) := by
  intro S'
  set T := more S (keys m s () a) with hT
  set δ := lost T
  obtain ⟨h0, -, h2, h3, -⟩ := drop_spec T
  have form : ∀ {i : ℕ} (T : Matrix (Fin i) (Fin (m + 1)) ℝ) z, z ⬝ᵥ (Tᵀ * T) *ᵥ z = T *ᵥ z ⬝ᵥ T *ᵥ z := fun T z => by
    rw [← mulVec_mulVec, dotProduct_mulVec, ← mulVec_transpose, transpose_transpose]
  have tr : ∀ {i : ℕ} (T : Matrix (Fin i) (Fin (m + 1)) ℝ), (Tᵀ * T).trace = size T := fun T => by rw [trace_mul_comm]; rfl
  set Z := δ • (1 : Matrix (Fin (m + 1)) (Fin (m + 1)) ℝ) - Tᵀ * T + S'ᵀ * S' with hZ
  have hp : Z.PosSemidef := by
    refine Matrix.PosSemidef.of_dotProduct_mulVec_nonneg ?_ fun z => ?_
    · rw [Matrix.IsHermitian, conjTranspose_eq_transpose_of_trivial, hZ]; simp [transpose_mul]
    · rw [star_trivial, hZ, add_mulVec, sub_mulVec, smul_mulVec, one_mulVec, dotProduct_add, dotProduct_sub, dotProduct_smul, smul_eq_mul, form, form]
      have := h2 z; linarith
  have h5 : Z = 0 := hp.trace_eq_zero_iff.1 (by
    rw [hZ, trace_add, trace_sub, trace_smul, trace_one, tr, tr, Fintype.card_fin, smul_eq_mul]; push_cast; linarith)
  have h6 : S'ᵀ * S' = diagonal fun i => holds S i + (if i = a then s ^ 2 else 0) - δ := by
    have h7 : S'ᵀ * S' = Tᵀ * T - δ • 1 := by rw [← sub_eq_zero, ← h5, hZ]; abel
    rw [h7, hT, more_keys, hS, ← diagonal_one, ← diagonal_smul, diagonal_add, diagonal_sub]
    congr 1; ext i; simp [Pi.single_apply]
  have h8 : ∀ i, holds S' i = holds S i + (if i = a then s ^ 2 else 0) - δ := fun i => by rw [holds, h6, diagonal_apply_eq]
  refine ⟨by rw [h6]; congr 1; ext i; rw [h8], h8, ?_⟩
  have e : size T = s ^ 2 + size S := (more_sum S _ fun x => x ⬝ᵥ x).trans (by rw [keys_sq]; rfl)
  linarith

lemma width_keys (hv : 0 < v) {S : Matrix (Fin m) (Fin (m + 1)) ℝ} (hS : Sᵀ * S = diagonal (holds S)) (a) : keys m s () a ⬝ᵥ cov v S *ᵥ keys m s () a = s ^ 2 * (1 + holds S a / v)⁻¹ := by
  rw [cov_axis hv hS, keys]; simp; ring

lemma fit_keys (hv : 0 < v) (hs : 0 < s) {μ : Mem m (Fin (m + 1))} (F : Fit μ) (a : Fin (m + 1)) :
    Fit ((few m (keys m s) v 0 Y S lo R N).write μ () a (if a = 0 then s else 0)) ∧ ((few m (keys m s) v 0 Y S lo R N).write μ () a (if a = 0 then s else 0)).2.2 ≤ μ.2.2 + s ^ 2 / v := by
  have hw := width_keys (s := s) hv F.sq a
  have hc := cov_axis hv F.sq
  set q := (1 + holds μ.1 a / v)⁻¹ with hq
  have h1 : 1 ≤ 1 + holds μ.1 a / v := le_add_of_nonneg_right (div_nonneg (held_nonneg _ _) hv.le)
  have q0 : 0 < q := by positivity
  have q1 : q ≤ 1 := inv_le_one_of_one_le₀ h1
  have ht : told v μ.1 (keys m s () a) ≤ s ^ 2 / v := by
    rw [told, hw]
    have := Real.log_le_sub_one_of_pos (show 0 < 1 + s ^ 2 * q / v by positivity)
    have := div_le_div_of_nonneg_right (mul_le_of_le_one_right (sq_nonneg s) q1) hv.le
    linarith
  have hm : ∀ i, (μ.2.1 + ((if a = 0 then s else 0) - keys m s () a ⬝ᵥ μ.2.1) • Belief.gain v (cov v μ.1) (keys m s () a)) i = μ.2.1 i + if i = a then ((if a = 0 then (1 : ℝ) else 0) - μ.2.1 a) * (s ^ 2 * q / (v + s ^ 2 * q)) else 0 := fun i => by
    rw [Pi.add_apply, Pi.smul_apply, Belief.gain, Belief.spread, hw, Pi.smul_apply, hc, mulVec_diagonal, smul_eq_mul, smul_eq_mul]
    simp only [keys, single_dotProduct, Pi.single_apply]
    by_cases h : i = a
    · rw [ite_eq_left h, ite_eq_left h, h, ← hq]; split_ifs <;> ring
    · rw [ite_eq_right h, ite_eq_right h]; ring
  have k0 : 0 ≤ s ^ 2 * q / (v + s ^ 2 * q) := by positivity
  have k1 : s ^ 2 * q / (v + s ^ 2 * q) ≤ 1 := div_le_one_of_le₀ (by linarith) (by positivity)
  refine ⟨⟨(drop_keys F.sq a).1, ?_, ?_, fun i hi => ?_, add_nonneg F.nn (told_nonneg hv _ _)⟩, add_le_add_right ht _⟩
  · refine le_of_le_of_eq ?_ (hm 0).symm
    split_ifs with h h2
    · rw [← h]; have := mul_nonneg (sub_nonneg.2 F.hi) k0; linarith [F.lo]
    · exact absurd h.symm h2
    · linarith [F.lo]
  · refine le_of_eq_of_le (hm 0) ?_
    split_ifs with h h2
    · rw [← h]; have := mul_le_of_le_one_right (sub_nonneg.2 F.hi) k1; linarith
    · exact absurd h.symm h2
    · linarith [F.hi]
  · refine (hm i).trans ?_
    rw [F.no i hi, zero_add]
    split_ifs with h h2
    · exact absurd (h.trans h2) hi
    · rw [← h, F.no i hi]; ring
    · rfl

/-- If some other arm looks better whenever the good one is held by more than `H`, the good one is taken for one act in `m + 1`. -/
theorem goes_on (hv : 0 < v) (hs : 0 < s) (hH : 0 ≤ H)
    (back : ∀ μ : Mem m (Fin (m + 1)), Fit μ → μ.2.2 ≤ N * s ^ 2 / v → H < holds μ.1 0 → ∃ i, (few m (keys m s) v 0 Y S lo R N).hope μ () 0 < (few m (keys m s) v 0 Y S lo R N).hope μ () i) :
    earn ((thin m s).life (few m (keys m s) v 0 Y S lo R N)) (agent (still m) (few m (keys m s) v 0 Y S lo R N)) N ((), bare m _, bare m _) ≤ s * N / (m + 1) + (2 * H + v + s ^ 2) / s := by
  classical
  set I := few m (keys m s) v 0 Y S lo R N with hI
  set C := 2 * H + v + s ^ 2 with hC
  have key : ∀ n h, Some ((thin m s).life I) N ((), bare m _, bare m _) n h → Fit h.2.1 → Fit h.2.2 → h.2.1.2.2 ≤ (N - n) * s ^ 2 / v → holds h.2.1.1 0 ≤ C →
      s * earn ((thin m s).life I) (agent (still m) I) n h ≤ (n * s ^ 2 + size h.2.1.1) / (m + 1) + C - holds h.2.1.1 0 := by
    intro n
    induction n with
    | zero =>
      intro h _ _ _ _ h4
      have : 0 ≤ (((0 : ℕ) : ℝ) * s ^ 2 + size h.2.1.1) / (m + 1) := by have := size_nonneg h.2.1.1; positivity
      simp only [earn]; linarith
    | succ n ih =>
      intro h hh h1 h2 h3 h4
      set a := agent (still m) I n h with ha
      have hs' := hh.next (a := a) (o := ()) trivial (show (0 : ℝ) < 1 from one_pos)
      obtain ⟨i1, i2, i3, i4⟩ := few_inv hv hh
      set z := ((thin m s).life I).next h a () with hsd
      have e1 : z.2.1 = I.write h.2.1 () a (if a = 0 then s else 0) := rfl
      obtain ⟨f1, f2⟩ := fit_keys (Y := Y) (S := S) (lo := lo) (R := R) (N := N) hv hs h1 a
      rw [← hI, ← e1] at f1 f2
      have f3 : Fit z.2.2 := by
        by_cases ho : I.old h.2.2 z.2.1
        · rw [show z.2.2 = z.2.1 from ite_eq_left ho]; exact f1
        · rw [show z.2.2 = h.2.2 from ite_eq_right ho]; exact h2
      have f4 : z.2.1.2.2 ≤ (N - n) * s ^ 2 / v := by
        refine f2.trans ((add_le_add_left h3 _).trans (le_of_eq ?_)); push_cast; field_simp; ring
      obtain ⟨-, d2, d3⟩ := drop_keys (s := s) h1.sq a
      set δ := lost (more h.2.1.1 (keys m s () a))
      have hδ : 0 ≤ δ := (drop_spec _).1
      have d4 : holds z.2.1.1 0 = holds h.2.1.1 0 + (if a = 0 then s ^ 2 else 0) - δ := by
        have := d2 0; simp only [eq_comm (a := (0 : Fin (m + 1)))] at this; exact this
      have d5 : size z.2.1.1 = size h.2.1.1 + s ^ 2 - (m + 1) * δ := d3
      have f5 : holds z.2.1.1 0 ≤ C := by
        by_cases h0 : a = 0
        · have hc : holds h.2.2.1 0 ≤ H := by
            by_contra hc
            obtain ⟨i, hi⟩ := back h.2.2 h2 (i2.trans (h3.trans (div_le_div_of_nonneg_right (mul_le_mul_of_nonneg_right (sub_le_self _ (Nat.cast_nonneg _)) (sq_nonneg s)) hv.le))) (not_le.1 hc)
            have g1 := plan_ge (Q := still m) (I.hope h.2.2) n () i
            have hp : pick (still m) (I.hope h.2.2) n () = 0 := h0
            rw [plan_pick, hp] at g1
            have : I.hope h.2.2 () i ≤ I.hope h.2.2 () 0 := by simpa [still] using g1
            exact absurd hi (not_lt.2 this)
          have h5 := (i4 (axis m () 0)).trans (mul_le_mul_of_nonneg_right (Real.exp_le_exp.2 (sub_le_iff_le_add'.2 i3)) (Gaussian.form_nonneg (cov_pos hv _) _))
          rw [Real.exp_log two_pos, width_axis hv h1.sq, width_axis hv h2.sq] at h5
          have g1 := held_nonneg h.2.1.1 0
          have g2 := held_nonneg h.2.2.1 0
          have h6 : 1 + holds h.2.1.1 0 / v ≤ 2 * (1 + holds h.2.2.1 0 / v) := by
            have p1 : 0 < 1 + holds h.2.1.1 0 / v := by positivity
            have p2 : 0 < 1 + holds h.2.2.1 0 / v := by positivity
            rwa [← div_eq_mul_inv, ← one_div, div_le_div_iff₀ p2 p1, one_mul] at h5
          have h7 := mul_le_mul_of_nonneg_right h6 hv.le
          rw [show (1 + holds h.2.1.1 0 / v) * v = v + holds h.2.1.1 0 by field_simp, show 2 * (1 + holds h.2.2.1 0 / v) * v = 2 * v + 2 * holds h.2.2.1 0 by field_simp] at h7
          rw [d4, ite_eq_left h0]; linarith
        · rw [d4, ite_eq_right h0]; linarith
      have h5 := ih z hs' f1 f3 f4 f5
      have e : earn ((thin m s).life I) (agent (still m) I) (n + 1) h = (if a = 0 then s else 0) + earn ((thin m s).life I) (agent (still m) I) n z := by
        rw [earn, Fintype.sum_unique]; exact one_mul _
      rw [e, mul_add]
      rw [d4, d5] at h5
      have e6 : ((n : ℝ) * s ^ 2 + (size h.2.1.1 + s ^ 2 - (m + 1) * δ)) / (m + 1) = ((n + 1 : ℕ) * s ^ 2 + size h.2.1.1) / (m + 1) - δ := by push_cast; field_simp; ring
      have e7 : s * (if a = 0 then s else 0) = if a = 0 then s ^ 2 else 0 := by split_ifs <;> ring
      rw [e6] at h5; rw [e7]; linarith
  have h1 := key N _ .start fit_bare fit_bare (by simp [bare]) (by simp [bare, holds, hC]; positivity)
  have e1 : size (bare m (Fin (m + 1))).1 = 0 := sum_eq_zero fun _ _ => zero_dotProduct (0 : Fin (m + 1) → ℝ)
  have e2 : holds (bare m (Fin (m + 1))).1 0 = 0 := by simp [bare, holds]
  rw [show (((), bare m (Fin (m + 1)), bare m (Fin (m + 1))) : Unit × _ × _).2.1.1 = (bare m (Fin (m + 1))).1 from rfl, e1, e2, add_zero, sub_zero] at h1
  refine le_of_mul_le_mul_left (h1.trans (le_of_eq ?_)) hs
  field_simp

/-- The two hopes. -/
lemma hopes (hv : 0 < v) (hs : 0 < s) {μ : Mem m (Fin (m + 1))} (F : Fit μ) (i) :
    (few m (keys m s) v 0 Y S lo R N).hope μ () i = cut lo R (s * (μ.2.1 i + √(far v 0 Y S N μ.2.2) * √((1 + holds μ.1 i / v)⁻¹))) := by
  have h : √(keys m s () i ⬝ᵥ cov v μ.1 *ᵥ keys m s () i) = s * √((1 + holds μ.1 i / v)⁻¹) := by
    rw [width_keys hv F.sq, Real.sqrt_mul (sq_nonneg s), Real.sqrt_sq hs.le]
  change cut lo R (keys m s () i ⬝ᵥ μ.2.1 + _ * √(keys m s () i ⬝ᵥ cov v μ.1 *ᵥ keys m s () i) + 0) = _
  rw [h, keys, single_dotProduct]; congr 1; ring

lemma far_ge (hv : 0 < v) (hN : 0 < N) {L : ℝ} (hL : 0 ≤ L) : S ≤ √(far v 0 Y S N L) := by
  have : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN)
  exact Real.le_sqrt_of_sq_le (by rw [far]; exact le_add_of_nonneg_right (by positivity))

lemma cut_lt {x y : ℝ} (h1 : lo < y) (h2 : x < y) : cut lo R x < y := max_lt h1 ((min_le_right _ _).trans_lt h2)

/-- **The root of the tail is the truth for this agent.** All squares come to `s² N`, so `T ≤ s² N`; the good arm gives `s N`; it gets one part in `m + 1`. -/
theorem tail_true (hv : 0 < v) (hs : 0 < s) (hS : 2 ≤ S) (hN : 0 < N) (hlo : lo ≤ 0) (hhi : s * √(far v 0 Y S N (N * s ^ 2 / v)) ≤ lo + R) :
    earn ((thin m s).life (few m (keys m s) v 0 Y S lo R N)) (agent (still m) (few m (keys m s) v 0 Y S lo R N)) N ((), bare m _, bare m _) ≤ s * N / (m + 1) + (7 * v + s ^ 2) / s := by
  have h := goes_on (m := m) (Y := Y) (S := S) (lo := lo) (R := R) (N := N) (H := 3 * v) hv hs (by positivity) fun μ F hL hc => by
    obtain ⟨i, hi⟩ := none_held F.sq
    have hi0 : i ≠ 0 := fun h => by rw [h] at hi; linarith
    refine ⟨i, ?_⟩
    rw [hopes hv hs F, hopes hv hs F, F.no i hi0, hi]
    set r := √(far v 0 Y S N μ.2.2) with hr
    have r2 : 2 ≤ r := hS.trans (far_ge hv hN F.nn)
    have r1 : s * r ≤ lo + R := (mul_le_mul_of_nonneg_left (Real.sqrt_le_sqrt (far_mono hv hL)) hs.le).trans hhi
    have h3 : s * r ≤ cut lo R (s * (0 + r * √((1 + 0 / v)⁻¹))) := le_cut r1 (by simp)
    refine lt_of_lt_of_le (cut_lt (by nlinarith) (mul_lt_mul_of_pos_left ?_ hs)) h3
    have h4 : √((1 + holds μ.1 0 / v)⁻¹) < 1 / 2 := by
      rw [Real.sqrt_lt' (by norm_num), show (1 / 2 : ℝ) ^ 2 = 4⁻¹ by norm_num]
      have := (lt_div_iff₀ hv).2 hc
      exact inv_strictAnti₀ (by norm_num) (by linarith)
    have := mul_lt_mul_of_pos_left h4 (by linarith : 0 < r)
    linarith [F.hi]
  refine h.trans (le_of_eq ?_); ring

/-- **The wide range isn't needed**: the top told and the size told are above the truth by a part `ε`, and `H` is what makes the good arm sure to `ε`. -/
theorem narrow {ε : ℝ} (hv : 0 < v) (hs : 0 < s) (hε : 0 < ε) (hS : 1 + ε ≤ S) (hN : 0 < N) (hlo : lo ≤ 0) (hhi : s * (1 + ε) ≤ lo + R) (hH : 0 ≤ H) (hf : far v 0 Y S N (N * s ^ 2 / v) ≤ ε ^ 2 * (1 + H / v)) :
    earn ((thin m s).life (few m (keys m s) v 0 Y S lo R N)) (agent (still m) (few m (keys m s) v 0 Y S lo R N)) N ((), bare m _, bare m _) ≤ s * N / (m + 1) + (2 * H + v + s ^ 2) / s :=
  goes_on (m := m) (Y := Y) (S := S) (lo := lo) (R := R) (N := N) (H := H) hv hs hH fun μ F hL hc => by
    obtain ⟨i, hi⟩ := none_held F.sq
    have hi0 : i ≠ 0 := fun h => by rw [h] at hi; linarith
    refine ⟨i, ?_⟩
    rw [hopes hv hs F, hopes hv hs F, F.no i hi0, hi]
    have r2 := hS.trans (far_ge (Y := Y) (N := N) hv hN F.nn)
    have h3 : s * (1 + ε) ≤ cut lo R (s * (0 + √(far v 0 Y S N μ.2.2) * √((1 + 0 / v)⁻¹))) := le_cut hhi (by simpa using mul_le_mul_of_nonneg_left r2 hs.le)
    refine lt_of_lt_of_le (cut_lt (by nlinarith) (mul_lt_mul_of_pos_left ?_ hs)) h3
    have p : 0 < 1 + H / v := by positivity
    have q : 1 + H / v < 1 + holds μ.1 0 / v := by have := div_lt_div_of_pos_right hc hv; linarith
    have h4 : √(far v 0 Y S N μ.2.2) * √((1 + holds μ.1 0 / v)⁻¹) < ε := by
      rw [← Real.sqrt_mul (far_nonneg hv hN F.nn), Real.sqrt_lt' hε, ← div_eq_mul_inv, div_lt_iff₀ (p.trans q)]
      exact ((far_mono hv hL).trans hf).trans_lt (mul_lt_mul_of_pos_left q (by positivity))
    linarith [F.hi]
end Arms

/-- **`m` rows, however chosen, leave `d - m` unknown**: the squares of the doubts at birth size, over `d` arms at right angles. -/
theorem some_doubt {k : Type*} [Fintype k] [DecidableEq k] {m : ℕ} {v : ℝ} (hv : 0 < v) (S : Matrix (Fin m) k ℝ) : (Fintype.card k : ℝ) - m ≤ ∑ i, Pi.single i (1 : ℝ) ⬝ᵥ cov v S *ᵥ Pi.single i 1 := by
  have h1 : info v S * cov v S = 1 := mul_nonsing_inv _ ((info_pos hv S).det_pos.ne'.isUnit)
  have h2 : (cov v S).trace + v⁻¹ * ∑ r, S r ⬝ᵥ cov v S *ᵥ S r = Fintype.card k := by
    have h3 := congrArg trace h1
    rw [info, Matrix.add_mul, Matrix.one_mul, Matrix.smul_mul, trace_add, trace_smul, trace_one, Matrix.mul_assoc, trace_mul_comm, smul_eq_mul] at h3
    rw [← h3]; congr 2
    refine sum_congr rfl fun r _ => ?_
    have h4 : (S * cov v S * Sᵀ) r r = (S r ᵥ* cov v S) ⬝ᵥ S r := rfl
    rw [diag_apply, h4, dotProduct_mulVec]
  have h4 : ∀ r, S r ⬝ᵥ cov v S *ᵥ S r ≤ v := fun r => by
    set y := cov v S *ᵥ S r with hy
    have e : info v S *ᵥ y = S r := by rw [hy, mulVec_mulVec, h1, one_mulVec]
    have h5 := info_form (v := v) S y
    rw [e, dotProduct_comm] at h5
    have h6 : (S r ⬝ᵥ y) ^ 2 ≤ S *ᵥ y ⬝ᵥ S *ᵥ y := by
      rw [sq]; exact single_le_sum (f := fun r => (S *ᵥ y) r * (S *ᵥ y) r) (fun _ _ => mul_self_nonneg _) (mem_univ r)
    have h7 := mul_le_mul_of_nonneg_left h6 (inv_nonneg.2 hv.le)
    have h8 := dot_nonneg y
    by_contra hc
    have hc := not_le.1 hc
    have : S r ⬝ᵥ y < v⁻¹ * (S r ⬝ᵥ y) ^ 2 := by
      rw [inv_mul_eq_div, lt_div_iff₀ hv, sq]; exact mul_lt_mul_of_pos_left hc (hv.trans hc)
    linarith
  have h5 : v⁻¹ * ∑ r, S r ⬝ᵥ cov v S *ᵥ S r ≤ m := by
    rw [inv_mul_le_iff₀ hv]
    refine (sum_le_sum fun r _ => h4 r).trans (le_of_eq ?_); simp; ring
  have h6 : ∑ i, Pi.single i (1 : ℝ) ⬝ᵥ cov v S *ᵥ Pi.single i 1 = (cov v S).trace := sum_congr rfl fun i _ => by simp
  linarith

/-- **`d` pays and a clock**: the acts on offer are always the same, their keys known, no chance. Some `r ≤ d` acts are taken once each, in an order set beforehand, and from their pays alone the best act is read. No direction is kept and none need be: which were asked is the clock's to say. -/
theorem by_clock {A k : Type*} [Fintype A] [Nonempty A] [Fintype k] (φ : A → k → ℝ) :
    ∃ r ≤ Fintype.card k, ∃ (b : Fin r → A) (read : (Fin r → ℝ) → A), ∀ (w : k → ℝ) (R : ℝ), 0 ≤ R → (∀ a a', φ a ⬝ᵥ w ≤ φ a' ⬝ᵥ w + R) → ∀ (N : ℕ) (a : A),
      ∑ n ∈ range N, (φ a ⬝ᵥ w - φ (if h : n < r then b ⟨n, h⟩ else read fun i => φ (b i) ⬝ᵥ w) ⬝ᵥ w) ≤ Fintype.card k * R := by
  classical
  obtain ⟨f, hf, hs, -⟩ := Submodule.exists_fun_fin_finrank_span_eq ℝ (Set.range φ)
  choose b hb using hf
  have hr : Module.finrank ℝ (Submodule.span ℝ (Set.range φ)) ≤ Fintype.card k := by simpa using (Submodule.span ℝ (Set.range φ)).finrank_le
  have same : ∀ w w' : k → ℝ, (∀ i, φ (b i) ⬝ᵥ w = φ (b i) ⬝ᵥ w') → ∀ a, φ a ⬝ᵥ w = φ a ⬝ᵥ w' := fun w w' h a => by
    have ha : φ a ∈ Submodule.span ℝ (Set.range f) := by rw [hs]; exact Submodule.subset_span ⟨a, rfl⟩
    obtain ⟨c, hc⟩ := (Submodule.mem_span_range_iff_exists_fun ℝ).1 ha
    rw [← hc, sum_dotProduct, sum_dotProduct]
    exact sum_congr rfl fun i _ => by rw [smul_dotProduct, smul_dotProduct, ← hb i, h i]
  have ex : ∀ y : Fin (Module.finrank ℝ (Submodule.span ℝ (Set.range φ))) → ℝ, ∃ a, ∀ w : k → ℝ, (fun i => φ (b i) ⬝ᵥ w) = y → ∀ a', φ a' ⬝ᵥ w ≤ φ a ⬝ᵥ w := fun y => by
    by_cases hy : ∃ w : k → ℝ, (fun i => φ (b i) ⬝ᵥ w) = y
    · obtain ⟨w', hw'⟩ := hy
      obtain ⟨a, -, ha⟩ := exists_max_image univ (fun a => φ a ⬝ᵥ w') univ_nonempty
      refine ⟨a, fun w hw a' => ?_⟩
      have h := same w w' fun i => congrFun (hw.trans hw'.symm) i
      rw [h, h]; exact ha a' (mem_univ _)
    · exact ⟨Classical.arbitrary A, fun w hw => absurd ⟨w, hw⟩ hy⟩
  choose read hread using ex
  refine ⟨_, hr, b, read, fun w R hR hw N a => ?_⟩
  have h1 : ∀ n ∈ range N, (φ a ⬝ᵥ w - φ (if h : n < _ then b ⟨n, h⟩ else read fun i => φ (b i) ⬝ᵥ w) ⬝ᵥ w) ≤ if n < Module.finrank ℝ (Submodule.span ℝ (Set.range φ)) then R else 0 := fun n _ => by
    by_cases h : n < Module.finrank ℝ (Submodule.span ℝ (Set.range φ))
    · rw [ite_eq_left h, dite_eq_left h]; linarith [hw a (b ⟨n, h⟩)]
    · rw [ite_eq_right h, dite_eq_right h]; linarith [hread _ w rfl a]
  refine (sum_le_sum h1).trans ?_
  rw [← sum_filter, sum_const, nsmul_eq_mul]
  refine mul_le_mul_of_nonneg_right ?_ hR
  have h2 : ((range N).filter fun n => n < Module.finrank ℝ (Submodule.span ℝ (Set.range φ))) ⊆ range (Module.finrank ℝ (Submodule.span ℝ (Set.range φ))) := fun n hn => mem_range.2 (mem_filter.1 hn).2
  have h3 := card_le_card h2
  rw [card_range] at h3
  exact_mod_cast h3.trans hr

#print axioms goes_on
#print axioms tail_true
#print axioms narrow
#print axioms some_doubt
#print axioms by_clock
end UntilWrongKept
end Bamdp
