import BamdpEpisodes

/-!
# A reading of `BamdpEpisodes`

* `erring`: `Fits` met by a critic that is wrong. The filter's agent, its critic off by `δ` in the VALUE it tells of any place and act, loses at most `2 δ` more an act, and `δ` an episode.
* `errs_bite`: that is no slack. A critic off by `δ` in value at every place, with any memory, loses any `c < 2 δ` at every act. So "no factor for time" is true of errors over ONE act (`excess`) and false of errors in the value told: those count `2 H` times an episode.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace Episodes
namespace Checks
open Ladder LossyMemory Account HeldPlan

section Near
variable {G A X O : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}

lemma top_near {q q' : G → A → ℝ} {δ : ℝ} (h : ∀ g a, |q g a - q' g a| ≤ δ) (g : G) : top q' g - δ ≤ top q g := by
  have h1 := (abs_le.1 (h g (best q' g))).1
  have h2 := le_top q g (best q' g)
  have h3 := best_top q' g
  linarith

/-- Off by `δ` in value is off by `2 δ` at most over one act. -/
lemma excess_near (K : Clock Q H left) (r : G → A → ℝ) {u q : G → A → ℝ} {δ : ℝ} (h : ∀ g a, |q g a - exact Q left u g a| ≤ δ) (g : G) (a : A) : excess Q left r q g a ≤ u g a - r g a + 2 * δ := by
  have h0 : 0 ≤ δ := (abs_nonneg _).trans (h g a)
  have h1 := (abs_le.1 (h g a)).2
  rw [← exact_over K r u g a, excess, excess]
  split_ifs with e
  · linarith
  · have h2 : ∑ x, Q.c g a x * (top (exact Q left u) (Q.go g a x) - δ) ≤ ∑ x, Q.c g a x * top q (Q.go g a x) := sum_le_sum fun x _ => mul_le_mul_of_nonneg_left (top_near h _) (Q.nn _ _ _)
    simp only [mul_sub, sum_sub_distrib, ← sum_mul, Q.one, one_mul] at h2
    linarith

variable {k : Type*} [Fintype k] [DecidableEq k] {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E θ : ℝ} {N : ℕ} {g₀ : G}

set_option linter.unusedVariables false in
/-- **The filter's agent with a critic wrong by `δ` in what it tells of any place and act.** Loses `2 δ` more at EVERY act, so `2 H δ` an episode, and little else. The proof is `episodes`' own, line for line but for `t`, `X`, `D`, `β`. -/
theorem erring [Nonempty k] {δ : ℝ} (hδ : 0 ≤ δ) {tell : Matrix k k ℝ × (k → ℝ) → G → A → ℝ} (ht : ∀ ν g a, |tell ν g a - exact Q left ((filter φ v ζ E lo R).hope ν) g a| ≤ δ) (K : Clock Q H left) (hv : 0 < v) (hY : 0 < Y) (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R)
    {m : ℕ} (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (lives W left (filter φ v ζ E lo R)) (act tell) N (g₀, (1, 0), (1, 0)) ≤
      N * (θ + 2 * ζ + 2 * δ) + (R + 2 * δ) * H * (nats k B v N / Real.log (1 + (R + 2 * δ) * H * θ / (v * E))) + (m + 1) * δ + (2 * R + 3 * δ) := by
  classical
  have hH : 0 < H := by omega
  have hH' : (0 : ℝ) < H := Nat.cast_pos.2 hH
  have hN0 : 0 < N := by rw [hN]; positivity
  have hN' : (0 : ℝ) < N := Nat.cast_pos.2 hN0
  have hlogN : 0 ≤ Real.log N := Real.log_nonneg (by exact_mod_cast hN0)
  have hζ : 0 ≤ ζ := (abs_nonneg _).trans (hr' g₀ (Classical.arbitrary A))
  have hB0 : 0 ≤ B := (dot_nonneg _).trans (hB g₀ (Classical.arbitrary A))
  have hJ := nats_nonneg (k := k) hv hB0 N
  have hSE : S ^ 2 ≤ E := by rw [hE, reach]; exact le_add_of_nonneg_right (by positivity)
  have hE0 : 0 < E := lt_of_lt_of_le (by positivity) hSE
  set I := filter φ v ζ E lo R with hI
  set π : ℕ → G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ)) → A := act tell with hπ
  set l := lives W left I with hl
  set x₁ : G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ)) := (g₀, (1, 0), (1, 0)) with hx₁
  have Mm : Memory l (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1) (fun _ h => h.2.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.2) • _ = h.2.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price l (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads l (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ))) => h.2.1.1) (fun _ h => h.2.1.2) w ζ Y S v N with hst
  set F : Matrix k k ℝ × (k → ℝ) → Prop := fun μ => μ.1.PosDef ∧ Belief.energy μ.1 μ.2 w ≤ E with hF
  -- where the doubt covers
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.2 - w)| ≤ √E * √(φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a =>
    (LifeList.off_le hμ.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.2) (Real.sqrt_nonneg _))
  have high : ∀ μ, F μ → ∀ g a, W.r g a ≤ I.hope μ g a := fun μ hμ g a => by
    have h1 := (abs_le.1 (two μ hμ g a)).1
    have h2 := (abs_le.1 (hr' g a)).2
    rw [dotProduct_sub] at h1; exact le_cut (hhi g a) (by linarith)
  have wide : ∀ μ g a, I.hope μ g a - W.r g a ≤ R := fun μ g a => by
    have : I.hope μ g a ≤ lo + R := cut_top hR.le _
    linarith [hlo g a]
  have near : ∀ μ, F μ → ∀ g a, I.hope μ g a - W.r g a ≤ (θ + 2 * ζ) + E / θ * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a => by
    set z := φ g a ⬝ᵥ μ.1 *ᵥ φ g a with hz
    have z0 : 0 ≤ z := Gaussian.form_nonneg hμ.1 _
    have h1 := (abs_le.1 (two μ hμ g a)).2
    have h2 := (abs_le.1 (hr' g a)).1
    have h3 : 2 * (√E * √z) ≤ θ + E / θ * z := by
      rw [← Real.sqrt_mul hE0.le]
      have h4 := sq_nonneg (θ - √(E * z))
      have h5 := Real.sq_sqrt (mul_nonneg hE0.le z0)
      rw [show θ + E / θ * z = (θ ^ 2 + E * z) / θ by field_simp, le_div_iff₀ hθ]
      linarith
    rw [dotProduct_sub] at h1
    exact cut_sub (hlo _ _) (by linarith) (by positivity)
  have K0 : 0 < (R + 2 * δ) * H := by positivity
  have a0 : 0 < v * E / θ := by positivity
  set e : ℕ → G × (Matrix k k ℝ × (k → ℝ)) × (Matrix k k ℝ × (k → ℝ)) → ℝ := fun n h => 1 / N * Real.exp (st n h) with he
  have T : Fits W left H N I.write tell g₀ (1, 0) F (fun ν μ => Real.log ν.1.det - Real.log μ.1.det) (fun n μ => Gaussian.room v B n μ.1) e (fun h => φ h.1 (best (tell h.2.2) h.1) ⬝ᵥ h.2.2.1 *ᵥ φ h.1 (best (tell h.2.2) h.1) / v) (R + 2 * δ) (R * H + δ) (θ + 2 * ζ + 2 * δ) (v * E / θ) δ :=
    { start := ⟨.one, by simp only [Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans hSE⟩
      begins := fun ν g hg => by
        have h0 := top_near (ht ν) g
        rw [exact_top, hg] at h0
        have h1 := falls (Q := Q) W.r (I.hope ν) H g
        constructor
        · have := along_le (Q := Q) (β := pick Q W.r) (e := fun g a => W.r g a - I.hope ν g a) (s := R) (fun g a => by
            have : lo ≤ I.hope ν g a := cut_low _ _ _
            linarith [hhi g a]) H g
          linarith
        · intro hf
          have := along_le (Q := Q) (β := pick Q W.r) (e := fun g a => W.r g a - I.hope ν g a) (s := 0) (fun g a => by linarith [high ν hf g a]) H g
          linarith
      most := fun n h _ => by linarith [excess_near K W.r (ht h.2.2) h.1 (act tell n h), wide h.2.2 h.1 (act tell n h)]
      near := fun n h _ hf => by
        have h1 := excess_near K W.r (ht h.2.2) h.1 (act tell n h)
        have h2 := near _ hf h.1 (act tell n h)
        have h3 : v * E / θ * (φ h.1 (best (tell h.2.2) h.1) ⬝ᵥ h.2.2.1 *ᵥ φ h.1 (best (tell h.2.2) h.1) / v) = E / θ * (φ h.1 (act tell n h) ⬝ᵥ h.2.2.1 *ᵥ φ h.1 (act tell n h)) := by
          simp only [act]; field_simp
        rw [h3]; linarith
      self := fun _ => sub_self _
      gone_nn := fun n h hh => sub_nonneg.2 (Real.log_le_log (kept hv hh).2.1.det_pos (kept hv hh).2.2.2)
      y_nn := fun n h hh => div_nonneg (Gaussian.form_nonneg (kept hv hh).1 _) hv.le
      room_nn := fun n h hh => Gaussian.room_nonneg hv hB0 (kept hv hh).2.1 n
      spends := fun n h o hh => by
        obtain ⟨i1, i2, i3, i4⟩ := kept hv hh
        set f := φ h.1 (act tell n h) with hf
        have q0 : 0 ≤ Real.log (1 + f ⬝ᵥ h.2.1.1 *ᵥ f / v) := Real.log_nonneg (le_add_of_nonneg_right (div_nonneg (Gaussian.form_nonneg i2 f) hv.le))
        have rm : Gaussian.room v B n (Belief.stepP v f h.2.1.1) + Real.log (1 + f ⬝ᵥ h.2.1.1 *ᵥ f / v) ≤ Gaussian.room v B (n + 1) h.2.1.1 := Gaussian.room_step hv (hB h.1 _) i2 n
        have ld : Real.log (Belief.stepP v f h.2.1.1).det + Real.log (1 + f ⬝ᵥ h.2.1.1 *ᵥ f / v) = Real.log h.2.1.1.det := Gaussian.logdet_step (φ := f) hv i2
        change Gaussian.room v B n (Belief.stepP v f h.2.1.1) ≤ _ ∧ Real.log h.2.2.1.det - Real.log (Belief.stepP v f h.2.1.1).det + Gaussian.room v B n (Belief.stepP v f h.2.1.1) ≤ _
        constructor <;> linarith
      grows := fun n h o hh => by
        obtain ⟨i1, i2, i3, i4⟩ := kept hv hh
        set f := φ h.1 (act tell n h) with hf
        set P := h.2.1.1 with hP
        have hP'0 : (Belief.stepP v f P).PosDef := Belief.stepP_posDef hv i2
        set z := f ⬝ᵥ P *ᵥ f with hz
        have z0 : 0 ≤ z := Gaussian.form_nonneg i2 f
        have ld : Real.log (Belief.stepP v f P).det + Real.log (1 + z / v) = Real.log P.det := Gaussian.logdet_step (φ := f) hv i2
        change Real.exp (Real.log h.2.2.1.det - Real.log P.det) + f ⬝ᵥ h.2.2.1 *ᵥ f / v ≤ Real.exp (Real.log h.2.2.1.det - Real.log (Belief.stepP v f P).det)
        rw [show Real.log h.2.2.1.det - Real.log (Belief.stepP v f P).det = (Real.log h.2.2.1.det - Real.log P.det) + Real.log (1 + z / v) by linarith, Real.exp_add, Real.exp_log (by positivity : 0 < 1 + z / v), Real.exp_sub, Real.exp_log i1.det_pos, Real.exp_log i2.det_pos]
        have h2 : f ⬝ᵥ h.2.2.1 *ᵥ f ≤ h.2.2.1.det / P.det * z := by rw [div_mul_eq_mul_div, le_div_iff₀ i2.det_pos]; linarith [i3 f]
        have h3 := div_le_div_of_nonneg_right h2 hv.le
        rw [mul_add, mul_one, ← mul_div_assoc]; linarith
      bad_nn := fun n h => by simp only [he]; positivity
      fails := fun n h hh hn => by
        have hP := (kept hv hh).2.1
        have h1 : E < Belief.energy h.2.1.1 h.2.1.2 w := not_le.1 fun hle => hn ⟨hP, hle⟩
        have h2 := Mm.nats_le hv hB0 Rd.key hh
        have h3 : 4 * Y ^ 2 / v * st n h = Belief.energy h.2.1.1 h.2.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - n) := by
          rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
        have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
        have h5 : 0 ≤ 2 * ζ ^ 2 / v * n := by positivity
        have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * nats k B v N + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
        have h7 : Real.log N ≤ st n h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st n h) (by positivity)
        have h8 := Real.exp_le_exp.2 h7
        rw [Real.exp_log hN'] at h8
        simp only [he]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
      fair := fun n h hh => by
        have h1 := stake_step Mm hv hY hζ Rd hh (act tell n h)
        have e1 : ∑ o, W.p h.1 (act tell n h) o * e n (l.next h (act tell n h) o) = 1 / N * ∑ o, W.p h.1 (act tell n h) o * Real.exp (st n (l.next h (act tell n h) o)) := by
          rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [he]; ring
        exact e1.trans_le (mul_le_mul_of_nonneg_left h1 (by positivity)) }
  have main := T.loss K (by positivity) (by positivity) (by positivity) a0 hδ hN h0 C σ hx
  refine main.trans ?_
  have h3 := Mm.room_le hv Rd.key (.start (N := N))
  rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at h3
  have eU : (R + 2 * δ) * H / (v * E / θ) = (R + 2 * δ) * H * θ / (v * E) := by field_simp
  rw [eU]
  have U0 : 0 ≤ (R + 2 * δ) * H / Real.log (1 + (R + 2 * δ) * H * θ / (v * E)) := div_nonneg K0.le (Real.log_nonneg (le_add_of_nonneg_right (by positivity)))
  have h4 : ((R + 2 * δ) * H + (R * H + δ)) * (m * e N x₁) ≤ 2 * R + 3 * δ := by
    have h5 : Real.exp (st N x₁) ≤ 1 := Real.exp_le_one_iff.2 (by
      simp only [hst, hx₁, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS))
    have h6 : (m : ℝ) * H ≤ N := by rw [hN]; push_cast; nlinarith
    have h7 : (1 : ℝ) ≤ H := by exact_mod_cast hH
    calc ((R + 2 * δ) * H + (R * H + δ)) * (m * e N x₁) ≤ ((2 * R + 3 * δ) * H) * (m * (1 / N * 1)) :=
          mul_le_mul (by nlinarith) (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left h5 (by positivity)) m.cast_nonneg) (by positivity) (by positivity)
      _ = (2 * R + 3 * δ) * (m * H / N) := by ring
      _ ≤ (2 * R + 3 * δ) * 1 := mul_le_mul_of_nonneg_left ((div_le_one hN').2 h6) (by positivity)
      _ = _ := mul_one _
  have h5 := mul_le_mul_of_nonneg_left h3 U0
  have e6 : (R + 2 * δ) * H * (nats k B v N / Real.log (1 + (R + 2 * δ) * H * θ / (v * E))) = (R + 2 * δ) * H / Real.log (1 + (R + 2 * δ) * H * θ / (v * E)) * nats k B v N := by ring
  rw [e6]
  linarith
end Near

/-! ### An error in value counts at every act -/

/-- One place, two acts, nothing moves; only the clock runs. -/
def still : Map Unit Bool Unit where
  c _ _ _ := 1
  go _ _ _ := ()
  nn _ _ _ := zero_le_one
  one _ _ := by simp
/-- The same in episodes. -/
def body (H : ℕ) : Map (Unit × Fin (H + 1)) Bool (Unit × Unit) := rounds still H (fun _ => 1) (fun _ => ()) (fun _ => zero_le_one) (by simp)
/-- The right act pays nothing, the other costs `c`. -/
def pays (H : ℕ) (c : ℝ) : World (body H) (Unit × Unit) where
  p := (body H).c
  pay _ a _ := if a then 0 else -c
  come := (body H).go
  nn := (body H).nn
  one := (body H).one
  moves _ _ _ := rfl
/-- The TRUE value of every act, told `δ` too low for the right one and `δ` too high for the other. -/
noncomputable def off (H : ℕ) (c δ : ℝ) {M : Type*} (_ : M) (g : Unit × Fin (H + 1)) (a : Bool) : ℝ := exact (body H) (fun g => g.2.val) (pays H c).r g a + if a then -δ else δ

/-- **An error of `δ` in value costs all but `2 δ` an act**, whatever the memory is and whenever it is changed: `N c` over `N` acts, for any `c < 2 δ`. -/
theorem errs_bite (H : ℕ) {c δ : ℝ} (hc : c < 2 * δ) (hδ : 0 ≤ δ) {M : Type*} (write : M → Unit × Fin (H + 1) → Bool → ℝ → M) (hold : Unit × Fin (H + 1) → M → M → M) :
    (∀ (μ : M) g a, |off H c δ μ g a - exact (body H) (fun g => g.2.val) (pays H c).r g a| ≤ δ) ∧
    ∀ N h, earn (life (pays H c) write hold) (fun _ _ => true) N h - earn (life (pays H c) write hold) (act (off H c δ)) N h = N * c := by
  have hr : ∀ g a, (pays H c).r g a = if a then 0 else -c := fun g a => by
    change ∑ o, (body H).c g a o * (if a then 0 else -c) = _
    rw [← sum_mul, (body H).one, one_mul]
  refine ⟨fun μ g a => ?_, fun N h => ?_⟩
  · rw [off, add_sub_cancel_left]; split_ifs <;> simp [abs_of_nonneg hδ]
  · have pick : ∀ (μ : M) g, best (off H c δ μ) g = false := fun μ g => by
      by_contra e
      have e := Bool.eq_true_of_not_eq_false e
      have h1 := le_top (off H c δ μ) g false
      rw [← best_top, e] at h1
      have same : exact (body H) (fun g => g.2.val) (pays H c).r g false = exact (body H) (fun g => g.2.val) (pays H c).r g true - c := by
        simp only [exact, hr]; simp [body, rounds, still]; ring
      simp only [off, same] at h1; norm_num at h1; linarith
    have up : ∀ N h, earn (life (pays H c) write hold) (fun _ _ => true) N h = 0 := fun N => by
      induction N with
      | zero => intro h; rfl
      | succ N ih =>
        intro h
        simp only [earn, ih]
        change ∑ o, (body H).c h.1 true o * ((if true then 0 else -c) + 0) = _
        simp
    have down : ∀ N h, earn (life (pays H c) write hold) (act (off H c δ)) N h = -(N * c) := fun N => by
      induction N with
      | zero => intro h; simp [earn]
      | succ N ih =>
        intro h
        simp only [earn, ih, act, pick]
        change ∑ o, (body H).c h.1 false o * ((if false then 0 else -c) + -(N * c)) = _
        rw [← sum_mul, (body H).one]; push_cast; simp; ring
    rw [up, down]; ring
end Checks
end Episodes
end Bamdp

#print axioms Bamdp.Episodes.Checks.erring
#print axioms Bamdp.Episodes.Checks.errs_bite
