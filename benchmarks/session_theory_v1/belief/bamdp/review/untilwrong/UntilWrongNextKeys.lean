import BamdpNextKeys

/-!
# A reading of `BamdpNextKeys`

* `pass`, `pass_plan`, `pass_fixed`: the step that was by hand. One sweep that goes back from the last act and betters each place once, the places after it being done, gives the best plan from ANY way held before, and leaves a way that `swept` speaks of.
* `once_any`: the file's `once`, for any step between two episodes that `s` of make the plan (`Mends`). `once_pass`, `once_pass_sure`: so `s = 1` for that sweep. `many`: `b` betterings in a row have `s` with `H ≤ b s`.
* `errs_where`: the loss by a nearly right `Ψ`, with signs and with no premise: what it tells too much along the OWN way, less what it tells of the best plan's acts along the BEST plan's way. Nowhere else does an error count. `errs_settled` is this with both sides at most `ε`.
* `unseen`: right at every act and place the own way meets, and still wrong for ever: the error is at a place it never comes to.
* `goes_round_real`: `goes_round` with `PricedEpisodes.price` itself, the held way's own showing as `F`, any `τ > 0`, any two or more episodes, and all means near enough.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace NextKeys
namespace Checks
open Ladder hiding best best_top
open LossyMemory Account HeldPlan
open Episodes hiding kept

section Sweep
variable {G A X : Type*} [Fintype X] [Fintype A] [Nonempty A] {Q : Map G A X} {H : ℕ} {left : G → ℕ}

/-- **Bettered within the sweep.** The places with `0, 1, … j - 1` acts left are done, in that order, each bettered once by what is met after it by the way as it is by then. -/
noncomputable def pass (Q : Map G A X) (left : G → ℕ) (u : G → A → ℝ) : ℕ → (G → A) → G → A
  | 0, π => π
  | j + 1, π => fun g => if left g = j then better Q left u (pass Q left u j π) g else pass Q left u j π g

lemma pass_at (u : G → A → ℝ) (j : ℕ) (π : G → A) (g : G) : pass Q left u (j + 1) π g = if left g = j then better Q left u (pass Q left u j π) g else pass Q left u j π g := rfl

lemma tick_eq (K : Clock Q H left) {f f' : G → ℝ} {n : ℕ} (g a) (hn : left g = n) (h : ∀ g', left g' + 1 = n → f g' = f' g') (h0 : n = 0 → ∀ g', f g' = f' g') : ∑ x, Q.c g a x * f (Q.go g a x) = ∑ x, Q.c g a x * f' (Q.go g a x) :=
  le_antisymm (tick_sum K g a hn (fun g' h1 => (h g' h1).le) fun e g' => (h0 e g').le) (tick_sum K g a hn (fun g' h1 => (h g' h1).ge) fun e g' => (h0 e g').ge)

/-- A way counts only at the places still to come. -/
lemma along_same (K : Clock Q H left) (u : G → A → ℝ) {π ρ : G → A} : ∀ n g, left g + 1 = n → (∀ g', left g' < n → π g' = ρ g') → along Q (fun _ => π) u n g = along Q (fun _ => ρ) u n g
  | 0, _, h, _ => by omega
  | n + 1, g, h, e => by
    have hn : left g = n := by omega
    rw [along, along, e g (by omega)]
    refine congrArg _ (tick_eq K g _ hn (fun g' h1 => along_same K u n g' h1 fun g'' h2 => e g'' (by omega)) fun h1 g' => ?_)
    subst h1; rfl

lemma look_same (K : Clock Q H left) (u : G → A → ℝ) {π ρ : G → A} (g : G) (e : ∀ g', left g' < left g → π g' = ρ g') : look Q left u π g = look Q left u ρ g := funext fun a => by
  rw [look, look]
  refine congrArg _ (tick_eq K g a rfl (fun g' h1 => along_same K u _ g' h1 fun g'' h2 => e g'' h2) fun h1 g' => ?_)
  rw [h1]; rfl

/-- **One sweep is enough**: from any way, wherever it has been the way is the best plan. -/
theorem pass_plan (K : Clock Q H left) (u : G → A → ℝ) (π : G → A) : ∀ j n g, left g + 1 = n → n ≤ j → along Q (fun _ => pass Q left u j π) u n g = plan Q u n g
  | 0, _, _, h, h' => by omega
  | j + 1, n, g, h, h' => by
    have below : ∀ g', left g' < j → pass Q left u (j + 1) π g' = pass Q left u j π g' := fun g' h1 => by rw [pass_at, ite_eq_right h1.ne]
    rcases Nat.lt_or_ge (left g) j with h1 | h1
    · rw [along_same K u n g h fun g' h2 => below g' (by omega)]; exact pass_plan K u π j n g h (by omega)
    · have hl : left g = j := by omega
      obtain rfl : n = j + 1 := by omega
      set ρ := pass Q left u j π with hρ
      have own : pass Q left u (j + 1) π g = better Q left u ρ g := by rw [pass_at, ite_eq_left hl]
      have lk : ∀ a, look Q left u ρ g a = u g a + ∑ x, Q.c g a x * plan Q u j (Q.go g a x) := fun a => by
        rw [look, hl]
        refine congrArg _ (tick_eq K g a hl (fun g' h2 => pass_plan K u π j j g' h2 le_rfl) fun e g' => ?_)
        subst e; rfl
      have e1 : along Q (fun _ => pass Q left u (j + 1) π) u (j + 1) g = look Q left u ρ g (better Q left u ρ g) := by
        rw [along, own, look, hl]
        refine congrArg _ (tick_eq K g _ hl (fun g' h2 => along_same K u j g' h2 fun g'' h3 => below g'' h3) fun e g' => ?_)
        subst e; rfl
      rw [e1, show better Q left u ρ g = best (look Q left u ρ) g from rfl, best_top (look Q left u ρ) g]
      refine le_antisymm (sup'_le _ _ fun a _ => ?_) ?_
      · rw [lk]; exact plan_ge u j g a
      · rw [plan_pick, ← lk]; exact le_top _ _ _

/-- **What the sweep leaves its own bettering leaves unchanged**, so there is such a way as `swept` asks for, in every body. -/
theorem pass_fixed (K : Clock Q H left) (u : G → A → ℝ) (π : G → A) : better Q left u (pass Q left u H π) = pass Q left u H π := by
  have stay : ∀ j i g, left g < j → pass Q left u (j + i) π g = pass Q left u j π g := fun j i g h => by
    induction i with
    | zero => rfl
    | succ i ih => rw [← add_assoc, pass_at, ite_eq_right (by omega), ih]
  funext g
  obtain ⟨i, hi⟩ := Nat.exists_eq_add_of_lt (K.lt g)
  have hi' : H = (left g + 1) + i := by omega
  have e : pass Q left u H π g = better Q left u (pass Q left u (left g) π) g := by
    rw [hi', stay _ _ _ (Nat.lt_succ_self _), pass_at, ite_eq_left rfl]
  rw [e, better, better, best, best]
  have h1 : look Q left u (pass Q left u H π) g = look Q left u (pass Q left u (left g) π) g := look_same K u g fun g' h2 => by
    rw [hi', add_assoc]; exact stay _ _ _ h2
  congr 1; ext a; simp only [top, h1]

/-- What is asked of a step between two episodes: `s` of them by one belief make any way the best plan. `Settles` is this for one bettering. -/
def Mends (Q : Map G A X) (left : G → ℕ) (H : ℕ) (mend : (G → A → ℝ) → (G → A) → G → A) (s : ℕ) : Prop := ∀ (u : G → A → ℝ) (π : G → A) j g, s ≤ j → left g + 1 = H → plan Q u H g ≤ along Q (fun _ => (mend u)^[j] π) u H g

theorem one_pass (K : Clock Q H left) : Mends Q left H (fun u => pass Q left u H) 1 := fun u π j g hj hg => by
  obtain ⟨i, rfl⟩ := Nat.exists_eq_add_of_le' hj
  rw [Function.iterate_succ_apply']; exact (pass_plan K u _ H H g hg le_rfl).ge

/-- `b` betterings in a row between two episodes. -/
theorem many (K : Clock Q H left) {b s : ℕ} (h : H ≤ b * s) : Mends Q left H (fun u => (better Q left u)^[b]) s := fun u π j g hj hg => by
  rw [← Function.iterate_mul]; exact (mended K u π _ H g hg (h.trans (Nat.mul_le_mul_left b hj))).ge
end Sweep

section Agent
variable {G A X O : Type*} [Fintype X] [Fintype O] [Fintype A] [Nonempty A] {Q : Map G A X} {W : World Q O} {H : ℕ} {left : G → ℕ}
variable {k : Type*} [Fintype k] [DecidableEq k] {φ : G → A → k → ℝ} {w : k → ℝ} {v ζ Y S B lo R E θ c κ Z : ℝ} {N s : ℕ} {g₀ : G} {mend : (G → A → ℝ) → (G → A) → G → A}

open Classical in
/-- `NextKeys.renew` with any step `mend` for `better`. -/
noncomputable def renew (mend : (G → A → ℝ) → (G → A) → G → A) (φ : G → A → k → ℝ) (c κ : ℝ) (ν : Mem G A k) (b : Bel k) : Mem G A k :=
  if κ * b.1.det ≤ ν.2.1.1.det then (b, b, mend (priced φ c b) ν.2.2.1, 1) else (b, ν.2.1, mend (priced φ c ν.2.1) ν.2.2.1, ν.2.2.2 + 1)

open Classical in
noncomputable def through (mend : (G → A → ℝ) → (G → A) → G → A) (left : G → ℕ) (φ : G → A → k → ℝ) (c κ : ℝ) (g : G) (ν μ : Mem G A k) : Mem G A k := if left g = 0 then renew mend φ c κ ν μ.1 else ν

/-- The life of `NextKeys.goes` with that step. -/
noncomputable abbrev goes (mend : (G → A → ℝ) → (G → A) → G → A) (W : World Q O) (left : G → ℕ) (φ : G → A → k → ℝ) (v c κ : ℝ) := life W (note φ v) (through mend left φ c κ)

/-- What holds of the memories. -/
structure Sound (mend : (G → A → ℝ) → (G → A) → G → A) (left : G → ℕ) (H : ℕ) (φ : G → A → k → ℝ) (c κ : ℝ) (h : G × Mem G A k × Mem G A k) : Prop where
  held : h.2.2.2.1.1.PosDef
  start : h.2.2.1.1.PosDef
  now : h.2.1.1.1.PosDef
  form : ∀ x, x ⬝ᵥ h.2.2.2.1.1 *ᵥ x * h.2.1.1.1.det ≤ x ⬝ᵥ h.2.1.1.1 *ᵥ x * h.2.2.2.1.1.det
  fell : h.2.1.1.1.det ≤ h.2.2.1.1.det
  less : h.2.2.1.1.det ≤ h.2.2.2.1.1.det
  ripe : h.2.2.2.1.1.det ≤ κ * h.2.2.1.1.det
  one : ∀ x, x ⬝ᵥ h.2.2.2.1.1 *ᵥ x ≤ x ⬝ᵥ x
  one' : ∀ x, x ⬝ᵥ h.2.1.1.1 *ᵥ x ≤ x ⬝ᵥ x
  way : ∃ π, h.2.2.2.2.1 = (mend (priced φ c h.2.2.2.1))^[h.2.2.2.2.2] π
  begin_ : left h.1 + 1 = H → h.2.1.1 = h.2.2.1

lemma sound (K : Clock Q H left) (hv : 0 < v) (hκ : 1 ≤ κ) (π₀ : G → A) {n h} (hh : Some (goes mend W left φ v c κ) N (g₀, fresh π₀, fresh π₀) n h) : Sound mend left H φ c κ h := by
  classical
  induction hh with
  | start => exact ⟨.one, .one, .one, fun x => le_rfl, le_rfl, le_rfl, by simp only [fresh, det_one]; linarith, fun x => by simp [fresh], fun x => by simp [fresh], ⟨π₀, rfl⟩, fun _ => rfl⟩
  | next _ _ hp ih =>
    rename_i n h a o _ _
    set f := φ h.1 a
    set P := h.2.1.1.1 with hPd
    have i2 : P.PosDef := ih.now
    have hP' : (Belief.stepP v f P).PosDef := Belief.stepP_posDef hv i2
    have hz := Gaussian.form_nonneg i2 f
    set z := f ⬝ᵥ P *ᵥ f with hzd
    have hs : 0 < v + z := by linarith
    have hdet : (Belief.stepP v f P).det * (v + z) = P.det * v := by
      have h1 := Gaussian.logdet_step (φ := f) hv i2
      rw [← Real.log_mul hP'.det_pos.ne' (by positivity)] at h1
      have h2 := Real.log_injOn_pos (Set.mem_Ioi.2 (mul_pos hP'.det_pos (by positivity))) (Set.mem_Ioi.2 i2.det_pos) h1
      rw [← h2, hzd]; have : v + f ⬝ᵥ P *ᵥ f ≠ 0 := hs.ne'
      field_simp
    have hstep : ∀ x, x ⬝ᵥ P *ᵥ x * v ≤ x ⬝ᵥ Belief.stepP v f P *ᵥ x * (v + z) := fun x => by
      have h1 := Gaussian.form_sq_le i2 f x
      rw [step_form i2, sub_mul, show (v + f ⬝ᵥ P *ᵥ f)⁻¹ * (f ⬝ᵥ P *ᵥ x) ^ 2 * (v + z) = (f ⬝ᵥ P *ᵥ x) ^ 2 by
        rw [hzd]; have : v + f ⬝ᵥ P *ᵥ f ≠ 0 := hs.ne'
        field_simp]
      rw [← hzd] at h1; linarith
    have one' : ∀ x, x ⬝ᵥ Belief.stepP v f P *ᵥ x ≤ x ⬝ᵥ x := fun x => by
      rw [step_form i2]
      have : 0 ≤ (v + f ⬝ᵥ P *ᵥ f)⁻¹ * (f ⬝ᵥ P *ᵥ x) ^ 2 := mul_nonneg (inv_nonneg.2 hs.le) (sq_nonneg _)
      linarith [ih.one' x]
    have form : ∀ x, x ⬝ᵥ h.2.2.2.1.1 *ᵥ x * (Belief.stepP v f P).det ≤ x ⬝ᵥ Belief.stepP v f P *ᵥ x * h.2.2.2.1.1.det := fun x => by
      refine le_of_mul_le_mul_right ?_ hs
      calc x ⬝ᵥ h.2.2.2.1.1 *ᵥ x * (Belief.stepP v f P).det * (v + z) = x ⬝ᵥ h.2.2.2.1.1 *ᵥ x * P.det * v := by rw [mul_assoc, hdet]; ring
        _ ≤ x ⬝ᵥ P *ᵥ x * h.2.2.2.1.1.det * v := mul_le_mul_of_nonneg_right (ih.form x) hv.le
        _ = x ⬝ᵥ P *ᵥ x * v * h.2.2.2.1.1.det := by ring
        _ ≤ x ⬝ᵥ Belief.stepP v f P *ᵥ x * (v + z) * h.2.2.2.1.1.det := mul_le_mul_of_nonneg_right (hstep x) ih.held.det_pos.le
        _ = _ := by ring
    have fell : (Belief.stepP v f P).det ≤ P.det := by
      have h1 : (Belief.stepP v f P).det * v ≤ P.det * v := by rw [← hdet]; exact mul_le_mul_of_nonneg_left (by linarith) hP'.det_pos.le
      exact le_of_mul_le_mul_right h1 hv
    have e1 : ((goes mend W left φ v c κ).next h a o).2.1.1.1 = Belief.stepP v f P := rfl
    by_cases ho : left h.1 = 0
    · have e2 : ((goes mend W left φ v c κ).next h a o).2.2 = renew mend φ c κ h.2.2 ((goes mend W left φ v c κ).next h a o).2.1.1 := ite_eq_left ho
      set b' := ((goes mend W left φ v c κ).next h a o).2.1.1 with hb'
      have eb : b'.1 = Belief.stepP v f P := rfl
      by_cases hr : κ * b'.1.det ≤ h.2.2.2.1.1.det
      · have e3 : renew mend φ c κ h.2.2 b' = (b', b', mend (priced φ c b') h.2.2.2.2.1, 1) := ite_eq_left hr
        have k0 : (Belief.stepP v f P).det ≤ κ * (Belief.stepP v f P).det := le_mul_of_one_le_left hP'.det_pos.le hκ
        have e5 : (goes mend W left φ v c κ).next h a o = (((goes mend W left φ v c κ).next h a o).1, ((goes mend W left φ v c κ).next h a o).2.1, (b', b', mend (priced φ c b') h.2.2.2.2.1, 1)) := Prod.ext rfl (Prod.ext rfl (e2.trans e3))
        rw [e5]
        exact ⟨hP', hP', hP', fun x => le_rfl, le_rfl, le_rfl, k0, one', one', ⟨h.2.2.2.2.1, rfl⟩, fun _ => rfl⟩
      · have e3 : renew mend φ c κ h.2.2 b' = (b', h.2.2.2.1, mend (priced φ c h.2.2.2.1) h.2.2.2.2.1, h.2.2.2.2.2 + 1) := ite_eq_right hr
        obtain ⟨π, hπ⟩ := ih.way
        have e5 : (goes mend W left φ v c κ).next h a o = (((goes mend W left φ v c κ).next h a o).1, ((goes mend W left φ v c κ).next h a o).2.1, (b', h.2.2.2.1, mend (priced φ c h.2.2.2.1) h.2.2.2.2.1, h.2.2.2.2.2 + 1)) := Prod.ext rfl (Prod.ext rfl (e2.trans e3))
        rw [e5]
        exact ⟨ih.held, hP', hP', form, le_rfl, (fell.trans ih.fell).trans ih.less, (not_le.1 hr).le, ih.one, one', ⟨π, by change mend _ _ = _; rw [hπ, Function.iterate_succ_apply']⟩, fun _ => rfl⟩
    · have e2 : ((goes mend W left φ v c κ).next h a o).2.2 = h.2.2 := ite_eq_right ho
      have e5 : (goes mend W left φ v c κ).next h a o = (((goes mend W left φ v c κ).next h a o).1, ((goes mend W left φ v c κ).next h a o).2.1, h.2.2) := Prod.ext rfl (Prod.ext rfl e2)
      rw [e5]
      refine ⟨ih.held, ih.start, hP', form, fell.trans ih.fell, ih.less, ih.ripe, ih.one, one', ih.way, fun hb => ?_⟩
      have h1 := (come_left K hp).1 (Nat.pos_of_ne_zero ho)
      have h2 : left (W.come h.1 a o) + 1 = H := hb
      have := K.lt h.1; omega

/-- **`once` for any step**: the proof is the file's, word for word, since it asks of the step only `Mends`. -/
theorem once_any [Nonempty k] (K : Clock Q H left) (hv : 0 < v) (hY : 0 < Y) (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ) (hκ : 1 < κ) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (hs : Mends Q left H mend s) (hs1 : 1 ≤ s) (hZ : 0 < Z) (hcap : Caps Q left H (R * H) (θ + 2 * ζ + E / θ * B) Z) (π₀ : G → A)
    {m : ℕ} (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes mend W left φ v (E / (2 * θ)) κ) acts N (g₀, fresh π₀, fresh π₀) ≤
      N * (θ + 2 * ζ) + Z * (nats k B v N / Real.log (1 + Z * θ / (κ * v * E))) + R * H * (s + (s - 1) * (nats k B v N / Real.log κ)) + R := by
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
  have hκ0 : 0 < κ := by linarith
  have lκ : 0 < Real.log κ := Real.log_pos hκ
  set c := E / (2 * θ) with hcd
  set l := goes mend W left φ v c κ with hl
  set π : ℕ → G × Mem G A k × Mem G A k → A := acts with hπ
  set x₁ : G × Mem G A k × Mem G A k := (g₀, fresh π₀, fresh π₀) with hx₁
  have Mm : Memory l (fun _ _ => 0) (fun _ h a => -φ h.1 a) v N x₁ (fun _ h => h.2.1.1.1) (fun _ h => h.2.1.1.2) :=
    { P0 := rfl, m0 := rfl
      writeP := fun n h a o _ _ => by rw [stepP_neg]; rfl
      writem := fun n h a o _ _ => by
        rw [gain_neg]; simp only [shown, neg_dotProduct, add_zero, zero_sub, smul_neg, ← neg_smul]
        change h.2.1.1.2 + (W.pay h.1 a o - φ h.1 a ⬝ᵥ h.2.1.1.2) • _ = h.2.1.1.2 + (-(-W.pay h.1 a o - -(φ h.1 a ⬝ᵥ h.2.1.1.2))) • _
        congr 2; ring }
  have hpr : ∀ n h a, price l (fun _ _ => 0) n h a = -W.r h.1 a := fun n h a => by simp only [price, add_zero, zero_sub]; rfl
  have Rd : Reads l (fun _ _ => 0) (fun _ h a => -φ h.1 a) N x₁ w ζ Y S B :=
    ⟨fun n h a _ => by rw [hpr, neg_dotProduct, ← abs_neg, neg_sub_neg, neg_sub]; exact hr' _ _, fun n h a o _ hp => by
      rw [hpr, shown, add_zero, zero_sub, ← abs_neg, neg_sub_neg, neg_sub]; exact hc _ _ _ hp, hS, fun n h a => by rw [neg_dotProduct_neg]; exact hB _ _⟩
  set st := stake (fun (_ : ℕ) (h : G × Mem G A k × Mem G A k) => h.2.1.1.1) (fun _ h => h.2.1.1.2) w ζ Y S v N with hst
  have sd : ∀ {n h}, Some l N x₁ n h → Sound mend left H φ c κ h := fun hh => sound K hv hκ.le π₀ hh
  set F : Bel k → Prop := fun μ => μ.1.PosDef ∧ (∀ x, x ⬝ᵥ μ.1 *ᵥ x ≤ x ⬝ᵥ x) ∧ Belief.energy μ.1 μ.2 w ≤ E with hF
  -- where the doubt covers
  have two : ∀ μ, F μ → ∀ g a, |φ g a ⬝ᵥ (μ.2 - w)| ≤ θ / 2 + c * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a => by
    have z0 : 0 ≤ φ g a ⬝ᵥ μ.1 *ᵥ φ g a := Gaussian.form_nonneg hμ.1 _
    set z := φ g a ⬝ᵥ μ.1 *ᵥ φ g a
    have h1 : |φ g a ⬝ᵥ (μ.2 - w)| ≤ √E * √z := (LifeList.off_le hμ.1 _ _ _).trans (mul_le_mul_of_nonneg_right (Real.sqrt_le_sqrt hμ.2.2) (Real.sqrt_nonneg _))
    refine h1.trans ?_
    rw [← Real.sqrt_mul hE0.le]
    have h4 := sq_nonneg (θ - √(E * z))
    have h5 := Real.sq_sqrt (mul_nonneg hE0.le z0)
    rw [show θ / 2 + c * z = (θ ^ 2 + E * z) / (2 * θ) by rw [hcd]; field_simp, le_div_iff₀ (by positivity)]
    linarith
  set e : Bel k → G → A → ℝ := fun μ g a => priced φ c μ g a - W.r g a + (θ / 2 + ζ) with he
  have pe : ∀ μ g a, priced φ c μ g a = φ g a ⬝ᵥ μ.2 + c * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ g a => by rw [priced, smul_mulVec, dotProduct_smul, smul_eq_mul]
  have e0 : ∀ μ, F μ → ∀ g a, 0 ≤ e μ g a := fun μ hμ g a => by
    have h1 := (abs_le.1 (two μ hμ g a)).1
    have h2 := (abs_le.1 (hr' g a)).2
    rw [dotProduct_sub] at h1; simp only [he, pe]; linarith
  have e1 : ∀ μ, F μ → ∀ g a, e μ g a ≤ (θ + 2 * ζ) + E / θ * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) := fun μ hμ g a => by
    have h1 := (abs_le.1 (two μ hμ g a)).2
    have h2 := (abs_le.1 (hr' g a)).1
    have h3 : E / θ * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a) = 2 * (c * (φ g a ⬝ᵥ μ.1 *ᵥ φ g a)) := by rw [hcd]; field_simp
    rw [dotProduct_sub] at h1; simp only [he, pe]; linarith
  have e2 : ∀ μ, F μ → ∀ g a, e μ g a ≤ θ + 2 * ζ + E / θ * B := fun μ hμ g a =>
    (e1 μ hμ g a).trans (add_le_add_right (mul_le_mul_of_nonneg_left ((hμ.2.1 _).trans (hB g a)) (by positivity)) _)
  set u : Bel k → G → A → ℝ := priced φ c with hu
  set good : Mem G A k → Prop := fun ν => F ν.2.1 ∧ s ≤ ν.2.2.2 ∧ ∃ π', ν.2.2.1 = (mend (u ν.2.1))^[ν.2.2.2] π' with hgood
  have RH : 0 < R * H := by positivity
  -- what is owed of an episode, and what bounds it
  have ex : ∀ ν : Mem G A k, ∃ D cap : G → ℝ, (∀ g, left g + 1 = H → plan Q W.r H g ≤ along Q (fun _ => ν.2.2.1) W.r H g + D g ∧ cap g ≤ if good ν then Z else R * H) ∧ (∀ g, 0 ≤ cap g) ∧ (∀ g, left g = 0 → drop Q left ν.2.2.1 D g ≤ cap g) ∧
      (∀ g, good ν → drop Q left ν.2.2.1 D g ≤ e ν.2.1 g (ν.2.2.1 g)) ∧ ∀ g, 0 < left g → ∀ x, 0 < Q.c g (ν.2.2.1 g) x → drop Q left ν.2.2.1 D g + cap (Q.go g (ν.2.2.1 g) x) ≤ cap g := fun ν => by
    by_cases hg : good ν
    · obtain ⟨D, cap, h1, h2, h3, h4, h5⟩ := hcap ν.2.2.1 (e ν.2.1) fun g a => ⟨e0 _ hg.1 g a, e2 _ hg.1 g a⟩
      refine ⟨D, cap, fun g hl => ⟨?_, by rw [ite_eq_left hg]; exact (h1 g hl).2⟩, h2, h3, fun g _ => h4 g, h5⟩
      obtain ⟨hf, hj, π', hπ'⟩ := hg
      have i1 := short hlo hhi ν.2.2.1 H g
      have i2 := hs (u ν.2.1) π' _ g hj hl
      rw [← hπ'] at i2
      have i3 := along_le_plan (Q := Q) (u ν.2.1) (pick Q W.r) H g
      have i4 := along_le (Q := Q) (β := pick Q W.r) (e := fun g a => W.r g a - u ν.2.1 g a) (s := θ / 2 + ζ) (fun g a => by have := e0 _ hf g a; simp only [he] at this; linarith) H g
      rw [along_sub, ← plan_along] at i4
      have i5 : along Q (fun _ => ν.2.2.1) (e ν.2.1) H g = along Q (fun _ => ν.2.2.1) (u ν.2.1) H g - along Q (fun _ => ν.2.2.1) W.r H g + H * (θ / 2 + ζ) := by
        rw [← along_sub, ← along_const (Q := Q) (fun _ => ν.2.2.1) (θ / 2 + ζ) H g, ← along_add]
      have i6 := (h1 g hl).1
      rcases min_choice (R * H) (along Q (fun _ => ν.2.2.1) (e ν.2.1) H g) with h | h <;> rw [h] at i6 <;> linarith
    · obtain ⟨D, cap, h1, h2, h3, h4, h5⟩ := caps_any (least := R * H) K hR.le ν.2.2.1 (fun _ _ => R) fun g a => ⟨hR.le, le_rfl⟩
      refine ⟨D, cap, fun g hl => ⟨?_, by rw [ite_eq_right hg]; exact (h1 g hl).2⟩, h2, h3, fun g h => (hg h).elim, h5⟩
      have i1 := short hlo hhi ν.2.2.1 H g
      have i6 := (h1 g hl).1
      rw [along_const, mul_comm (H : ℝ), min_self] at i6; linarith
  choose D cap hD using ex
  have main := behind K (W := W) (write := note φ v) (hold := through mend left φ c κ) (fun g ν μ h => ite_eq_right h) (fun ν => ν.2.2.1) D (fun ν g h => ((hD ν).1 g h).1) (m := m) (μ₀ := fresh π₀) h0 C σ hx
  rw [← hN] at main
  refine main.trans ?_
  set bad : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => 1 / N * Real.exp (st n h) with hbad
  have fails : ∀ n h, Some l N x₁ n h → ¬F h.2.1.1 → 1 ≤ bad n h := fun n h hh hn => by
    have hP := (sd hh).now
    have h1 : E < Belief.energy h.2.1.1.1 h.2.1.1.2 w := not_le.1 fun hle => hn ⟨hP, (sd hh).one', hle⟩
    have h2 := Mm.nats_le hv hB0 Rd.key hh
    have h3 : 4 * Y ^ 2 / v * st n h = Belief.energy h.2.1.1.1 h.2.1.1.2 w - S ^ 2 + (Y + ζ) ^ 2 / v * Real.log h.2.1.1.1.det - 2 * ζ ^ 2 / v * ((N : ℝ) - n) := by
      rw [hst, stake, ← mul_assoc, show 4 * Y ^ 2 / v * (v / (4 * Y ^ 2)) = 1 by field_simp, one_mul]
    have h4 := mul_le_mul_of_nonneg_left h2 (by positivity : 0 ≤ (Y + ζ) ^ 2 / v)
    have h5 : 0 ≤ 2 * ζ ^ 2 / v * n := by positivity
    have h6 : E = S ^ 2 + (Y + ζ) ^ 2 / v * nats k B v N + 4 * Y ^ 2 / v * Real.log N + 2 * ζ ^ 2 / v * N := by rw [hE, reach]; ring
    have h7 : Real.log N ≤ st n h := le_of_mul_le_mul_left (by linarith : 4 * Y ^ 2 / v * Real.log N ≤ 4 * Y ^ 2 / v * st n h) (by positivity)
    have h8 := Real.exp_le_exp.2 h7
    rw [Real.exp_log hN'] at h8
    simp only [hbad]; rw [one_div, inv_mul_eq_div, one_le_div hN']; exact h8
  have fair : ∀ n h, Some l N x₁ (n + 1) h → ∑ o, l.p h (π n h) o * bad n (l.next h (π n h) o) ≤ bad (n + 1) h := fun n h hh => by
    have h1 := stake_step Mm hv hY hζ Rd hh (π n h)
    have e1 : ∑ o, l.p h (π n h) o * bad n (l.next h (π n h) o) = 1 / N * ∑ o, l.p h (π n h) o * Real.exp (st n (l.next h (π n h) o)) := by
      rw [mul_sum]; exact sum_congr rfl fun o _ => by simp only [hbad]; ring
    exact e1.trans_le (mul_le_mul_of_nonneg_left h1 (by positivity))
  -- the held belief may fail once, and then for good
  set q : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => if F h.2.2.2.1 then min 1 (bad n h) else 1 with hq
  have bad0 : ∀ n h, 0 ≤ bad n h := fun n h => by simp only [hbad]; positivity
  have q0 : ∀ n h, 0 ≤ q n h := fun n h => by simp only [hq]; split_ifs; exacts [le_min zero_le_one (bad0 _ _), zero_le_one]
  have q1 : ∀ n h, q n h ≤ 1 := fun n h => by simp only [hq]; split_ifs; exacts [min_le_left _ _, le_rfl]
  have nextν : ∀ h a o, (l.next h a o).2.2 = if left h.1 = 0 then renew mend φ c κ h.2.2 (l.next h a o).2.1.1 else h.2.2 := fun h a o => by
    by_cases e : left h.1 = 0
    · rw [ite_eq_left e]; exact ite_eq_left e
    · rw [ite_eq_right e]; exact ite_eq_right e
  have heldb : ∀ h a o, (l.next h a o).2.2.2.1 = h.2.2.2.1 ∨ (l.next h a o).2.2.2.1 = (l.next h a o).2.1.1 := fun h a o => by
    rw [nextν]
    split_ifs with e
    · rw [renew]; split_ifs
      · exact Or.inr rfl
      · exact Or.inl rfl
    · exact Or.inl rfl
  have qs : ∀ n h, Some l N x₁ (n + 1) h → ∑ o, l.p h (π n h) o * q n (l.next h (π n h) o) ≤ q (n + 1) h := fun n h hh => by
    have a1 : ∑ o, l.p h (π n h) o * q n (l.next h (π n h) o) ≤ 1 := by
      calc _ ≤ ∑ o, l.p h (π n h) o * 1 := sum_le_sum fun o _ => mul_le_mul_of_nonneg_left (q1 _ _) (l.nn _ _ _)
        _ = 1 := by rw [← sum_mul, l.one, one_mul]
    by_cases hf : F h.2.2.2.1
    · have : q (n + 1) h = min 1 (bad (n + 1) h) := ite_eq_left hf
      rw [this]
      refine le_min a1 (le_trans (sum_le_sum fun o _ => ?_) (fair n h hh))
      rcases (l.nn h (π n h) o).eq_or_lt with e | e
      · rw [← e, zero_mul, zero_mul]
      · refine mul_le_mul_of_nonneg_left ?_ e.le
        simp only [hq]
        split_ifs with hf'
        · exact min_le_right _ _
        · rcases heldb h (π n h) o with e' | e'
          · rw [e'] at hf'; exact (hf' hf).elim
          · rw [e'] at hf'; exact fails n _ (hh.next trivial e) hf'
    · rw [show q (n + 1) h = 1 from ite_eq_right hf]; exact a1
  set room : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => Gaussian.room v B n h.2.1.1.1 with hroom
  set J : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => (room n h + Real.log h.2.2.2.1.1.det - Real.log h.2.1.1.1.det) / Real.log κ with hJd
  set owe : ℕ → G × Mem G A k × Mem G A k → ℝ := fun n h => ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J n h + (((n - 1) / H : ℕ) : ℝ) * q n h with howe
  have room0 : ∀ n h, Some l N x₁ n h → 0 ≤ room n h := fun n h hh => Gaussian.room_nonneg hv hB0 (sd hh).now n
  have J0 : ∀ n h, Some l N x₁ n h → 0 ≤ J n h := fun n h hh => div_nonneg (by
    have := Real.log_le_log (sd hh).now.det_pos ((sd hh).fell.trans (sd hh).less)
    linarith [room0 n h hh]) lκ.le
  -- one write
  have wr : ∀ n h o, Some l N x₁ (n + 1) h → room n (l.next h (π n h) o) + Real.log (1 + φ h.1 (π n h) ⬝ᵥ h.2.1.1.1 *ᵥ φ h.1 (π n h) / v) ≤ room (n + 1) h ∧
      Real.log (l.next h (π n h) o).2.1.1.1.det + Real.log (1 + φ h.1 (π n h) ⬝ᵥ h.2.1.1.1 *ᵥ φ h.1 (π n h) / v) = Real.log h.2.1.1.1.det := fun n h o hh =>
    ⟨Gaussian.room_step hv (hB h.1 _) (sd hh).now n, Gaussian.logdet_step (φ := φ h.1 (π n h)) hv (sd hh).now⟩
  have turn : ∀ n h o, Some l N x₁ (n + 1) h → 0 < l.p h (π n h) o →
      (if left h.1 = 0 ∧ (l.next h (π n h) o).2.2.2.2.2 < s then (1 : ℝ) else 0) + ((s - 1 - (l.next h (π n h) o).2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J n (l.next h (π n h) o) ≤ ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J (n + 1) h := fun n h o hh hp => by
    obtain ⟨w1, w2⟩ := wr n h o hh
    have hh' := hh.next (o := o) trivial hp
    have d' := (sd hh').now.det_pos
    set h' := l.next h (π n h) o with hh'd
    have sn : (0 : ℝ) ≤ ((s - 1 : ℕ) : ℝ) := Nat.cast_nonneg _
    have same : h'.2.2.2.1 = h.2.2.2.1 → J n h' ≤ J (n + 1) h := fun e' => by
      simp only [hJd]; rw [e']; exact div_le_div_of_nonneg_right (by linarith) lκ.le
    by_cases e : left h.1 = 0
    · have en : h'.2.2 = renew mend φ c κ h.2.2 h'.2.1.1 := (nextν h _ o).trans (ite_eq_left e)
      by_cases hr : κ * h'.2.1.1.1.det ≤ h.2.2.2.1.1.det
      · rw [renew, ite_eq_left hr] at en
        have k1 : h'.2.2.2.1 = h'.2.1.1 := by rw [en]
        have k2 : h'.2.2.2.2.2 = 1 := by rw [en]
        have k3 : J n h' + 1 ≤ J (n + 1) h := by
          have := Real.log_le_log (mul_pos hκ0 d') hr
          rw [Real.log_mul hκ0.ne' d'.ne'] at this
          simp only [hJd]; rw [k1, div_add_one lκ.ne']; exact div_le_div_of_nonneg_right (by linarith) lκ.le
        have k4 : (if left h.1 = 0 ∧ h'.2.2.2.2.2 < s then (1 : ℝ) else 0) + ((s - 1 - h'.2.2.2.2.2 : ℕ) : ℝ) ≤ ((s - 1 : ℕ) : ℝ) := by
          rw [k2]
          by_cases hs2 : 1 < s
          · rw [ite_eq_left ⟨e, hs2⟩]; exact_mod_cast (by omega : 1 + (s - 1 - 1) ≤ s - 1)
          · rw [ite_eq_right fun h => hs2 h.2, zero_add]; exact_mod_cast (by omega : s - 1 - 1 ≤ s - 1)
        have k5 := mul_le_mul_of_nonneg_left k3 sn
        linarith [Nat.cast_nonneg (α := ℝ) (s - 1 - h.2.2.2.2.2)]
      · rw [renew, ite_eq_right hr] at en
        have k1 := mul_le_mul_of_nonneg_left (same (by rw [en])) sn
        have k2 : h'.2.2.2.2.2 = h.2.2.2.2.2 + 1 := by rw [en]
        have k4 : (if left h.1 = 0 ∧ h'.2.2.2.2.2 < s then (1 : ℝ) else 0) + ((s - 1 - h'.2.2.2.2.2 : ℕ) : ℝ) ≤ ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) := by
          rw [k2]
          by_cases hs2 : h.2.2.2.2.2 + 1 < s
          · rw [ite_eq_left ⟨e, hs2⟩]; exact_mod_cast (by omega : 1 + (s - 1 - (h.2.2.2.2.2 + 1)) ≤ s - 1 - h.2.2.2.2.2)
          · rw [ite_eq_right fun h => hs2 h.2, zero_add]; exact_mod_cast (by omega : s - 1 - (h.2.2.2.2.2 + 1) ≤ s - 1 - h.2.2.2.2.2)
        linarith
    · have en : h'.2.2 = h.2.2 := (nextν h _ o).trans (ite_eq_right e)
      have k1 := mul_le_mul_of_nonneg_left (same (by rw [en])) sn
      rw [ite_eq_right fun h => e h.1, en]; linarith
  have T := count K (l := l) (π := π) (N := N) (g₀ := g₀) (μ₀ := fresh π₀) h0 (good := good) (x := fun h => drop Q left h.2.2.2.2.1 (D h.2.2) h.1) (cap := fun h => cap h.2.2 h.1)
    (y := fun h => φ h.1 (h.2.2.2.2.1 h.1) ⬝ᵥ h.2.2.2.1.1 *ᵥ φ h.1 (h.2.2.2.2.1 h.1) / (κ * v)) (gone := fun h => Real.log h.2.2.1.1.det - Real.log h.2.1.1.1.det) (room := room) (owe := owe) (Z := Z) (Dₗ := R * H) (t := θ + 2 * ζ) (a := κ * v * E / θ)
    hZ RH.le (by positivity) (by positivity)
    (go := fun h a o ho => ⟨fun h1 => ⟨(come_left K ho).1 h1, (nextν h a o).trans (ite_eq_right h1.ne')⟩, fun h1 => (come_left K ho).2 h1⟩)
    (cap_nn := fun n h _ => (hD h.2.2).2.1 h.1) (cap_start := fun n h _ h1 => ((hD h.2.2).1 h.1 h1).2)
    (cap_end := fun n h _ h1 => (hD h.2.2).2.2.1 h.1 h1)
    (cap_step := fun n h o hh h1 ho => by
      have en : (l.next h (π n h) o).2.2 = h.2.2 := (nextν h _ o).trans (ite_eq_right h1.ne')
      rw [en]
      exact come_is (W := W) (P := fun g' => drop Q left h.2.2.2.2.1 (D h.2.2) h.1 + cap h.2.2 g' ≤ cap h.2.2 h.1) (fun x hx => (hD h.2.2).2.2.2.2 h.1 h1 x hx) ho)
    (near := fun n h _ hg => by
      refine ((hD h.2.2).2.2.2.1 h.1 hg).trans ((e1 _ hg.1 _ _).trans (le_of_eq ?_))
      field_simp)
    (gone_nn := fun n h hh => sub_nonneg.2 (Real.log_le_log (sd hh).now.det_pos (sd hh).fell))
    (gone_start := fun n h hh h1 => by rw [(sd hh).begin_ h1, sub_self])
    (room_nn := room0)
    (spends := fun n h o hh ho => by
      obtain ⟨w1, w2⟩ := wr n h o hh
      have S1 := sd hh
      set f := φ h.1 (π n h) with hf
      set z := f ⬝ᵥ h.2.1.1.1 *ᵥ f with hz
      have z0 : 0 ≤ z := Gaussian.form_nonneg S1.now f
      have z1 : 0 < 1 + z / v := by positivity
      refine ⟨Real.log (1 + z / v), Real.log_nonneg (le_add_of_nonneg_right (by positivity)), w1, ?_, fun h1 => ?_⟩
      · rw [Real.exp_add, Real.exp_log z1, Real.exp_sub, Real.exp_log S1.start.det_pos, Real.exp_log S1.now.det_pos, mul_add, mul_one]
        refine add_le_add_right ?_ _
        change f ⬝ᵥ h.2.2.2.1.1 *ᵥ f / (κ * v) ≤ _
        rw [div_mul_div_comm, div_le_div_iff₀ (by positivity) (mul_pos S1.now.det_pos hv)]
        have h3 := S1.form f
        have h4 := mul_le_mul_of_nonneg_left S1.ripe z0
        calc f ⬝ᵥ h.2.2.2.1.1 *ᵥ f * (h.2.1.1.1.det * v) = f ⬝ᵥ h.2.2.2.1.1 *ᵥ f * h.2.1.1.1.det * v := by ring
          _ ≤ z * (κ * h.2.2.1.1.det) * v := mul_le_mul_of_nonneg_right (h3.trans h4) hv.le
          _ = _ := by ring
      · have en : (l.next h (π n h) o).2.2 = h.2.2 := (nextν h _ o).trans (ite_eq_right h1.ne')
        rw [en]; linarith)
    (owe_nn := fun h hh => add_nonneg (add_nonneg (Nat.cast_nonneg _) (mul_nonneg (Nat.cast_nonneg _) (J0 0 h hh))) (mul_nonneg (Nat.cast_nonneg _) (q0 _ _)))
    (owe_in := fun n h hh h1 => by
      have eo : owe (n + 1) h = ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J (n + 1) h + ((n / H : ℕ) : ℝ) * q (n + 1) h := by simp only [howe, Nat.add_sub_cancel]
      rw [eo]
      refine avg_le (l.nn h _) (l.one h _) (Nat.cast_nonneg _) (fun o e => ?_) (qs n h hh)
      have h3 := turn n h o hh e
      rw [ite_eq_right fun h => h1.ne' h.1, zero_add] at h3
      have h4 : (((n - 1) / H : ℕ) : ℝ) ≤ ((n / H : ℕ) : ℝ) := by exact_mod_cast Nat.div_le_div_right (Nat.sub_le n 1)
      exact add_le_add h3 (mul_le_mul_of_nonneg_right h4 (q0 _ _)))
    (owe_end := fun n h hh h1 => by
      have cl := clocked K (l := l) (fun _ _ _ => rfl) (fun _ _ _ => rfl) (m := m) (x₀ := x₁) h0 hN hh
      obtain ⟨m', hm'⟩ := cl.resolve_left (Nat.succ_ne_zero n)
      have hn : n = m' * H := by omega
      have eo : owe (n + 1) h = ((s - 1 - h.2.2.2.2.2 : ℕ) : ℝ) + ((s - 1 : ℕ) : ℝ) * J (n + 1) h + ((n / H : ℕ) : ℝ) * q (n + 1) h := by simp only [howe, Nat.add_sub_cancel]
      rw [eo]
      refine avg_le (l.nn h _) (l.one h _) (Nat.cast_nonneg _) (fun o e => ?_) (qs n h hh)
      have h3 := turn n h o hh e
      have q0' := q0 n (l.next h (π n h) o)
      rcases Nat.eq_zero_or_pos n with n0 | n0
      · subst n0
        have : (0 : ℝ) ≤ if left h.1 = 0 ∧ (l.next h (π 0 h) o).2.2.2.2.2 < s then (1 : ℝ) else 0 := by split_ifs <;> norm_num
        simp only [true_or, ite_true, howe, Nat.zero_sub, Nat.zero_div, Nat.cast_zero, zero_mul, add_zero, zero_add]
        linarith
      · have m0 : 0 < m' := Nat.pos_of_ne_zero fun e => by rw [e, zero_mul] at hn; omega
        have d1 : n / H = m' := by rw [hn]; exact Nat.mul_div_cancel _ hH
        have d2 : (n - 1) / H = m' - 1 := by
          obtain ⟨j, rfl⟩ : ∃ j, m' = j + 1 := ⟨m' - 1, by omega⟩
          rw [Nat.div_eq_iff hH]; rw [hn, Nat.succ_mul]; constructor <;> simp only [Nat.add_sub_cancel] <;> omega
        have d3 : (((n - 1) / H : ℕ) : ℝ) + 1 = ((n / H : ℕ) : ℝ) := by rw [d1, d2]; exact_mod_cast Nat.sub_add_cancel m0
        have d4 : (if n = 0 ∨ good (l.next h (π n h) o).2.2 then (0 : ℝ) else 1) ≤ (if left h.1 = 0 ∧ (l.next h (π n h) o).2.2.2.2.2 < s then (1 : ℝ) else 0) + q n (l.next h (π n h) o) := by
          by_cases hg : good (l.next h (π n h) o).2.2
          · rw [ite_eq_left (Or.inr hg)]; split_ifs <;> linarith
          · rw [ite_eq_right (not_or.2 ⟨n0.ne', hg⟩)]
            by_cases hf : F (l.next h (π n h) o).2.2.2.1
            · by_cases hj : (l.next h (π n h) o).2.2.2.2.2 < s
              · rw [ite_eq_left ⟨h1, hj⟩]; linarith
              · exact (hg ⟨hf, not_lt.1 hj, (sd (hh.next (o := o) trivial e)).way⟩).elim
            · rw [show q n (l.next h (π n h) o) = 1 from ite_eq_right hf]; split_ifs <;> linarith
        rw [← d3, add_mul, one_mul]
        simp only [howe]; linarith)
  refine T.trans ?_
  -- the sum
  have h3 := Mm.room_le hv Rd.key (.start (N := N))
  rw [Mm.P0, det_one, Real.log_one, neg_zero, zero_add] at h3
  have h3' : room N x₁ ≤ nats k B v N := h3
  have eU : Z / (κ * v * E / θ) = Z * θ / (κ * v * E) := by field_simp
  rw [eU]
  have U0 : 0 ≤ Z / Real.log (1 + Z * θ / (κ * v * E)) := div_nonneg hZ.le (Real.log_nonneg (le_add_of_nonneg_right (by positivity)))
  have g1 := mul_le_mul_of_nonneg_left h3' U0
  have F1 : F (1, 0) := ⟨.one, fun x => by simp, by simp only [Belief.energy, inv_one, one_mulVec, sub_zero]; exact hS.trans hSE⟩
  have b1 : bad N x₁ ≤ 1 / N := by
    have h5 : Real.exp (st N x₁) ≤ 1 := Real.exp_le_one_iff.2 (by
      simp only [hst, hx₁, fresh, stake, Matrix.det_one, Real.log_one, Belief.energy, inv_one, one_mulVec, sub_zero, sub_self, mul_zero, add_zero]
      exact mul_nonpos_of_nonneg_of_nonpos (by positivity) (sub_nonpos.2 hS))
    simpa only [hbad, mul_one] using mul_le_mul_of_nonneg_left h5 (by positivity : (0 : ℝ) ≤ 1 / N)
  have b2 : q N x₁ ≤ 1 / N := by
    have : q N x₁ = min 1 (bad N x₁) := ite_eq_left F1
    rw [this]; exact (min_le_right _ _).trans b1
  have b3 : R * H * ((((N - 1) / H : ℕ) : ℝ) * q N x₁) ≤ R := by
    have h6 : (((N - 1) / H : ℕ) : ℝ) * H ≤ N := by exact_mod_cast (Nat.div_mul_le_self _ _).trans (Nat.sub_le _ _)
    calc _ ≤ R * H * ((((N - 1) / H : ℕ) : ℝ) * (1 / N)) := mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_left b2 (Nat.cast_nonneg _)) RH.le
      _ = R * ((((N - 1) / H : ℕ) : ℝ) * H / N) := by ring
      _ ≤ R * 1 := mul_le_mul_of_nonneg_left ((div_le_one hN').2 h6) hR.le
      _ = R := mul_one _
  have j1 : J N x₁ ≤ nats k B v N / Real.log κ := by
    have e6 : J N x₁ = (room N x₁ + Real.log (1 : Matrix k k ℝ).det - Real.log (1 : Matrix k k ℝ).det) / Real.log κ := rfl
    rw [e6]; exact div_le_div_of_nonneg_right (by linarith) lκ.le
  have s1 : ((s - 1 : ℕ) : ℝ) = s - 1 := by rw [Nat.cast_sub hs1, Nat.cast_one]
  have s0 : (0 : ℝ) ≤ s - 1 := by rw [← s1]; exact Nat.cast_nonneg _
  have o1 : owe N x₁ = (s - 1) + (s - 1) * J N x₁ + (((N - 1) / H : ℕ) : ℝ) * q N x₁ := by
    simp only [howe]; rw [show (s - 1 - x₁.2.2.2.2.2 : ℕ) = s - 1 from rfl, s1]
  have i1 : (if good (fresh π₀) then (0 : ℝ) else 1) ≤ 1 := by split_ifs <;> norm_num
  have g2 : R * H * ((if good (fresh π₀) then 0 else 1) + owe N x₁) ≤ R * H * (s + (s - 1) * (nats k B v N / Real.log κ)) + R := by
    have := mul_le_mul_of_nonneg_left (add_le_add i1 (add_le_add_right (mul_le_mul_of_nonneg_left j1 s0) ((s : ℝ) - 1))) RH.le
    rw [o1]; linarith
  have g3 : Z * (nats k B v N / Real.log (1 + Z * θ / (κ * v * E))) = Z / Real.log (1 + Z * θ / (κ * v * E)) * nats k B v N := by ring
  rw [g3]
  linarith

/-- **The rows `s = 1`, proved**: bettered within the sweep. Any moves. -/
theorem once_pass [Nonempty k] (K : Clock Q H left) (hv : 0 < v) (hY : 0 < Y) (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ) (hκ : 1 < κ) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (hZ : 0 < Z) (hcap : Caps Q left H (R * H) (θ + 2 * ζ + E / θ * B) Z) (π₀ : G → A)
    {m : ℕ} (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes (fun u => pass Q left u H) W left φ v (E / (2 * θ)) κ) acts N (g₀, fresh π₀, fresh π₀) ≤
      N * (θ + 2 * ζ) + Z * (nats k B v N / Real.log (1 + Z * θ / (κ * v * E))) + R * H + R := by
  have h := once_any K hv hY hS0 hR hθ hκ hr' hc hS hB hE hlo hhi (one_pass K) le_rfl hZ hcap π₀ hN h0 C σ hx
  simpa using h

/-- Sure moves: `episodes`, but for `κ` within the log and one episode more. -/
theorem once_pass_sure [Nonempty k] (K : Clock Q H left) {away : G → A → G} (hm : ∀ g a x, 0 < Q.c g a x → 0 < left g → Q.go g a x = away g a) (hv : 0 < v) (hY : 0 < Y) (hS0 : 0 < S) (hR : 0 < R) (hθ : 0 < θ) (hκ : 1 < κ) (hr' : ∀ g a, |W.r g a - φ g a ⬝ᵥ w| ≤ ζ) (hc : ∀ g a o, 0 < W.p g a o → |W.pay g a o - W.r g a| ≤ Y) (hS : w ⬝ᵥ w ≤ S ^ 2) (hB : ∀ g a, φ g a ⬝ᵥ φ g a ≤ B)
    (hE : E = reach k ζ Y S B v N) (hlo : ∀ g a, lo ≤ W.r g a) (hhi : ∀ g a, W.r g a ≤ lo + R) (π₀ : G → A)
    {m : ℕ} (hN : N = (m + 1) * H) (h0 : left g₀ + 1 = H) {H' : Type*} {L : Life H' A O} {b : H' → G} (C : Over W L b) (σ : ℕ → H' → A) {x₀ : H'} (hx : b x₀ = g₀) :
    earn L σ N x₀ - earn (goes (fun u => pass Q left u H) W left φ v (E / (2 * θ)) κ) acts N (g₀, fresh π₀, fresh π₀) ≤
      N * (θ + 2 * ζ) + R * H * (nats k B v N / Real.log (1 + R * H * θ / (κ * v * E))) + R * H + R := by
  have hH : 0 < H := by omega
  have RH : 0 < R * H := mul_pos hR (Nat.cast_pos.2 hH)
  exact once_pass K hv hY hS0 hR hθ hκ hr' hc hS hB hE hlo hhi RH (caps_sure K hm RH.le) π₀ hN h0 C σ hx
end Agent

section Errs
variable {G A X : Type*} [Fintype X] [Fintype A] [Nonempty A] {Q : Map G A X} {H : ℕ} {left : G → ℕ}

/-- Whatever way is gone, what is paid and what the critic misses on it come to no more than it tells at the start; on its own best way, to just that. -/
lemma tells (K : Clock Q H left) (u q : G → A → ℝ) (β : ℕ → G → A) : ∀ n g, left g + 1 = n → along Q β u n g + along Q β (off Q left u (best q) q) n g ≤ top q g ∧ ((∀ n, β n = best q) → along Q β u n g + along Q β (off Q left u (best q) q) n g = top q g)
  | 0, _, h => by omega
  | n + 1, g, h => by
    have hn : left g = n := by omega
    have e : along Q β u (n + 1) g + along Q β (off Q left u (best q) q) (n + 1) g = q g (β n g) - (if left g = 0 then 0 else ∑ x, Q.c g (β n g) x * top q (Q.go g (β n g) x)) + ∑ x, Q.c g (β n g) x * (along Q β u n (Q.go g (β n g) x) + along Q β (off Q left u (best q) q) n (Q.go g (β n g) x)) := by
      simp only [along, off, best_top, mul_add, sum_add_distrib]; ring
    rw [e]
    rcases Nat.eq_zero_or_pos n with e' | e'
    · subst e'; rw [ite_eq_left hn]; simp only [along, add_zero, mul_zero, sum_const_zero, sub_zero]
      exact ⟨le_top _ _ _, fun hb => by rw [hb]; exact best_top _ _⟩
    · rw [ite_eq_right (by omega)]
      constructor
      · have h1 := tick_sum K (f := fun g' => along Q β u n g' + along Q β (off Q left u (best q) q) n g') (f' := top q) g (β n g) hn (fun g' h2 => (tells K u q β n g' h2).1) fun e _ => by omega
        linarith [le_top q g (β n g)]
      · intro hb
        have h1 := tick_eq K (f := fun g' => along Q β u n g' + along Q β (off Q left u (best q) q) n g') (f' := top q) g (β n g) hn (fun g' h2 => (tells K u q β n g' h2).2 hb) fun e _ => by omega
        rw [h1, hb, best_top q g]; ring

/-- **Where `Ψ` must be right.** No premise on the errors. They count on the own way, where too much is told, and on the way of the best plan, where too little is. Everywhere else `Ψ` may be as wrong as it likes. -/
theorem errs_where (K : Clock Q H left) (u q : G → A → ℝ) (n g) (hg : left g + 1 = n) :
    plan Q u n g - along Q (fun _ => best q) u n g ≤ along Q (fun _ => best q) (off Q left u (best q) q) n g - along Q (pick Q u) (off Q left u (best q) q) n g := by
  have h1 := (tells K u q (fun _ => best q) n g hg).2 fun _ => rfl
  have h2 := (tells K u q (pick Q u) n g hg).1
  rw [plan_along]; linarith

/-- A door and two rooms: the act done at the door chooses the room. All is sure. -/
def two : Map (Option Bool) Bool Unit where
  c _ _ _ := 1
  go g a _ := match g with | none => some a | some _ => none
  nn _ _ _ := zero_le_one
  one _ _ := by simp
/-- Acts left. -/
def tleft (g : Option Bool) : ℕ := match g with | none => 1 | some _ => 0
lemma two_clock : Clock two 2 tleft where
  lt g := by cases g <;> simp [tleft]
  tick g a x _ h := by cases g <;> simp [tleft, two] at *
  fresh g a x _ h := by cases g <;> simp [tleft, two] at *
  law g g' a a' h h' f := by cases g <;> cases g' <;> simp [tleft, two] at *
/-- The door's first act pays a quarter, the second room pays 1. -/
noncomputable def pays (g : Option Bool) (a : Bool) : ℝ := match g with | none => if a then 0 else 1 / 4 | some b => if b then 1 else 0
/-- What the critic tells: nothing of the second room. -/
noncomputable def tellt (g : Option Bool) (a : Bool) : ℝ := match g with | none => if a then 0 else 1 / 4 | some _ => 0

/-- **Right wherever one goes, wrong for ever.** At the door, at both acts there, and in the room it comes to, the critic misses its next word by nothing, and what is lived never shows otherwise. Its one error is in the room it never comes to, and three quarters of the best an episode can pay are lost. -/
theorem unseen : best tellt none = false ∧ (∀ a, off two tleft pays (best tellt) tellt none a = 0) ∧ (∀ a, off two tleft pays (best tellt) tellt (some false) a = 0) ∧ (∀ a, off two tleft pays (best tellt) tellt (some true) a = -1) ∧
    plan two pays 2 none - along two (fun _ => best tellt) pays 2 none = 3 / 4 := by
  have b : best tellt none = false := by
    by_contra h
    have h1 := best_top tellt none; have h2 := le_top tellt none false
    rw [← h1, Bool.eq_true_of_not_eq_false h] at h2; simp [tellt] at h2; norm_num at h2
  refine ⟨b, fun a => ?_, fun a => ?_, fun a => ?_, ?_⟩
  · cases a <;> simp [off, tleft, two, pays, tellt]
  · simp [off, tleft, pays, tellt]
  · simp [off, tleft, pays, tellt]
  · have s1 : ∀ b, univ.sup' univ_nonempty (fun a : Bool => pays (some b) a) = if b then 1 else 0 := fun b => by
      refine le_antisymm (sup'_le _ _ fun a _ => by cases b <;> simp [pays]) (le_trans (by cases b <;> simp [pays]) (le_sup' (fun a : Bool => pays (some b) a) (mem_univ true)))
    have p : plan two pays 2 none = 1 := by
      have e : ∀ b, plan two pays 1 (some b) = if b then 1 else 0 := fun b => by rw [← s1 b]; simp [plan, two]
      refine le_antisymm (sup'_le _ _ fun a _ => ?_) ?_
      · cases a <;> simp [two, pays] <;> simp only [plan, sum_const_zero, mul_zero, add_zero, s1] <;> norm_num
      · have h := plan_ge (Q := two) pays 1 none true
        have e2 : pays none true + ∑ x, two.c none true x * plan two pays 1 (two.go none true x) = 1 := by
          have e3 : ∀ x, two.c none true x * plan two pays 1 (two.go none true x) = 1 := fun x => by
            change 1 * plan two pays 1 (some true) = 1
            rw [e true]; simp
          rw [sum_congr rfl fun x _ => e3 x]; simp [pays]
        rwa [e2] at h
    rw [p]; simp only [along, b]; simp [two, pays]; norm_num
end Errs

section Round
open PricedEpisodes (price later price_asks price_key)

/-- The key of each of two ways. -/
noncomputable def way (s : ℝ) (b : Bool) : Bool → ℝ := Pi.single b s

lemma later_inv {f τ : ℝ} (hf : 0 ≤ f) (hτ : 0 < τ) (h : Bool) (i : ℕ) :
    (later (Matrix.diagonal fun b => if b = h then f else 0) τ i (1 : Matrix Bool Bool ℝ))⁻¹ = Matrix.diagonal fun b => (1 + i / τ * if b = h then f else 0)⁻¹ := by
  refine Matrix.inv_eq_right_inv ?_
  rw [later, ← Matrix.diagonal_one, ← Matrix.diagonal_smul, Matrix.diagonal_add, Matrix.diagonal_mul_diagonal]
  congr 1; funext b
  have : 0 < 1 + (i : ℝ) / τ * (if b = h then f else 0) := by
    have : 0 ≤ (if b = h then f else 0) := by split_ifs <;> [exact hf; exact le_rfl]
    positivity
  simp only [Pi.smul_apply, smul_eq_mul]; exact mul_inv_cancel₀ this.ne'

lemma asked {s τ : ℝ} (hτ : 0 < τ) (h b : Bool) (n : ℕ) :
    way s b ⬝ᵥ price (fun l : Bool => Pi.single l (1 : ℝ)) (vecMulVec (way s h) (way s h)) τ n 1 *ᵥ way s b = 1 / (2 * τ) * ∑ i ∈ range n, (s * (1 + i / τ * if b = h then s ^ 2 else 0)⁻¹) ^ 2 := by
  have F : vecMulVec (way s h) (way s h) = Matrix.diagonal fun b => if b = h then s ^ 2 else 0 := by
    ext i j; cases h <;> cases i <;> cases j <;> simp [way, vecMulVec_apply, sq]
  rw [← price_key, price_asks, F]
  refine congrArg _ (sum_congr rfl fun i _ => ?_)
  rw [later_inv (sq_nonneg s) hτ]
  cases h <;> cases b <;> simp [way, dotProduct, mulVec, vecMulVec_apply, Matrix.diagonal_apply] <;> ring

/-- **It does go round by the price itself.** `P = 1`, `D = 1`; way `b` has the key `s` along `b`, and `F` is what the HELD way shows, `s²` along its own. Whatever `τ > 0` and for any two or more episodes to come, there is a margin `μ` such that, at every belief whose two ways are within `μ` by the mean, each held makes the other the better. -/
theorem goes_round_real {s τ : ℝ} (hs : s ≠ 0) (hτ : 0 < τ) {n : ℕ} (hn : 2 ≤ n) : ∃ μ > 0, ∀ m : Bool → ℝ, |way s true ⬝ᵥ m - way s false ⬝ᵥ m| < μ →
    let told : Bool → Bool → ℝ := fun held b => way s b ⬝ᵥ m + way s b ⬝ᵥ price (fun l : Bool => Pi.single l (1 : ℝ)) (vecMulVec (way s held) (way s held)) τ n 1 *ᵥ way s b
    ∀ held, told held held < told held (!held) := by
  have s2 : 0 < s ^ 2 := by positivity
  set a : ℝ := ∑ i ∈ range n, (s * (1 + i / τ * s ^ 2)⁻¹) ^ 2 with ha
  have lt : a < ∑ i ∈ range n, s ^ 2 := by
    have one : ∀ i : ℕ, (s * (1 + i / τ * s ^ 2)⁻¹) ^ 2 = s ^ 2 * ((1 + i / τ * s ^ 2)⁻¹) ^ 2 := fun i => mul_pow _ _ _
    refine sum_lt_sum (fun i _ => ?_) ⟨1, mem_range.2 (by omega), ?_⟩
    · have h1 : 1 ≤ 1 + (i : ℝ) / τ * s ^ 2 := le_add_of_nonneg_right (by positivity)
      rw [one]; exact mul_le_of_le_one_right s2.le (pow_le_one₀ (by positivity) (inv_le_one_of_one_le₀ h1))
    · have h1 : 1 < 1 + ((1 : ℕ) : ℝ) / τ * s ^ 2 := lt_add_of_pos_right _ (by positivity)
      rw [one]; exact mul_lt_of_lt_one_right s2 (pow_lt_one₀ (by positivity) (inv_lt_one_of_one_lt₀ h1) two_ne_zero)
  refine ⟨1 / (2 * τ) * ((∑ i ∈ range n, s ^ 2) - a), mul_pos (by positivity) (sub_pos.2 lt), fun m hm => ?_⟩
  intro told held
  have own : told held held = way s held ⬝ᵥ m + 1 / (2 * τ) * a := by simp only [told, asked hτ, ite_true, ha]
  have oth : told held (!held) = way s (!held) ⬝ᵥ m + 1 / (2 * τ) * ∑ i ∈ range n, s ^ 2 := by
    simp only [told, asked hτ]; congr 2; exact sum_congr rfl fun i _ => by cases held <;> simp
  rw [own, oth]
  rw [mul_sub, abs_lt] at hm
  cases held <;> simp only [Bool.not_true, Bool.not_false] <;> linarith [hm.1, hm.2]
end Round
end Checks
end NextKeys
end Bamdp

#print axioms Bamdp.NextKeys.Checks.pass_plan
#print axioms Bamdp.NextKeys.Checks.pass_fixed
#print axioms Bamdp.NextKeys.Checks.one_pass
#print axioms Bamdp.NextKeys.Checks.many
#print axioms Bamdp.NextKeys.Checks.once_any
#print axioms Bamdp.NextKeys.Checks.once_pass
#print axioms Bamdp.NextKeys.Checks.once_pass_sure
#print axioms Bamdp.NextKeys.Checks.errs_where
#print axioms Bamdp.NextKeys.Checks.unseen
#print axioms Bamdp.NextKeys.Checks.goes_round_real
