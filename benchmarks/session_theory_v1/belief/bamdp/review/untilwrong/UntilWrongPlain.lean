import UntilWrongPrior
import BamdpPlainHead

/-!
The plain write as second head: an instance, its rate, and what it pays when chance is small.

* `Two.instance_plain`: every hypothesis of `plain_life` met in both worlds of `Two`.
* `plain_rate`: the rate `N^(3/4)` from `plain_life`, with `β`, `b` and `η` chosen and every constant written out.
* `learns_by_chance`: what the plain write pays goes with the chance `B`, not with the size `Y` of the targets. `plain_rate_by_chance`: the same rate with `B` in the place of `Y`.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace UntilWrong
namespace Checks
open SecondHead (plain delta headSq luckSq along Made Learns)

namespace Two
/-- Every hypothesis of `plain_life`, met in both worlds by one rule. `must_learn`: the two worlds can't both be served without learning. -/
theorem instance_plain {b η β : ℝ} (hb : 1 ≤ b) (hη : 0 < η) (hβ : 0 < β) (hβ1 : β ≤ 1) (N : ℕ) : ∃ pick, ∀ (θ x₀ : Bool) (π),
    let G := 16 / β + 4 * 2 ^ 2 * (β * 1 * N)
    let J := Fintype.card (Bool × Bool) * Real.log (1 + N * 1 * 4 / (Fintype.card (Bool × Bool) * (b + G)))
    (w θ).mean π (tot Step.r) N [] x₀ - (w θ).mean (SecondHead.live c2 (plain c2 f β 2) (fun _ => 4 * 1 ^ 2 * Real.log 2) pick (b + G)) (tot Step.r) N [] x₀
      ≤ 1 * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + SecondHead.debt (fun _ => 4 * 1 ^ 2 * Real.log 2) b 0 N θ) + 0 + 0) + 9 / 2 * J / η + N * (1 + 1) * (3 * Real.exp (-b / (4 * 1 ^ 2))) := by
  obtain ⟨pick, hp⟩ := exists_best (plain c2 f β 2) η
  refine ⟨pick, fun θ x₀ π => ?_⟩
  have hG : (0 : ℝ) ≤ 16 / β + 4 * 2 ^ 2 * (β * 1 * N) := by positivity
  have ha : 0 < b + (16 / β + 4 * 2 ^ 2 * (β * 1 * N)) := by linarith
  exact SecondHead.plain_life (w := w θ) (c := c2) (f := f) (β := β) (Y := 2) (L := 1) (g := plain c2 f β 2) rfl (S := 16) hβ (by linarith) zero_le_one (by norm_num) keyL (target_le θ)
    (F := best θ) (mid_key θ) (best_le θ) (by norm_num) p0_nonneg (i₀ := θ) (fun s => by rw [off_eq]; simp) one_pos zero_le_one hη (by linarith) le_rfl kraft hp (luck_le θ) spread2 (short2 θ) rfl
    (fun i s => (off_le θ i s).trans (by linarith)) (SecondHead.New.linear ha (by norm_num : (0 : ℝ) < 4) (gap θ) (gap_le θ) (off_key θ))
    (fun R hR => by have := SecondHead.learned_le ha (by norm_num : (0 : ℝ) < 4) (gap θ) (gap_le θ) (off_key θ) zero_le_one keyL R; rw [hR] at this; exact this) x₀ π
end Two

section Rate
variable {X A O ι : Type*} [Fintype O] {k : Type*} [Fintype k] [DecidableEq k] {w : World X A O} {c : SecondHead.Claims X A ι} {f : X → A → k → ℝ}

/-- What stands before `√N` in what a claim may be off by. -/
noncomputable def kappa (B H Z S L q : ℝ) : ℝ := 49 / 12 * (8 * B ^ 2 + H) + 25 / 3 * (Z * √(S * L)) + 14 / 3 * q

/-- Any second head that pays `4 Z √(S L N)` to learn gives `N^(3/4)`. -/
theorem rate_of_learns [Fintype ι] {g : SecondHead.Head X A ι} {p : ι → ℝ} {D η S L Z H : ℝ} {pick : List (Step X A) → ι} {N : ℕ} (hN : 1 ≤ N) (hL : Learns w c g p (4 * Z * √(S * L * N)) N) (hS : 0 ≤ S) (hL0 : 0 ≤ L) (hZ : 0 ≤ Z) (hH : 0 < H)
    (hp0 : ∀ i, 0 ≤ p i) {i₀ : ι} (h0 : ∀ s, |SecondHead.off w c i₀ s| ≤ 0) {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hJ0 : 0 < J)
    (hη : η = √(9 * J / (2 * (N * (kappa B H Z S L (p i₀) * √N))))) (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1)
    (hp : ∀ R j, SecondHead.score c g p η j R ≤ SecondHead.score c g p η (pick R) R + 0) (hl : ∀ i x a o, |SecondHead.luck w c i (w.step x a o)| ≤ B) (hD : ∀ i x y, c.v i x - c.v i y ≤ D)
    (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hr : ∀ i s, SecondHead.off w c i s ^ 2 ≤ H) {b : ℝ} (hb : b = 4 * B ^ 2 * Real.log N + H)
    (W : SecondHead.New w c (b + 4 * Z * √(S * L * N))) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (SecondHead.live c g p pick (b + 4 * Z * √(S * L * N))) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + √(18 * J * kappa B H Z S L (p i₀)) * (N : ℝ) ^ (3 / 4 : ℝ) + 3 * (M + B) := by
  have hN1 : (1 : ℝ) ≤ N := Nat.one_le_cast.2 hN
  have hN0 : (0 : ℝ) < N := by linarith
  have hs1 : 1 ≤ √(N : ℝ) := Real.one_le_sqrt.2 hN1
  have hlog0 := Real.log_nonneg hN1
  have hlog : Real.log N ≤ 2 * √N := by
    have h1 := Real.log_le_sub_one_of_pos (Real.sqrt_pos.2 hN0)
    have h2 := Real.log_sqrt hN0.le
    linarith
  have hb0 : 0 < b := by rw [hb]; positivity
  have hG0 : 0 ≤ 4 * Z * √(S * L * N) := by positivity
  have hq := hp0 i₀
  have hκ : 0 < kappa B H Z S L (p i₀) := by unfold kappa; positivity
  set κ := kappa B H Z S L (p i₀) with hκ'
  have hT : 0 < N * (κ * √N) := by positivity
  have hη0 : 0 < η := by rw [hη]; exact Real.sqrt_pos.2 (by positivity)
  have h := SecondHead.one_life hL hG0 hp0 h0 hB hM0 hη0 hb0 le_rfl hpi hp hl hD hM (fun i s => (hr i s).trans (by rw [hb]; nlinarith [mul_nonneg (by positivity : 0 ≤ 4 * B ^ 2) hlog0])) W hJ x₀ π
  refine h.trans ?_
  -- what a claim may be off by
  have hbs : b ≤ (8 * B ^ 2 + H) * √N := by
    have h1 := mul_le_mul_of_nonneg_left hlog (by positivity : 0 ≤ 4 * B ^ 2)
    have h2 := mul_le_mul_of_nonneg_left hs1 hH.le
    rw [hb]; linarith
  have hGs : 4 * Z * √(S * L * N) = 4 * (Z * √(S * L)) * √N := by rw [Real.sqrt_mul (by positivity)]; ring
  have hK : 25 / 12 * (b + 4 * Z * √(S * L * N)) + SecondHead.debt p b 0 N i₀ ≤ κ * √N := by
    have h2 := mul_le_mul_of_nonneg_left hs1 hq
    rw [hκ', kappa, hGs, SecondHead.debt]; nlinarith
  -- the doubt that costs least
  have hη2 : η ^ 2 * (N * (κ * √N)) = 9 / 2 * J := by rw [hη, Real.sq_sqrt (by positivity)]; field_simp
  have h9 : 9 / 2 * J / η = η * (N * (κ * √N)) := by rw [div_eq_iff hη0.ne', ← hη2]; ring
  have hsum : 2 * (η * (N * (κ * √N))) = √(18 * J * κ) * (N : ℝ) ^ (3 / 4 : ℝ) := by
    have e1 : (N : ℝ) ^ (3 / 4 : ℝ) = √(N * √N) := by
      rw [Real.sqrt_eq_rpow, Real.sqrt_eq_rpow]
      nth_rw 2 [← Real.rpow_one (N : ℝ)]
      rw [← Real.rpow_add hN0, ← Real.rpow_mul hN0.le]; norm_num
    rw [e1, ← Real.sqrt_mul (by positivity)]
    refine (Real.sqrt_eq_iff_mul_self_eq (by positivity) (by positivity)).2 ?_ |>.symm
    symm
    calc 2 * (η * (N * (κ * √N))) * (2 * (η * (N * (κ * √N)))) = 4 * (η ^ 2 * (N * (κ * √N))) * (N * (κ * √N)) := by ring
      _ = _ := by rw [hη2]; ring
  have h5 : N * (η * (25 / 12 * (b + 4 * Z * √(S * L * N)) + SecondHead.debt p b 0 N i₀) + 0 + 0) ≤ η * (N * (κ * √N)) := by
    have := mul_le_mul_of_nonneg_left hK (mul_nonneg hN0.le hη0.le); linarith
  -- being misled
  have h6 : Real.exp (-b / (4 * B ^ 2)) ≤ 1 / N := by
    rw [one_div, ← Real.exp_log (inv_pos.2 hN0), Real.log_inv]
    refine Real.exp_le_exp.2 ?_
    rw [div_le_iff₀ (by positivity), hb]; nlinarith
  have h7 : N * (M + B) * (3 * Real.exp (-b / (4 * B ^ 2))) ≤ 3 * (M + B) := by
    have := mul_le_mul_of_nonneg_left h6 (by positivity : 0 ≤ 3 * (N * (M + B)))
    have e : 3 * (N * (M + B)) * (1 / (N : ℝ)) = 3 * (M + B) := by field_simp
    linarith
  rw [h9, ← hsum]; linarith

/-- **The rate claimed for the plain write**, by the `β` of `best_write`: `N^(3/4) √J`, `J` the nats, once `N` is long enough for `β L ≤ 1`. -/
theorem plain_rate [Fintype ι] {g : SecondHead.Head X A ι} {β Y : ℝ} (hg : g = plain c f β Y) {p : ι → ℝ} {D η S L H : ℝ} {pick : List (Step X A) → ι} {N : ℕ} (hN : 1 ≤ N) (hS : 0 < S) (hL0 : 0 < L) (hY0 : 0 < Y) (hH : 0 < H)
    (hβ : β = √(S / (L * N)) / (2 * Y)) (hlong : S * L ≤ 4 * Y ^ 2 * N) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (hY : ∀ i x a o, |c.target i (w.step x a o)| ≤ Y)
    {F : ι → k → ℝ} (hF : ∀ i x a, SecondHead.mid w c i x a = f x a ⬝ᵥ F i) (hFS : ∀ i, F i ⬝ᵥ F i ≤ S)
    (hp0 : ∀ i, 0 ≤ p i) {i₀ : ι} (h0 : ∀ s, |SecondHead.off w c i₀ s| ≤ 0) {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hJ0 : 0 < J)
    (hη : η = √(9 * J / (2 * (N * (kappa B H Y S L (p i₀) * √N))))) (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1)
    (hp : ∀ R j, SecondHead.score c g p η j R ≤ SecondHead.score c g p η (pick R) R + 0) (hl : ∀ i x a o, |SecondHead.luck w c i (w.step x a o)| ≤ B) (hD : ∀ i x y, c.v i x - c.v i y ≤ D)
    (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hr : ∀ i s, SecondHead.off w c i s ^ 2 ≤ H) {b : ℝ} (hb : b = 4 * B ^ 2 * Real.log N + H)
    (W : SecondHead.New w c (b + 4 * Y * √(S * L * N))) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (SecondHead.live c g p pick (b + 4 * Y * √(S * L * N))) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + √(18 * J * kappa B H Y S L (p i₀)) * (N : ℝ) ^ (3 / 4 : ℝ) + 3 * (M + B) := by
  have hN0 : (0 : ℝ) < N := Nat.cast_pos.2 (by omega)
  have hβ0 : 0 < β := by rw [hβ]; have := Real.sqrt_pos.2 (by positivity : 0 < S / (L * N)); positivity
  have hβL : β * L ≤ 1 := by
    have h1 : √(S / (L * N)) ≤ 2 * Y / L := Real.sqrt_le_iff.2 ⟨by positivity, by
      rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
      have := mul_le_mul_of_nonneg_left hlong hL0.le; nlinarith⟩
    rw [hβ, div_mul_eq_mul_div, div_le_one (by positivity)]
    have := mul_le_mul_of_nonneg_right h1 hL0.le
    rwa [div_mul_cancel₀ _ hL0.ne'] at this
  refine rate_of_learns hN (fun R hR hm i => ?_) hS.le hL0.le hY0.le hH hp0 h0 hB hM0 hJ0 hη hpi hp hl hD hM hr hb W hJ x₀ π
  have h1 := SecondHead.plain_learns (i := i) hβ0 hβL hL0.le hY0.le hL (hY i) (hF i) hR hm
  have h2 := div_le_div_of_nonneg_right (hFS i) hβ0.le
  have h3 := SecondHead.best_write hS hL0 hN0 hY0
  rw [← hβ] at h3
  rw [hg]; linarith [hp0 i]

lemma luck_total {i : ι} {B : ℝ} (hl : ∀ x a o, |SecondHead.luck w c i (w.step x a o)| ≤ B) : ∀ R : List (Step X A), Made w R → luckSq w c i R ≤ R.length * B ^ 2
  | [], _ => by simp [luckSq, along]
  | s :: R, h => by
    have ih := luck_total hl R fun t ht => h t (List.mem_cons_of_mem _ ht)
    obtain ⟨o, ho⟩ := h s List.mem_cons_self
    have h1 : SecondHead.luck w c i s ^ 2 ≤ B ^ 2 := by have := hl s.x s.a o; rw [← ho] at this; exact sq_le_sq' (abs_le.1 this).1 (abs_le.1 this).2
    simp only [luckSq, along, List.length_cons] at ih ⊢
    push_cast; linarith

/-- **What the plain write pays goes with chance.** `4 Y² β L N` of `plain_learns` becomes `2 B² β L N`, for `β L ≤ 1/2`. With no chance `2 S / β` is left, as in `plain_exact`. -/
theorem learns_by_chance {i : ι} {β Y L B : ℝ} (hβ : 0 < β) (hβL : β * L ≤ 1 / 2) (hL0 : 0 ≤ L) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (hY : ∀ x a o, |c.target i (w.step x a o)| ≤ Y) (hl : ∀ x a o, |SecondHead.luck w c i (w.step x a o)| ≤ B)
    {W : k → ℝ} (hW : ∀ x a, SecondHead.mid w c i x a = f x a ⬝ᵥ W) {N : ℕ} {R : List (Step X A)} (hN : R.length ≤ N) (hm : Made w R) :
    headSq c (plain c f β Y) i R ≤ luckSq w c i R + 2 * ((W ⬝ᵥ W) / β + B ^ 2 * (β * L * N)) := by
  have hr : ∀ s ∈ R, |c.target i s| ≤ Y := fun s hs => by obtain ⟨o, ho⟩ := hm s hs; rw [ho]; exact hY _ _ _
  have h1 := SecondHead.plain_le hβ (by linarith) hL W R hr
  rw [SecondHead.along_luck hW] at h1
  have h3 : 0 ≤ (delta c f β i R - W) ⬝ᵥ (delta c f β i R - W) := sum_nonneg fun _ _ => mul_self_nonneg _
  have h4 : luckSq w c i R ≤ N * B ^ 2 := (luck_total hl R hm).trans (mul_le_mul_of_nonneg_right (Nat.cast_le.2 hN) (sq_nonneg B))
  have hx : 0 ≤ β * L := mul_nonneg hβ.le hL0
  have h5 := mul_le_mul_of_nonneg_left h4 hx
  have hW0 : 0 ≤ (W ⬝ᵥ W) / β := div_nonneg (sum_nonneg fun _ _ => mul_self_nonneg _) hβ.le
  have h6 : (1 - β * L) * headSq c (plain c f β Y) i R ≤ (W ⬝ᵥ W) / β + luckSq w c i R := by
    rw [← mul_le_mul_iff_right₀ hβ, mul_add, mul_div_cancel₀ _ hβ.ne']; linarith
  have h7 : 0 ≤ B ^ 2 * (β * L * N) := by positivity
  by_cases h8 : headSq c (plain c f β Y) i R ≤ luckSq w c i R
  · linarith
  · nlinarith [mul_nonneg (sub_nonneg.2 hβL) (sub_nonneg.2 (not_le.1 h8).le)]

/-- **The same rate with chance `B` in the place of the size `Y`.** For `N ≥ 4 S L / B²`. -/
theorem plain_rate_by_chance [Fintype ι] {g : SecondHead.Head X A ι} {β Y B : ℝ} (hg : g = plain c f β Y) {p : ι → ℝ} {D η S L H : ℝ} {pick : List (Step X A) → ι} {N : ℕ} (hN : 1 ≤ N) (hS : 0 < S) (hL0 : 0 < L) (hH : 0 < H) (hB : 0 < B)
    (hβ : β = √(S / (L * N)) / B) (hlong : 4 * (S * L) ≤ B ^ 2 * N) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (hY : ∀ i x a o, |c.target i (w.step x a o)| ≤ Y)
    {F : ι → k → ℝ} (hF : ∀ i x a, SecondHead.mid w c i x a = f x a ⬝ᵥ F i) (hFS : ∀ i, F i ⬝ᵥ F i ≤ S)
    (hp0 : ∀ i, 0 ≤ p i) {i₀ : ι} (h0 : ∀ s, |SecondHead.off w c i₀ s| ≤ 0) {M J : ℝ} (hM0 : 0 ≤ M) (hJ0 : 0 < J)
    (hη : η = √(9 * J / (2 * (N * (kappa B H B S L (p i₀) * √N))))) (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1)
    (hp : ∀ R j, SecondHead.score c g p η j R ≤ SecondHead.score c g p η (pick R) R + 0) (hl : ∀ i x a o, |SecondHead.luck w c i (w.step x a o)| ≤ B) (hD : ∀ i x y, c.v i x - c.v i y ≤ D)
    (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hr : ∀ i s, SecondHead.off w c i s ^ 2 ≤ H) {b : ℝ} (hb : b = 4 * B ^ 2 * Real.log N + H)
    (W : SecondHead.New w c (b + 4 * B * √(S * L * N))) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (SecondHead.live c g p pick (b + 4 * B * √(S * L * N))) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + √(18 * J * kappa B H B S L (p i₀)) * (N : ℝ) ^ (3 / 4 : ℝ) + 3 * (M + B) := by
  have hN0 : (0 : ℝ) < N := Nat.cast_pos.2 (by omega)
  have hβ0 : 0 < β := by rw [hβ]; have := Real.sqrt_pos.2 (by positivity : 0 < S / (L * N)); positivity
  have hβL : β * L ≤ 1 / 2 := by
    have h1 : √(S / (L * N)) ≤ B / (2 * L) := Real.sqrt_le_iff.2 ⟨by positivity, by
      rw [div_pow, div_le_div_iff₀ (by positivity) (by positivity)]
      have := mul_le_mul_of_nonneg_left hlong hL0.le; nlinarith⟩
    rw [hβ, div_mul_eq_mul_div, div_le_iff₀ hB]
    have := mul_le_mul_of_nonneg_right h1 hL0.le
    have e : B / (2 * L) * L = 1 / 2 * B := by field_simp
    linarith
  refine rate_of_learns hN (fun R hR hm i => ?_) hS.le hL0.le hB.le hH hp0 h0 hB hM0 hJ0 hη hpi hp hl hD hM hr hb W hJ x₀ π
  have h1 := learns_by_chance (i := i) hβ0 hβL hL0.le hL (hY i) (hl i) (hF i) hR hm
  have h2 := div_le_div_of_nonneg_right (hFS i) hβ0.le
  have h3 := SecondHead.best_write hS hL0 hN0 (half_pos hB)
  rw [show 2 * (B / 2) = B by ring, ← hβ] at h3
  rw [hg]; nlinarith [hp0 i]
end Rate

end Checks
end UntilWrong
end Bamdp

#print axioms Bamdp.UntilWrong.Checks.Two.instance_plain
#print axioms Bamdp.UntilWrong.Checks.plain_rate
#print axioms Bamdp.UntilWrong.Checks.learns_by_chance
#print axioms Bamdp.UntilWrong.Checks.plain_rate_by_chance
