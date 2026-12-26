import BamdpKalmanHead

/-!
# The plain KDA write as the second head

One vector of weights for a claim, written by `W ← W + β (target - φ·W) φ`: erase along the key, write along the key, no doubt of the keys kept. That is the write of a delta attention layer without decay, and costs the width, not its square.

* `plain_le`: on every record `(1 - β L) headSq ≤ luckSq + S / β`, `S` the squared length of the best weights, `L` that of a key.
* `plain_learns`: so it is a second head in the sense of `SecondHead.Learns`, with `G = S / β + 4 Y² β L N`. The best `β` makes that `4 Y √(S L N)` (`best_write`; `N ≥ S L / (4 Y²)`, for `β L ≤ 1`), where the Kalman filter has `v S + 4 Y² d log N`.
* `plain_exact`: without chance in the targets and with `β L = 1/2` it is off by at most `4 S L` in its whole life, whatever its length and whatever the width.
* `plain_life`: `kalman_life` with this head.

So the guarantee outlives the cheap write, at a worse rate: `√(N J G)` is of order `N^(3/4)` where the filter's is `√N` with logarithms. What is lost comes from chance alone.
What it does not say. Each claim has weights of its own; finding the claim of the best score is as open as before. The keys are given, not learned. `β` is fixed and must know `N`. `plain_life` inherits every limit of `one_life`, its size with chance too.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace SecondHead
open UntilWrong (Step World)

variable {X A O ι : Type*} [Fintype O] {k : Type*} [Fintype k] [DecidableEq k]

/-- The weights after a record. -/
noncomputable def delta (c : Claims X A ι) (f : X → A → k → ℝ) (β : ℝ) (i : ι) : List (Step X A) → k → ℝ
  | [] => 0
  | s :: R => delta c f β i R + (β * (c.target i s - f s.x s.a ⬝ᵥ delta c f β i R)) • f s.x s.a

/-- What it foretells, clipped to what a target can be. -/
noncomputable def plain (c : Claims X A ι) (f : X → A → k → ℝ) (β Y : ℝ) : Head X A ι := fun i R x a => max (-Y) (min Y (f x a ⬝ᵥ delta c f β i R))

variable {w : World X A O} {c : Claims X A ι} {f : X → A → k → ℝ} {β Y L : ℝ} {i : ι}

/-- One write: the way left to the best weights shrinks by what the memory was off by, but for chance. -/
lemma write_step (hβ : 0 ≤ β) {φ : k → ℝ} (hφ : φ ⬝ᵥ φ ≤ L) (M W : k → ℝ) (y : ℝ) :
    (M + (β * (y - φ ⬝ᵥ M)) • φ - W) ⬝ᵥ (M + (β * (y - φ ⬝ᵥ M)) • φ - W) + β * (1 - β * L) * (y - φ ⬝ᵥ M) ^ 2 ≤ (M - W) ⬝ᵥ (M - W) + β * (y - φ ⬝ᵥ W) ^ 2 := by
  set e := y - φ ⬝ᵥ M with he
  have h1 : (M + (β * e) • φ - W) ⬝ᵥ (M + (β * e) • φ - W) = (M - W) ⬝ᵥ (M - W) + 2 * (β * e) * (φ ⬝ᵥ M - φ ⬝ᵥ W) + (β * e) ^ 2 * (φ ⬝ᵥ φ) := by
    rw [show M + (β * e) • φ - W = (M - W) + (β * e) • φ by abel, add_dotProduct, dotProduct_add, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_dotProduct, dotProduct_smul,
      dotProduct_comm (M - W) φ, dotProduct_sub φ]
    simp only [smul_eq_mul]; ring
  have h2 := mul_le_mul_of_nonneg_left hφ (sq_nonneg (β * e))
  have h3 : φ ⬝ᵥ M - φ ⬝ᵥ W = (y - φ ⬝ᵥ W) - e := by rw [he]; ring
  rw [h1, h3]
  nlinarith [mul_nonneg hβ (sq_nonneg (e - (y - φ ⬝ᵥ W)))]

/-- The plain write against any fixed weights, on every record. -/
lemma plain_le (hβ : 0 < β) (hβL : β * L ≤ 1) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (W : k → ℝ) : ∀ R : List (Step X A), (∀ s ∈ R, |c.target i s| ≤ Y) →
    β * (1 - β * L) * headSq c (plain c f β Y) i R + (delta c f β i R - W) ⬝ᵥ (delta c f β i R - W) ≤ W ⬝ᵥ W + β * along (fun _ s => (c.target i s - f s.x s.a ⬝ᵥ W) ^ 2) R
  | [], _ => by simp [headSq, along, delta]
  | s :: R, hY => by
    have ih := plain_le hβ hβL hL W R fun t ht => hY t (List.mem_cons_of_mem _ ht)
    have h1 := write_step hβ.le (hL s.x s.a) (delta c f β i R) W (c.target i s)
    have h2 := mul_le_mul_of_nonneg_left (clip_sq (z := f s.x s.a ⬝ᵥ delta c f β i R) (hY s List.mem_cons_self)).1 (mul_nonneg hβ.le (sub_nonneg.2 hβL))
    simp only [headSq, along, delta] at ih ⊢
    unfold plain at ih ⊢
    linarith

lemma head_sq_le (hY : 0 ≤ Y) : ∀ R : List (Step X A), (∀ s ∈ R, |c.target i s| ≤ Y) → headSq c (plain c f β Y) i R ≤ R.length * (4 * Y ^ 2)
  | [], _ => by simp [headSq, along]
  | s :: R, h => by
    have ih := head_sq_le hY R fun t ht => h t (List.mem_cons_of_mem _ ht)
    have h2 := (clip_sq (z := f s.x s.a ⬝ᵥ delta c f β i R) (h s List.mem_cons_self)).2
    simp only [headSq, along, List.length_cons] at ih ⊢
    unfold plain at ih ⊢
    push_cast; linarith

lemma along_luck {W : k → ℝ} (hW : ∀ x a, mid w c i x a = f x a ⬝ᵥ W) : ∀ R : List (Step X A), along (fun _ s => (c.target i s - f s.x s.a ⬝ᵥ W) ^ 2) R = luckSq w c i R
  | [] => rfl
  | s :: R => by
    have ih := along_luck hW R
    simp only [luckSq, along, luck, hW] at ih ⊢
    rw [ih]; ring

/-- **The plain write learns the targets of every claim whose mean target is linear in the keys.** -/
theorem plain_learns (hβ : 0 < β) (hβL : β * L ≤ 1) (hL0 : 0 ≤ L) (hY0 : 0 ≤ Y) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (hY : ∀ x a o, |c.target i (w.step x a o)| ≤ Y)
    {W : k → ℝ} (hW : ∀ x a, mid w c i x a = f x a ⬝ᵥ W) {N : ℕ} {R : List (Step X A)} (hN : R.length ≤ N) (hm : Made w R) :
    headSq c (plain c f β Y) i R ≤ luckSq w c i R + ((W ⬝ᵥ W) / β + 4 * Y ^ 2 * (β * L * N)) := by
  have hr : ∀ s ∈ R, |c.target i s| ≤ Y := fun s hs => by obtain ⟨o, ho⟩ := hm s hs; rw [ho]; exact hY _ _ _
  have h1 := plain_le hβ hβL hL W R hr
  have h2 := head_sq_le (f := f) (β := β) hY0 R hr
  have h3 : 0 ≤ (delta c f β i R - W) ⬝ᵥ (delta c f β i R - W) := sum_nonneg fun _ _ => mul_self_nonneg _
  have hn : (R.length : ℝ) ≤ N := Nat.cast_le.2 hN
  have h4 : headSq c (plain c f β Y) i R ≤ N * (4 * Y ^ 2) := h2.trans (mul_le_mul_of_nonneg_right hn (by positivity))
  have h5 := mul_le_mul_of_nonneg_left h4 (mul_nonneg hβ.le hL0)
  rw [along_luck hW] at h1
  have h6 : (1 - β * L) * headSq c (plain c f β Y) i R ≤ (W ⬝ᵥ W) / β + luckSq w c i R := by
    rw [← mul_le_mul_iff_right₀ hβ, mul_add, mul_div_cancel₀ _ hβ.ne']; linarith
  linarith

/-- **Without chance it is off by a fixed amount in its whole life**, however long, however wide. -/
theorem plain_exact (hL0 : 0 < L) (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) {W : k → ℝ} {R : List (Step X A)} (hY : ∀ s ∈ R, |c.target i s| ≤ Y) (hW : ∀ s ∈ R, c.target i s = f s.x s.a ⬝ᵥ W) :
    headSq c (plain c f (1 / (2 * L)) Y) i R ≤ 4 * L * (W ⬝ᵥ W) := by
  have hb : 1 / (2 * L) * L = 1 / 2 := by field_simp
  have h1 := plain_le (c := c) (i := i) (by positivity : 0 < 1 / (2 * L)) (by rw [hb]; norm_num) hL W R hY
  have h2 : ∀ R : List (Step X A), (∀ s ∈ R, c.target i s = f s.x s.a ⬝ᵥ W) → along (fun _ s => (c.target i s - f s.x s.a ⬝ᵥ W) ^ 2) R = 0 := by
    intro R
    induction R with
    | nil => intro _; rfl
    | cons s R ih => intro h; simp only [along]; rw [ih fun t ht => h t (List.mem_cons_of_mem _ ht), h s List.mem_cons_self]; ring
  have h3 : 0 ≤ (delta c f (1 / (2 * L)) i R - W) ⬝ᵥ (delta c f (1 / (2 * L)) i R - W) := sum_nonneg fun _ _ => mul_self_nonneg _
  rw [h2 R hW, hb, mul_zero, add_zero] at h1
  have h4 := mul_le_mul_of_nonneg_left (show 1 / (2 * L) * (1 - 1 / 2) * headSq c (plain c f (1 / (2 * L)) Y) i R ≤ W ⬝ᵥ W by linarith) (by positivity : 0 ≤ 4 * L)
  have h5 : 4 * L * (1 / (2 * L) * (1 - 1 / 2) * headSq c (plain c f (1 / (2 * L)) Y) i R) = headSq c (plain c f (1 / (2 * L)) Y) i R := by field_simp; ring
  linarith

/-- The size of the write that costs least. -/
lemma best_write {S N : ℝ} (hS : 0 < S) (hL : 0 < L) (hN : 0 < N) (hY : 0 < Y) :
    S / (√(S / (L * N)) / (2 * Y)) + 4 * Y ^ 2 * (√(S / (L * N)) / (2 * Y) * L * N) = 4 * Y * √(S * L * N) := by
  have h1 : √(S / (L * N)) * (L * N) = √(S * L * N) := by
    rw [show S * L * N = S / (L * N) * (L * N) ^ 2 by field_simp, Real.sqrt_mul (by positivity), Real.sqrt_sq (by positivity)]
  have hq : 0 < √(S / (L * N)) := Real.sqrt_pos.2 (by positivity)
  have h2 : S / √(S / (L * N)) = √(S * L * N) := by
    rw [← h1, div_eq_iff hq.ne', mul_right_comm, Real.mul_self_sqrt (by positivity)]; field_simp
  calc _ = 2 * Y * (S / √(S / (L * N))) + 2 * Y * (√(S / (L * N)) * (L * N)) := by field_simp; ring
    _ = _ := by rw [h1, h2]; ring

/-- **Claims, a plain KDA memory beside them, one life.** -/
theorem plain_life [Fintype ι] {g : Head X A ι} (hg : g = plain c f β Y) {p : ι → ℝ} {b D η ε ζ S : ℝ} {pick : List (Step X A) → ι} {N : ℕ} (hβ : 0 < β) (hβL : β * L ≤ 1) (hL0 : 0 ≤ L) (hY0 : 0 ≤ Y)
    (hL : ∀ x a, f x a ⬝ᵥ f x a ≤ L) (hY : ∀ i x a o, |c.target i (w.step x a o)| ≤ Y) {F : ι → k → ℝ} (hF : ∀ i x a, mid w c i x a = f x a ⬝ᵥ F i) (hS : ∀ i, F i ⬝ᵥ F i ≤ S)
    (hS0 : 0 ≤ S) (hp0 : ∀ i, 0 ≤ p i) {i₀ : ι} (h0 : ∀ s, |off w c i₀ s| ≤ ζ) {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hη : 0 < η) (hb : 0 < b) (hε : 0 ≤ ε)
    (hpi : ∑ i, Real.exp (-p i / (4 * B ^ 2)) ≤ 1) (hp : ∀ R j, score c g p η j R ≤ score c g p η (pick R) R + ε) (hl : ∀ i x a o, |luck w c i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M)
    {G : ℝ} (hG : G = S / β + 4 * Y ^ 2 * (β * L * N)) (hr : ∀ i s, off w c i s ^ 2 ≤ b + G)
    (W : New w c (b + G)) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (UntilWrong.tot Step.r) N [] x₀ - w.mean (live c g p pick (b + G)) (UntilWrong.tot Step.r) N [] x₀
      ≤ D * (2 * J + 2) + N * (η * (25 / 12 * (b + G) + debt p b ζ N i₀) + ε + ζ) + 9 / 2 * J / η + N * (M + B) * (3 * Real.exp (-b / (4 * B ^ 2))) := by
  refine one_life (fun R hN hm i => ?_) (by rw [hG]; positivity) hp0 h0 hB hM0 hη hb hε hpi hp hl hD hM hr W hJ x₀ π
  have h1 := plain_learns (i := i) hβ hβL hL0 hY0 hL (hY i) (hF i) hN hm
  have h2 := div_le_div_of_nonneg_right (hS i) hβ.le
  rw [hg, hG]; linarith [hp0 i]

end SecondHead
end Bamdp

#print axioms Bamdp.SecondHead.plain_exact
#print axioms Bamdp.SecondHead.best_write
#print axioms Bamdp.SecondHead.plain_life
