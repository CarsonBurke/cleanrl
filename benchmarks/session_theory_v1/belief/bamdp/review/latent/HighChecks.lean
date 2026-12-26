import BamdpHighStart

/-!
# Checks of `BamdpHighStart`

* `lumped_is_worth`: with full writes the claim of `lasts` after `n` tries **is** the discounted worth of `n` acts at cost `c` and then `h`. So at `α = 1` `lasts` is about the discounted aim, whoever follows it.
* `start_needed`: at any discount, 1 too, hope survives `k` tries only if `k α c < h`. A long view alone isn't enough.
* `small_steps`: small writes keep hope. At `γ = .99` and `h = 310 c`, 25,000 tries are survived with `α = .001`.
* `staged`: if the latent tells the stages of practice apart, hope never ends, at any discount and any start above 0.
* `spill_bounded`: `spill` with keys, weights and pays that stay bounded however high the start, and with a strict gap.
* `start_helps`: but for the two keys of `spill`, known beforehand, and weights up to 1, one high start is safe.
* `trapped`: `learner_loss` holds while the learner has shut itself off from all pay. `with_back`: what it says where one can get back.
-/

open Finset Matrix
namespace Bamdp
namespace HighChecks
open HighStart

theorem lumped_is_worth (γ c h : ℝ) (n : ℕ) : lumped γ 1 c h n = γ ^ n * h - c * ∑ i ∈ range n, γ ^ i := by
  induction n with
  | zero => simp [lumped]
  | succ n ih =>
    have e : ∑ i ∈ range (n + 1), γ ^ i = γ * ∑ i ∈ range n, γ ^ i + 1 := by
      rw [sum_range_succ', mul_sum]; simp only [pow_succ, pow_zero]; congr 1; exact sum_congr rfl fun _ _ => mul_comm _ _
    rw [lumped, ih, e, pow_succ]; ring

theorem start_needed {γ α c h : ℝ} (hγ : 0 ≤ γ) (hγ1 : γ ≤ 1) (hα : 0 ≤ α) (hα1 : α ≤ 1) (hc : 0 ≤ c) (k : ℕ) (still : 0 < lumped γ α c h k) : k * (α * c) < h := by
  have key : ∀ k : ℕ, lumped γ α c h k ≤ max 0 (h - k * (α * c)) := fun k => by
    induction k with
    | zero => simp [lumped]
    | succ k ih =>
      have e : lumped γ α c h (k + 1) = (1 - α * (1 - γ)) * lumped γ α c h k - α * c := by rw [lumped]; ring
      have g0 : 0 ≤ 1 - α * (1 - γ) := by nlinarith
      have g1 : 1 - α * (1 - γ) ≤ 1 := by nlinarith
      have hac := mul_nonneg hα hc
      have m0 : 0 ≤ max 0 (h - k * (α * c)) := le_max_left _ _
      have h1 : lumped γ α c h (k + 1) ≤ max 0 (h - k * (α * c)) - α * c := by
        rw [e]; linarith [mul_le_mul_of_nonneg_left ih g0, mul_le_mul_of_nonneg_right g1 m0]
      refine h1.trans ?_
      push_cast
      rcases max_cases 0 (h - k * (α * c)) with ⟨h2, _⟩ | ⟨h2, _⟩ <;> rw [h2]
      · exact (by linarith : (0:ℝ) - α * c ≤ 0).trans (le_max_left _ _)
      · exact le_trans (by linarith) (le_max_right _ _)
  have := still.trans_le (key k)
  rcases lt_max_iff.1 this with h1 | h1
  · exact absurd h1 (lt_irrefl _)
  · linarith

/-- The other way round: hope does survive `k` tries if `k α ((1 - γ) h + c) < h`. So small writes keep it, at any discount. -/
theorem small_steps {γ α c h : ℝ} (hγ1 : γ ≤ 1) (hα : 0 ≤ α) (hα1 : α * (1 - γ) ≤ 1) (hc : 0 ≤ c) (hh : 0 ≤ h) (k : ℕ) (few : k * (α * ((1 - γ) * h + c)) < h) : 0 < lumped γ α c h k := by
  have key : ∀ k : ℕ, lumped γ α c h k ≤ h ∧ h - k * (α * ((1 - γ) * h + c)) ≤ lumped γ α c h k := fun k => by
    induction k with
    | zero => simp [lumped]
    | succ k ih =>
      have e : lumped γ α c h (k + 1) = lumped γ α c h k - α * (1 - γ) * lumped γ α c h k - α * c := by rw [lumped]; ring
      have g : 0 ≤ α * (1 - γ) := mul_nonneg hα (by linarith)
      have h1 := mul_le_mul_of_nonneg_left ih.1 g
      have h2 := mul_le_mul_of_nonneg_left ih.1 (show 0 ≤ 1 - α * (1 - γ) by linarith)
      have h3 := mul_nonneg hα hc
      have h4 := mul_nonneg g hh
      rw [e]; push_cast
      constructor <;> linarith [ih.2]
  linarith [(key k).2]

example (k : ℕ) (hk : k ≤ 25000) : 0 < lumped 0.99 0.001 1 310 k := by
  have : (k:ℝ) ≤ 25000 := by exact_mod_cast hk
  exact small_steps (by norm_num) (by norm_num) (by norm_num) (by norm_num) (by norm_num) k (by norm_num; linarith)

/-- Practice claims, one for each stage; try `t` is made at stage `t`, and only its claim is written. -/
noncomputable def stages (γ α c h : ℝ) : ℕ → ℕ → ℝ
  | 0 => fun _ => h
  | t + 1 => Function.update (stages γ α c h t) t (stages γ α c h t t + α * (-c + γ * stages γ α c h t (t + 1) - stages γ α c h t t))

theorem staged (γ α c h : ℝ) (t : ℕ) : ∀ i ≥ t, stages γ α c h t i = h := by
  induction t with
  | zero => exact fun _ _ => rfl
  | succ t ih => intro i hi; rw [stages, Function.update_of_ne (by omega)]; exact ih i (by omega)

theorem spill_bounded (w : Fin 2 → ℝ) (hw : 0 < w ⬝ᵥ w) : ∃ θ x o : Fin 2 → ℝ, x ⬝ᵥ x = 2 ∧ o ⬝ᵥ o = 5 / 2 ∧ θ ⬝ᵥ θ = 2 ∧ x ⬝ᵥ θ = 0 ∧ o ⬝ᵥ θ = 1 ∧ x ⬝ᵥ w = √(w ⬝ᵥ w) ∧ o ⬝ᵥ w = √(w ⬝ᵥ w) / 2 ∧
    let w' := w + (x ⬝ᵥ θ - x ⬝ᵥ w) • Belief.gain 0 1 x
    x ⬝ᵥ w' = 0 ∧ o ⬝ᵥ w' = - (√(w ⬝ᵥ w) / 2) := by
  set n := √(w ⬝ᵥ w) with hn
  have n0 : 0 < n := Real.sqrt_pos.2 hw
  have n2 : w 0 ^ 2 + w 1 ^ 2 = n ^ 2 := by rw [hn, Real.sq_sqrt hw.le]; simp [dotProduct, Fin.sum_univ_two]; ring
  obtain ⟨a, ha⟩ : ∃ a, a = w 0 / n := ⟨_, rfl⟩
  obtain ⟨b, hb⟩ : ∃ b, b = w 1 / n := ⟨_, rfl⟩
  have e0 : w 0 = a * n := by rw [ha]; field_simp
  have e1 : w 1 = b * n := by rw [hb]; field_simp
  have ab : a ^ 2 + b ^ 2 = 1 := by
    have : (a ^ 2 + b ^ 2) * n ^ 2 = 1 * n ^ 2 := by have h := n2; rw [e0, e1] at h; linear_combination h
    exact mul_right_cancel₀ (by positivity) this
  have xx : ![a - b, a + b] ⬝ᵥ ![a - b, a + b] = 2 := by simp [dotProduct, Fin.sum_univ_two]; linear_combination 2 * ab
  have g : Belief.gain 0 1 ![a - b, a + b] = (2:ℝ)⁻¹ • ![a - b, a + b] := by rw [Belief.gain, Belief.spread, one_mulVec, xx, zero_add]
  have xw : ![a - b, a + b] ⬝ᵥ w = n := by simp [dotProduct, Fin.sum_univ_two, e0, e1]; linear_combination n * ab
  have xt : ![a - b, a + b] ⬝ᵥ ![-(a + b), a - b] = 0 := by simp [dotProduct, Fin.sum_univ_two]; ring
  refine ⟨![-(a + b), a - b], ![a - b, a + b], ![a - b - (a + b) / 2, a + b + (a - b) / 2], xx, ?_, ?_, xt, ?_, xw, ?_, ?_, ?_⟩
  · simp [dotProduct, Fin.sum_univ_two]; linear_combination 5 / 2 * ab
  · simp [dotProduct, Fin.sum_univ_two]; linear_combination 2 * ab
  · simp [dotProduct, Fin.sum_univ_two]; linear_combination ab
  · simp [dotProduct, Fin.sum_univ_two, e0, e1]; linear_combination n / 2 * ab
  · rw [xt, xw, g, dotProduct_add, dotProduct_smul, dotProduct_smul, xx, xw]; simp
  · rw [xt, xw, g]; simp [dotProduct, Fin.sum_univ_two, e0, e1]; linear_combination (-(n / 2)) * ab

theorem start_helps {M : ℝ} (hM : 7 < M) (θ : Fin 2 → ℝ) (h0 : |θ 0| ≤ 1) (h1 : |θ 1| ≤ 1) :
    let w : Fin 2 → ℝ := ![1, M]
    let x : Fin 2 → ℝ := ![1, 1]
    let o : Fin 2 → ℝ := ![0, 1]
    let w' := w + (x ⬝ᵥ θ - x ⬝ᵥ w) • Belief.gain 0 1 x
    o ⬝ᵥ w < x ⬝ᵥ w ∧ x ⬝ᵥ w' < o ⬝ᵥ w' := by
  rw [abs_le] at h0 h1
  constructor
  · simp [dotProduct, Fin.sum_univ_two]
  · simp [Belief.gain, Belief.spread, dotProduct, Fin.sum_univ_two]; linarith [h0.1, h0.2, h1.1, h1.2]

/-- Two places, two acts, classes that tell all apart. The first act by equal claims leads where nothing pays, for good. The other paid 1, always. -/
theorem trapped (γ cap : ℝ) : ∃ (f : Bool → Bool → Bool) (r : Bool → Bool → ℝ) (b : Bool), f true b = true ∧ r true b = 1 ∧ ∀ t,
    let l := learner f r γ cap (fun x b => (x, b)) (fun _ => none) true t
    r l.2 (pick (fun x b => (x, b)) l.1 l.2) = 0 := by
  let κ : Bool → Bool → Bool × Bool := fun x b => (x, b)
  let b₀ : Bool := pick κ (fun _ => cap) true
  let f : Bool → Bool → Bool := fun x b => x && (b != b₀)
  let r : Bool → Bool → ℝ := fun x b => if (x && (b != b₀)) = true then 1 else 0
  refine ⟨f, r, !b₀, by simp [f], by simp [r], fun t => ?_⟩
  have off : ∀ t, (learner f r γ cap κ (fun _ => none) true (t + 1)).2 = false := fun t => by
    induction t with
    | zero => simp [learner, f, b₀]
    | succ t ih => rw [learner]; dsimp only; rw [ih]; simp [f]
  cases t with
  | zero => simp [learner, r, b₀, κ]
  | succ t => intro l; have : l.2 = false := off t
              rw [this]; simp [r]

/-- If every place is worth at most `D H` less than what `g` an act for ever is worth, the loss against `g` an act is that of `learner_loss` and `(1 - γ) D H` an act. -/
theorem with_back {S A C : Type*} [Fintype A] [Nonempty A] [Fintype C] [DecidableEq C] {f : S → A → S} {r : S → A → ℝ} {γ H g D : ℝ} {κ : S → A → C} {U : S → ℝ} {cap ζ : ℝ} (hγ : 0 ≤ γ) (hγ1 : γ < 1) (hζ : 0 ≤ ζ) (hc : 0 ≤ cap) (hr : ∀ x b, 0 ≤ r x b) (hU : ∀ x, U x ≤ top (fun x b => r x b + γ * U (f x b)) x) (hcap : ∀ x b, r x b + γ * U (f x b) ≤ cap)
    (even : ∀ x b x' b', κ x b = κ x' b' → r x b + γ * U (f x b) ≤ r x' b' + γ * U (f x' b') + ζ) (back : ∀ x, g / (1 - γ) - D * H ≤ U x) (cut : ℕ → Option S) (x₀ : S) (N : ℕ) :
    let l := learner f r γ cap κ cut x₀
    ∑ t ∈ range N, (g - r (l t).2 (pick κ (l t).1 (l t).2)) ≤ (1 + γ) * (Fintype.card C * cap) + γ * cap * (1 + #{t ∈ range N | (cut t).isSome}) + N * ζ + N * ((1 - γ) * (D * H)) := by
  intro l
  have h := learner_loss hγ hγ1 hζ hc hr hU hcap even cut x₀ N
  have p : 0 < 1 - γ := by linarith
  have h2 := sum_le_sum fun t (_ : t ∈ range N) => (show g - r (l t).2 (pick κ (l t).1 (l t).2) ≤ ((1 - γ) * U (l t).2 - r (l t).2 (pick κ (l t).1 (l t).2)) + (1 - γ) * (D * H) by
    have := mul_le_mul_of_nonneg_left (back (l t).2) p.le
    rw [mul_sub, mul_div_cancel₀ _ p.ne'] at this; linarith)
  rw [sum_add_distrib, sum_const, card_range, nsmul_eq_mul] at h2
  exact h2.trans (add_le_add_left h _)

end HighChecks
end Bamdp

#print axioms Bamdp.HighChecks.lumped_is_worth
#print axioms Bamdp.HighChecks.start_needed
#print axioms Bamdp.HighChecks.small_steps
#print axioms Bamdp.HighChecks.staged
#print axioms Bamdp.HighChecks.spill_bounded
#print axioms Bamdp.HighChecks.start_helps
#print axioms Bamdp.HighChecks.trapped
#print axioms Bamdp.HighChecks.with_back
