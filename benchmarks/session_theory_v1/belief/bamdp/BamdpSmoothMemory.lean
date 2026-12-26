import BamdpLeastMemory
import Mathlib.Analysis.Calculus.MeanValue
import Mathlib.Analysis.SpecialFunctions.Integrals.Basic

/-!
# When a small rough state of real numbers is enough

`BamdpLeastMemory` says how dear memory can be. Here is the other side: an agent holds a few numbers in place of its record, writes them step by step from themselves and the last step, each time only roughly, and acts as is best by what it holds. What does it lose against the best agent, that reads the whole record?

**1. One act.** The acts are worth `W a z` beside each other, `z` the exact statistic, and the agent holds `z'`.
* `first`, `kink`: it gives up at most what the acts' differences move by between `z` and `z'`. So first order in the error, and at a kink, where two acts change places, of that order (all of it in `UntilWrongSmooth.kink_full`).
* `curved`: if what the act gives up against the envelope of all acts has a slope that moves by at most `C` a unit, second order: `C / 2 · |z - z'|²`, and `(√κ + √(C / 2) |z - z'|)²` for an act that is itself off by `κ`, as one of finitely many must be. This asks that nothing is given up below nought for *all* `z`; at an edge of the statistic's range it can be first order again.
* `by_statistic`, `by_curved`: summed on the own way. What all acts share is free. `by_statistic_rare`: the first order loss counts only at records that near a kink. If those are as rare as the error is small, it is second order in the mean after all.
* `bounded_bets`: **both sides for bounded pay.** The odds of `LeastMemory.wager`, bets between `-1` and `0`: any `M` values lose at least `(1 / M² - 1 / K²) / 12`, and some lose at most `1 / M²`.

**2. The write.** `η` is the error of each write.
* `piled`, `fades`: a write that brings states nearer by the factor `1 - β` keeps the error at `η / β` for ever. A write that is not the world's own, off by `δ`, at `(δ + η) / β`.
* `forget_sum`: **where a sum must be kept, forgetting never helps in the worst case.** In the mean a little does, unless the read is scaled (`UntilWrongSmooth.fade_pays`, `mean_own`; `own_fade` for a world that fades itself). Items up to `G`, errors up to `η`. A sum that keeps the part `q` at each step is off by `t G - (G - η) ∑ q^i` at worst, exactly. For `η ≤ G` that is least at `q = 1`, where it is `t η`. The errors that forgetting holds down are always fewer than what it loses. (Errors of the same size for each `q`; worst case.)
So whether errors pile up is a matter of the world, not of the write.

**3. Put together.** Two worlds that weren't made for this.
* `arms_enough`: `d` arms that pay with unknown chances, all chances alike likely; Beta counts. For each arm a mean to one of `M` numbers and a count, `(M (N + 1)) ^ d` values: at most `N (N + 1) (3 d + N - 1) / (6 M)` is lost in `N` tries. The errors pile up, as `t / (2 M)`, and each is met by all tries left (`V_lip`), so about `3 log₂ N` bits for the means and `log₂ N` for the count of each arm keep the loss below a constant. That is of the order of what there is to learn, about `½ log₂ N` bits an arm (known, not proved here), some eight times it, against `N` steps in the record. **But the exact counts need fewer**, about `2 log₂ N` bits an arm, and the bound is never of use below that (`UntilWrongSmooth.no_use`); the losses themselves are far smaller (computed). With `M` below about `N / 2` the mean stops moving after `2 M` tries (`stuck`).
* `one_number`: a state that turns by itself with chance `γ`, signs, bets on the next sign. The exact write (`lo_cons`) adds what the sign says to the log odds and then fades them, by the factor `1 - 2 γ` at least. **One number with `M` values, whatever `N` is**, loses at most `Λ / (4 γ M)` a bet, `Λ = log ((1 - γ) / γ)`. What there is to learn grows with `N` here; the memory needn't.

What it does not say.
* Only upper bounds in 3. The `N³` of `arms_enough` puts the worst errors, the worst way to meet them and a kink at each record together. Whether so many bits are needed isn't known here.
* That the acts' worth is Lipschitz or curved in the statistic is assumed in 1, and shown for the arms (`V_lip`) and the bets only. In `one_number` the acts don't change what is seen. Where they do, what is still to come depends on the statistic too, and its slope has to be bounded as well.
* That there is a statistic of `d` numbers at all is the whole of it. Most worlds have none, and `LeastMemory.index_needs` is one where `d` must grow with what is shown. Whether learned keys give one isn't here.
* `act` reads `W` at the state it holds: it is there, and nothing is said on how it might be found.
* Errors here are the worst there are. Errors with mean nought that don't go together add up as `√t`, not `t`. Not used.
* That `arms` is the Bayes life of the uniform prior is `rule_of_succession` and `mn_eq` for one arm; that arms don't tell of each other is plain and not written out.

Beside the older files. `BamdpLossy` writes a memory by a KDA step with coverage thrown away and pays for it by a bonus: there errors can grow with `N` (`slip_grows_linearly`), and it is about widths. `BamdpLeak.loss_rough` has rough pays with an exact write, `BamdpDrift` features that move. `BamdpKept`, `BamdpGrain` and `BamdpSmallSteps` have none of this. Used, not done again: `merged'` (`review/untilwrong/UntilWrongLossy`), of which `given` is the case `ε = 0`.
Only telescoping: `given`, `by_statistic`. Not new in kind: quantized belief states and Lipschitz values of partially observed problems, the forgetting of a filter, the envelope theorem, high resolution quantization with its `1 / (12 M²)`, Laplace's rule of succession, learning and bandits with finite memory (Hellman, Cover 1970; Cover, Hellman 1970), margins (Tsybakov 2004).
-/

set_option linter.unusedSectionVars false
open Finset
namespace Bamdp
namespace SmoothMemory
open Ladder LossyMemory

variable {H A O : Type*} [Fintype O]

/-! ### One act -/

section One

/-- **First order.** `W a z` is what act `a` is worth at the statistic `z`. If the acts' differences move by at most `e` from `z'` to `z`, who does at `z` what is best at `z'` gives up at most `e`. -/
lemma first {E : Type*} {W : A → E → ℝ} {z z' : E} {e : ℝ} {a : A} (hW : ∀ b, |(W b z - W a z) - (W b z' - W a z')| ≤ e) (ha : ∀ b, W b z' ≤ W a z') (b : A) : W b z - W a z ≤ e := by
  linarith [(abs_le.1 (hW b)).2, ha b]

/-- It can't be less: two acts, a kink between them. -/
lemma kink (K η : ℝ) (hK : 0 ≤ K) (hη : 0 ≤ η) : let W : Bool → ℝ → ℝ := fun a z => if a then K / 2 * z else -(K / 2 * z)
    (∀ a b z z', |(W b z - W a z) - (W b z' - W a z')| ≤ K * |z - z'|) ∧ (∀ b, W b (-(η / 2)) ≤ W false (-(η / 2))) ∧ W true (η / 2) - W false (η / 2) = K / 2 * |η / 2 - -(η / 2)| := by
  refine ⟨fun a b z z' => ?_, fun b => ?_, ?_⟩
  · have h1 : |K * (z - z')| = K * |z - z'| := by rw [abs_mul, abs_of_nonneg hK]
    have h2 : 0 ≤ K * |z - z'| := by positivity
    cases a <;> cases b <;> simp only [ite_true, Bool.false_eq_true, ite_false, sub_self, abs_zero]
    · exact h2
    · rw [← h1]; exact le_of_eq (congrArg _ (by ring))
    · rw [← h1, ← abs_neg]; exact le_of_eq (congrArg _ (by ring))
    · exact h2
  · have : 0 ≤ K / 2 * (η / 2) := by positivity
    cases b <;> simp; linarith
  · rw [abs_of_nonneg (by linarith)]; simp; ring

lemma curved_line {f f' : ℝ → ℝ} {C : ℝ} (hC : 0 ≤ C) (hf : ∀ t, HasDerivAt f (f' t) t) (hl : ∀ t, |f' t - f' 0| ≤ C * |t|) (h0 : ∀ t, 0 ≤ f t) : f 1 ≤ (√(f 0) + √(C / 2)) ^ 2 := by
  have g : ∀ t, HasDerivAt (fun t => f 0 + f' 0 * t + C / 2 * t ^ 2 - f t) (f' 0 + C * t - f' t) t := fun t => by
    have := ((((hasDerivAt_id t).const_mul (f' 0)).const_add (f 0)).add (((hasDerivAt_id t).pow 2).const_mul (C / 2))).sub (hf t)
    exact this.congr_deriv (by simp; ring)
  have up : ∀ t, f t ≤ f 0 + f' 0 * t + C / 2 * t ^ 2 := fun t => by
    rcases le_total 0 t with ht | ht
    · have m : MonotoneOn (fun t => f 0 + f' 0 * t + C / 2 * t ^ 2 - f t) (Set.Ici 0) := monotoneOn_of_deriv_nonneg (convex_Ici 0) (fun x _ => (g x).continuousAt.continuousWithinAt) (fun x _ => (g x).differentiableAt.differentiableWithinAt) fun x hx => by
        rw [(g x).deriv]; rw [interior_Ici] at hx
        have := (abs_le.1 (hl x)).2; rw [abs_of_pos hx] at this; linarith
      have := m (Set.mem_Ici.2 le_rfl) (Set.mem_Ici.2 ht) ht; simp at this; linarith
    · have m : AntitoneOn (fun t => f 0 + f' 0 * t + C / 2 * t ^ 2 - f t) (Set.Iic 0) := antitoneOn_of_deriv_nonpos (convex_Iic 0) (fun x _ => (g x).continuousAt.continuousWithinAt) (fun x _ => (g x).differentiableAt.differentiableWithinAt) fun x hx => by
        rw [(g x).deriv]; rw [interior_Iic] at hx
        have := (abs_le.1 (hl x)).1; rw [abs_of_neg hx] at this; linarith
      have := m (Set.mem_Iic.2 ht) (Set.mem_Iic.2 le_rfl) ht; simp at this; linarith
  have d := discrim_le_zero (a := C / 2) (b := f' 0) (c := f 0) fun t => by nlinarith [up t, h0 t]
  rw [discrim] at d
  have h1 : f' 0 ≤ 2 * (√(f 0) * √(C / 2)) := by
    refine le_of_sq_le_sq ?_ (by positivity)
    rw [mul_pow, mul_pow, Real.sq_sqrt (h0 0), Real.sq_sqrt (by positivity)]; linarith
  have h2 := up 1
  rw [add_sq, Real.sq_sqrt (h0 0), Real.sq_sqrt (by positivity : 0 ≤ C / 2)]; linarith

/-- **Second order, where the best is curved.** `F z` is what an act gives up at `z` against the envelope of all acts there are. It is never below nought, and its slope moves by at most `C` for each unit of `z`. If the act gives up `F z'` at `z'`, it gives up at most this at `z`; if it is best at `z'`, `C / 2 · |z - z'|²`. -/
theorem curved {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {F : E → ℝ} {F' : E → E →L[ℝ] ℝ} {C : ℝ} (hC : 0 ≤ C) (hF : ∀ z, HasFDerivAt F (F' z) z) (hl : ∀ z w, ‖F' z - F' w‖ ≤ C * ‖z - w‖) (h0 : ∀ z, 0 ≤ F z) (z z' : E) : F z ≤ (√(F z') + √(C / 2) * ‖z - z'‖) ^ 2 := by
  have h := curved_line (f := fun t => F (z' + t • (z - z'))) (f' := fun t => F' (z' + t • (z - z')) (z - z')) (C := C * ‖z - z'‖ ^ 2) (by positivity) (fun t => by
    have h1 : HasDerivAt (fun t : ℝ => z' + t • (z - z')) (z - z') t := by simpa using ((hasDerivAt_id t).smul_const (z - z')).const_add z'
    exact (hF _).comp_hasDerivAt t h1) (fun t => by
    change ‖(F' (z' + t • (z - z')) - F' (z' + (0 : ℝ) • (z - z'))) (z - z')‖ ≤ _
    refine ((F' (z' + t • (z - z')) - F' (z' + (0 : ℝ) • (z - z'))).le_opNorm _).trans ?_
    refine (mul_le_mul_of_nonneg_right (hl _ _) (norm_nonneg _)).trans (le_of_eq ?_)
    rw [zero_smul, add_zero, add_sub_cancel_left, norm_smul, Real.norm_eq_abs]; ring) fun t => h0 _
  simp only [one_smul, zero_smul, add_zero, add_sub_cancel] at h
  rwa [show C * ‖z - z'‖ ^ 2 / 2 = C / 2 * ‖z - z'‖ ^ 2 by ring, Real.sqrt_mul (by positivity), Real.sqrt_sq (norm_nonneg _)] at h
end One

/-! ### The life -/

section Whole
variable [Fintype A] [Nonempty A] {L : Life H A O} {π : ℕ → H → A} {N : ℕ} {h₀ : H}

/-- `merged'` of the reader (`UntilWrongLossy`) with `ε = 0`: what the acts taken give away, added up on the own way. -/
lemma given {e : ℕ → H → ℝ} (h : ∀ n h, Way L π N h₀ (n + 1) h → ∀ b, worth L n h b - worth L n h (π n h) ≤ e n h) : best L N h₀ - earn L π N h₀ ≤ toll L π e N h₀ := by
  rw [← toll_price (L := L) (Φ := best L) (fun _ => rfl)]
  refine toll_le (fun n x hx => ?_) N h₀ .start
  obtain ⟨b, hb, -⟩ := worth_best (L := L) n x
  exact le_trans (le_of_eq (by rw [price, hb]; rfl)) (h n x hx b)

lemma toll_const (c : ℕ → ℝ) : ∀ n h, toll L π (fun n _ => c n) n h = ∑ i ∈ range n, c i
  | 0, _ => rfl
  | n + 1, h => by simp only [toll, toll_const c n]; rw [← sum_mul, L.one, one_mul, sum_range_succ, add_comm]

variable {E : Type*} {W : ℕ → A → E → ℝ} {u : ℕ → H → ℝ} {z z' : ℕ → H → E} {e : ℕ → H → ℝ}

/-- **A life by a rough statistic.** The acts are worth `W n a z` beside each other, `z` the exact statistic; what they share, `u`, is free. Who does what is best at the rough `z'` loses at most what the acts' differences move by between the two, added up; and only at records where an act that beats the own one does so by no more than that. -/
theorem by_statistic (hu : ∀ n h a, worth L n h a = W n a (z n h) + u n h) (hπ : ∀ n h b, W n b (z' n h) ≤ W n (π n h) (z' n h)) (hW : ∀ n h, Way L π N h₀ (n + 1) h → ∀ a b, |(W n b (z n h) - W n a (z n h)) - (W n b (z' n h) - W n a (z' n h))| ≤ e n h) :
    best L N h₀ - earn L π N h₀ ≤ toll L π e N h₀ := given fun n h hh b => by
  rw [hu, hu, add_sub_add_right_eq_sub]; exact first (fun b => hW n h hh _ b) (hπ n h) b

open Classical in
/-- So the loss counts only near kinks. -/
theorem by_statistic_rare (hu : ∀ n h a, worth L n h a = W n a (z n h) + u n h) (hπ : ∀ n h b, W n b (z' n h) ≤ W n (π n h) (z' n h)) (hW : ∀ n h, Way L π N h₀ (n + 1) h → ∀ a b, |(W n b (z n h) - W n a (z n h)) - (W n b (z' n h) - W n a (z' n h))| ≤ e n h) :
    best L N h₀ - earn L π N h₀ ≤ toll L π (fun n h => if ∃ a b, 0 < worth L n h b - worth L n h a ∧ worth L n h b - worth L n h a ≤ e n h then e n h else 0) N h₀ := given fun n h hh b => by
  have h1 : ∀ b, worth L n h b - worth L n h (π n h) ≤ e n h := fun b => by
    rw [hu, hu, add_sub_add_right_eq_sub]; exact first (fun b => hW n h hh _ b) (hπ n h) b
  split_ifs with hc
  · exact h1 b
  · by_contra hb; exact hc ⟨_, _, not_le.1 hb, h1 b⟩

/-- **Second order over a life.** `F n a z` bounds what act `a` gives up at the statistic `z`; it is never below nought and its slope moves by at most `C n` for each unit. The act taken gives up at most `κ n` at the rough statistic. -/
theorem by_curved {E : Type*} [NormedAddCommGroup E] [NormedSpace ℝ E] {F : ℕ → A → E → ℝ} {F' : ℕ → A → E → E →L[ℝ] ℝ} {C κ : ℕ → ℝ} {z z' : ℕ → H → E} (hC : ∀ n, 0 ≤ C n) (hF : ∀ n a z, HasFDerivAt (F n a) (F' n a z) z) (hl : ∀ n a z w, ‖F' n a z - F' n a w‖ ≤ C n * ‖z - w‖) (h0 : ∀ n a z, 0 ≤ F n a z)
    (hw : ∀ n h a b, worth L n h b - worth L n h a ≤ F n a (z n h)) (hπ : ∀ n h, F n (π n h) (z' n h) ≤ κ n) : best L N h₀ - earn L π N h₀ ≤ toll L π (fun n h => (√(κ n) + √(C n / 2) * ‖z n h - z' n h‖) ^ 2) N h₀ := given fun n h _ b =>
  (hw n h _ b).trans ((curved (hC n) (hF n _) (hl n _) (h0 n _) _ (z' n h)).trans (pow_le_pow_left₀ (by positivity) (by have := Real.sqrt_le_sqrt (hπ n h); gcongr) 2))
end Whole

/-! ### The write -/

section Write
variable {E : Type*} [NormedAddCommGroup E]

/-- **What errors of the write add up to.** The world's own write `F` is followed with another, `F'`, off by `δ` on the exact way, and off by `η` more at each step. `F'` brings any two states nearer by the factor `q`. -/
theorem piled {F F' : ℕ → E → E} {z z' : ℕ → E} {q δ η : ℝ} (hq : 0 ≤ q) (hz : ∀ t, z (t + 1) = F t (z t)) (hz' : ∀ t, ‖z' (t + 1) - F' t (z' t)‖ ≤ η) (hF : ∀ t x y, ‖F' t x - F' t y‖ ≤ q * ‖x - y‖) (hδ : ∀ t, ‖F t (z t) - F' t (z t)‖ ≤ δ) :
    ∀ t, ‖z t - z' t‖ ≤ (δ + η) * ∑ i ∈ range t, q ^ i + q ^ t * ‖z 0 - z' 0‖
  | 0 => by simp
  | t + 1 => by
    have h : z (t + 1) - z' (t + 1) = (F t (z t) - F' t (z t)) + (F' t (z t) - F' t (z' t)) - (z' (t + 1) - F' t (z' t)) := by rw [hz]; abel
    rw [h]
    refine (norm_sub_le _ _).trans ?_
    have h1 := norm_add_le (F t (z t) - F' t (z t)) (F' t (z t) - F' t (z' t))
    have h2 := (hF t (z t) (z' t)).trans (mul_le_mul_of_nonneg_left (piled hq hz hz' hF hδ t) hq)
    have h3 : ∑ i ∈ range (t + 1), q ^ i = 1 + q * ∑ i ∈ range t, q ^ i := by rw [sum_range_succ', mul_sum, pow_zero, add_comm]; congr 1; exact sum_congr rfl fun i _ => by ring
    rw [h3, pow_succ]
    linarith [hδ t, hz' t]

/-- A write that fades by `β` at each step keeps the errors at `(δ + η) / β`, however long the life. -/
theorem fades {F F' : ℕ → E → E} {z z' : ℕ → E} {β δ η : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) (h0 : ‖z 0 - z' 0‖ ≤ (δ + η) / β) (hz : ∀ t, z (t + 1) = F t (z t)) (hz' : ∀ t, ‖z' (t + 1) - F' t (z' t)‖ ≤ η) (hF : ∀ t x y, ‖F' t x - F' t y‖ ≤ (1 - β) * ‖x - y‖) (hδ : ∀ t, ‖F t (z t) - F' t (z t)‖ ≤ δ) (t : ℕ) :
    ‖z t - z' t‖ ≤ (δ + η) / β := by
  refine (piled (by linarith) hz hz' hF hδ t).trans ?_
  have h1 : (∑ i ∈ range t, (1 - β) ^ i) * β = 1 - (1 - β) ^ t := by have := geom_sum_mul_neg (1 - β) t; rwa [sub_sub_cancel] at this
  have h2 : (δ + η) * ∑ i ∈ range t, (1 - β) ^ i = (δ + η) / β * (1 - (1 - β) ^ t) := by rw [← h1]; field_simp
  rw [h2]
  have := mul_le_mul_of_nonneg_left h0 (pow_nonneg (by linarith : 0 ≤ 1 - β) t)
  linarith

/-- The rough sum: it keeps the part `q` at each step, and is off by `ε t`. -/
def rough (q : ℝ) (g ε : ℕ → ℝ) : ℕ → ℝ
  | 0 => 0
  | t + 1 => q * rough q g ε t + g t + ε t

/-- **A sum that must be kept: forgetting never helps.** Items up to `G`, errors up to `η`. The most a rough sum can be off by, for each `q ≤ 1`, exactly. -/
theorem forget_sum {q G η : ℝ} (hq : 0 ≤ q) (hq1 : q ≤ 1) (hG : 0 ≤ G) (hη : 0 ≤ η) : (∀ g ε : ℕ → ℝ, (∀ t, |g t| ≤ G) → (∀ t, |ε t| ≤ η) → ∀ t, |∑ i ∈ range t, g i - rough q g ε t| ≤ t * G - (G - η) * ∑ i ∈ range t, q ^ i) ∧
    (∀ t, |∑ i ∈ range t, G - rough q (fun _ => G) (fun _ => -η) t| = t * G - (G - η) * ∑ i ∈ range t, q ^ i) ∧ (η ≤ G → ∀ t : ℕ, t * η ≤ t * G - (G - η) * ∑ i ∈ range t, q ^ i) := by
  have h3 : ∀ t, ∑ i ∈ range (t + 1), q ^ i = 1 + q * ∑ i ∈ range t, q ^ i := fun t => by rw [sum_range_succ', mul_sum, pow_zero, add_comm]; congr 1; exact sum_congr rfl fun i _ => by ring
  have h4 : ∀ t : ℕ, ∑ i ∈ range t, q ^ i ≤ t := fun t => (sum_le_sum fun i _ => pow_le_one₀ hq hq1).trans (by simp)
  have h5 : ∀ t : ℕ, 0 ≤ ∑ i ∈ range t, q ^ i := fun t => sum_nonneg fun i _ => pow_nonneg hq i
  refine ⟨fun g ε hg hε t => ?_, fun t => ?_, fun h t => ?_⟩
  · induction t with
    | zero => simp [rough]
    | succ t ih =>
      have e : ∑ i ∈ range (t + 1), g i - rough q g ε (t + 1) = q * (∑ i ∈ range t, g i - rough q g ε t) + (1 - q) * ∑ i ∈ range t, g i - ε t := by rw [sum_range_succ, rough]; ring
      have s : |∑ i ∈ range t, g i| ≤ t * G := (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun i _ => hg i).trans (by simp))
      rw [e, h3]
      have a1 := abs_sub (q * (∑ i ∈ range t, g i - rough q g ε t) + (1 - q) * ∑ i ∈ range t, g i) (ε t)
      have a2 := abs_add_le (q * (∑ i ∈ range t, g i - rough q g ε t)) ((1 - q) * ∑ i ∈ range t, g i)
      rw [abs_mul, abs_mul, abs_of_nonneg hq, abs_of_nonneg (by linarith : 0 ≤ 1 - q)] at a2
      have a3 := mul_le_mul_of_nonneg_left ih hq
      have a4 := mul_le_mul_of_nonneg_left s (by linarith : 0 ≤ 1 - q)
      push_cast; linarith [hε t]
  · have : ∑ i ∈ range t, G - rough q (fun _ => G) (fun _ => -η) t = t * G - (G - η) * ∑ i ∈ range t, q ^ i := by
      induction t with
      | zero => simp [rough]
      | succ t ih =>
        rw [h3, rough]; simp only [sum_const, card_range, nsmul_eq_mul] at ih ⊢
        have : rough q (fun _ => G) (fun _ => -η) t = (G - η) * ∑ i ∈ range t, q ^ i := by linarith
        rw [this]; push_cast; ring
    rw [this, abs_of_nonneg]
    nlinarith [h4 t, h5 t, mul_le_mul_of_nonneg_left (h4 t) hG, mul_nonneg hη (h5 t)]
  · nlinarith [h4 t, mul_nonneg (sub_nonneg.2 h) (sub_nonneg.2 (h4 t))]
end Write

/-! ### Rounding to one of `M` numbers -/

section Grid
variable {M : ℕ} [NeZero M]

lemma M_pos : (0 : ℝ) < M := Nat.cast_pos.2 (Nat.pos_of_ne_zero (NeZero.ne M))

/-- Which of `M` cells of `[0, 1]`. -/
noncomputable def cell (M : ℕ) [NeZero M] (x : ℝ) : Fin M := ⟨min ⌊x * M⌋₊ (M - 1), by have := Nat.pos_of_ne_zero (NeZero.ne M); omega⟩

/-- The middle of a cell. -/
noncomputable def mid (i : Fin M) : ℝ := ((i : ℕ) + 1 / 2) / M

lemma mid_mem (i : Fin M) : 0 ≤ mid i ∧ mid i ≤ 1 := by
  have h := M_pos (M := M)
  refine ⟨by unfold mid; positivity, (div_le_one h).2 ?_⟩
  have : ((i : ℕ) : ℝ) + 1 ≤ M := by exact_mod_cast i.2
  linarith

lemma cell_near {x : ℝ} (h0 : 0 ≤ x) (h1 : x ≤ 1) : |mid (cell M x) - x| ≤ 1 / (2 * M) := by
  have h := M_pos (M := M)
  have e : mid (cell M x) - x = (((min ⌊x * M⌋₊ (M - 1) : ℕ) : ℝ) + 1 / 2 - x * M) / M := by simp only [mid, cell]; field_simp
  rw [e, abs_div, abs_of_pos h, show 1 / (2 * (M : ℝ)) = 1 / 2 / M by field_simp]
  refine div_le_div_of_nonneg_right (abs_le.2 ?_) h.le
  have a1 := Nat.floor_le (mul_nonneg h0 h.le)
  have a2 := Nat.lt_floor_add_one (x * M)
  have a3 : x * M ≤ M := mul_le_of_le_one_left h.le h1
  rcases le_total ⌊x * M⌋₊ (M - 1) with hc | hc
  · rw [min_eq_left hc]; constructor <;> linarith
  · rw [min_eq_right hc]
    have a4 : ((M - 1 : ℕ) : ℝ) = M - 1 := by rw [Nat.cast_sub (Nat.pos_of_ne_zero (NeZero.ne M))]; simp
    have a5 : ((M - 1 : ℕ) : ℝ) ≤ ⌊x * M⌋₊ := by exact_mod_cast hc
    rw [a4] at a5 ⊢; constructor <;> linarith
end Grid
/-! ### Bets on odds: bounded pay, one number -/

section Bets
open LeastMemory
open UntilWrong (Step)
open PriceOfNats
variable {K : ℕ} [NeZero K]

lemma squares_two : ∀ k : ℕ, ∑ i : Fin k, ∑ j : Fin k, (((i : ℕ) : ℝ) - (j : ℕ)) ^ 2 = k ^ 2 * (k ^ 2 - 1) / 6 := fun k => by
  have h1 : ∀ k : ℕ, ∑ i ∈ range k, (i : ℝ) = k * (k - 1) / 2 := fun k => by
    induction k with
    | zero => simp
    | succ k ih => rw [sum_range_succ, ih]; push_cast; ring
  have h2 : ∀ k : ℕ, ∑ i ∈ range k, (i : ℝ) ^ 2 = k * (k - 1) * (2 * k - 1) / 6 := fun k => by
    induction k with
    | zero => simp
    | succ k ih => rw [sum_range_succ, ih]; push_cast; ring
  have h3 : ∀ i : ℕ, ∑ j : Fin k, ((i : ℝ) - (j : ℕ)) ^ 2 = k * (i : ℝ) ^ 2 - 2 * i * (k * (k - 1) / 2) + k * (k - 1) * (2 * k - 1) / 6 := fun i => by
    rw [← h1, ← h2, Fin.sum_univ_eq_sum_range fun j => ((i : ℝ) - j) ^ 2]
    simp only [sub_sq, sum_add_distrib, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul, mul_sum]
  simp only [h3]
  rw [Fin.sum_univ_eq_sum_range fun i => (k : ℝ) * (i : ℝ) ^ 2 - 2 * i * (k * (k - 1) / 2) + k * (k - 1) * (2 * k - 1) / 6]
  simp only [sum_add_distrib, sum_sub_distrib, sum_const, card_range, nsmul_eq_mul, ← mul_sum, ← sum_mul, h1, h2]; ring

/-- `k` signs that share an act: no act is near them all. -/
lemma cell_cost (S : Finset (Fin K)) (x : ℝ) : ((#S : ℝ) ^ 3 - #S) / (12 * K ^ 2) ≤ ∑ o ∈ S, (odds o - x) ^ 2 := by
  have K0 := K_pos (K := K)
  rcases S.eq_empty_or_nonempty with rfl | hS
  · simp
  have k0 : (0 : ℝ) < #S := Nat.cast_pos.2 hS.card_pos
  let s := S.orderEmbOfFin rfl
  have far : ∀ i j : Fin #S, (((i : ℕ) : ℝ) - (j : ℕ)) ^ 2 ≤ (((s i : ℕ) : ℝ) - (s j : ℕ)) ^ 2 := by
    have h1 : ∀ i j : Fin #S, i ≤ j → ((j : ℕ) : ℝ) - (i : ℕ) ≤ ((s j : ℕ) : ℝ) - (s i : ℕ) := fun i j h => by
      have : ∀ n (hn : (i : ℕ) + n < #S), (s i : ℕ) + n ≤ s ⟨i + n, hn⟩ := fun n => by
        induction n with
        | zero => exact fun _ => le_rfl
        | succ n ih =>
            intro hn
            have a := ih (by omega)
            have b : s ⟨i + n, by omega⟩ < s ⟨i + (n + 1), hn⟩ := s.strictMono (Fin.mk_lt_mk.2 (by omega))
            have b' : (s ⟨i + n, by omega⟩ : ℕ) < s ⟨i + (n + 1), hn⟩ := b
            omega
      have h2 := this (j - i) (by have := j.2; have : (i : ℕ) ≤ j := h; omega)
      have h3 : (⟨(i : ℕ) + (j - i), by have := j.2; have : (i : ℕ) ≤ j := h; omega⟩ : Fin #S) = j := Fin.ext (by have : (i : ℕ) ≤ j := h; simp; omega)
      rw [h3] at h2
      have h4 : ((s i : ℕ) : ℝ) + ((j - i : ℕ) : ℝ) ≤ (s j : ℕ) := by exact_mod_cast h2
      rw [Nat.cast_sub h] at h4; linarith
    intro i j
    rcases le_total i j with h | h
    · have a := h1 i j h
      have b : ((i : ℕ) : ℝ) ≤ (j : ℕ) := by exact_mod_cast (show (i : ℕ) ≤ j from h)
      nlinarith
    · have a := h1 j i h
      have b : ((j : ℕ) : ℝ) ≤ (i : ℕ) := by exact_mod_cast (show (j : ℕ) ≤ i from h)
      nlinarith
  have re : ∀ F : Fin K → ℝ, ∑ o ∈ S, F o = ∑ i, F (s i) := fun F => by
    refine (congrArg (fun T => ∑ o ∈ T, F o) (S.image_orderEmbOfFin_univ rfl).symm).trans (sum_image fun _ _ _ _ h => s.injective h)
  have two : ∑ i, ∑ j, (odds (s i) - odds (s j)) ^ 2 ≤ 2 * #S * ∑ i, (odds (s i) - x) ^ 2 := by
    have e : ∀ i j, (odds (s i) - odds (s j)) ^ 2 = (odds (s i) - x) ^ 2 - 2 * (odds (s i) - x) * (odds (s j) - x) + (odds (s j) - x) ^ 2 := fun i j => by ring
    simp only [e, sum_add_distrib, sum_sub_distrib, ← mul_sum, ← sum_mul, sum_const, card_univ, Fintype.card_fin, nsmul_eq_mul]
    nlinarith [mul_self_nonneg (∑ i, odds (s i) - #S * x)]
  have h4 : (#S : ℝ) ^ 2 * (#S ^ 2 - 1) / 6 / K ^ 2 ≤ 2 * #S * ∑ i, (odds (s i) - x) ^ 2 := by
    refine le_trans ?_ two
    rw [← squares_two, sum_div]
    refine sum_le_sum fun i _ => ?_
    rw [sum_div]
    refine sum_le_sum fun j _ => ?_
    have : odds (s i) - odds (s j) = (((s i : ℕ) : ℝ) - (s j : ℕ)) / K := by unfold odds; field_simp; ring
    rw [this, div_pow]; exact div_le_div_of_nonneg_right (far i j) (by positivity)
  rw [re]
  have h5 : (#S : ℝ) ^ 2 * (#S ^ 2 - 1) / 6 / K ^ 2 = 2 * #S * (((#S : ℝ) ^ 3 - #S) / (12 * K ^ 2)) := by field_simp; ring
  rw [h5] at h4
  exact le_of_mul_le_mul_left h4 (by positivity)

/-- **Bounded pay: `M` values lose of the order of `1 / M ^ 2`, from both sides.** `LeastMemory.wager` with bets between `-1` and `0`. Any map of the record to `M` values loses at least `(1 / M ^ 2 - 1 / K ^ 2) / 12` against the best agent `β`, and some map loses at most `1 / M ^ 2`. -/
theorem bounded_bets : ∃ β : List (Step (Desk K) (Fin K)) → Desk K → Fin K, (∀ π, paid (wager (K := K) (1 / (K : ℝ) ^ 2)) (even Bool) π .start 3 ≤ paid (wager (K := K) (1 / (K : ℝ) ^ 2)) (even Bool) β .start 3) ∧ ∀ (M : ℕ) [NeZero M],
    (∀ (π : List (Step (Desk K) (Fin K)) → Desk K → Fin K) (g : Fin K → Fin M) (act : Fin M → Fin K), (∀ o, π (met π o) .gate = act (g o)) → (1 / (M : ℝ) ^ 2 - 1 / K ^ 2) / 12 ≤ paid (wager (K := K) (1 / (K : ℝ) ^ 2)) (even Bool) β .start 3 - paid (wager (K := K) (1 / (K : ℝ) ^ 2)) (even Bool) π .start 3) ∧
    ∃ (π : List (Step (Desk K) (Fin K)) → Desk K → Fin K) (g : Fin K → Fin M) (act : Fin M → Fin K), (∀ o, π (met π o) .gate = act (g o)) ∧ paid (wager (K := K) (1 / (K : ℝ) ^ 2)) (even Bool) β .start 3 - paid (wager (K := K) (1 / (K : ℝ) ^ 2)) (even Bool) π .start 3 ≤ 1 / (M : ℝ) ^ 2 := by
  classical
  have K0 := K_pos (K := K)
  let β : List (Step (Desk K) (Fin K)) → Desk K → Fin K := fun R _ => match R with | [_, ⟨_, _, _, .saw o⟩] => o | _ => ⟨0, Nat.pos_of_ne_zero (NeZero.ne K)⟩
  have loss : ∀ π, paid (wager (K := K) (1 / (K : ℝ) ^ 2)) (even Bool) β .start 3 - paid (wager (K := K) (1 / (K : ℝ) ^ 2)) (even Bool) π .start 3 = 1 / K * ∑ o, (odds o - odds (π (met π o) .gate)) ^ 2 := fun π => by
    rw [wager_paid, wager_paid]
    have h2 : ∀ o : Fin K, (odds o - odds o) ^ 2 = 0 := fun o => by ring
    simp only [sum_add_distrib, met, β, h2, sum_const_zero]; field_simp; ring
  refine ⟨β, fun π => ?_, fun M _ => ⟨fun π g act h => ?_, ?_⟩⟩
  · have : 0 ≤ 1 / (K : ℝ) * ∑ o, (odds o - odds (π (met π o) .gate)) ^ 2 := mul_nonneg (by positivity) (sum_nonneg fun _ _ => sq_nonneg _)
    linarith [loss π]
  · have M0 := M_pos (M := M)
    rw [loss]; simp only [h]
    have h1 : ∑ o, (odds o - odds (act (g o))) ^ 2 = ∑ μ : Fin M, ∑ o with g o = μ, (odds o - odds (act μ)) ^ 2 := by
      rw [← sum_fiberwise univ g]; exact sum_congr rfl fun μ _ => sum_congr rfl fun o ho => by rw [(mem_filter.1 ho).2]
    have h2 : ∑ μ : Fin M, (#{o | g o = μ} : ℝ) = K := by
      have := card_eq_sum_card_fiberwise (f := g) (s := univ) (t := univ) fun _ _ => mem_univ _
      rw [card_univ, Fintype.card_fin] at this; exact_mod_cast this.symm
    have h3 : (K : ℝ) ^ 3 / M ^ 2 ≤ ∑ μ : Fin M, (#{o | g o = μ} : ℝ) ^ 3 := by
      have t : ∀ μ : Fin M, 3 * ((K : ℝ) / M) ^ 2 * #{o | g o = μ} - 2 * (K / M) ^ 3 ≤ (#{o | g o = μ} : ℝ) ^ 3 := fun μ => by
        have a1 : (0 : ℝ) ≤ #{o | g o = μ} := Nat.cast_nonneg _
        have a2 : 0 ≤ (K : ℝ) / M := by positivity
        nlinarith [mul_nonneg (add_nonneg a1 (add_nonneg a2 a2)) (sq_nonneg ((#{o | g o = μ} : ℝ) - K / M))]
      refine le_trans (le_of_eq ?_) (sum_le_sum fun μ _ => t μ)
      rw [sum_sub_distrib, ← mul_sum, h2]; simp; field_simp; ring
    have h4 := sum_le_sum fun μ (_ : μ ∈ univ) => cell_cost {o | g o = μ} (odds (act μ))
    rw [← sum_div, sum_sub_distrib, h2] at h4
    rw [h1]
    have h5 : ((K : ℝ) ^ 3 / M ^ 2 - K) / (12 * K ^ 2) ≤ ∑ μ : Fin M, ∑ o with g o = μ, (odds o - odds (act μ)) ^ 2 := le_trans (div_le_div_of_nonneg_right (by linarith) (by positivity)) h4
    have h6 := mul_le_mul_of_nonneg_left h5 (by positivity : 0 ≤ 1 / (K : ℝ))
    refine le_trans (le_of_eq ?_) h6
    field_simp
  · have M0 := M_pos (M := M)
    let g : Fin K → Fin M := fun o => ⟨o * M / K, Nat.div_lt_of_lt_mul (by have := Nat.pos_of_ne_zero (NeZero.ne M); exact Nat.mul_lt_mul_of_pos_right o.2 this)⟩
    let act : Fin M → Fin K := fun μ => if h : ∃ o, g o = μ then h.choose else ⟨0, Nat.pos_of_ne_zero (NeZero.ne K)⟩
    have hact : ∀ o, g (act (g o)) = g o := fun o => by
      have h : ∃ o', g o' = g o := ⟨o, rfl⟩
      simp only [act]; rw [dite_eq_left h]; exact h.choose_spec
    let π : List (Step (Desk K) (Fin K)) → Desk K → Fin K := fun R _ => match R with | [_, ⟨_, _, _, .saw o⟩] => act (g o) | _ => ⟨0, Nat.pos_of_ne_zero (NeZero.ne K)⟩
    refine ⟨π, g, act, fun o => rfl, ?_⟩
    rw [loss]
    have near : ∀ o o' : Fin K, g o = g o' → ((o : ℕ) : ℝ) - (o' : ℕ) ≤ K / M := fun o o' h => by
      have h1 : (o : ℕ) * M / K = o' * M / K := congrArg Fin.val h
      have a1 := Nat.lt_div_mul_add (a := (o : ℕ) * M) (Nat.pos_of_ne_zero (NeZero.ne K))
      have a2 := Nat.div_mul_le_self ((o' : ℕ) * M) K
      rw [h1] at a1
      have a3 : ((o : ℕ) : ℝ) * M < (o' : ℕ) * M + K := by exact_mod_cast (show (o : ℕ) * M < o' * M + K by omega)
      rw [le_div_iff₀ M0]; linarith
    have h1 : ∀ o, (odds o - odds (π (met π o) .gate)) ^ 2 ≤ 1 / (M : ℝ) ^ 2 := fun o => by
      change (odds o - odds (act (g o))) ^ 2 ≤ _
      have e : odds o - odds (act (g o)) = (((o : ℕ) : ℝ) - (act (g o) : ℕ)) / K := by unfold odds; field_simp; ring
      have : |((o : ℕ) : ℝ) - (act (g o) : ℕ)| ≤ K / M := abs_le.2 ⟨by linarith [near _ _ (hact o)], near _ _ (hact o).symm⟩
      rw [e, div_pow, div_le_iff₀ (by positivity), ← sq_abs]
      refine (pow_le_pow_left₀ (abs_nonneg _) this 2).trans (le_of_eq (by field_simp))
    refine (mul_le_mul_of_nonneg_left (sum_le_sum fun o _ => h1 o) (by positivity)).trans (le_of_eq ?_)
    simp; field_simp
end Bets
/-! ### A life that keeps its place -/

section Two
variable [Fintype A] [Nonempty A]

lemma way_len {L : Life (List H) A O} (hL : ∀ R a o, (L.next R a o).length = R.length + 1) {π : ℕ → List H → A} {N : ℕ} : ∀ {n R}, Way L π N [] n R → R.length + n = N := fun h => by
  induction h with
  | start => simp
  | next _ _ _ ih => rw [hL]; omega
end Two

/-! ### Arms that pay with an unknown chance -/

section Arms
variable [Fintype A] [Nonempty A] [DecidableEq A]

/-- For a chance `θ` that may be anything in `[0, 1]` alike, after `s` wins and `f` losses: the mean of `θ` is `(s + 1) / (s + f + 2)`. -/
lemma rule_of_succession (s f : ℕ) : ∫ θ in (0 : ℝ)..1, θ ^ (s + 1) * (1 - θ) ^ f = (s + 1) / (s + f + 2) * ∫ θ in (0 : ℝ)..1, θ ^ s * (1 - θ) ^ f := by
  have d : ∀ θ : ℝ, HasDerivAt (fun θ => θ ^ (s + 1) * (1 - θ) ^ (f + 1)) ((s + 1) * (θ ^ s * (1 - θ) ^ f) - (s + f + 2) * (θ ^ (s + 1) * (1 - θ) ^ f)) θ := fun θ => by
    have := ((hasDerivAt_id θ).pow (s + 1)).mul (((hasDerivAt_id θ).const_sub 1).pow (f + 1))
    exact this.congr_deriv (by simp; ring)
  have c1 : IntervalIntegrable (fun θ : ℝ => ((s : ℝ) + 1) * (θ ^ s * (1 - θ) ^ f)) MeasureTheory.volume 0 1 := (by fun_prop : Continuous _).intervalIntegrable _ _
  have c2 : IntervalIntegrable (fun θ : ℝ => ((s : ℝ) + f + 2) * (θ ^ (s + 1) * (1 - θ) ^ f)) MeasureTheory.volume 0 1 := (by fun_prop : Continuous _).intervalIntegrable _ _
  have h := intervalIntegral.integral_eq_sub_of_hasDerivAt (fun θ _ => d θ) (c1.sub c2)
  rw [intervalIntegral.integral_sub c1 c2, intervalIntegral.integral_const_mul, intervalIntegral.integral_const_mul] at h
  simp at h
  have : (0 : ℝ) < s + f + 2 := by positivity
  field_simp; linarith

/-- The mean after one more try, of `c` before. -/
noncomputable def new (m : ℝ) (c : ℕ) (o : Bool) : ℝ := (m * (c + 2) + if o then 1 else 0) / (c + 3)

lemma new_mem {m : ℝ} (c : ℕ) (o : Bool) (h : 0 ≤ m ∧ m ≤ 1) : 0 ≤ new m c o ∧ new m c o ≤ 1 := by
  have h1 := mul_nonneg h.1 (by positivity : (0 : ℝ) ≤ c + 2)
  have h2 := mul_le_mul_of_nonneg_right h.2 (by positivity : (0 : ℝ) ≤ c + 2)
  refine ⟨by unfold new; split_ifs <;> positivity, (div_le_one (by positivity)).2 ?_⟩
  split_ifs <;> linarith

lemma new_sub (m m' : ℝ) (c : ℕ) (o : Bool) : |new m c o - new m' c o| = (c + 2) / (c + 3) * |m - m'| := by
  have : new m c o - new m' c o = (c + 2) / (c + 3) * (m - m') := by unfold new; ring
  rw [this, abs_mul, abs_of_nonneg (by positivity)]

/-- How often arm `a` was tried. The newest try comes first. -/
def cnt : List (A × Bool) → A → ℕ
  | [], _ => 0
  | s :: R, a => cnt R a + if a = s.1 then 1 else 0

/-- The mean of the chance of arm `a`. -/
noncomputable def mn : List (A × Bool) → A → ℝ
  | [], _ => 1 / 2
  | s :: R, a => if a = s.1 then new (mn R a) (cnt R a) s.2 else mn R a

lemma mn_mem : ∀ (R : List (A × Bool)) a, 0 ≤ mn R a ∧ mn R a ≤ 1
  | [], _ => by simp only [mn]; norm_num
  | s :: R, a => by
    rw [mn]; split_ifs
    · exact new_mem _ _ (mn_mem R a)
    · exact mn_mem R a

/-- It is what `rule_of_succession` says. -/
lemma mn_eq : ∀ (R : List (A × Bool)) a, mn R a = ((R.countP fun s => a = s.1 ∧ s.2 = true) + 1) / (cnt R a + 2)
  | [], _ => by simp [mn, cnt]
  | s :: R, a => by
    rw [mn, cnt, mn_eq R a, List.countP_cons]
    by_cases h : a = s.1
    · cases ho : s.2 <;> simp [h, ho, new] <;> field_simp <;> ring
    · simp [h]

lemma cnt_sum : ∀ R : List (A × Bool), ∑ a, cnt R a = R.length
  | [] => by simp [cnt]
  | s :: R => by simp [cnt, sum_add_distrib, cnt_sum R]

/-- **Arms.** Each pays `1` with a chance of its own, else nothing. All chances are alike likely at the start, and that is all that is known: Beta counts. -/
noncomputable def arms : Life (List (A × Bool)) A Bool where
  p R a o := if o then mn R a else 1 - mn R a
  next R a o := (a, o) :: R
  pay _ _ o := if o then 1 else 0
  nn R a o := by have := mn_mem R a; split_ifs <;> linarith
  one R a := by simp

/-- The best that can be had with `n` tries left, by means and counts. -/
noncomputable def V : ℕ → (A → ℝ) → (A → ℕ) → ℝ
  | 0, _, _ => 0
  | n + 1, m, c => univ.sup' univ_nonempty fun a => m a * (1 + V n (Function.update m a (new (m a) (c a) true)) (Function.update c a (c a + 1))) + (1 - m a) * V n (Function.update m a (new (m a) (c a) false)) (Function.update c a (c a + 1))

/-- What arm `a` is worth now, with `n` more tries after it. -/
noncomputable def W (n : ℕ) (m : A → ℝ) (c : A → ℕ) (a : A) : ℝ :=
  m a * (1 + V n (Function.update m a (new (m a) (c a) true)) (Function.update c a (c a + 1))) + (1 - m a) * V n (Function.update m a (new (m a) (c a) false)) (Function.update c a (c a + 1))

lemma mn_cons (R : List (A × Bool)) (a o) : mn ((a, o) :: R) = Function.update (mn R) a (new (mn R a) (cnt R a) o) := by
  funext b; rw [mn, Function.update_apply]; split_ifs with h
  · rw [show b = a from h]
  · rfl

lemma cnt_cons (R : List (A × Bool)) (a o) : cnt ((a, o) :: R) = Function.update (cnt R) a (cnt R a + 1) := by
  funext b; rw [cnt, Function.update_apply]; split_ifs with h
  · rw [show b = a from h]
  · rfl

lemma arms_worth_of {n : ℕ} (h : ∀ R : List (A × Bool), best arms n R = V n (mn R) (cnt R)) (R : List (A × Bool)) (a) : worth arms n R a = W n (mn R) (cnt R) a := by
  have e : worth arms n R a = arms.p R a true * (arms.pay R a true + best arms n ((a, true) :: R)) + arms.p R a false * (arms.pay R a false + best arms n ((a, false) :: R)) := Fintype.sum_bool _
  rw [e, h, h, mn_cons, mn_cons, cnt_cons, cnt_cons]
  simp [arms, W]

/-- Means and counts are all that need be known. -/
lemma arms_best : ∀ n (R : List (A × Bool)), best arms n R = V n (mn R) (cnt R)
  | 0, _ => rfl
  | n + 1, R => by
    change univ.sup' univ_nonempty (worth arms n R) = univ.sup' univ_nonempty (W n (mn R) (cnt R))
    rw [funext (arms_worth_of (arms_best n) R)]

lemma arms_worth (n) (R : List (A × Bool)) (a) : worth arms n R a = W n (mn R) (cnt R) a := arms_worth_of (arms_best n) R a

lemma upd_dist (m m' : A → ℝ) (a : A) (x x' : ℝ) : ∑ b, |Function.update m a x b - Function.update m' a x' b| = ∑ b, |m b - m' b| - |m a - m' a| + |x - x'| := by
  rw [← add_sum_erase _ _ (mem_univ a), ← add_sum_erase univ (fun b => |m b - m' b|) (mem_univ a), Function.update_self, Function.update_self]
  rw [sum_congr rfl fun b hb => by rw [Function.update_of_ne (ne_of_mem_erase hb), Function.update_of_ne (ne_of_mem_erase hb)]]; ring

/-- **How much means that are off by so much move the worth of an arm**: `n` tries, `n` times that. A mean stays in the mean what it is, so an error in it is met by each try once. -/
lemma V_lip : ∀ n (m m' : A → ℝ) (c : A → ℕ), (∀ a, 0 ≤ m a ∧ m a ≤ 1) → (∀ a, 0 ≤ m' a ∧ m' a ≤ 1) → |V n m c - V n m' c| ≤ n * ∑ b, |m b - m' b| ∧ ∀ a, |W n m c a - W n m' c a| ≤ (n + 1) * ∑ b, |m b - m' b| := by
  have key : ∀ n : ℕ, (∀ (m m' : A → ℝ) (c : A → ℕ), (∀ a, 0 ≤ m a ∧ m a ≤ 1) → (∀ a, 0 ≤ m' a ∧ m' a ≤ 1) → |V n m c - V n m' c| ≤ n * ∑ b, |m b - m' b|) → ∀ (m m' : A → ℝ) (c : A → ℕ), (∀ a, 0 ≤ m a ∧ m a ≤ 1) → (∀ a, 0 ≤ m' a ∧ m' a ≤ 1) → ∀ a, m' a ≤ m a → |W n m c a - W n m' c a| ≤ (n + 1) * ∑ b, |m b - m' b| := by
    intro n hV m m' c h h' a hle
    have mem : ∀ (m : A → ℝ), (∀ a, 0 ≤ m a ∧ m a ≤ 1) → ∀ o b, 0 ≤ Function.update m a (new (m a) (c a) o) b ∧ Function.update m a (new (m a) (c a) o) b ≤ 1 := fun m h o b => by
      rw [Function.update_apply]; split_ifs
      · exact new_mem _ _ (h a)
      · exact h b
    have hD : |m a - m' a| ≤ ∑ b, |m b - m' b| := single_le_sum (f := fun b => |m b - m' b|) (fun _ _ => abs_nonneg _) (mem_univ a)
    rw [abs_of_nonneg (sub_nonneg.2 hle)] at hD
    set D := ∑ b, |m b - m' b|
    set δ := m a - m' a with hδ
    have δ0 : 0 ≤ δ := sub_nonneg.2 hle
    set c' := Function.update c a (c a + 1)
    set C : ℝ := (c a : ℝ)
    have C0 : 0 ≤ C := Nat.cast_nonneg _
    have same : ∀ o, |V n (Function.update m a (new (m a) (c a) o)) c' - V n (Function.update m' a (new (m' a) (c a) o)) c'| ≤ n * (D - δ + (C + 2) / (C + 3) * δ) := fun o => by
      refine (hV _ _ c' (mem m h o) (mem m' h' o)).trans (le_of_eq ?_)
      rw [upd_dist, new_sub, abs_of_nonneg δ0]
    have cross : |V n (Function.update m a (new (m a) (c a) true)) c' - V n (Function.update m' a (new (m' a) (c a) false)) c'| ≤ n * (D - δ + ((C + 2) * δ + 1) / (C + 3)) := by
      refine (hV _ _ c' (mem m h true) (mem m' h' false)).trans (le_of_eq ?_)
      have : new (m a) (c a) true - new (m' a) (c a) false = ((C + 2) * δ + 1) / (C + 3) := by rw [hδ]; simp only [new, ite_true, Bool.false_eq_true, ite_false, C]; ring
      have p0 : 0 ≤ ((C + 2) * δ + 1) / (C + 3) := by positivity
      rw [upd_dist, this, abs_of_nonneg δ0, abs_of_nonneg p0]
    have e : W n m c a - W n m' c a = δ + m' a * (V n (Function.update m a (new (m a) (c a) true)) c' - V n (Function.update m' a (new (m' a) (c a) true)) c') + (1 - m a) * (V n (Function.update m a (new (m a) (c a) false)) c' - V n (Function.update m' a (new (m' a) (c a) false)) c') + δ * (V n (Function.update m a (new (m a) (c a) true)) c' - V n (Function.update m' a (new (m' a) (c a) false)) c') := by
      simp only [W, hδ, c']; ring
    have b1 := mul_le_mul_of_nonneg_left (same true) (h' a).1
    have b2 := mul_le_mul_of_nonneg_left (same false) (sub_nonneg.2 (h a).2)
    have b3 := mul_le_mul_of_nonneg_left cross δ0
    have tot : δ + m' a * (n * (D - δ + (C + 2) / (C + 3) * δ)) + (1 - m a) * (n * (D - δ + (C + 2) / (C + 3) * δ)) + δ * (n * (D - δ + ((C + 2) * δ + 1) / (C + 3))) = δ + n * D := by
      have : m' a = m a - δ := by rw [hδ]; ring
      rw [this]; field_simp; ring
    rw [e]
    refine (abs_add_le _ _).trans ?_
    refine (add_le_add (abs_add_le _ _) le_rfl).trans ?_
    refine (add_le_add (add_le_add (abs_add_le _ _) le_rfl) le_rfl).trans ?_
    rw [abs_mul, abs_mul, abs_mul, abs_of_nonneg δ0, abs_of_nonneg (h' a).1, abs_of_nonneg (sub_nonneg.2 (h a).2)]
    linarith
  have full : ∀ n : ℕ, (∀ (m m' : A → ℝ) (c : A → ℕ), (∀ a, 0 ≤ m a ∧ m a ≤ 1) → (∀ a, 0 ≤ m' a ∧ m' a ≤ 1) → |V n m c - V n m' c| ≤ n * ∑ b, |m b - m' b|) → ∀ (m m' : A → ℝ) (c : A → ℕ), (∀ a, 0 ≤ m a ∧ m a ≤ 1) → (∀ a, 0 ≤ m' a ∧ m' a ≤ 1) → ∀ a, |W n m c a - W n m' c a| ≤ (n + 1) * ∑ b, |m b - m' b| := fun n hV m m' c h h' a => by
    rcases le_total (m' a) (m a) with hle | hle
    · exact key n hV m m' c h h' a hle
    · rw [abs_sub_comm, sum_congr rfl fun b _ => abs_sub_comm (m b) (m' b)]; exact key n hV m' m c h' h a hle
  intro n
  induction n with
  | zero =>
    have h0 : ∀ (m m' : A → ℝ) (c : A → ℕ), (∀ a, 0 ≤ m a ∧ m a ≤ 1) → (∀ a, 0 ≤ m' a ∧ m' a ≤ 1) → |V 0 m c - V 0 m' c| ≤ (0 : ℕ) * ∑ b, |m b - m' b| := fun m m' c _ _ => by simp [V]
    exact fun m m' c h h' => ⟨h0 m m' c h h', full 0 h0 m m' c h h'⟩
  | succ n ih =>
    have h1 : ∀ (m m' : A → ℝ) (c : A → ℕ), (∀ a, 0 ≤ m a ∧ m a ≤ 1) → (∀ a, 0 ≤ m' a ∧ m' a ≤ 1) → |V (n + 1) m c - V (n + 1) m' c| ≤ (n + 1 : ℕ) * ∑ b, |m b - m' b| := fun m m' c h h' => by
      have w := (ih m m' c h h').2
      push_cast
      change |univ.sup' univ_nonempty (W n m c) - univ.sup' univ_nonempty (W n m' c)| ≤ _
      rw [abs_le]; constructor
      · have : univ.sup' univ_nonempty (W n m' c) ≤ univ.sup' univ_nonempty (W n m c) + (n + 1) * ∑ b, |m b - m' b| := sup'_le _ _ fun a _ => by linarith [(abs_le.1 (w a)).1, le_sup' (W n m c) (mem_univ a)]
        linarith
      · have : univ.sup' univ_nonempty (W n m c) ≤ univ.sup' univ_nonempty (W n m' c) + (n + 1) * ∑ b, |m b - m' b| := sup'_le _ _ fun a _ => by linarith [(abs_le.1 (w a)).2, le_sup' (W n m' c) (mem_univ a)]
        linarith
    exact fun m m' c h h' => ⟨h1 m m' c h h', full (n + 1) h1 m m' c h h'⟩

variable {M : ℕ} [NeZero M] {N : ℕ}

/-- The write: a mean to one of `M` numbers and a count, for the arm that was tried. It reads the memory and the last step. -/
noncomputable def jot (μ : A → Fin M × Fin (N + 1)) (s : A × Bool) : A → Fin M × Fin (N + 1) :=
  Function.update μ s.1 (cell M (new (mid (μ s.1).1) (μ s.1).2 s.2), ⟨min ((μ s.1).2 + 1) N, by omega⟩)

/-- The memory of a record. -/
noncomputable def mem (M N : ℕ) [NeZero M] : List (A × Bool) → A → Fin M × Fin (N + 1)
  | [] => fun _ => (cell M (1 / 2), 0)
  | s :: R => jot (mem M N R) s

lemma mem_near : ∀ R : List (A × Bool), R.length ≤ N → ∀ a, ((mem M N R a).2 : ℕ) = cnt R a ∧ |mn R a - mid (mem M N R a).1| ≤ (1 + cnt R a) * (1 / (2 * M))
  | [], _, a => by
    refine ⟨rfl, ?_⟩
    rw [abs_sub_comm]; simpa [mem, mn, cnt] using cell_near (M := M) (x := 1 / 2) (by norm_num) (by norm_num)
  | s :: R, h, a => by
    have h' : R.length + 1 ≤ N := h
    obtain ⟨h1, h2⟩ := mem_near R (by omega) a
    have hc : cnt R a ≤ R.length := by rw [← cnt_sum]; exact single_le_sum (f := cnt R) (fun _ _ => Nat.zero_le _) (mem_univ a)
    simp only [mem, jot, cnt, mn]
    by_cases ha : a = s.1
    · subst ha
      simp only [Function.update_self, ite_true]
      refine ⟨by rw [h1]; exact min_eq_left (by omega), ?_⟩
      have m0 := new_mem (cnt R s.1) s.2 (mid_mem (mem M N R s.1).1)
      have a1 := cell_near (M := M) m0.1 m0.2
      have a2 := new_sub (mn R s.1) (mid (mem M N R s.1).1) (cnt R s.1) s.2
      have a3 : ((cnt R s.1 : ℝ) + 2) / (cnt R s.1 + 3) * |mn R s.1 - mid (mem M N R s.1).1| ≤ |mn R s.1 - mid (mem M N R s.1).1| := mul_le_of_le_one_left (abs_nonneg _) ((div_le_one (by positivity)).2 (by linarith))
      rw [h1]
      rw [abs_sub_comm] at a1
      have a4 := abs_sub_le (new (mn R s.1) (cnt R s.1) s.2) (new (mid (mem M N R s.1).1) (cnt R s.1) s.2) (mid (cell M (new (mid (mem M N R s.1).1) (cnt R s.1) s.2)))
      push_cast; linarith
    · simp only [Function.update_of_ne ha, ha, ite_false, add_zero]
      exact ⟨h1, h2⟩

/-- **A rough memory for the arms.** For each arm a mean to one of `M` numbers and a count: `(M (N + 1)) ^ d` values for `d` arms, written step by step. The loss against the best agent there is, that reads the whole record, is at most `N (N + 1) (3 d + N - 1) / (6 M)`. -/
theorem arms_enough (M N : ℕ) [NeZero M] : Fintype.card (A → Fin M × Fin (N + 1)) = (M * (N + 1)) ^ Fintype.card A ∧ ∃ act : ℕ → (A → Fin M × Fin (N + 1)) → A,
    best arms N ([] : List (A × Bool)) - earn arms (fun n R => act n (mem M N R)) N [] ≤ N * (N + 1) * (3 * Fintype.card A + N - 1) / (6 * M) := by
  refine ⟨by simp, ?_⟩
  have ex : ∀ n (μ : A → Fin M × Fin (N + 1)), ∃ a, ∀ b, W n (fun a => mid (μ a).1) (fun a => (μ a).2) b ≤ W n (fun a => mid (μ a).1) (fun a => (μ a).2) a := fun n μ => by
    obtain ⟨a, -, ha⟩ := exists_max_image univ (W n (fun a => mid (μ a).1) (fun a => ((μ a).2 : ℕ))) univ_nonempty
    exact ⟨a, fun b => ha b (mem_univ b)⟩
  choose act hact using ex
  refine ⟨act, ?_⟩
  have M0 := M_pos (M := M)
  have h := given (L := arms (A := A)) (π := fun n R => act n (mem M N R)) (N := N) (h₀ := []) (e := fun n _ => ((n : ℝ) + 1) * (Fintype.card A + (N - 1 - n)) / M) (fun n R hR b => by
    have len := way_len (fun _ _ _ => rfl) hR
    have near := mem_near (M := M) (N := N) R (by omega)
    have hc : (fun a => ((mem M N R a).2 : ℕ)) = cnt R := funext fun a => (near a).1
    have hb := hact n (mem M N R) b
    rw [hc] at hb
    have D : ∑ a, |mn R a - mid (mem M N R a).1| ≤ (Fintype.card A + (N - 1 - n)) * (1 / (2 * M)) := by
      refine (sum_le_sum fun a _ => (near a).2).trans (le_of_eq ?_)
      rw [← sum_mul, sum_add_distrib, sum_const, card_univ, nsmul_eq_mul, mul_one]
      have : ((∑ a, cnt R a : ℕ) : ℝ) = N - 1 - n := by rw [cnt_sum]; have : ((R.length + (n + 1) : ℕ) : ℝ) = N := by rw [len]
                                                        push_cast at this; linarith
      push_cast at this; rw [this]
    have w := (V_lip n (mn R) (fun a => mid (mem M N R a).1) (cnt R) (mn_mem R) fun a => mid_mem _).2
    rw [arms_worth, arms_worth]
    have w1 := (abs_le.1 (w b)).2
    have w2 := (abs_le.1 (w (act n (mem M N R)))).1
    have w3 := mul_le_mul_of_nonneg_left D (by positivity : (0 : ℝ) ≤ n + 1)
    have w4 : ((n : ℝ) + 1) * (Fintype.card A + (N - 1 - n)) / M = 2 * (((n : ℝ) + 1) * ((Fintype.card A + (N - 1 - n)) * (1 / (2 * M)))) := by field_simp
    rw [w4]; linarith)
  rw [toll_const] at h
  refine h.trans (le_of_eq ?_)
  have s : ∀ (k : ℕ) (D : ℝ), ∑ i ∈ range k, ((i : ℝ) + 1) * (D - i) / M = k * (k + 1) * (3 * D - 2 * k + 2) / (6 * M) := fun k D => by
    induction k with
    | zero => simp
    | succ k ih => rw [sum_range_succ, ih]; push_cast; field_simp; ring
  rw [sum_congr rfl fun i _ => by rw [show (Fintype.card A : ℝ) + (N - 1 - i) = (Fintype.card A + N - 1) - i by ring], s]; ring
end Arms
/-! ### A world that changes by itself -/

/-- One of two states, unseen, that turns into the other with chance `γ` at each step. A sign `o` comes with chance `l j o` in state `j`. -/
structure Turning (O : Type*) [Fintype O] where
  γ : ℝ
  l : Bool → O → ℝ
  pos : 0 < γ
  half : γ < 1 / 2
  lpos : ∀ j o, 0 < l j o
  lone : ∀ j, ∑ o, l j o = 1

namespace Turning
variable (T : Turning O)

/-- The chance of the signs so far, the newest first, together with state `j` now: the sum over all that the state may have done. -/
noncomputable def joint : List O → Bool → ℝ
  | [], _ => 1 / 2
  | o :: R, j => (1 - T.γ) * (joint R j * T.l j o) + T.γ * (joint R (!j) * T.l (!j) o)

lemma joint_pos : ∀ R j, 0 < T.joint R j
  | [], _ => by simp [joint]
  | o :: R, j => by
    have h1 := T.pos; have h2 := T.half
    exact add_pos (mul_pos (by linarith) (mul_pos (joint_pos R j) (T.lpos j o))) (mul_pos h1 (mul_pos (joint_pos R _) (T.lpos _ o)))

/-- **Bets on the next sign.** Act `a` pays `f a o` if `o` comes. -/
noncomputable def bets (f : A → O → ℝ) : Life (List O) A O where
  p R _ o := (T.joint R true * T.l true o + T.joint R false * T.l false o) / (T.joint R true + T.joint R false)
  next R _ o := o :: R
  pay _ a o := f a o
  nn R _ o := by have a := T.joint_pos R true; have b := T.joint_pos R false; have c := T.lpos true o; have d := T.lpos false o; positivity
  one R _ := by
    have a := T.joint_pos R true; have b := T.joint_pos R false
    rw [← sum_div, sum_add_distrib, ← mul_sum, ← mul_sum, T.lone, T.lone, mul_one, mul_one]; exact div_self (by positivity)

/-- What turning does to the log odds. -/
noncomputable def turn (x : ℝ) : ℝ := Real.log (((1 - T.γ) * Real.exp x + T.γ) / (T.γ * Real.exp x + (1 - T.γ)))

/-- The log odds of the state. -/
noncomputable def lo (R : List O) : ℝ := Real.log (T.joint R true / T.joint R false)

/-- **The exact write: add what the sign says, then fade.** -/
lemma lo_cons (o : O) (R : List O) : T.lo (o :: R) = T.turn (T.lo R + Real.log (T.l true o / T.l false o)) := by
  have a := T.joint_pos R true; have b := T.joint_pos R false; have c := T.lpos true o; have d := T.lpos false o
  have h1 := T.pos; have h2 := T.half
  have h3 : 0 < 1 - T.γ := by linarith
  rw [lo, turn, lo, Real.exp_add, Real.exp_log (div_pos a b), Real.exp_log (div_pos c d)]
  congr 1
  simp only [joint, Bool.not_true, Bool.not_false]
  field_simp
  ring

lemma turn_deriv (x : ℝ) : HasDerivAt T.turn (Real.exp x * (1 - 2 * T.γ) / (((1 - T.γ) * Real.exp x + T.γ) * (T.γ * Real.exp x + (1 - T.γ)))) x := by
  have h1 := T.pos; have h2 := T.half; have h3 : 0 < 1 - T.γ := by linarith
  have e := Real.exp_pos x
  have p1 : 0 < (1 - T.γ) * Real.exp x + T.γ := by positivity
  have p2 : 0 < T.γ * Real.exp x + (1 - T.γ) := by positivity
  have := ((((Real.hasDerivAt_exp x).const_mul (1 - T.γ)).add_const T.γ).div (((Real.hasDerivAt_exp x).const_mul T.γ).add_const (1 - T.γ)) p2.ne').log (div_pos p1 p2).ne'
  exact this.congr_deriv (by simp only [Pi.div_apply]; field_simp; ring)

/-- By the part `2 γ` at least. -/
lemma turn_near (x y : ℝ) : |T.turn x - T.turn y| ≤ (1 - 2 * T.γ) * |x - y| := by
  have h1 := T.pos; have h2 := T.half; have h3 : 0 < 1 - T.γ := by linarith
  refine Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (s := Set.univ) (f := T.turn) (fun x _ => (T.turn_deriv x).hasDerivWithinAt) (fun x _ => ?_) convex_univ (Set.mem_univ y) (Set.mem_univ x)
  have e := Real.exp_pos x
  have p1 : 0 < (1 - T.γ) * Real.exp x + T.γ := by positivity
  have p2 : 0 < T.γ * Real.exp x + (1 - T.γ) := by positivity
  have p3 : 0 < 1 - 2 * T.γ := by linarith
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), div_le_iff₀ (by positivity)]
  nlinarith [mul_nonneg p3.le (mul_nonneg (mul_pos h1 h3).le (sq_nonneg (Real.exp x - 1)))]

/-- The log odds stay in here. -/
noncomputable def top : ℝ := Real.log ((1 - T.γ) / T.γ)

lemma top_pos : 0 < T.top := Real.log_pos ((one_lt_div T.pos).2 (by linarith [T.half]))

lemma turn_mem (x : ℝ) : |T.turn x| ≤ T.top := by
  have h1 := T.pos; have h2 := T.half; have h3 : 0 < 1 - T.γ := by linarith
  have e := Real.exp_pos x
  have p1 : 0 < (1 - T.γ) * Real.exp x + T.γ := by positivity
  have p2 : 0 < T.γ * Real.exp x + (1 - T.γ) := by positivity
  refine abs_le.2 ⟨?_, Real.log_le_log (div_pos p1 p2) ?_⟩
  · rw [top, ← Real.log_inv, inv_div]
    refine Real.log_le_log (div_pos h1 h3) ?_
    rw [div_le_div_iff₀ h3 p2]; nlinarith [mul_pos e (by linarith : 0 < 1 - 2 * T.γ)]
  · rw [div_le_div_iff₀ p2 h1]; nlinarith

lemma odds_near (x y : ℝ) : |Real.exp x / (1 + Real.exp x) - Real.exp y / (1 + Real.exp y)| ≤ 1 / 4 * |x - y| := by
  have d : ∀ x, HasDerivAt (fun x => Real.exp x / (1 + Real.exp x)) (Real.exp x / (1 + Real.exp x) ^ 2) x := fun x => by
    have e := Real.exp_pos x
    exact ((Real.hasDerivAt_exp x).div ((Real.hasDerivAt_exp x).const_add 1) (by positivity)).congr_deriv (by ring)
  refine Convex.norm_image_sub_le_of_norm_hasDerivWithin_le (s := Set.univ) (f := fun x => Real.exp x / (1 + Real.exp x)) (fun x _ => (d x).hasDerivWithinAt) (fun x _ => ?_) convex_univ (Set.mem_univ y) (Set.mem_univ x)
  have e := Real.exp_pos x
  rw [Real.norm_eq_abs, abs_of_nonneg (by positivity), div_le_iff₀ (by positivity)]
  nlinarith [sq_nonneg (Real.exp x - 1)]

section Rough
variable (M : ℕ) [NeZero M]

/-- One of `M` log odds. -/
noncomputable def val (i : Fin M) : ℝ := T.top * (2 * mid i - 1)

/-- The rough write, from the memory and the sign. -/
noncomputable def jot (i : Fin M) (o : O) : Fin M := cell M ((T.turn (T.val M i + Real.log (T.l true o / T.l false o)) / T.top + 1) / 2)

noncomputable def mem : List O → Fin M
  | [] => cell M (1 / 2)
  | o :: R => T.jot M (mem R) o

lemma val_near {x : ℝ} (h : |x| ≤ T.top) : |T.val M (cell M ((x / T.top + 1) / 2)) - x| ≤ T.top / M := by
  have t := T.top_pos; have M0 := M_pos (M := M)
  obtain ⟨h1, h2⟩ := abs_le.1 h
  have b1 : -1 ≤ x / T.top := (le_div_iff₀ t).2 (by linarith)
  have b2 : x / T.top ≤ 1 := (div_le_one t).2 h2
  have := cell_near (M := M) (x := (x / T.top + 1) / 2) (by linarith) (by linarith)
  have e : T.val M (cell M ((x / T.top + 1) / 2)) - x = 2 * T.top * (mid (cell M ((x / T.top + 1) / 2)) - (x / T.top + 1) / 2) := by unfold val; field_simp; ring
  rw [e, abs_mul, abs_of_nonneg (by positivity)]
  exact (mul_le_mul_of_nonneg_left this (by positivity)).trans (le_of_eq (by field_simp))

/-- **Errors of the write don't pile up**: the world forgets, and with it what was written wrong. -/
lemma mem_near : ∀ R, |T.lo R - T.val M (T.mem M R)| ≤ T.top / (2 * T.γ * M) := fun R => by
  have t := T.top_pos; have M0 := M_pos (M := M); have h1 := T.pos; have h2 := T.half
  have e : T.top / (2 * T.γ * M) = (1 - 2 * T.γ) * (T.top / (2 * T.γ * M)) + T.top / M := by field_simp; ring
  induction R with
  | nil =>
    have a := T.val_near M (x := 0) (by simpa using t.le)
    rw [zero_div, zero_add] at a
    have l0 : T.lo [] = 0 := by simp [lo, joint]
    rw [l0, abs_sub_comm]; refine a.trans ?_
    have : 0 ≤ (1 - 2 * T.γ) * (T.top / (2 * T.γ * M)) := mul_nonneg (by linarith) (by positivity)
    linarith
  | cons o R ih =>
    rw [lo_cons]
    set y := T.turn (T.val M (T.mem M R) + Real.log (T.l true o / T.l false o)) with hy
    have a1 := T.turn_near (T.lo R + Real.log (T.l true o / T.l false o)) (T.val M (T.mem M R) + Real.log (T.l true o / T.l false o))
    rw [add_sub_add_right_eq_sub] at a1
    have a2 := T.val_near M (x := y) (T.turn_mem _)
    rw [abs_sub_comm] at a2
    have a3 := abs_sub_le (T.turn (T.lo R + Real.log (T.l true o / T.l false o))) y (T.val M (T.mem M (o :: R)))
    have a4 := mul_le_mul_of_nonneg_left ih (by linarith : 0 ≤ 1 - 2 * T.γ)
    refine a3.trans ?_
    rw [e]; exact add_le_add (a1.trans a4) a2

/-- What bet `a` pays in the mean if the state is `true` with chance `q`. -/
noncomputable def mean (f : A → O → ℝ) (a : A) (q : ℝ) : ℝ := q * ∑ o, T.l true o * f a o + (1 - q) * ∑ o, T.l false o * f a o

/-- **One number, however long the life.** Bets that pay between `0` and `1` in a world that turns. A memory with `M` values, written step by step from itself and the sign, loses at most `N Λ / (4 γ M)` in `N` bets against the best agent, that reads all signs; `Λ = log ((1 - γ) / γ)`. -/
theorem one_number [Fintype A] [Nonempty A] {f : A → O → ℝ} (hf : ∀ a o, 0 ≤ f a o ∧ f a o ≤ 1) (N : ℕ) : ∃ act : Fin M → A,
    best (T.bets f) N [] - earn (T.bets f) (fun _ R => act (T.mem M R)) N [] ≤ N * (T.top / (4 * T.γ * M)) := by
  have ex : ∀ i : Fin M, ∃ a, ∀ b, T.mean f b (Real.exp (T.val M i) / (1 + Real.exp (T.val M i))) ≤ T.mean f a (Real.exp (T.val M i) / (1 + Real.exp (T.val M i))) := fun i => by
    obtain ⟨a, -, ha⟩ := exists_max_image univ (fun a => T.mean f a (Real.exp (T.val M i) / (1 + Real.exp (T.val M i)))) univ_nonempty
    exact ⟨a, fun b => ha b (mem_univ b)⟩
  choose act hact using ex
  refine ⟨act, ?_⟩
  have h := by_statistic (L := T.bets f) (π := fun _ R => act (T.mem M R)) (N := N) (h₀ := []) (W := fun _ => T.mean f) (z := fun _ R => Real.exp (T.lo R) / (1 + Real.exp (T.lo R))) (z' := fun _ R => Real.exp (T.val M (T.mem M R)) / (1 + Real.exp (T.val M (T.mem M R))))
    (u := fun n R => ∑ o, (T.joint R true * T.l true o + T.joint R false * T.l false o) / (T.joint R true + T.joint R false) * best (T.bets f) n (o :: R)) (e := fun _ _ => T.top / (4 * T.γ * M)) (fun n R a => ?_) (fun _ R b => hact _ b) fun n R _ a b => ?_
  · rw [toll_const] at h; simpa using h
  · have j1 := T.joint_pos R true; have j0 := T.joint_pos R false
    have q : Real.exp (T.lo R) / (1 + Real.exp (T.lo R)) = T.joint R true / (T.joint R true + T.joint R false) := by rw [lo, Real.exp_log (div_pos j1 j0)]; field_simp; ring
    simp only [worth, bets, mean, q, mul_add, sum_add_distrib]
    congr 1
    rw [mul_sum, mul_sum, ← sum_add_distrib]
    exact sum_congr rfl fun o _ => by field_simp; ring
  · set q := Real.exp (T.lo R) / (1 + Real.exp (T.lo R))
    set q' := Real.exp (T.val M (T.mem M R)) / (1 + Real.exp (T.val M (T.mem M R)))
    have bd : ∀ j, |∑ o, T.l j o * f b o - ∑ o, T.l j o * f a o| ≤ 1 := fun j => by
      rw [← sum_sub_distrib]
      refine (abs_sum_le_sum_abs _ _).trans ((sum_le_sum fun o _ => ?_).trans (T.lone j).le)
      rw [← mul_sub, abs_mul, abs_of_pos (T.lpos j o)]
      exact mul_le_of_le_one_right (T.lpos j o).le (abs_le.2 ⟨by linarith [(hf a o).2, (hf b o).1], by linarith [(hf a o).1, (hf b o).2]⟩)
    have e : (T.mean f b q - T.mean f a q) - (T.mean f b q' - T.mean f a q') = (q - q') * ((∑ o, T.l true o * f b o - ∑ o, T.l true o * f a o) - (∑ o, T.l false o * f b o - ∑ o, T.l false o * f a o)) := by unfold mean; ring
    have near := (odds_near (T.lo R) (T.val M (T.mem M R))).trans (mul_le_mul_of_nonneg_left (T.mem_near M R) (by norm_num))
    change |_| ≤ _
    rw [e, abs_mul]
    have two : |(∑ o, T.l true o * f b o - ∑ o, T.l true o * f a o) - (∑ o, T.l false o * f b o - ∑ o, T.l false o * f a o)| ≤ 2 := (abs_sub _ _).trans (by linarith [bd true, bd false])
    refine (mul_le_mul near two (abs_nonneg _) (le_trans (abs_nonneg _) near)).trans (le_of_eq ?_)
    have := T.pos; have := M_pos (M := M)
    field_simp
end Rough
end Turning
end SmoothMemory
end Bamdp

#print axioms Bamdp.SmoothMemory.kink
#print axioms Bamdp.SmoothMemory.curved
#print axioms Bamdp.SmoothMemory.by_statistic
#print axioms Bamdp.SmoothMemory.by_statistic_rare
#print axioms Bamdp.SmoothMemory.by_curved
#print axioms Bamdp.SmoothMemory.fades
#print axioms Bamdp.SmoothMemory.forget_sum
#print axioms Bamdp.SmoothMemory.bounded_bets
#print axioms Bamdp.SmoothMemory.rule_of_succession
#print axioms Bamdp.SmoothMemory.V_lip
#print axioms Bamdp.SmoothMemory.arms_enough
#print axioms Bamdp.SmoothMemory.Turning.lo_cons
#print axioms Bamdp.SmoothMemory.Turning.mem_near
#print axioms Bamdp.SmoothMemory.Turning.one_number
