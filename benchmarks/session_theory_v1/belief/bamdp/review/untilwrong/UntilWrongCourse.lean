import BamdpOneCourse

/-!
# Checks on `BamdpOneCourse`

* `rung_iff_best`: the piece that `piece_from_life` learns, `Φ - earn π`, is a rung of the ladder just if `π` is best already.
* `News`: two worlds, told apart by the first act. `News.gap`: the noise of the critic `n` and the chance of the agent's pay lie `(N - 1) / 2` apart in their roots, so `split_noise`'s `g` grows with the life. `News.weights`: `B |W|²` is at least `N² / 4` there, for any features.
* `Two.chance_changes`: the chance part isn't the same at every rung, since the agent isn't.
* `small_step`: `comes_back` is due to the step `1 / (2 B)`. Where the change of features is certain, a step `β` leaves `|W|² / β + β L V`. `flip_small`: on the coins of `comes_back`.
* `Biased`: where chance moves the features, what comes back is there at any step.
-/

set_option linter.unusedSectionVars false
open Finset Matrix
namespace Bamdp
namespace UntilWrongCourse
open UntilWrong (Step World avg_const mean_add mean_mul)
open SecondHead (along)
open Ladder OneCourse

section Rung
variable {H A O : Type*} [Fintype O] {L : Life H A O} {Φ : ℕ → H → ℝ} {π : ℕ → H → A}

/-- **What one life teaches by `piece_from_life` is a rung only for an agent with nothing left to learn**, whatever `κ`. -/
theorem rung_iff_best [Fintype A] [Nonempty A] (hΦ : Top L Φ) : (∃ κ, Fits L Φ (fun n h => Φ n h - earn L π n h) κ π) ↔ ∀ n x, earn L π n x = best L n x := by
  constructor
  · rintro ⟨κ, h⟩ n x
    have h1 := best_le (h.top hΦ) n x
    simp only [sub_sub_cancel] at h1
    exact le_antisymm (earn_le best_top π n x) h1
  · intro h
    have e : earn L π = best L := by funext n x; exact h n x
    refine ⟨1, fun x => by simp [hΦ.1, earn], fun n x a => ?_, fun n x => ?_⟩
    · have h1 := (best_top (L := L)).2 n x a
      rw [e]
      have : drop L (fun n h => Φ n h - best L n h) n x a = price L Φ n x a - price L (best L) n x a := by
        simp only [drop, price, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib]; ring
      linarith
    · have : drop L (fun n h => Φ n h - earn L π n h) n x (π n x) = price L Φ n x (π n x) := by
        simp only [drop, price, earn, mul_add, mul_sub, sum_add_distrib, sum_sub_distrib]; ring
      rw [this, one_mul]

/-- **What the weights must hold**: one act's change of what is to be learned, squared, is at most `B |W|²`. -/
theorem weights_hold {k : Type*} [Fintype k] {N : ℕ} {h₀ : H} {φ : ℕ × H → k → ℝ} {W : k → ℝ} (hW : ∀ n h, Comes L π N h₀ n h → Φ n h - earn L π n h = φ (n, h) ⬝ᵥ W) {B : ℝ}
    (hB : ∀ n h o, (φ (n + 1, h) - φ (n, L.next h (π n h) o)) ⬝ᵥ (φ (n + 1, h) - φ (n, L.next h (π n h) o)) ≤ B) {n h o} (hc : Comes L π N h₀ (n + 1) h) (ho : 0 < L.p h (π n h) o) :
    ((Φ (n + 1) h - earn L π (n + 1) h) - (Φ n (L.next h (π n h) o) - earn L π n (L.next h (π n h) o))) ^ 2 ≤ B * (W ⬝ᵥ W) := by
  rw [hW _ _ hc, hW _ _ (hc.step ho), ← sub_dotProduct]
  have h1 := sum_mul_sq_le_sq_mul_sq univ (φ (n + 1, h) - φ (n, L.next h (π n h) o)) W
  have h2 := mul_le_mul_of_nonneg_right (hB n h o) (sum_nonneg fun i _ => mul_self_nonneg (W i) : 0 ≤ W ⬝ᵥ W)
  simp only [dotProduct, sq] at h1 h2 ⊢; linarith
end Rung

/-! ### News -/
namespace News

/-- Two worlds, even odds: all acts pay 1, or none does. The record: nothing yet, or which it is. -/
noncomputable def life : Life (Option Bool) Unit Bool where
  p h _ o := match h with | none => 1 / 2 | some b => if o = b then 1 else 0
  next h _ o := match h with | none => some o | some b => some b
  pay _ _ o := if o then 1 else 0
  nn h _ o := by rcases h with _ | b <;> simp; split_ifs <;> norm_num
  one h _ := by rcases h with _ | b <;> simp

abbrev only : ℕ → Option Bool → Unit := fun _ _ => ()
/-- The first critic: 1 an act. -/
abbrev full : ℕ → Option Bool → ℝ := fun n _ => n

lemma full_top : Top life full := ⟨fun _ => by simp, fun n h _ => by
  rcases h with _ | _ | _ <;> simp [price, life, full] <;> linarith⟩

lemma earn_some (b : Bool) : ∀ n, earn life only n (some b) = n * if b then 1 else 0
  | 0 => by simp [earn]
  | n + 1 => by
    have h : ∀ o, life.p (some b) () o * (life.pay (some b) () o + earn life only n (life.next (some b) () o)) = life.p (some b) () o * ((if o then 1 else 0) + n * if b then 1 else 0) := fun o => by
      rw [show life.next (some b) () o = some b from rfl, earn_some b n]; rfl
    rw [earn, sum_congr rfl fun o _ => h o]; cases b <;> simp [life]; ring

lemma earn_none (n : ℕ) : earn life only (n + 1) none = (n + 1) / 2 := by
  have h : ∀ o, life.p none () o * (life.pay none () o + earn life only n (life.next none () o)) = 1 / 2 * ((if o then 1 else 0) + n * if o then 1 else 0) := fun o => by
    rw [show life.next none () o = some o from rfl, earn_some]; rfl
  rw [earn, sum_congr rfl fun o _ => h o]; simp; ring

lemma still (Ψ : ℕ → Option Bool → ℝ) (b : Bool) : ∀ n, ahead life only (spread life only Ψ) n (some b) = 0
  | 0 => rfl
  | n + 1 => by
    have h : ∀ o, life.p (some b) () o * ahead life only (spread life only Ψ) n (life.next (some b) () o) = 0 := fun o => by
      rw [show life.next (some b) () o = some b from rfl, still Ψ b n, mul_zero]
    rw [ahead, sum_congr rfl fun o _ => h o]
    cases b <;> simp [spread, draw, price, life]

lemma first (Ψ : ℕ → Option Bool → ℝ) (n : ℕ) : ahead life only (spread life only Ψ) (n + 1) none = spread life only Ψ n none := by
  have h : ∀ o, life.p none () o * ahead life only (spread life only Ψ) n (life.next none () o) = 0 := fun o => by
    rw [show life.next none () o = some o from rfl, still Ψ o n, mul_zero]
  rw [ahead, sum_congr rfl fun o _ => h o]; simp

/-- **`g` does grow with the life, and the gap with it.** The critic `n` has noise 1/4 in the whole life, the agent's pay `N² / 4`. So the draws aren't `V` up to something small, and `V` is no floor under the noise either. -/
theorem gap (n : ℕ) : ahead life only (spread life only full) (n + 1) none = 1 / 4 ∧ ahead life only (spread life only (earn life only)) (n + 1) none = ((n : ℝ) + 1) ^ 2 / 4 ∧
    |√(ahead life only (spread life only full) (n + 1) none) - √(ahead life only (spread life only (earn life only)) (n + 1) none)| = n / 2 := by
  have h1 : ahead life only (spread life only full) (n + 1) none = 1 / 4 := by
    rw [first]; simp [spread, draw, price, life, full]; ring
  have h2 : ahead life only (spread life only (earn life only)) (n + 1) none = ((n : ℝ) + 1) ^ 2 / 4 := by
    have e : ∀ o, earn life only n (life.next none () o) = n * if o then 1 else 0 := fun o => earn_some o n
    rw [first]; simp only [spread, draw, price, earn_none, e]; simp [life]; ring
  refine ⟨h1, h2, ?_⟩
  rw [h1, h2, show (1 : ℝ) / 4 = (1 / 2) ^ 2 by norm_num, show ((n : ℝ) + 1) ^ 2 / 4 = ((n + 1) / 2) ^ 2 by ring, Real.sqrt_sq (by norm_num), Real.sqrt_sq (by positivity),
    show (1 : ℝ) / 2 - (n + 1) / 2 = -(n / 2) by ring, abs_neg, abs_of_nonneg (by positivity)]

/-- **The part without length has one here**: for all features and weights that `piece_from_life` allows, `4 B |W|²` is at least `N²`. A piece of nought is off by `N` at most, as no price is over 1. -/
theorem weights {k : Type*} [Fintype k] {n : ℕ} {φ : ℕ × Option Bool → k → ℝ} {W : k → ℝ} (hW : ∀ m h, Comes life only (n + 1) none m h → full m h - earn life only m h = φ (m, h) ⬝ᵥ W) {B : ℝ}
    (hB : ∀ m h o, (φ (m + 1, h) - φ (m, life.next h (only m h) o)) ⬝ᵥ (φ (m + 1, h) - φ (m, life.next h (only m h) o)) ≤ B) : ((n : ℝ) + 1) ^ 2 ≤ 4 * B * (W ⬝ᵥ W) := by
  have h := weights_hold (L := life) (π := only) (Φ := full) hW hB (n := n) (h := none) (o := true) .start (by simp [life])
  rw [earn_none, show life.next none (only n none) true = some true from rfl, earn_some] at h
  simp only [ite_true] at h; push_cast at h; nlinarith
end News

/-! ### The agent changes with the rung, and its chance with it -/
namespace Two

/-- One act throws a fair coin for 1 or 0, the other pays 1/2 for sure. -/
noncomputable def life : Life Unit Bool Bool where
  p _ _ _ := 1 / 2
  next _ _ _ := ()
  pay _ a o := if a then (if o then 1 else 0) else 1 / 2
  nn _ _ _ := by norm_num
  one _ _ := by norm_num

noncomputable def piece (k n : ℕ) (_ : Unit) : ℝ := n / 4 * (1 / 2) ^ k
/-- The coin on the first rung, the sure pay from then on. -/
def acts (k _ : ℕ) (_ : Unit) : Bool := k == 0

lemma after_piece : ∀ k n x, after (fun n _ => (n : ℝ)) piece k n x = n / 2 + n / 2 * (1 / 2) ^ k
  | 0, n, x => by simp [after]
  | k + 1, n, x => by simp only [after, after_piece k n x, piece, pow_succ]; ring

lemma mean_pay (a : Bool) (c : ℝ) : ∑ o, life.p () a o * (life.pay () a o + c) = 1 / 2 + c := by cases a <;> simp [life]; ring

theorem chance_changes : (∀ k, Fits life (after (fun n _ => (n : ℝ)) piece k) (piece k) 2 (acts k)) ∧
    (∀ n x, ahead life (acts 0) (spread life (acts 0) (earn life (acts 0))) n x = n / 4) ∧ ∀ k n x, ahead life (acts (k + 1)) (spread life (acts (k + 1)) (earn life (acts (k + 1)))) n x = 0 := by
  have hp : ∀ k n h a, price life (after (fun n _ => (n : ℝ)) piece k) n h a = 1 / 2 * (1 / 2) ^ k := fun k n h a => by
    simp only [price, after_piece, show h = () from rfl]; rw [mean_pay]; push_cast; ring
  have hd : ∀ k n h a, drop life (piece k) n h a = 1 / 4 * (1 / 2) ^ k := fun k n h a => by
    simp only [drop, piece, one_mean]; push_cast; ring
  have he : ∀ k n x, earn life (acts k) n x = n / 2 := fun k n => by
    induction n with
    | zero => intro x; simp [earn]
    | succ n ih => intro x; simp only [earn, ih, show x = () from rfl]; rw [mean_pay]; push_cast; ring
  refine ⟨fun k => ⟨fun h => by simp [piece], fun n h a => ?_, fun n h => ?_⟩, fun n => ?_, fun k n => ?_⟩
  · rw [hp, hd]; have : (0 : ℝ) ≤ (1 / 2) ^ k := by positivity
    linarith
  · rw [hp, hd]; linarith
  · induction n with
    | zero => intro x; simp [ahead]
    | succ n ih =>
      intro x
      have h : spread life (acts 0) (earn life (acts 0)) n x = 1 / 4 := by
        simp only [spread, draw, price, he]; simp [life, acts]; ring
      simp only [ahead, ih, one_mean, h]; push_cast; ring
  · induction n with
    | zero => intro x; simp [ahead]
    | succ n ih =>
      intro x
      have h : spread life (acts (k + 1)) (earn life (acts (k + 1))) n x = 0 := by
        simp only [spread, draw, price, he]; simp [life, acts]; try ring_nf
      simp only [ahead, ih, one_mean, h, add_zero]
end Two

/-! ### The step -/

section Small
variable {X O k : Type*} [Fintype O] [Fintype k] [DecidableEq k] {w : World X Unit O} {U : X → ℝ} {Can : X → Prop} {x₀ : X}

/-- **With a step of one's own choice the chance doesn't come back**, if the act settles how the features change: `β L` times the noise in place of twice. With `β² = |W|² / (L V)` that is `2 √(|W|² L V)`, as for a second head. -/
theorem small_step (h0 : Can x₀) (hon : ∀ x o, Can x → 0 < w.p x () o → Can (w.next x () o)) (fair : ∀ x, Can x → ∑ o, w.p x () o * jump U (w.step x () o) = 0)
    {φ : X → k → ℝ} {W : k → ℝ} (hW : ∀ x, Can x → U x = φ x ⬝ᵥ W) {g : X → k → ℝ} (sure : ∀ x o, Can x → 0 < w.p x () o → φ (w.next x () o) = g x)
    {L β : ℝ} (hβ : 0 < β) (hβL : β * L ≤ 1) (hL : ∀ x, Can x → (φ x - g x) ⬝ᵥ (φ x - g x) ≤ L) (N : ℕ) :
    run w (along fun R s => miss w φ (critic φ β R) s.x ^ 2) N x₀ ≤ 1 / β * (W ⬝ᵥ W) + β * L * run w (noise U) N x₀ := by
  have h1 := pays_for (h := fun R s => miss w φ (critic φ β R) s.x ^ 2 + -(β * L) * jump U s ^ 2) (Φ := fun R _ => 1 / β * ((critic φ β R - W) ⬝ᵥ (critic φ β R - W))) hon
    (fun R x _ => mul_nonneg (by positivity) (sum_nonneg fun _ _ => mul_self_nonneg _)) (fun R x hx => by
      set M := critic φ β R with hM
      set δ := φ x - g x with hδ
      set a := δ ⬝ᵥ (M - W) with ha
      have hs : ∀ o, 0 < w.p x () o → slip φ M (w.step x () o) = jump U (w.step x () o) - a := fun o ho => by
        simp only [slip, jump, World.step, hW x hx, hW _ (hon x o hx ho), sure x o hx ho, ha, hδ, sub_dotProduct, dotProduct_sub]; ring
      have hm : miss w φ M x = -a := by
        have : ∀ o, w.p x () o * slip φ M (w.step x () o) = w.p x () o * jump U (w.step x () o) - w.p x () o * a := fun o => by
          rcases (w.pos x () o).eq_or_lt with e | e
          · rw [← e]; ring
          · rw [hs o e]; ring
        simp only [miss, this, sum_sub_distrib, fair x hx, avg_const]; ring
      have key : ∑ o, w.p x () o * (miss w φ M x ^ 2 + -(β * L) * jump U (w.step x () o) ^ 2 + 1 / β * ((critic φ β (w.step x () o :: R) - W) ⬝ᵥ (critic φ β (w.step x () o :: R) - W))) ≤
          ∑ o, w.p x () o * (1 / β * ((M - W) ⬝ᵥ (M - W)) + (2 * a - 2 * β * (δ ⬝ᵥ δ) * a) * jump U (w.step x () o)) := avg_le' fun o ho => by
        set z := jump U (w.step x () o) with hz
        have e1 : critic φ β (w.step x () o :: R) - W = (M - W) + (β * (z - a)) • δ := by
          rw [show critic φ β (w.step x () o :: R) = M + (β * slip φ M (w.step x () o)) • (φ x - φ (w.next x () o)) from rfl, hs o ho, sure x o hx ho]; abel
        have e2 : ((M - W) + (β * (z - a)) • δ) ⬝ᵥ ((M - W) + (β * (z - a)) • δ) = (M - W) ⬝ᵥ (M - W) + 2 * (β * (z - a)) * a + (β * (z - a)) ^ 2 * (δ ⬝ᵥ δ) := by
          simp only [add_dotProduct, dotProduct_add, smul_dotProduct, dotProduct_smul, smul_eq_mul, dotProduct_comm (M - W) δ, ← ha]; ring
        have e3 : 1 / β * ((M - W) ⬝ᵥ (M - W) + 2 * (β * (z - a)) * a + (β * (z - a)) ^ 2 * (δ ⬝ᵥ δ)) = 1 / β * ((M - W) ⬝ᵥ (M - W)) + 2 * (z - a) * a + β * (z - a) ^ 2 * (δ ⬝ᵥ δ) := by field_simp
        rw [e1, e2, e3, hm]
        have hD := hL x hx
        have b1 : 0 ≤ (1 - β * (δ ⬝ᵥ δ)) * a ^ 2 := mul_nonneg (by nlinarith) (sq_nonneg _)
        have b2 : 0 ≤ β * (L - δ ⬝ᵥ δ) * z ^ 2 := mul_nonneg (mul_nonneg hβ.le (sub_nonneg.2 hD)) (sq_nonneg _)
        nlinarith
      have e5 : ∀ o, (w.step x () o).x = x := fun _ => rfl
      simp only [e5]
      refine key.trans (le_of_eq ?_)
      have : ∀ o, w.p x () o * (1 / β * ((M - W) ⬝ᵥ (M - W)) + (2 * a - 2 * β * (δ ⬝ᵥ δ) * a) * jump U (w.step x () o)) =
        w.p x () o * (1 / β * ((M - W) ⬝ᵥ (M - W))) + (2 * a - 2 * β * (δ ⬝ᵥ δ) * a) * (w.p x () o * jump U (w.step x () o)) := fun o => by ring
      simp only [this, sum_add_distrib, ← mul_sum, fair x hx, avg_const, mul_zero, add_zero]) N [] x₀ h0
  have e : (along fun R s => miss w φ (critic φ β R) s.x ^ 2 + -(β * L) * jump U s ^ 2) = fun R => along (fun R s => miss w φ (critic φ β R) s.x ^ 2) R + -(β * L) * noise U R := by
    funext R
    induction R with
    | nil => simp [noise, along]
    | cons s R ih => simp only [noise, along] at ih ⊢; rw [ih]; ring
  rw [e, mean_add, mean_mul] at h1
  simp only [along, critic, zero_sub, neg_dotProduct_neg, noise, mul_zero, add_zero, zero_add] at h1
  simp only [run, noise]; linarith

/-- **On the coins of `comes_back`**: `1 / (4 β) + β N / 4`, so `√N / 2` at `β = 1 / √N`, where the step 1/2 leaves `N / 16` at least. -/
theorem flip_small {β : ℝ} (hβ : 0 < β) (hβ1 : β ≤ 1) (N : ℕ) :
    run (own OneCourse.flip (fun _ _ => ()) (draw OneCourse.flip (fun _ _ => ()) fun n _ => n)) (along fun R s => miss (own OneCourse.flip (fun _ _ => ()) (draw OneCourse.flip (fun _ _ => ()) fun n _ => n)) (fun x (_ : Unit) => (x.1 : ℝ)) (critic (fun x (_ : Unit) => (x.1 : ℝ)) β R) s.x ^ 2) N (N, ()) ≤
      1 / (4 * β) + β * N / 4 := by
  set w := own OneCourse.flip (fun _ _ => ()) (draw OneCourse.flip (fun _ _ => ()) fun n _ => n) with hw
  have h := small_step (w := w) (U := fun x => (x.1 : ℝ) / 2) (Can := fun _ => True) (x₀ := (N, ())) trivial (fun _ _ _ _ => trivial) (fun ⟨n, h⟩ _ => by
      rcases n with _ | n <;> simp [hw, own, draw, OneCourse.flip, jump, World.step]; ring)
    (φ := fun x (_ : Unit) => (x.1 : ℝ)) (W := fun _ => 1 / 2) (fun x _ => by simp [dotProduct]; ring) (g := fun x _ => ((x.1 - 1 : ℕ) : ℝ)) (fun ⟨n, h⟩ o _ _ => by
      funext _; rcases n with _ | n <;> simp [hw, own]) (L := 1) hβ (by linarith) (fun ⟨n, h⟩ _ => by
      rcases n with _ | n <;> simp [dotProduct]) N
  have h2 := run_ahead (L := OneCourse.flip) (π := fun _ _ => ()) (c := draw OneCourse.flip (fun _ _ => ()) fun n _ => n) (g := fun s => jump (fun x : ℕ × Unit => (x.1 : ℝ) / 2) s ^ 2) (f := fun _ _ => 1 / 4) (fun n h => by
    simp [jump, World.step, own, draw, OneCourse.flip]; ring) N [] ()
  have h3 : ∀ n x, ahead OneCourse.flip (fun _ _ => ()) (fun _ _ => 1 / 4) n x = n / 4 := fun n => by
    induction n with
    | zero => intro x; simp [ahead]
    | succ n ih => intro x; simp only [ahead, ih, one_mean]; push_cast; ring
  simp only [run, noise] at h ⊢
  rw [h2, h3] at h
  refine h.trans (le_of_eq ?_)
  simp [along, dotProduct]; field_simp; ring
end Small

/-! ### Where chance moves the features -/

/-- **What comes back at any step** (Baird 1995). A bit `s` is thrown anew at each act and the price is `s`; with `n` acts to go `n / 2 + (s - 1/2)` is left, linear in `n` and `s - 1/2` (both nought at the end). The write of weights `a, b` is along the change of these two, of size `s - a + b (s' - s)`.
Its mean over the bits is nought only at `a = b = 1/2`. The truth is `a = 1/2`, `b = 1`, and at `1/2, 1/2` the equation is off by a quarter at each state: `1/16` squared, a quarter of the chance. -/
theorem Biased : let bit : Bool → ℝ := fun s => if s then 1 else 0; let slip : ℝ → ℝ → Bool → Bool → ℝ := fun a b s s' => bit s - a + b * (bit s' - bit s)
    (∀ a b, (∑ s, ∑ s', slip a b s s' = 0 ∧ ∑ s, ∑ s', slip a b s s' * (bit s - bit s') = 0) ↔ a = 1 / 2 ∧ b = 1 / 2) ∧
      (∀ s, ∑ s', slip (1 / 2) 1 s s' = 0) ∧ ∀ s, ((∑ s', slip (1 / 2) (1 / 2) s s') / 2) ^ 2 = 1 / 16 := by
  refine ⟨fun a b => ?_, fun s => ?_, fun s => ?_⟩
  · simp only [Fintype.sum_bool, ite_true, Bool.false_eq_true, ite_false]
    constructor
    · rintro ⟨h1, h2⟩; constructor <;> linarith
    · rintro ⟨rfl, rfl⟩; norm_num
  · cases s <;> simp; norm_num
  · cases s <;> simp <;> norm_num
end UntilWrongCourse
end Bamdp

#print axioms Bamdp.UntilWrongCourse.rung_iff_best
#print axioms Bamdp.UntilWrongCourse.weights_hold
#print axioms Bamdp.UntilWrongCourse.News.full_top
#print axioms Bamdp.UntilWrongCourse.News.gap
#print axioms Bamdp.UntilWrongCourse.News.weights
#print axioms Bamdp.UntilWrongCourse.Two.chance_changes
#print axioms Bamdp.UntilWrongCourse.small_step
#print axioms Bamdp.UntilWrongCourse.flip_small
#print axioms Bamdp.UntilWrongCourse.Biased
