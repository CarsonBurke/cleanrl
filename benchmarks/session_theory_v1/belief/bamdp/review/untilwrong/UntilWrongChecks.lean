import BamdpUntilWrong
import BamdpOneObjective

/-! What the statements of `BamdpUntilWrong` and `BamdpOneObjective` are worth: an instance, what they leave out, and lower bounds. -/

set_option linter.unusedSectionVars false
set_option linter.unusedVariables false
set_option linter.unusedSimpArgs false
open Finset
namespace Bamdp
namespace UntilWrong
namespace Checks

/-! ### 1. The hypotheses hold together where something must be learned -/

namespace Two
/-- State `true` pays one. Act `θ` leads there best: always in world `true`, three times in four in world `false`. The other act does one time in four. -/
noncomputable def win (θ a : Bool) : ℝ := if a = θ then (if θ then 1 else 3 / 4) else 1 / 4
noncomputable def pays (x : Bool) : ℝ := if x then 1 else 0

noncomputable def w (θ : Bool) : World Bool Bool Bool where
  p _ a o := if o then win θ a else 1 - win θ a
  pay x _ _ := pays x
  next _ _ o := o
  pos _ a o := by cases θ <;> cases a <;> cases o <;> norm_num [win]
  one _ a := by simp

/-- One class for both worlds, the readings are all pairs of a world and a claim. -/
noncomputable def c : Claims Bool Bool Bool (Bool × Bool) where
  q i x a := pays x - win i i + win i a
  rate i := win i i
  act i _ := i
  top i x a := by cases i <;> cases a <;> norm_num [win] <;> linarith
  h k x a := pays x - win k.2 k.2 + win k.1 a
  own i := (i, i)
  own_eq _ _ _ := rfl

lemma closed (θ : Bool) : Closed (w θ) c fun i => (θ, i) := by
  intro i x a
  cases θ <;> cases i <;> cases x <;> cases a <;> norm_num [w, c, Claims.target, Claims.v, World.step, win, pays]

/-- Every hypothesis of `any_prior`, met. -/
theorem instance_any_prior {b : ℝ} (hb : 1 ≤ b) (ρ : Bool → ℝ) (hρ : ∀ θ, 0 ≤ ρ θ) (h1 : ∑ θ, ρ θ = 1) (N : ℕ) (x₀ : Bool) (π) :
    ∑ θ, ρ θ * (w θ).mean π (tot Step.r) N [] x₀ - ∑ θ, ρ θ * (w θ).mean (c.rule b) (tot Step.r) N [] x₀
      ≤ 1 * (2 * (Fintype.card Unit * Real.log (1 + N * 1 * 1 / (Fintype.card Unit * b))) + 6)
        + √(62 * N * b * (Fintype.card Unit * Real.log (1 + N * 1 * 1 / (Fintype.card Unit * b))))
        + N * (1 + 1) * (2 * Fintype.card Bool * Fintype.card (Bool × Bool) * Real.exp (-b / (4 * 1 ^ 2))) := by
  refine any_prior (w := w) (T := fun θ i => (θ, i)) (i₀ := id) (B := 1) (M := 1) (D := 1) (S := 1) (L := 1) closed (fun _ => rfl) one_pos zero_le_one (by linarith)
    one_pos zero_le_one ?_ ?_ ?_ ?_ (fun θ _ a _ => win (!θ) a - win θ a) (fun θ i _ => if i = θ then 0 else 1) ?_ ?_ ?_ ρ hρ h1 N x₀ π
  · intro θ i x a o
    cases θ <;> cases i <;> cases x <;> cases a <;> cases o <;> rw [abs_le] <;> constructor <;> norm_num [luck, w, c, Claims.target, Claims.v, World.step, win, pays]
  · intro i x y; cases i <;> cases x <;> cases y <;> norm_num [c, Claims.v, win, pays]
  · intro θ x a o; cases θ <;> cases x <;> norm_num [w, c, win, pays]
  · intro θ i s
    have : off c (fun i => (θ, i)) (c.own i) i s ^ 2 ≤ 1 := by
      obtain ⟨x, a, r, y⟩ := s
      cases θ <;> cases i <;> cases a <;> norm_num [off, c, win] <;> rw [abs_le] <;> constructor <;> linarith
    linarith
  · intro θ i; cases θ <;> cases i <;> simp [dotProduct]
  · intro θ i x a; cases θ <;> cases i <;> cases a <;> norm_num [c, win, dotProduct] <;> ring
  · intro θ x a; cases θ <;> cases a <;> norm_num [win, dotProduct]

/-- And the truth has to be learned: whatever is done, two acts already lose half against being told, over the two worlds together. -/
theorem must_learn (π) : (w true).mean π (tot Step.r) 2 [] false + (w false).mean π (tot Step.r) 2 [] false + 1 / 2
    ≤ (w true).mean (fun _ _ => true) (tot Step.r) 2 [] false + (w false).mean (fun _ _ => false) (tot Step.r) 2 [] false := by
  simp only [World.mean, World.step, tot_cons, tot_nil, w, Fintype.sum_bool, pays]
  cases π [] false <;> cases π _ true <;> cases π _ false <;> norm_num [win]
end Two

/-! ### 2. Randomised agents are covered, and the features assume nothing by themselves -/

section Randomised
variable {X A O : Type*} [Fintype O] [Fintype A] [Nonempty A] (w : World X A O)

/-- The mean under an agent that draws its act from `ρ R x`. -/
def meanR (ρ : List (Step X A) → X → A → ℝ) (F : List (Step X A) → ℝ) : ℕ → List (Step X A) → X → ℝ
  | 0, R, _ => F R
  | n + 1, R, x => ∑ a, ρ R x a * ∑ o, w.p x a o * meanR ρ F n (w.step x a o :: R) (w.next x a o)

def best (F : List (Step X A) → ℝ) : ℕ → List (Step X A) → X → ℝ
  | 0, R, _ => F R
  | n + 1, R, x => univ.sup' univ_nonempty fun a => ∑ o, w.p x a o * best F n (w.step x a o :: R) (w.next x a o)

/-- For each agent that draws lots there is one that doesn't and makes no less, so `∀ π` in the theorems covers both. -/
theorem randomised_covered (ρ : List (Step X A) → X → A → ℝ) (h0 : ∀ R x a, 0 ≤ ρ R x a) (h1 : ∀ R x, ∑ a, ρ R x a = 1) (F : List (Step X A) → ℝ) (N : ℕ) :
    ∃ π, ∀ n R x, R.length + n = N → meanR w ρ F n R x ≤ w.mean π F n R x := by
  have pickA : ∀ n R x, ∃ a, best w F (n + 1) R x = ∑ o, w.p x a o * best w F n (w.step x a o :: R) (w.next x a o) := fun n R x => by
    obtain ⟨a, -, ha⟩ := exists_mem_eq_sup' (s := (univ : Finset A)) univ_nonempty fun a => ∑ o, w.p x a o * best w F n (w.step x a o :: R) (w.next x a o)
    exact ⟨a, ha⟩
  choose g hg using pickA
  have up : ∀ n R x, meanR w ρ F n R x ≤ best w F n R x := by
    intro n
    induction n with
    | zero => intro R x; exact le_rfl
    | succ n ih =>
      intro R x
      have : ∀ a, ∑ o, w.p x a o * meanR w ρ F n (w.step x a o :: R) (w.next x a o) ≤ best w F (n + 1) R x := fun a =>
        (avg_le fun o => ih _ _).trans (le_sup' (fun a => ∑ o, w.p x a o * best w F n (w.step x a o :: R) (w.next x a o)) (mem_univ a))
      calc meanR w ρ F (n + 1) R x ≤ ∑ a, ρ R x a * best w F (n + 1) R x := sum_le_sum fun a _ => mul_le_mul_of_nonneg_left (this a) (h0 R x a)
        _ = _ := by rw [← sum_mul, h1, one_mul]
  refine ⟨fun R x => g (N - R.length - 1) R x, fun n => ?_⟩
  have down : ∀ n R x, R.length + n = N → best w F n R x = w.mean (fun R x => g (N - R.length - 1) R x) F n R x := by
    intro n
    induction n with
    | zero => intro R x _; rfl
    | succ n ih =>
      intro R x hn
      have e : N - R.length - 1 = n := by omega
      rw [hg]; simp only [World.mean, e]
      exact sum_congr rfl fun o _ => by rw [ih _ _ (by simp only [List.length_cons]; omega)]
  exact fun R x hn => (up n R x).trans (down n R x hn).le
end Randomised

/-- One feature per claim always does, so the features are no assumption, only a count that never exceeds the number of claims. -/
theorem features_free {X A ι κ : Type*} [Fintype ι] [DecidableEq ι] (c : Claims X A ι κ) (T : ι → κ) {E : ℝ} (hE : ∀ i x a, (c.q i x a - c.h (T i) x a) ^ 2 ≤ E ^ 2) :
    ∃ (f : X → A → ι → ℝ) (W : ι → ι → ℝ), (∀ i, W i ⬝ᵥ W i ≤ 1) ∧ (∀ i x a, c.q i x a - c.h (T i) x a = f x a ⬝ᵥ W i) ∧ ∀ x a, f x a ⬝ᵥ f x a ≤ Fintype.card ι * E ^ 2 := by
  refine ⟨fun x a i => c.q i x a - c.h (T i) x a, fun i => Pi.single i 1, fun i => by simp, fun i x a => by simp, fun x a => ?_⟩
  calc _ = ∑ i, (c.q i x a - c.h (T i) x a) ^ 2 := by simp only [dotProduct, pow_two]
    _ ≤ ∑ _i : ι, E ^ 2 := sum_le_sum fun i _ => hE i x a
    _ = _ := by simp

/-! ### 3. `hr` is not needed: large misses are few -/

section Rough
variable {X A O ι κ : Type*} [Fintype O] {w : World X A O} {c : Claims X A ι κ} {T : ι → κ} {b D E lam : ℝ} [Fintype ι] [Nonempty ι]

lemma err_le (hb : 0 < b) (hE0 : 0 ≤ E) (hlam : 0 < lam) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) (W : New c T b) (hE : ∀ i s, off c T (c.own i) i s ≤ E) :
    ∀ R, Always c T b R → err c T b R ≤ R.length * (31 / 2 * b * lam) + (3 / 4 / lam + 2 * E) * W.learned R
  | [], _ => by simp [err, New.learned]
  | s :: R, h => by
    have ih := err_le hb hE0 hlam hi₀ W hE R h.2
    have h30 := (cur_spec hb.le hi₀ R h.2).1
    have hu := W.pos R s.x s.a
    have hw := W.wide (c.cur b R) R s
    have hEs := hE (c.cur b R) s
    set u := W.u R s.x s.a
    have hlog := Real.le_log_one_add_of_nonneg hu
    simp only [err, New.learned, List.length_cons]
    push_cast
    set e := off c T (c.own (c.cur b R)) (c.cur b R) s
    set l := Real.log (1 + u)
    have h1 : e ^ 2 ≤ 31 * b * u := hw.trans (mul_le_mul_of_nonneg_right (by linarith) hu)
    have hl0 : 0 ≤ l := Real.log_nonneg (by linarith)
    have hc : 0 ≤ 3 / 4 / lam := by positivity
    have hd : 0 ≤ 31 / 2 * b * lam := by positivity
    have key : e ≤ 31 / 2 * b * lam + (3 / 4 / lam + 2 * E) * l := by
      rcases le_total u 1 with hu1 | hu1
      · have hl : u ≤ 3 / 2 * l := by
          have : 2 / 3 * u ≤ 2 * u / (u + 2) := by rw [le_div_iff₀ (by linarith)]; nlinarith
          linarith
        have h2 : e ≤ 31 / 2 * b * lam + u / (2 * lam) := by
          have : 2 * lam * e ≤ 31 * b * lam ^ 2 + u := by
            have h3 : (2 * lam * e) ^ 2 ≤ (31 * b * lam ^ 2 + u) ^ 2 := by
              nlinarith [sq_nonneg (31 * b * lam ^ 2 - u), mul_le_mul_of_nonneg_left h1 (by positivity : 0 ≤ 4 * lam ^ 2)]
            exact le_trans (le_abs_self _) (abs_le_of_sq_le_sq h3 (by positivity))
          rw [← mul_le_mul_iff_right₀ (by positivity : 0 < 2 * lam)]
          calc _ ≤ _ := this
            _ = _ := by field_simp
        have h4 : u / (2 * lam) ≤ 3 / 4 / lam * l := by
          rw [div_le_iff₀ (by positivity)]
          calc u ≤ 3 / 2 * l := hl
            _ = _ := by field_simp; ring
        have : 0 ≤ 2 * E * l := by positivity
        linarith
      · have hl : 1 / 2 ≤ l := by
          have : 1 / 2 ≤ 2 * u / (u + 2) := by rw [le_div_iff₀ (by linarith)]; linarith
          linarith
        have := mul_le_mul_of_nonneg_left hl hE0
        have : 0 ≤ 3 / 4 / lam * l := by positivity
        linarith
    linarith

variable [Fintype κ]

/-- `one_life` without `hr`: `b` has to cover chance alone, not the largest miss. `lam` is free and not seen by the rule; the best one gives `√(46.5 N b J)`. -/
theorem one_life_rough (hT : Closed w c T) {i₀ : ι} (hi₀ : T i₀ = c.own i₀) {B M J : ℝ} (hB : 0 < B) (hM0 : 0 ≤ M) (hb : 0 < b) (hE0 : 0 ≤ E) (hlam : 0 < lam)
    (hl : ∀ i x a o, |luck c T i (w.step x a o)| ≤ B)
    (hD : ∀ i x y, c.v i x - c.v i y ≤ D) (hM : ∀ x a o, c.rate i₀ - w.pay x a o ≤ M) (hE : ∀ i s, off c T (c.own i) i s ≤ E)
    (W : New c T b) (N : ℕ) (hJ : ∀ R : List (Step X A), R.length = N → W.learned R ≤ J) (x₀ : X) (π : List (Step X A) → X → A) :
    w.mean π (tot Step.r) N [] x₀ - w.mean (c.rule b) (tot Step.r) N [] x₀
      ≤ D * (2 * J + 6) + (N * (31 / 2 * b * lam) + (3 / 4 / lam + 2 * E) * J) + N * (M + B) * (2 * Fintype.card ι * Fintype.card κ * Real.exp (-b / (4 * B ^ 2))) := by
  have hD0 : 0 ≤ D := by simpa using hD i₀ x₀ x₀
  have up := no_more hT hi₀ π (m := c.v i₀ x₀ - D) (fun y => by linarith [hD i₀ x₀ y]) N [] x₀
  have low : ∀ R x, R.length = N → w.Lived (c.rule b) x₀ R x →
      N * c.rate i₀ + -(D * (2 * J + 5) + (N * (31 / 2 * b * lam) + (3 / 4 / lam + 2 * E) * J)) + (-1 * lucks c T b R + -(N * (M + B)) * misled c T b R) ≤ tot Step.r R := by
    intro R x hn hR
    have hsum : ∀ R : List (Step X A), tot (fun s => c.rate i₀ - s.r) R = R.length * c.rate i₀ - tot Step.r R := by
      intro R
      induction R with
      | nil => simp
      | cons s R ih => simp only [tot_cons, ih, List.length_cons]; push_cast; ring
    have hJ0 : 0 ≤ J := (learned_nonneg W R).trans (hJ R hn)
    have hc : 0 ≤ 3 / 4 / lam + 2 * E := by positivity
    by_cases h : Always c T b R
    · obtain ⟨y, hy⟩ := short_le hb hi₀ hD R x h hR
      have h1 := hD (c.cur b R) x y
      have h2 := mul_le_mul_of_nonneg_left ((wrong_le' hb hi₀ W h).trans (by linarith [hJ R hn] : _ ≤ 2 * J + 4)) hD0
      have h3 := err_le hb hE0 hlam hi₀ W hE R h
      have h4 := mul_le_mul_of_nonneg_left (hJ R hn) hc
      rw [hsum, hn] at hy
      rw [hn] at h3
      simp only [misled, ite_eq_left h]
      linarith
    · have hpt : ∀ R x, w.Lived (c.rule b) x₀ R x → tot (fun s => c.rate i₀ - s.r) R - lucks c T b R ≤ R.length * (M + B) := by
        intro R
        induction R with
        | nil => intro x _; simp [lucks]
        | cons s R ih =>
          rintro x ⟨hR, o, hs, -⟩
          have h1 := ih _ hR
          have h2 : c.rate i₀ - s.r ≤ M := by rw [hs]; exact hM _ _ _
          have h3 := (abs_le.1 (hs ▸ hl (c.cur b R) s.x (c.rule b R s.x) o : |luck c T (c.cur b R) s| ≤ B)).1
          simp only [tot_cons, lucks, List.length_cons]; push_cast; linarith
      have h1 := hpt R x hR
      rw [hsum, hn] at h1
      have h2 : 0 ≤ D * (2 * J + 5) := by positivity
      have h3 : 0 ≤ N * (31 / 2 * b * lam) + (3 / 4 / lam + 2 * E) * J := by positivity
      simp only [misled, ite_eq_right h]
      linarith
  have h := mean_le N low N [] x₀ (by simp) rfl
  rw [mean_add, mean_const, mean_add, mean_mul, mean_mul, lucks_mean hT] at h
  have hbad := misled_le (b := b) hT hB hl (c.rule b) N [] x₀ trivial
  rw [bets_nil] at hbad
  simp only [lucks, tot_nil] at h up
  have := mul_le_mul_of_nonneg_left hbad (by positivity : 0 ≤ N * (M + B))
  linarith
end Rough

/-! ### 4. One spread for each feature is really lost -/

namespace Doors
variable {ι : Type*} [Fintype ι] [DecidableEq ι] (D : ℝ)

/-- At home (`false`) one of the doors is right. A wrong one leads down, where the next act pays `-D` and leads home. No chance at all. -/
def w (θ : ι) : World Bool ι Unit where
  p _ _ _ := 1
  pay x _ _ := if x then -D else 0
  next x a _ := if x then false else if a = θ then false else true
  pos _ _ _ := zero_le_one
  one _ _ := by simp

/-- Claim `i`: door `i` is right. One reading per claim is enough. -/
def c (hD : 0 ≤ D) : Claims Bool ι ι ι where
  q i x a := if x then -D else if a = i then 0 else -D
  rate _ := 0
  act i _ := i
  top i x a := by cases x <;> simp; split_ifs <;> linarith
  h i x a := if x then -D else if a = i then 0 else -D
  own := id
  own_eq _ _ _ := rfl

lemma closed (hD : 0 ≤ D) (θ : ι) : Closed (w D θ) (c D hD) fun _ => θ := by
  intro i x a
  cases x <;> by_cases h : a = θ <;> simp [w, c, Claims.target, Claims.v, World.step, h]

lemma spread (hD : 0 ≤ D) (i : ι) (x y : Bool) : (c D hD).v i x - (c D hD).v i y ≤ D := by
  cases x <;> cases y <;> simp [c, Claims.v, hD]

/-- What a claim is off by is linear in one feature per door. -/
lemma feature (hD : 0 ≤ D) (θ i : ι) (x : Bool) (a : ι) : (c D hD).q i x a - (c D hD).h θ x a
    = (fun j => if x then 0 else if a = j then D else 0) ⬝ᵥ ((Pi.single i 1 : ι → ℝ) - Pi.single θ 1) := by
  rw [dotProduct_sub, dotProduct_single, dotProduct_single]
  cases x <;> simp [c]
  split_ifs <;> ring

lemma told (hD : 0 ≤ D) (θ : ι) : ∀ n R, (w D θ).mean (fun _ _ => θ) (tot Step.r) n R false = tot Step.r R
  | 0, _ => rfl
  | n + 1, R => by simp [World.mean, w, World.step] ; simpa [w] using (told hD θ n (⟨false, θ, 0, false⟩ :: R)).trans (by simp)

lemma no_gain (hD : 0 ≤ D) (θ : ι) (π) : ∀ n R x, (w D θ).mean π (tot Step.r) n R x ≤ tot Step.r R
  | 0, _, _ => le_rfl
  | n + 1, R, x => by
    simp only [World.mean, univ_unique, sum_singleton]
    rw [show (w D θ).p x (π R x) default = 1 from rfl, one_mul]
    refine (no_gain hD θ π n _ _).trans ?_
    rw [tot_cons]
    have : ((w D θ).step x (π R x) default).r ≤ 0 := by cases x <;> simp [w, World.step, hD]
    linarith

lemma lose (hD : 0 ≤ D) (π) : ∀ (m : ℕ) (S : Finset ι), #S = m → ∀ n R, 2 * m ≤ n →
    ∑ θ ∈ S, (w D θ).mean π (tot Step.r) n R false ≤ #S * tot Step.r R - D * (#S * (#S - 1) / 2)
  | 0, S, hS, n, R, _ => by rw [card_eq_zero.1 hS]; simp
  | m + 1, S, hS, n, R, hn => by
    obtain ⟨n, rfl⟩ : ∃ k, n = k + 2 := ⟨n - 2, by omega⟩
    set a := π R false with ha
    set R' : List (Step Bool ι) := ⟨true, π (⟨false, a, 0, true⟩ :: R) true, -D, false⟩ :: ⟨false, a, 0, true⟩ :: R with hR'
    have wrong : ∀ θ, θ ≠ a → (w D θ).mean π (tot Step.r) (n + 2) R false = (w D θ).mean π (tot Step.r) n R' false := fun θ h => by
      simp only [World.mean, univ_unique, sum_singleton, w, World.step, one_mul, ← ha, ite_eq_right (Ne.symm h), ite_true, Bool.false_eq_true, ite_false, hR']
    have hR'' : tot Step.r R' = tot Step.r R - D := by simp [hR']; ring
    by_cases h : a ∈ S
    · have hc : #(S.erase a) = m := by rw [card_erase_of_mem h, hS]; rfl
      rw [← add_sum_erase S _ h, sum_congr rfl fun θ hθ => wrong θ (ne_of_mem_erase hθ)]
      have h1 := lose hD π m (S.erase a) hc n R' (by omega)
      have h2 := no_gain D hD a π (n + 2) R false
      rw [hc, hR''] at h1
      rw [hS]; push_cast; nlinarith
    · -- a door known to be wrong is a loss in every world left
      obtain ⟨t, ht⟩ : S.Nonempty := card_pos.1 (by omega)
      have hc : #(S.erase t) = m := by rw [card_erase_of_mem ht, hS]; rfl
      rw [← add_sum_erase S _ ht, sum_congr rfl fun θ hθ => wrong θ fun e => h (e ▸ mem_of_mem_erase hθ)]
      have h1 := lose hD π m (S.erase t) hc n R' (by omega)
      have h2 := no_gain D hD t π (n + 2) R false
      rw [hc, hR''] at h1
      rw [hS]; push_cast; nlinarith

/-- With `d` doors equally likely, every agent, the Bayes-optimal one too, loses at least `D (d - 1) / 2` against being told. -/
theorem spread_per_feature_lost (hD : 0 ≤ D) (π : List (Step Bool ι) → Bool → ι) (N : ℕ) (hN : 2 * Fintype.card ι ≤ N) :
    D * (Fintype.card ι * (Fintype.card ι - 1) / 2) ≤ ∑ θ, ((w D θ).mean (fun _ _ => θ) (tot Step.r) N [] false - (w D θ).mean π (tot Step.r) N [] false) := by
  have h := lose D hD π (Fintype.card ι) univ card_univ N [] hN
  simp only [sum_sub_distrib, told D hD, tot_nil, card_univ, mul_zero, sum_const_zero] at h ⊢
  linarith
end Doors

/-! ### 5. The square root is really lost -/

namespace Coin
variable (e : ℝ)
/-- Two acts, one state. Act `θ` pays one with chance `1/2 + e`, the other with chance `1/2 - e`. -/
noncomputable def w (h0 : 0 ≤ e) (h1 : e ≤ 1 / 2) (θ : Bool) : World Unit Bool Bool where
  p _ a o := if a = θ then (if o then 1 / 2 + e else 1 / 2 - e) else (if o then 1 / 2 - e else 1 / 2 + e)
  pay _ _ o := if o then 1 else 0
  next _ _ _ := ()
  pos _ a o := by split_ifs <;> linarith
  one _ a := by by_cases h : a = θ <;> simp [h] <;> ring

noncomputable def s : ℕ → ℝ
  | 0 => 0
  | n + 1 => 1 + (1 - 4 * e ^ 2) * s n

lemma s_nonneg (h : 4 * e ^ 2 ≤ 1) : ∀ n, 0 ≤ s e n
  | 0 => le_rfl
  | n + 1 => by have := mul_nonneg (by linarith : 0 ≤ 1 - 4 * e ^ 2) (s_nonneg h n); simp only [s]; linarith

lemma s_ge (h : 4 * e ^ 2 ≤ 1) : ∀ n : ℕ, n * (1 - 4 * e ^ 2 * n) ≤ s e n
  | 0 => by simp [s]
  | n + 1 => by
    have := mul_le_mul_of_nonneg_left (s_ge h n) (by linarith : 0 ≤ 1 - 4 * e ^ 2)
    simp only [s]; push_cast
    nlinarith [sq_nonneg (4 * e ^ 2 * n), sq_nonneg e, mul_nonneg (sq_nonneg e) (Nat.cast_nonneg (α := ℝ) n)]

/-- One act leaves the two worlds this much alike. -/
lemma alike {p q : ℝ} (hp : 0 < p) (hq : 0 < q) (h0 : 0 ≤ e) (h1 : e < 1 / 2) :
    (1 - 4 * e ^ 2) * (p * q / (p + q)) ≤ p * (1 / 2 + e) * (q * (1 / 2 - e)) / (p * (1 / 2 + e) + q * (1 / 2 - e))
      + p * (1 / 2 - e) * (q * (1 / 2 + e)) / (p * (1 / 2 - e) + q * (1 / 2 + e)) := by
  have a1 : 0 < 1 / 2 - e := by linarith
  have a2 : 0 < 1 / 2 + e := by linarith
  have d1 : 0 < p * (1 / 2 + e) + q * (1 / 2 - e) := by positivity
  have d2 : 0 < p * (1 / 2 - e) + q * (1 / 2 + e) := by positivity
  have key : 4 / (p + q) ≤ 1 / (p * (1 / 2 + e) + q * (1 / 2 - e)) + 1 / (p * (1 / 2 - e) + q * (1 / 2 + e)) := by
    rw [div_add_div _ _ d1.ne' d2.ne', div_le_div_iff₀ (by positivity) (by positivity)]
    nlinarith [mul_nonneg (add_pos hp hq).le (sq_nonneg (e * (p - q)))]
  have hk : 0 ≤ p * q * ((1 / 2 + e) * (1 / 2 - e)) := by positivity
  have := mul_le_mul_of_nonneg_left key hk
  calc _ = p * q * ((1 / 2 + e) * (1 / 2 - e)) * (4 / (p + q)) := by ring
    _ ≤ _ := this
    _ = _ := by ring

lemma lose (h0 : 0 ≤ e) (h1 : e < 1 / 2) (π) : ∀ (n : ℕ) (R : List (Step Unit Bool)) (p q : ℝ), 0 < p → 0 < q →
    p * (w e h0 h1.le true).mean π (tot Step.r) n R () + q * (w e h0 h1.le false).mean π (tot Step.r) n R ()
      ≤ (p + q) * (tot Step.r R + n * (1 / 2 + e)) - 2 * e * (p * q / (p + q)) * s e n
  | 0, R, p, q, _, _ => by simp [World.mean, s]; linarith
  | n + 1, R, p, q, hp, hq => by
    have a1 : 0 < 1 / 2 - e := by linarith
    have a2 : 0 < 1 / 2 + e := by linarith
    have hs := s_nonneg e (by nlinarith) n
    have hH1 : p * q / (p + q) ≤ q := by rw [div_le_iff₀ (by positivity)]; nlinarith
    have hH2 : p * q / (p + q) ≤ p := by rw [div_le_iff₀ (by positivity)]; nlinarith
    simp only [World.mean, Fintype.sum_bool, w, World.step, s]
    push_cast
    cases ha : π R ()
    · have i1 := lose h0 h1 π n (⟨(), false, 1, ()⟩ :: R) (p * (1 / 2 - e)) (q * (1 / 2 + e)) (by positivity) (by positivity)
      have i2 := lose h0 h1 π n (⟨(), false, 0, ()⟩ :: R) (p * (1 / 2 + e)) (q * (1 / 2 - e)) (by positivity) (by positivity)
      have k := mul_le_mul_of_nonneg_left (alike e hp hq h0 h1) (by positivity : 0 ≤ 2 * e * s e n)
      have k2 := mul_le_mul_of_nonneg_left hH2 (by positivity : 0 ≤ 2 * e)
      simp only [w, World.step, tot_cons] at i1 i2
      simp only [ha, ite_true, ite_false, Bool.false_eq_true, reduceCtorEq] at i1 i2 ⊢
      nlinarith
    · have i1 := lose h0 h1 π n (⟨(), true, 1, ()⟩ :: R) (p * (1 / 2 + e)) (q * (1 / 2 - e)) (by positivity) (by positivity)
      have i2 := lose h0 h1 π n (⟨(), true, 0, ()⟩ :: R) (p * (1 / 2 - e)) (q * (1 / 2 + e)) (by positivity) (by positivity)
      have k := mul_le_mul_of_nonneg_left (alike e hp hq h0 h1) (by positivity : 0 ≤ 2 * e * s e n)
      have k2 := mul_le_mul_of_nonneg_left hH1 (by positivity : 0 ≤ 2 * e)
      simp only [w, World.step, tot_cons] at i1 i2
      simp only [ha, ite_true, ite_false, Bool.false_eq_true, reduceCtorEq] at i1 i2 ⊢
      nlinarith

lemma told (h0 : 0 ≤ e) (h1 : e ≤ 1 / 2) (θ : Bool) : ∀ n R, (w e h0 h1 θ).mean (fun _ _ => θ) (tot Step.r) n R () = tot Step.r R + n * (1 / 2 + e)
  | 0, R => by simp [World.mean]
  | n + 1, R => by
    have := told h0 h1 θ n
    simp only [World.mean, Fintype.sum_bool]
    simp only [w, World.step] at this ⊢
    simp only [this, tot_cons, ite_true, Bool.false_eq_true, ite_false]; push_cast; ring

/-- For every `N` there are two worlds, equally likely, with pay in `[0, 1]`, one state, so no spread at all, where every agent loses `√N / 12` against being told. -/
theorem root_lost (N : ℕ) (hN : 0 < N) : ∃ (e : ℝ) (h0 : 0 ≤ e) (h1 : e ≤ 1 / 2), ∀ π,
    √N / 12 ≤ ∑ θ, 1 / 2 * ((w e h0 h1 θ).mean (fun _ _ => θ) (tot Step.r) N [] () - (w e h0 h1 θ).mean π (tot Step.r) N [] ()) := by
  have hn : (1 : ℝ) ≤ N := by exact_mod_cast hN
  have hs : 1 ≤ √(N : ℝ) := Real.one_le_sqrt.2 hn
  have hq : √(N : ℝ) ^ 2 = N := Real.sq_sqrt (by linarith)
  -- `e = 1 / (3 √N)`
  have he : 1 / (3 * √(N : ℝ)) ≤ 1 / 3 := by rw [div_le_div_iff₀ (by positivity) (by norm_num)]; linarith
  refine ⟨1 / (3 * √N), by positivity, by linarith, fun π => ?_⟩
  set e := 1 / (3 * √(N : ℝ)) with hedef
  have h0 : 0 ≤ e := by positivity
  have hee : e ^ 2 * N = 1 / 9 := by rw [hedef, div_pow, mul_pow, hq]; field_simp; norm_num
  have heN : e * N = √N / 3 := by rw [hedef]; field_simp; rw [hq]
  have h := lose e h0 (by linarith) π N [] (1 / 2) (1 / 2) (by norm_num) (by norm_num)
  have h2 := s_ge e (by nlinarith) N
  have h3 : 5 / 9 * (N : ℝ) ≤ s e N := by nlinarith
  have h4 := mul_le_mul_of_nonneg_left h3 h0
  rw [Fintype.sum_bool, told, told]
  simp only [tot_nil] at h ⊢
  nlinarith
end Coin

/-! ### 6. Without the rate in the score -/

namespace NoRate
/-- Act `true` pays one, act `false` a half. Nothing is left to chance. -/
noncomputable def w : World Unit Bool Unit where
  p _ _ _ := 1
  pay _ a _ := if a then 1 else 1 / 2
  next _ _ _ := ()
  pos _ _ _ := zero_le_one
  one _ _ := by simp

/-- Claim `true` is the truth. Claim `false` says act `true` pays nothing. -/
noncomputable def c : Claims Unit Bool Bool (Option Bool) where
  q i _ a := if i then (if a then 0 else -1 / 2) else (if a then -1 / 2 else 0)
  rate i := if i then 1 else 1 / 2
  act i _ := i
  top i _ a := by cases i <;> cases a <;> norm_num
  h k _ a := match k with
    | some i => if i then (if a then 0 else -1 / 2) else (if a then -1 / 2 else 0)
    | none => if a then 1 / 2 else 0
  own := some
  own_eq _ _ _ := rfl

lemma closed : Closed w c fun i => if i then some true else none := by
  intro i x a; cases i <;> cases a <;> norm_num [w, c, Claims.target, Claims.v, World.step]

/-- A pick that has the least fault of all claims on every record, and never finds out: half of all pay is lost for good. -/
theorem least_fault_stays_wrong {b : ℝ} (hb : 0 ≤ b) : ∃ pick : List (Step Unit Bool) → Bool, (∀ R j, c.fault (pick R) R ≤ c.fault j R) ∧
    ∀ N : ℕ, w.mean (live c pick b) (tot Step.r) N [] () = N / 2 ∧ w.mean (fun _ _ => true) (tot Step.r) N [] () = N := by
  classical
  refine ⟨fun R => if c.fault false R ≤ c.fault true R then false else true, fun R j => ?_, fun N => ⟨?_, ?_⟩⟩
  · dsimp only; split_ifs with h <;> cases j <;> linarith
  · set pick : List (Step Unit Bool) → Bool := fun R => if c.fault false R ≤ c.fault true R then false else true with hpick
    have zero : ∀ i, c.fault i [] = 0 := fun i => by simp [Claims.fault, Claims.floor, Claims.miss]
    have h : ∀ n R, held c pick b R = (false, []) → c.miss (c.own false) false R = 0 → w.mean (live c pick b) (tot Step.r) n R () = tot Step.r R + n / 2 := by
      intro n
      induction n with
      | zero => intro R _ _; simp [World.mean]
      | succ n ih =>
        intro R hR hm
        have hl : live c pick b R () = false := by rw [live, hR]; rfl
        have hm' : c.miss (c.own false) false (w.step () false () :: R) = 0 := by
          simp only [Claims.miss, tot_cons] at hm ⊢; rw [hm]; norm_num [w, c, Claims.target, Claims.v, World.step]
        have hf : c.fault false (w.step () false () :: R) ≤ 0 := by
          rw [Claims.fault, hm', zero_sub, neg_nonpos]
          exact le_inf' _ _ fun k _ => tot_nonneg (fun _ => sq_nonneg _) _
        have hh : held c pick b (w.step () false () :: R) = (false, []) := by
          rw [held, hR]; simp only [zero]; rw [ite_eq_left (by linarith)]
        simp only [World.mean, univ_unique, sum_singleton, hl]
        have := ih _ hh hm'
        rw [show (default : Unit) = () from rfl, show w.next () false () = () from rfl, this, tot_cons]
        simp only [w, World.step]; push_cast; norm_num; ring
    have := h N [] (by simp [held, hpick, zero]) (by simp [Claims.miss])
    simpa using this
  · have h : ∀ (n : ℕ) R, w.mean (fun _ _ => true) (tot Step.r) n R () = tot Step.r R + n := by
      intro n
      induction n with
      | zero => intro R; simp [World.mean]
      | succ n ih =>
        intro R
        simp only [World.mean, univ_unique, sum_singleton]
        rw [show w.next () true default = () from rfl, ih, tot_cons]
        simp only [w, World.step]; push_cast; norm_num; ring
    simpa using h N []
end NoRate

/-! ### 7. With chance left in the error -/

namespace Plain
def z (s : Bool) : ℝ := if s then 10 else -10

/-- Home is `none`. Act `true` pays one and leads to `some` of two states by a fair coin; those pay `1 + 10` or `1 - 10` and lead home. Act `false` stays home and pays nothing. -/
noncomputable def w : World (Option Bool) Bool Bool where
  p _ _ _ := 1 / 2
  pay x a _ := match x with
    | none => if a then 1 else 0
    | some s => 1 + z s
  next x a o := match x with
    | none => if a then some o else none
    | some _ => none
  pos _ _ _ := by norm_num
  one _ _ := by simp

/-- Claim `true` is the truth. Claim `false` halves the worth of the two states and says to stay home. -/
noncomputable def c : Claims (Option Bool) Bool Bool (Option Bool) where
  q i x a := match x with
    | none => if i then (if a then 0 else -1) else 0
    | some s => if i then z s else z s / 2
  rate i := if i then 1 else 0
  act i _ := i
  top i x a := by cases x <;> cases i <;> cases a <;> norm_num
  h k x a := match k with
    | some i => (match x with
      | none => if i then (if a then 0 else -1) else 0
      | some s => if i then z s else z s / 2)
    | none => (match x with
      | none => if a then 1 else 0
      | some s => 1 + z s)
  own := some
  own_eq i x a := by cases x <;> rfl

lemma closed : Closed w c fun i => if i then some true else none := by
  intro i x a
  rcases x with _ | s
  · cases i <;> cases a <;> norm_num [w, c, z, Claims.target, Claims.v, World.step]
  · cases i <;> cases s <;> norm_num [w, c, z, Claims.target, Claims.v, World.step]

/-- How much more the truth's plain squared error is than the other claim's. -/
noncomputable def gap (R : List (Step (Option Bool) Bool)) : ℝ := c.miss (c.own true) true R - c.miss (c.own false) false R
/-- Acts other than staying home. -/
def out : List (Step (Option Bool) Bool) → ℝ := tot fun s => if s.x = none ∧ s.a = false then 0 else 1

lemma gap_home (R : List (Step (Option Bool) Bool)) (a o : Bool) : gap (w.step none a o :: R) = gap R + if a then (if o then 64 else 84) else 0 := by
  simp only [gap, Claims.miss, tot_cons]
  cases a <;> cases o <;> norm_num [w, c, z, Claims.target, Claims.v, World.step] <;> ring

lemma gap_out (R : List (Step (Option Bool) Bool)) (s a o : Bool) : gap (w.step (some s) a o :: R) = gap R - if s then 36 else 16 := by
  simp only [gap, Claims.miss, tot_cons]
  cases s <;> norm_num [w, c, z, Claims.target, Claims.v, World.step] <;> ring

lemma stays {η : ℝ} (hη : 0 < η) {pick : List (Step (Option Bool) Bool) → Bool}
    (hp : ∀ R j, c.rate j - η * c.miss (c.own j) j R ≤ c.rate (pick R) - η * c.miss (c.own (pick R)) (pick R) R) : ∀ n R x,
    (match x with | none => 14 * out R ≤ gap R ∧ out R ≤ 1 / (14 * η) + 2 | some _ => 14 * (out R - 1) + 64 ≤ gap R ∧ out R ≤ 1 / (14 * η) + 1) →
    w.mean (fun R x => c.act (pick R) x) (tot Step.r) n R x ≤ tot Step.r R + (match x with | none => 0 | some s => z s) + 10 + (1 / (14 * η) + 2 - out R)
  | 0, R, none, h => by simp only [World.mean]; linarith [h.2]
  | 0, R, some s, h => by
    have : -10 ≤ z s := by cases s <;> norm_num [z]
    simp only [World.mean] at h ⊢; linarith [h.2]
  | n + 1, R, some s, h => by
    simp only [] at h
    set a := pick R
    have ho : ∀ o, out (w.step (some s) a o :: R) = out R + 1 := fun o => by simp [out, w, World.step]; ring
    have ih : ∀ o, _ := fun o => stays hη hp n (w.step (some s) a o :: R) none (by
      simp only []; rw [gap_out, ho]; constructor
      · split_ifs <;> linarith [h.1]
      · linarith [h.2])
    have e : ∀ o, tot Step.r (w.step (some s) a o :: R) = tot Step.r R + 1 + z s := fun o => by simp [w, World.step]; ring
    simp only [ho, e] at ih
    simp only [World.mean, Fintype.sum_bool]
    have i1 := ih true
    have i2 := ih false
    simp only [show ∀ o, w.next (some s) (c.act (pick R) (some s)) o = none from fun _ => rfl, show ∀ x, w.p x (c.act (pick R) x) = fun _ => 1 / 2 from fun _ => rfl]
    change 1 / 2 * w.mean _ _ n (w.step (some s) a true :: R) none + 1 / 2 * w.mean _ _ n (w.step (some s) a false :: R) none ≤ _
    linarith
  | n + 1, R, none, h => by
    simp only [] at h
    simp only [World.mean, Fintype.sum_bool]
    simp only [show ∀ x, w.p x (c.act (pick R) x) = fun _ => 1 / 2 from fun _ => rfl, show c.act (pick R) none = pick R from rfl]
    cases ha : pick R
    · have ih : ∀ o, _ := fun o => stays hη hp n (w.step none false o :: R) none (by
        simp only []; rw [gap_home, show out (w.step none false o :: R) = out R by simp [out, w, World.step]]; simpa using h)
      simp only [show ∀ o, out (w.step none false o :: R) = out R from fun o => by simp [out, w, World.step], show ∀ o, tot Step.r (w.step none false o :: R) = tot Step.r R from fun o => by simp [w, World.step]] at ih
      have i1 := ih true
      have i2 := ih false
      simp only [show ∀ o, w.next none false o = none from fun _ => rfl, show ∀ o, w.p none false o = 1 / 2 from fun _ => rfl]
      linarith
    · have hs := hp R false
      rw [ha] at hs
      have hg : 14 * η * out R ≤ 1 := by
        have : η * gap R ≤ 1 := by simp only [gap]; norm_num [c] at hs ⊢; linarith
        nlinarith [mul_le_mul_of_nonneg_left h.1 hη.le]
      have hg' : out R ≤ 1 / (14 * η) := by rw [le_div_iff₀ (by positivity)]; linarith
      have ho : ∀ o, out (w.step none true o :: R) = out R + 1 := fun o => by simp [out, w, World.step]; ring
      have ih : ∀ o, _ := fun o => stays hη hp n (w.step none true o :: R) (some o) (by
        simp only []; rw [gap_home, ho]; constructor
        · simp only [ite_true]; split_ifs <;> linarith [h.1]
        · linarith)
      have e : ∀ o, tot Step.r (w.step none true o :: R) = tot Step.r R + 1 := fun o => by simp [w, World.step]; ring
      simp only [ho, e] at ih
      have i1 := ih true
      have i2 := ih false
      simp only [show ∀ o, w.next none true o = some o from fun _ => rfl, show ∀ o, w.p none true o = 1 / 2 from fun _ => rfl]
      norm_num [z] at i1 i2 ⊢
      linarith

/-- Rate less `η` times the plain squared error, any `η`: in this world, closed for these claims and with the truth among them, the learner makes a bounded sum in its whole life. -/
theorem chance_left_in {η : ℝ} (hη : 0 < η) {pick : List (Step (Option Bool) Bool) → Bool}
    (hp : ∀ R j, c.rate j - η * c.miss (c.own j) j R ≤ c.rate (pick R) - η * c.miss (c.own (pick R)) (pick R) R) (N : ℕ) :
    w.mean (fun R x => c.act (pick R) x) (tot Step.r) N [] none ≤ 12 + 1 / (14 * η) := by
  have := stays hη hp N [] none (by simp only []; refine ⟨by simp [out, gap, Claims.miss], ?_⟩; simp only [out, tot_nil]; positivity)
  simp only [out, tot_nil] at this; linarith

/-- The one that lives by the truth makes one for each act. -/
theorem truth_makes : ∀ (n : ℕ) R x, w.mean (fun _ _ => true) (tot Step.r) n R x = tot Step.r R + n + (match x with | none => 0 | some s => if n = 0 then 0 else z s)
  | 0, R, none => by simp [World.mean]
  | 0, R, some s => by simp [World.mean]
  | n + 1, R, some s => by
    simp only [World.mean, Fintype.sum_bool, show ∀ o, w.next (some s) true o = none from fun _ => rfl, truth_makes n]
    simp only [w, World.step, tot_cons]; push_cast; simp; ring
  | n + 1, R, none => by
    simp only [World.mean, Fintype.sum_bool, show ∀ o, w.next none true o = some o from fun _ => rfl, truth_makes n]
    simp only [w, World.step, tot_cons]; push_cast; split_ifs <;> norm_num [z] <;> ring
end Plain

end Checks
end UntilWrong
end Bamdp

#print axioms Bamdp.UntilWrong.Checks.Two.instance_any_prior
#print axioms Bamdp.UntilWrong.Checks.Two.must_learn
#print axioms Bamdp.UntilWrong.Checks.randomised_covered
#print axioms Bamdp.UntilWrong.Checks.features_free
#print axioms Bamdp.UntilWrong.Checks.one_life_rough
#print axioms Bamdp.UntilWrong.Checks.Doors.spread_per_feature_lost
#print axioms Bamdp.UntilWrong.Checks.Coin.root_lost
#print axioms Bamdp.UntilWrong.Checks.NoRate.least_fault_stays_wrong
#print axioms Bamdp.UntilWrong.Checks.Plain.chance_left_in
#print axioms Bamdp.UntilWrong.Checks.Plain.truth_makes
