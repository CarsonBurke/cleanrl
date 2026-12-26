import BamdpWriteRule
import BamdpLoops

/-!
# A high start as the only thing built in

Claims start high, are lowered only by what came, and acts are best by them. No bonus, no width, no chance in the acts. The world is without chance and the pay is shown without noise. `κ` puts acts at latents into classes; claims are shared within a class, not between classes. `U` is any worth that can be had, `best` the most that `n` acts can pay.

**What it costs.**
* `stock`: all that claims were above what came, over the whole life, is paid out of the height of the first claims: `cap` once for each class.
* `stream`: one stream, discounted, never reset. Two things are asked, both of claims and record alone: what was tried is remembered (`Remembers`, up to `z`), and nothing is lowered that nothing like it was tried (`Unspilled`, up to `u`). Then the loss is at most `cap` for each class and `z + u + ζ` an act, `ζ` by how much worth differs within a class.
* `learner_loss`: such a learner written out, pay plus next claim as its target. At most `(1 + γ) cap` a class, `γ cap` a cut, `ζ` an act. `learner_fair`: it sees of the world only what its own acts did.
* `episodes`, `episodes_loss`: the same for episodes of `T` acts and their whole pay, claims kept apart for each number of acts left. `cap n` for each class and each `n`, so about `T² H / 2` a class.

**Off the way.** `stays_high`: claims that start high and spill nothing stay above the truth everywhere, also where the life never goes. So what isn't seen needn't be bounded. What takes its place is that claims at untried acts haven't fallen, and that can be read off.

**Where it fails.**
* `spill`: keys that overlap. For every start, however high, there is a world without noise where one right write lowers the claim of the better act, untried, below the worse one's, and nothing is ever written again.
* `unshown`, `practice_price`: what shows only at the `n`-th try. A learner that finds each such way where it alone is good spends `n` tries on every way where none is.
* `lasts`: if the latent doesn't show how far practice has come, all tries lower one claim. It survives `k` full tries only if `k α (1 - γ) ≤ log (1 + h (1 - γ) / c)`: `h` the start, `c` the cost of a try, `α` the share written, `γ` the discount.

**The write for claims of worth.**
* `only_rule_sure`: `BamdpWriteRule.only_rule` also without noise.
* `worth_key`: the error of pay plus next claim is what the memory is wrong by at the *difference* `x - γ x'` of the two keys, less `γ` times what the next act falls short of the best. The right write is along the doubt at that difference.

What it does not say.
* No noise and no chance anywhere. One unlucky draw written in full can push a claim below the truth, and a greedy learner doesn't come back (by hand).
* A high start and a belief without foreseeable writes don't go together: here most writes at first tries are downward, by design. The loss is against the best that knows the world, so also against Bayes, but nothing says it is near Bayes for a given prior.
* Classes are given. For keys that overlap one needs the highest claim that the record permits (`BamdpTrips`), not one write.
* `stream` compares with `(1 - γ) U` at the latents the learner itself came to. A worse place that it got itself into isn't counted; `episodes` has no such gap within an episode.
* Not new: high first claims (Koenig and Simmons; Even-Dar and Mansour), aggregated states (Dong, Van Roy, Zhou), exact propagation of claims without chance (Wen, Van Roy), errors of worth as differences of keys (Engel and others; Geist, Pietquin).
-/

set_option linter.unusedSectionVars false
open Matrix
namespace Bamdp
namespace HighStart
open Finset

/-! ### The stock -/

/-- **Every disappointment is paid out of the height of the first claims.** Claims of finitely many classes; a claim is never above `cap`, nor by more than `z` above what an earlier try of its class showed. Then all that claims were above what came adds up to at most `cap` once for each class, and `z` a try. -/
lemma stock {C : Type*} [Fintype C] [DecidableEq C] (κ : ℕ → C) (claim came : ℕ → ℝ) {cap z : ℝ} (hcap : 0 ≤ cap) (hz : 0 ≤ z) (h0 : ∀ t, 0 ≤ came t) (h1 : ∀ t, claim t ≤ cap) (h2 : ∀ t, ∀ i < t, κ i = κ t → claim t ≤ came i + z) (N : ℕ) :
    ∑ t ∈ range N, (claim t - came t) ≤ Fintype.card C * cap + N * z := by
  let L : ℕ → C → ℝ := fun t => Nat.rec (fun _ => cap) (fun t l c => if κ t = c then min (l c) (came t + z) else l c) t
  have Ls : ∀ t c, L (t + 1) c = if κ t = c then min (L t c) (came t + z) else L t c := fun _ _ => rfl
  have L0 : ∀ t c, 0 ≤ L t c := fun t => by
    induction t with
    | zero => exact fun _ => hcap
    | succ t ih => intro c; rw [Ls]; split_ifs; exacts [le_min (ih c) (add_nonneg (h0 t) hz), ih c]
  have L1 : ∀ t, ∀ j ≤ t, claim t ≤ L j (κ t) := fun t j => by
    induction j with
    | zero => exact fun _ => h1 t
    | succ j ih => intro hj; rw [Ls]; split_ifs with h; exacts [le_min (ih (by omega)) (h2 t j hj h), ih (by omega)]
  have main : ∀ N : ℕ, ∑ t ∈ range N, (claim t - came t) + ∑ c, L N c ≤ Fintype.card C * cap + N * z := fun N => by
    induction N with
    | zero => simp [L]
    | succ N ih =>
      have e : ∑ c, L N c - ∑ c, L (N + 1) c = L N (κ N) - min (L N (κ N)) (came N + z) := by
        rw [← sum_sub_distrib, sum_eq_single (κ N) (fun c _ hc => by rw [Ls, ite_eq_right hc.symm, sub_self]) (fun h => absurd (mem_univ _) h), Ls, ite_eq_left rfl]
      have h3 := L1 N N le_rfl
      have h4 := min_le_right (L N (κ N)) (came N + z)
      rw [sum_range_succ]; push_cast; linarith
  linarith [main N, sum_nonneg fun c (_ : c ∈ univ) => L0 N c]

section World
variable {S A C : Type*} [Fintype A] [Nonempty A] [Fintype C] [DecidableEq C] {f : S → A → S} {r : S → A → ℝ} {γ H : ℝ}

/-- The claim at a latent: that of its best act. -/
noncomputable def top (Q : S → A → ℝ) (s : S) : ℝ := univ.sup' univ_nonempty (Q s)

lemma le_top (Q : S → A → ℝ) (s : S) (a : A) : Q s a ≤ top Q s := le_sup' (Q s) (mem_univ a)
lemma top_le {Q : S → A → ℝ} {s : S} {x : ℝ} (h : ∀ a, Q s a ≤ x) : top Q s ≤ x := sup'_le _ _ fun a _ => h a

/-! ### One stream, never reset -/

/-- What came of the act at time `t`: its pay, and the claim where it led. -/
noncomputable def came (f : S → A → S) (r : S → A → ℝ) (γ : ℝ) (Q : ℕ → S → A → ℝ) (s : ℕ → S) (a : ℕ → A) (t : ℕ) : ℝ := r (s t) (a t) + γ * top (Q t) (f (s t) (a t))

/-- **Nothing is lowered that wasn't tried.** At all times a claim is where it started, or something like it was tried and the claim is no lower than what that showed; up to `u`. This is a property of the claims and the record alone. -/
def Unspilled (κ : S → A → C) (cap u : ℝ) (Q : ℕ → S → A → ℝ) (s : ℕ → S) (a : ℕ → A) (y : ℕ → ℝ) : Prop :=
  ∀ t x b, cap - u ≤ Q t x b ∨ ∃ i < t, κ x b = κ (s i) (a i) ∧ y i - u ≤ Q t x b

/-- **What was tried is remembered**: no claim is above the start, nor by more than `z` above what a try of something like it showed. Of claims and record alone too. -/
def Remembers (κ : S → A → C) (cap z : ℝ) (Q : ℕ → S → A → ℝ) (s : ℕ → S) (a : ℕ → A) (y : ℕ → ℝ) : Prop :=
  ∀ t x b, Q t x b ≤ cap ∧ ∀ i < t, κ (s i) (a i) = κ x b → Q t x b ≤ y i + z

/-- **Off the way.** `U` is a worth that can be had: at each latent some act makes it good by its pay and the worth where it leads. If acts of one class are of equal worth up to `ζ`, claims that start high and are unspilled stay above `U` everywhere, also where the life never goes, up to `(u + ζ) / (1 - γ)`. -/
theorem stays_high {κ : S → A → C} {Q : ℕ → S → A → ℝ} {s : ℕ → S} {a : ℕ → A} {U : S → ℝ} {cap u ζ : ℝ} (hγ : 0 ≤ γ) (hγ1 : γ < 1) (hu : 0 ≤ u) (hζ : 0 ≤ ζ) (hU : ∀ x, U x ≤ top (fun x b => r x b + γ * U (f x b)) x) (hcap : ∀ x b, r x b + γ * U (f x b) ≤ cap)
    (even : ∀ x b x' b', κ x b = κ x' b' → r x b + γ * U (f x b) ≤ r x' b' + γ * U (f x' b') + ζ) (sp : Unspilled κ cap u Q s a (came f r γ Q s a)) : ∀ t x, U x ≤ top (Q t) x + (u + ζ) / (1 - γ) := by
  have h1 : 0 < 1 - γ := by linarith
  set e := (u + ζ) / (1 - γ) with he
  have e1 : e = γ * e + u + ζ := by have : e * (1 - γ) = u + ζ := div_mul_cancel₀ _ h1.ne'
                                    linarith
  have e0 : 0 ≤ e := by positivity
  intro t
  induction t using Nat.strong_induction_on with
  | _ t ih =>
    intro x
    refine (hU x).trans (top_le fun b => ?_)
    have h2 := le_top (Q t) x b
    rcases sp t x b with h | ⟨i, hi, hk, h⟩
    · linarith [hcap x b, mul_nonneg hγ e0]
    · have h3 := even x b _ _ hk
      have h4 := mul_le_mul_of_nonneg_left (ih i hi (f (s i) (a i))) hγ
      unfold came at h; linarith

/-- **The life of a learner with nothing built in but a high start.** One stream in a world without chance; the latent goes where the act leads, or is cut to anywhere. Acts are best by the claims. If claims remember what was tried and spill nothing, then for every worth `U` that can be had, the pay lacks at most the following against `(1 - γ) U` at the latents lived: `cap` once for each class, one `cap` for the end, `z + u + ζ` an act, and what claims fall from where an act led to where the next act begins (writes in between, and cuts). -/
theorem stream {κ : S → A → C} {Q : ℕ → S → A → ℝ} {s : ℕ → S} {a : ℕ → A} {U : S → ℝ} {cap u z ζ : ℝ} (hγ : 0 ≤ γ) (hγ1 : γ < 1) (hu : 0 ≤ u) (hz : 0 ≤ z) (hζ : 0 ≤ ζ) (hc : 0 ≤ cap) (hr : ∀ x b, 0 ≤ r x b) (hQ : ∀ t x b, 0 ≤ Q t x b)
    (hU : ∀ x, U x ≤ top (fun x b => r x b + γ * U (f x b)) x) (hcap : ∀ x b, r x b + γ * U (f x b) ≤ cap) (even : ∀ x b x' b', κ x b = κ x' b' → r x b + γ * U (f x b) ≤ r x' b' + γ * U (f x' b') + ζ)
    (greedy : ∀ t, Q t (s t) (a t) = top (Q t) (s t)) (sp : Unspilled κ cap u Q s a (came f r γ Q s a)) (re : Remembers κ cap z Q s a (came f r γ Q s a)) (N : ℕ) :
    ∑ t ∈ range N, ((1 - γ) * U (s t) - r (s t) (a t)) ≤ Fintype.card C * cap + γ * cap + N * (z + u + ζ) + γ * ∑ t ∈ range N, max 0 (top (Q t) (f (s t) (a t)) - top (Q (t + 1)) (s (t + 1))) := by
  have t0 : ∀ t x, 0 ≤ top (Q t) x := fun t x => (hQ t x (Classical.arbitrary A)).trans (le_top _ _ _)
  have h1 := stock (fun t => κ (s t) (a t)) (fun t => Q t (s t) (a t)) (came f r γ Q s a) hc hz (fun t => add_nonneg (hr _ _) (mul_nonneg hγ (t0 _ _))) (fun t => (re t _ _).1) (fun t i hi h => (re t _ _).2 i hi h) N
  have h2 := stays_high hγ hγ1 hu hζ hU hcap even sp
  have h3 : ∑ t ∈ range N, (top (Q (t + 1)) (s (t + 1)) - top (Q t) (s t)) = top (Q N) (s N) - top (Q 0) (s 0) := sum_range_sub (fun t => top (Q t) (s t)) N
  have h4 : top (Q N) (s N) ≤ cap := top_le fun b => (re N _ b).1
  have h5 : ∑ t ∈ range N, ((1 - γ) * U (s t) - r (s t) (a t)) ≤ ∑ t ∈ range N, ((Q t (s t) (a t) - came f r γ Q s a t) + γ * (top (Q (t + 1)) (s (t + 1)) - top (Q t) (s t)) + γ * max 0 (top (Q t) (f (s t) (a t)) - top (Q (t + 1)) (s (t + 1))) + (u + ζ)) := sum_le_sum fun t _ => by
    have g1 := mul_le_mul_of_nonneg_left (h2 t (s t)) (show 0 ≤ 1 - γ by linarith)
    rw [mul_add, mul_div_cancel₀ _ (show 1 - γ ≠ 0 by linarith)] at g1
    have g2 := mul_le_mul_of_nonneg_left (le_max_right 0 (top (Q t) (f (s t) (a t)) - top (Q (t + 1)) (s (t + 1)))) hγ
    rw [greedy, came]; linarith
  rw [sum_add_distrib, sum_add_distrib, sum_add_distrib, ← mul_sum, ← mul_sum, h3, sum_const, card_range, nsmul_eq_mul] at h5
  have h6 := mul_le_mul_of_nonneg_left h4 hγ
  have h7 := mul_nonneg hγ (t0 0 (s 0))
  linarith

/-! ### Such a learner, written out -/

/-- The act that is best by a table of claims, one for each class. -/
noncomputable def pick (κ : S → A → C) (W : C → ℝ) (x : S) : A := (exists_mem_eq_sup' (univ_nonempty (α := A)) fun b => W (κ x b)).choose

lemma pick_best (κ : S → A → C) (W : C → ℝ) (x : S) : W (κ x (pick κ W x)) = top (fun x b => W (κ x b)) x := ((exists_mem_eq_sup' (univ_nonempty (α := A)) fun b => W (κ x b)).choose_spec.2).symm

/-- All claims start at `cap`. Then: do what is best by the claims; if less came than was claimed, write what came. `cut t` is where the latent is put after act `t`, if anywhere. -/
noncomputable def learner (f : S → A → S) (r : S → A → ℝ) (γ cap : ℝ) (κ : S → A → C) (cut : ℕ → Option S) (x₀ : S) : ℕ → (C → ℝ) × S
  | 0 => (fun _ => cap, x₀)
  | t + 1 =>
    let W := (learner f r γ cap κ cut x₀ t).1
    let x := (learner f r γ cap κ cut x₀ t).2
    let b := pick κ W x
    (Function.update W (κ x b) (min (W (κ x b)) (r x b + γ * top (fun x b => W (κ x b)) (f x b))), (cut t).getD (f x b))

/-- **Its loss.** Against any worth `U` that can be had, over `N` acts with any number of cuts: at most `(1 + γ) cap` for each class, `γ cap` for each cut and the end, and `ζ` an act. -/
theorem learner_loss {κ : S → A → C} {U : S → ℝ} {cap ζ : ℝ} (hγ : 0 ≤ γ) (hγ1 : γ < 1) (hζ : 0 ≤ ζ) (hc : 0 ≤ cap) (hr : ∀ x b, 0 ≤ r x b) (hU : ∀ x, U x ≤ top (fun x b => r x b + γ * U (f x b)) x) (hcap : ∀ x b, r x b + γ * U (f x b) ≤ cap)
    (even : ∀ x b x' b', κ x b = κ x' b' → r x b + γ * U (f x b) ≤ r x' b' + γ * U (f x' b') + ζ) (cut : ℕ → Option S) (x₀ : S) (N : ℕ) :
    let W := fun t => (learner f r γ cap κ cut x₀ t).1
    let s := fun t => (learner f r γ cap κ cut x₀ t).2
    ∑ t ∈ range N, ((1 - γ) * U (s t) - r (s t) (pick κ (W t) (s t))) ≤ (1 + γ) * (Fintype.card C * cap) + γ * cap * (1 + #{t ∈ range N | (cut t).isSome}) + N * ζ := by
  intro W s
  let Q : ℕ → S → A → ℝ := fun t x b => W t (κ x b)
  let a : ℕ → A := fun t => pick κ (W t) (s t)
  let y := came f r γ Q s a
  have Ws : ∀ t, W (t + 1) = Function.update (W t) (κ (s t) (a t)) (min (W t (κ (s t) (a t))) (y t)) := fun _ => rfl
  have ss : ∀ t, s (t + 1) = (cut t).getD (f (s t) (a t)) := fun _ => rfl
  have W0 : ∀ t c, 0 ≤ W t c := fun t => by
    induction t with
    | zero => exact fun _ => hc
    | succ t ih =>
      intro c; rw [Ws]
      by_cases h : c = κ (s t) (a t)
      · subst h; rw [Function.update_self]
        exact le_min (ih _) (add_nonneg (hr _ _) (mul_nonneg hγ ((ih _).trans (le_top (Q t) _ (Classical.arbitrary A)))))
      · rw [Function.update_of_ne h]; exact ih c
  have fall : ∀ t c, W (t + 1) c ≤ W t c := fun t c => by
    rw [Ws]
    by_cases h : c = κ (s t) (a t)
    · subst h; rw [Function.update_self]; exact min_le_left _ _
    · rw [Function.update_of_ne h]
  have anti : ∀ c, Antitone fun t => W t c := fun c => antitone_nat_of_succ_le fun t => fall t c
  have re : Remembers κ cap 0 Q s a y := fun t x b => ⟨anti _ (Nat.zero_le t), fun i hi h => by
    rw [add_zero]
    refine (anti (κ x b) (Nat.succ_le_of_lt hi)).trans ?_
    change W (i + 1) (κ x b) ≤ y i
    rw [Ws, ← h, Function.update_self]; exact min_le_right _ _⟩
  have sp : Unspilled κ cap 0 Q s a y := fun t x b => by
    rw [sub_zero]
    induction t with
    | zero => exact .inl le_rfl
    | succ t ih =>
      by_cases h : κ x b = κ (s t) (a t)
      · have e : Q (t + 1) x b = min (Q t x b) (y t) := by simp only [Q]; rw [Ws, h, Function.update_self]
        rcases min_choice (Q t x b) (y t) with h1 | h1
        · rw [e, h1]
          rcases ih with h2 | ⟨i, hi, h2, h3⟩
          · exact .inl h2
          · exact .inr ⟨i, hi.trans t.lt_succ_self, h2, h3⟩
        · exact .inr ⟨t, t.lt_succ_self, h, by rw [e, h1, sub_zero]⟩
      · have e : Q (t + 1) x b = Q t x b := by simp only [Q]; rw [Ws, Function.update_of_ne h]
        rw [e]
        rcases ih with h2 | ⟨i, hi, h2, h3⟩
        · exact .inl h2
        · exact .inr ⟨i, hi.trans t.lt_succ_self, h2, h3⟩
  have main := stream (Q := Q) (s := s) (a := a) hγ hγ1 le_rfl le_rfl hζ hc hr (fun t x b => W0 t _) hU hcap even (fun t => pick_best κ (W t) (s t)) sp re N
  have t0 : ∀ t x, 0 ≤ top (Q t) x := fun t x => (W0 t _).trans (le_top (Q t) x (Classical.arbitrary A))
  have tc : ∀ t x, top (Q t) x ≤ cap := fun t x => top_le fun b => (re t x b).1
  have drop : ∀ t, max 0 (top (Q t) (f (s t) (a t)) - top (Q (t + 1)) (s (t + 1))) ≤ (∑ c, W t c - ∑ c, W (t + 1) c) + if (cut t).isSome then cap else 0 := fun t => by
    have d0 : 0 ≤ ∑ c, W t c - ∑ c, W (t + 1) c := sub_nonneg.2 (sum_le_sum fun c _ => fall t c)
    rcases hcut : cut t with _ | x
    · have e : s (t + 1) = f (s t) (a t) := by rw [ss, hcut]; rfl
      rw [e]
      simp only [Option.isSome_none, Bool.false_eq_true, ite_false, add_zero]
      refine max_le d0 (sub_le_iff_le_add.2 (top_le fun b => ?_))
      have g1 := le_top (Q (t + 1)) (f (s t) (a t)) b
      have g2 : W t (κ (f (s t) (a t)) b) - W (t + 1) (κ (f (s t) (a t)) b) ≤ ∑ c, (W t c - W (t + 1) c) := single_le_sum (f := fun c => W t c - W (t + 1) c) (fun c _ => sub_nonneg.2 (fall t c)) (mem_univ _)
      rw [sum_sub_distrib] at g2
      change W t _ ≤ _
      change W (t + 1) _ ≤ _ at g1
      linarith
    · simp only [Option.isSome_some, ite_true]
      refine max_le (add_nonneg d0 hc) ?_
      linarith [tc t (f (s t) (a t)), t0 (t + 1) (s (t + 1))]
  have d1 := sum_le_sum fun t (_ : t ∈ range N) => drop t
  rw [sum_add_distrib, sum_range_sub' (fun t => ∑ c, W t c) N, ← sum_filter, sum_const, nsmul_eq_mul] at d1
  have d2 : ∑ c, W 0 c = Fintype.card C * cap := by simp [W, learner]
  have d3 : 0 ≤ ∑ c, W N c := sum_nonneg fun c _ => W0 N c
  have d4 := mul_le_mul_of_nonneg_left (d1.trans (show _ ≤ Fintype.card C * cap + #{t ∈ range N | (cut t).isSome} * cap by rw [d2]; linarith)) hγ
  rw [add_zero, zero_add] at main
  change ∑ t ∈ range N, ((1 - γ) * U (s t) - r (s t) (a t)) ≤ _
  linarith

/-- **It sees of the world only what its own acts did.** In two worlds where those of the first `t` came to the same, it holds the same claims and is at the same place, and so does the same next. -/
theorem learner_fair {f' : S → A → S} {r' : S → A → ℝ} (κ : S → A → C) (cap : ℝ) (cut : ℕ → Option S) (x₀ : S) (t : ℕ)
    (same : ∀ i < t, let l := learner f r γ cap κ cut x₀ i; f l.2 (pick κ l.1 l.2) = f' l.2 (pick κ l.1 l.2) ∧ r l.2 (pick κ l.1 l.2) = r' l.2 (pick κ l.1 l.2)) : learner f r γ cap κ cut x₀ t = learner f' r' γ cap κ cut x₀ t := by
  induction t with
  | zero => rfl
  | succ t ih =>
    obtain ⟨h1, h2⟩ := same t t.lt_succ_self
    rw [learner, learner, ← ih fun i hi => same i (hi.trans t.lt_succ_self)]
    dsimp only at h1 h2 ⊢
    rw [h1, h2]

/-! ### Episodes of `T` acts, without discount -/

/-- The same for a life of `E` episodes of `T` acts and the whole pay of each. `Q j n` are the claims in episode `j` for acts with `n` left after them; `s j n` is the latent with `n` acts left, `a j n` the act that leads there. Every episode begins where it will. Premises as before, for each `n`. The loss against the best is at most `cap n` once for each class and each `n`, and `z + u + ζ` an act. -/
theorem episodes {κ : ℕ → S → A → C} {Q : ℕ → ℕ → S → A → ℝ} {s : ℕ → ℕ → S} {a : ℕ → ℕ → A} {cap : ℕ → ℝ} {u z ζ : ℝ} {T : ℕ} (hu : 0 ≤ u) (hz : 0 ≤ z) (hζ : 0 ≤ ζ) (hc : ∀ n, 0 ≤ cap n) (hr : ∀ x b, 0 ≤ r x b) (hQ : ∀ j n x b, 0 ≤ Q j n x b) :
    let V : ℕ → ℕ → S → ℝ := fun j n => Nat.casesOn n (fun _ => 0) fun n => top (Q j n)
    let y : ℕ → ℕ → ℝ := fun j n => r (s j (n + 1)) (a j n) + V j n (s j n)
    (∀ n x b, r x b + Loops.best f r n (f x b) ≤ cap n) → (∀ n x b x' b', κ n x b = κ n x' b' → r x b + Loops.best f r n (f x b) ≤ r x' b' + Loops.best f r n (f x' b') + ζ) →
    (∀ j n, n < T → s j n = f (s j (n + 1)) (a j n)) → (∀ j n, Q j n (s j (n + 1)) (a j n) = top (Q j n) (s j (n + 1))) →
    (∀ n < T, Unspilled (κ n) (cap n) u (fun j => Q j n) (fun j => s j (n + 1)) (fun j => a j n) fun j => y j n) → (∀ n < T, Remembers (κ n) (cap n) z (fun j => Q j n) (fun j => s j (n + 1)) (fun j => a j n) fun j => y j n) → ∀ E : ℕ,
    ∑ j ∈ range E, (Loops.best f r T (s j T) - ∑ n ∈ range T, r (s j (n + 1)) (a j n)) ≤ Fintype.card C * ∑ n ∈ range T, cap n + E * T * (z + u + ζ) := by
  intro V y hcap even way greedy sp re E
  have V0 : ∀ j n x, 0 ≤ V j n x := fun j n x => by
    cases n with
    | zero => exact le_rfl
    | succ n => exact (hQ j n x (Classical.arbitrary A)).trans (le_top _ _ _)
  have high : ∀ n ≤ T, ∀ j x, Loops.best f r n x ≤ V j n x + n * (u + ζ) := fun n => by
    induction n with
    | zero => intro _ j x; simp [Loops.best, V]
    | succ n ih =>
      intro hn j x
      refine sup'_le _ _ fun b _ => ?_
      have h2 : Q j n x b ≤ V j (n + 1) x := le_top (Q j n) x b
      push_cast
      rcases sp n hn j x b with h | ⟨i, _, hk, h⟩
      · have : (0:ℝ) ≤ n * (u + ζ) := by positivity
        linarith [hcap n x b]
      · have h3 := even n x b _ _ hk
        have h4 := ih (Nat.le_of_succ_le hn) i (s i n)
        simp only [y] at h
        rw [← way i n hn] at h3; linarith
  have one : ∀ j, V j T (s j T) - ∑ n ∈ range T, r (s j (n + 1)) (a j n) = ∑ n ∈ range T, (Q j n (s j (n + 1)) (a j n) - y j n) := fun j => by
    have h1 : ∑ n ∈ range T, (V j (n + 1) (s j (n + 1)) - V j n (s j n)) = V j T (s j T) - V j 0 (s j 0) := sum_range_sub (fun n => V j n (s j n)) T
    have h0 : V j 0 (s j 0) = 0 := rfl
    rw [h0, sub_zero] at h1
    rw [← h1, ← sum_sub_distrib]
    refine sum_congr rfl fun n _ => ?_
    rw [greedy]; simp only [y]; change top (Q j n) _ - _ - _ = _; ring
  calc _ ≤ ∑ j ∈ range E, (∑ n ∈ range T, (Q j n (s j (n + 1)) (a j n) - y j n) + T * (u + ζ)) := sum_le_sum fun j _ => by rw [← one]; linarith [high T le_rfl j (s j T)]
    _ = ∑ n ∈ range T, ∑ j ∈ range E, (Q j n (s j (n + 1)) (a j n) - y j n) + E * (T * (u + ζ)) := by rw [sum_add_distrib, sum_comm, sum_const, card_range, nsmul_eq_mul]
    _ ≤ ∑ n ∈ range T, (Fintype.card C * cap n + E * z) + E * (T * (u + ζ)) := by
      refine add_le_add (sum_le_sum fun n hn => ?_) le_rfl
      have hn := mem_range.1 hn
      exact stock (fun j => κ n (s j (n + 1)) (a j n)) _ (fun j => y j n) (hc n) hz (fun j => add_nonneg (hr _ _) (V0 _ _ _)) (fun j => (re n hn j _ _).1) (fun j i hi h => (re n hn j _ _).2 i hi h) E
    _ = _ := by rw [sum_add_distrib, ← mul_sum, sum_const, card_range, nsmul_eq_mul]; ring

/-- Where an episode is after `i` of its `T` acts, if it goes by the claims `W` (`W n` for acts with `n` left after them). -/
noncomputable def place (f : S → A → S) (κ : ℕ → S → A → C) (T : ℕ) (W : ℕ → C → ℝ) (x : S) : ℕ → S
  | 0 => x
  | i + 1 => f (place f κ T W x i) (pick (κ (T - (i + 1))) (W (T - (i + 1))) (place f κ T W x i))

/-- The worth claimed at a latent with `n` acts left. -/
noncomputable def worth (κ : ℕ → S → A → C) (W : ℕ → C → ℝ) : ℕ → S → ℝ
  | 0, _ => 0
  | n + 1, x => top (fun x b => W n (κ n x b)) x

/-- The claims before episode `j`: at `cap` to begin with; after each act, if less came than was claimed, what came is written. -/
noncomputable def table (f : S → A → S) (r : S → A → ℝ) (κ : ℕ → S → A → C) (cap : ℕ → ℝ) (T : ℕ) (x₀ : ℕ → S) : ℕ → ℕ → C → ℝ
  | 0 => fun n _ => cap n
  | j + 1 => fun n =>
    let W := table f r κ cap T x₀ j
    let x := place f κ T W (x₀ j) (T - (n + 1))
    let b := pick (κ n) (W n) x
    Function.update (W n) (κ n x b) (min (W n (κ n x b)) (r x b + worth κ W n (f x b)))

/-- **The learner of episodes, written out, and its loss** against the best that knows the world: `cap n` once for each class and each number of acts left, and `ζ` an act. -/
theorem episodes_loss {κ : ℕ → S → A → C} {cap : ℕ → ℝ} {ζ : ℝ} {T : ℕ} (hζ : 0 ≤ ζ) (hc : ∀ n, 0 ≤ cap n) (hr : ∀ x b, 0 ≤ r x b) (hcap : ∀ n x b, r x b + Loops.best f r n (f x b) ≤ cap n)
    (even : ∀ n x b x' b', κ n x b = κ n x' b' → r x b + Loops.best f r n (f x b) ≤ r x' b' + Loops.best f r n (f x' b') + ζ) (x₀ : ℕ → S) (E : ℕ) :
    let W := table f r κ cap T x₀
    let s := fun j n => place f κ T (W j) (x₀ j) (T - n)
    ∑ j ∈ range E, (Loops.best f r T (x₀ j) - ∑ n ∈ range T, r (s j (n + 1)) (pick (κ n) (W j n) (s j (n + 1)))) ≤ Fintype.card C * ∑ n ∈ range T, cap n + E * T * ζ := by
  intro W s
  let Q : ℕ → ℕ → S → A → ℝ := fun j n x b => W j n (κ n x b)
  let a : ℕ → ℕ → A := fun j n => pick (κ n) (W j n) (s j (n + 1))
  let y : ℕ → ℕ → ℝ := fun j n => r (s j (n + 1)) (a j n) + worth κ (W j) n (f (s j (n + 1)) (a j n))
  have Ws : ∀ j n, W (j + 1) n = Function.update (W j n) (κ n (s j (n + 1)) (a j n)) (min (W j n (κ n (s j (n + 1)) (a j n))) (y j n)) := fun _ _ => rfl
  have W0 : ∀ j n c, 0 ≤ W j n c := fun j => by
    induction j with
    | zero => exact fun n _ => hc n
    | succ j ih =>
      intro n c; rw [Ws]
      by_cases h : c = κ n (s j (n + 1)) (a j n)
      · subst h; rw [Function.update_self]
        refine le_min (ih _ _) (add_nonneg (hr _ _) ?_)
        cases n with
        | zero => exact le_rfl
        | succ n => exact (ih n _).trans (le_top (Q j n) _ (Classical.arbitrary A))
      · rw [Function.update_of_ne h]; exact ih n c
  have fall : ∀ n j c, W (j + 1) n c ≤ W j n c := fun n j c => by
    rw [Ws]
    by_cases h : c = κ n (s j (n + 1)) (a j n)
    · subst h; rw [Function.update_self]; exact min_le_left _ _
    · rw [Function.update_of_ne h]
  have anti : ∀ n c, Antitone fun j => W j n c := fun n c => antitone_nat_of_succ_le fun j => fall n j c
  have way : ∀ j n, n < T → s j n = f (s j (n + 1)) (a j n) := fun j n hn => by
    have e : T - n = T - (n + 1) + 1 := by omega
    have e2 : T - (T - (n + 1) + 1) = n := by omega
    change place f κ T (W j) (x₀ j) (T - n) = _
    rw [e, place, e2]
  have eV : ∀ j n x, (Nat.casesOn n (fun _ => 0) fun n => top (Q j n) : S → ℝ) x = worth κ (W j) n x := fun j n x => by cases n <;> rfl
  have re : ∀ n, Remembers (κ n) (cap n) 0 (fun j => Q j n) (fun j => s j (n + 1)) (fun j => a j n) fun j => y j n := fun n j x b => ⟨anti n _ (Nat.zero_le j), fun i hi h => by
    rw [add_zero]
    refine (anti n (κ n x b) (Nat.succ_le_of_lt hi)).trans ?_
    change W (i + 1) n (κ n x b) ≤ y i n
    rw [Ws, ← h, Function.update_self]; exact min_le_right _ _⟩
  have sp : ∀ n, Unspilled (κ n) (cap n) 0 (fun j => Q j n) (fun j => s j (n + 1)) (fun j => a j n) fun j => y j n := fun n j x b => by
    rw [sub_zero]
    induction j with
    | zero => exact .inl le_rfl
    | succ j ih =>
      change cap n ≤ Q (j + 1) n x b ∨ ∃ i < j + 1, κ n x b = κ n (s i (n + 1)) (a i n) ∧ y i n - 0 ≤ Q (j + 1) n x b
      by_cases h : κ n x b = κ n (s j (n + 1)) (a j n)
      · have e : Q (j + 1) n x b = min (Q j n x b) (y j n) := by simp only [Q]; rw [Ws, h, Function.update_self]
        rcases min_choice (Q j n x b) (y j n) with h1 | h1
        · rw [e, h1]
          rcases ih with h2 | ⟨i, hi, h2, h3⟩
          · exact .inl h2
          · exact .inr ⟨i, hi.trans j.lt_succ_self, h2, h3⟩
        · exact .inr ⟨j, j.lt_succ_self, h, by rw [e, h1, sub_zero]⟩
      · have e : Q (j + 1) n x b = Q j n x b := by simp only [Q]; rw [Ws, Function.update_of_ne h]
        rw [e]
        rcases ih with h2 | ⟨i, hi, h2, h3⟩
        · exact .inl h2
        · exact .inr ⟨i, hi.trans j.lt_succ_self, h2, h3⟩
  have ey : ∀ n < T, (fun j => r (s j (n + 1)) (a j n) + (Nat.casesOn n (fun _ => 0) fun n => top (Q j n) : S → ℝ) (s j n)) = fun j => y j n := fun n hn => by
    funext j; rw [eV, way j n hn]
  have main := episodes (f := f) (r := r) (κ := κ) (Q := Q) (s := s) (a := a) (cap := cap) (u := 0) (z := 0) (ζ := ζ) (T := T) le_rfl le_rfl hζ hc hr (fun j n x b => W0 j n _) hcap even way (fun j n => pick_best (κ n) (W j n) (s j (n + 1)))
    (fun n hn => by have := sp n; rw [← ey n hn] at this; exact this) (fun n hn => by have := re n; rw [← ey n hn] at this; exact this) E
  have sT : ∀ j, s j T = x₀ j := fun j => by change place f κ T (W j) (x₀ j) (T - T) = _; rw [Nat.sub_self]; rfl
  simp only [sT, add_zero, zero_add] at main
  exact main

end World

/-! ### Where it fails: likeness that lowers what wasn't tried -/

/-- **No height helps if keys overlap.** Two acts with keys `(1, 1)` and `(0, 1)`, pay `key · θ`, no noise. For *every* start `w` of the claims there is a world `θ` in which both claims are high at the start, the best act by them is tried, its error is written by the only right rule, and then: the claim of that act is its pay, so nothing is ever written again; it is at least the claim of the other act, which was never tried; and the other pays more. -/
theorem spill (w : Fin 2 → ℝ) : ∃ (θ : Fin 2 → ℝ) (x o : Fin 2 → ℝ), (x = ![1, 1] ∧ o = ![0, 1] ∨ x = ![0, 1] ∧ o = ![1, 1]) ∧ x ⬝ᵥ θ ≤ x ⬝ᵥ w ∧ o ⬝ᵥ θ ≤ o ⬝ᵥ w ∧ o ⬝ᵥ w ≤ x ⬝ᵥ w ∧
    let w' := w + (x ⬝ᵥ θ - x ⬝ᵥ w) • Belief.gain 0 1 x
    x ⬝ᵥ w' = x ⬝ᵥ θ ∧ o ⬝ᵥ w' ≤ x ⬝ᵥ w' ∧ x ⬝ᵥ θ < o ⬝ᵥ θ := by
  rcases lt_or_ge 0 (w 0) with h | h
  · refine ⟨![-(w 0 / 2), w 1], ![1, 1], ![0, 1], .inl ⟨rfl, rfl⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [Belief.gain, Belief.spread, dotProduct, Fin.sum_univ_two] <;> linarith
  · refine ⟨![1, w 0 + w 1 - 1], ![0, 1], ![1, 1], .inr ⟨rfl, rfl⟩, ?_, ?_, ?_, ?_, ?_, ?_⟩ <;> simp [Belief.gain, Belief.spread, dotProduct, Fin.sum_univ_two] <;> linarith

/-! ### Where it fails: what must be practised -/

section Practice
variable {K : Type*} [Fintype K] [DecidableEq K]

/-- How often way `κ` was tried before `j`. -/
def tries (x : ℕ → Option K) (κ : K) (j : ℕ) : ℕ := #{i ∈ range j | x i = some κ}

/-- **Practice has its price, whatever the learner.** Way `κ` shows if it is good (`b κ`) only from its `n`-th try on. If a learner tries it less than `n` times in `E` moments of a world where it is no good, it does the same in the world that differs only in that `κ` is good. -/
theorem unshown {n : ℕ} (x : ℕ → (K → Bool) → Option K) (hx : ∀ j b b', (∀ i < j, x i b = x i b') → (∀ κ, n ≤ tries (fun i => x i b) κ j → b κ = b' κ) → x j b = x j b') (κ : K) (b : K → Bool) (E : ℕ) (few : tries (fun i => x i b) κ E < n) : ∀ j < E, x j (Function.update b κ true) = x j b := fun j => by
  induction j using Nat.strong_induction_on with
  | _ j ih =>
    intro hj
    refine (hx j b _ (fun i hi => (ih i hi (hi.trans hj)).symm) fun l hl => ?_).symm
    have : l ≠ κ := fun e => by
      subst e
      have : tries (fun i => x i b) l j ≤ tries (fun i => x i b) l E := card_le_card (filter_subset_filter _ (range_mono hj.le))
      omega
    rw [Function.update_of_ne this]

/-- So a learner that practises each way to the end where it alone is good spends `n` tries on every way where none is. -/
theorem practice_price {n : ℕ} (x : ℕ → (K → Bool) → Option K) (hx : ∀ j b b', (∀ i < j, x i b = x i b') → (∀ κ, n ≤ tries (fun i => x i b) κ j → b κ = b' κ) → x j b = x j b') (E : ℕ)
    (finds : ∀ κ, n ≤ tries (fun i => x i (Function.update (fun _ => false) κ true)) κ E) : Fintype.card K * n ≤ #{i ∈ range E | (x i fun _ => false).isSome} := by
  have h1 : ∀ κ, n ≤ tries (fun i => x i fun _ => false) κ E := fun κ => by
    by_contra h
    have h2 := unshown x hx κ (fun _ => false) E (not_le.1 h)
    refine h ((finds κ).trans (le_of_eq ?_))
    unfold tries; congr 1; exact filter_congr fun i hi => by simp only [h2 i (mem_range.1 hi)]
  have h3 : #{i ∈ range E | (x i fun _ => false).isSome} = ∑ κ, tries (fun i => x i fun _ => false) κ E := by
    unfold tries
    rw [← card_biUnion fun κ _ l _ h => disjoint_left.2 fun i hi hj => h (Option.some.inj ((mem_filter.1 hi).2.symm.trans (mem_filter.1 hj).2))]
    congr 1; ext i
    simp only [mem_filter, mem_biUnion, mem_univ, true_and, Option.isSome_iff_exists]
    exact ⟨fun ⟨h, κ, e⟩ => ⟨κ, h, e⟩, fun ⟨κ, h, e⟩ => ⟨h, κ, e⟩⟩
  rw [h3]
  calc Fintype.card K * n = ∑ _κ : K, n := by simp
    _ ≤ _ := sum_le_sum fun κ _ => h1 κ

/-- The claim of a way whose stages the latent doesn't tell apart, after `k` tries that cost `c` each: the share `α` of each error is written, and what is claimed after a try is the same claim. -/
noncomputable def lumped (γ α c h : ℝ) : ℕ → ℝ
  | 0 => h
  | k + 1 => lumped γ α c h k + α * (-c + γ * lumped γ α c h k - lumped γ α c h k)

/-- **How long a high start lasts.** Such a claim, begun at `h`, is still above 0, the worth of leaving it, after `k` tries only if `k α (1 - γ) ≤ log (1 + h (1 - γ) / c)`. -/
theorem lasts {α c h : ℝ} (hγ1 : γ < 1) (hγ : 0 ≤ γ) (hα : 0 ≤ α) (hα1 : α ≤ 1) (hc : 0 < c) (hh : 0 ≤ h) (k : ℕ) (still : 0 < lumped γ α c h k) : k * (α * (1 - γ)) ≤ Real.log (1 + h * (1 - γ) / c) := by
  have h1 : 0 < 1 - γ := by linarith
  have e : ∀ k, lumped γ α c h k = (1 - α * (1 - γ)) ^ k * (h + c / (1 - γ)) - c / (1 - γ) := fun k => by
    induction k with
    | zero => simp [lumped]
    | succ k ih =>
      have : c / (1 - γ) * (1 - γ) = c := div_mul_cancel₀ _ h1.ne'
      rw [lumped, ih, pow_succ]; linear_combination α * this
  have g0 : 0 ≤ 1 - α * (1 - γ) := by nlinarith
  have h2 : (1 - α * (1 - γ)) ^ k ≤ Real.exp (-(k * (α * (1 - γ)))) := by
    have := pow_le_pow_left₀ g0 (Real.one_sub_le_exp_neg (α * (1 - γ))) k
    rwa [← Real.exp_natCast_mul, mul_neg] at this
  have h3 : c / (1 - γ) < Real.exp (-(k * (α * (1 - γ)))) * (h + c / (1 - γ)) := by
    have := mul_le_mul_of_nonneg_right h2 (show 0 ≤ h + c / (1 - γ) by positivity)
    rw [e] at still; linarith
  rw [Real.le_log_iff_exp_le (by positivity)]
  rw [Real.exp_neg, inv_mul_eq_div, lt_div_iff₀ (Real.exp_pos _), ← lt_div_iff₀' (by positivity)] at h3
  refine h3.le.trans (le_of_eq ?_)
  field_simp; ring

end Practice

/-! ### The write of a claim of worth -/

section Worth
open LifeList WriteRule
variable {k E : Type*} [Fintype k] [DecidableEq k] [NormedAddCommGroup E] [InnerProductSpace ℝ E] {v : ℝ} {P0 : Matrix k k ℝ} {φ g : ℕ → k → ℝ} {z : ℕ → E} {D : k → E}

local notation "⟪" x ", " y "⟫" => inner ℝ x y

/-- `BamdpWriteRule.only_rule` with noise of any size, none too, for keys at which there is still something to learn. -/
theorem only_rule_sure (hD : Doubt P0 D) (hz : Noise v z D) (n : ℕ) (hs : ∀ t < n, Belief.spread v (cov v P0 φ t) (φ t) ≠ 0) :
    (∀ t < n, ∀ x, ⟪miss φ g z D t, ask x (wrong φ g z D (t + 1))⟫ = 0) ↔ ∀ t < n, g t = Belief.gain v (cov v P0 φ t) (φ t) := by
  have one : ∀ t < n, Doubt (cov v P0 φ t) (wrong φ g z D t) → ((∀ x, ⟪miss φ g z D t, ask x (wrong φ g z D (t + 1))⟫ = 0) ↔ g t = Belief.gain v (cov v P0 φ t) (φ t)) := fun t ht h => by
    have h2 := (one_write (φ := φ) (g := g) hz t h).2
    have hs := hs t ht
    constructor
    · intro H
      funext i
      have h3 := H (Pi.single i 1)
      rw [ask_inner, Finset.sum_eq_single i (fun j _ hj => by rw [Pi.single_eq_of_ne hj, zero_mul]) (fun hi => absurd (mem_univ i) hi), Pi.single_eq_same, one_mul, h2] at h3
      rw [Belief.gain, Pi.smul_apply, smul_eq_mul]; field_simp; linarith
    · intro H x
      rw [ask_inner]
      refine sum_eq_zero fun i _ => ?_
      rw [h2, H, Belief.gain, Pi.smul_apply, smul_eq_mul]; field_simp; ring
  have carry : ∀ t ≤ n, (∀ s < t, g s = Belief.gain v (cov v P0 φ s) (φ s)) → Doubt (cov v P0 φ t) (wrong φ g z D t) := fun t => by
    induction t with
    | zero => exact fun _ _ => hD
    | succ t ih => exact fun ht H => doubt_step (hs t ht) hz (ih (Nat.le_of_succ_le ht) fun s hs => H s (hs.trans t.lt_succ_self)) (H t t.lt_succ_self)
  constructor
  · intro H t ht
    induction t using Nat.strong_induction_on with
    | _ t ih => exact (one t ht (carry t ht.le fun s hs => ih s hs (hs.trans ht))).1 (H t ht)
  · intro H t ht
    exact (one t ht (carry t ht.le fun s hs => H s (hs.trans ht))).2 (H t ht)

/-- **The key of an error of worth is the difference of two keys.** Claims `key · w`, one act with key `x` and pay `r`, the next with key `x'`. If `θ` are right weights for the way that is gone, but for `l`, what the next act there is short of the best, then the error met is what the memory is wrong by at `x - γ x'`, less `γ l`. So `only_rule_sure` holds for the stream of these differences as long as the acts are the right ones, and the right write is along the doubt at the difference, not at `x`. -/
theorem worth_key (x x' w θ : k → ℝ) {r γ l : ℝ} (right : x ⬝ᵥ θ = r + γ * (x' ⬝ᵥ θ + l)) : r + γ * (x' ⬝ᵥ w) - x ⬝ᵥ w = (x - γ • x') ⬝ᵥ (θ - w) - γ * l := by
  rw [sub_dotProduct, dotProduct_sub, dotProduct_sub, smul_dotProduct, smul_dotProduct, right]; simp only [smul_eq_mul]; ring

end Worth
end HighStart
end Bamdp

#print axioms Bamdp.HighStart.stock
#print axioms Bamdp.HighStart.stays_high
#print axioms Bamdp.HighStart.stream
#print axioms Bamdp.HighStart.learner_loss
#print axioms Bamdp.HighStart.learner_fair
#print axioms Bamdp.HighStart.episodes
#print axioms Bamdp.HighStart.episodes_loss
#print axioms Bamdp.HighStart.spill
#print axioms Bamdp.HighStart.unshown
#print axioms Bamdp.HighStart.practice_price
#print axioms Bamdp.HighStart.lasts
#print axioms Bamdp.HighStart.only_rule_sure
#print axioms Bamdp.HighStart.worth_key
